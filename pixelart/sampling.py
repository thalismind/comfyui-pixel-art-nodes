"""Adapted from Solstice generate.py: interrupt and progress hooks."""

from types import SimpleNamespace

import torch

from . import regular_sampling as regular
from .regular_sampling import BNS, FITTED, UNIFORM

# General-purpose native steppers. BNS needs the entire history, not a single step,
# so it must not appear in the native-only editing widgets that use this table.
NATIVE = {"pixel_art_euler": "euler", "pixel_art_heun": "heun", "pixel_art_fireflow": "fireflow"}


def native(solver):
    """The pixel art integrator for a checkpoint's upstream solver name."""
    name = f"pixel_art_{solver}"
    if name not in NATIVE and name != BNS:
        raise ValueError(f"No pixel art integrator for checkpoint solver {solver!r}")
    return name


def native_solver(backend, solver):
    """Resolve a native-only solver widget to its upstream name, never a Comfy sampler."""
    if solver == "checkpoint":
        solver = native(backend.sampler)
    if solver not in NATIVE:
        raise ValueError(f"Unknown pixel art solver: {solver!r}")
    return NATIVE[solver]


def native_step(sampler, velocity, x, t0, t1, midpoint, *, last, blend=None):
    """Return (next state, cached midpoint velocity). Start each leg or re-noise with midpoint=None.
    `blend` restores known pixels on both the predictor and the completed step."""
    dt = t1 - t0
    if sampler == "fireflow":
        # Deng et al., FireFlow (arXiv:2412.07517), as in Solstice generate.py. Only the fresh
        # midpoint advances the full step, even on the last interval and on the inversion leg.
        predictor = velocity(x, t0) if midpoint is None else midpoint
        tm = t0 + dt / 2
        xm = x + (dt / 2) * predictor
        midpoint = velocity(blend(xm, tm) if blend else xm, tm)
        v = midpoint
    elif sampler in ("euler", "heun"):
        v = velocity(x, t0)
        if sampler == "heun" and not last:
            end = x + dt * v
            v = 0.5 * (v + velocity(blend(end, t1) if blend else end, t1))
    else:
        raise ValueError(f"Unknown native sampler: {sampler!r}")
    x = x + dt * v
    return (blend(x, t1) if blend else x), midpoint


# The exact upstream grid. Comfy's simple scheduler matches it only when the step
# count divides 1000, so it cannot stand in for the 30-step teachers.
def scheduler_names(*, profiles=True):
    """Native grids, then Comfy's own scheduler list."""
    grids = [UNIFORM, FITTED] if profiles else [UNIFORM]
    try:
        from comfy.samplers import SCHEDULER_NAMES

        return [*grids, *SCHEDULER_NAMES]
    except ImportError:
        return grids


def schedule(scheduler, steps, sampler="pixel_art_euler", shift=1.0):
    """Descending t (= sigma) values from 1 to 0: steps + 1 entries.

    pixel_art_uniform is the upstream uniform grid every release was trained and verified on.
    pixel_art_fitted uses the selected Regular profile. Any other name is a Comfy scheduler evaluated on the
    rectified-flow model sampling (shift 1, 1000 timesteps). Like Comfy, samplers that discard the
    penultimate sigma get one extra step computed and that sigma removed.

    `shift` is the rectified-flow timestep shift, the same one Comfy's ModelSamplingSD3 / AuraFlow nodes set
    (comfy.model_sampling.time_snr_shift: t' = shift * t / (1 + (shift - 1) * t)). Flux's flux_time_shift(mu, 1, t) is
    the same curve with shift = exp(mu); Flux only derives mu from the image size, and Solstice is always 32x32.
    On pixel_art_uniform it shifts the uniform grid; on a Comfy scheduler it is set on the flow model sampling first,
    exactly as ModelSamplingSD3 does, so karras/exponential/... see the shifted sigma range. shift > 1 spends more of the steps
    at high noise (composition), shift < 1 more at low noise (detail). 1 leaves the grid unchanged, the setting every
    release was trained and verified with.
    """
    if regular.selected(sampler, scheduler):
        return regular.profile(sampler, scheduler, steps, shift)[0]
    discard = False
    if sampler not in NATIVE:
        from comfy.samplers import KSampler

        discard = sampler in KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS
    n = steps + discard
    if scheduler == UNIFORM:
        sigmas = torch.linspace(1, 0, n + 1)
    else:
        from comfy.samplers import calculate_sigmas

        sigmas = calculate_sigmas(_flow_sampling(shift), scheduler, n).float().cpu()
    if scheduler == UNIFORM and shift != 1.0:
        sigmas = shift_sigmas(sigmas, shift)
    if discard:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
    return sigmas


def shift_sigmas(sigmas, shift):
    """Rectified-flow timestep shift: t' = shift * t / (1 + (shift - 1) * t). Keeps 1 -> 1 and 0 -> 0."""
    if shift <= 0:
        raise ValueError("shift must be > 0")
    return shift * sigmas / (1 + (shift - 1) * sigmas)


def sampler_names(*, profiles=True):
    """The pixel art integrators, then Comfy's own sampler list."""
    names = [*NATIVE, BNS] if profiles else list(NATIVE)
    try:
        from comfy.samplers import KSampler

        return [*names, *KSampler.SAMPLERS]
    except ImportError:
        return names


@torch.inference_mode()
def sample(
    backend,
    condition,
    uncondition,
    steps,
    guidance,
    seed,
    sampler="pixel_art_euler",
    callback=None,
    interrupt=lambda: None,
    scheduler="pixel_art_uniform",
    shape=(1, 4, 32, 32),
    call=None,
    init=None,
    x0_hook=None,
    autoguide=None,
    shift=1.0,
    sigmas=None,
    state=None,
    batch_seeds=False,
):
    """Integrate from t = 1 to 0 on the `schedule` grid (default: uniform).

    pixel_art_euler: one evaluation per step. pixel_art_heun: two per step (the second at the Euler predictor's
    endpoint), except the last step, which is an Euler step to t = 0; 2 * steps - 1 evaluations.
    pixel_art_fireflow: one initial evaluation plus one midpoint per step (steps + 1).
    pixel_art_bns: fixed absolute rows on uniform or fitted Regular grids, then one Euler step.
    Only pixel_art_euler and pixel_art_bns support the fitted scheduler.
    Teachers get classifier-free guidance on t <= 0.75. A self-conditioning model gets the previous
    evaluation's x0 estimate (x - t * v).clamp(-1, 1) from the guided velocity, zeros at the first;
    within a Heun step the second evaluation sees the first one's estimate.

    Any other name, including plain euler and heun, is a Comfy sampler, run as a flow (CONST) model with sigma = t on
    the same schedule, the same guidance window and self-conditioning rule, and `seed` for its noise.

    `batch_seeds` draws row i with seed + i, matching the single-sprite draw for that seed.
    `shape`, `call` and `init` let a caller sample a larger canvas: `call(x, t, condition, guidance, sc)` stands in
    for backend.call and returns the canvas velocity, and `init` maps the starting noise (see tileset.py).
    `x0_hook(x0, t)` edits the guided x0 estimate x - t v of every evaluation (palette guidance, palette.py); the
    velocity and the self-conditioning input are recomputed from its result.
    `autoguide` = (call, scale, t_start, t_end) adds autoguidance (Karras et al. 2024) inside [t_start, t_end]:
    v += scale (v_c - v_weak), where v_weak = call(x, t, condition, guidance, sc) is a weaker version of the same
    model on the same prompt (guides.py).
    `sigmas` replaces the schedule, for a pass that starts below t = 1 or stops above 0 (large.py). `state` is a dict
    for handing one pass to the next: "sc" is the first evaluation's self-conditioning input, and "x0" receives the last
    evaluation's x0 estimate.
    """
    rows = None
    if regular.selected(sampler, scheduler):
        if (backend.guided or not backend.self_cond or guidance != 4.0
                or getattr(backend, "family", "Solstice") != "Solstice" or getattr(backend, "cuda_graph", False)
                or hasattr(backend, "session")):
            raise ValueError("BNS/fitted needs eager Solstice Regular with self-conditioning and guidance 4")
        if (tuple(shape[1:]) != (4, 32, 32) or any(v is not None for v in
                (sigmas, state, call, init, x0_hook, autoguide))):
            raise ValueError("BNS/fitted needs a plain 32x32 text-to-image run without overrides")
        sigmas, rows = regular.profile(sampler, scheduler, steps, shift)
        batch_seeds = shape[0] > 1
    call = call or backend.call

    def noise(size, s):
        generator = torch.Generator(device=backend.device).manual_seed(s)
        return torch.randn(size, generator=generator, device=backend.device)

    # As in generate.py, row i of a prompt batch uses seed + i's single-sprite noise.
    if batch_seeds:
        x = torch.cat([noise((1, *shape[1:]), seed + i) for i in range(shape[0])])
    else:
        x = noise(shape, seed)
    if init:
        x = init(x)
    state = {} if state is None else state
    state.setdefault("sc", None)  # self-conditioning input: the previous evaluation's x0 estimate

    def velocity(x, t):
        """Returns (guided, conditional, unconditional or None) velocities."""
        interrupt()
        conditional = call(x, t, condition, guidance, state["sc"])
        unconditional = None
        if backend.guided or guidance == 1.0 or t > 0.75 + 1e-5:
            v = conditional
        else:
            unconditional = call(x, t, uncondition, guidance, state["sc"])
            v = unconditional + guidance * (conditional - unconditional)
        if autoguide is not None and autoguide[2] - 1e-5 <= t <= autoguide[3] + 1e-5 and autoguide[1]:
            v = v + autoguide[1] * (conditional - autoguide[0](x, t, condition, guidance, state["sc"]))
        if x0_hook is not None and t > 0:
            v = (x - x0_hook(x - t * v, t)) / t
        state["x0"] = (x - t * v).clamp(-1, 1)
        if backend.self_cond:
            state["sc"] = state["x0"]
        return v, conditional, unconditional

    if sigmas is None:
        sigmas = schedule(scheduler, steps, sampler, shift)
    if rows is None and sampler not in NATIVE:
        return _comfy(sampler, velocity, x, sigmas.to(x.device), guidance, seed, callback, shift)

    def guided(x, t):
        return velocity(x, t)[0]

    grid = sigmas.tolist()
    midpoint = None
    history = [x] if rows is not None else None
    for i, (t0, t1) in enumerate(zip(grid, grid[1:])):
        if rows is not None and t1 != 0:
            # Shaul et al., Eq. 11. Absolute states from initial noise and guided velocities.
            history.append(guided(x, t0))
            row = torch.tensor(rows[i], dtype=torch.float32, device=x.device)
            x = row[0] * history[0]
            for j in range(1, len(history)):
                x = x + row[j] * history[j]
        else:
            method = "euler" if rows is not None else NATIVE[sampler]
            x, midpoint = native_step(method, guided, x, t0, t1, midpoint, last=t1 == 0)
        if callback:
            callback(i + 1, x)
    return x


def _flow_sampling(shift=1.0):
    import comfy.model_sampling as ms

    class FlowSampling(ms.ModelSamplingDiscreteFlow, ms.CONST):
        """Rectified flow: sigma = t (shifted by time_snr_shift when shift != 1), x0 = x - sigma * v."""

    fs = FlowSampling()
    if shift != 1.0:
        fs.set_parameters(shift=shift, multiplier=1000)   # as ModelSamplingSD3.patch
    return fs


def _comfy(name, velocity, x, sigmas, guidance, seed, callback, shift=1.0):
    from comfy.samplers import KSampler, sampler_object

    if name not in KSampler.SAMPLERS:
        raise ValueError(f"Unknown sampler: {name}")
    model_sampling = _flow_sampling(shift)

    def denoise(x, sigma, model_options=None, seed=None, **_):
        t = float(sigma.reshape(-1)[0])
        x = x.float()
        v, cond_v, uncond_v = velocity(x, t)
        denoised = x - t * v
        post = (model_options or {}).get("sampler_post_cfg_function", [])
        if post:
            cond = x - t * cond_v
            uncond = None if uncond_v is None else x - t * uncond_v
            for fn in post:
                denoised = fn(
                    {
                        "denoised": denoised,
                        "cond_denoised": cond,
                        "uncond_denoised": cond if uncond is None else uncond,
                        "cond": True,
                        "uncond": uncond,
                        "cond_scale": guidance,
                        "sigma": sigma,
                        "input": x,
                        "model": None,
                        "model_options": model_options,
                    }
                )
        return denoised

    # k-diffusion samplers reach the model sampling through Comfy's wrappers.
    denoise.inner_model = SimpleNamespace(
        inner_model=SimpleNamespace(model_sampling=model_sampling),
        model_patcher=SimpleNamespace(get_model_object=lambda _: model_sampling),
    )
    total = len(sigmas) - 1

    def progress(info):
        if callback:
            callback(min(info["i"] + 1, total), info["x"])

    sampler = sampler_object(name)
    return sampler.sampler_function(
        denoise,
        x,
        sigmas,
        extra_args={"seed": seed, "model_options": {}},
        callback=progress,
        disable=True,
        **sampler.extra_options,
    )
