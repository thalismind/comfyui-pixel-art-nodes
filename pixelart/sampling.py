"""Adapted from Solstice generate.py: interrupt and progress hooks."""

from types import SimpleNamespace

import torch

# The upstream-verified Solstice integrators, named so they are not mistaken for
# Comfy's samplers of the same name. Every other name is a Comfy sampler.
NATIVE = {"pixel_art_euler": "euler", "pixel_art_heun": "heun"}


def native(solver):
    """The pixel art integrator for a checkpoint's upstream solver name (euler or heun)."""
    name = f"pixel_art_{solver}"
    if name not in NATIVE:
        raise ValueError(f"No pixel art integrator for checkpoint solver {solver!r}")
    return name


# The exact upstream grid. Comfy's simple scheduler matches it only when the step
# count divides 1000, so it cannot stand in for the 30-step teachers.
UNIFORM = "pixel_art_uniform"


def scheduler_names():
    """The pixel art uniform grid, then Comfy's own scheduler list."""
    try:
        from comfy.samplers import SCHEDULER_NAMES

        return [UNIFORM, *SCHEDULER_NAMES]
    except ImportError:
        return [UNIFORM]


def schedule(scheduler, steps, sampler="pixel_art_euler"):
    """Descending t (= sigma) values from 1 to 0: steps + 1 entries.

    pixel_art_uniform is the upstream uniform grid every release was trained and verified on.
    Any other name is a Comfy scheduler evaluated on the
    rectified-flow model sampling (shift 1, 1000 timesteps). Like Comfy, samplers that discard the
    penultimate sigma get one extra step computed and that sigma removed.
    """
    discard = False
    if sampler not in NATIVE:
        from comfy.samplers import KSampler

        discard = sampler in KSampler.DISCARD_PENULTIMATE_SIGMA_SAMPLERS
    n = steps + discard
    if scheduler == UNIFORM:
        sigmas = torch.linspace(1, 0, n + 1)
    else:
        from comfy.samplers import calculate_sigmas

        sigmas = calculate_sigmas(_flow_sampling(), scheduler, n).float().cpu()
    if discard:
        sigmas = torch.cat([sigmas[:-2], sigmas[-1:]])
    return sigmas


def sampler_names():
    """The pixel art integrators, then Comfy's own sampler list."""
    try:
        from comfy.samplers import KSampler

        return [*NATIVE, *KSampler.SAMPLERS]
    except ImportError:
        return list(NATIVE)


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
):
    """Integrate from t = 1 to 0 on the `schedule` grid (default: uniform).

    pixel_art_euler: one evaluation per step. pixel_art_heun: two per step (the second at the Euler predictor's
    endpoint), except the last step, which is an Euler step to t = 0; 2 * steps - 1 evaluations.
    Both accept any scheduler; pixel_art_uniform reproduces upstream exactly.
    Teachers get classifier-free guidance on t <= 0.75. A self-conditioning model gets the previous
    evaluation's x0 estimate (x - t * v).clamp(-1, 1) from the guided velocity, zeros at the first;
    within a Heun step the second evaluation sees the first one's estimate.

    Any other name, including plain euler and heun, is a Comfy sampler, run as a flow (CONST) model with sigma = t on
    the same schedule, the same guidance window and self-conditioning rule, and `seed` for its noise.

    `shape`, `call` and `init` let a caller sample a larger canvas: `call(x, t, condition, guidance, sc)` stands in
    for backend.call and returns the canvas velocity, and `init` maps the starting noise (see tileset.py).
    `x0_hook(x0, t)` edits the guided x0 estimate x - t v of every evaluation (palette guidance, palette.py); the
    velocity and the self-conditioning input are recomputed from its result.
    """
    call = call or backend.call
    generator = torch.Generator(device=backend.device).manual_seed(seed)
    x = torch.randn(shape, generator=generator, device=backend.device)
    if init:
        x = init(x)
    state = {
        "sc": None
    }  # self-conditioning input: the previous evaluation's x0 estimate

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
        if x0_hook is not None and t > 0:
            v = (x - x0_hook(x - t * v, t)) / t
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v, conditional, unconditional

    sigmas = schedule(scheduler, steps, sampler)
    if sampler not in NATIVE:
        return _comfy(sampler, velocity, x, sigmas.to(x.device), guidance, seed, callback)

    grid = sigmas.tolist()
    steps = len(grid) - 1
    for i, (t0, t1) in enumerate(zip(grid, grid[1:])):
        v = velocity(x, t0)[0]
        if NATIVE[sampler] == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1)[0])
        x = x + (t1 - t0) * v
        if callback:
            callback(i + 1, x)
    return x


def _flow_sampling():
    import comfy.model_sampling as ms

    class FlowSampling(ms.ModelSamplingDiscreteFlow, ms.CONST):
        """Rectified flow, shift 1: sigma = t, x0 = x - sigma * v."""

    return FlowSampling()


def _comfy(name, velocity, x, sigmas, guidance, seed, callback):
    from comfy.samplers import KSampler, sampler_object

    if name not in KSampler.SAMPLERS:
        raise ValueError(f"Unknown sampler: {name}")
    model_sampling = _flow_sampling()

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
