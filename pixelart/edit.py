"""Edits of an existing sprite with a new prompt: SDEdit and RF-Inversion.

sdedit: start from the input noised to t = strength, (1 - s) x_in + s eps, and sample down from there on the usual
grid cut to t <= s (s itself put in front when it falls between grid points), so a 30-step run at strength 0.7 takes
the last 21 steps. Higher strength changes more.

rf_inversion (Rout et al. 2024): first run the input forward from t = 0 to 1 with the source prompt (the empty
prompt unless one is connected), controlled toward the run's noise eps:
    dx/dt = u + gamma ((eps - x) / (1 - t) - u)
then sample back down with the new prompt, pulled toward the input for the first `eta_steps` steps:
    dx/dt = v + eta ((x - x_in) / t - v)
Where nothing changes the result keeps the input almost pixel for pixel; the prompt makes the edit. Research defaults
(Solstice Regular model, 30 Heun steps): eta 0.9 for the first 3 steps, gamma 0.5.

flowedit (Kulikov et al. 2024, written from the paper): no inversion. From t = n_max down the usual grid, each step
draws fresh noise n and moves the edit by the difference of the target and source prompts' velocities on a matched
pair of noisy states:
    z_src = (1 - t) x_in + t n,   z_tgt = z_src + (x_edit - x_in),   x_edit += dt (v(z_tgt, target) - v(z_src, source))
averaged over n_avg draws. Pixels the prompts agree on stay as they were; in the research (Regular, Turbo 10-step and
5-step) a sword became an axe with the rest of the knight pixel-identical, without the 5-step oversaturation of
RF-Inversion. Additions that need new silhouette (crowns, wings) are weaker than with RF-Inversion. Default n_max 0.8.
"""

import torch

from .sampling import native_step

MODES = ("rf_inversion", "sdedit", "flowedit")


def time_grid(steps, strength=1.0):
    full = torch.linspace(1, 0, steps + 1).tolist()
    if strength >= 1.0:
        return full
    if strength <= 0.0:
        return [0.0]
    kept = [t for t in full if t <= strength + 1e-9]
    if abs(kept[0] - strength) > 1e-6:
        kept = [float(strength)] + kept
    return kept


@torch.inference_mode()
def sample(backend, x_in, condition, uncondition, steps, guidance, seed, mode="rf_inversion", strength=0.7, eta=0.9,
           eta_steps=3, gamma=0.5, source=None, sampler="heun", callback=None, interrupt=lambda: None, x0_hook=None,
           n_max=0.8, n_avg=2):
    """x_in [B, 4, 32, 32] in model space -> the edited sprites. condition / uncondition / source batched like x_in."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if mode == "flowedit" and sampler not in ("euler", "heun"):
        raise ValueError("FlowEdit has its own fixed update; use checkpoint or select rf_inversion or sdedit for FireFlow")
    dev = backend.device
    x_in = x_in.to(dev)
    eps = torch.randn((1, *x_in.shape[1:]), generator=torch.Generator(device=dev).manual_seed(seed), device=dev)
    eps = eps.expand_as(x_in).clone()
    state = {"sc": None}

    def guided(x, t, cond=condition, sc=True):
        interrupt()
        sc = state["sc"] if sc else None
        v = backend.call(x, t, cond, guidance, sc)
        if not (backend.guided or guidance == 1.0 or t > 0.75 + 1e-5):
            vu = backend.call(x, t, uncondition, guidance, sc)
            v = vu + guidance * (v - vu)
        return v

    if mode == "flowedit":
        return _flowedit(backend, x_in, condition, uncondition, source, steps, guidance, seed, n_max, n_avg,
                         callback, guided)
    if mode == "sdedit":
        grid = time_grid(steps, strength)
        x = (1 - grid[0]) * x_in + grid[0] * eps
    else:
        grid = time_grid(steps)
        src = source if source is not None else uncondition
        up = grid[::-1]
        # Distilled models read the scale even without CFG. Match Solstice inversion for FireFlow.
        source_guidance = 1.0 if sampler == "fireflow" else guidance

        def forward(y, t):  # the source prompt's velocity, no CFG, controlled toward eps
            interrupt()
            u = backend.call(y, t, src, source_guidance, state["sc"])
            if backend.self_cond:
                state["sc"] = (y - t * u).clamp(-1, 1)
            return u if gamma == 0 or t >= 1 else u + gamma * ((eps - y) / (1 - t) - u)

        x = x_in.clone()
        midpoint = None
        for a, b in zip(up, up[1:]):
            x, midpoint = native_step(sampler, forward, x, a, b, midpoint, last=b == 1)
        state["sc"] = None

    def velocity(x, t):
        v = guided(x, t)
        if mode == "rf_inversion" and i < eta_steps and t > 0:
            v = v + eta * ((x - x_in) / t - v)
        if x0_hook is not None and t > 0:
            v = (x - x0_hook(x - t * v, t)) / t
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    midpoint = None
    for i, (t0, t1) in enumerate(zip(grid, grid[1:])):
        x, midpoint = native_step(sampler, velocity, x, t0, t1, midpoint, last=t1 == 0)
        if callback:
            callback(i + 1, x)
    return x


def _flowedit(backend, x_in, condition, uncondition, source, steps, guidance, seed, n_max, n_avg, callback, guided):
    """Euler down time_grid(steps, n_max); no self-conditioning input (each state is a fresh noisy pair)."""
    if source is None:
        raise ValueError("flowedit needs source_conditioning: the original sprite's prompt")
    grid = time_grid(steps, n_max)
    generator = torch.Generator(device=backend.device).manual_seed(seed)
    edit = x_in.clone()
    for i, (t0, t1) in enumerate(zip(grid, grid[1:])):
        dv = torch.zeros_like(edit)
        for _ in range(max(1, n_avg)):
            noise = torch.randn(x_in.shape, generator=generator, device=backend.device)
            z_src = (1 - t0) * x_in + t0 * noise
            z_tgt = z_src + (edit - x_in)
            dv += guided(z_tgt, t0, condition, False) - guided(z_src, t0, source, False)
        edit = edit + (t1 - t0) * dv / max(1, n_avg)
        if callback:
            callback(i + 1, edit)
    return edit
