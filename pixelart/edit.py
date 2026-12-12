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
"""

import torch

MODES = ("rf_inversion", "sdedit")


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
           eta_steps=3, gamma=0.5, source=None, sampler="heun", callback=None, interrupt=lambda: None, x0_hook=None):
    """x_in [B, 4, 32, 32] in model space -> the edited sprites. condition / uncondition / source batched like x_in."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    dev = backend.device
    x_in = x_in.to(dev)
    eps = torch.randn((1, *x_in.shape[1:]), generator=torch.Generator(device=dev).manual_seed(seed), device=dev)
    eps = eps.expand_as(x_in).clone()
    heun = sampler == "heun"
    state = {"sc": None}

    def guided(x, t):
        interrupt()
        v = backend.call(x, t, condition, guidance, state["sc"])
        if not (backend.guided or guidance == 1.0 or t > 0.75 + 1e-5):
            vu = backend.call(x, t, uncondition, guidance, state["sc"])
            v = vu + guidance * (v - vu)
        return v

    if mode == "sdedit":
        grid = time_grid(steps, strength)
        x = (1 - grid[0]) * x_in + grid[0] * eps
    else:
        grid = time_grid(steps)
        src = source if source is not None else uncondition
        up = grid[::-1]

        def forward(y, t):  # the source prompt's velocity, no CFG, controlled toward eps
            interrupt()
            u = backend.call(y, t, src, guidance, state["sc"])
            if backend.self_cond:
                state["sc"] = (y - t * u).clamp(-1, 1)
            return u if gamma == 0 or t >= 1 else u + gamma * ((eps - y) / (1 - t) - u)

        x = x_in.clone()
        for i, (a, b) in enumerate(zip(up, up[1:])):
            f = forward(x, a)
            if heun and i < len(up) - 2:
                f = 0.5 * (f + forward(x + (b - a) * f, b))
            x = x + (b - a) * f
        state["sc"] = None

    def velocity(x, t, i):
        v = guided(x, t)
        if mode == "rf_inversion" and i < eta_steps and t > 0:
            v = v + eta * ((x - x_in) / t - v)
        if x0_hook is not None and t > 0:
            v = (x - x0_hook(x - t * v, t)) / t
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    n = len(grid) - 1
    for i, (t0, t1) in enumerate(zip(grid, grid[1:])):
        v = velocity(x, t0, i)
        if heun and i < n - 1:
            v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1, i))
        x = x + (t1 - t0) * v
        if callback:
            callback(i + 1, x)
    return x
