"""Adapted from Solstice generate.py: interrupt and progress hooks."""

import torch


@torch.inference_mode()
def sample(
    backend,
    condition,
    uncondition,
    steps,
    guidance,
    seed,
    sampler="euler",
    callback=None,
    interrupt=lambda: None,
):
    """Integrate from t = 1 to 0 on a uniform grid.

    euler: one evaluation per step. heun: two per step (the second at the Euler predictor's
    endpoint), except the last step, which is an Euler step to t = 0; 2 * steps - 1 evaluations.
    Teachers get classifier-free guidance on t <= 0.75. A self-conditioning model gets the previous
    evaluation's x0 estimate (x - t * v).clamp(-1, 1) from the guided velocity, zeros at the first;
    within a Heun step the second evaluation sees the first one's estimate.
    """
    generator = torch.Generator(device=backend.device).manual_seed(seed)
    x = torch.randn((1, 4, 32, 32), generator=generator, device=backend.device)
    schedule = torch.linspace(1, 0, steps + 1).tolist()
    state = {
        "sc": None
    }  # self-conditioning input: the previous evaluation's x0 estimate

    def velocity(x, t):
        interrupt()
        conditional = backend.call(x, t, condition, guidance, state["sc"])
        if backend.guided or guidance == 1.0 or t > 0.75 + 1e-5:
            v = conditional
        else:
            unconditional = backend.call(x, t, uncondition, guidance, state["sc"])
            v = unconditional + guidance * (conditional - unconditional)
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    for i, (t0, t1) in enumerate(zip(schedule, schedule[1:])):
        v = velocity(x, t0)
        if sampler == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1))
        x = x + (t1 - t0) * v
        if callback:
            callback(i + 1, x)
    return x
