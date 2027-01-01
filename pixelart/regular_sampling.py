"""Fixed Solstice 62M 1.0 Regular profiles. No search or external profile files at runtime."""

import json
from pathlib import Path

import torch

from .a1111 import file_sha256

BNS = "pixel_art_bns"
FITTED = "pixel_art_fitted"
UNIFORM = "pixel_art_uniform"
CALLS = {9: 15, 11: 19}
TEACHER_SHA256 = "cef2731f5db023e5be5b1e8d8e72ba494abaa4b709bbb14e1bee16dc442514ef"
PRISM_SHA256 = "dd4ce8dc0d7c7227f653888d21e125d20dd59c825b74610136cbb9a08943ca2b"


class Prism60Condition(tuple):
    """Tag the existing (family, condition, empty) triple without changing its layout."""


def pinned_prism(name, source, weight_dtype):
    # A named installation can still contain older or locally replaced weights.
    return (name == "Solstice Prism 60M" and weight_dtype in ("default", "fp32")
            and file_sha256(Path(source) / "model.safetensors") == PRISM_SHA256)


def selected(solver, scheduler):
    return solver == BNS or scheduler == FITTED


def reject_profiles(solver, scheduler):
    if selected(solver, scheduler):
        raise ValueError("pixel_art_bns and pixel_art_fitted are only supported in Pixel Art Sampler")


def check_graph(model, conditioning, core_loops, cuda_graph, guides, palette):
    if (model.family != "Solstice" or model.path.suffix != ".safetensors" or model.adapters
            or model.controls or model.head is not None or model.flare is not None or core_loops or cuda_graph):
        raise ValueError("BNS/fitted needs Regular safetensors without LoRA, ControlNet, head or Flare; "
                         "set core_loops to 0 and cuda_graph off")
    if guides is not None or palette is not None:
        raise ValueError("BNS/fitted needs plain text to image; disconnect guides and palette")
    if not isinstance(conditioning, Prism60Condition):
        raise ValueError("BNS/fitted needs a direct prompt from the current Solstice Prism 60M "
                         "(default or fp32), not Prompt Blend or another encoder")
    if file_sha256(model.path) != TEACHER_SHA256:
        raise ValueError("BNS/fitted needs the original d62-1224 Regular (teacher) safetensors, not bf16 or fp8")


def check_settings(solver, scheduler, steps, shift):
    if solver not in (BNS, "pixel_art_euler") or scheduler not in (UNIFORM, FITTED):
        raise ValueError("Choose pixel_art_bns with pixel_art_uniform or pixel_art_fitted, "
                         "or explicitly choose pixel_art_euler with pixel_art_fitted")
    if type(steps) is not int or steps not in CALLS or shift != 1.0:
        raise ValueError("BNS/fitted needs 9 or 11 steps and shift 1")


def profile(solver, scheduler, steps, shift):
    """Read the matching grid and, for BNS only, its absolute rows. Never substitute another fit."""
    check_settings(solver, scheduler, steps, shift)
    name = "fitted" if scheduler == FITTED else "uniform"
    path = Path(__file__).with_name("regular_sampling.json")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))[str(steps)][name]
        times = record["timesteps"]
        rows = record["rows"] if solver == BNS else None
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid {steps}-step {solver} {name} profile; "
                         "choose a supported solver, scheduler and step count") from exc
    if (not isinstance(times, list) or len(times) != steps + 1 or times[0] != 1 or times[-1] != 0
            or any(type(t) not in (int, float) or not 0 <= t <= 1 for t in times)
            or not all(a > b for a, b in zip(times, times[1:]))
            or steps + sum(t <= 0.75 + 1e-5 for t in times[:-1]) != CALLS[steps]):
        raise ValueError("Invalid Regular timetable or CFG call count")
    grid = torch.tensor(times, dtype=torch.float32)
    if grid.tolist() != times or (scheduler == UNIFORM and not torch.equal(grid, torch.linspace(1, 0, steps + 1, dtype=torch.float32))):
        raise ValueError("Invalid Regular float32 grid")
    if solver == BNS:
        if not isinstance(rows, list) or len(rows) != steps - 1:
            raise ValueError("Expected one BNS row per nonterminal step")
        for i, row in enumerate(rows):
            if (not isinstance(row, list) or len(row) != i + 2
                    or any(type(c) not in (float, int) or not abs(c) <= torch.finfo(torch.float32).max for c in row)):
                raise ValueError(f"Invalid BNS row {i}")
    return grid, rows
