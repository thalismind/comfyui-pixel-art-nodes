"""A1111 / Forge ``parameters`` PNG metadata for Pixel Art Save Image and Pixel Art Preview Image.

The text chunk AUTOMATIC1111 and Forge write and read back in PNG Info, and that Civitai reads to link an uploaded
image to its model and LoRA files, in the same layout as Solstice 62M's generate.py:

    <prompt> <lora:name:strength>
    Steps: 20, Sampler: Euler, CFG scale: 4.0, Seed: 0, Size: 32x32, Model hash: 0123456789, Model: ...,
    Lora hashes: "name: 0123456789", Text encoder: prism-60m, Version: solstice-62m d62-1224

Hashes are AutoV2: the first 10 hex characters of the SHA-256 of the whole file, the short hash A1111 shows for
checkpoints and one of the hashes Civitai stores for every uploaded file. Civitai only reads the chunk when it has
``Steps:``, and only links a model when both ``Model`` and ``Model hash`` are present. Names are file names (with
the release folder), never paths, user names or hosts.

The settings come from the workflow ComfyUI runs (its API graph, the same one it stores in the ``prompt`` chunk):
the save node's images are traced back to the nearest Pixel Art sampler, and from there to its model chain (model
picker or loader, LoRAs) and its prompt.
"""

import hashlib
import json
import re
import threading
from pathlib import Path

A1111_SAMPLERS = {
    "euler": "Euler", "heun": "Heun", "fireflow": "FireFlow", "bns": "BNS",
    "pixel_art_bns": "BNS",
    "pixel_art_euler": "Euler", "pixel_art_heun": "Heun", "pixel_art_fireflow": "FireFlow",
}
_RELEASE_DIR = re.compile(r"^[a-z]+\d+-\d{4}")  # d62-1224, l62-1204, s80-1201-100k, ...
_LORA_TAG_NAME = re.compile(r"^[a-zA-Z0-9_.-]+$")  # what Civitai's <lora:name:weight> pattern accepts
_HASH_MEMO = {}  # (absolute path, size, mtime_ns) -> SHA-256, for this process
_LOCK = threading.Lock()
# Text encoder menu labels and repo ids -> generate.py's --text-encoder aliases
ENCODER_ALIASES = {
    "": "t5gemma",
    "Solstice (HF cache)": "t5gemma",
    "google/t5gemma-2b-2b-ul2": "t5gemma",
    "Solstice Prism 60M": "prism-60m",
    "Solstice Prism 140M": "prism-140m",
    "Solstice T5Gemma-2b fp8": "t5gemma-fp8",
    "Solstice Prism 60M fp8": "prism-60m-fp8",
    "Solstice Prism 140M fp8": "prism-140m-fp8",
    "ThalisAI/solstice-prism-60m-t5gemma2b": "prism-60m",
    "ThalisAI/solstice-prism-140m-t5gemma2b": "prism-140m",
    "ThalisAI/solstice-t5gemma-2b-encoder-fp8": "t5gemma-fp8",
    "ThalisAI/solstice-prism-60m-t5gemma2b-fp8": "prism-60m-fp8",
    "ThalisAI/solstice-prism-140m-t5gemma2b-fp8": "prism-140m-fp8",
    "Nyx (HF cache)": "siglip",
}


def default_cache():
    """The hash cache: a JSON file in ComfyUI's user folder (local only; nothing from it goes into images)."""
    import folder_paths

    return Path(folder_paths.get_user_directory()) / "pixel_art" / "file-hashes.json"


def _read_cache(cache):
    """The cached entries, {} when the file is missing or unreadable."""
    file = Path(cache)
    try:
        entries = json.loads(file.read_text())
    except (OSError, ValueError):
        return {}
    return entries if isinstance(entries, dict) else {}


def file_sha256(path, cache="default"):
    """SHA-256 (hex) of a whole file, cached by absolute path, size and modification time so each file is read
    once. cache=None skips the cache file (the in-process memo still applies)."""
    if cache == "default":
        cache = default_cache()
    path = Path(path)
    st = path.stat()
    key = str(path.resolve())
    memo = (key, st.st_size, st.st_mtime_ns)
    if memo in _HASH_MEMO:
        return _HASH_MEMO[memo]
    if cache is not None:
        hit = _read_cache(cache).get(key)
        if isinstance(hit, dict) and hit.get("size") == st.st_size and hit.get("mtime_ns") == st.st_mtime_ns:
            _HASH_MEMO[memo] = hit["sha256"]
            return hit["sha256"]
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    sha = digest.hexdigest()
    _HASH_MEMO[memo] = sha
    if cache is not None:
        with _LOCK:
            entries = _read_cache(cache)
            entries[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": sha}
            try:
                cache = Path(cache)
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(cache.name + ".tmp")
                tmp.write_text(json.dumps(entries, indent=1))
                tmp.replace(cache)
            except OSError:
                pass  # a read-only folder only costs a re-hash next time
    return sha


def autov2(path, cache="default"):
    """Civitai's AutoV2 hash (A1111's short checkpoint hash): the first 10 hex characters of the file's SHA-256."""
    return file_sha256(path, cache)[:10]


def _try_autov2(path, cache):
    """AutoV2, or None when the file cannot be read (a model not downloaded yet, a removed file): the image is
    still saved, with the name and without the hash."""
    try:
        return autov2(path, cache)
    except OSError:
        return None


def _safe_name(text):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(text)).strip("_") or "model"


def model_name(path):
    """A display name from the file name and its release folder, never the path: pytorch/d62-1224/teacher.safetensors
    -> d62-1224-teacher, onnx/d62-1224/student-20-step/bf16w.onnx -> d62-1224-student-20-step-bf16w. A file
    outside a release folder is named by its stem."""
    path = Path(path)
    parts = list(path.parent.parts)
    for i in range(len(parts) - 1, -1, -1):
        if _RELEASE_DIR.match(parts[i]) and len(parts) - i <= 3:
            return _safe_name("-".join(parts[i:] + [path.stem]))
    return _safe_name(path.stem)


def release_of(path):
    """The release folder a file sits in (d62-1224), or None."""
    return next((p for p in reversed(Path(path).parent.parts) if _RELEASE_DIR.match(p)), None)


def text_encoder_name(name):
    """generate.py's alias for a text encoder menu label or repo id, else the last part of a folder (no paths)."""
    name = str(name or "")
    if name in ENCODER_ALIASES:
        return ENCODER_ALIASES[name]
    return _safe_name(name.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1])


def a1111_quote(value):
    """A1111's quote(): JSON-quote a value holding a comma, colon, quote or newline."""
    value = str(value)
    return json.dumps(value, ensure_ascii=False) if re.search(r'[,\n:"]', value) else value


def a1111_parameters(prompt, *, steps, sampler, guidance, seed, checkpoint=None, loras=(), size=(32, 32),
                     negative=None, denoise=None, text_encoder=None, extra=None, family="Solstice",
                     hash_cache="default"):
    """The A1111 infotext for one image. loras: (path, strength) pairs; extra: more (key, value) details.

    LoRAs go into `Lora hashes` (name: AutoV2), which is what Civitai links by, and as <lora:name:strength> tags at
    the end of the prompt line, as A1111 writes them (a negative strength gets no tag, since Civitai's pattern cannot
    express one). A checkpoint or LoRA that is not on disk keeps its name and has no hash."""
    sampler_name = A1111_SAMPLERS.get(str(sampler).lower(), str(sampler).title())
    prompt = " ".join(str(prompt).split())
    tags, lora_hashes = [], []
    for path, strength in loras:
        name = _safe_name(Path(path).stem)
        digest = _try_autov2(path, hash_cache)
        if digest:
            lora_hashes.append(f"{name.replace(':', '').replace(',', '')}: {digest}")
        if strength is not None and strength >= 0 and _LORA_TAG_NAME.match(name):
            tags.append(f"<lora:{name}:{strength:g}>")
    details = [("Steps", int(steps)), ("Sampler", sampler_name), ("CFG scale", str(float(guidance))),
               ("Seed", int(seed)), ("Size", f"{size[0]}x{size[1]}")]
    if checkpoint is not None:
        digest = _try_autov2(checkpoint, hash_cache)
        details += ([("Model hash", digest)] if digest else []) + [("Model", model_name(checkpoint))]
    if denoise is not None:
        details.append(("Denoising strength", str(float(denoise))))
    if lora_hashes:
        details.append(("Lora hashes", ", ".join(lora_hashes)))
    if text_encoder is not None:
        details.append(("Text encoder", text_encoder_name(text_encoder)))
    details += list(extra or ())
    if family == "Nyx":
        details.append(("Version", "nyx-image-36m"))
    else:
        release = release_of(checkpoint) if checkpoint is not None else None
        details.append(("Version", f"solstice-62m {release}" if release else "solstice-62m"))
    lines = [" ".join([prompt] + tags)]
    if negative:
        lines.append(f"Negative prompt: {' '.join(str(negative).split())}")
    lines.append(", ".join(f"{k}: {a1111_quote(v)}" for k, v in details))
    return "\n".join(lines)


def parse_a1111_parameters(text):
    """Infotext -> {"prompt", "negative_prompt", details...}; nested `Lora hashes` come back as a dict. A small
    reader in the style of A1111's parse_generation_parameters, for tests and checks."""
    lines = text.strip().split("\n")
    details_line = lines.pop() if lines and lines[-1].startswith("Steps: ") else ""
    prompt, negative, in_negative = [], [], False
    for line in lines:
        if line.startswith("Negative prompt:"):
            in_negative, line = True, line[len("Negative prompt:"):].strip()
        (negative if in_negative else prompt).append(line)
    out = {"prompt": "\n".join(prompt), "negative_prompt": "\n".join(negative)}
    for key, value in re.findall(r'\s*(\w[\w \-/]+):\s*("(?:\\.|[^\\"])+"|[^,]*)(?:,|$)', details_line):
        value = value.strip()
        if value.startswith('"'):
            value = json.loads(value)
        if key.strip() == "Lora hashes":
            value = dict(item.split(": ", 1) for item in value.split(", ") if ": " in item)
        out[key.strip()] = value
    return out


# ---------------------------------------------------------------- settings from the workflow graph


def _link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], (str, int)) \
        and isinstance(value[1], int)


def _value(graph, value, depth=0):
    """A literal input, or the value of a primitive node a link points at (its only literal input); else None."""
    if not _link(value):
        return value
    node = graph.get(str(value[0]))
    if node is None or depth > 8:
        return None
    inputs = node.get("inputs", {})
    for name in ("value", "text", "string", "seed", "int", "float"):
        if name in inputs:
            return _value(graph, inputs[name], depth + 1)
    literals = [v for v in inputs.values() if not _link(v)]
    return literals[0] if len(literals) == 1 else None


def _is_sampler(node):
    inputs = node.get("inputs", {})
    return _link(inputs.get("model")) and _link(inputs.get("conditioning")) and "seed" in inputs


def find_sampler(graph, start):
    """The id of the nearest Pixel Art sampler upstream of a link (breadth first), or None."""
    seen, queue = set(), [start]
    while queue and len(seen) < 256:
        node_id = str(queue.pop(0)[0])
        if node_id in seen or node_id not in graph:
            continue
        seen.add(node_id)
        node = graph[node_id]
        if _is_sampler(node):
            return node_id
        queue.extend(v for v in node.get("inputs", {}).values() if _link(v))
    return None


def model_chain(graph, link, resolve_model, resolve_lora):
    """(family, checkpoint path or None, [(lora path, strength)]) for a PIXEL_MODEL link, LoRAs in the order they
    are applied. resolve_model(class_type, inputs) and resolve_lora(name) turn menu choices into paths."""
    loras = []
    for _ in range(64):
        if not _link(link) or str(link[0]) not in graph:
            break
        node = graph[str(link[0])]
        kind, inputs = node.get("class_type", ""), node.get("inputs", {})
        if kind == "PixelArtAdapter":
            path = resolve_lora(_value(graph, inputs.get("adapter")))
            if path is not None:
                loras.insert(0, (path, float(_value(graph, inputs.get("strength")) or 0)))
        if kind in ("PixelArtModelPicker", "PixelArtLoader"):
            literal = {k: _value(graph, v) for k, v in inputs.items()}
            return literal.get("family") or "Solstice", resolve_model(kind, literal), loras
        link = inputs.get("model")
    return "Solstice", None, loras


def prompt_of(graph, link):
    """(prompt text, text encoder label) for a PIXEL_CONDITION link; (None, None) if no prompt node is found."""
    seen, queue = set(), [link]
    while queue and len(seen) < 64:
        node_id = str(queue.pop(0)[0])
        if node_id in seen or node_id not in graph:
            continue
        seen.add(node_id)
        node = graph[node_id]
        inputs = node.get("inputs", {})
        prompt = _value(graph, inputs.get("prompt"))
        if isinstance(prompt, str):
            if _link(inputs.get("clip")):  # Pixel Art Text Encode: the encoder is its Text Encoder Loader's choice
                loader = graph.get(str(inputs["clip"][0]), {}).get("inputs", {})
                return prompt, _value(graph, loader.get("encoder"))
            return prompt, _value(graph, inputs.get("encoder_path")) or ""
        # Prompt Blend and other condition nodes: follow their condition inputs (the first, start, first)
        queue.extend(v for v in inputs.values() if _link(v))
    return None, None


def checkpoint_defaults(path, catalog):
    """(steps, sampler) a checkpoint runs with when the sampler says 0 / checkpoint, as the backends pick them."""
    path = Path(path)
    if path.suffix == ".onnx":
        keys = ["onnx/" + "/".join(path.parts[-3:])]
    else:  # pytorch/<release>/<precision>/<variant> (bf16, fp8), then pytorch/<release>/<variant>
        keys = ["pytorch/" + "/".join(path.parts[-n:]) for n in (3, 2)]
    for key in keys:
        if key in catalog:
            return tuple(catalog[key])
    if path.suffix == ".safetensors" and path.is_file():
        try:
            from safetensors import safe_open

            with safe_open(str(path), framework="pt") as f:
                meta = f.metadata() or {}
            if meta.get("sampling_steps") and int(meta["sampling_steps"]):
                sampler = "euler" if meta.get("guidance_distilled") == "true" else meta.get("sampler", "euler")
                return int(meta["sampling_steps"]), sampler
        except Exception:  # an unreadable header: the infotext is skipped, the image is still saved
            pass
    return None, None


def graph_parameters(graph, save_id, count, size, resolve_model, resolve_lora, catalog, hash_cache="default"):
    """One infotext per saved image (count of them) for the save node `save_id` of an API graph, or Nones when no
    Pixel Art sampler feeds it. Row i of a batch_size > 1 sampler is drawn from seed + i, as the sampler does."""
    save = graph.get(str(save_id)) if graph else None
    images = save.get("inputs", {}).get("images") if save else None
    sampler_id = find_sampler(graph, images) if _link(images) else None
    if sampler_id is None:
        return [None] * count
    inputs = graph[sampler_id]["inputs"]
    family, checkpoint, loras = model_chain(graph, inputs["model"], resolve_model, resolve_lora)
    prompt, encoder = prompt_of(graph, inputs["conditioning"])
    seed = _value(graph, inputs.get("seed"))
    steps = _value(graph, inputs.get("steps")) or 0
    solver = _value(graph, inputs.get("solver")) or "checkpoint"
    guidance = _value(graph, inputs.get("guidance"))
    default_steps, default_sampler = checkpoint_defaults(checkpoint, catalog) if checkpoint else (None, None)
    steps = steps or default_steps
    sampler = default_sampler if solver == "checkpoint" else solver
    if prompt is None or seed is None or not steps or sampler is None or guidance is None:
        return [None] * count
    batch = _value(graph, inputs.get("batch_size")) or 1
    extra = []
    scheduler = _value(graph, inputs.get("scheduler", "pixel_art_uniform"))
    if scheduler == "pixel_art_fitted" or (solver == "pixel_art_bns" and scheduler == "pixel_art_uniform"):
        extra.append(("Scheduler", scheduler.removeprefix("pixel_art_")))
    if graph[sampler_id].get("class_type") == "PixelArtLargeSampler":
        method = _value(graph, inputs.get("method"))
        extra.append(("Method", method))
        if method != "direct":
            extra.append(("Switch level", _value(graph, inputs.get("switch_level"))))
        if _link(inputs.get("image")) and batch == 1:
            batch = count  # one sprite per image, image i from seed + i
    return [
        a1111_parameters(
            prompt, steps=steps, sampler=sampler, guidance=guidance,
            seed=int(seed) + (i if batch > 1 and count == batch else 0), checkpoint=checkpoint, loras=loras,
            size=size, text_encoder=encoder, extra=extra, family=family, hash_cache=hash_cache,
        )
        for i in range(count)
    ]
