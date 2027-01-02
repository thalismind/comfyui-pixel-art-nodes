"""Build the registry icon and banner and the Templates browser thumbnails from the example PNGs.

Every resize is a whole-number nearest-neighbour step, so each sprite pixel stays a square block.

    python scripts/registry_art.py
"""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"
DOCS = ROOT / "docs" / "registry"

THUMB = 576  # square thumbnail canvas
THUMB_MARGIN = 16
THUMB_BG = (196, 196, 200)
ICON_BG = (58, 82, 120)
BANNER_BG = (58, 82, 120)
JPEG_QUALITY = 95


def load(name):
    return Image.open(EXAMPLES / f"{name}.png").convert("RGBA")


def native(image, block, box=None):
    """Undo a block-times nearest upscale (optionally after cropping `box`)."""
    if box:
        image = image.crop(box)
    return image.resize((image.width // block, image.height // block), Image.NEAREST)


def scaled(image, factor):
    return image.resize((image.width * factor, image.height * factor), Image.NEAREST)


def panels(image, count):
    """Split a horizontal strip into `count` equal panels."""
    width = image.width // count
    return [image.crop((i * width, 0, (i + 1) * width, image.height)) for i in range(count)]


def grid(tiles, cols, gap=0):
    width, height = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGBA", (cols * width + (cols - 1) * gap, rows * height + (rows - 1) * gap))
    for i, tile in enumerate(tiles):
        out.alpha_composite(tile, ((i % cols) * (width + gap), (i // cols) * (height + gap)))
    return out


# Upscale factor of each example PNG (the rest are 8x).
BLOCKS = {"jungle-trees": 4, "seasons-village": 4, "knight-tall": 4, "outpaint-cottage": 4, "seasons-gradient": 4,
          "game-jam-kit": 4, "npc-crowd": 4, "upscale": 3, "sprite-48px": 4}


def thumb_content(name):
    image = load(name)
    if name in ("tileset", "tileset-compose"):
        return native(image, 3, (0, 0, 384, 384))  # the wrap-around sheet
    image = native(image, BLOCKS.get(name, 8))
    if name in ("palette", "shape-first", "idle-animation", "sprite-composite", "upscale", "sprite-48px"):
        return grid(panels(image, 4), 2)
    if name in ("recolour", "retexture"):  # source and first result, for the drawn sprite and the input picture
        return image.crop((0, 0, 64, 64))
    if name in ("controlnet", "controlnet-inpaint", "controlnet-two"):
        return grid(panels(image, 6)[:4], 2)  # the source, its map and two results
    if name == "controlnet-outline":  # the outline, its map, and the first result without and with the LoRA
        return grid([*panels(image.crop((0, 0, image.width, 32)), 6)[:3], panels(image.crop((0, 32, image.width, 64)), 6)[2]], 2)
    if name == "controlnet-rough":
        return grid(panels(image, 5)[:4], 2)  # the placeholder and three results
    if name == "seasons-gradient":
        return grid(panels(image, 8), 4)
    if name in ("turnaround", "enemy-tiers"):
        return grid(panels(image, 5), 3)
    if name == "game-jam-kit":
        return image.crop((0, 0, 160, 128))  # the first five cells of each row: hero, items, tiers, terrain
    if name == "npc-crowd":
        return image.crop((0, 0, 160, 160))  # the first five NPCs of the first five rows
    return image


def thumbnail(name):
    content = thumb_content(name)
    room = THUMB - 2 * THUMB_MARGIN
    factor = max(1, min(room // content.width, room // content.height))
    content = scaled(content, factor)
    canvas = Image.new("RGBA", (THUMB, THUMB), THUMB_BG + (255,))
    canvas.alpha_composite(content, ((THUMB - content.width) // 2, (THUMB - content.height) // 2))
    canvas.convert("RGB").save(EXAMPLES / f"{name}.jpg", quality=JPEG_QUALITY, subsampling=0)


def icon():
    chest = native(load("palette"), 8, (0, 0, 256, 256))  # the chest drawn with no palette
    size = 512
    sprite = scaled(chest, 14)
    canvas = Image.new("RGBA", (size, size), ICON_BG + (255,))
    canvas.alpha_composite(sprite, ((size - sprite.width) // 2, (size - sprite.height) // 2))
    canvas.convert("RGB").save(DOCS / "icon.png", optimize=True)


def banner():
    sprites = [
        native(load("solstice"), 8),
        native(load("edit-gradients"), 8, (256, 0, 512, 256)),
        native(load("edit"), 8, (256, 0, 512, 256)),
        native(load("lora"), 8),
        native(load("palette"), 8, (0, 0, 256, 256)),
        native(load("seasons-gradient"), 4, (384, 0, 512, 128)),
        native(load("outpaint-cottage"), 4, (128, 0, 256, 128)),
    ]
    factor, gap = 6, 32
    row = grid([scaled(s, factor) for s in sprites], len(sprites), gap)
    width, height = 1600, 400
    canvas = Image.new("RGBA", (width, height), BANNER_BG + (255,))
    canvas.alpha_composite(row, ((width - row.width) // 2, (height - row.height) // 2))
    canvas.convert("RGB").save(DOCS / "banner.png", optimize=True)


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    for path in sorted(EXAMPLES.glob("*.json")):
        thumbnail(path.stem)
    icon()
    banner()


if __name__ == "__main__":
    main()
