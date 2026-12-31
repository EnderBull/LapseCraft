"""Small mathematical fixtures. No camera folder or network access."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageCms

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache" / "validation"
D65 = np.array([[3.2404542, -1.5371385, -0.4985314],
                [-0.969266, 1.8760108, 0.041556],
                [0.0556434, -0.2040259, 1.0572252]])
CALIBRATION = np.diag([0.5, 1.0, 0.625]) @ D65
NEUTRALS = [(4, 8, 5), (5, 8, 4), (4, 8, 5), (3, 8, 6), (4, 8, 5)]
WIDTH, HEIGHT = 528, 96
BLACK, WHITE = 512, 16383


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text("utf-8"))


def record(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Refusing to replace different evidence: {path}")
        return
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def cache_dir(label):
    target = CACHE / label
    if not target.resolve().is_relative_to(ROOT):
        raise ValueError("Cache outside project")
    target.mkdir(parents=True, exist_ok=True)
    return target


def sensor(i):
    """A linear neutral ramp and six patches, with a sensor border."""
    reference = np.broadcast_to(np.linspace(.04, .88, WIDTH)[None, :, None],
                                (HEIGHT, WIDTH, 3)).copy()
    colors = [[.7, .1, .1], [.1, .7, .1], [.1, .1, .7],
              [.5, .5, .1], [.1, .5, .5], [.5, .1, .5]]
    for c, patch in enumerate(colors):
        reference[48:, c * 88:(c + 1) * 88, :] = patch
    measured = reference * (np.asarray(NEUTRALS[i]) / 8)
    data = np.full((HEIGHT + 8, WIDTH + 16), BLACK, dtype="<u2")
    area = data[4:-4, 8:-8]
    for y, x, c in [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 2)]:
        area[y::2, x::2] = np.rint(BLACK + (WHITE - BLACK) * measured[y::2, x::2, c])
    return data, reference


def dng(i, case="normal"):
    frame, _ = sensor(i)
    # IFD0 has an unrelated magenta thumbnail. Only the SubIFD is a RAW image.
    rational = tuple(v for n in CALIBRATION.flat for v in (int(round(n * 10**7)), 10**7))
    root = [
        (271, "s", 0, "LapseCraft", False), (272, "s", 0, "Synthetic R1", False),
        (274, "H", 1, 1, False), (50706, "B", 4, (1, 4, 0, 0), False),
        (50707, "B", 4, (1, 3, 0, 0), False), (50708, "s", 0, "LapseCraft R1", False),
        (50721, "2i", 9, rational, False), (50778, "H", 1, 21, False),
    ]
    if case not in ("missing", "xy"):
        a, b, c = NEUTRALS[i]
        root.append((50728, "2I", 3, (0 if case == "zero" else a, 8, b, 8, c, 8), False))
    if case in ("xy", "conflict"):
        root.append((50729, "2I", 2, (3127, 10000, 3290, 10000), False))
    raw = [
        (33421, "H", 2, (2, 2), False), (33422, "B", 4, (0, 1, 1, 2), False),
        (50710, "B", 3, (0, 1, 2), False), (50711, "H", 1, 1, False),
        (50713, "H", 2, (1, 1), False), (50714, "H", 1, BLACK, False),
        (50717, "I", 1, WHITE, False),
        (50829, "I", 4, (4, 8, HEIGHT + 4, WIDTH + 8), False),
    ]
    if case == "opcode":
        raw.append((51008, "B", 4, bytes(4), False))
    buf = io.BytesIO()
    with tifffile.TiffWriter(buf, byteorder="<") as tif:
        tif.write(np.full((24, 32, 3), [255, 0, 255], np.uint8), photometric="rgb",
                  subfiletype=1, subifds=1, metadata=None, extratags=root,
                  datetime=f"2026:01:01 12:00:{i:02d}")
        tif.write(frame, photometric=32803, subfiletype=0, metadata=None, extratags=raw)
    return buf.getvalue()


def jpeg(i):
    # Fixed exposure, independent JPEGs. The scene contains vertical and diagonal edges.
    y, x = np.mgrid[:144, :256]
    u = x - 2 * i
    planes = [35 + (u % 140), 55 + y, 185 - y // 3]
    grid = (u > 55) & (u < 161) & (y > 30)
    rgb = np.stack(planes, axis=2).astype(np.uint8)
    rgb[grid] = [180, 150, 120]
    rgb[grid & (u % 13 < 7) & (y % 16 < 10)] = [38, 61, 82]
    rgb[(u + y > 142) & (u + y < 146)] = [237, 219, 194]
    rgb[(u % 21 < 3) & (y > 103)] = [27, 26, 24]
    rgb[6:21, 6:35] = [220, 54, 23]
    tags = Image.Exif()
    tags[274] = 6 if i % 2 else 1
    tags[306] = f"2026:01:01 12:10:{i:02d}"
    if tags[274] == 6:
        rgb = np.rot90(rgb)
    profile = {}
    if i % 2:
        icc = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
        icc[24:36] = bytes.fromhex("07ea00010001000000000000")  # freeze creation date
        profile["icc_profile"] = bytes(icc)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=98, subsampling=0, exif=tags, **profile)
    return buf.getvalue()


def fixtures():
    recipe = sha(Path(__file__).read_bytes() + (ROOT / "tools/requirements.txt").read_bytes())
    folder = cache_dir("inputs-" + recipe[:16])
    manifest = folder / "sources.json"
    if manifest.exists():
        expected = read_json(manifest)
        if expected["recipe"] != recipe:
            raise RuntimeError("Source generator changed")
        for name, h in expected["inputs"].items():
            if not (folder / name).resolve().is_relative_to(folder) or sha((folder / name).read_bytes()) != h:
                raise RuntimeError(f"Changed input {name}")
        return folder
    files = {}
    for subdir in ("R1", "R2", "errors"):
        (folder / subdir).mkdir()
    for i in range(5):
        files[f"R1/raw{i+8}.dng"] = dng(i, "xy" if i == 2 else "normal")
    for i in range(9):
        files[f"R2/shot{i+8}.jpg"] = jpeg(i)
    for case in ("zero", "conflict", "missing", "opcode"):
        files[f"errors/{case}.dng"] = dng(0, case)
    files["errors/truncated.dng"] = files["R1/raw8.dng"][:-1024]
    files["errors/broken.jpg"] = b"Invalid JPEG"
    files["errors/valid.jpg"] = files["R2/shot8.jpg"]
    for name, payload in files.items():
        with (folder / name).open("xb") as stream:
            stream.write(payload)
    record(manifest, {"recipe": recipe, "inputs": {k: sha(v) for k, v in files.items()}})
    return folder


if __name__ == "__main__":
    print(fixtures())
