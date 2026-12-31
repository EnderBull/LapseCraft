"""Cross-check the Rust lab with independent readers on synthetic inputs only."""
import json
import subprocess
import sys

import cv2
import numpy as np
import rawpy
import tifffile
from PIL import Image, ImageOps

from fixtures import (BLACK, CALIBRATION, HEIGHT, NEUTRALS, ROOT, WHITE, WIDTH,
                      cache_dir, fixtures, read_json, record, sensor, sha)

LAB = ROOT / ".cache/target/debug" / ("lapsecraft-lab.exe" if sys.platform == "win32" else "lapsecraft-lab")
GRADE = ROOT / "tools/grade.json"


def run(*args, succeeds=True):
    p = subprocess.run([LAB, *map(str, args)], capture_output=True, encoding="utf-8")
    if (p.returncode == 0) != succeeds:
        raise AssertionError(f"{args} returned {p.returncode}\n{p.stderr}\n{p.stdout}")
    return [json.loads(line) for line in p.stdout.splitlines()]


def check_raw(folder, scans):
    lib_gains = []
    assert len(scans) == len(NEUTRALS)
    for i, scan in enumerate(scans):
        assert scan["file"] == f"raw{i+8}.dng" and scan["index"] == i
        path = folder / scan["file"]
        f = scan["frame"]
        assert f["date_source"] == "DateTime" and f["date"].endswith(f"12:00:{i:02d}")
        expected = sensor(i)[0]
        with tifffile.TiffFile(path) as t:
            root = t.pages[0]
            assert root.shape == (24, 32, 3)
            assert f["root_ifd"] == root.offset and f["raw_ifd"] == root.pages[0].offset
            assert np.array_equal(root.pages[0].asarray(), expected)
        with rawpy.imread(str(path)) as raw:
            assert np.array_equal(raw.raw_image, expected)
            assert np.array_equal(raw.raw_image_visible, expected[4:-4, 8:-8])
            assert raw.black_level_per_channel == [BLACK] * 4 and raw.white_level == WHITE
            lib_gains.append(raw.camera_whitebalance[:3])
        assert f["sensor_u16le_sha256"] == sha(expected.tobytes())
        assert f["active_tlbr"] == [4, 8, 100, 536]
        assert f["output_size"] == [WIDTH, HEIGHT] and f["orientation"] == 1
        assert f["black"] == BLACK and f["white"] == WHITE and f["cfa"] == [0, 1, 1, 2]
        assert f["bits"] == 16 and f["compression"] == 1
        if i == 2:
            assert f["wb"]["source"].startswith("AsShotWhiteXY")
            xy = [.3127, .329]
            neutral = CALIBRATION @ np.array([xy[0], xy[1], 1 - sum(xy)])
        else:
            assert f["wb"]["source"] == "AsShotNeutral"
            neutral = np.asarray(NEUTRALS[i]) / 8
            np.testing.assert_allclose(lib_gains[i], 1 / neutral, atol=1e-6)
        np.testing.assert_allclose(f["wb"]["gain"], neutral[1] / neutral, atol=1e-6)
    return lib_gains


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    assert bgr is not None and bgr.dtype == np.uint16 and bgr.shape[2] == 3
    with Image.open(path) as png:
        assert png.info["srgb"] == 1
    return bgr[:, :, ::-1].copy()


def render(src, recipe, dst, count):
    # First creation exercises a process boundary. Replays keep all old evidence.
    args = ["render", src, recipe, dst]
    if not dst.exists():
        stopped, = run(*args, "--stop-after", 2)
        assert stopped["frames"] == 2 and not stopped["complete"]
        assert not (dst / "complete.json").exists()
        assert len(list(dst.glob("*.png"))) == 2
    already = len(list(dst.glob("*.png")))
    result, = run(*args)
    assert result["reused"] == already and result["complete"] and result["frames"] == count
    expected = read_json(dst / "complete.json")["png_sha256"]
    frames = sorted(dst.glob("*.png"))
    assert [p.name for p in frames] == [f"{i:06}.png" for i in range(count)]
    timestamps = [p.stat().st_mtime_ns for p in frames]
    replay, = run(*args)
    assert replay["reused"] == count
    assert [p.stat().st_mtime_ns for p in frames] == timestamps
    assert [sha(p.read_bytes()) for p in frames] == expected
    return [read_rgb(p) for p in frames]


def check_reference(pngs, graded):
    # Compare non-edge areas with the known light levels *before* mosaic sampling.
    errors = []
    for i, rgb in enumerate(pngs):
        assert rgb.shape == (HEIGHT, WIDTH, 3)
        linear = sensor(i)[1]
        codes = np.rint((1.055 * linear ** (1 / 2.4) - .055) * 65535)
        sample = np.s_[4:44, 2:-2, :]
        patches = np.s_[70, 44::88, :]
        errors.append(max(float(np.max(abs(rgb[k] - codes[k]))) for k in (sample, patches)))
        assert len(np.unique(rgb[20, :, 1])) == WIDTH
    assert max(errors) < 32, errors
    # Independently evaluate the grade on all six patch interiors.
    recipe = read_json(GRADE)
    for i, (before, after) in enumerate(zip(pngs, graded)):
        def at(keys):
            return np.interp(i, *zip(*keys)) if keys else 0
        rgb = ((before[70, 44::88] / 65535 + .055) / 1.055) ** 2.4
        rgb *= 2 ** (at(recipe["ev"]) + np.array(list(map(at, recipe["wb_stops"]))))
        neutral = rgb.mean(axis=1, keepdims=True)
        expected = np.broadcast_to(neutral, rgb.shape).copy()
        for c in range(3):
            axis = np.ones(3) / np.sqrt(3)
            basis = np.eye(3)[c] - 1/3
            angle = np.deg2rad(at(recipe["hue_degrees"][c]))
            delta = basis * np.cos(angle) + np.cross(axis, basis) * np.sin(angle)
            expected += (rgb[:, c:c+1] - neutral) * delta * (1 + at(recipe["saturation_delta"][c]))
        expected = np.clip(expected, 0, 1)
        codes = np.where(expected <= .0031308, 12.92 * expected, 1.055 * expected ** (1/2.4) - .055)
        np.testing.assert_allclose(after[70, 44::88], codes * 65535, atol=6)
    return errors


def check_jpeg(src, scans, pngs):
    assert len(scans) == 9
    errors = []
    for i, (row, png) in enumerate(zip(scans, pngs)):
        assert row["file"] == f"shot{i+8}.jpg"
        f = row["frame"]
        assert f["date_source"] == "DateTime" and f["date"].endswith(f"12:10:{i:02d}")
        assert f["wb"]["source"] == "baked JPEG"
        assert f["orientation"] == (6 if i % 2 else 1)
        assert f["profile"]["source"] == ("embedded ICC" if i % 2 else "assumed sRGB")
        with Image.open(src / row["file"]) as ref:
            rgb = np.asarray(ImageOps.exif_transpose(ref).convert("RGB"))
        assert png.shape == rgb.shape == (144, 256, 3)
        errors.append(round(float(np.mean(abs(png / 257 - rgb))), 5))
    assert max(errors) < 1, errors
    return errors


def check_failures(src, out, identity):
    cases = run("scan", src / "errors", succeeds=False)
    errors = {entry["file"]: entry["error"] for entry in cases if "error" in entry}
    assert len(cases) == 7 and len(errors) == 6 and "valid.jpg" not in errors
    for key, phrase in [("conflict", "conflicting"), ("missing", "missing shot"),
                        ("zero", "invalid camera"), ("opcode", "OpcodeList1"),
                        ("truncated", "EOF")]:
        assert phrase in errors[f"{key}.dng"], errors
    run("render", src / "errors", identity, out / "mixed", succeeds=False)
    assert not (out / "mixed").exists()
    run("render", src / "R1", identity, src / "R1" / "unsafe", succeeds=False)
    assert not (src / "R1" / "unsafe").exists()
    # New file appears after the job has been frozen. Never touch it.
    conflict = out / "conflict"
    if not conflict.exists():
        run("render", src / "R2", identity, conflict, "--stop-after", 0)
        with (conflict / "000000.png").open("xb") as writer:
            writer.write(b"existing output")
    run("render", src / "R2", identity, conflict, succeeds=False)
    assert (conflict / "000000.png").read_bytes() == b"existing output"
    assert not (conflict / "complete.json").exists()
    # A frame with a valid receipt but wrong bytes must never count as a hit.
    damaged = out / "damaged"
    if not damaged.exists():
        run("render", src / "R2", identity, damaged, "--stop-after", 0)
        receipt = read_json(out / "R2/.state/000000.json")
        record(damaged / ".state/000000.json", receipt)
        with (damaged / "000000.png").open("xb") as writer:
            writer.write(b"wrong pixels")
    run("render", src / "R2", identity, damaged, succeeds=False)
    assert (damaged / "000000.png").read_bytes() == b"wrong pixels"
    assert not (damaged / "complete.json").exists()
    # Different recipes cannot reuse or replace a previous job.
    run("render", src / "R1", GRADE, out / "R1", succeeds=False)
    run("render", src / "R2", identity, out / "R1", succeeds=False)
    return sorted(errors)


def validate():
    if not __debug__:
        raise RuntimeError("Run without -O: assertions are required")
    src = fixtures()
    key = sha(LAB.read_bytes() + (src / "sources.json").read_bytes() + GRADE.read_bytes())
    out = cache_dir("run-" + key[:16])
    identity = out / "identity.json"
    record(identity, {})
    r1 = run("scan", src / "R1")
    r2 = run("scan", src / "R2")
    gains = check_raw(src / "R1", r1)
    base = render(src / "R1", identity, out / "R1", 5)
    edited = render(src / "R1", GRADE, out / "R1-grade", 5)
    jpeg = render(src / "R2", identity, out / "R2", 9)
    negatives = check_failures(src, out, identity)
    assert fixtures() == src  # recheck every input digest after all operations
    report = {
        "engine": sha(LAB.read_bytes()), "LibRaw": list(rawpy.libraw_version),
        "rawpy": rawpy.__version__, "tifffile": tifffile.__version__,
        "R1_samples": sum(sensor(i)[0].size for i in range(5)), "LibRaw_gains": gains,
        "R1_max_error_16bit": check_reference(base, edited),
        "R2_mean_error_8bit": check_jpeg(src / "R2", r2, jpeg),
        "expected_errors": negatives, "replay_hits": len(base) + len(edited) + len(jpeg),
        "R1": r1, "R2": r2,
    }
    record(out / "validation.json", report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("R1", "R2")}, indent=2))
    print(out.relative_to(ROOT))
    return out


if __name__ == "__main__":
    validate()
