"""E6 only: compare motion interpolation and round-trip six formats on a tiny T1 clip."""
import argparse
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zlib

import cv2
import numpy as np
from PIL import Image
import tifffile

from fixtures import ROOT, cache_dir, fixtures, read_json, record, sha
from validate import GRADE, read_rgb, render, run, validate


def rgb8(image):
    return np.rint(image / 257).astype(np.uint8)


def mae(a, b):
    return float(np.abs(a.astype(np.float32) - b).mean())


def midpoint(a, b):
    """Symmetric half-step warp. Use a real frame if correspondence is doubtful."""
    height, width = a.shape[:2]
    grid = np.indices((height, width), dtype=np.float32)[::-1].transpose(1, 2, 0)
    gray = [cv2.cvtColor(rgb8(p), cv2.COLOR_RGB2GRAY) for p in (a, b)]

    def flow(x, y):
        return cv2.calcOpticalFlowFarneback(x, y, None, .5, 3, 17, 4, 5, 1.2, 0)

    def sample(data, coords):
        return cv2.remap(data, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    f, g = flow(*gray), flow(*gray[::-1])
    left, right = grid - f / 2, grid - g / 2
    ok = np.linalg.norm(sample(f, left) + sample(g, right), axis=2) < .8
    for pos in (left, right):
        ok &= ((pos >= 0) & (pos <= [width - 1, height - 1])).all(axis=2)
    half = cv2.addWeighted(sample(a, left), .5, sample(b, right), .5, 0)
    return np.where(ok[:, :, None], half, a), round(1 - float(ok.mean()), 6)


def frames_for_delivery(src, timeline):
    assert timeline["source_count"] == len(src)
    frames, risk = [], {}
    for s in timeline["samples"]:
        a = src[s["left"]]
        if s["alpha"] == 0:
            frames.append(a)
        else:
            assert s["alpha"] == .5
            mid, ratio = midpoint(a, src[s["right"]])
            risk[str(s["index"])] = ratio
            frames.append(mid)
    return np.stack(frames), risk


def motion_baseline(source):
    # Odd frames are excluded from the estimate and used as ground truth.
    scores = []
    for i in range(1, len(source)-1, 2):
        a, target, b = source[i-1:i+2]
        mid, fraction = midpoint(a, b)
        options = {"hold": a, "blend": cv2.addWeighted(a, .5, b, .5, 0), "flow": mid}
        scores.append({"held_out": i, "fallback": fraction,
                       **{name: round(mae(rgb8(f), rgb8(target)), 4) for name, f in options.items()}})
    return scores


def encode_still(rgb, ext, icc):
    buf = io.BytesIO()
    if ext == "jpg":
        Image.fromarray(rgb8(rgb)).save(buf, "JPEG", quality=95, subsampling=0, icc_profile=icc)
    elif ext == "tif":
        tifffile.imwrite(buf, rgb, photometric="rgb", iccprofile=icc, metadata=None)
    else:
        ok, png = cv2.imencode(".png", rgb[:, :, ::-1])
        assert ok
        # OpenCV's RGB16 stream has no profile. Insert a standard sRGB chunk after IHDR.
        raw = png.tobytes()
        assert raw[12:16] == b"IHDR" and b"sRGB" not in raw[:45]
        payload = b"sRGB\x01"
        return raw[:33] + b"\0\0\0\x01" + payload + zlib.crc32(payload).to_bytes(4, "big") + raw[33:]
    return buf.getvalue()


def check_still(payload, rgb, ext, icc):
    if ext == "jpg":
        with Image.open(io.BytesIO(payload)) as im:
            assert im.info["icc_profile"] == icc
            error = mae(np.array(im), rgb8(rgb))
            assert error < 3
            return error
    if ext == "tif":
        with tifffile.TiffFile(io.BytesIO(payload)) as t:
            assert t.pages[0].tags[34675].value == icc
    else:
        with Image.open(io.BytesIO(payload)) as im:
            assert im.info["srgb"] == 1
    actual = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    assert actual.dtype == np.uint16 and np.array_equal(actual[:, :, ::-1], rgb)
    return 0.


def ffmpeg(exe, args, data=None):
    p = subprocess.run([exe, "-nostdin", "-hide_banner", "-xerror", "-n", *map(str, args)],
                       input=data, capture_output=True)
    log = p.stderr.decode("utf-8", "replace")
    if p.returncode:
        raise RuntimeError(log[-2000:])
    return p.stdout, log


def for_video(frames):
    # Convert sRGB to the Rec.709 transfer function before applying the YUV matrix.
    v = frames.astype(np.float32) / 65535
    linear = np.where(v <= .04045, v/12.92, ((v+.055)/1.055)**2.4)
    coded = np.where(linear < .018, 4.5*linear, 1.099*linear**.45 - .099)
    return np.rint(coded*65535).astype("<u2")


def encode_movie(exe, path, ref, delays):
    gif = path.suffix == ".gif"
    _, h, w, _ = ref.shape
    args = ["-f", "rawvideo", "-pixel_format", "rgb24" if gif else "rgb48le",
            "-video_size", f"{w}x{h}", "-framerate", "15", "-i", "pipe:0", "-an"]
    if gif:
        args += ["-filter_complex", "[0:v]split[a][b];[a]palettegen=reserve_transparent=0[p];"
                 "[b][p]paletteuse=dither=bayer", "-loop", "0", "-final_delay", delays[-1]]
    else:
        if path.suffix == ".mp4":
            codec = ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p"]
        else:
            codec = ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
        args += ["-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709",
                 "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709",
                 "-color_primaries", "bt709", *codec]
    ffmpeg(exe, [*args, "-fps_mode", "passthrough", path], ref.tobytes())


def verify_movie(exe, path, ref, delays):
    n, h, w, _ = ref.shape
    if path.suffix == ".gif":
        with Image.open(path) as im:
            assert im.n_frames == n and im.info["loop"] == 0
            decoded, durations = [], []
            for i in range(n):
                im.seek(i)
                durations.append(im.info["duration"] // 10)
                decoded.append(np.array(im.convert("RGB")))
            assert durations == delays, durations
        actual = np.stack(decoded)
        report = {"codec": "gif", "delays_cs": durations}
    else:
        payload = path.read_bytes()
        mp4 = path.suffix == ".mp4"
        assert payload[4:8] == b"ftyp" and payload[8:12] == (b"isom" if mp4 else b"qt  ")
        raw, log = ffmpeg(exe, ["-i", path, "-vf",
            "showinfo,scale=in_color_matrix=bt709:in_range=tv:out_range=pc,format=rgb24",
            "-fps_mode", "passthrough", "-f", "rawvideo", "pipe:1"])
        stream = next(line for line in log.splitlines() if "Video:" in line)
        codec, pix = ("h264", "yuv420p") if mp4 else ("prores", "yuv422p10le")
        assert all(v in stream for v in (codec, pix, "tv", "bt709", f"{w}x{h}", "15 fps")), stream
        assert "Duration: 00:00:01.00" in log and "Audio:" not in log
        pts = [float(x) for x in re.findall(r"pts_time:\s*([0-9.]+)", log)]
        np.testing.assert_allclose(pts, np.arange(n) / 15, atol=1e-6)
        actual = np.frombuffer(raw, np.uint8).reshape(ref.shape)
        ref = rgb8(ref)
        report = {"codec": codec, "pixel_format": pix, "brand": payload[8:12].decode(), "pts": pts}
    assert actual.shape == ref.shape
    # Detect order errors beyond ordinary quantization. Last two frames intentionally match.
    for i, frame in enumerate(actual):
        distances = [mae(frame, original) for original in ref]
        assert distances[i] == min(distances), (path, i, distances)
    report.update({"frames": n, "mean_abs_error_8bit": round(mae(actual, ref), 4)})
    assert report["mean_abs_error_8bit"] < 6, report
    return report


def deliver(exe):
    cv2.setNumThreads(1)
    base = validate()
    src = fixtures() / "R2"
    with Image.open(src / "shot9.jpg") as im:
        icc = im.info["icc_profile"]
    timeline, = run("map", ROOT / "tools/timeline.json")
    assert timeline["fps"] == [15, 1] and len(timeline["samples"]) == 15
    delays = [s["delay_cs"] for s in timeline["samples"]]
    assert sum(delays) == 100
    grades = render(src, GRADE, base / "R2-grade", 9)
    frames, risk = frames_for_delivery(grades, timeline)
    flow = motion_baseline([read_rgb(p) for p in sorted((base / "R2").glob("*.png"))])
    version = subprocess.check_output([exe, "-version"]).decode().splitlines()[0]
    # Versioned recipe and verified decoded source are both part of reuse.
    key = sha(frames.tobytes() + icc + json.dumps(timeline).encode() + exe.read_bytes()
              + b"jpg95-444/png16/tiff16/h264-crf12/proresHQ/gif-bayer-v1")
    target = cache_dir("delivery-" + key[:16])
    manifest = target / "verified.json"
    previous = read_json(manifest) if manifest.exists() else None
    if previous:
        assert previous["key"] == key
        for name, h in previous["files"].items():
            path = target / name
            assert path.resolve().is_relative_to(target) and sha(path.read_bytes()) == h
    files, results = {}, {}
    for ext in ("jpg", "png", "tif"):
        errors = []
        for i, frame in enumerate(frames):
            path = target / f"{i:06}.{ext}"
            assert path.resolve().is_relative_to(target)
            data = path.read_bytes() if path.exists() else encode_still(frame, ext, icc)
            errors.append(check_still(data, frame, ext, icc))
            if not path.exists():
                with path.open("xb") as stream:
                    stream.write(data)
            files[path.name] = sha(path.read_bytes())
            assert files[path.name] == sha(data)
        results[ext] = {"frames": len(errors), "max_frame_mae_8bit": round(max(errors), 5)}
    video = for_video(frames)
    for ext in ("mp4", "mov", "gif"):
        path = target / f"clip.{ext}"
        partial = target / f"pending.{ext}"
        assert all(p.resolve().is_relative_to(target) for p in (path, partial))
        ref = rgb8(frames) if ext == "gif" else video
        if not path.exists() and not partial.exists():
            encode_movie(exe, partial, ref, delays)
        results[ext] = verify_movie(exe, path if path.exists() else partial, ref, delays)
        if not path.exists():
            if sys.platform == "win32":
                partial.rename(path)  # Windows refuses an existing destination
            else:
                path.hardlink_to(partial)
        files[path.name] = sha(path.read_bytes())
    report = {"key": key, "ffmpeg": version, "timeline": timeline, "fallback": risk,
              "held_out_mae_8bit": flow, "files": files, "results": results}
    record(manifest, report)
    print(json.dumps({"results":results,"flow":flow,"reused_verified":bool(previous)}, indent=2))
    print(target.relative_to(ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ffmpeg", type=Path, default=shutil.which("ffmpeg"))
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error("supply --ffmpeg PATH to a local FFmpeg executable")
    deliver(Path(args.ffmpeg).resolve(strict=True))
