"""Cheap per-frame visual features (numpy only): motion, scene cut, brightness flash."""
import numpy as np

W, H = 640, 360          # frame size ffmpeg gives us (grayscale)
SW, SH = 160, 90         # downscaled size used for motion maths


def downscale(frame: bytes) -> np.ndarray:
    a = np.frombuffer(frame, dtype=np.uint8).reshape(H, W).astype(np.float32)
    return a.reshape(SH, H // SH, SW, W // SW).mean(axis=(1, 3))      # 4x4 block average


def frame_diff(prev: np.ndarray, cur: np.ndarray):
    """Returns (motion, cut, flash).
    motion: average pixel change, 0..1          (lots of movement on screen)
    cut   : share of pixels that changed a lot  (scene cut / big screen change)
    flash : change in overall brightness, 0..255 (explosions, white-outs, blackouts)
    """
    d = np.abs(cur - prev)
    return float(d.mean() / 255.0), float((d > 40).mean()), float(abs(cur.mean() - prev.mean()))


def aggregate(diffs):
    """Combine the frames of one second: mean motion, max cut, max flash."""
    m = [d[0] for d in diffs]
    return {"motion": float(np.mean(m)), "cut": float(max(d[1] for d in diffs)),
            "flash": float(max(d[2] for d in diffs))}
