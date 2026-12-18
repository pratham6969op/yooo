"""Measure audio.capture_delay_s exactly: line up the audio we logged LIVE with the same stretch of the VOD.

Live, every second of audio is stamped with the time it ARRIVED on your PC. The VOD stamps the same sound with
the time it really happened. Both give a loudness-per-second curve; sliding one over the other finds the delay.
"""
import subprocess

import numpy as np


def estimate_capture_delay(arrival: dict, vod: dict, max_delay=40, min_pairs=90):
    """arrival: {VOD-time (s) at which we heard it: dB}   vod: {VOD-time (s) when it happened: dB}.
    Returns dict(delay_s, corr, runner_up_corr, pairs) or None if there is not enough overlap."""
    best = {}
    for d in range(0, max_delay + 1):
        xs, ys = [], []
        for v, db in arrival.items():
            u = v - d
            if u in vod:
                xs.append(db)
                ys.append(vod[u])
        if len(xs) >= min_pairs and np.std(xs) > 1e-6 and np.std(ys) > 1e-6:
            best[d] = float(np.corrcoef(xs, ys)[0, 1])
    if not best:
        return None
    d0 = max(best, key=best.get)
    others = [r for d, r in best.items() if abs(d - d0) >= 3]       # a clear winner beats lags >= 3 s away
    return {"delay_s": d0, "corr": round(best[d0], 3), "runner_up_corr": round(max(others), 3) if others else None,
            "pairs": min(len([1 for v in arrival if v - d0 in vod]), len(arrival))}


def db_series_from_cmds(sl_cmd, ff_cmd, start_vod_s=0, sr=16000):
    """Run (streamlink |) ffmpeg and return {vod_second: dB}. sl_cmd may be None (ffmpeg reads a file)."""
    if sl_cmd:
        p1 = subprocess.Popen(sl_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p2 = subprocess.Popen(ff_cmd, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        p1.stdout.close()
    else:
        p1, p2 = None, subprocess.Popen(ff_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out, n = {}, 0
    try:
        while True:
            data = p2.stdout.read(sr * 2)
            if len(data) < sr * 2:
                break
            y = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            out[start_vod_s + n] = float(20 * np.log10(max(float(np.sqrt(np.mean(y ** 2))), 1e-5)))
            n += 1
    finally:
        for p in (p1, p2):
            if p:
                p.kill()
    return out


def vod_commands(streamlink, ffmpeg, vod_url, start_s, dur_s, sr=16000):
    hms = lambda s: f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{int(s % 60):02d}"
    sl = [streamlink, "--stdout", "--quiet", "--hls-start-offset", hms(start_s), "--hls-duration", hms(dur_s),
          vod_url, "audio_only,worst"]
    ff = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(sr),
          "-f", "s16le", "pipe:1"]
    return sl, ff
