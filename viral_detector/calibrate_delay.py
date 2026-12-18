"""Measure how far behind live your captured audio is (audio.capture_delay_s).

After a stream (once its VOD exists):
    python calibrate_delay.py --channel NAME --vod https://www.twitch.tv/videos/123456789 --start 00:30:00 --minutes 10
--start is a VOD time that lies INSIDE the time you were running the detector, and the audio should have some
loud/quiet variety (talking, game sounds). Uses data/metrics.sqlite + data/moments.jsonl (for the stream start time).
"""
import argparse
import sqlite3
from pathlib import Path

from vd.audio import find_tools
from vd.calibrate import db_series_from_cmds, estimate_capture_delay, vod_commands
from vd.config import load_config
from vd.evalkit import load_moments, parse_iso


def hms_to_s(t):
    parts = [float(x) for x in t.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return int(parts[0] * 3600 + parts[1] * 60 + parts[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", required=True)
    ap.add_argument("--vod", required=True, help="https://www.twitch.tv/videos/<id>")
    ap.add_argument("--start", default="00:30:00", help="VOD time to start comparing (HH:MM:SS)")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--stream-start", help="UTC start of the stream; default: read from moments.jsonl")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    d = Path(a.data_dir)
    ss = a.stream_start
    if not ss:
        ms = [m for m in load_moments(d / "moments.jsonl", a.channel) if m.get("time_origin") == "stream_start"]
        if not ms:
            raise SystemExit("No moment with a real stream start time found. Pass --stream-start 2026-12-05T10:30:00Z")
        ss = ms[-1]["stream_start_utc"]
    S = parse_iso(ss)
    start_s, dur_s = hms_to_s(a.start), int(a.minutes * 60)

    con = sqlite3.connect(d / "metrics.sqlite")
    rows = con.execute("SELECT utc, db FROM audio_metrics").fetchall()
    arrival = {}
    for utc, db in rows:
        v = int(round((parse_iso(utc) - S).total_seconds()))
        if start_s <= v <= start_s + dur_s + 60:
            arrival[v] = db
    if len(arrival) < 120:
        raise SystemExit(f"Only {len(arrival)} logged audio seconds in that VOD range. Pick a --start inside your run.")
    sl, ff = find_tools(cfg)
    if not (sl and ff):
        raise SystemExit("streamlink and ffmpeg are required (see README, Phase 3).")
    print(f"Reading {dur_s // 60} min of the VOD audio (this takes about as long as it takes to download)...")
    vod = db_series_from_cmds(*vod_commands(sl, ff, a.vod, start_s - 60, dur_s + 120), start_vod_s=start_s - 60)
    r = estimate_capture_delay(arrival, vod)
    if not r:
        raise SystemExit("Not enough overlapping audio to measure.")
    print(f"\nMeasured capture delay: {r['delay_s']} s   (correlation {r['corr']}, next-best lag {r['runner_up_corr']}, {r['pairs']} seconds compared)")
    good = r["corr"] >= 0.5 and (r["runner_up_corr"] is None or r["corr"] - r["runner_up_corr"] >= 0.1)
    print("Confidence: " + ("GOOD." if good else "LOW - try a longer / louder-and-quieter stretch."))
    print(f"-> set audio.capture_delay_s: {r['delay_s']}   (now {cfg['audio']['capture_delay_s']})")
    print("Accuracy is about +-2 s (VOD time zero and Twitch's reported start differ slightly). The video delay is usually similar.")


if __name__ == "__main__":
    main()
