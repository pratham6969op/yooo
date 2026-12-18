"""Phase 5: how good are the flagged moments?   python evaluate.py [--data-dir data] [--channel NAME]

Compares data/moments.jsonl with the viewer clips logged in data/metrics.sqlite.
--refresh-clips : re-download the clips from Twitch first (fills in vod_offset that was still null while live).
"""
import argparse
import asyncio
import json
import os
import sqlite3
from datetime import timedelta
from pathlib import Path

from vd.evalkit import evaluate, format_report, load_clips, load_moments, parse_iso


async def refresh_clips(db_path, channel):
    from vd.helix import HelixClient
    cid, secret = os.environ.get("TWITCH_CLIENT_ID"), os.environ.get("TWITCH_CLIENT_SECRET")
    if not (cid and secret):
        print("! --refresh-clips needs TWITCH_CLIENT_ID and TWITCH_CLIENT_SECRET (see README, Phase 2).")
        return
    con = sqlite3.connect(db_path)
    rows = con.execute("SELECT clip_id, created_at FROM clips WHERE vod_offset IS NULL").fetchall()
    if not rows:
        print("all clips already have vod_offset")
        return
    times = [parse_iso(r[1]) for r in rows]
    h = HelixClient(cid, secret)
    try:
        user = await h.get_user(channel)
        found = await h.get_clips_range(user["id"], (min(times) - timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                        (max(times) + timedelta(minutes=5)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    finally:
        await h.close()
    by_id, n = {c["id"]: c for c in found}, 0
    for clip_id, _ in rows:
        c = by_id.get(clip_id)
        if c and c.get("vod_offset") is not None:
            con.execute("UPDATE clips SET vod_offset=?, duration=? WHERE clip_id=?", (c["vod_offset"], c.get("duration"), clip_id))
            n += 1
    con.commit()
    con.close()
    print(f"filled vod_offset for {n} of {len(rows)} clips")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--channel")
    ap.add_argument("--min-overlap", type=float, default=5.0, help="seconds of overlap that count as a match")
    ap.add_argument("--viewer-latency", type=float, default=5.0, help="seconds viewers are behind live (for approximate clip timing)")
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10, 20])
    ap.add_argument("--refresh-clips", action="store_true")
    a = ap.parse_args()
    d = Path(a.data_dir)
    if a.refresh_clips:
        if not a.channel:
            raise SystemExit("--refresh-clips needs --channel")
        asyncio.run(refresh_clips(str(d / "metrics.sqlite"), a.channel))
    moments = load_moments(d / "moments.jsonl", a.channel)
    clips = load_clips(str(d / "metrics.sqlite"), a.channel)
    rep = evaluate(moments, clips, a.min_overlap, tuple(a.k), a.viewer_latency)
    print(format_report(rep))
    rows = rep.pop("rows", [])
    out = d / "eval_report.json"
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    csv = d / "eval_moments.csv"
    with open(csv, "w", encoding="utf-8") as f:
        f.write("trigger_time_s,clip_start_s,clip_end_s,label,score,chat_score,hit,n_clips,overlap_s\n")
        for r in sorted(rows, key=lambda r: r["m"]["trigger_time_s"]):
            m = r["m"]
            f.write(f"{m['trigger_time_s']},{m['clip_start_s']},{m['clip_end_s']},{m['label']},{m['score']},"
                    f"{m.get('chat_score', '')},{int(r['hit'])},{r['n_clips']},{r['overlap']}\n")
    print(f"\nsaved {out} and {csv}")


if __name__ == "__main__":
    main()
