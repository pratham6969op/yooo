"""Makes a fake-but-realistic data folder (moments.jsonl + metrics.sqlite with clips) so you can try
evaluate.py and train_model.py before you have real data, and so the tests know the right answer.

    python tools/demo_data.py --out demo_data
Planted truth: 55% of chat bursts are "real" moments (audio/visual/speech leads, viewers clip them);
the rest are decoys (chat burst only, mostly no leads, nobody clips them).
"""
import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vd.config import load_config
from vd.output import JsonlWriter, Store
from vd.pipeline import Pipeline

WORDS = ["hello", "gg", "nice", "lol", "wow", "play", "good", "chat", "game", "ok", "what", "yes"]


def make_demo(out_dir, seconds=9000, seed=7, offset_s=3600.0, channel="demochan"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("moments.jsonl", "metrics.sqlite"):
        (out / f).unlink(missing_ok=True)
    cfg = load_config(ROOT / "config.yaml")
    rng = np.random.default_rng(seed)
    start = datetime(2026, 12, 5, 10, 0, 0, tzinfo=timezone.utc)
    wall = lambda t=None: start + timedelta(seconds=0 if t is None else t)
    store = Store(str(out / "metrics.sqlite"), channel=channel)
    pipe = Pipeline(cfg, channel, f"https://www.twitch.tv/{channel}", offset_s, start, wall,
                    JsonlWriter(out / "moments.jsonl"), store)

    # ---- plan the events (B = first second of the chat burst; E = when it really happened) ----
    events, t = [], 450
    while t < seconds - 250:
        true = bool(rng.random() < 0.55)
        events.append({"B": t, "E": t - 12, "true": true,
                       "audio": rng.random() < (0.8 if true else 0.15),
                       "visual": rng.random() < (0.5 if true else 0.15),
                       "speech": rng.random() < (0.5 if true else 0.10)})
        t += int(rng.integers(110, 200))
    clips = []                                   # (created_session_s, content_start_s, has_vod)
    for i, e in enumerate(events):
        if e["true"]:
            for _ in range(1 + rng.poisson(1.5)):
                c0 = e["E"] - 12 + rng.normal(0, 3)          # clip content starts ~12 s before the moment
                clips.append((c0 + 30 + rng.normal(0, 2), c0, bool(rng.random() < 0.8), f"clip{i}_{len(clips)}"))
    clips.sort()
    ci = 0
    users = [f"u{i}" for i in range(300)]

    def vis(spike):
        if spike:
            return {"motion": 0.30, "cut": 0.50, "flash": 30.0}
        return {"motion": 0.05 + rng.normal(0, .01), "cut": 0.05 + abs(rng.normal(0, .01)), "flash": 3 + rng.normal(0, 1)}

    for sec in range(seconds):
        ev = next((e for e in events if e["B"] <= sec < e["B"] + 12), None)
        rate = (10 if ev["true"] else 7) if ev else 1.5
        for _ in range(rng.poisson(rate)):
            txt = "KEKW KEKW" if ev else " ".join(rng.choice(WORDS, 3))
            pipe.agg.add_message(sec + rng.random() * .9, rng.choice(users if ev else users[:30]), txt, 2 if ev else 0)
        a_spike = any(e["audio"] and e["B"] - 6 <= sec < e["B"] - 3 for e in events)
        v_spike = any(e["visual"] and e["B"] - 3 <= sec < e["B"] - 1 for e in events)
        af = {"db": -35 + rng.normal(0, 1), "db_peak": -30 + rng.normal(0, 1.2), "centroid": 900, "hf_ratio": 0.10 + rng.normal(0, .01)}
        if a_spike:
            af.update(db=-12, db_peak=-8, hf_ratio=0.35)
        zs = pipe.add_audio(sec + 1.0, af)
        store.log_audio(sec + 1.0, wall(sec + 1).isoformat(), af, zs)
        vf = vis(v_spike)
        zs = pipe.add_video(sec + 1.0, vf)
        store.log_video(sec + 1.0, wall(sec + 1).isoformat(), vf, zs)
        if sec % 8 == 0:                                      # transcript blocks
            text, st0 = "yeah so we are just going to run it again", sec + 1
            for e in events:
                if e["speech"] and sec <= e["B"] - 5 < sec + 8:
                    text, st0 = "oh no way!", e["B"] - 5
            ws = text.split()
            seg = {"start": st0, "end": st0 + 1.5, "text": text,
                   "words": [(w, st0 + i * 1.5 / len(ws), st0 + (i + 1) * 1.5 / len(ws)) for i, w in enumerate(ws)]}
            for e in pipe.add_speech({"t0": sec, "t1": sec + 8, "segments": [seg], "proc_s": 1.0}):
                store.log_speech_event(wall(e["t"]).isoformat(), e)
        if sec % 60 == 0:
            pipe.add_viewers(sec, 1000 + int(rng.integers(-8, 8)))
            store.log_stream(sec, wall(sec).isoformat(), 1000, "demo", "demo game")
        while ci < len(clips) and clips[ci][0] <= sec:        # viewers click: the poller would now see the clip
            created, c0, has_vod, cid = clips[ci]
            ci += 1
            vod = int(c0 + offset_s) if has_vod else None
            pipe.add_clip(cid, created, vod, 30)
            store.log_clip(cid, wall(created).isoformat(), vod, 30, "viewer", 3, float(sec))
        pipe.tick(sec + 1.05)
    pipe.flush()
    store.close()
    return {"moments": len(pipe.moments), "clips": len(clips), "events": events}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo_data")
    ap.add_argument("--seconds", type=int, default=9000)
    a = ap.parse_args()
    r = make_demo(a.out, a.seconds)
    print(f"wrote {a.out}/moments.jsonl ({r['moments']} moments) and metrics.sqlite ({r['clips']} clips)")
