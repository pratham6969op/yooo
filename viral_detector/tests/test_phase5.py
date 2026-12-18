"""Phase 5 tests (fully offline).  python tests/test_phase5.py"""
import os, subprocess, sys, tempfile, wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tools"))
from demo_data import make_demo
from vd.audio import find_tools
from vd.calibrate import db_series_from_cmds, estimate_capture_delay
from vd.evalkit import (average_precision, cluster_intervals, evaluate, iou, load_clips, load_moments,
                        moment_score, overlap, precision_at_k)

# ---------- 1. the maths ----------
assert overlap((0, 10), (5, 20)) == 5 and overlap((0, 1), (2, 3)) == 0
assert abs(iou((0, 10), (5, 15)) - 5 / 15) < 1e-9
assert precision_at_k([1, 0, 1, 0], 2) == 0.5
assert abs(average_precision([1, 0, 1, 0]) - (1 + 2 / 3) / 2) < 1e-9 and average_precision([0, 0]) == 0
cl = cluster_intervals([(100, 130, True), (104, 134, True), (300, 330, True)])
assert sorted(map(len, cl)) == [1, 2]
# the clip bonus must never influence ranking (it is built from the answer key)
m = {"chat_score": 0.5, "score": 0.9, "bonuses": {"clips": 0.24, "audio_lead": 0.15}}
assert abs(moment_score(m, include=None) - 0.65) < 1e-9 and abs(moment_score(m, include=[]) - 0.5) < 1e-9
print("maths + no-leak OK")

# ---------- 2. evaluation on data with a known right answer ----------
tmp = tempfile.mkdtemp()
info = make_demo(tmp, seconds=9000)
moments, clips = load_moments(Path(tmp) / "moments.jsonl"), load_clips(str(Path(tmp) / "metrics.sqlite"))
rep = evaluate(moments, clips)
ab = {a["variant"]: a for a in rep["ablation"]}
print({k: rep[k] for k in ("hit_rate", "precision_at_k", "lift_at_k", "average_precision")})
assert rep["n_moments"] >= 40 and rep["n_clips"] >= 40
assert rep["precision_at_k"][10] >= 0.8 and rep["lift_at_k"][10] > 1.4
assert rep["recall_any"]["rate"] >= 0.9, "nearly every clipped moment should have been flagged"
assert ab["all_signals"]["AP"] > ab["chat_only"]["AP"] + 0.15, "audio/speech/visual were planted as useful"
assert ab["chat+audio"]["AP"] > ab["chat_only"]["AP"] + 0.1
assert abs(ab["chat+events"]["AP"] - ab["chat_only"]["AP"]) < 0.03, "no gift/bits/raid signal was planted"
assert ab["all-audio"]["AP"] < ab["all_signals"]["AP"]
t = rep["timing"]
print("timing:", {k: t[k] for k in ("pairs", "pre_roll_for_80pct", "share_fully_covered")})
assert 8 <= t["pre_roll_for_80pct"] <= 16, "viewer clips were planted ~12 s before the moment"
assert t["share_fully_covered"] > 0.7
assert not any("vod_offset" in w for w in rep["warnings"]), "80% of demo clips have a vod_offset"
print("evaluation OK")

# a mis-timed detector must score worse (sanity check that matching is not trivially true)
bad = [dict(m, clip_start_s=m["clip_start_s"] + 400, clip_end_s=m["clip_end_s"] + 400) for m in moments]
assert evaluate(bad, clips)["hit_rate"] < rep["hit_rate"] / 2
print("sanity: shifted timestamps score worse OK")

# ---------- 3. capture-delay calibration ----------
rng = np.random.default_rng(4)
level = np.zeros(900)                                  # a bursty loudness pattern: quiet + random loud stretches
for _ in range(60):
    s = int(rng.integers(0, 880)); level[s:s + int(rng.integers(2, 15))] = rng.uniform(10, 25)
vod = {u: -45 + level[u] + rng.normal(0, 1) for u in range(900)}                     # what happened, by real time
arrival = {v: vod[v - 7] + rng.normal(0, 1) for v in range(7, 900)}                   # we heard it 7 s later
r = estimate_capture_delay(arrival, vod)
print("calibration:", r)
assert r["delay_s"] == 7 and r["corr"] > 0.8 and r["corr"] - r["runner_up_corr"] > 0.1

ff = find_tools({"audio": {"streamlink_path": None, "ffmpeg_path": None}})[1]            # real ffmpeg decode path
sr = 16000
sig = np.concatenate([rng.normal(0, 0.003, sr * 5), 0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr), rng.normal(0, 0.003, sr * 4)])
wav = os.path.join(tmp, "x.wav")
with wave.open(wav, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes((sig * 32767).astype(np.int16).tobytes())
series = db_series_from_cmds(None, [ff, "-hide_banner", "-loglevel", "error", "-i", wav, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "pipe:1"], start_vod_s=100)
assert sorted(series)[0] == 100 and len(series) == 12
assert min(series[105], series[106], series[107]) > max(series[100], series[109]) + 30
print("VOD decode path OK")

# ---------- 4. model training ----------
from vd.trainkit import train_and_report
tr = train_and_report(str(Path(tmp) / "metrics.sqlite"), model_path=Path(tmp) / "model.joblib")
print({k: tr[k] for k in ("auc_model", "auc_chat_only", "ap_model", "ap_chat_only")}, tr["importance"][:3])
assert tr["auc_model"] > 0.7 and tr["ap_model"] > tr["ap_chat_only"]
assert any(n in ("speech_w20", "audio_z_max18", "visual_z_max18") for n, _ in tr["importance"][:4])
assert (Path(tmp) / "model.joblib").exists()
# too little data must refuse politely instead of reporting nonsense
empty = tempfile.mkdtemp()
make_demo(empty, seconds=1200, seed=1)
w = train_and_report(str(Path(empty) / "metrics.sqlite"))
assert w["warnings"] and "auc_model" not in w
print("training OK\nALL OK")
