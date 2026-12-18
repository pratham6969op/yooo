"""Offline Phase 3 tests.  python tests/test_phase3.py
 1. audio features on synthetic sound   2. real ffmpeg decode path   3. lag-aware fusion + lag estimate
"""
import asyncio, os, sys, tempfile, wave
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vd.audio import AudioWorker, find_tools
from vd.audio_features import analyze_second
from vd.config import load_config
from vd.output import JsonlWriter, Store
from vd.pipeline import Pipeline

cfg = load_config(ROOT / "config.yaml")
rng = np.random.default_rng(5)
SR = 16000

def pcm(x):  # float array (-1..1) -> int16 bytes
    return (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()

# ---------- 1. features ----------
quiet = rng.normal(0, 0.01, SR)                                   # low hiss
loud_low = 0.4 * np.sin(2 * np.pi * 300 * np.arange(SR) / SR)      # loud, low pitch
scream = 0.4 * np.sin(2 * np.pi * 3000 * np.arange(SR) / SR)       # loud, 3 kHz (scream-like band)
fq, fl, fs = (analyze_second(pcm(x)) for x in (quiet, loud_low, scream))
assert fl["db"] > fq["db"] + 15 and fs["db"] > fq["db"] + 15
assert fs["hf_ratio"] > 0.8 > fl["hf_ratio"]
print("audio features OK", {k: round(v, 1) for k, v in fs.items()})

# ---------- 2. real ffmpeg path (local WAV instead of streamlink) ----------
tmp = tempfile.mkdtemp()
wav = os.path.join(tmp, "t.wav")
sig = np.concatenate([rng.normal(0, 0.01, SR * 20), scream[:SR] , rng.normal(0, 0.01, SR * 5)])
with wave.open(wav, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm(sig))

class FakeApp:
    def __init__(self): self.cfg, self.got, self.t0 = cfg, [], __import__("time").monotonic()
    def now(self): return __import__("time").monotonic() - self.t0
    def on_audio(self, t, f): self.got.append((t, f))
cfg2 = dict(cfg); cfg2["audio"] = dict(cfg["audio"], startup_skip_s=2)
app = FakeApp(); app.cfg = cfg2
ff = find_tools(cfg)[1]
worker = AudioWorker(cfg2, "test", app, tmp, source_cmds=lambda ffp: (None, [ffp, "-hide_banner", "-loglevel", "error", "-i", wav, "-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"]))
asyncio.run(worker.run())
dbs = [f["db"] for _, f in app.got]
ts = [t for t, _ in app.got]
print(f"ffmpeg path: {len(app.got)} seconds analysed, loudest at index {int(np.argmax(dbs))}")
assert len(app.got) >= 23 and int(np.argmax(dbs)) == 20 - 2, "scream second (20) should be loudest (skip=2)"
assert all(abs((b - a) - 1.0) < 1e-6 for a, b in zip(ts, ts[1:])), "timestamps must step by exactly 1 s"
print("ffmpeg decode OK")

# ---------- 3. lag-aware fusion ----------
start = datetime.now(timezone.utc)
wall = lambda t=None: start + timedelta(seconds=0 if t is None else t)
pipe = Pipeline(cfg, "chan", "https://twitch.tv/chan", 0.0, start, wall,
                JsonlWriter(os.path.join(tmp, "m.jsonl")), Store(os.path.join(tmp, "m.sqlite")))
users = [f"u{i}" for i in range(300)]
words = ["hello", "gg", "nice", "lol", "wow", "play", "good", "chat", "game"]
CHAT_BURSTS = [700 + 150 * i for i in range(5)] + [1500]          # last one has NO audio lead
AUDIO_ONLY = 1700                                                   # audio spike, chat silent
def audio_state(sec):
    for B in CHAT_BURSTS[:-1]:
        if B - 6 <= sec < B - 3: return "spike"
        if B - 8 <= sec < B - 6 and B == 700: return "silence"
    if AUDIO_ONLY <= sec < AUDIO_ONLY + 3: return "spike"
    return "normal"
for sec in range(0, 1800):
    burst = any(B <= sec < B + 12 for B in CHAT_BURSTS)
    for _ in range(rng.poisson(10 if burst else 1.5)):
        txt = "KEKW KEKW" if burst else " ".join(rng.choice(words, 3))
        pipe.agg.add_message(sec + rng.random() * .9, rng.choice(users if burst else users[:30]), txt, 2 if burst else 0)
    st = audio_state(sec)
    f = {"db": -35 + rng.normal(0, 1), "db_peak": -30 + rng.normal(0, 1.2), "centroid": 900, "hf_ratio": 0.10 + rng.normal(0, 0.01)}
    if st == "spike": f.update(db=-12, db_peak=-8, hf_ratio=0.35)
    if st == "silence": f.update(db=-55, db_peak=-52)
    pipe.add_audio(sec + 1.0, f)
    pipe.tick(sec + 1.05)
pipe.flush()

ms = pipe.moments
print(f"moments: {len(ms)}")
for m in ms:
    print(" ", m["label"], "trigger", m["trigger_time_s"], "lead", (m["audio_lead"] or {}).get("kind"),
          "lag", m["signals"]["audio_lag_s"], "score", m["score"], m["bonuses"])
assert len(ms) == 6, "5 audio-led bursts + 1 chat-only burst; the audio-only spike must NOT make a moment"
led = ms[:5]
assert all(m["audio_lead"] and m["label"] == "reaction" for m in led)
assert "silence_burst" in led[0]["audio_lead"]["kind"], led[0]["audio_lead"]
assert abs(led[0]["trigger_time_s"] - (700 - 6 - 6)) <= 2, "trigger = audio start - capture_delay"
assert ms[5]["audio_lead"] is None and ms[5]["label"] == "chat-hype"
est = pipe.lag.estimate
print("estimated audio->chat lag:", est)
assert est is not None and 5 <= est <= 13
assert ms[5]["signals"]["est_chat_lag_s"] is not None
print("ALL OK")
