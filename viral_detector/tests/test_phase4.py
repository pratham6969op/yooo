"""Offline Phase 4 tests (stand-in Whisper model).  python tests/test_phase4.py"""
import asyncio, os, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vd.config import load_config
from vd.output import JsonlWriter, Store
from vd.pipeline import Pipeline
from vd.speech import SpeechTracker
from vd.transcriber import Transcriber

cfg = load_config(ROOT / "config.yaml")

def seg(text, start, dur=None):
    ws = text.split()
    dur = dur or 0.4 * len(ws)
    words = [(w, start + i * dur / len(ws), start + (i + 1) * dur / len(ws)) for i, w in enumerate(ws)]
    return {"start": start, "end": start + dur, "text": text, "words": words}

def res(t0, *segs, dur=8.0):
    return {"t0": t0, "t1": t0 + dur, "segments": list(segs), "proc_s": 1.0}

# ---------- 1. speech logic ----------
sp = SpeechTracker(cfg)
ev = sp.add_result(res(100, seg("Oh my GOD no way!", 101)))
kinds = {(e["kind"], e["text"]) for e in ev}
print("events:", sorted(kinds))
assert ("keyword", "oh my god") in kinds and ("keyword", "no way") in kinds and any(e["kind"] == "exclaim" for e in ev)
assert any(e["kind"] == "repeat" for e in sp.add_result(res(110, seg("wait wait wait what", 111))))
assert any(e["kind"] == "keyword" and e["text"] == "noo" for e in sp.add_result(res(120, seg("nooooo", 121))))
assert any(e["kind"] == "keyword" and e["text"] == "clip that" for e in sp.add_result(res(130, seg("chat clip that please", 131))))
# a keyword said twice within 2 s counts once
n = len([e for e in sp.add_result(res(140, seg("wow", 141), seg("wow", 142))) if e["kind"] == "keyword"])
assert n == 1
# question -> punchline
ev = sp.add_result(res(150, seg("Did you see what he just did?", 151, 2), seg("That was absolutely hilarious!", 154, 2)))
assert any(e["kind"] == "qa_punchline" for e in ev), ev
# sentiment swing (needs vaderSentiment)
try:
    import vaderSentiment  # noqa
    ev = sp.add_result(res(170, seg("this is terrible I hate this awful game", 171, 2), seg("wow that is amazing I love it so great", 174, 2)))
    assert any(e["kind"] == "sentiment_swing" for e in ev), ev
    print("sentiment swing OK")
except ImportError:
    print("(vaderSentiment not installed: swing test skipped)")
# speech-rate jump after a normal baseline
sp2 = SpeechTracker(cfg)
rng = np.random.default_rng(2)
for k in range(30):
    n = int(rng.integers(8, 14))
    sp2.add_result(res(k * 8, *([seg(" ".join(["word"] * n), k * 8 + 1, 6)])))
ev = sp2.add_result(res(300, seg(" ".join(["word"] * 45), 301, 6)))
assert any(e["kind"] == "fast_speech" for e in ev), ev
print("speech logic OK")

# ---------- 2. transcriber buffering with a stand-in model ----------
class FakeModel:
    """Pretends to hear a word at 0.5 s and 7.0 s of every block."""
    calls = 0
    def transcribe(self, audio, **kw):
        FakeModel.calls += 1
        assert audio.dtype == np.float32 and kw["word_timestamps"] and kw["vad_filter"]
        w = [NS(word=" hello", start=0.5, end=0.8, probability=0.9), NS(word=" world", start=7.0, end=7.3, probability=0.9),
             NS(word=" mumble", start=3.0, end=3.2, probability=0.1)]       # low confidence -> dropped
        return iter([NS(words=w)]), None
async def t2():
    loop, got = asyncio.get_running_loop(), []
    cfg_nb = dict(cfg); cfg_nb['speech'] = dict(cfg['speech'], max_backlog_blocks=50)   # test pushes audio faster than real time
    tr = Transcriber(cfg_nb, loop, got.append, model=FakeModel())
    tr.start()
    chunk = bytes(32000)
    for k in range(1, 41):                       # 40 s of audio, t_end = 1..40
        tr.add(chunk, float(k))
    await asyncio.sleep(1.0)
    tr.stop()
    return got
got = asyncio.run(t2())
words = [(w[0], round(w[1], 2)) for r in got for s in r["segments"] for w in s["words"]]
print(f"{len(got)} blocks, words:", words[:6], "...")
assert len(got) >= 4
assert all("mumble" not in w for w, _ in words)
times = [t for _, t in words]
assert times == sorted(times) and len(times) == len(set(times)), "overlap must not produce duplicate/out-of-order words"
assert abs(words[0][1] - 0.5) < 1e-6 and abs(words[1][1] - 7.0) < 1e-6   # block 1 starts at t=0
print("transcriber buffering OK")

# ---------- 3. fusion into moments ----------
tmp = tempfile.mkdtemp()
start = datetime.now(timezone.utc)
wall = lambda t=None: start + timedelta(seconds=0 if t is None else t)
pipe = Pipeline(cfg, "chan", "https://twitch.tv/chan", 0.0, start, wall,
                JsonlWriter(os.path.join(tmp, "m.jsonl")), Store(os.path.join(tmp, "m.sqlite")))
users = [f"u{i}" for i in range(300)]
words_ = ["hello", "gg", "nice", "lol", "wow", "play", "good", "chat", "game"]
BURSTS = [700, 1000]       # first one has a spoken "no way" 6 s before the chat peak; second has nothing
for sec in range(0, 1200):
    burst = any(B <= sec < B + 12 for B in BURSTS)
    for _ in range(rng.poisson(10 if burst else 1.5)):
        txt = "KEKW KEKW" if burst else " ".join(rng.choice(words_, 3))
        pipe.agg.add_message(sec + rng.random() * .9, rng.choice(users if burst else users[:30]), txt, 2 if burst else 0)
    if sec % 8 == 0:                              # transcript blocks arrive all the time (mostly chatter)
        segs = [seg("yeah so we are just going to run it again", sec + 1, 3)]
        if sec == 696:
            segs = [seg("oh no way!", sec + 1.0, 1.5)]
        pipe.add_speech(res(sec, *segs))
    pipe.tick(sec + 1.05)
pipe.flush()
ms = pipe.moments
for m in ms:
    print(" ", m["label"], "trigger", m["trigger_time_s"], "speech_score", m["signals"]["speech_score"], m["bonuses"], [h["text"] for h in m["speech_hits"]])
assert len(ms) == 2
a, b = ms
assert a["label"] == "reaction" and a["audio_lead"] is None and a["signals"]["speech_score"] > 0
assert "no way" in [h["text"] for h in a["speech_hits"]], a["speech_hits"]
assert "speech" in a["bonuses"] and abs(a["trigger_time_s"] - (697.0 - 6.0)) <= 1.5, a["trigger_time_s"]
assert b["label"] == "chat-hype" and b["signals"]["speech_score"] == 0 and "speech" not in b["bonuses"]
print("speech fusion OK\nALL OK")
