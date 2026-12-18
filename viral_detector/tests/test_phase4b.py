"""Offline Phase 4b tests (uses your real ffmpeg and, if installed, real OCR).  python tests/test_phase4b.py"""
import asyncio, os, subprocess, sys, tempfile, time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vd.audio import find_tools
from vd.config import load_config
from vd.output import JsonlWriter, Store
from vd.pipeline import Pipeline
from vd.video import OcrWorker, VideoWorker
from vd.video_features import H, W, downscale, frame_diff
from vd.visual import VisualTracker

cfg = load_config(ROOT / "config.yaml")
rng = np.random.default_rng(11)

# ---------- 1. frame maths ----------
black, white = bytes(W * H), bytes([255]) * (W * H)
a, b = downscale(black), downscale(white)
assert a.shape == (90, 160)
assert frame_diff(a, a) == (0.0, 0.0, 0.0)
m, c, f = frame_diff(a, b)
assert m == 1.0 and c == 1.0 and f == 255.0
print("frame maths OK")

# ---------- 2. real ffmpeg video path ----------
ff = find_tools(cfg)[1]
tmp = tempfile.mkdtemp()
vid = os.path.join(tmp, "t.mp4")
subprocess.run([ff, "-y", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=gray:s=640x360:d=14:r=10",
                "-f", "lavfi", "-i", "testsrc=s=640x360:d=3:r=10",
                "-f", "lavfi", "-i", "color=c=gray:s=640x360:d=6:r=10",
                "-filter_complex", "[0][1][2]concat=n=3:v=1:a=0,format=yuv420p", vid], check=True)

class FakeApp:
    def __init__(self, c): self.cfg, self.got, self.t0 = c, [], time.monotonic()
    def now(self): return time.monotonic() - self.t0
    def on_video(self, t, f): self.got.append((t, f))
cfg2 = dict(cfg); cfg2["visual"] = dict(cfg["visual"], startup_skip_s=2)
app = FakeApp(cfg2)
def src(ffp):
    return None, [ffp, "-hide_banner", "-loglevel", "error", "-i", vid, "-an", "-vf", f"fps=2,scale={W}:{H}",
                  "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
asyncio.run(VideoWorker(cfg2, "test", app, tmp, source_cmds=src).run())
mot = [f["motion"] for _, f in app.got]
cut = [f["cut"] for _, f in app.got]
ts = [t for t, _ in app.got]
print(f"video path: {len(app.got)} seconds analysed; motion static={np.mean(mot[:8]):.3f} action={np.max(mot):.3f}; max cut={max(cut):.2f}")
assert len(app.got) >= 18
assert np.mean(mot[:8]) < 0.005 and np.max(mot) > 0.02, "testsrc seconds must show far more motion than static gray"
assert max(cut) > 0.3, "gray -> testsrc is a scene cut"
assert all(abs((y - x) - 1.0) < 1e-6 for x, y in zip(ts, ts[1:]))
print("ffmpeg video OK")

# ---------- 3. tracker ----------
def feats(spike=False):
    if spike: return {"motion": 0.30, "cut": 0.50, "flash": 30.0}
    return {"motion": 0.05 + rng.normal(0, .01), "cut": 0.05 + abs(rng.normal(0, .01)), "flash": 3 + rng.normal(0, 1)}
vt = VisualTracker(cfg)
for s in range(1, 200):
    vt.add(float(s), feats(spike=s in (150, 151)))
assert len(vt.events) == 1 and vt.events[0]["start_t"] in (149.0, 150.0), vt.events
print("visual spike OK:", vt.events[0])
new = vt.add_ocr(200.0, ["VICTORY", "Players 12"])
assert new and new[0]["text"] == "victory"
assert vt.add_ocr(203.0, ["VICTORY"]) == [], "same banner within dedupe_s counts once"
assert vt.add_ocr(215.0, ["You  WIN!"])[0]["text"] == "you win"
print("ocr keyword matching OK")

# ---------- 4. real OCR on a rendered banner (skipped if rapidocr is not installed) ----------
try:
    from PIL import Image, ImageDraw, ImageFont
    import rapidocr_onnxruntime  # noqa
    img = Image.new("L", (W, H), 40)
    ImageDraw.Draw(img).text((120, 140), "VICTORY", fill=255, font=ImageFont.load_default(size=70))
    async def ocr_test():
        got = []
        loop = asyncio.get_running_loop()
        w = OcrWorker(loop, lambda t, texts: got.append((t, texts)))
        w.submit(np.array(img, dtype=np.uint8).tobytes(), 42.0)
        for _ in range(100):
            if got: break
            await asyncio.sleep(0.2)
        return got
    got = asyncio.run(ocr_test())
    assert got and any("VICTORY" in x.upper() for x in got[0][1]), got
    print("real OCR OK:", got[0][1])
except ImportError:
    print("(rapidocr not installed: OCR test skipped)")

# ---------- 5. fusion ----------
start = datetime.now(timezone.utc)
wall = lambda t=None: start + timedelta(seconds=0 if t is None else t)
pipe = Pipeline(cfg, "chan", "https://twitch.tv/chan", 0.0, start, wall,
                JsonlWriter(os.path.join(tmp, "m.jsonl")), Store(os.path.join(tmp, "m.sqlite")))
A, B, C, D = 700, 850, 1000, 1150            # burst start times
users = [f"u{i}" for i in range(300)]
words = ["hello", "gg", "nice", "lol", "wow", "play", "good", "chat", "game"]
for sec in range(0, 1300):
    burst = any(X <= sec < X + 12 for X in (A, B, C, D))
    for _ in range(rng.poisson(10 if burst else 1.5)):
        txt = "KEKW KEKW" if burst else " ".join(rng.choice(words, 3))
        pipe.agg.add_message(sec + rng.random() * .9, rng.choice(users if burst else users[:30]), txt, 2 if burst else 0)
    # audio: baseline always; a loud spike before burst B only
    af = {"db": -35 + rng.normal(0, 1), "db_peak": -30 + rng.normal(0, 1.2), "centroid": 900, "hf_ratio": 0.10 + rng.normal(0, .01)}
    if B - 6 <= sec < B - 3: af.update(db=-12, db_peak=-8, hf_ratio=0.35)
    pipe.add_audio(sec + 1.0, af)
    # video: baseline always; explosion before A (3 s ahead) and with B (3 s ahead)
    pipe.add_video(sec + 1.0, feats(spike=(A - 3 <= sec < A - 1) or (B - 3 <= sec < B - 1)))
    if sec == C - 2:                          # a "VICTORY" banner appears shortly before burst C
        pipe.add_ocr(sec + 1.0, ["VICTORY"])
    pipe.tick(sec + 1.05)
pipe.flush()
ms = pipe.moments
for m in ms:
    print(" ", m["label"], "trigger", m["trigger_time_s"], "audio", bool(m["audio_lead"]), "visual",
          (m["visual_lead"] or {}).get("kind"), "ocr", [h["text"] for h in m["ocr_hits"]], m["bonuses"])
assert len(ms) == 4
mA, mB, mC, mD = ms
assert mA["label"] == "gameplay" and mA["visual_lead"] and not mA["audio_lead"] and "visual_lead" in mA["bonuses"]
assert abs(mA["trigger_time_s"] - (A - 3 - 6)) <= 1.5, mA["trigger_time_s"]          # visual start - capture delay
assert mB["label"] == "reaction" and mB["audio_lead"] and mB["visual_lead"]
assert abs(mB["trigger_time_s"] - (B - 6 - 6)) <= 1.5, "earliest lead (audio) wins"
assert mC["label"] == "gameplay" and "ocr" in mC["bonuses"] and mC["ocr_hits"][0]["text"] == "victory"
assert abs(mC["trigger_time_s"] - (C - 2 + 1 - 6)) <= 1.5
assert mD["label"] == "chat-hype" and mD["visual_lead"] is None and not mD["ocr_hits"]
print("visual fusion OK\nALL OK")
