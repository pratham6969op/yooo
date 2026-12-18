"""Offline Phase 2 test: mocked Helix API + clip/viewer fusion.  python tests/test_phase2.py"""
import asyncio, os, sys, tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vd.config import load_config
from vd.helix import HelixClient
from vd.output import JsonlWriter, Store
from vd.pipeline import Pipeline

# ---------- 1. Helix client against a fake Twitch ----------
calls = {"token": 0, "n401": 0}
def handler(req: httpx.Request):
    if req.url.path == "/oauth2/token":
        calls["token"] += 1
        return httpx.Response(200, json={"access_token": f"tok{calls['token']}"})
    if req.headers["Authorization"] == "Bearer tok1" and calls["n401"] == 0:
        calls["n401"] = 1
        return httpx.Response(401, json={})                 # simulate expired token once
    assert req.headers["Client-Id"] == "cid"
    if req.url.path.endswith("/users"):
        return httpx.Response(200, json={"data": [{"id": "42", "login": "chan"}]})
    if req.url.path.endswith("/streams"):
        return httpx.Response(200, json={"data": []})        # offline
    if req.url.path.endswith("/clips"):
        assert req.url.params["broadcaster_id"] == "42" and "started_at" in req.url.params
        return httpx.Response(200, json={"data": [{"id": "c1", "created_at": "2026-12-05T10:00:00Z", "vod_offset": None}]})
    return httpx.Response(404)

async def helix_test():
    h = HelixClient("cid", "secret", transport=httpx.MockTransport(handler))
    assert (await h.get_user("chan"))["id"] == "42"
    assert calls["token"] == 2, "should re-fetch token after 401"
    assert await h.get_stream("42") is None
    assert (await h.get_clips("42", "2026-12-05T09:00:00Z"))[0]["id"] == "c1"
    await h.close()
asyncio.run(helix_test())
print("helix client OK")

# ---------- 2. Fusion ----------
cfg = load_config(ROOT / "config.yaml")
tmp = tempfile.mkdtemp()
start = datetime.now(timezone.utc)
wall = lambda t=None: start + timedelta(seconds=0 if t is None else t)
pipe = Pipeline(cfg, "chan", "https://twitch.tv/chan", 0.0, start, wall,
                JsonlWriter(os.path.join(tmp, "m.jsonl")), Store(os.path.join(tmp, "m.sqlite")))

rng = np.random.default_rng(3)
users = [f"u{i}" for i in range(300)]
words = ["hello", "gg", "nice", "lol", "wow", "play", "good", "chat", "game"]
for sec in range(0, 1000):
    burst = 700 <= sec < 715
    for _ in range(rng.poisson(5 if burst else 1.5)):
        txt = "KEKW KEKW" if burst else " ".join(rng.choice(words, 3))
        pipe.agg.add_message(sec + rng.random() * .9, rng.choice(users if burst else users[:30]), txt, 2 if burst else 0)
    if sec % 60 == 0:                                       # viewers: flat, then a jump after the burst
        pipe.add_viewers(sec, 1000 + (400 if sec >= 720 else 0) + int(rng.integers(-5, 5)))
    if sec == 730:                                          # two viewers clip the moment
        pipe.add_clip("a", 726, None, 30); pipe.add_clip("b", 731, None, 30)
    pipe.tick(sec + 1.05)
pipe.flush()

assert len(pipe.moments) == 1, pipe.moments
m = pipe.moments[0]
print({k: m[k] for k in ("trigger_time_s", "chat_score", "score", "confidence", "clip_confirmed", "bonuses")})
assert m["clip_confirmed"] and m["signals"]["clip_rate"] == 2
assert m["score"] >= m["chat_score"] and m["score"] <= 1.0 and "_meta" not in m  # chat score can already be capped at 1.0
assert "viewer_jump" in m["bonuses"], "viewer jump should add a bonus"
print("fusion OK\nALL OK")
