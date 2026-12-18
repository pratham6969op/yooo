"""Offline test: fake chat with one burst. No internet needed.
Run from the project folder:  python tests/test_synthetic.py
"""
import sys, tempfile, os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vd.config import load_config
from vd.output import JsonlWriter, Store
from vd.pipeline import Pipeline
from vd.chat_listener import parse_irc_line
from vd.emotes import count_emotes

# --- parser checks ---------------------------------------------------------
line = "@badges=;display-name=Bob;emotes=25:0-4;room-id=123;bits=100 :bob!bob@bob.tmi.twitch.tv PRIVMSG #chan :Kappa KEKW hi"
tags, prefix, cmd, params, trailing = parse_irc_line(line)
assert cmd == "PRIVMSG" and trailing == "Kappa KEKW hi" and tags["room-id"] == "123"
assert count_emotes(trailing, tags["emotes"], {"KEKW"}) == 2
assert parse_irc_line("PING :tmi.twitch.tv")[2] == "PING"
print("parser OK")

# --- synthetic stream ------------------------------------------------------
cfg = load_config(Path(__file__).resolve().parent.parent / "config.yaml")
tmp = tempfile.mkdtemp()
start = datetime.now(timezone.utc)
wall = lambda t=None: start + timedelta(seconds=0 if t is None else t)
writer = JsonlWriter(os.path.join(tmp, "m.jsonl"))
store = Store(os.path.join(tmp, "m.sqlite"))
pipe = Pipeline(cfg, "testchan", "https://twitch.tv/testchan", 0.0, start, wall, writer, store)

rng = np.random.default_rng(1)
words = ["hello", "gg", "nice", "lol", "wow", "what", "play", "good", "chat", "game", "ok", "yes"]
users = [f"user{i}" for i in range(400)]
BURSTS = [(700, 715), (1000, 1010)]          # real-time bursts in chat
for sec in range(0, 1300):
    in_burst = any(a <= sec < b for a, b in BURSTS)
    n = rng.poisson(14 if in_burst else 1.5)
    for _ in range(n):
        t = sec + rng.random() * 0.9
        if in_burst:
            text = rng.choice(["KEKW KEKW", "LETSGOOO", "OMEGALUL", "NO WAY", "KEKW"])
            pipe.agg.add_message(t, rng.choice(users), str(text), 1 if "KEKW" in text or "OMEGALUL" in text else 0)
        else:
            pipe.agg.add_message(t, rng.choice(users[:30]), " ".join(rng.choice(words, 3)), 0)
    pipe.tick(sec + 1.05)
pipe.flush()

print(f"moments found: {len(pipe.moments)}")
for m in pipe.moments:
    print(" ", m["label"], "trigger", m["trigger_time_s"], "clip", m["clip_start_s"], "->", m["clip_end_s"],
          "score", m["score"], "conf", m["confidence"])
assert len(pipe.moments) == 2, "expected exactly the 2 planted bursts"
assert 700 - 15 <= pipe.moments[0]["trigger_time_s"] + 6 <= 716
store.close()
print("ALL OK")
