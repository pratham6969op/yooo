"""Output: JSONL moments (for your downloader) + SQLite raw log (for training later)."""
import json
import sqlite3
import time
from pathlib import Path

FEATURES = ["msg_rate", "emote_density", "chatter_rate", "repeat_ratio", "caps_ratio"]


class JsonlWriter:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, obj: dict):
        # open/close per write so another program can read the file at any time
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")


class Store:
    def __init__(self, path, log_raw_chat=True, channel=None):
        self.db = sqlite3.connect(path)
        self.channel = channel
        self.log_raw_chat = log_raw_chat
        zcols = ", ".join(f"z_{n} REAL" for n in FEATURES)
        self.db.executescript(f"""
        CREATE TABLE IF NOT EXISTS metrics (
            t_s REAL, utc TEXT, msgs INTEGER, msg_rate REAL, emote_density REAL,
            chatter_rate REAL, unique_ratio REAL, repeat_ratio REAL, caps_ratio REAL,
            subs INTEGER, gifts INTEGER, bits INTEGER, raids INTEGER, {zcols}, state TEXT);
        CREATE TABLE IF NOT EXISTS messages (
            t_s REAL, utc TEXT, sent_ts_ms TEXT, user TEXT, text TEXT, emotes INTEGER, bits INTEGER);
        CREATE TABLE IF NOT EXISTS notices (t_s REAL, utc TEXT, kind TEXT, count INTEGER);
        CREATE TABLE IF NOT EXISTS stream_stats (t_s REAL, utc TEXT, viewers INTEGER, title TEXT, game TEXT);
        CREATE TABLE IF NOT EXISTS audio_metrics (t_s REAL, utc TEXT, db REAL, db_peak REAL, centroid REAL,
            hf_ratio REAL, z_db REAL, z_db_peak REAL, z_hf_ratio REAL, z_audio REAL);
        CREATE TABLE IF NOT EXISTS transcript (t_s REAL, utc TEXT, start_s REAL, end_s REAL, text TEXT);
        CREATE TABLE IF NOT EXISTS speech_events (t_s REAL, utc TEXT, kind TEXT, weight REAL, text TEXT);
        CREATE TABLE IF NOT EXISTS video_metrics (t_s REAL, utc TEXT, motion REAL, cut REAL, flash REAL,
            z_motion REAL, z_cut REAL, z_flash REAL, z_visual REAL);
        CREATE TABLE IF NOT EXISTS ocr_events (t_s REAL, utc TEXT, text TEXT, weight REAL);
        CREATE TABLE IF NOT EXISTS clips (clip_id TEXT PRIMARY KEY, created_at TEXT, vod_offset INTEGER,
            duration REAL, creator TEXT, view_count INTEGER, seen_t_s REAL);
        """)
        try:                                   # databases made by Phase 2-4b have no channel column
            self.db.execute("ALTER TABLE clips ADD COLUMN channel TEXT")
        except sqlite3.OperationalError:
            pass
        self._last_commit = time.time()

    def log_metrics(self, t, utc, f, zs, state):
        cols = ["msgs", "msg_rate", "emote_density", "chatter_rate", "unique_ratio",
                "repeat_ratio", "caps_ratio", "subs", "gifts", "bits", "raids"]
        row = [t, utc] + [f[c] for c in cols] + [zs.get(n, 0.0) for n in FEATURES] + [state]
        self.db.execute(f"INSERT INTO metrics VALUES ({','.join('?' * len(row))})", row)
        self._maybe_commit()

    def log_message(self, t, utc, sent_ts, user, text, emotes, bits):
        if self.log_raw_chat:
            self.db.execute("INSERT INTO messages VALUES (?,?,?,?,?,?,?)",
                            (t, utc, sent_ts, user, text, emotes, bits))

    def log_notice(self, t, utc, kind, count):
        self.db.execute("INSERT INTO notices VALUES (?,?,?,?)", (t, utc, kind, count))

    def log_stream(self, t, utc, viewers, title, game):
        self.db.execute("INSERT INTO stream_stats VALUES (?,?,?,?,?)", (t, utc, viewers, title, game))

    def log_clip(self, cid, created_at, vod, duration, creator, views, seen_t):
        self.db.execute("INSERT OR IGNORE INTO clips (clip_id, created_at, vod_offset, duration, creator, view_count,"
                        " seen_t_s, channel) VALUES (?,?,?,?,?,?,?,?)",
                        (cid, created_at, vod, duration, creator, views, seen_t, self.channel))

    def log_audio(self, t, utc, f, zs):
        self.db.execute("INSERT INTO audio_metrics VALUES (?,?,?,?,?,?,?,?,?,?)",
                        (t, utc, f["db"], f["db_peak"], f["centroid"], f["hf_ratio"],
                         zs["db"], zs["db_peak"], zs["hf_ratio"], zs["z_audio"]))

    def log_transcript(self, utc, seg):
        self.db.execute("INSERT INTO transcript VALUES (?,?,?,?,?)", (seg["start"], utc, seg["start"], seg["end"], seg["text"]))

    def log_speech_event(self, utc, e):
        self.db.execute("INSERT INTO speech_events VALUES (?,?,?,?,?)", (e["t"], utc, e["kind"], e["weight"], e["text"]))

    def log_video(self, t, utc, f, zs):
        self.db.execute("INSERT INTO video_metrics VALUES (?,?,?,?,?,?,?,?,?)",
                        (t, utc, f["motion"], f["cut"], f["flash"], zs["motion"], zs["cut"], zs["flash"], zs["z_visual"]))

    def log_ocr(self, utc, e):
        self.db.execute("INSERT INTO ocr_events VALUES (?,?,?,?)", (e["t"], utc, e["text"], e["weight"]))

    def update_clip_vod(self, cid, vod):
        self.db.execute("UPDATE clips SET vod_offset=? WHERE clip_id=?", (vod, cid))

    def _maybe_commit(self):
        if time.time() - self._last_commit > 5:
            self.db.commit()
            self._last_commit = time.time()

    def close(self):
        self.db.commit()
        self.db.close()
