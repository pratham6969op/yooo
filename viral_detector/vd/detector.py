"""Spike detection + scoring + moment building (Phase 1: chat only)."""
import logging

from .baseline import RobustBaseline
from .output import FEATURES

log = logging.getLogger("vd.detector")


class Detector:
    def __init__(self, cfg, channel, stream_url, time_offset_s, start_wall, wall_fn):
        self.cfg = cfg
        self.d = cfg["detector"]
        self.tm = cfg["timing"]
        self.channel = channel
        self.stream_url = stream_url
        self.offset = time_offset_s          # seconds between stream start and our t=0
        self.has_stream_start = time_offset_s != 0.0
        self.start_wall = start_wall
        self.wall = wall_fn                  # t -> datetime (UTC)
        b = cfg["baseline"]
        self.base = {
            n: RobustBaseline(b["rolling_window_s"], b["min_samples"],
                              cfg["features"][n]["abs_floor"], b["rel_floor"], b["winsor_k"])
            for n in FEATURES
        }
        self.window_s = cfg["chat"]["window_s"]
        self.state = "WARMUP"
        self.streak = 0
        self.streak_start = 0.0
        self.below = 0
        self.cooldown_until = 0.0
        self.ev = None

    def set_offset(self, offset_s):
        self.offset = offset_s
        self.has_stream_start = True

    # ------------------------------------------------------------------
    def process(self, sec, feats, counts):
        """Call once per finished second. Returns (z-scores, moment or None)."""
        t = sec + 1.0
        zs = {n: self.base[n].z(feats[n]) for n in FEATURES}
        for n in FEATURES:                       # update AFTER measuring z
            self.base[n].update(feats[n])

        moment = None
        if t < self.cfg["baseline"]["warmup_s"]:
            self.state = "WARMUP"
        else:
            if self.state == "WARMUP":
                self.state = "IDLE"
                log.info("warmup_done", extra={"data": {"t_s": t}})
            moment = self._step(t, feats, zs, counts)
        return zs, moment

    # ------------------------------------------------------------------
    def _step(self, t, f, zs, counts):
        d = self.d
        primary = zs[d["primary_feature"]]
        if self.state == "IDLE":
            hot = primary >= d["z_threshold"] and f["msgs"] >= d["min_window_msgs"]
            if t < self.cooldown_until or not hot:
                self.streak = 0
                return None
            if self.streak == 0:
                self.streak_start = t
            self.streak += 1
            if self.streak >= d["min_duration_s"]:
                self.state = "ACTIVE"
                self.below = 0
                self.ev = {"start_t": self.streak_start, "last_hot_t": t,
                           "maxz": {n: 0.0 for n in FEATURES},
                           "gifts": 0, "bits": 0, "raids": 0, "subs": 0}
                log.info("event_start", extra={"data": {"t_s": t, "primary_z": round(primary, 2)}})
                self._track(f, zs)
            return None

        # ACTIVE
        self._track(f, zs)
        if primary >= d["decay_z"]:
            self.ev["last_hot_t"] = t
            self.below = 0
        else:
            self.below += 1
        if self.below >= d["decay_hold_s"] or t - self.ev["start_t"] > d["max_event_s"]:
            return self._finish(counts)
        return None

    def _track(self, f, zs):
        for n in FEATURES:
            self.ev["maxz"][n] = max(self.ev["maxz"][n], zs[n])
        for k in ("gifts", "bits", "raids", "subs"):
            self.ev[k] = max(self.ev[k], f[k])

    def flush(self, counts):
        """Call on shutdown so an unfinished event is not lost."""
        if self.state == "ACTIVE":
            return self._finish(counts)
        return None

    # ------------------------------------------------------------------
    def _finish(self, counts):
        ev, d, tm = self.ev, self.d, self.tm
        self.state, self.streak, self.ev = "IDLE", 0, None
        self.cooldown_until = ev["last_hot_t"] + d["cooldown_s"]

        feats_cfg = self.cfg["features"]
        cap = d["z_cap"]
        wsum = sum(feats_cfg[n]["weight"] for n in FEATURES)
        score = sum(feats_cfg[n]["weight"] * min(max(ev["maxz"][n], 0), cap) / cap for n in FEATURES) / wsum
        n_signals = sum(1 for n in FEATURES if ev["maxz"][n] >= d["secondary_z"])

        ok = n_signals >= d["min_signals"]
        if d["mode"] == "score_and_signals":
            ok = ok and score >= d["score_threshold"]
        detail = {"score": round(score, 3), "n_signals": n_signals,
                  "maxz": {k: round(v, 2) for k, v in ev["maxz"].items()},
                  "thresholds": {"score": d["score_threshold"], "min_signals": d["min_signals"],
                                 "secondary_z": d["secondary_z"]}}
        if not ok:
            log.info("event_rejected", extra={"data": detail})
            return None

        # Peak second = busiest 3-second stretch of chat around the event
        lo = max(0, int(ev["start_t"] - self.window_s))
        hi = int(ev["last_hot_t"])
        c = dict(counts)
        peak_s = max(range(lo, hi + 1), key=lambda s: c.get(s - 1, 0) + c.get(s, 0) + c.get(s + 1, 0)) + 0.5
        decay_end = ev["last_hot_t"]

        trigger = peak_s - tm["chat_lag_s"]          # Phase 1 has no audio, so we assume the lag
        clip_start = max(0.0, trigger - tm["pre_roll_s"])
        clip_end = max(decay_end + tm["post_roll_s"], clip_start + tm["min_clip_len_s"])

        lab = self.cfg["labels"]
        if ev["raids"] > 0:
            label = "raid"
        elif ev["gifts"] >= lab["gift_surge"] or ev["bits"] >= lab["bits_surge"]:
            label = "sub-surge"
        else:
            label = "chat-hype"

        confidence = min(1.0, 0.45 * score / 0.6 + 0.35 * n_signals / len(FEATURES)
                         + 0.2 * min((decay_end - ev["start_t"]) / 20.0, 1.0))
        o = self.offset
        r = lambda x: round(x, 2)
        moment = {
            "stream_url": self.stream_url,
            "channel": self.channel,
            "stream_start_utc": self._stream_start_iso(),
            "time_origin": "stream_start" if self.has_stream_start else "monitor_start",
            "trigger_time_s": r(trigger + o),
            "clip_start_s": r(clip_start + o),
            "clip_end_s": r(clip_end + o),
            "vod_offset_s": r(clip_start + o),
            "chat_peak_s": r(peak_s + o),
            "chat_decay_end_s": r(decay_end + o),
            "score": r(score),
            "confidence": r(max(0.0, confidence)),
            "label": label,
            "signals": {"chat_z": r(ev["maxz"]["msg_rate"]),
                        "emote_density_z": r(ev["maxz"]["emote_density"]),
                        "chatter_rate_z": r(ev["maxz"]["chatter_rate"]),
                        "repeat_ratio_z": r(ev["maxz"]["repeat_ratio"]),
                        "caps_ratio_z": r(ev["maxz"]["caps_ratio"]),
                        "gifted_subs": ev["gifts"], "bits": ev["bits"], "raids": ev["raids"]},
            "detected_at_utc": self.wall(None).isoformat(),
            "_meta": {"start_t": ev["start_t"], "last_hot_t": decay_end, "trigger_t": trigger, "peak_t": peak_s,
                      "base_score": score, "base_conf": max(0.0, confidence),
                      "gifts": ev["gifts"], "bits": ev["bits"], "raids": ev["raids"]},
        }
        log.info("moment_flagged", extra={"data": {**detail, "trigger_time_s": moment["trigger_time_s"]}})
        return moment

    def _stream_start_iso(self):
        from datetime import timedelta
        return (self.start_wall - timedelta(seconds=self.offset)).isoformat()
