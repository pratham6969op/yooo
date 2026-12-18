"""Glue + Phase 2 fusion: chat score + clip / event / viewer bonuses."""
import logging
from collections import deque
from datetime import timedelta

from .audio_events import AudioTracker
from .baseline import RobustBaseline
from .detector import Detector
from .features import ChatAggregator
from .lag import LagEstimator
from .speech import SpeechTracker
from .visual import VisualTracker

log = logging.getLogger("vd.pipeline")


class Pipeline:
    def __init__(self, cfg, channel, stream_url, time_offset_s, start_wall, wall_fn, writer, store):
        self.cfg = cfg
        self.agg = ChatAggregator(cfg["chat"]["window_s"], cfg["chat"]["min_ratio_msgs"])
        self.det = Detector(cfg, channel, stream_url, time_offset_s, start_wall, wall_fn)
        self.writer, self.store, self.wall, self.start_wall = writer, store, wall_fn, start_wall
        self.last, self.moments = {}, []
        # Phase 2 state
        self.clip_wait_s = cfg["fusion"]["clip_wait_s"]   # main.py sets 0 if there are no API credentials
        self.pending = []                                 # [(ready_at_t, moment)]
        self.clips = {}                                   # id -> {"created_t", "vod_offset", "duration"}
        v = cfg["viewers"]
        self.viewer_base = RobustBaseline(60, v["min_samples"], v["abs_floor"], 0.0, 4.0)
        self.viewer_z = deque(maxlen=200)                 # (t, z)
        self._last_viewers = None                         # (t, count)
        # Phase 3 state
        self.audio = AudioTracker(cfg)
        self.lag = LagEstimator(cfg)
        # Phase 4 state
        self.speech = SpeechTracker(cfg)
        # Phase 4b state
        self.visual = VisualTracker(cfg)
        self._next_lag_t = cfg["lag"]["estimate_every_s"]

    # ---- Helix inputs ----------------------------------------------------
    def set_stream_start(self, stream_start_dt):
        offset = (self.start_wall - stream_start_dt).total_seconds()
        if not self.det.has_stream_start or abs(offset - self.det.offset) > 1.0:
            self.det.set_offset(offset)
            log.info("stream_start_set", extra={"data": {
                "stream_start_utc": stream_start_dt.isoformat(), "already_live_for_s": int(offset)}})

    def add_viewers(self, t, count):
        """Viewer-count change per minute, as a fraction of the audience (scale-free)."""
        if self._last_viewers and t > self._last_viewers[0]:
            pt, pc = self._last_viewers
            delta = (count - pc) / max(pc, 1) / ((t - pt) / 60.0)
            z = self.viewer_base.z(delta)
            self.viewer_base.update(delta)
            self.viewer_z.append((t, z))
        self._last_viewers = (t, count)

    def add_audio(self, t_end, feats):
        return self.audio.add(t_end, feats)

    def add_video(self, t_end, feats):
        return self.visual.add(t_end, feats)

    def add_ocr(self, t, texts):
        return self.visual.add_ocr(t, texts)

    def add_speech(self, result):
        return self.speech.add_result(result)

    def add_clip(self, clip_id, created_t, vod_offset, duration):
        self.clips[clip_id] = {"created_t": created_t, "vod_offset": vod_offset, "duration": duration}

    def update_clip_vod(self, clip_id, vod_offset):
        if clip_id in self.clips:
            self.clips[clip_id]["vod_offset"] = vod_offset

    # ---- main loop -------------------------------------------------------
    def tick(self, t_now):
        for sec, feats in self.agg.advance(t_now):
            zs, moment = self.det.process(sec, feats, self.agg.counts)
            self.last = {"t": sec + 1, "f": feats, "z": zs, "state": self.det.state}
            if self.store:
                self.store.log_metrics(sec + 1, self.wall(sec + 1).isoformat(), feats, zs, self.det.state)
            if moment:
                self.pending.append((t_now + self.clip_wait_s, moment))
        if t_now >= self._next_lag_t:
            self._next_lag_t = t_now + self.cfg["lag"]["estimate_every_s"]
            self.lag.update(t_now, self.audio.series, self.agg.counts)
        self._release(t_now)

    def flush(self):
        m = self.det.flush(self.agg.counts)
        if m:
            self.pending.append((0, m))
        self._release(float("inf"), final=True)

    def _release(self, t_now, final=False):
        keep = []
        for ready_at, m in self.pending:
            if t_now >= ready_at:
                self._finalize(m, min(t_now, self.agg._last_final + 1) if final else t_now)
            else:
                keep.append((ready_at, m))
        self.pending = keep

    # ---- fusion ------------------------------------------------------------
    def _set_times(self, m, trigger, decay_end, peak_t):
        tm, o = self.det.tm, self.det.offset
        floor = -o if self.det.has_stream_start else 0.0
        clip_start = max(floor, trigger - tm["pre_roll_s"])
        clip_end = max(decay_end + tm["post_roll_s"], clip_start + tm["min_clip_len_s"])
        r = lambda x: round(x, 2)
        m.update(trigger_time_s=r(trigger + o), clip_start_s=r(clip_start + o), clip_end_s=r(clip_end + o),
                 vod_offset_s=r(clip_start + o), chat_peak_s=r(peak_t + o), chat_decay_end_s=r(decay_end + o),
                 stream_start_utc=self.det._stream_start_iso(),
                 time_origin="stream_start" if self.det.has_stream_start else "monitor_start")

    def _finalize(self, m, t_now):
        fz, lab, au = self.cfg["fusion"], self.cfg["labels"], self.cfg["audio"]
        bon, meta = fz["bonus"], m.pop("_meta")
        matched = [c for c in self.clips.values()
                   if meta["trigger_t"] - 5 <= c["created_t"] <= meta["last_hot_t"] + fz["clip_match_after_s"]]
        vz = max((z for t, z in self.viewer_z if meta["start_t"] - 60 <= t <= t_now), default=0.0)

        # --- lag-aware audio lead: loud spike, then chat peak 'lag_min..lag_max' seconds later ---
        lg, peak_t = self.cfg["lag"], meta["peak_t"]
        audio_on = self.audio.last_t is not None and (peak_t - self.audio.last_t) < 60
        lead, isolated = None, False
        if audio_on:
            cands = self.audio.events_between(peak_t - lg["max_s"], peak_t - lg["min_s"])
            if cands:
                lead = max(cands, key=lambda e: e["peak_z"])
            else:
                isolated = bool(self.audio.events_between(peak_t - lg["max_s"] - 10, peak_t + 5))
        # --- speech: surprise words / punchlines just before or around the chat peak ---
        sp = self.cfg["speech"]
        speech_on = self.speech.last_t is not None and (peak_t - self.speech.last_t) < 60
        hits = self.speech.events_between(peak_t - sp["window_before_s"], peak_t + sp["window_after_s"]) if speech_on else []
        speech_score = min(sum(h["weight"] for h in hits), sp["cap"]) / sp["cap"] if hits else 0.0
        speech_lead = None
        pre = [h for h in hits if h["kind"] in ("keyword", "qa_punchline", "repeat", "exclaim")
               and h["t"] <= peak_t - lg["min_s"]]
        if pre:
            speech_lead = min(pre, key=lambda h: h["t"])
        # --- visual: big on-screen change shortly before the chat peak; on-screen text around it ---
        vs = self.cfg["visual"]
        vis_on = self.visual.last_t is not None and (peak_t - self.visual.last_t) < 60
        vlead, ocr_hits = None, []
        if vis_on:
            vc = self.visual.events_between(peak_t - lg["max_s"], peak_t - lg["min_s"])
            if vc:
                vlead = max(vc, key=lambda e: e["peak_z"])
            ocr_hits = self.visual.ocr_between(peak_t - vs["window_before_s"], peak_t + vs["window_after_s"])
        ocr_score = min(sum(h["weight"] for h in ocr_hits), vs["ocr"]["cap"]) / vs["ocr"]["cap"] if ocr_hits else 0.0
        ocr_lead = min((h for h in ocr_hits if h["t"] <= peak_t - lg["min_s"]), key=lambda h: h["t"], default=None)
        if fz["require_lag_pattern"] and (audio_on or speech_on or vis_on) and not (lead or speech_lead or vlead or ocr_lead):
            log.info("moment_rejected_no_audio_lead", extra={"data": {"chat_peak_s": round(peak_t, 1)}})
            return

        # --- times: audio lead gives a measured trigger; otherwise chat peak minus lag ---
        est = self.lag.estimate
        # the earliest lead wins (each corrected for how far behind live its source is)
        leads = []
        if lead:
            leads.append(lead["start_t"] - au["capture_delay_s"])
        if speech_lead:
            leads.append(speech_lead["t"] - au["capture_delay_s"])
        if vlead:
            leads.append(vlead["start_t"] - vs["capture_delay_s"])
        if ocr_lead:
            leads.append(ocr_lead["t"] - vs["capture_delay_s"])
        if leads:
            trigger = min(leads)
        else:
            trigger = peak_t - (est if est is not None else self.cfg["timing"]["chat_lag_s"])
        self._set_times(m, trigger, meta["last_hot_t"], peak_t)

        b = {}
        if matched:
            b["clips"] = min(len(matched) * bon["clip_each"], bon["clip_max"])
        if meta["gifts"] >= lab["gift_surge"]:
            b["gift_surge"] = bon["gift_surge"]
        if meta["bits"] >= lab["bits_surge"]:
            b["bits_surge"] = bon["bits_surge"]
        if meta["raids"] > 0:
            b["raid"] = bon["raid"]
        if vz >= fz["viewer_z"]:
            b["viewer_jump"] = bon["viewer"]
        if lead:
            b["audio_lead"] = bon["audio_lead"]
            if lead["kind"] != "loud":
                b["audio_kind"] = bon["audio_kind"]
        elif isolated:
            b["audio_isolated"] = bon["audio_isolated"]
        if speech_score > 0:
            b["speech"] = bon["speech"] * speech_score
        if vlead:
            b["visual_lead"] = bon["visual_lead"]
        if ocr_score > 0:
            b["ocr"] = bon["ocr"] * ocr_score
        total = sum(b.values())

        m["chat_score"] = round(meta["base_score"], 2)
        m["score"] = round(min(1.0, meta["base_score"] + total), 2)
        m["confidence"] = round(min(1.0, meta["base_conf"] + fz["confidence_bonus_share"] * total), 2)
        if (lead or speech_lead) and m["label"] == "chat-hype":
            m["label"] = "reaction"
        elif (vlead or ocr_lead) and m["label"] == "chat-hype":
            m["label"] = "gameplay"
        s = m["signals"]
        s["clip_rate"] = len(matched)
        s["viewer_delta_z"] = round(vz, 2)
        s["audio_db_z"] = lead["peak_z"] if lead else None
        s["audio_lag_s"] = round(peak_t - lead["peak_t"], 1) if lead else None
        s["speech_score"] = round(speech_score, 2)
        s["visual_z"] = vlead["peak_z"] if vlead else None
        s["visual_lag_s"] = round(peak_t - vlead["peak_t"], 1) if vlead else None
        s["ocr_score"] = round(ocr_score, 2)
        s["est_chat_lag_s"] = round(est, 1) if est is not None else None
        m["audio_lead"] = {"kind": lead["kind"], "audio_peak_s": round(lead["peak_t"] + self.det.offset, 2),
                           "peak_z": lead["peak_z"], "hf_z": lead["hf_z"]} if lead else None
        m["speech_hits"] = [{"t_s": round(h["t"] + self.det.offset, 2), "kind": h["kind"], "text": h["text"]}
                            for h in sorted(hits, key=lambda h: -h["weight"])[:5]]
        m["visual_lead"] = {"kind": vlead["kind"], "visual_peak_s": round(vlead["peak_t"] + self.det.offset, 2),
                            "peak_z": vlead["peak_z"]} if vlead else None
        m["ocr_hits"] = [{"t_s": round(h["t"] + self.det.offset, 2), "text": h["text"]} for h in ocr_hits[:5]]
        m["clip_confirmed"] = len(matched) > 0
        m["clip_vod_offsets"] = [c["vod_offset"] for c in matched if c["vod_offset"] is not None]
        m["bonuses"] = {k: round(v, 2) for k, v in b.items()}
        log.info("moment_final", extra={"data": {"trigger_time_s": m["trigger_time_s"], "score": m["score"],
                                                 "chat_score": m["chat_score"], "bonuses": m["bonuses"],
                                                 "audio_lead": m["audio_lead"]}})
        self.moments.append(m)
        if self.writer:
            self.writer.write(m)
