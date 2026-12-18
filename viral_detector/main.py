"""Viral moment detector - Phase 4b (chat + clips + viewers + audio + speech + visual, lag-aware fusion).

Usage:  python main.py https://www.twitch.tv/somechannel
"""
import argparse
import asyncio
import logging
import os
import time
from datetime import datetime, timedelta, timezone

from vd.chat_listener import ChatListener
from vd.config import data_path, load_config, parse_channel
from vd.audio import AudioWorker, find_tools
from vd.helix import HelixClient
from vd.poller import ApiPoller
from vd.transcriber import Transcriber
from vd.video import OcrWorker, VideoWorker
from vd.emotes import DEFAULT_EMOTES, count_emotes, fetch_third_party_emotes
from vd.logging_setup import setup_logging
from vd.output import JsonlWriter, Store
from vd.pipeline import Pipeline

log = logging.getLogger("vd.main")


class App:
    """Receives chat events from the listener and feeds the pipeline."""

    def __init__(self, cfg, channel, stream_start):
        self.cfg, self.channel = cfg, channel
        self.fixed_start = stream_start is not None   # user-supplied start wins over Helix
        self.t0 = time.monotonic()
        self.start_wall = datetime.now(timezone.utc)
        offset = (self.start_wall - stream_start).total_seconds() if stream_start else 0.0
        self.writer = JsonlWriter(data_path(cfg, "moments_file"))
        self.store = Store(data_path(cfg, "db_file"), cfg["chat"]["log_raw_chat"], channel)
        self.pipe = Pipeline(cfg, channel, f"https://www.twitch.tv/{channel}", offset,
                             self.start_wall, self.wall, self.writer, self.store)
        self.emotes = set(DEFAULT_EMOTES)
        self.room_id = None
        self.transcriber = None
        tw = cfg["twitch"]
        self.cid = os.environ.get("TWITCH_CLIENT_ID") or tw.get("client_id")
        self.secret = os.environ.get("TWITCH_CLIENT_SECRET") or tw.get("client_secret")
        self.has_api = bool(self.cid and self.secret)
        if not self.has_api:
            self.pipe.clip_wait_s = 0     # no clip data to wait for
            log.warning("no_twitch_credentials", extra={"data": {"mode": "chat-only (Phase 1 behaviour)"}})

    # --- one time reference: seconds since this program started -----------
    def now(self):
        return time.monotonic() - self.t0

    def wall(self, t=None):
        return self.start_wall + timedelta(seconds=self.now() if t is None else t)

    # --- listener callbacks ----------------------------------------------
    def on_room_id(self, room_id):
        if self.room_id or not self.cfg["chat"]["fetch_third_party_emotes"]:
            return
        self.room_id = room_id
        asyncio.get_running_loop().create_task(self._load_emotes(room_id))

    async def _load_emotes(self, room_id):
        self.emotes = await fetch_third_party_emotes(room_id)
        log.info("emote_vocab_ready", extra={"data": {"size": len(self.emotes)}})

    def on_privmsg(self, user, text, tags):
        t = self.now()
        n_emotes = count_emotes(text, tags.get("emotes", ""), self.emotes)
        bits = int(tags.get("bits") or 0)
        self.pipe.agg.add_message(t, user, text, n_emotes, bits)
        self.store.log_message(t, self.wall(t).isoformat(), tags.get("tmi-sent-ts"), user, text, n_emotes, bits)

    def on_usernotice(self, tags, text):
        t, kind_id = self.now(), tags.get("msg-id", "")
        if kind_id in ("sub", "resub"):
            kind, n = "subs", 1
        elif kind_id == "submysterygift":
            kind, n = "gifts", int(tags.get("msg-param-mass-gift-count") or 1)
        elif kind_id in ("subgift", "anonsubgift"):
            if tags.get("msg-param-community-gift-id"):   # already counted by submysterygift
                return
            kind, n = "gifts", 1
        elif kind_id == "raid":
            kind, n = "raids", 1
        else:
            return
        self.pipe.agg.add_notice(t, kind, n)
        self.store.log_notice(t, self.wall(t).isoformat(), kind, n)
        log.info("notice", extra={"data": {"kind": kind, "count": n}})

    def on_audio(self, t_end, feats):
        zs = self.pipe.add_audio(t_end, feats)
        self.store.log_audio(t_end, self.wall(t_end).isoformat(), feats, zs)

    def on_video(self, t_end, feats):
        zs = self.pipe.add_video(t_end, feats)
        self.store.log_video(t_end, self.wall(t_end).isoformat(), feats, zs)

    def on_ocr(self, t, texts):
        for e in self.pipe.add_ocr(t, texts):
            self.store.log_ocr(self.wall(t).isoformat(), e)
            log.info("ocr_event", extra={"data": e})

    def on_speech(self, result):
        events = self.pipe.add_speech(result)
        if self.cfg["speech"]["log_transcript"]:
            for seg in result["segments"]:
                self.store.log_transcript(self.wall(seg["start"]).isoformat(), seg)
        for e in events:
            self.store.log_speech_event(self.wall(e["t"]).isoformat(), e)
            log.info("speech_event", extra={"data": e})

    # --- 1 Hz loop ---------------------------------------------------------
    async def ticker(self):
        last_status = 0
        while True:
            await asyncio.sleep(1.0 - (self.now() % 1.0) + 0.05)
            self.pipe.tick(self.now())
            if self.now() - last_status >= 30 and self.pipe.last:
                last_status = self.now()
                L = self.pipe.last
                log.info("status", extra={"data": {
                    "t_s": int(L["t"]), "state": L["state"], "msg_rate": round(L["f"]["msg_rate"], 2),
                    "chat_z": round(L["z"]["msg_rate"], 2), "clips_seen": len(self.pipe.clips),
                    "audio_z": round(self.pipe.audio.series[-1][1], 2) if self.pipe.audio.series else None,
                    "lag_est_s": None if self.pipe.lag.estimate is None else round(self.pipe.lag.estimate, 1),
                    "moments": len(self.pipe.moments)}})

    async def run(self):
        listener = ChatListener(self.channel, self, self.cfg["chat"]["stale_timeout_s"])
        tasks = [listener.run(), self.ticker()]
        if self.cfg["audio"]["enabled"]:
            worker = AudioWorker(self.cfg, f"https://www.twitch.tv/{self.channel}", self,
                                 data_path(self.cfg, "log_file").parent)
            if self.cfg["speech"]["enabled"]:
                try:
                    import faster_whisper  # noqa: F401
                    self.transcriber = Transcriber(self.cfg, asyncio.get_running_loop(), self.on_speech)
                    self.transcriber.start()
                    worker.on_pcm = self.transcriber.add
                except ImportError:
                    log.error("faster_whisper_missing", extra={"data": {"action": "pip install faster-whisper"}})
            tasks.append(worker.run())
            if self.cfg["visual"]["enabled"]:
                ocr = OcrWorker(asyncio.get_running_loop(), self.on_ocr) if self.cfg["visual"]["ocr"]["enabled"] else None
                tasks.append(VideoWorker(self.cfg, f"https://www.twitch.tv/{self.channel}", self,
                                         data_path(self.cfg, "log_file").parent, ocr=ocr).run())
        helix = None
        if self.has_api:
            helix = HelixClient(self.cid, self.secret)
            tasks.append(ApiPoller(self.cfg, self.channel, self, helix).run())
        try:
            await asyncio.gather(*tasks)
        finally:
            if self.transcriber:
                self.transcriber.stop()
            self.pipe.flush()
            if helix:
                await helix.close()
            self.store.close()


def main():
    ap = argparse.ArgumentParser(description="Twitch viral-moment detector (Phase 1)")
    ap.add_argument("channel", help="Twitch URL or channel name")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--stream-start", help="stream start in UTC, e.g. 2026-12-05T10:30:00Z")
    ap.add_argument("--warmup", type=int, help="override warm-up seconds (handy for testing)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.warmup is not None:
        cfg["baseline"]["warmup_s"] = args.warmup
    setup_logging(data_path(cfg, "log_file"))
    stream_start = None
    ss = args.stream_start or cfg["clock"]["stream_start_utc"]
    if ss:
        stream_start = datetime.fromisoformat(str(ss).replace("Z", "+00:00"))
    channel = parse_channel(args.channel)
    log.info("starting", extra={"data": {"channel": channel, "warmup_s": cfg["baseline"]["warmup_s"]}})
    try:
        asyncio.run(App(cfg, channel, stream_start).run())
    except KeyboardInterrupt:
        log.info("stopped_by_user")


if __name__ == "__main__":
    main()
