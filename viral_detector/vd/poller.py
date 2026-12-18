"""Polls Helix for stream stats (viewers, start time) and new clips."""
import asyncio
import logging
from datetime import datetime, timedelta, timezone

log = logging.getLogger("vd.poller")


def parse_iso(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


class ApiPoller:
    def __init__(self, cfg, channel, app, helix):
        self.cfg, self.channel, self.app, self.helix = cfg["twitch"], channel, app, helix
        self.bid = None
        self.offline_logged = False
        self.seen_clips = {}      # clip id -> vod_offset last seen

    async def run(self):
        while not self.bid:
            try:
                user = await self.helix.get_user(self.channel)
                if user is None:
                    log.error("channel_not_found", extra={"data": {"channel": self.channel}})
                    return
                self.bid = user["id"]
                log.info("helix_ready", extra={"data": {"broadcaster_id": self.bid}})
            except Exception as e:
                log.warning("helix_user_failed", extra={"data": {"error": repr(e)[:150]}})
                await asyncio.sleep(15)
        await asyncio.gather(self._stream_loop(), self._clip_loop())

    # ------------------------------------------------------------------
    async def _stream_loop(self):
        last_title = None
        while True:
            try:
                s = await self.helix.get_stream(self.bid)
                t = self.app.now()
                if s is None:
                    if not self.offline_logged:
                        log.warning("stream_offline_or_not_live")
                        self.offline_logged = True
                else:
                    self.offline_logged = False
                    if not self.app.fixed_start:
                        self.app.pipe.set_stream_start(parse_iso(s["started_at"]))
                    self.app.pipe.add_viewers(t, s["viewer_count"])
                    self.app.store.log_stream(t, self.app.wall(t).isoformat(), s["viewer_count"],
                                              s.get("title", ""), s.get("game_name", ""))
                    if s.get("title") != last_title:
                        last_title = s.get("title")
                        log.info("stream_info", extra={"data": {
                            "title": last_title, "game": s.get("game_name"), "viewers": s["viewer_count"]}})
            except Exception as e:
                log.warning("stream_poll_failed", extra={"data": {"error": repr(e)[:150]}})
            await asyncio.sleep(self.cfg["stream_poll_s"])

    async def _clip_loop(self):
        while True:
            try:
                since = datetime.now(timezone.utc) - timedelta(seconds=self.cfg["clip_lookback_s"])
                clips = await self.helix.get_clips(self.bid, since.strftime("%Y-%m-%dT%H:%M:%SZ"))
                t, new = self.app.now(), 0
                for c in clips:
                    cid, vod = c["id"], c.get("vod_offset")
                    if cid not in self.seen_clips:
                        new += 1
                        self.seen_clips[cid] = vod
                        created_t = (parse_iso(c["created_at"]) - self.app.start_wall).total_seconds()
                        self.app.pipe.add_clip(cid, created_t, vod, c.get("duration"))
                        self.app.store.log_clip(cid, c["created_at"], vod, c.get("duration"),
                                                c.get("creator_name"), c.get("view_count"), t)
                    elif vod is not None and self.seen_clips[cid] is None:
                        # vod_offset is null while live and appears minutes later: fill it in
                        self.seen_clips[cid] = vod
                        self.app.pipe.update_clip_vod(cid, vod)
                        self.app.store.update_clip_vod(cid, vod)
                if new:
                    log.info("new_clips", extra={"data": {"count": new}})
            except Exception as e:
                log.warning("clip_poll_failed", extra={"data": {"error": repr(e)[:150]}})
            await asyncio.sleep(self.cfg["clip_poll_s"])
