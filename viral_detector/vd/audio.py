"""Audio capture: streamlink -> ffmpeg -> 1-second PCM chunks -> features.

streamlink gives us the live stream (and filters Twitch ads), ffmpeg turns it into raw
16 kHz mono PCM. Everything stays local; nothing is saved to disk.
"""
import asyncio
import logging
import os
import shutil
import subprocess
import threading
from pathlib import Path

from .audio_features import analyze_second

log = logging.getLogger("vd.audio")


def find_tools(cfg):
    a = cfg["audio"]
    sl = a.get("streamlink_path") or shutil.which("streamlink")
    ff = a.get("ffmpeg_path") or shutil.which("ffmpeg")
    return sl, ff


class AudioWorker:
    def __init__(self, cfg, stream_url, app, log_dir, source_cmds=None):
        self.a = cfg["audio"]
        self.url, self.app, self.log_dir = stream_url, app, Path(log_dir)
        self.sr = self.a["sample_rate"]
        self.chunk_bytes = self.sr * 2                    # 1 s of 16-bit mono
        self.source_cmds = source_cmds                    # tests can replace streamlink
        self.n = 0
        self.anchor = None
        self.procs = []
        self.name = "audio"
        self.on_pcm = None                                # optional: raw audio consumer (Whisper)

    # ---- chunk handling (runs on the asyncio thread) ----------------------
    def feed(self, pcm: bytes, t_arrival: float):
        self.n += 1
        # Clock: a stream never delivers audio faster than real time in the long run, so the
        # latest (arrival - index) is our best clock; bursts at start-up don't push it earlier.
        cand = t_arrival - self.n
        self.anchor = cand if self.anchor is None else max(self.anchor, cand)
        if self.n <= self.a["startup_skip_s"]:
            return                                        # initial catch-up burst: stale audio
        t_end = self.anchor + self.n
        self.app.on_audio(t_end, analyze_second(pcm, self.sr))
        if self.on_pcm:
            self.on_pcm(pcm, t_end)

    # ---- process management --------------------------------------------------
    def _commands(self, sl, ff):
        ff_cmd = [ff, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-vn",
                  "-ac", "1", "-ar", str(self.sr), "-f", "s16le", "pipe:1"]
        sl_cmd = [sl, "--stdout", "--quiet", *self.a["streamlink_args"], self.url, self.a["stream_quality"]]
        return sl_cmd, ff_cmd

    def _start(self, sl, ff):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        err = open(self.log_dir / "audio_tools.log", "ab")
        sl_cmd, ff_cmd = self.source_cmds(ff) if self.source_cmds else self._commands(sl, ff)
        p1 = subprocess.Popen(sl_cmd, stdout=subprocess.PIPE, stderr=err, creationflags=flags) \
            if not self.source_cmds else None
        if self.source_cmds:      # test mode: ffmpeg reads a local file directly
            p2 = subprocess.Popen(ff_cmd, stdout=subprocess.PIPE, stderr=err, creationflags=flags)
        else:
            p2 = subprocess.Popen(ff_cmd, stdin=p1.stdout, stdout=subprocess.PIPE, stderr=err, creationflags=flags)
            p1.stdout.close()
        self.procs = [p for p in (p1, p2) if p]
        return p2

    def _kill(self):
        for p in self.procs:
            try:
                p.kill()
            except Exception:
                pass
        self.procs = []

    def _reader(self, ffproc, loop, stop):
        """Thread: blocking reads of exactly 1 s of audio."""
        while not stop.is_set():
            data = ffproc.stdout.read(self.chunk_bytes)
            if len(data) < self.chunk_bytes:
                break
            loop.call_soon_threadsafe(self.feed, data, self.app.now())
        loop.call_soon_threadsafe(stop.set)

    async def run(self):
        sl, ff = find_tools(self.app.cfg)
        if not ff or (not sl and not self.source_cmds):
            log.error(f"{self.name}_tools_missing", extra={"data": {
                "streamlink": sl, "ffmpeg": ff, "action": "audio disabled; see README to install them"}})
            return
        loop = asyncio.get_running_loop()
        while True:
            stop = threading.Event()
            self.n, self.anchor = 0, None
            try:
                ffproc = self._start(sl, ff)
                log.info(f"{self.name}_started", extra={"data": {"url": self.url}})
                t = threading.Thread(target=self._reader, args=(ffproc, loop, stop), daemon=True)
                t.start()
                while not stop.is_set():
                    await asyncio.sleep(1)
                log.warning(f"{self.name}_stream_ended", extra={"data": {
                    "retry_in_s": self.a["restart_wait_s"], "hint": "see data/audio_tools.log if unexpected"}})
            except asyncio.CancelledError:
                stop.set()
                raise
            except Exception as e:
                log.warning(f"{self.name}_failed", extra={"data": {"error": repr(e)[:150]}})
            finally:
                self._kill()
            if self.source_cmds:
                return
            await asyncio.sleep(self.a["restart_wait_s"])
