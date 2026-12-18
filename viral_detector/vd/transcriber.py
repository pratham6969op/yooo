"""Live speech-to-text with faster-whisper, in a background thread.

Audio arrives as 1-second chunks. We cut it into ~8 s blocks (with 1.5 s overlap so words
are not chopped at the edges), transcribe each block with word timestamps, drop words we
already emitted, and hand the result to the event loop. If the PC cannot keep up, the oldest
blocks are dropped so the transcript never falls far behind the live stream.
"""
import logging
import queue
import re
import threading
import time

import numpy as np

log = logging.getLogger("vd.transcriber")


class Transcriber:
    def __init__(self, cfg, loop, on_result, model=None):
        self.c = cfg["speech"]
        self.sr = cfg["audio"]["sample_rate"]
        self.loop, self.on_result = loop, on_result
        self.model = model                                  # tests can inject a fake model
        self.bps = self.sr * 2                              # bytes per second of audio
        self.buf, self.buf_start, self.expected_t = bytearray(), None, None
        self.q = queue.Queue(maxsize=self.c["max_backlog_blocks"])
        self.last_end = -1.0
        self.ignore = {self._norm(t) for t in self.c["ignore_texts"]}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.dropped = 0

    @staticmethod
    def _norm(text):
        return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()

    def start(self):
        self.thread.start()

    def stop(self):
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass

    # ---- called on the event-loop thread for every 1 s chunk ---------------
    def add(self, pcm: bytes, t_end: float):
        if self.expected_t is not None and abs(t_end - self.expected_t) > 1.5:
            self.buf, self.buf_start = bytearray(), None    # gap (reconnect/stall): start a new block
        self.expected_t = t_end + 1.0
        if self.buf_start is None:
            self.buf_start = t_end - 1.0
        self.buf += pcm
        if len(self.buf) >= self.c["block_s"] * self.bps:
            block, start = bytes(self.buf), self.buf_start
            keep = int(self.c["overlap_s"] * self.bps) // 2 * 2
            self.buf = bytearray(block[-keep:])
            self.buf_start = start + (len(block) - keep) / self.bps
            self._enqueue((start, block))

    def _enqueue(self, item):
        while True:
            try:
                self.q.put_nowait(item)
                return
            except queue.Full:
                try:
                    self.q.get_nowait()                     # drop the oldest block
                    self.dropped += 1
                    log.warning("transcriber_dropped_block", extra={"data": {
                        "dropped_total": self.dropped, "hint": "PC too slow: use model tiny.en"}})
                except queue.Empty:
                    pass

    # ---- worker thread ---------------------------------------------------------
    def _load(self):
        if self.model is None:
            from faster_whisper import WhisperModel
            log.info("whisper_loading", extra={"data": {"model": self.c["model"],
                                                         "note": "first run downloads the model"}})
            self.model = WhisperModel(self.c["model"], device=self.c["device"],
                                      compute_type=self.c["compute_type"], cpu_threads=self.c["cpu_threads"])
        log.info("whisper_ready", extra={"data": {"model": self.c["model"]}})

    def _run(self):
        try:
            self._load()
        except Exception as e:
            log.error("whisper_load_failed", extra={"data": {"error": repr(e)[:200]}})
            return
        while True:
            item = self.q.get()
            if item is None:
                return
            try:
                self._transcribe(*item)
            except Exception as e:
                log.warning("transcribe_failed", extra={"data": {"error": repr(e)[:200]}})

    def _transcribe(self, start_t, pcm):
        t_begin = time.monotonic()
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self.model.transcribe(
            audio, language=self.c["language"], beam_size=1, vad_filter=True, word_timestamps=True,
            condition_on_previous_text=False)
        out = []
        for seg in segments:
            words = []
            for w in (seg.words or []):
                text = w.word.strip()
                ws = start_t + w.start
                if not text or ws < self.last_end - 0.05 or w.probability < self.c["min_word_prob"]:
                    continue                                 # duplicate from overlap, or unsure word
                words.append((text, ws, start_t + w.end))
            if not words:
                continue
            text = " ".join(w[0] for w in words)
            if self._norm(text) in self.ignore:              # typical Whisper hallucinations on noise
                continue
            out.append({"start": words[0][1], "end": words[-1][2], "text": text, "words": words})
            self.last_end = max(self.last_end, words[-1][2])
        proc_s = time.monotonic() - t_begin
        block_s = len(pcm) / self.bps
        if proc_s > 0.8 * block_s:
            log.warning("transcriber_slow", extra={"data": {"proc_s": round(proc_s, 1), "block_s": block_s,
                                                            "hint": "use model tiny.en or compute_type int8"}})
        self.loop.call_soon_threadsafe(self.on_result, {
            "t0": start_t, "t1": start_t + block_s, "segments": out, "proc_s": round(proc_s, 2)})
