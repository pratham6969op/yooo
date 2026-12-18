"""Video capture: streamlink -> ffmpeg -> small grayscale frames (2 per second) -> visual features.
Frames are processed in memory and never saved."""
import logging
import queue
import threading

from .audio import AudioWorker
from .video_features import H, W, aggregate, downscale, frame_diff

log = logging.getLogger("vd.video")


class OcrWorker:
    """Runs RapidOCR (pip-only, no extra installs) in its own thread; keeps only the newest frame."""

    def __init__(self, loop, on_result):
        self.loop, self.on_result = loop, on_result
        self.q = queue.Queue(maxsize=1)
        self.engine = None
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, frame: bytes, t):
        try:
            self.q.get_nowait()                      # replace an unprocessed older frame
        except queue.Empty:
            pass
        try:
            self.q.put_nowait((frame, t))
        except queue.Full:
            pass

    def _run(self):
        import numpy as np
        try:
            from rapidocr_onnxruntime import RapidOCR
            self.engine = RapidOCR()
            log.info("ocr_ready")
        except Exception as e:
            log.error("ocr_unavailable", extra={"data": {"error": repr(e)[:120], "action": "pip install rapidocr-onnxruntime"}})
            return
        while True:
            frame, t = self.q.get()
            try:
                img = np.frombuffer(frame, dtype=np.uint8).reshape(H, W)
                res, _ = self.engine(np.stack([img] * 3, -1))
                texts = [r[1] for r in (res or []) if float(r[2]) >= 0.6]
                if texts:
                    self.loop.call_soon_threadsafe(self.on_result, t, texts)
            except Exception as e:
                log.warning("ocr_failed", extra={"data": {"error": repr(e)[:120]}})


class VideoWorker(AudioWorker):
    """Same process handling as AudioWorker, but the 'chunks' are video frames."""

    def __init__(self, cfg, stream_url, app, log_dir, source_cmds=None, ocr=None):
        super().__init__(cfg, stream_url, app, log_dir, source_cmds)
        self.v = cfg["visual"]
        self.name = "video"
        self.fps = self.v["fps"]
        self.chunk_bytes = W * H                         # one gray frame
        self.prev, self.acc, self.k = None, [], 0
        self.ocr, self.last_ocr_t = ocr, -99.0

    def _commands(self, sl, ff):
        ff_cmd = [ff, "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-an",
                  "-vf", f"fps={self.fps},scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
        sl_cmd = [sl, "--stdout", "--quiet", *self.a["streamlink_args"], self.url, self.v["stream_quality"]]
        return sl_cmd, ff_cmd

    def run_reset(self):
        self.prev, self.acc, self.k = None, [], 0

    def feed(self, frame: bytes, t_arrival: float):
        self.n += 1
        if self.n == 1:
            self.run_reset()
        cand = t_arrival - self.n / self.fps
        self.anchor = cand if self.anchor is None else max(self.anchor, cand)
        if self.n <= self.v["startup_skip_s"] * self.fps:
            return
        t = self.anchor + self.n / self.fps
        small = downscale(frame)
        if self.prev is not None:
            self.acc.append(frame_diff(self.prev, small))
        self.prev = small
        self.k += 1
        if self.k % self.fps == 0 and self.acc:
            feats = aggregate(self.acc)
            self.acc = []
            self.app.on_video(t, feats)
        if self.ocr and t - self.last_ocr_t >= self.v["ocr"]["every_s"]:
            self.last_ocr_t = t
            self.ocr.submit(frame, t)
