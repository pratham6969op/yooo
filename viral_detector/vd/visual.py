"""Visual baseline + spike detection + on-screen text (OCR) keyword events."""
import re
from collections import deque

from .baseline import RobustBaseline

NAMES = ("motion", "cut", "flash")


class VisualTracker:
    def __init__(self, cfg):
        v, b = cfg["visual"], cfg["baseline"]
        self.sp, self.ocr_cfg = v["spike"], v["ocr"]
        self.base = {n: RobustBaseline(b["rolling_window_s"], b["min_samples"],
                                       v["features"][n]["abs_floor"], 0.0, b["winsor_k"]) for n in NAMES}
        self.series = deque(maxlen=1800)
        self.events = deque(maxlen=300)
        self.ocr_events = deque(maxlen=300)
        self.cur = None
        self.last_t = None
        self._last_ocr = {}
        self.kw = {self._norm(k): float(w) for k, w in self.ocr_cfg["keywords"].items()}

    @staticmethod
    def _norm(text):
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", text.lower())).strip()

    # ---------------- motion / cut / flash ----------------
    def add(self, t_end, feats):
        sec = int(round(t_end))
        zs = {n: self.base[n].z(feats[n]) for n in NAMES}
        for n in NAMES:
            self.base[n].update(feats[n])
        weighted = {"motion": zs["motion"], "cut": zs["cut"], "flash": self.sp["flash_weight"] * zs["flash"]}
        kind = max(weighted, key=weighted.get)
        z = weighted[kind]
        zs["z_visual"] = z
        self.series.append((sec, z))
        self.last_t = t_end
        self._detect(sec, z, kind)
        return zs

    def _detect(self, sec, z, kind):
        sp = self.sp
        if self.cur is None:
            if z >= sp["z_threshold"]:
                self.cur = {"start_t": sec - 1.0, "end_t": sec, "peak_t": sec - 0.5, "peak_z": z,
                            "kind": kind, "n_hot": 1}
            return
        c = self.cur
        c["end_t"] = sec
        if z >= sp["end_z"]:
            c["n_hot"] += 1
            if z > c["peak_z"]:
                c["peak_z"], c["peak_t"], c["kind"] = z, sec - 0.5, kind
        else:
            self.cur = None
            dur = c["end_t"] - c["start_t"]
            if c["n_hot"] >= sp["min_duration_s"] and dur <= sp["max_duration_s"]:
                self.events.append(self._public(c))

    @staticmethod
    def _public(c):
        return {"start_t": c["start_t"], "end_t": c["end_t"] - 1, "peak_t": c["peak_t"],
                "peak_z": round(c["peak_z"], 2), "kind": c["kind"]}

    def events_between(self, t0, t1):
        out = [e for e in self.events if t0 <= e["peak_t"] <= t1]
        c = self.cur
        if c and c["n_hot"] >= self.sp["min_duration_s"] and t0 <= c["peak_t"] <= t1:
            out.append(self._public(c))
        return out

    # ---------------- on-screen text ----------------
    def add_ocr(self, t, texts):
        """texts: list of strings OCR found in one frame. Returns new keyword events."""
        self.last_t = max(self.last_t or 0, t)
        joined = " " + " ".join(self._norm(x) for x in texts) + " "
        new = []
        for phrase, wt in self.kw.items():
            if f" {phrase} " in joined and t - self._last_ocr.get(phrase, -99) > self.ocr_cfg["dedupe_s"]:
                self._last_ocr[phrase] = t          # a banner stays on screen for seconds: count it once
                new.append({"t": round(t, 2), "kind": "ocr", "weight": wt, "text": phrase})
        self.ocr_events.extend(new)
        return new

    def ocr_between(self, t0, t1):
        return [e for e in self.ocr_events if t0 <= e["t"] <= t1]
