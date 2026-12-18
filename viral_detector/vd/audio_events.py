"""Audio baseline + spike detection ("lead" events)."""
from collections import deque

from .baseline import RobustBaseline

NAMES = ("db", "db_peak", "hf_ratio")


class AudioTracker:
    def __init__(self, cfg):
        a, b = cfg["audio"], cfg["baseline"]
        self.sp = a["spike"]
        self.base = {n: RobustBaseline(b["rolling_window_s"], b["min_samples"],
                                       a["features"][n]["abs_floor"], 0.0, b["winsor_k"]) for n in NAMES}
        self.series = deque(maxlen=1800)       # (second, z_audio) -> used by the lag estimator
        self.events = deque(maxlen=300)        # finished spikes
        self.cur = None
        self._zhist = deque(maxlen=30)         # (second, z_audio)
        self.last_t = None

    def add(self, t_end, feats):
        """t_end = session time at the END of this second of audio. Returns the z-scores."""
        sec = int(round(t_end))
        zs = {n: self.base[n].z(feats[n]) for n in NAMES}
        for n in NAMES:
            self.base[n].update(feats[n])
        z_audio = max(zs["db"], self.sp["peak_weight"] * zs["db_peak"])
        zs["z_audio"] = z_audio
        self.series.append((sec, z_audio))
        self.last_t = t_end
        self._detect(sec, z_audio, zs["hf_ratio"])
        self._zhist.append((sec, z_audio))
        return zs

    def _detect(self, sec, z, hf_z):
        sp = self.sp
        if self.cur is None:
            if z >= sp["z_threshold"]:
                pre = [zz for s, zz in self._zhist if sec - sp["silence_lookback_s"] <= s < sec]
                self.cur = {"start_t": sec - 1.0, "end_t": sec, "peak_t": sec - 0.5, "peak_z": z,
                            "hf_z": hf_z, "pre_min_z": min(pre) if pre else 0.0, "n_hot": 1, "below": 0}
            return
        c = self.cur
        c["end_t"] = sec
        if z >= sp["end_z"]:
            c["below"] = 0
            c["n_hot"] += 1
            if z > c["peak_z"]:
                c["peak_z"], c["peak_t"] = z, sec - 0.5
            c["hf_z"] = max(c["hf_z"], hf_z)
        else:
            c["below"] += 1
            if c["below"] >= 1:
                self._close(c)

    def _close(self, c):
        self.cur = None
        sp = self.sp
        dur = c["end_t"] - c["start_t"]
        if c["n_hot"] < sp["min_duration_s"] or dur > sp["max_duration_s"]:
            return                                  # too short, or just long loud audio (music/game)
        kinds = []
        if c["pre_min_z"] <= sp["silence_z"]:
            kinds.append("silence_burst")
        if c["hf_z"] >= sp["hf_z"]:
            kinds.append("scream_like")
        self.events.append({"start_t": c["start_t"], "end_t": c["end_t"] - 1, "peak_t": c["peak_t"],
                            "peak_z": round(c["peak_z"], 2), "hf_z": round(c["hf_z"], 2),
                            "kind": "+".join(kinds) if kinds else "loud"})

    def events_between(self, t0, t1):
        """Spikes whose peak lies in [t0, t1] (includes a spike still in progress)."""
        out = [e for e in self.events if t0 <= e["peak_t"] <= t1]
        c = self.cur
        if c and c["n_hot"] >= self.sp["min_duration_s"] and t0 <= c["peak_t"] <= t1:
            out.append({"start_t": c["start_t"], "end_t": c["end_t"], "peak_t": c["peak_t"],
                        "peak_z": round(c["peak_z"], 2), "hf_z": round(c["hf_z"], 2), "kind": "loud"})
        return out
