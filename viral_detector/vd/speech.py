"""What was said: surprise phrases, repeats, exclamations, sentiment swings, question->punchline, speech rate."""
import re
from collections import deque

from .baseline import RobustBaseline

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except Exception:             # sentiment is optional
    _VADER = None

LAUGH = re.compile(r"^(ha){2,}h?$|^(he){2,}$|^lol$|^lmao$|^lmfao$|^kek$")


def norm_token(tok: str) -> str:
    tok = re.sub(r"[^a-z0-9]", "", tok.lower())
    return re.sub(r"(.)\1{2,}", r"\1\1", tok)            # "nooooo" -> "noo"


class SpeechTracker:
    def __init__(self, cfg):
        self.c = cfg["speech"]
        self.w = self.c["weights"]
        self.lex = {}
        for phrase, wt in self.c["lexicon"].items():
            self.lex[tuple(norm_token(t) for t in phrase.split())] = float(wt)
        self.max_len = max(len(k) for k in self.lex)
        r = self.c["rate"]
        self.rate_base = RobustBaseline(120, r["min_samples"], r["abs_floor"], 0.2, 4.0)
        self.events = deque(maxlen=500)
        self.last_t = None
        self._prev = None            # previous segment: {"end","text","compound"}
        self._last_kw = {}           # phrase -> time (dedupe)

    # ------------------------------------------------------------------
    def add_result(self, res):
        """res from Transcriber. Returns the new events (also kept in self.events)."""
        new = []
        self.last_t = res["t1"]
        words_n = sum(len(s["words"]) for s in res["segments"])
        dur = max(res["t1"] - res["t0"], 1.0)
        rate = words_n / dur
        z = self.rate_base.z(rate)
        self.rate_base.update(rate)
        if z >= self.c["rate"]["z_threshold"] and words_n >= 8:
            new.append(self._ev(res["t0"] + dur / 2, "fast_speech", self.w["fast_speech"], f"{rate:.1f} words/s"))
        for seg in res["segments"]:
            new += self._segment(seg)
        self.events.extend(new)
        return new

    def _ev(self, t, kind, weight, text):
        return {"t": round(t, 2), "kind": kind, "weight": float(weight), "text": text[:60]}

    def _segment(self, seg):
        out, w = [], self.w
        toks = [norm_token(x[0]) for x in seg["words"]]
        times = [x[1] for x in seg["words"]]
        # every lexicon phrase that occurs, then keep the strongest non-overlapping ones
        cands = []
        for i in range(len(toks)):
            for n in range(1, min(self.max_len, len(toks) - i) + 1):
                key = tuple(toks[i:i + n])
                if key in self.lex:
                    cands.append((self.lex[key], n, i, key))
        cands.sort(key=lambda c: (-c[0], -c[1]))
        used, kw_hit = set(), False
        for wt, n, i, key in cands:
            span = set(range(i, i + n))
            if span & used:
                continue
            used |= span
            kw_hit = True
            t = times[i]
            if t - self._last_kw.get(key, -99) > 2.0:          # same phrase twice within 2 s counts once
                out.append(self._ev(t, "keyword", wt, " ".join(key)))
                self._last_kw[key] = t
        for i, tok in enumerate(toks):
            if LAUGH.match(tok):
                out.append(self._ev(times[i], "laugh", w["laugh"], tok))
        # the same word 3+ times in a row: "wait wait wait", "no no no"
        run = 1
        for j in range(1, len(toks) + 1):
            if j < len(toks) and toks[j] == toks[j - 1] and toks[j]:
                run += 1
                continue
            if run >= self.c["repeat_min"]:
                out.append(self._ev(times[j - run], "repeat", w["repeat"], f"{toks[j - 1]} x{run}"))
            run = 1
        excl = seg["text"].rstrip().endswith("!")
        if excl:
            out.append(self._ev(seg["start"], "exclaim", w["exclaim"], seg["text"]))
        compound = _VADER.polarity_scores(seg["text"])["compound"] if _VADER else 0.0
        prev = self._prev
        if prev and seg["start"] - prev["end"] <= 10:
            if abs(compound - prev["compound"]) >= self.c["swing_delta"]:
                out.append(self._ev(seg["start"], "sentiment_swing", w["swing"], f"{prev['compound']:+.1f}->{compound:+.1f}"))
            # a question, then (quickly) an excited / funny / strongly-felt answer
            if prev["text"].rstrip().endswith("?") and seg["start"] - prev["end"] <= self.c["qa_window_s"]:
                if excl or kw_hit or abs(compound) >= 0.5 or any(LAUGH.match(t) for t in toks):
                    out.append(self._ev(seg["start"], "qa_punchline", w["qa"], seg["text"]))
        self._prev = {"end": seg["end"], "text": seg["text"], "compound": compound}
        return out

    # ------------------------------------------------------------------
    def events_between(self, t0, t1):
        return [e for e in self.events if t0 <= e["t"] <= t1]
