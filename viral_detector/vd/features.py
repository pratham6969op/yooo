"""Turns raw chat events into per-second bins and sliding-window features."""
from collections import Counter, deque
from dataclasses import dataclass, field


@dataclass
class SecBin:
    msgs: int = 0
    tokens: int = 0
    emotes: int = 0
    caps_msgs: int = 0
    subs: int = 0
    gifts: int = 0
    bits: int = 0
    raids: int = 0
    users: set = field(default_factory=set)
    texts: list = field(default_factory=list)


def is_caps_message(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 5 and sum(c.isupper() for c in letters) / len(letters) > 0.7


class ChatAggregator:
    """Time is passed in explicitly (seconds), so tests can fake it."""

    def __init__(self, window_s: int, min_ratio_msgs: int):
        self.window_s = window_s
        self.min_ratio_msgs = min_ratio_msgs
        self._open: dict[int, SecBin] = {}
        self.window = deque(maxlen=window_s)      # last window_s finished bins
        self.counts = deque(maxlen=1800)          # (second, msgs) history, for peak finding
        self._last_final = -1

    def _bin(self, t: float) -> SecBin:
        sec = max(int(t), self._last_final + 1)   # a late message goes into the current bin
        return self._open.setdefault(sec, SecBin())

    def add_message(self, t, user, text, emote_count, bits=0):
        b = self._bin(t)
        b.msgs += 1
        b.tokens += max(1, len(text.split()))
        b.emotes += emote_count
        b.bits += bits
        b.users.add(user)
        b.texts.append(" ".join(text.lower().split()))
        if is_caps_message(text):
            b.caps_msgs += 1

    def add_notice(self, t, kind, count=1):
        b = self._bin(t)
        setattr(b, kind, getattr(b, kind) + count)

    def advance(self, t_now: float):
        """Finish every second that is completely over. Returns [(sec, features), ...]."""
        out = []
        target = int(t_now) - 1
        while self._last_final < target:
            sec = self._last_final + 1
            b = self._open.pop(sec, SecBin())
            self.window.append(b)
            self.counts.append((sec, b.msgs))
            self._last_final = sec
            out.append((sec, self._features()))
        return out

    def _features(self) -> dict:
        bins = list(self.window)
        w = max(1, len(bins))
        msgs = sum(b.msgs for b in bins)
        tokens = sum(b.tokens for b in bins)
        users = set().union(*(b.users for b in bins)) if bins else set()
        f = {
            "msgs": msgs,
            "msg_rate": msgs / w,
            "chatter_rate": len(users) / w,
            "unique_ratio": (len(users) / msgs) if msgs else None,   # logged only
            "emote_density": None, "repeat_ratio": None, "caps_ratio": None,
            "subs": sum(b.subs for b in bins), "gifts": sum(b.gifts for b in bins),
            "bits": sum(b.bits for b in bins), "raids": sum(b.raids for b in bins),
        }
        if msgs >= self.min_ratio_msgs:   # ratios are too noisy with very few messages
            f["emote_density"] = sum(b.emotes for b in bins) / max(1, tokens)
            texts = Counter(t for b in bins for t in b.texts)
            f["repeat_ratio"] = sum(c for c in texts.values() if c >= 2) / msgs
            f["caps_ratio"] = sum(b.caps_msgs for b in bins) / msgs
        return f
