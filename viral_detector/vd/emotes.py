"""Emote vocabulary: Twitch native (from IRC tags) + 7TV / BTTV / FFZ (public APIs)."""
import logging

import httpx

log = logging.getLogger("vd.emotes")

# Small built-in set so emote density works even if the APIs are unreachable.
DEFAULT_EMOTES = {
    "KEKW", "OMEGALUL", "LULW", "LUL", "Pog", "POGGERS", "PogChamp", "monkaS", "monkaW",
    "Sadge", "ICANT", "Clap", "EZ", "PepeLaugh", "WideHardo", "Copium", "Aware", "5Head",
}


def count_emotes(text: str, twitch_tag: str, third_party: set) -> int:
    """Count emote tokens in one message without double counting.

    twitch_tag looks like '25:0-4,6-10/1902:12-16' (emote_id:start-end ranges).
    """
    ranges = []
    if twitch_tag:
        for part in twitch_tag.split("/"):
            _, _, spans = part.partition(":")
            for span in spans.split(","):
                a, _, b = span.partition("-")
                if a.isdigit() and b.isdigit():
                    ranges.append((int(a), int(b)))
    twitch_names = set()
    for a, b in ranges:
        if 0 <= a <= b < len(text):
            twitch_names.add(text[a:b + 1])
    extra = sum(1 for tok in text.split() if tok in third_party and tok not in twitch_names)
    return len(ranges) + extra


def _names(obj, keys):
    """Collect emote names from a list of dicts, trying several key names."""
    out = set()
    for item in obj or []:
        if isinstance(item, dict):
            for k in keys:
                if item.get(k):
                    out.add(item[k])
                    break
    return out


async def fetch_third_party_emotes(room_id: str) -> set:
    """Fetch global + channel emotes. Every source is optional; failures are logged and skipped."""
    emotes = set(DEFAULT_EMOTES)
    urls = {
        "bttv_global": "https://api.betterttv.net/3/cached/emotes/global",
        "bttv_channel": f"https://api.betterttv.net/3/cached/users/twitch/{room_id}",
        "ffz_global": "https://api.frankerfacez.com/v1/set/global",
        "ffz_channel": f"https://api.frankerfacez.com/v1/room/id/{room_id}",
        "7tv_global": "https://7tv.io/v3/emote-sets/global",
        "7tv_channel": f"https://7tv.io/v3/users/twitch/{room_id}",
    }
    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as client:
        for name, url in urls.items():
            try:
                r = await client.get(url)
                r.raise_for_status()
                data = r.json()
                found = set()
                if name.startswith("bttv"):
                    if isinstance(data, list):
                        found |= _names(data, ["code"])
                    else:
                        found |= _names(data.get("channelEmotes"), ["code"])
                        found |= _names(data.get("sharedEmotes"), ["code"])
                elif name.startswith("ffz"):
                    for s in (data.get("sets") or {}).values():
                        found |= _names(s.get("emoticons"), ["name"])
                else:  # 7tv
                    es = data if name == "7tv_global" else (data.get("emote_set") or {})
                    found |= _names(es.get("emotes"), ["name"])
                emotes |= found
                log.info("emotes_loaded", extra={"data": {"source": name, "count": len(found)}})
            except Exception as e:  # network/API problems must never crash the detector
                log.warning("emotes_failed", extra={"data": {"source": name, "error": str(e)[:100]}})
    return emotes
