"""Phase 5 evaluation: do the flagged moments match what viewers really clipped?

Ground truth = clips viewers made (Twitch Helix). Everything is compared in "stream seconds"
(VOD time). Two ways to place a clip on that axis:
  exact  : clip.vod_offset .. +duration   (Twitch fills vod_offset in minutes after the clip is made)
  approx : from created_at (a clip made at time C usually holds the ~25 s before the click and 5 s after,
           and viewers watch a few seconds behind live, so: [C-L-(d-5), C-L+5])
"""
import json
import sqlite3
import statistics as st
from datetime import datetime, timezone

# Which bonuses belong to which signal family (used for the ablation table).
GROUPS = {
    "audio": ["audio_lead", "audio_kind", "audio_isolated"],
    "speech": ["speech"],
    "visual": ["visual_lead", "ocr"],
    "events": ["gift_surge", "bits_surge", "raid"],
    "viewer": ["viewer_jump"],
}
CLIP_BONUS = ["clips"]      # NEVER used for ranking: it is built from the same clips we grade against


def parse_iso(s):
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------- loading
def load_moments(path, channel=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "clip_start_s" not in m or "stream_start_utc" not in m:
                continue
            if channel and m.get("channel") != channel.lower():
                continue
            out.append(m)
    return out


def load_clips(db_path, channel=None):
    con = sqlite3.connect(db_path)
    cols = [r[1] for r in con.execute("PRAGMA table_info(clips)")]
    has_ch = "channel" in cols
    rows = con.execute(f"SELECT clip_id, created_at, vod_offset, duration{', channel' if has_ch else ''} FROM clips").fetchall()
    con.close()
    out = []
    for r in rows:
        ch = r[4] if has_ch else None
        if channel and ch and ch != channel.lower():
            continue
        out.append({"id": r[0], "created": parse_iso(r[1]), "vod": r[2],
                    "dur": float(r[3]) if r[3] else 30.0, "channel": ch})
    return out


# ---------------------------------------------------------------- geometry
def overlap(a, b):
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def iou(a, b):
    inter = overlap(a, b)
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.0


def clip_interval(c, S, vod_domain, viewer_latency):
    d = c["dur"]
    if vod_domain and c["vod"] is not None:
        return (float(c["vod"]), float(c["vod"]) + d), True
    end = (c["created"] - S).total_seconds() - viewer_latency + 5.0
    return (end - d, end), False


def cluster_intervals(items, min_overlap=10.0):
    """Group clip intervals that show the same moment. items = [(a, b, exact)]. Returns [[idx,...], ...]."""
    order = sorted(range(len(items)), key=lambda i: items[i][0])
    clusters = []
    for i in order:
        iv = (items[i][0], items[i][1])
        for cl in clusters:
            ref = (st.median(items[j][0] for j in cl), st.median(items[j][1] for j in cl))
            if overlap(iv, ref) >= min_overlap:
                cl.append(i)
                break
        else:
            clusters.append([i])
    return clusters


# ---------------------------------------------------------------- ranking maths
def precision_at_k(hits_ranked, k):
    top = hits_ranked[:k]
    return sum(top) / len(top) if top else 0.0


def average_precision(hits_ranked):
    found, total = 0, 0.0
    for i, h in enumerate(hits_ranked, 1):
        if h:
            found += 1
            total += found / i
    return total / found if found else 0.0


def moment_score(m, include=None, exclude_groups=()):
    """chat score + the chosen families of bonuses. Clip bonus is always left out."""
    chat = m.get("chat_score", m.get("score", 0.0))
    b = m.get("bonuses", {}) or {}
    keys = []
    for g, names in GROUPS.items():
        if (include is None or g in include) and g not in exclude_groups:
            keys += names
    return chat + sum(v for k, v in b.items() if k in keys)      # uncapped, so bonuses can break ties at 1.0


def variants():
    v = {"chat_only": dict(include=[])}
    for g in GROUPS:
        v[f"chat+{g}"] = dict(include=[g])
    v["all_signals"] = dict(include=None)
    for g in GROUPS:
        v[f"all-{g}"] = dict(include=None, exclude_groups=(g,))
    return v


def rank_hits(rows, **kw):
    ranked = sorted(rows, key=lambda r: (-moment_score(r["m"], **kw), r["m"]["trigger_time_s"]))
    return [r["hit"] for r in ranked]


# ---------------------------------------------------------------- main evaluation
def evaluate(moments, clips, min_overlap=5.0, ks=(5, 10, 20), viewer_latency=5.0, cluster_overlap=10.0,
             max_session_s=24 * 3600, sweep=12, min_pairs=8):
    rep = {"warnings": []}
    sessions = {}
    for m in moments:                                     # one session = one monitoring run of one stream
        key = (m.get("channel"), m["stream_start_utc"], m.get("time_origin", "monitor_start"))
        sessions.setdefault(key, {"S": parse_iso(m["stream_start_utc"]), "moments": [], "clips": []})["moments"].append(m)
    for c in clips:                                       # a clip belongs to the latest session starting before it
        best = None
        for key, s in sessions.items():
            if (key[0] == c["channel"] or c["channel"] is None or key[0] is None) and s["S"] <= c["created"] \
                    and (c["created"] - s["S"]).total_seconds() <= max_session_s:
                if best is None or s["S"] > sessions[best]["S"]:
                    best = key
        if best:
            sessions[best]["clips"].append(c)

    rows, all_clusters, pairs = [], [], []
    n_clips_used = n_exact_clips = 0
    for key, s in sessions.items():
        vod_domain = key[2] == "stream_start"
        civ = [clip_interval(c, s["S"], vod_domain, viewer_latency) for c in s["clips"]]
        n_clips_used += len(civ)
        n_exact_clips += sum(1 for _, ex in civ if ex)
        items = [(iv[0], iv[1], ex) for iv, ex in civ]
        clusters = cluster_intervals(items, cluster_overlap)
        for cl in clusters:
            all_clusters.append({"iv": (st.median(items[j][0] for j in cl), st.median(items[j][1] for j in cl)),
                                 "n": len(cl), "moments": s["moments"]})
        for m in s["moments"]:
            mi = (m["clip_start_s"], m["clip_end_s"])
            best_ov, best_i = 0.0, None
            for i, (iv, ex) in enumerate(civ):
                o = overlap(mi, iv)
                if o > best_ov:
                    best_ov, best_i = o, i
            n_match = sum(1 for iv, _ in civ if overlap(mi, iv) >= min_overlap)
            rows.append({"m": m, "hit": best_ov >= min_overlap, "n_clips": n_match,
                         "overlap": round(best_ov, 1), "exact": civ[best_i][1] if best_i is not None else None})
            # nearest clip by centre (independent of the hit rule) for the timing sweep
            if civ:
                mc = (mi[0] + mi[1]) / 2
                j = min(range(len(civ)), key=lambda q: abs((civ[q][0][0] + civ[q][0][1]) / 2 - mc))
                if abs((civ[j][0][0] + civ[j][0][1]) / 2 - mc) <= 45:
                    pairs.append((m, civ[j][0], civ[j][1]))

    rep["n_moments"], rep["n_clips"] = len(moments), n_clips_used
    rep["n_clip_moments"] = len(all_clusters)
    rep["n_sessions"] = len(sessions)
    if not rows:
        rep["warnings"].append("No moments found.")
        return rep
    if n_clips_used < 20:
        rep["warnings"].append(f"Only {n_clips_used} viewer clips: results are anecdotes, not statistics. "
                               "Use a bigger channel or a longer run.")
    if len(rows) < 30:
        rep["warnings"].append(f"Only {len(rows)} moments: differences between signals below are mostly noise.")
    sat = sum(1 for r in rows if r["m"].get("chat_score", r["m"].get("score", 0)) >= 0.99) / len(rows)
    rep["chat_saturated_share"] = round(sat, 2)
    if sat > 0.3:
        rep["warnings"].append(f"{sat:.0%} of moments have a chat score pinned at 1.0 (detector.z_cap), so the live 'score' "
                               "cannot tell them apart. Consider raising detector.z_cap (e.g. 15).")
    exact_share = n_exact_clips / max(n_clips_used, 1)
    rep["exact_share"] = round(exact_share, 2)
    if exact_share < 0.5:
        rep["warnings"].append("Most clips lack vod_offset (Twitch fills it in minutes later). "
                               "Run  python evaluate.py --refresh-clips  for exact matching.")

    hit_rate = sum(r["hit"] for r in rows) / len(rows)
    rep["hit_rate"] = round(hit_rate, 3)
    main = rank_hits(rows, include=None)                  # all signals, clip bonus excluded
    rep["precision_at_k"] = {k: round(precision_at_k(main, k), 3) for k in ks if k <= len(rows)}
    rep["lift_at_k"] = {k: round(v / hit_rate, 2) if hit_rate else None for k, v in rep["precision_at_k"].items()}
    rep["average_precision"] = round(average_precision(main), 3)
    rep["average_precision_leaky_with_clips"] = round(average_precision(
        [r["hit"] for r in sorted(rows, key=lambda r: -r["m"]["score"])]), 3)
    # recall: how many real viewer-clip moments did we flag?
    def covered(cl):
        return any(overlap((m["clip_start_s"], m["clip_end_s"]), cl["iv"]) >= min_overlap for m in cl["moments"])
    for name, mn in (("recall_any", 1), ("recall_2plus_clips", 2)):
        pool = [c for c in all_clusters if c["n"] >= mn]
        rep[name] = {"clip_moments": len(pool), "covered": sum(covered(c) for c in pool),
                     "rate": round(sum(covered(c) for c in pool) / len(pool), 3) if pool else None}

    # ablation
    kk = 10 if len(rows) >= 10 else len(rows)
    rep["ablation"] = []
    for name, kw in variants().items():
        h = rank_hits(rows, **kw)
        rep["ablation"].append({"variant": name, "AP": round(average_precision(h), 3),
                                f"P@{kk}": round(precision_at_k(h, kk), 3)})

    # timing: how much pre/post-roll do we need so OUR clip fully contains what viewers cut?
    exact_pairs = [p for p in pairs if p[2]]
    use = exact_pairs if len(exact_pairs) >= min_pairs else pairs
    rep["timing"] = {"pairs": len(use), "from": "exact vod_offset" if use is exact_pairs else "approximate created_at"}
    if len(use) >= min_pairs:
        def q(vals, p):
            vals = sorted(vals)
            return vals[min(len(vals) - 1, int(p * len(vals)))]
        need_pre = [max(0.0, m["trigger_time_s"] - c[0]) for m, c, _ in use]
        need_post = [max(0.0, c[1] - m["chat_decay_end_s"]) for m, c, _ in use]
        cov = [overlap((m["clip_start_s"], m["clip_end_s"]), c) / max(c[1] - c[0], 1) for m, c, _ in use]
        rep["timing"].update({
            "median_our_length_s": round(st.median(m["clip_end_s"] - m["clip_start_s"] for m, _, _ in use), 1),
            "median_viewer_clip_s": round(st.median(c[1] - c[0] for _, c, _ in use), 1),
            "median_coverage_of_viewer_clip": round(st.median(cov), 2),
            "share_fully_covered": round(sum(1 for x in cov if x >= 0.99) / len(cov), 2),
            "viewer_clip_starts_before_trigger_s_median": round(st.median(need_pre), 1),
            "pre_roll_for_80pct": round(q(need_pre, 0.8)),
            "post_roll_after_chat_decay_for_80pct": round(q(need_post, 0.8))})
    else:
        rep["timing"]["note"] = f"Need {min_pairs}+ clip/moment pairs for timing advice."
    rep["rows"] = rows
    return rep


# ---------------------------------------------------------------- printing
def format_report(rep):
    L = ["=" * 64, "PHASE 5 EVALUATION", "=" * 64]
    L.append(f"moments: {rep['n_moments']}   viewer clips: {rep['n_clips']}   distinct clipped moments: {rep.get('n_clip_moments')}"
             f"   sessions: {rep.get('n_sessions')}")
    for w in rep["warnings"]:
        L.append(f"  ! {w}")
    if "hit_rate" not in rep:
        return "\n".join(L)
    L += ["", f"Hit rate (a flagged moment overlaps a viewer clip): {rep['hit_rate']:.0%}"
              f"   [{rep['exact_share']:.0%} of clips have an exact vod_offset]"]
    L.append("Precision@k  (ranked by all signals, clip bonus REMOVED so we don't grade on the answer key)")
    for k, v in rep["precision_at_k"].items():
        L.append(f"   top {k:>3}: {v:.0%}   lift vs random: x{rep['lift_at_k'][k]}")
    L.append(f"   average precision: {rep['average_precision']}   (with leaky clip bonus it would show "
             f"{rep['average_precision_leaky_with_clips']}: ignore that number)")
    for name, label in (("recall_any", "Real clipped moments we flagged"), ("recall_2plus_clips", "...only those clipped 2+ times")):
        r = rep[name]
        L.append(f"{label}: {r['covered']}/{r['clip_moments']}" + (f" = {r['rate']:.0%}" if r["rate"] is not None else ""))
    L += ["", "Which signals help? (higher AP / P@k is better; compare to chat_only)"]
    cols = [k for k in rep["ablation"][0] if k != "variant"]
    L.append("   " + "variant".ljust(16) + "".join(c.rjust(8) for c in cols))
    for a in rep["ablation"]:
        L.append("   " + a["variant"].ljust(16) + "".join(f"{a[c]:>8.3f}" for c in cols))
    t = rep["timing"]
    L += ["", f"Clip length / padding ({t['pairs']} moment-clip pairs, {t['from']}):"]
    if "median_coverage_of_viewer_clip" in t:
        L.append(f"   your clips: {t['median_our_length_s']} s (median)   viewer clips: {t['median_viewer_clip_s']} s")
        L.append(f"   your clip fully contains the viewer's clip in {t['share_fully_covered']:.0%} of pairs "
                 f"(median coverage {t['median_coverage_of_viewer_clip']:.0%})")
        L.append(f"   to fully contain 80% of viewer clips: timing.pre_roll_s ~ {t['pre_roll_for_80pct']}, "
                 f"timing.post_roll_s ~ {t['post_roll_after_chat_decay_for_80pct']}   (you use the config values; longer = more padding for your downloader)")
        L.append("   Note: viewer clips cannot tell us the audio/video capture delay. Measure that with calibrate_delay.py.")
    else:
        L.append("   " + t.get("note", ""))
    return "\n".join(L)
