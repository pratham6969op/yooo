"""Optional: learn from your own logs with a gradient-boosted model (offline analysis).

One row per second of the stream. Features = what the detector could see by then (chat z-scores, loudest audio
spike in the last 18 s, visual spike, speech hits, events, viewer change). Label = a viewer made a clip within
[-before, +after] seconds. Chronological split: train on the first part, test on the later part.
"""
import sqlite3
from datetime import timedelta

import numpy as np
import pandas as pd

from .evalkit import parse_iso


def _series(con, sql, col, index, how="max", win=18, shift=0):
    d = pd.read_sql(sql, con)
    if d.empty:
        return pd.Series(np.nan, index=index)
    d["sec"] = d["t_s"].round().astype(int)
    s = d.groupby("sec")[col].agg("max" if how == "max" else "sum").reindex(index)
    if how == "sum":
        s = s.fillna(0.0)
    r = s.rolling(win, min_periods=1)
    return (r.max() if how == "max" else r.sum()).shift(shift)


def build_dataset(db_path, before_s=10, after_s=20, warmup_s=300):
    con = sqlite3.connect(db_path)
    m = pd.read_sql("SELECT * FROM metrics", con)
    if m.empty:
        raise SystemExit("metrics table is empty: run the detector first.")
    m["sec"] = m["t_s"].round().astype(int)
    m = m.drop_duplicates("sec").set_index("sec").sort_index()
    idx = pd.RangeIndex(m.index.min(), m.index.max() + 1)
    m = m.reindex(idx)
    df = pd.DataFrame(index=idx)
    for c in ("z_msg_rate", "z_emote_density", "z_chatter_rate", "z_repeat_ratio", "z_caps_ratio"):
        df[c] = m[c]
    df["msg_rate"] = m["msg_rate"]
    for c in ("gifts", "bits", "raids", "subs"):
        df[c] = m[c]
    for c in ("z_msg_rate", "z_emote_density", "z_chatter_rate"):
        df[c + "_max10"] = m[c].rolling(10, min_periods=1).max()
    df["z_msg_rate_mean30"] = m["z_msg_rate"].rolling(30, min_periods=1).mean()
    df["audio_z_max18"] = _series(con, "SELECT t_s, z_audio FROM audio_metrics", "z_audio", idx, "max", 18, 1)
    df["visual_z_max18"] = _series(con, "SELECT t_s, z_visual FROM video_metrics", "z_visual", idx, "max", 18, 1)
    df["speech_w20"] = _series(con, "SELECT t_s, weight FROM speech_events", "weight", idx, "sum", 20, 0)
    df["ocr_w20"] = _series(con, "SELECT t_s, weight FROM ocr_events", "weight", idx, "sum", 20, 0)
    sd = pd.read_sql("SELECT t_s, viewers FROM stream_stats", con)
    if sd.empty:
        df["viewer_change_3min"] = np.nan
    else:
        sd["sec"] = sd["t_s"].round().astype(int)
        v = sd.groupby("sec")["viewers"].last().reindex(idx).ffill()
        df["viewer_change_3min"] = v / v.shift(180) - 1.0
    # labels from clips (created_at is always known, vod_offset is not needed)
    cl = pd.read_sql("SELECT created_at FROM clips", con)
    origin = parse_iso(m["utc"].dropna().iloc[0]) - timedelta(seconds=float(m["t_s"].dropna().iloc[0]))
    csec = np.sort(np.array([(parse_iso(c) - origin).total_seconds() for c in cl["created_at"]]))
    lo = np.searchsorted(csec, idx.values - before_s, side="left")
    hi = np.searchsorted(csec, idx.values + after_s, side="right")
    df["label"] = ((hi - lo) > 0).astype(int)
    con.close()
    df = df[df.index >= m.index.min() + warmup_s].dropna(subset=["z_msg_rate"])
    return df, len(csec)


def top_peaks(score: pd.Series, k, sep=60):
    """Greedy: highest score first, at least `sep` seconds apart (so one moment is not counted 20 times)."""
    chosen = []
    for sec in score.fillna(-1e9).sort_values(ascending=False).index:
        if all(abs(sec - c) >= sep for c in chosen):
            chosen.append(sec)
            if len(chosen) == k:
                break
    return chosen


def train_and_report(db_path, before_s=10, after_s=20, test_frac=0.3, ks=(5, 10, 20), model_path=None, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score, roc_auc_score

    df, n_clips = build_dataset(db_path, before_s, after_s)
    feats = [c for c in df.columns if c != "label" and df[c].notna().any()]
    cut = int(len(df) * (1 - test_frac))
    gap = before_s + after_s + 60                               # keep the label windows of train and test apart
    tr, te = df.iloc[: cut - gap], df.iloc[cut:]
    rep = {"rows": len(df), "clips": n_clips, "train_rows": len(tr), "test_rows": len(te),
           "positive_rate_train": round(float(tr["label"].mean()), 3), "positive_rate_test": round(float(te["label"].mean()), 3),
           "features": feats, "warnings": []}
    if tr["label"].sum() < 30 or te["label"].sum() < 15 or tr["label"].nunique() < 2 or te["label"].nunique() < 2:
        rep["warnings"].append("Too few clip-positive seconds in the train or test part. Collect more data (more hours, "
                               "or a channel where viewers clip a lot). Results below would be meaningless.")
        return rep
    model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, class_weight="balanced",
                                           random_state=seed)
    model.fit(tr[feats], tr["label"])
    p = pd.Series(model.predict_proba(te[feats])[:, 1], index=te.index)
    base = te["z_msg_rate_max10"]                               # "just look at chat" baseline
    rep["auc_model"] = round(float(roc_auc_score(te["label"], p)), 3)
    rep["auc_chat_only"] = round(float(roc_auc_score(te["label"], base.fillna(-1e9))), 3)
    rep["ap_model"] = round(float(average_precision_score(te["label"], p)), 3)
    rep["ap_chat_only"] = round(float(average_precision_score(te["label"], base.fillna(-1e9))), 3)
    rep["precision_at_k_peaks"] = {}
    for k in ks:
        pm, pb = top_peaks(p, k), top_peaks(base, k)
        rep["precision_at_k_peaks"][k] = {"model": round(float(te.loc[pm, "label"].mean()), 3),
                                          "chat_only": round(float(te.loc[pb, "label"].mean()), 3)}
    imp = permutation_importance(model, te[feats], te["label"], scoring="average_precision", n_repeats=5, random_state=seed)
    order = np.argsort(-imp.importances_mean)
    rep["importance"] = [(feats[i], round(float(imp.importances_mean[i]), 4)) for i in order[:8]]
    if model_path:
        import joblib
        joblib.dump({"model": model, "features": feats}, model_path)
        rep["model_saved"] = str(model_path)
    return rep


def format_train_report(rep):
    L = ["=" * 64, "MODEL TRAINING REPORT (offline analysis)", "=" * 64,
         f"seconds: {rep['rows']} (train {rep['train_rows']} / test {rep['test_rows']})   viewer clips: {rep['clips']}",
         f"share of seconds near a viewer clip: train {rep['positive_rate_train']:.0%}, test {rep['positive_rate_test']:.0%}"]
    for w in rep["warnings"]:
        L.append(f"  ! {w}")
    if "auc_model" not in rep:
        return "\n".join(L)
    L += ["", "On the LATER 30% of the stream the model never saw:",
          f"   AUC               model {rep['auc_model']}   vs chat-only {rep['auc_chat_only']}   (0.5 = coin flip)",
          f"   average precision model {rep['ap_model']}   vs chat-only {rep['ap_chat_only']}",
          "   precision of the top-k separate peaks (a hit = viewers clipped around it):"]
    for k, v in rep["precision_at_k_peaks"].items():
        L.append(f"      top {k:>3}: model {v['model']:.0%}   chat-only {v['chat_only']:.0%}")
    L += ["", "What mattered most (drop in average precision when that feature is scrambled):"]
    L += [f"   {n:<22}{v:>8.4f}" for n, v in rep["importance"]]
    if rep.get("model_saved"):
        L.append(f"\nmodel saved to {rep['model_saved']}")
    L.append("Use this to decide which signals deserve more bonus weight in config.yaml; the live detector does not load the model.")
    return "\n".join(L)
