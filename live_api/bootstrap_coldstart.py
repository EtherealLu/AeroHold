"""Flight-clustered bootstrap on the frozen-prediction parquet for the held-out airport.

Reads coldstart_scores/airport=<X>/*.parquet (scores already joined with the thawed
labels), reproduces the operating point reported in coldstart_metrics.csv, then
resamples whole trajectories (overlapping windows of one flight are not independent).

Usage: python3 bootstrap_coldstart.py <run_dir> [airport]
"""
import glob
import sys

import numpy as np
import pandas as pd

MODEL_COLS = {
    "Original-RF": "original_score",
    "Single-RF": "single_score",
    "Multi-RF": "multi_score",
    "Balanced-RF": "balanced_score",
    "Balanced-RF-KNN": "balanced_knn_score",
}


def ap_score(y, s):
    order = np.argsort(-s, kind="stable")
    yy, ss = y[order], s[order]
    cut = np.r_[np.flatnonzero(ss[:-1] != ss[1:]), len(ss) - 1]
    tp = np.cumsum(yy)[cut]
    prec = tp / (cut + 1)
    rec = tp / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def match_threshold(score, y, want_tp, want_fp):
    """Find the cut reproducing the reported operating point."""
    cand = np.unique(score)
    best = (None, 10 ** 9)
    for t in cand[np.linspace(0, len(cand) - 1, min(4000, len(cand))).astype(int)]:
        p = score >= t
        tp = int((p & (y == 1)).sum())
        fp = int((p & (y == 0)).sum())
        err = abs(tp - want_tp) + abs(fp - want_fp)
        if err < best[1]:
            best = (t, err)
        if err == 0:
            break
    return best


def main():
    run = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 else "LFPG"
    files = sorted(glob.glob(f"{run}/coldstart_scores/airport={want}/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    lab = pd.concat(
        [pd.read_parquet(f) for f in glob.glob(f"{run}/target_labels/*.parquet")],
        ignore_index=True,
    )
    lab = lab[lab["airport"] == want][["window_id", "hp"]].copy()
    lab["hp"] = pd.to_numeric(lab["hp"], errors="coerce").fillna(0).astype(np.int8)
    df = df.merge(lab, on="window_id", how="inner", validate="one_to_one")

    for col in MODEL_COLS.values():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1.0).astype(float)
    y = df["hp"].to_numpy()
    cluster = df["trajectory_id"].astype(str).to_numpy()
    codes, clusters = pd.factorize(cluster)
    metrics = pd.read_csv(f"{run}/coldstart_metrics.csv")
    ref = metrics[metrics.airport == want].set_index("model")

    print(f"{want}: 窗口 {len(df)}, 正窗口 {int(y.sum())}, 航迹 {len(clusters)}, "
          f"含正样本的航迹 {len(np.unique(codes[y == 1]))}")

    present = [m for m in MODEL_COLS if MODEL_COLS[m] in df.columns and m in ref.index]
    if not present:
        print("未找到匹配的分数列；现有列：", [c for c in df.columns if c.endswith("_score")])
        return

    thr, tp_f, fp_f, fn_f = {}, {}, {}, {}
    for m in present:
        s = df[MODEL_COLS[m]].to_numpy(dtype=float)
        t, err = match_threshold(s, y, int(ref.loc[m, "TP"]), int(ref.loc[m, "FP"]))
        p = s >= t
        thr[m] = t
        tp_f[m] = np.bincount(codes, weights=(p & (y == 1)), minlength=len(clusters))
        fp_f[m] = np.bincount(codes, weights=(p & (y == 0)), minlength=len(clusters))
        fn_f[m] = np.bincount(codes, weights=((~p) & (y == 1)), minlength=len(clusters))
        print(f"  {m:<16} 阈值 {t:.4f} 复现 TP {int(tp_f[m].sum())} FP {int(fp_f[m].sum())} "
              f"(报告 {int(ref.loc[m,'TP'])}/{int(ref.loc[m,'FP'])}, 残差 {err})")

    rng = np.random.default_rng(20261209)
    B = 2000
    draws = rng.integers(0, len(clusters), size=(B, len(clusters)))
    boot = {m: {"f1": np.empty(B), "recall": np.empty(B)} for m in present}
    for b in range(B):
        pick = draws[b]
        for m in present:
            tp = tp_f[m][pick].sum()
            fp = fp_f[m][pick].sum()
            fn = fn_f[m][pick].sum()
            boot[m]["f1"][b] = 2 * tp / max(2 * tp + fp + fn, 1)
            boot[m]["recall"][b] = tp / max(tp + fn, 1)

    BAP = 200
    ap_boot = {m: np.empty(BAP) for m in present}
    idx_by_cluster = [np.flatnonzero(codes == i) for i in range(len(clusters))]
    for b in range(BAP):
        pick = rng.integers(0, len(clusters), size=len(clusters))
        take = np.concatenate([idx_by_cluster[i] for i in pick])
        yb = y[take]
        for m in present:
            ap_boot[m][b] = ap_score(yb, df[MODEL_COLS[m]].to_numpy(dtype=float)[take])

    print(f"\n{'模型':<16}{'F1':>7}{'F1 95%':>17}{'Recall':>8}{'AP':>7}{'AP 95%':>17}")
    for m in present:
        f1 = 2 * tp_f[m].sum() / max(2 * tp_f[m].sum() + fp_f[m].sum() + fn_f[m].sum(), 1)
        s = df[MODEL_COLS[m]].to_numpy(dtype=float)
        ap = ap_score(y, s)
        lo, hi = np.percentile(boot[m]["f1"], [2.5, 97.5])
        alo, ahi = np.percentile(ap_boot[m], [2.5, 97.5])
        rec = tp_f[m].sum() / max(tp_f[m].sum() + fn_f[m].sum(), 1)
        print(f"{m:<16}{f1:>7.3f}[{lo:.3f},{hi:.3f}] {rec:>7.3f}{ap:>7.3f}[{alo:.3f},{ahi:.3f}]")

    base = "Single-RF" if "Single-RF" in present else present[0]
    if base in present:
        print(f"\n配对差（按航迹重抽样），基准 {base}：")
        for m in present:
            if m == base:
                continue
            d1 = boot[m]["f1"] - boot[base]["f1"]
            d2 = ap_boot[m] - ap_boot[base]
            l1, h1 = np.percentile(d1, [2.5, 97.5])
            l2, h2 = np.percentile(d2, [2.5, 97.5])
            print(f"  {m:<16} ΔF1 {100*d1.mean():+6.2f} pp [{100*l1:+6.2f},{100*h1:+6.2f}] "
                  f"{'显著' if (l1 > 0 or h1 < 0) else '不显著'}"
                  f"   ΔAP {100*d2.mean():+6.2f} pp [{100*l2:+6.2f},{100*h2:+6.2f}] "
                  f"{'显著' if (l2 > 0 or h2 < 0) else '不显著'}")


if __name__ == "__main__":
    main()
