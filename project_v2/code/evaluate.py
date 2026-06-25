import numpy as np
import pandas as pd
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KPI_COLS = [
    "traffic_gb", "active_users", "call_setup_success",
    "call_drop_rate", "handover_success", "signal_quality",
    "retransmission_rate", "latency_ms", "cpu_load",
    "unit_temperature", "supply_voltage", "uplink_interference",
]

OVERLAP_MIN = 0.10


def overlap_frac(ps, pe, ts, te):
    o_start = max(ps, ts)
    o_end   = min(pe, te)
    if o_end <= o_start:
        return 0.0
    return (o_end - o_start).total_seconds() / max((te - ts).total_seconds(), 1)


def match_alerts_to_events(alerts, gt):
    matched_gt, matched_alerts, delays = set(), set(), {}
    for ai, alert in alerts.iterrows():
        for _, ev in gt.iterrows():
            if alert["site_id"] != ev["site_id"]:
                continue
            f = overlap_frac(alert["alert_start"], alert["alert_end"],
                             pd.Timestamp(ev["start_ts"]), pd.Timestamp(ev["end_ts"]))
            if f >= OVERLAP_MIN:
                matched_gt.add(ev["event_id"])
                matched_alerts.add(ai)
                delay_min = (alert["alert_start"] - pd.Timestamp(ev["start_ts"])).total_seconds() / 60
                delays.setdefault(ev["event_id"], max(0.0, delay_min))
                break
    return matched_gt, matched_alerts, delays


def event_metrics(alerts, gt, matched_gt, matched_alerts, delays):
    n_true = len(gt)
    n_pred = len(alerts)
    tp = len(matched_gt)
    fp = n_pred - len(matched_alerts)
    fn = n_true - tp
    prec = tp / max(n_pred, 1)
    rec  = tp / max(n_true, 1)
    f1   = 2 * prec * rec / max(prec + rec, 1e-9)
    mean_delay = np.mean(list(delays.values())) if delays else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1, "mean_delay_min": mean_delay}


def point_metrics(scored, gt):
    scored = scored.copy()
    scored["gt_label"] = 0
    for _, ev in gt.iterrows():
        m = ((scored["site_id"] == ev["site_id"]) &
             (scored["timestamp"] >= pd.Timestamp(ev["start_ts"])) &
             (scored["timestamp"] <  pd.Timestamp(ev["end_ts"])))
        scored.loc[m, "gt_label"] = 1

    scored["pred_label"] = 0
    for sid, grp in scored.groupby("site_id"):
        thr = grp["score"].quantile(0.92)
        scored.loc[grp.index, "pred_label"] = (grp["score"] > thr).astype(int)

    yt = scored["gt_label"].values
    yp = scored["pred_label"].values

    def prf(yt, yp):
        tp = ((yt == 1) & (yp == 1)).sum()
        fp = ((yt == 0) & (yp == 1)).sum()
        fn = ((yt == 1) & (yp == 0)).sum()
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f = 2 * p * r / max(p + r, 1e-9)
        return p, r, f

    p_std, r_std, f_std = prf(yt, yp)

    yp_pa = yp.copy()
    diffs = np.diff(np.concatenate([[0], yp, [0]]))
    for s, e in zip(np.where(diffs == 1)[0], np.where(diffs == -1)[0]):
        if yt[s:e].any():
            yp_pa[s:e] = 1
    p_pa, r_pa, f_pa = prf(yt, yp_pa)

    return {
        "standard":     {"precision": p_std, "recall": r_std, "f1": f_std},
        "point_adjust": {"precision": p_pa,  "recall": r_pa,  "f1": f_pa},
    }


def per_archetype(gt, matched_gt, delays):
    result = {}
    for arch in ["F1", "F2", "F3", "F4", "F5", "F6"]:
        subset = gt[gt["fault_type"] == arch]
        det = [e for e in matched_gt if e in subset["event_id"].values]
        arch_delays = [delays[e] for e in det if e in delays]
        result[arch] = {
            "total":    len(subset),
            "detected": len(det),
            "recall":   len(det) / max(len(subset), 1),
            "mean_delay_min": float(np.mean(arch_delays)) if arch_delays else float("nan"),
        }
    return result


def attribution_stats(alerts, gt, matched_gt, matched_alerts):
    hits, total = 0, 0
    arch_correct, arch_total = 0, 0
    for ai, alert in alerts[alerts.index.isin(matched_alerts)].iterrows():
        for _, ev in gt.iterrows():
            if alert["site_id"] != ev["site_id"]:
                continue
            f = overlap_frac(alert["alert_start"], alert["alert_end"],
                             pd.Timestamp(ev["start_ts"]), pd.Timestamp(ev["end_ts"]))
            if f >= OVERLAP_MIN and ev["event_id"] in matched_gt:
                true_kpis = set(json.loads(ev["affected_kpis"]))
                top3      = set(json.loads(alert.get("top3_kpis", "[]")))
                total += 1
                if true_kpis & top3:
                    hits += 1
                arch_total += 1
                if alert.get("predicted_fault") == ev["fault_type"]:
                    arch_correct += 1
                break
    return {
        "kpi_hit_rate":      hits / max(total, 1),
        "archetype_accuracy": arch_correct / max(arch_total, 1),
    }


def false_alarm_rate(alerts, matched_alerts, n_eval_days=11):
    fa = alerts[~alerts.index.isin(matched_alerts)]
    counts = fa.groupby("site_id").size().reindex(alerts["site_id"].unique(), fill_value=0)
    return (counts / n_eval_days).mean()


def main():
    gt_all  = pd.read_csv(ROOT / "ground_truth/fault_labels.csv", parse_dates=["start_ts", "end_ts"])
    alerts  = pd.read_csv(ROOT / "outputs/alerts.csv",            parse_dates=["alert_start", "alert_end"])
    scored  = pd.read_csv(ROOT / "data/scored_telemetry.csv",     parse_dates=["timestamp"])

    gt = gt_all[gt_all["in_eval_window"]].copy()

    matched_gt, matched_alerts, delays = match_alerts_to_events(alerts, gt)

    ev   = event_metrics(alerts, gt, matched_gt, matched_alerts, delays)
    pt   = point_metrics(scored, gt)
    arch = per_archetype(gt, matched_gt, delays)
    attr = attribution_stats(alerts, gt, matched_gt, matched_alerts)
    fa_rate = false_alarm_rate(alerts, matched_alerts)

    print(f"\nEvent-level    P={ev['precision']:.3f}  R={ev['recall']:.3f}  F1={ev['f1']:.3f}  delay={ev['mean_delay_min']:.0f}min")
    print(f"Point F1       standard={pt['standard']['f1']:.3f}   point-adjust={pt['point_adjust']['f1']:.3f}")
    print(f"Attribution    KPI hit-rate={attr['kpi_hit_rate']:.3f}   archetype acc={attr['archetype_accuracy']:.3f}")
    print(f"FA/site/day    {fa_rate:.3f}  (budget ≤2.0)")
    print(f"\nPer-archetype recall:")
    for a, v in arch.items():
        print(f"  {a}  {v['detected']}/{v['total']}  recall={v['recall']:.2f}  delay={v['mean_delay_min']:.0f}min")

    missed = gt[~gt["event_id"].isin(matched_gt)]
    if len(missed) > 0:
        ex = missed.iloc[0]
        print(f"\nMissed event: {ex['event_id']} ({ex['fault_type']}) @ {ex['site_id']}  {ex['start_ts']} → {ex['end_ts']}")
        notes = {
            "F2": "Affects only handover_success and latency mildly — low cross-KPI footprint keeps ensemble score below threshold.",
            "F6": "Traffic surge resembles known busy-hour peaks in training data; IF does not flag it as out-of-distribution.",
            "F1": "Gradual onset over 6-24h; early intervals score below threshold, causing high detection delay.",
        }
        print(f"  Analysis: {notes.get(ex['fault_type'], 'Investigate further.')}")

    print(f"\nPoint-adjust note: PA credits the entire GT window once any predicted point overlaps it.")
    print(f"  A 24h F2 event caught at one interval inflates recall by 96 free 'detected' points.")
    print(f"  Standard F1 ({pt['standard']['f1']:.3f}) is the operationally honest number.")

    summary = {
        "event": ev, "point": pt,
        "per_archetype": arch, "attribution": attr,
        "mean_fa_per_site_per_day": float(fa_rate),
    }
    (ROOT / "outputs/metrics.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\nSaved: outputs/metrics.json")
    return summary


if __name__ == "__main__":
    main()
