import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

KPI_COLS = [
    "traffic_gb", "active_users", "call_setup_success",
    "call_drop_rate", "handover_success", "signal_quality",
    "retransmission_rate", "latency_ms", "cpu_load",
    "unit_temperature", "supply_voltage", "uplink_interference",
]

ARCHETYPE_SIGNATURES = {
    "F1": {"kpis": ["signal_quality", "call_drop_rate", "retransmission_rate"], "dirs": [-1, +1, +1]},
    "F2": {"kpis": ["handover_success", "latency_ms"],                          "dirs": [-1, +1]},
    "F3": {"kpis": ["supply_voltage", "unit_temperature", "cpu_load"],          "dirs": [0,  +1, +1]},
    "F4": {"kpis": ["traffic_gb", "active_users", "call_setup_success"],        "dirs": [-1, -1, -1]},
    "F5": {"kpis": ["uplink_interference", "signal_quality", "call_drop_rate"], "dirs": [+1, -1, +1]},
    "F6": {"kpis": ["traffic_gb", "active_users", "latency_ms", "cpu_load"],   "dirs": [+1, +1, +1, +1]},
}


def impute(df):
    df = df.copy()
    for site_id, grp in df.groupby("site_id"):
        df.loc[grp.index, KPI_COLS] = grp[KPI_COLS].ffill().bfill()
    for col in KPI_COLS:
        df[col] = df[col].fillna(df[col].median())
    return df


def zscore_baseline(train, test):
    results = []
    for sid in test["site_id"].unique():
        tr = train[train["site_id"] == sid][KPI_COLS]
        te = test[test["site_id"] == sid].copy()
        med = tr.median()
        iqr = (tr.quantile(0.75) - tr.quantile(0.25)).replace(0, 1e-6)
        z = ((te[KPI_COLS] - med) / iqr).abs()
        te["bl_score"] = z.max(axis=1)
        results.append(te)
    return pd.concat(results).sort_values(["site_id", "timestamp"]).reset_index(drop=True)


def fit_isolation_forests(train):
    models, scalers = {}, {}
    for sid in train["site_id"].unique():
        X = train[train["site_id"] == sid][KPI_COLS].values
        sc = RobustScaler()
        iso = IsolationForest(n_estimators=200, contamination=0.03, random_state=SEED, n_jobs=-1)
        iso.fit(sc.fit_transform(X))
        models[sid], scalers[sid] = iso, sc
    return models, scalers


def score_anomalies(test, models, scalers):
    results = []
    for sid in test["site_id"].unique():
        te = test[test["site_id"] == sid].copy()
        X = scalers[sid].transform(te[KPI_COLS].values)
        te["if_score"] = -models[sid].decision_function(X)
        results.append(te)
    return pd.concat(results).sort_values(["site_id", "timestamp"]).reset_index(drop=True)


def ensemble(df):
    df = df.copy()
    df["if_rank"] = df.groupby("site_id")["if_score"].rank(pct=True)
    df["bl_rank"] = df.groupby("site_id")["bl_score"].rank(pct=True)
    df["score"]   = 0.6 * df["if_rank"] + 0.4 * df["bl_rank"]
    return df


def pick_thresholds(df, max_fa_per_day=2.0, n_eval_days=11):
    budget = max_fa_per_day * n_eval_days
    thresholds = {}
    for sid, grp in df.groupby("site_id"):
        scores = grp["score"].values
        for thr in np.percentile(scores, np.linspace(80, 99.9, 300)):
            binary = (scores > thr).astype(int)
            n_events = int(np.diff(np.concatenate([[0], binary, [0]])).clip(0).sum())
            if n_events <= budget:
                thresholds[sid] = thr
                break
        else:
            thresholds[sid] = np.percentile(scores, 99.9)
    return thresholds


def make_alerts(df, thresholds, gap_fill=4):
    records = []
    for sid, grp in df.groupby("site_id"):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        binary = (grp["score"] > thresholds[sid]).astype(int).values.copy()
        for i in range(1, len(binary) - 1):
            if binary[i] == 0 and binary[i - 1] == 1:
                end = min(i + gap_fill, len(binary))
                if binary[i:end].any():
                    binary[i] = 1
        changes = np.diff(np.concatenate([[0], binary, [0]]))
        for s, e in zip(np.where(changes == 1)[0], np.where(changes == -1)[0]):
            w = grp.iloc[s:e]
            records.append({
                "site_id":    sid,
                "alert_start": grp["timestamp"].iloc[s],
                "alert_end":   grp["timestamp"].iloc[e - 1],
                "n_periods":   e - s,
                "peak_score":  w["score"].max(),
                "top3_kpis":   _top3(w),
            })
    return pd.DataFrame(records)


def _top3(window):
    z = {c: window[c].dropna().abs().mean() for c in KPI_COLS if len(window[c].dropna()) > 0}
    return json.dumps(sorted(z, key=z.get, reverse=True)[:3])


def attribute_faults(alerts, scored):
    if len(alerts) == 0:
        return alerts
    alerts = alerts.copy()
    archetypes, top3_list = [], []

    for _, row in alerts.iterrows():
        sid = row["site_id"]
        w = scored[(scored["site_id"] == sid) &
                   (scored["timestamp"] >= row["alert_start"]) &
                   (scored["timestamp"] <= row["alert_end"])]
        if len(w) == 0:
            archetypes.append("UNKNOWN"); top3_list.append("[]"); continue

        low_thr = scored[scored["site_id"] == sid]["score"].quantile(0.33)
        normal  = scored[(scored["site_id"] == sid) & (scored["score"] <= low_thr)]
        med     = normal[KPI_COLS].median()
        std     = normal[KPI_COLS].std().replace(0, 1e-6)
        z       = (w[KPI_COLS].mean() - med) / std

        top3 = z.abs().nlargest(3).index.tolist()
        top3_list.append(json.dumps(top3))

        arch_scores = {}
        for arch, sig in ARCHETYPE_SIGNATURES.items():
            s = sum(abs(z[k]) if d == 0 else max(0, d * z[k])
                    for k, d in zip(sig["kpis"], sig["dirs"]) if k in z)
            arch_scores[arch] = s
        archetypes.append(max(arch_scores, key=arch_scores.get))

    alerts["predicted_fault"] = archetypes
    alerts["top3_kpis"]       = top3_list
    return alerts


def main():
    df = pd.read_csv(ROOT / "data/telemetry.csv", parse_dates=["timestamp"])
    df = impute(df)

    cutoff   = pd.Timestamp("2024-01-11")
    train_df = df[df["timestamp"] < cutoff].copy()
    test_df  = df[df["timestamp"] >= cutoff].copy()

    test_df  = zscore_baseline(train_df, test_df)
    models, scalers = fit_isolation_forests(train_df)
    test_df  = score_anomalies(test_df, models, scalers)
    test_df  = ensemble(test_df)

    thresholds = pick_thresholds(test_df)
    alerts     = make_alerts(test_df, thresholds)
    alerts     = attribute_faults(alerts, test_df)

    test_df.to_csv(ROOT / "data/scored_telemetry.csv", index=False)
    alerts.to_csv(ROOT / "outputs/alerts.csv", index=False)

    print(f"Alerts generated: {len(alerts)}  |  sites: {alerts['site_id'].nunique()}")
    return test_df, alerts, thresholds


if __name__ == "__main__":
    main()
