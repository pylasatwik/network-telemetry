import numpy as np
import pandas as pd
import yaml
import json
import os
from pathlib import Path
from datetime import datetime, timedelta

ROOT = Path(__file__).resolve().parents[1]

KPI_COLS = [
    "traffic_gb", "active_users", "call_setup_success",
    "call_drop_rate", "handover_success", "signal_quality",
    "retransmission_rate", "latency_ms", "cpu_load",
    "unit_temperature", "supply_voltage", "uplink_interference",
]

SITE_PROFILES = {
    "urban_high": {"ts": 1.0,  "us": 1.0,  "sig": -85, "cpu": 65, "temp": 48},
    "urban_mid":  {"ts": 0.60, "us": 0.65, "sig": -88, "cpu": 50, "temp": 45},
    "suburban":   {"ts": 0.35, "us": 0.40, "sig": -91, "cpu": 38, "temp": 43},
    "rural":      {"ts": 0.15, "us": 0.18, "sig": -95, "cpu": 28, "temp": 41},
}


def load_config():
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def demand_curve(timestamps, profile):
    h = timestamps.hour + timestamps.minute / 60.0
    morning = np.exp(-0.5 * ((h - 9) / 2.5) ** 2)
    evening = np.exp(-0.5 * ((h - 20) / 2.0) ** 2)
    shape = 0.12 + 0.88 * (0.45 * morning + 0.55 * evening)
    weekday_factor = np.where(timestamps.dayofweek < 5, 1.0, 0.72)
    base = profile["ts"] * (5 + 45 * shape)
    return base * weekday_factor


def build_site(site_cfg, timestamps, rng):
    p = SITE_PROFILES[site_cfg["profile"]]
    n = len(timestamps)

    demand = demand_curve(timestamps, p)
    noise = 0.05 + 0.12 * (demand / demand.max())

    traffic = np.maximum(0.1, demand + rng.normal(0, noise * demand + 0.3, n)).round(3)
    users   = np.maximum(1, traffic * p["us"] / p["ts"] * 7 + rng.normal(0, 5, n)).astype(int)

    interference = np.clip(-108 + rng.normal(0, 1.5, n), -130, -70).round(2)
    signal       = np.clip(p["sig"] + 0.03 * traffic - 3 * (demand / demand.max()) + rng.normal(0, 1.2, n), -120, -60).round(2)
    drop_rate    = np.clip(0.2 + 0.01 * traffic + 0.12 * (interference + 108) + rng.normal(0, 0.15, n), 0.05, 12.0).round(3)
    retr_rate    = np.clip(0.8 + 0.02 * traffic + 0.8 * drop_rate + rng.normal(0, 0.3, n), 0.1, 25.0).round(3)
    handover     = np.clip(99.4 - 0.01 * traffic - 0.3 * (demand / demand.max()) * 10 + rng.normal(0, 0.2, n), 80, 99.9).round(3)
    setup        = np.clip(99.5 - 0.4 * drop_rate + rng.normal(0, 0.2, n), 85, 99.9).round(3)
    latency      = np.clip(15 + 0.22 * traffic + retr_rate + rng.normal(0, 2, n), 10, 300).round(1)
    cpu          = np.clip(p["cpu"] + 0.42 * traffic + rng.normal(0, 2, n), 5, 99).round(1)
    temperature  = np.clip(p["temp"] + 0.15 * cpu + rng.normal(0, 1, n), 20, 85).round(2)
    voltage      = np.clip(48.0 + rng.normal(0, 0.12, n), 44, 52).round(3)

    return pd.DataFrame({
        "site_id":        site_cfg["site_id"],
        "timestamp":      timestamps,
        "traffic_gb":     traffic,
        "active_users":   users,
        "call_setup_success": setup,
        "call_drop_rate": drop_rate,
        "handover_success": handover,
        "signal_quality": signal,
        "retransmission_rate": retr_rate,
        "latency_ms":     latency,
        "cpu_load":       cpu,
        "unit_temperature": temperature,
        "supply_voltage": voltage,
        "uplink_interference": interference,
    })


def inject_fault(df, evt, rng):
    df = df.copy()
    start = datetime(2024, 1, 1) + timedelta(days=evt["day_start"] - 1, hours=evt["hour_start"])
    end   = start + timedelta(hours=evt["duration_hours"])
    mask  = (df["site_id"] == evt["site"]) & (df["timestamp"] >= start) & (df["timestamp"] < end)
    n     = mask.sum()
    if n == 0:
        return df

    sev   = evt["severity"]
    t     = np.linspace(0, 1, n)
    ft    = evt["fault_type"]

    if ft == "F1":
        df.loc[mask, "signal_quality"]      -= sev * 12 * t
        df.loc[mask, "call_drop_rate"]      += sev * 6  * t + rng.normal(0, 0.2, n)
        df.loc[mask, "retransmission_rate"] += sev * 8  * t + rng.normal(0, 0.4, n)
        df.loc[mask, "handover_success"]    -= sev * 5  * t

    elif ft == "F2":
        drift = sev * 0.4 * (1 + 0.5 * np.sin(2 * np.pi * t * 3))
        df.loc[mask, "handover_success"] -= drift * 9
        df.loc[mask, "latency_ms"]       += sev * 12 * t + rng.normal(0, 2, n)

    elif ft == "F3":
        osc = np.sin(2 * np.pi * t * 8) * sev
        df.loc[mask, "supply_voltage"]   += osc * 2.5
        df.loc[mask, "unit_temperature"] += np.abs(osc) * 9
        df.loc[mask, "cpu_load"]         += np.abs(osc) * 14 + rng.normal(0, 3, n)
        df.loc[mask, "call_drop_rate"]   += np.abs(osc) * 2

    elif ft == "F4":
        col = np.clip(1 - sev * t * 2, 0.02, 1.0)
        df.loc[mask, "traffic_gb"]          *= col
        df.loc[mask, "active_users"]         = (df.loc[mask, "active_users"] * col).astype(int)
        df.loc[mask, "call_setup_success"]  -= sev * 3 * (1 - col)

    elif ft == "F5":
        df.loc[mask, "uplink_interference"] += sev * 22 + rng.normal(0, 2, n)
        df.loc[mask, "signal_quality"]      -= sev * 8  + rng.normal(0, 1, n)
        df.loc[mask, "call_drop_rate"]      += sev * 3
        df.loc[mask, "handover_success"]    -= sev * 2
        df.loc[mask, "retransmission_rate"] += sev * 9

    elif ft == "F6":
        surge = sev * (1 + 0.5 * np.sin(np.pi * t))
        df.loc[mask, "traffic_gb"]    *= (1 + surge * 0.85)
        df.loc[mask, "active_users"]   = (df.loc[mask, "active_users"] * (1 + surge * 0.80)).astype(int)
        df.loc[mask, "call_drop_rate"] += sev * 5 * surge
        df.loc[mask, "latency_ms"]     += sev * 55 * surge
        df.loc[mask, "cpu_load"]       += sev * 28 * surge

    clips = {
        "traffic_gb": (0, None), "active_users": (0, None),
        "call_setup_success": (0, 100), "call_drop_rate": (0, 100),
        "handover_success": (0, 100), "signal_quality": (-130, -50),
        "retransmission_rate": (0, 100), "latency_ms": (5, 2000),
        "cpu_load": (0, 99), "unit_temperature": (15, 100),
        "supply_voltage": (40, 56), "uplink_interference": (-140, -50),
    }
    for col, (lo, hi) in clips.items():
        df[col] = df[col].clip(lower=lo, upper=hi)
    df["active_users"] = df["active_users"].astype(int)

    return df


def main(seed=None):
    cfg = load_config()
    if seed is not None:
        cfg["seed"] = seed

    rng = np.random.default_rng(cfg["seed"])
    site_seeds = {s["site_id"]: int(rng.integers(0, 1_000_000)) for s in cfg["site_profiles"]}

    start = datetime(2024, 1, 1)
    n_intervals = cfg["n_days"] * 24 * (60 // cfg["interval_minutes"])
    timestamps = pd.date_range(start, periods=n_intervals, freq="15min")

    frames = []
    for sc in cfg["site_profiles"]:
        df_site = build_site(sc, timestamps, np.random.default_rng(site_seeds[sc["site_id"]]))
        frames.append(df_site)

    df = pd.concat(frames, ignore_index=True)

    fault_rng = np.random.default_rng(cfg["seed"] + 99)
    for evt in cfg["fault_events"]:
        df = inject_fault(df, evt, fault_rng)

    miss_rng = np.random.default_rng(cfg["seed"] + 1)
    for col in KPI_COLS:
        df.loc[miss_rng.random(len(df)) < cfg["missing_rate"], col] = np.nan

    df = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    df.to_csv(ROOT / "data/telemetry.csv", index=False)

    labels = []
    for evt in cfg["fault_events"]:
        s = start + timedelta(days=evt["day_start"] - 1, hours=evt["hour_start"])
        e = s + timedelta(hours=evt["duration_hours"])
        labels.append({
            "event_id":      evt["id"],
            "site_id":       evt["site"],
            "fault_type":    evt["fault_type"],
            "start_ts":      s.isoformat(),
            "end_ts":        e.isoformat(),
            "affected_kpis": json.dumps(evt["affected_kpis"]),
            "severity":      evt["severity"],
            "in_eval_window": evt["day_start"] >= 11,
        })
    pd.DataFrame(labels).to_csv(ROOT / "ground_truth/fault_labels.csv", index=False)

    print(f"Generated {len(df):,} rows  |  {len(cfg['fault_events'])} fault events  |  missing={df[KPI_COLS].isna().mean().mean():.2%}")
    return df


if __name__ == "__main__":
    main()
