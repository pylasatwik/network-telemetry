import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KPI_COLS = [
    "traffic_gb", "active_users", "call_setup_success",
    "call_drop_rate", "handover_success", "signal_quality",
    "retransmission_rate", "latency_ms", "cpu_load",
    "unit_temperature", "supply_voltage", "uplink_interference",
]

PROFILE_COLOR = {
    "urban_high": "#E63946", "urban_mid": "#F4A261",
    "suburban": "#2A9D8F",   "rural": "#457B9D",
}
SITE_PROFILE = {
    "site_00": "urban_high", "site_01": "urban_mid", "site_02": "suburban",
    "site_03": "suburban",   "site_04": "rural",     "site_05": "urban_high",
    "site_06": "urban_mid",  "site_07": "rural",     "site_08": "suburban",
    "site_09": "urban_mid",
}


def savefig(fig, name):
    path = ROOT / f"plots/{name}"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}")


def plot_seasonality(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.flatten()
    examples = {"urban_high": "site_00", "urban_mid": "site_01", "suburban": "site_02", "rural": "site_04"}
    for ax, (prof, sid) in zip(axes, examples.items()):
        sub = df[(df["site_id"] == sid) & (df["timestamp"] < "2024-01-11") & (df["timestamp"].dt.weekday < 5)].copy()
        sub["hour"] = sub["timestamp"].dt.hour
        agg = sub.groupby("hour")["traffic_gb"].agg(["mean", "std"])
        ax.fill_between(agg.index, agg["mean"] - agg["std"], agg["mean"] + agg["std"],
                        alpha=0.25, color=PROFILE_COLOR[prof])
        ax.plot(agg.index, agg["mean"], color=PROFILE_COLOR[prof], lw=2)
        ax.set_title(f"{prof.replace('_',' ').title()} — {sid}", fontsize=9)
        ax.set_xlabel("Hour"); ax.set_ylabel("Traffic (GB)")
        ax.set_xticks(range(0, 24, 4))
    fig.suptitle("Daily Traffic Seasonality — Training Window (Weekdays)", fontsize=12)
    plt.tight_layout()
    savefig(fig, "fig1_seasonality.png")


def plot_heterogeneity(df):
    train = df[df["timestamp"] < "2024-01-11"]
    stats = train.groupby("site_id")["traffic_gb"].agg(["mean", "std"]).sort_values("mean", ascending=False)
    colors = [PROFILE_COLOR[SITE_PROFILE[s]] for s in stats.index]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(stats.index, stats["mean"], yerr=stats["std"], color=colors,
           capsize=4, alpha=0.85, edgecolor="black", linewidth=0.5)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=c, label=p.replace("_"," ").title()) for p, c in PROFILE_COLOR.items()])
    ax.set_ylabel("Mean Traffic ± 1 SD (GB)"); ax.set_title("Site Heterogeneity")
    plt.tight_layout()
    savefig(fig, "fig2_heterogeneity.png")


def plot_correlation(df):
    train = df[(df["site_id"] == "site_00") & (df["timestamp"] < "2024-01-11")][KPI_COLS]
    corr = train.corr()
    labels = [c.replace("_", "\n") for c in KPI_COLS]
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(KPI_COLS))); ax.set_yticks(range(len(KPI_COLS)))
    ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
    ax.set_yticklabels(labels, fontsize=7)
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("KPI Cross-Correlation — site_00 (Training Window)")
    plt.tight_layout()
    savefig(fig, "fig3_correlation.png")


def plot_fault_signatures(df):
    cases = [
        ("site_00", "F1 — RF Degradation",    "2024-01-11 06:00", "2024-01-12 00:00",
         ["signal_quality", "call_drop_rate", "retransmission_rate"]),
        ("site_03", "F4 — Sleeping Cell",      "2024-01-12 13:00", "2024-01-12 17:00",
         ["traffic_gb", "active_users", "call_setup_success"]),
        ("site_04", "F5 — Interference Burst", "2024-01-13 08:00", "2024-01-13 10:00",
         ["uplink_interference", "signal_quality", "call_drop_rate"]),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(14, 9))
    for row, (sid, title, ts, te, kpis) in enumerate(cases):
        ps = pd.Timestamp(ts) - pd.Timedelta(hours=4)
        pe = pd.Timestamp(te) + pd.Timedelta(hours=4)
        w = df[(df["site_id"] == sid) & (df["timestamp"].between(ps, pe))]
        for col, kpi in enumerate(kpis):
            ax = axes[row][col]
            ax.plot(w["timestamp"], w[kpi], lw=1.2, color="#264653", alpha=0.85)
            ax.axvspan(pd.Timestamp(ts), pd.Timestamp(te), alpha=0.2, color="#E63946")
            ax.set_title(kpi.replace("_", " "), fontsize=8)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %H:%M"))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=6)
            if col == 0:
                ax.set_ylabel(title.split("—")[0].strip(), fontsize=8)
    fig.suptitle("Fault Signatures", fontsize=12)
    plt.tight_layout()
    savefig(fig, "fig4_fault_signatures.png")


def plot_scores(scored, alerts, gt):
    sid = "site_00"
    sd = scored[scored["site_id"] == sid].sort_values("timestamp")
    sa = alerts[alerts["site_id"] == sid]
    sg = gt[(gt["site_id"] == sid) & gt["in_eval_window"]]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(sd["timestamp"], sd["score"],    lw=0.9, color="#457B9D", label="Ensemble")
    ax.plot(sd["timestamp"], sd["if_rank"],  lw=0.6, color="#A8DADC", alpha=0.6, label="IF rank")
    ax.plot(sd["timestamp"], sd["bl_rank"],  lw=0.6, color="#F4A261", alpha=0.6, label="Baseline rank")
    for _, a in sa.iterrows():
        ax.axvspan(a["alert_start"], a["alert_end"], alpha=0.25, color="#E63946", zorder=2)
    for _, ev in sg.iterrows():
        ax.axvspan(pd.Timestamp(ev["start_ts"]), pd.Timestamp(ev["end_ts"]), alpha=0.12, color="#2A9D8F", zorder=1)
    from matplotlib.patches import Patch
    ax.legend(handles=[*ax.get_legend_handles_labels()[0][:3],
                        Patch(color="#E63946", alpha=0.4, label="Alert"),
                        Patch(color="#2A9D8F", alpha=0.3, label="True fault")],
              loc="upper left", fontsize=8)
    ax.set_title(f"Anomaly Scores — {sid} (Evaluation Window)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    plt.tight_layout()
    savefig(fig, "fig5_anomaly_scores.png")


def plot_archetype_recall(metrics):
    archs = ["F1","F2","F3","F4","F5","F6"]
    labels = ["RF Degrad.", "Clock Drift", "Power", "Sleeping", "Interference", "Overload"]
    recalls = [metrics["per_archetype"][a]["recall"] for a in archs]
    colors  = ["#2A9D8F" if r >= 0.5 else "#E63946" for r in recalls]
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar([f"{a}\n{l}" for a, l in zip(archs, labels)], recalls,
                  color=colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axhline(0.5, color="gray", linestyle="--", lw=1)
    ax.set_ylim(0, 1.15)
    for bar, v in zip(bars, recalls):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylabel("Event-Level Recall")
    ax.set_title("Per-Archetype Recall")
    plt.tight_layout()
    savefig(fig, "fig6_archetype_recall.png")


def plot_failure_case(df, scored, gt, alerts):
    f2 = gt[(gt["fault_type"] == "F2") & gt["in_eval_window"]].sort_values("start_ts").iloc[0]
    sid = f2["site_id"]
    s, e = pd.Timestamp(f2["start_ts"]), pd.Timestamp(f2["end_ts"])
    ps, pe = s - pd.Timedelta(hours=6), e + pd.Timedelta(hours=6)

    w  = df[(df["site_id"] == sid) & (df["timestamp"].between(ps, pe))]
    sw = scored[(scored["site_id"] == sid) & (scored["timestamp"].between(ps, pe))]
    sa = alerts[alerts["site_id"] == sid]

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(w["timestamp"], w["handover_success"], lw=1.2, color="#264653")
    axes[0].axvspan(s, e, alpha=0.2, color="#E63946")
    axes[0].set_ylabel("Handover Success (%)")
    axes[0].set_title(f"Failure Case: F2 Clock Sync Drift — {sid}\nSubtle single-KPI degradation, missed by detector")

    axes[1].plot(w["timestamp"], w["latency_ms"], lw=1.2, color="#457B9D")
    axes[1].axvspan(s, e, alpha=0.2, color="#E63946")
    axes[1].set_ylabel("Latency (ms)")

    axes[2].plot(sw["timestamp"], sw["score"], lw=1.2, color="#E63946")
    for _, a in sa.iterrows():
        axes[2].axvspan(a["alert_start"], a["alert_end"], alpha=0.3, color="#E63946")
    axes[2].axvspan(s, e, alpha=0.15, color="#2A9D8F")
    axes[2].set_ylabel("Ensemble Score")
    axes[2].set_xlabel("Timestamp")

    for ax in axes:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right", fontsize=7)
    plt.tight_layout()
    savefig(fig, "fig7_failure_case.png")


def main():
    df     = pd.read_csv(ROOT / "data/telemetry.csv",        parse_dates=["timestamp"])
    scored = pd.read_csv(ROOT / "data/scored_telemetry.csv", parse_dates=["timestamp"])
    alerts = pd.read_csv(ROOT / "outputs/alerts.csv",        parse_dates=["alert_start", "alert_end"])
    gt     = pd.read_csv(ROOT / "ground_truth/fault_labels.csv")
    with open(ROOT / "outputs/metrics.json") as f:
        metrics = json.load(f)

    print("Generating plots...")
    plot_seasonality(df)
    plot_heterogeneity(df)
    plot_correlation(df)
    plot_fault_signatures(df)
    plot_scores(scored, alerts, gt)
    plot_archetype_recall(metrics)
    plot_failure_case(df, scored, gt, alerts)
    print("Done.")


if __name__ == "__main__":
    main()
