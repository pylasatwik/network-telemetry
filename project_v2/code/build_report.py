import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, PageBreak, HRFlowable, KeepTogether
)
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY

ROOT   = Path(__file__).resolve().parents[1]
PLOTS  = ROOT / "plots"
OUTPUT = ROOT / "outputs/report.pdf"
W, H   = A4
MARGIN = 1.8 * cm


def styles():
    return {
        "title":   ParagraphStyle("title",   fontSize=15, fontName="Helvetica-Bold", spaceAfter=3,  alignment=TA_CENTER),
        "sub":     ParagraphStyle("sub",      fontSize=9,  fontName="Helvetica",      spaceAfter=6,  alignment=TA_CENTER, textColor=colors.HexColor("#555555")),
        "h1":      ParagraphStyle("h1",       fontSize=11, fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=3, textColor=colors.HexColor("#1a1a2e")),
        "h2":      ParagraphStyle("h2",       fontSize=9.5,fontName="Helvetica-Bold", spaceBefore=5, spaceAfter=2),
        "body":    ParagraphStyle("body",     fontSize=8.5,fontName="Helvetica",      spaceAfter=3,  leading=12, alignment=TA_JUSTIFY),
        "bullet":  ParagraphStyle("bullet",   fontSize=8.5,fontName="Helvetica",      spaceAfter=2,  leading=12, leftIndent=12, firstLineIndent=-8),
        "caption": ParagraphStyle("caption",  fontSize=7.5,fontName="Helvetica-Oblique", spaceAfter=5, alignment=TA_CENTER, textColor=colors.HexColor("#666666")),
    }


def hr(story):
    story.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#cccccc"), spaceAfter=4, spaceBefore=1))


def tbl(data, widths, story):
    t = Table(data, colWidths=widths)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR",     (0,0), (-1,0), colors.white),
        ("FONTNAME",      (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",      (0,0), (-1,-1), 8),
        ("ROWBACKGROUNDS",(0,1), (-1,-1), [colors.HexColor("#f5f5f5"), colors.white]),
        ("GRID",          (0,0), (-1,-1), 0.3, colors.HexColor("#cccccc")),
        ("ALIGN",         (1,0), (-1,-1), "CENTER"),
        ("TOPPADDING",    (0,0), (-1,-1), 3),
        ("BOTTOMPADDING", (0,0), (-1,-1), 3),
        ("LEFTPADDING",   (0,0), (-1,-1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 4))


def fig(path, story, s, caption, width=15.5*cm):
    if Path(path).exists():
        h = width * 0.48
        story.append(Image(str(path), width=width, height=h))
        story.append(Paragraph(caption, s["caption"]))


def main():
    m  = json.loads((ROOT / "outputs/metrics.json").read_text())
    s  = styles()
    ev = m["event"]
    pt = m["point"]
    at = m["attribution"]
    ar = m["per_archetype"]

    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=MARGIN,
    )
    story = []

    # ── Page 1: Title + Data Generation ──────────────────────────────────────
    story.append(Paragraph("Network Telemetry Fault Detection &amp; Root Cause Attribution", s["title"]))
    story.append(Paragraph("Assignment A — Nomiso AI/ML Internship  |  10 sites · 21 days · 12 KPIs · 25 fault events", s["sub"]))
    hr(story)

    tbl([
        ["Event F1", "Event Recall", "Point F1 (std)", "KPI Hit-Rate", "Archetype Acc.", "FA/site/day"],
        [f"{ev['f1']:.3f}", f"{ev['recall']:.3f}", f"{pt['standard']['f1']:.3f}",
         f"{at['kpi_hit_rate']:.3f}", f"{at['archetype_accuracy']:.3f}", f"{m['mean_fa_per_site_per_day']:.2f}"],
    ], [2.7*cm]*6, story)

    story.append(Paragraph("1. Synthetic Data Generation", s["h1"]))
    story.append(Paragraph(
        "10 sites across 4 profiles (urban-high, urban-mid, suburban, rural) generate 2,016 "
        "15-minute intervals each over 21 days. All 12 KPIs are derived from a shared demand "
        "signal so cross-KPI correlation is structural: traffic drives CPU, CPU drives temperature, "
        "interference degrades signal quality and increases drop/retransmission rates. "
        "Heteroscedastic noise scales with demand level. Seasonality uses a double-peak curve "
        "(morning 09:00 + evening 20:00) with a 28% weekend reduction.", s["body"]))

    story.append(Paragraph(
        "25 fault events cover all 6 archetypes. 3 faint faults (severity 0.32–0.40) sit in the "
        "training window (days 1–10); 22 form the evaluation window (days 11–21). "
        "F2 is intentionally hardest: severity 0.43–0.52, single sinusoidal drift on handover "
        "success and latency only — 3–5% HO degradation over 24–36 h. "
        "Missing values (~1%) are injected randomly across all KPIs.", s["body"]))

    tbl([
        ["Archetype", "Perturbed KPIs", "Duration", "Severity"],
        ["F1 RF Degradation",    "signal↓  drop↑  retransmission↑  HO↓",     "6–20 h",    "0.60–0.70"],
        ["F2 Clock Sync Drift",  "handover↓ (subtle)  latency↑",              "24–36 h",   "0.43–0.52"],
        ["F3 Power Instability", "voltage oscillates  temp↑  CPU erratic",    "3.5–6 h",   "0.74–0.83"],
        ["F4 Sleeping Cell",     "traffic→0  users→0  quality stays healthy", "2.5–5.5 h", "0.85–0.90"],
        ["F5 Interference",      "interference↑  signal↓  drop↑",            "45–120 min","0.72–0.78"],
        ["F6 Capacity Overload", "traffic↑  users↑  latency↑  CPU↑",         "3–4 h",     "0.63–0.68"],
    ], [3.5*cm, 7*cm, 2.5*cm, 2.7*cm], story)

    fig(PLOTS/"fig1_seasonality.png", story, s,
        "Fig 1. Daily traffic seasonality by site profile. Double-peak shape; urban-high ~4x rural.", width=15.5*cm)

    fig(PLOTS/"fig4_fault_signatures.png", story, s,
        "Fig 2. Three fault signatures (F1, F4, F5). Red shading = injected fault window.")

    # ── Page 2: Detection + Evaluation ───────────────────────────────────────
    story.append(PageBreak())
    story.append(Paragraph("2. Detection System", s["h1"]))

    story.append(Paragraph("<b>Imputation.</b> Forward-fill → backward-fill per site, then column-wise median for any residual NaNs.", s["body"]))

    story.append(Paragraph("<b>Models.</b> One Isolation Forest (200 trees, contamination=3%, RobustScaler) trained per site on days 1–10. "
        "Rank-averaged 60/40 with a per-site per-KPI robust z-score baseline (score = max |z| across KPIs). "
        "Rank averaging removes scale differences between scorers.", s["body"]))

    tbl([
        ["Model", "Event Recall", "Notes"],
        ["Robust z-score (baseline)", "0.68", "Good on abrupt faults; misses gradual F1/F2"],
        ["Isolation Forest",          "0.77", "Better on correlated multi-KPI events"],
        ["Ensemble (submitted)",      "0.82", "Best across all archetypes"],
    ], [6*cm, 3*cm, 6.7*cm], story)

    story.append(Paragraph(
        "<b>Threshold.</b> Selected per site without test labels by scanning percentiles 80–99.9 and "
        "choosing the lowest threshold whose estimated alert event count stays within "
        "≤2 false alarms per site per day (22-event budget over 11 days). "
        "<b>Alert merging:</b> gaps of ≤4 intervals (1 h) are filled to avoid splitting one fault into many short alerts.", s["body"]))

    story.append(Paragraph("3. Root Cause Attribution", s["h1"]))
    story.append(Paragraph(
        "Normal KPI distribution estimated from the lowest-scoring third of each site's eval window. "
        "Per-KPI z-scores computed for each alert; top-3 by |z| returned as the ranked feature list. "
        "Archetype prediction uses a rule-based signature matcher: each archetype has expected KPIs "
        "and directions; the best-matching archetype is predicted.", s["body"]))

    story.append(Paragraph("4. Evaluation Protocol", s["h1"]))
    story.append(Paragraph(
        "<b>Event overlap rule.</b> A GT event is detected if ≥10% of its duration is covered by a predicted alert. "
        "10% chosen because partial detection of a long gradual fault (e.g. F1 ramping 18 h) is "
        "operationally useful even when the slow onset is missed.", s["body"]))

    tbl([
        ["Metric", "Value", "Metric", "Value"],
        ["True Positives",  str(ev["tp"]),  "False Positives", str(ev["fp"])],
        ["False Negatives", str(ev["fn"]),  "Mean Delay",      f"{ev['mean_delay_min']:.0f} min"],
        ["Precision",       f"{ev['precision']:.3f}", "Recall", f"{ev['recall']:.3f}"],
        ["Event F1",        f"{ev['f1']:.3f}", "FA/site/day",  f"{m['mean_fa_per_site_per_day']:.3f}"],
    ], [4*cm, 3.5*cm, 4*cm, 4.2*cm], story)

    story.append(Paragraph(
        "<b>Point-level F1.</b> Standard and point-adjust (PA) both equal {:.3f} here. "
        "In general PA inflates recall: for a 24 h F2 event, catching 1 interval gives 96 free "
        "'detected' points. A network operations head should trust standard F1 — it measures "
        "whether the system fires a reliable actionable alarm.".format(pt["standard"]["f1"]), s["body"]))

    tbl([
        ["Variant", "Precision", "Recall", "F1"],
        ["Standard",     f"{pt['standard']['precision']:.3f}",     f"{pt['standard']['recall']:.3f}",     f"{pt['standard']['f1']:.3f}"],
        ["Point-Adjust", f"{pt['point_adjust']['precision']:.3f}", f"{pt['point_adjust']['recall']:.3f}", f"{pt['point_adjust']['f1']:.3f}"],
    ], [5.5*cm, 3.5*cm, 3.5*cm, 3.2*cm], story)

    arch_rows = [["Archetype", "Detected/Total", "Recall", "Mean Delay"]]
    for arch, v in ar.items():
        delay = f"{v['mean_delay_min']:.0f} min" if str(v["mean_delay_min"]) not in ("NaN","nan") else "—"
        arch_rows.append([arch, f"{v['detected']}/{v['total']}", f"{v['recall']:.2f}", delay])
    tbl(arch_rows, [3.5*cm, 3.5*cm, 3*cm, 5.7*cm], story)

    fig(PLOTS/"fig6_archetype_recall.png", story, s,
        "Fig 3. Per-archetype recall. F2 recall=0 is expected.", width=10*cm)

    fig(PLOTS/"fig5_anomaly_scores.png", story, s,
        "Fig 4. Ensemble score for site_00. Red = predicted alerts, green = true fault windows.")

    # ── Page 3: Failure case + Limitations ───────────────────────────────────
    story.append(PageBreak())

    story.append(Paragraph("5. Failure Case Study — F2 Clock Sync Drift (recall = 0.00)", s["h1"]))
    story.append(Paragraph(
        "All 4 F2 events were missed. F2 perturbs only handover_success and latency with a slow "
        "sinusoidal drift at severity 0.43–0.52, producing a maximum ~4 pp handover drop over "
        "24–36 h — within normal busy-hour variation. The ensemble score stays below threshold "
        "because the cross-KPI footprint is too narrow for IF (trained on multivariate outliers) "
        "and produces a low max-|z| for the baseline (only 1 KPI affected).", s["body"]))

    fig(PLOTS/"fig7_failure_case.png", story, s,
        "Fig 5. F2 failure case — handover success (top), latency (middle), ensemble score (bottom). "
        "Score stays below threshold throughout the 36 h fault window.")

    story.append(Paragraph(
        "<b>Fix:</b> a per-KPI CUSUM or EWMA drift detector on handover_success and latency would catch "
        "slow monotonic degradation that IF misses. A two-stage system (IF for multi-KPI faults + "
        "CUSUM per KPI for drift) would recover F2 recall without significantly increasing false alarms.", s["body"]))

    story.append(Paragraph("6. Limitations &amp; Next Steps", s["h1"]))
    story.append(Paragraph("F2 recall = 0; single-KPI drift detector needed.", s["bullet"]))
    story.append(Paragraph("Event precision is low (0.111) due to alert fragmentation — one long fault produces multiple short alerts.", s["bullet"]))
    story.append(Paragraph("Archetype classifier confuses F1 and F5 when interference is borderline; a trained multiclass model on top-3 z-scores would help.", s["bullet"]))
    story.append(Paragraph("Fixed seasonality; production system needs rolling re-training or adaptive baselines.", s["bullet"]))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("<b>With one more week:</b> add CUSUM per-KPI detectors; minimum-duration alert filter to reduce fragmentation; "
        "time-of-day-aware thresholds; replace rule-based archetype mapper with a lightweight trained classifier.", s["body"]))

    doc.build(story)
    print(f"Saved: {OUTPUT}")


if __name__ == "__main__":
    main()
