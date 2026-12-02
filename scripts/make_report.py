"""Build the 4-page technical report: docs/NeuroCruise_Technical_Report.pdf

    python scripts/make_report.py
"""
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

INK, INK2, ACCENT, RULE = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#2a78d6"), \
    colors.HexColor("#e4e3df")
FIG = Path("docs/figures")
W = A4[0] - 36 * mm

ss = getSampleStyleSheet()
title = ParagraphStyle("t", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=INK,
                       spaceAfter=2)
sub = ParagraphStyle("s", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=12, textColor=INK2,
                     alignment=TA_CENTER)
h1 = ParagraphStyle("h1", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=14,
                    textColor=INK, spaceBefore=8, spaceAfter=3)
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=9, leading=12.2, textColor=INK,
                      spaceAfter=4)
cap = ParagraphStyle("c", parent=body, fontSize=7.8, leading=10, textColor=INK2, spaceAfter=6)
bul = ParagraphStyle("bl", parent=body, leftIndent=10, bulletIndent=2, spaceAfter=2)
cell = ParagraphStyle("cell", parent=body, fontSize=7.8, leading=9.5, spaceAfter=0)


def P(t, st=body):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, bul, bulletText="•") for t in items]


def table(rows, widths, bold_rows=()):
    data = [[Paragraph(str(c), cell) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.6, INK2),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    for r in bold_rows:
        style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef4fc")))
    t.setStyle(TableStyle(style))
    return t


def fig(name, width, caption):
    from PIL import Image as PILImage
    w, h = PILImage.open(FIG / name).size
    return [Image(str(FIG / name), width=width, height=width * h / w), P(caption, cap)]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(INK2)
    canvas.drawString(18 * mm, 10 * mm, "NeuroCruise technical report · github.com/blessedefe4real/NeuroCruise")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{doc.page}")
    canvas.restoreState()


def main():
    s = []
    s += [P("NeuroCruise: Learning-Augmented Model Predictive Control for Adaptive Cruise Control", title),
          P("Blessed Efosa Jegbefumwen · MSc Advanced Control Systems, University of Salford · Technical report v0.4, "
            "December 2026 · Live demo: neurocruise.streamlit.app", sub), Spacer(1, 6)]
    s += [P("<b>Abstract.</b> Adaptive cruise control (ACC) must keep a safe, comfortable distance to a car whose "
            "future behaviour is unknown. Textbook model predictive control (MPC) assumes the lead car keeps its "
            "current speed. NeuroCruise replaces that assumption with a learned GRU forecaster and embeds it in a "
            "constrained, always-feasible MPC solved in under a millisecond. It is benchmarked against PID, "
            "physics-based MPCs, an uncertainty-aware MPC, a distilled neural MPC and a deep reinforcement-learning "
            "agent. On 30 unseen traffic seeds the learned forecast cuts the worst safe-distance violation by 40 % "
            "(paired 95 % CI −43 to −37 %). After fine-tuning it is the smoothest deployable controller behind 406 real "
            "drivers (NGSIM US-101). It keeps an 8-car platoon string-stable at a 0.8 s gap, versus 1.2 s for the "
            "textbook MPC, and it is the only family that never crashed across 20 robustness settings. The neural "
            "MPC is exported to verified C99, and every controller runs as a ROS 2 node.")]

    s += [P("1  Problem and approach", h1),
          P("The project extends my MSc dissertation, a MATLAB/Simulink ACC-MPC. Re-analysis of its logs showed the "
            "spacing output carried zero weight, so the closed loop saturated and the ego speed oscillated down to "
            "−30 m/s. The rebuild uses a gap-speed-acceleration state model with the dissertation's actuator lag "
            "(τ = 0.5 s) and drag, exact zero-order-hold discretisation, and a sparse quadratic programme over a 6 s "
            "horizon (N = 60, OSQP). The QP penalises spacing error, speed error, effort and jerk, enforces "
            "acceleration [−3, 2] m/s² and jerk 5 m/s³ limits, and keeps a 1 s headway as a soft constraint with an "
            "exact-penalty slack, so it is always feasible. The lead car's future speed is a plug-in forecast.")]
    s += bullets([
        "<b>GRU forecaster</b> (PyTorch): 3 s of noisy radar history → 6 s of lead speed; a quantile variant "
        "(10/50/90 %) tightens the MPC safety constraint by the pessimistic forecast.",
        "<b>Bayesian tuning</b> (Optuna TPE) of cost weights and horizon against a safety-first objective.",
        "<b>Neural MPC</b>: a 20-128-128-1 MLP distilled from the MPC with DAgger, with an MPC fallback at "
        "critical headway.",
        "<b>Deep RL</b>: Soft Actor-Critic in a Gymnasium environment, with an RSS-style stopping-distance shield.",
    ])

    s += [P("2  Results", h1),
          P("All controllers share one simulator, with radar noise, actuator lag and identical limits. Synthetic "
            "training, tuning and test seeds are disjoint. Comparisons are paired (same traffic) with 5,000 "
            "bootstrap resamples.")]
    s.append(table([
        ["Controller (30 unseen seeds, median)", "Collisions", "Min TTC [s]", "Max safe-dist. violation [m]",
         "Jerk RMS", "Compute [ms]"],
        ["PID", "0", "3.77", "3.53", "0.385", "–"],
        ["MPC-CV (textbook)", "0", "3.22", "5.61", "0.410", "2.39"],
        ["MPC-GRU (learned forecast)", "0", "3.82", "3.24", "0.373", "0.51"],
        ["MPC-GRU-Tuned (+ Optuna)", "0", "3.84", "2.79", "0.367", "0.30"],
        ["MPC-QGRU-Robust (+ uncertainty)", "0", "3.88", "2.95", "0.380", "2.53"],
        ["NeuralMPC + fallback", "0", "3.80", "3.18", "0.406", "0.029"],
        ["SAC (raw) / SAC + shield", "3 / 0", "3.50 / 4.72", "6.36 / 2.51", "0.61 / 1.08", "0.28"],
    ], [58 * mm, 18 * mm, 20 * mm, 36 * mm, 18 * mm, 22 * mm], bold_rows=(3, 4)))
    s.append(Spacer(1, 4))
    s += fig("monte_carlo_summary.png", W, "Figure 1. Monte-Carlo benchmark on held-out synthetic traffic.")
    s += [P("<b>Statistical confidence.</b> Against the textbook MPC, MPC-GRU lowers the worst safe-distance violation "
            "by 40.1 % (95 % CI −42.9 to −36.7 %) and raises minimum TTC by 19.7 % (+14.0 to +22.0 %). The tuned "
            "variant reaches −49.5 %. Versus a well-built constant-acceleration model the synthetic-traffic gain is "
            "<i>not</i> significant (−1.9 %, CI −7.0 to +0.4 %). The advantage appears on real drivers, in "
            "platoons and under imperfections. Three independently trained GRUs give near-identical closed loops "
            "(min TTC 3.810 ± 0.005 s). Three SAC agents crashed in 1, 1 and 22 of 30 runs without the shield, and "
            "in none with it.")]

    s += [P("3  Real drivers, platoons and robustness", h1),
          P("<b>Real-world validation.</b> 406 passenger-car trajectories from NGSIM US-101 (9.2 h, 10 Hz, congested) "
            "were split by vehicle 50/50. Trained only on synthetic traffic, the GRU forecast real drivers worse "
            "than constant velocity (RMSE 2.56 vs 1.74 m/s), and its 80 % band covered only 51 %. That is a measured "
            "sim-to-real gap. Fine-tuning on the 203 training vehicles cut the error by 41 % to 1.52 m/s, better than "
            "every baseline at every horizon. In closed loop behind 50 held-out real drivers, the fine-tuned MPC "
            "had the lowest jerk and peak braking of all deployable controllers, and nothing crashed.")]
    s += fig("real_world_validation.png", W, "Figure 2. NGSIM validation: example traces, forecast error on unseen "
             "real drivers, closed-loop safe-distance violation.")
    s += [P("<b>String stability.</b> In an 8-car platoon hit by a braking pulse, the worst car-to-car "
            "speed-deviation gain stays below 1 for MPC-GRU down to a 0.8 s gap (0.989). The textbook MPC needs "
            "1.2 s and amplifies disturbances by 38 % per car at 0.8 s. Behind a real driver at 1.0 s, the eighth "
            "car brakes at 0.73 m/s² with MPC-GRU versus 2.58 m/s² with MPC-CV.")]
    s += fig("string_stability.png", W, "Figure 3. String stability vs time gap (left) and an 8-car platoon behind "
             "a real NGSIM driver at a 1.0 s gap (centre: textbook MPC; right: MPC-GRU).")
    s += [P("<b>Robustness.</b> One factor at a time: plant actuator lag 0.3–0.9 s (controllers assume 0.5 s), radar "
            "latency 0–0.3 s, radar dropouts 0–30 %, actuator dead time 0–0.3 s and road grade 0–8 %. Only the "
            "textbook MPC crashed (τ = 0.9 s, and 0.3 s latency, both in the hard-brake test). Latency degrades all "
            "controllers most, and the uncertainty-aware MPC degrades most gracefully.")]
    s += fig("robustness.png", W, "Figure 4. Median safe-distance violation and collisions under each imperfection.")

    s += [P("4  Engineering", h1)]
    s += bullets([
        "<b>Embedded C.</b> The neural MPC (features, MLP, limits) is generated as C99 with no malloc and no "
        "recursion: 77 KB of weights, 19,072 MACs + 257 tanhf per step. Against Python on 2,900 closed-loop steps "
        "the max error is 1.9×10<super>-6</super> m/s². Estimated ≈0.6 ms on a 168 MHz Cortex-M4F (not yet "
        "measured on hardware).",
        "<b>ROS 2.</b> Controller and simulator nodes with a launch file. A software-in-the-loop test drives the "
        "hard-brake and cut-in scenarios over ROS 2 topics in the <font face='Courier'>ros:jazzy</font> container "
        "on every push.",
        "<b>Quality.</b> 23 unit tests, ruff, mypy, coverage, dashboard smoke test, bit-accuracy check for the C "
        "code and a Docker image.",
        "<b>Live demo.</b> An interactive dashboard runs every controller in the browser at "
        "<link href='https://neurocruise.streamlit.app' color='#2a78d6'>neurocruise.streamlit.app</link>.",
    ])
    s += [P("5  Limitations and next steps", h1),
          P("Controllers are trained on synthetic traffic, and only the forecaster is fine-tuned on real data. NGSIM "
            "is congested urban-freeway traffic. Free-flow motorway data (highD) is the next test: the loader, a "
            "human-driver baseline (each controller replays the situations real drivers faced) and tests are ready, "
            "and data access has been requested. Microcontroller "
            "timing is estimated, not measured. Cooperative ACC with V2V communication should push string-stable gaps "
            "below 0.8 s. The RL agent remains the weakest component and depends on its shield.")]
    s += [P("<b>Key references.</b> Rawlings, Mayne &amp; Diehl, <i>Model Predictive Control</i> (2017); Stellato et al., "
            "OSQP (2020); Ross et al., DAgger (2011); Haarnoja et al., Soft Actor-Critic (2018); Shalev-Shwartz et "
            "al., RSS (2017); Ploeg et al., L<sub>p</sub> string stability (2014); Akiba et al., Optuna (2019); "
            "FHWA, NGSIM US-101 dataset; Montanino &amp; Punzo, trajectory reconstruction (2015).", cap)]

    out = Path("docs/NeuroCruise_Technical_Report.pdf")
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                      bottomMargin=16 * mm, title="NeuroCruise technical report",
                      author="Blessed Efosa Jegbefumwen").build(s, onFirstPage=footer, onLaterPages=footer)
    print("saved", out)


if __name__ == "__main__":
    main()
