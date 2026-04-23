#!/usr/bin/env python3
"""
Forest Plot of Transfer Measurements in Robot Foundation Models.
IEEE conference-grade figure (ICRA / CoRL / RSS style).

Layout: Standard 3-panel forest plot
  Left panel:  Study labels (paper + comparison)
  Center panel: Effect plot with CIs, pooled diamonds, zero-line
  Right panel:  Numeric ΔP [95% CI] and n

Typography: Times New Roman (matching IEEE template)
Dimensions: 7.16" wide (IEEE figure*), auto height
Markers: Squares weighted by inverse-variance; diamonds for pooled
Colors: Muted 5-color accessible palette with alternating row bands

Output: ../figures/forest_plot.pdf (and .png)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import beta as beta_dist, norm
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────
# IEEE TYPOGRAPHY SETUP
# ──────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 9,
    'axes.titlesize': 9,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7,
    'mathtext.fontset': 'stix',
    'pdf.fonttype': 42,       # TrueType (editable in Illustrator/Inkscape)
    'ps.fonttype': 42,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.4,
    'ytick.major.width': 0.4,
})

# ──────────────────────────────────────────────────
# DATA CLASSES
# ──────────────────────────────────────────────────

@dataclass
class Measurement:
    id: str
    paper: str
    ref_num: str
    group: str
    comparison: str
    delta_pp: float
    baseline_pct: Optional[float] = None
    treatment_pct: Optional[float] = None
    n_baseline: Optional[int] = None
    n_treatment: Optional[int] = None
    ci_lo: Optional[float] = None
    ci_hi: Optional[float] = None
    reported_ci: bool = False
    flags: List[str] = field(default_factory=list)
    label: str = ""
    weight: float = 0.0

# ──────────────────────────────────────────────────
# STATISTICAL FUNCTIONS
# ──────────────────────────────────────────────────

def newcombe_wilson_ci(k1, n1, k2, n2, alpha=0.05):
    p1 = k1 / n1 if n1 > 0 else 0
    p2 = k2 / n2 if n2 > 0 else 0
    z = norm.ppf(1 - alpha / 2)
    def wilson(k, n):
        p = k / n
        denom = 1 + z**2 / n
        center = (p + z**2 / (2 * n)) / denom
        spread = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
        return max(0, center - spread), min(1, center + spread)
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    delta = p2 - p1
    lo = delta - np.sqrt((p1 - l1)**2 + (u2 - p2)**2)
    hi = delta + np.sqrt((p2 - l2)**2 + (u1 - p1)**2)
    return delta, lo, hi


def approximate_ci_from_delta(delta_pp, n, alpha=0.05):
    se = np.sqrt(2 * 0.25 / max(n, 1))
    z = norm.ppf(1 - alpha / 2)
    return (delta_pp / 100 - z * se) * 100, (delta_pp / 100 + z * se) * 100


def dersimonian_laird(effects, variances):
    w = 1.0 / variances
    theta_f = np.sum(w * effects) / np.sum(w)
    Q = np.sum(w * (effects - theta_f)**2)
    df = len(effects) - 1
    C = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0, (Q - df) / C) if C > 0 else 0
    w_re = 1.0 / (variances + tau2)
    theta_re = np.sum(w_re * effects) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    I2 = max(0, (Q - df) / Q * 100) if Q > df else 0
    return theta_re, se_re, tau2, I2, Q


# ──────────────────────────────────────────────────
# DATA (verified from 21 paper readings)
# ──────────────────────────────────────────────────

def build_measurements():
    data = []

    # ── ACTION REPRESENTATION (Ranks 1–3 in Table 1) ──
    data.append(Measurement(
        id="A1", paper="CogACT", ref_num="14", group="Action Representation",
        comparison="DiT diffusion vs. AR head",
        baseline_pct=34.3, treatment_pct=74.8, delta_pp=40.5,
        n_baseline=432, n_treatment=432,
        label="CogACT [1]: DiT vs. AR head (sim)"))
    data.append(Measurement(
        id="A5", paper="SpatialVLA", ref_num="13", group="Action Representation",
        comparison="Adaptive 8194 vs. 256-bin grid",
        delta_pp=40.9, n_baseline=500, n_treatment=500,
        baseline_pct=25.0, treatment_pct=65.9,
        label="SpatialVLA [13]: adaptive vs. linear grid"))
    data.append(Measurement(
        id="A6", paper="FAST", ref_num="19", group="Action Representation",
        comparison="DCT+BPE vs. naïve (bussing, 20 Hz)",
        baseline_pct=0.0, treatment_pct=55.0, delta_pp=55.0,
        n_baseline=50, n_treatment=50,
        reported_ci=True, ci_lo=35.0, ci_hi=75.0,
        label="FAST [19]: DCT+BPE vs. naïve (20 Hz)"))
    data.append(Measurement(
        id="A7", paper="FAST", ref_num="19", group="Action Representation",
        comparison="DCT+BPE vs. naïve (fold, 50 Hz)",
        baseline_pct=0.0, treatment_pct=55.0, delta_pp=55.0,
        n_baseline=50, n_treatment=50,
        reported_ci=True, ci_lo=35.0, ci_hi=75.0,
        label="FAST [19]: DCT+BPE vs. naïve (50 Hz)"))
    data.append(Measurement(
        id="A9", paper="FAST", ref_num="19", group="Action Representation",
        comparison="DCT+BPE vs. naïve (DROID, 15 Hz)",
        baseline_pct=25.0, treatment_pct=45.0, delta_pp=20.0,
        n_baseline=44, n_treatment=44,
        reported_ci=True, ci_lo=5.0, ci_hi=35.0,
        label="FAST [19]: DCT+BPE vs. naïve (15 Hz)"))
    data.append(Measurement(
        id="A2", paper="CogACT", ref_num="14", group="Action Representation",
        comparison="DiT vs. MLP action head",
        delta_pp=10.0, n_baseline=432, n_treatment=432,
        baseline_pct=64.8, treatment_pct=74.8,
        label="CogACT [1]: DiT vs. MLP head (sim)"))
    data.append(Measurement(
        id="A10", paper="Octo", ref_num="4", group="Action Representation",
        comparison="Diffusion vs. discrete head",
        baseline_pct=18.0, treatment_pct=83.0, delta_pp=65.0,
        n_baseline=40, n_treatment=40,
        label="Octo [5]: diffusion vs. discrete head"))

    # ── ENVIRONMENT DIVERSITY (Rank 4) ──
    data.append(Measurement(
        id="E1", paper="π₀.₅", ref_num="7", group="Environment Diversity",
        comparison="3 → 104 training locations",
        baseline_pct=30.0, treatment_pct=75.0, delta_pp=45.0,
        n_baseline=40, n_treatment=40,
        reported_ci=True,
        label="π₀.₅ [7]: 3→104 locations"))
    data.append(Measurement(
        id="E3", paper="GR-2", ref_num="11", group="Environment Diversity",
        comparison="Diffusion augmentation (unseen env.)",
        baseline_pct=71.7, treatment_pct=87.0, delta_pp=15.3,
        flags=["n NR"],
        label="GR-2 [11]: diffusion augmentation"))

    # ── GENERALIST PRETRAINING (Ranks 5–6) ──
    data.append(Measurement(
        id="G1", paper="Gemini", ref_num="12", group="Generalist Pretraining",
        comparison="Specialist scratch → generalist FT",
        baseline_pct=0.0, treatment_pct=79.0, delta_pp=79.0,
        n_baseline=20, n_treatment=20,
        label="Gemini [12]: scratch→generalist FT"))
    data.append(Measurement(
        id="G5", paper="GR00T N1", ref_num="10", group="Generalist Pretraining",
        comparison="Pretrained vs. from-scratch DP (real)",
        baseline_pct=46.4, treatment_pct=76.8, delta_pp=30.4,
        n_baseline=65, n_treatment=65,
        label="GR00T N1 [10]: pretrained vs. DP"))
    data.append(Measurement(
        id="G7", paper="RDT-1B", ref_num="16", group="Generalist Pretraining",
        comparison="Cross-emb. pretrain vs. scratch",
        baseline_pct=5.0, treatment_pct=47.0, delta_pp=42.0,
        n_baseline=56, n_treatment=56,
        label="RDT-1B [8]: pretrained vs. scratch"))
    data.append(Measurement(
        id="G10", paper="HPT", ref_num="9", group="Generalist Pretraining",
        comparison="Cross-emb. trunk FT vs. scratch",
        baseline_pct=43.3, treatment_pct=70.0, delta_pp=26.7,
        n_baseline=45, n_treatment=45,
        reported_ci=True, ci_lo=14.7, ci_hi=38.7,
        label="HPT [9]: pretrained trunk vs. scratch"))
    data.append(Measurement(
        id="G4", paper="RT-1", ref_num="1", group="Generalist Pretraining",
        comparison="ImageNet pretrain vs. random init",
        delta_pp=33.0,
        baseline_pct=40.0, treatment_pct=73.0,
        n_baseline=72, n_treatment=72,
        label="RT-1 [1]: ImageNet pre. vs. scratch"))

    # ── CROSS-EMBODIMENT DATA (Rank 7) ──
    data.append(Measurement(
        id="C1", paper="OpenVLA", ref_num="5", group="Cross-Embodiment Data",
        comparison="Bridge-only → OXE-full",
        baseline_pct=45.6, treatment_pct=76.3, delta_pp=30.7,
        n_baseline=170, n_treatment=170,
        reported_ci=True, ci_lo=20.0, ci_hi=41.4,
        label="OpenVLA [5]: Bridge→OXE (+30.7)"))
    data.append(Measurement(
        id="C2", paper="Octo", ref_num="4", group="Cross-Embodiment Data",
        comparison="Bridge-only → 25 datasets",
        baseline_pct=43.0, treatment_pct=83.0, delta_pp=40.0,
        n_baseline=40, n_treatment=40,
        label="Octo [5]: 1→25 datasets (+40)"))
    data.append(Measurement(
        id="C5", paper="CrossFormer", ref_num="8", group="Cross-Embodiment Data",
        comparison="Single → 20-robot (aggregate)",
        baseline_pct=67.0, treatment_pct=73.0, delta_pp=6.0,
        n_baseline=116, n_treatment=116,
        label="CrossFormer [8]: agg. (+6)"))
    data.append(Measurement(
        id="C6", paper="CrossFormer", ref_num="8", group="Cross-Embodiment Data",
        comparison="Single → 20-robot (WidowX)",
        delta_pp=-2.2,
        n_baseline=20, n_treatment=20,
        baseline_pct=50.0, treatment_pct=47.8,
        label="CrossFormer [8]: WidowX (−2.2)"))
    data.append(Measurement(
        id="C7", paper="CrossFormer", ref_num="8", group="Cross-Embodiment Data",
        comparison="Single → 20-robot (ALOHA)",
        delta_pp=20.0,
        n_baseline=20, n_treatment=20,
        baseline_pct=30.0, treatment_pct=50.0,
        label="CrossFormer [8]: ALOHA (+20)"))
    data.append(Measurement(
        id="C9", paper="RT-1", ref_num="1", group="Cross-Embodiment Data",
        comparison="EDR-only → EDR+Kuka",
        baseline_pct=22.0, treatment_pct=39.0, delta_pp=17.0,
        n_baseline=72, n_treatment=72,
        label="RT-1 [1]: EDR+Kuka data (+17)"))

    # ── NEGATIVE TRANSFER / HIDDEN REGRESSIONS ──
    data.append(Measurement(
        id="N2", paper="CrossFormer", ref_num="8", group="Negative Transfer",
        comparison="Carrot→plate per-task regression",
        delta_pp=-34.0,
        n_baseline=12, n_treatment=12,
        baseline_pct=75.0, treatment_pct=41.0,
        label="CrossFormer [8]: carrot→plate"))
    data.append(Measurement(
        id="N3", paper="GR00T N1", ref_num="10", group="Negative Transfer",
        comparison="Coffee Setup Mug regression",
        baseline_pct=19.6, treatment_pct=2.0, delta_pp=-17.6,
        n_baseline=100, n_treatment=100,
        label="GR00T N1 [10]: Coffee Mug"))
    data.append(Measurement(
        id="N4", paper="GR00T N1", ref_num="10", group="Negative Transfer",
        comparison="Catastrophic forgetting",
        baseline_pct=76.6, treatment_pct=0.0, delta_pp=-76.6,
        n_baseline=15, n_treatment=15,
        label="GR00T N1 [10]: catastrophic forget."))
    data.append(Measurement(
        id="N5", paper="GR00T N1", ref_num="10", group="Negative Transfer",
        comparison="Dark Cabinet: more data hurts",
        baseline_pct=86.6, treatment_pct=69.7, delta_pp=-16.9,
        n_baseline=100, n_treatment=100,
        label="GR00T N1 [10]: data inversion"))
    data.append(Measurement(
        id="N10", paper="Diff. Policy", ref_num="18", group="Negative Transfer",
        comparison="ImageNet frozen hurts Push-T",
        delta_pp=-30.0,
        baseline_pct=84.0, treatment_pct=54.0,
        n_baseline=50, n_treatment=50,
        label="Diff. Policy [18]: ImageNet hurts"))
    data.append(Measurement(
        id="N8", paper="OpenVLA", ref_num="5", group="Negative Transfer",
        comparison="7-DoF head → 0% on bimanual",
        delta_pp=-50.0,
        baseline_pct=50.0, treatment_pct=0.0,
        n_baseline=56, n_treatment=56,
        flags=["structural"],
        label="OpenVLA [5]: 0% on bimanual"))

    return data


# ──────────────────────────────────────────────────
# CI COMPUTATION
# ──────────────────────────────────────────────────

def compute_cis(measurements):
    for m in measurements:
        if m.reported_ci and m.ci_lo is not None:
            continue
        if (m.baseline_pct is not None and m.treatment_pct is not None
                and m.n_baseline is not None and m.n_treatment is not None
                and m.n_baseline > 0 and m.n_treatment > 0):
            k1 = int(round(m.baseline_pct / 100 * m.n_baseline))
            k2 = int(round(m.treatment_pct / 100 * m.n_treatment))
            k1 = max(0, min(k1, m.n_baseline))
            k2 = max(0, min(k2, m.n_treatment))
            _, lo, hi = newcombe_wilson_ci(k1, m.n_baseline, k2, m.n_treatment)
            m.ci_lo = lo * 100
            m.ci_hi = hi * 100
        elif m.n_baseline is not None and m.n_treatment is not None:
            lo, hi = approximate_ci_from_delta(m.delta_pp,
                                               (m.n_baseline + m.n_treatment) // 2)
            m.ci_lo = lo
            m.ci_hi = hi
            m.flags.append("approx_ci")


def compute_weights(measurements):
    for m in measurements:
        if m.ci_lo is not None and m.ci_hi is not None:
            ci_width = max(m.ci_hi - m.ci_lo, 0.1)
            se = ci_width / (2 * 1.96)
            m.weight = 1.0 / max(se**2, 0.01)
        else:
            m.weight = 0.5
    weights = [m.weight for m in measurements if m.weight > 0]
    if weights:
        w_max = max(weights)
        for m in measurements:
            m.weight = max(0.15, m.weight / w_max)


# ──────────────────────────────────────────────────
# GROUPS AND STYLING
# ──────────────────────────────────────────────────

GROUP_ORDER = [
    "Action Representation",
    "Environment Diversity",
    "Generalist Pretraining",
    "Cross-Embodiment Data",
    "Negative Transfer",
]

# Muted, print-safe, colorblind-accessible palette
GROUP_COLORS = {
    "Action Representation": "#1b6ca8",   # steel blue
    "Environment Diversity": "#388e3c",   # forest green
    "Generalist Pretraining": "#c62828",  # dark red
    "Cross-Embodiment Data": "#5e35b1",   # deep purple
    "Negative Transfer":     "#6d4c41",   # warm brown
}


# ──────────────────────────────────────────────────
# META-ANALYSIS
# ──────────────────────────────────────────────────

def run_meta_analysis_per_group(measurements):
    results = {}
    for group in GROUP_ORDER:
        group_ms = [m for m in measurements if m.group == group
                    and m.ci_lo is not None and m.ci_hi is not None]
        if len(group_ms) < 2:
            results[group] = None
            continue
        effects = np.array([m.delta_pp for m in group_ms])
        variances = []
        for m in group_ms:
            se = (m.ci_hi - m.ci_lo) / (2 * 1.96)
            variances.append(max(se**2, 0.01))
        variances = np.array(variances)
        pooled, se, tau2, I2, Q = dersimonian_laird(effects, variances)
        results[group] = {
            "pooled": pooled, "se": se,
            "ci_lo": pooled - 1.96 * se, "ci_hi": pooled + 1.96 * se,
            "tau2": tau2, "I2": I2, "Q": Q, "k": len(group_ms),
        }
    return results


# ──────────────────────────────────────────────────
# IEEE-GRADE FOREST PLOT
# ──────────────────────────────────────────────────

def create_forest_plot(measurements, meta_results, output_path):
    """
    Publication-quality 4-panel forest plot at IEEE double-column width.

    Panel layout:
      Col 0 (Group):  Colored group label spanning rows vertically
      Col 1 (Study):  Individual study labels
      Col 2 (Plot):   Effect plot with CIs, squares, diamonds
      Col 3 (Stats):  ΔP [95% CI]  n
    """
    grouped = {g: [] for g in GROUP_ORDER}
    for m in measurements:
        if m.group in grouped:
            grouped[m.group].append(m)

    # Build row list — NO header rows, NO spacer rows
    rows = []
    group_spans = {}  # group → (first_row, last_row)
    for g in GROUP_ORDER:
        first = len(rows)
        for m in grouped[g]:
            rows.append(('study', m))
        if meta_results.get(g) is not None:
            rows.append(('pooled', (g, meta_results[g])))
        group_spans[g] = (first, len(rows) - 1)

    n_rows = len(rows) + 1  # +1 for header row

    # ── FIGURE SIZE ──
    FIG_W = 7.16
    ROW_H = 0.27
    FIG_H = max(3.5, n_rows * ROW_H + 0.55)

    fig = plt.figure(figsize=(FIG_W, FIG_H))

    # 4-panel gridspec: group 10% | labels 32% | plot 38% | numbers 20%
    gs = fig.add_gridspec(1, 4, width_ratios=[0.10, 0.32, 0.38, 0.20],
                          wspace=0.01, left=0.005, right=0.995,
                          top=0.965, bottom=0.06)
    ax_G = fig.add_subplot(gs[0, 0])   # group labels
    ax_L = fig.add_subplot(gs[0, 1])   # study labels
    ax_C = fig.add_subplot(gs[0, 2])   # effect plot
    ax_R = fig.add_subplot(gs[0, 3])   # numeric values

    XMIN, XMAX = -90, 90

    for ax in (ax_G, ax_L, ax_C, ax_R):
        ax.set_ylim(-0.5, n_rows - 0.5)
        ax.invert_yaxis()
        ax.set_yticks([])
        for sp in ('top', 'left', 'right', 'bottom'):
            ax.spines[sp].set_visible(False)
        ax.set_xticks([])

    # Center panel keeps its x-axis
    ax_C.spines['bottom'].set_visible(True)
    ax_C.spines['bottom'].set_linewidth(0.4)
    ax_C.set_xlim(XMIN, XMAX)
    ax_C.set_xlabel('ΔP (percentage points)', fontsize=8, labelpad=3)
    ax_C.set_xticks([-80, -60, -40, -20, 0, 20, 40, 60, 80])
    ax_C.tick_params(axis='x', labelsize=7, length=2, width=0.3)

    # Zero line
    ax_C.axvline(x=0, color='#333333', linewidth=0.6, zorder=1)

    # Light grid
    for xg in [-60, -40, -20, 20, 40, 60]:
        ax_C.axvline(x=xg, color='#ebebeb', linewidth=0.3, zorder=0)

    # Direction hints
    ax_C.text(0.25, 1.005, '← Harms', fontsize=6.5, color='#999999',
              ha='center', va='bottom', transform=ax_C.transAxes,
              fontstyle='italic')
    ax_C.text(0.75, 1.005, 'Helps →', fontsize=6.5, color='#999999',
              ha='center', va='bottom', transform=ax_C.transAxes,
              fontstyle='italic')

    # ── HEADER ROW at y=0 ──
    ax_G.text(0.40, 0, 'Factor', fontsize=8, ha='center', va='center',
              color='#333333', transform=ax_G.get_yaxis_transform())
    ax_L.text(0.02, 0, 'Study', fontsize=8, va='center',
              color='#333333', transform=ax_L.get_yaxis_transform())
    ax_C.text(0, 0, 'ΔP (percentage points)', fontsize=8, va='center',
              ha='center', color='#333333')
    ax_R.text(0.03, 0, 'ΔP [95% CI]', fontsize=8, va='center',
              color='#333333', transform=ax_R.get_yaxis_transform())
    ax_R.text(0.92, 0, 'n', fontsize=8, va='center', ha='right',
              color='#333333', transform=ax_R.get_yaxis_transform())
    # Separator line below header
    for ax in (ax_G, ax_L, ax_C, ax_R):
        ax.axhline(y=0.5, color='#999999', linewidth=0.5, zorder=5)

    # ── GROUP LABELS (spanning, in the left column) ──
    for g in GROUP_ORDER:
        first, last = group_spans[g]
        # Offset by +1 for header row
        first_y = first + 1
        last_y = last + 1
        mid_y = (first_y + last_y) / 2
        color = GROUP_COLORS[g]
        meta = meta_results.get(g)

        # Colored side bar
        ax_G.plot([0.85, 0.85], [first_y - 0.4, last_y + 0.4],
                  color=color, linewidth=2.0, solid_capstyle='round',
                  transform=ax_G.get_yaxis_transform(), zorder=3, clip_on=False)

        # Group name (short)
        short_names = {
            "Action Representation": "Action\nRepr.",
            "Environment Diversity": "Env.\nDiversity",
            "Generalist Pretraining": "Generalist\nPretrain.",
            "Cross-Embodiment Data": "Cross-\nEmbod.",
            "Negative Transfer": "Negative\nTransfer",
        }
        label = short_names.get(g, g)
        ax_G.text(0.40, mid_y, label, fontsize=7, color=color,
                  ha='center', va='center', linespacing=1.1,
                  transform=ax_G.get_yaxis_transform(), zorder=4)

        # I²/k under the name
        if meta:
            ax_G.text(0.40, mid_y + 0.8, f"I²={meta['I2']:.0f}%, k={meta['k']}",
                      fontsize=6, color='#777777', ha='center', va='center',
                      fontstyle='italic',
                      transform=ax_G.get_yaxis_transform(), zorder=4)

        # Light horizontal separator between groups (except after last)
        if g != GROUP_ORDER[-1]:
            sep_y = last_y + 0.5
            for ax in (ax_G, ax_L, ax_C, ax_R):
                ax.axhline(y=sep_y, color='#dddddd', linewidth=0.4, zorder=0)

    # ── RENDER ROWS ──
    for i, (rtype, rdata) in enumerate(rows):
        y = i + 1  # offset by 1 for header row

        if rtype == 'study':
            m = rdata
            color = GROUP_COLORS[m.group]

            # Subtle alternating band (within group)
            g_first = group_spans[m.group][0]
            row_in_group = i - g_first
            if row_in_group % 2 == 1:
                for ax in (ax_L, ax_C, ax_R):
                    ax.axhspan(y - 0.5, y + 0.5, color='#f8f8f8', zorder=0,
                               linewidth=0)

            # LEFT: study label
            ax_L.text(0.02, y, m.label, fontsize=7, va='center', color='#333333',
                      transform=ax_L.get_yaxis_transform())

            # CENTER: effect plot
            sq_size = max(2.8, min(6.5, 2.8 + m.weight * 3.5))

            if m.ci_lo is not None and m.ci_hi is not None:
                lo_draw = max(XMIN, m.ci_lo)
                hi_draw = min(XMAX, m.ci_hi)

                # CI whisker
                ax_C.plot([lo_draw, hi_draw], [y, y],
                          color=color, linewidth=0.7, zorder=2,
                          solid_capstyle='butt', alpha=0.7)

                # End caps
                cap_h = 0.15
                if m.ci_lo >= XMIN:
                    ax_C.plot([m.ci_lo]*2, [y - cap_h, y + cap_h],
                              color=color, linewidth=0.5, zorder=2, alpha=0.7)
                if m.ci_hi <= XMAX:
                    ax_C.plot([m.ci_hi]*2, [y - cap_h, y + cap_h],
                              color=color, linewidth=0.5, zorder=2, alpha=0.7)

                # Arrows for truncated CIs
                if m.ci_lo < XMIN:
                    ax_C.annotate('', xy=(XMIN + 1, y),
                                  xytext=(XMIN + 5, y),
                                  arrowprops=dict(arrowstyle='-|>',
                                                  color=color, lw=0.5))
                if m.ci_hi > XMAX:
                    ax_C.annotate('', xy=(XMAX - 1, y),
                                  xytext=(XMAX - 5, y),
                                  arrowprops=dict(arrowstyle='-|>',
                                                  color=color, lw=0.5))

                # Square marker
                ax_C.plot(np.clip(m.delta_pp, XMIN, XMAX), y,
                          's', color=color, markersize=sq_size,
                          markeredgecolor='white', markeredgewidth=0.3,
                          zorder=3)
            else:
                # No CI → open diamond
                ax_C.plot(m.delta_pp, y, 'D', color=color, markersize=3.5,
                          markerfacecolor='white', markeredgewidth=0.6,
                          zorder=3)

            # RIGHT: numerics
            if m.ci_lo is not None and m.ci_hi is not None:
                txt = f"{m.delta_pp:+.1f}  [{m.ci_lo:.0f}, {m.ci_hi:.0f}]"
            else:
                txt = f"{m.delta_pp:+.1f}"
            ax_R.text(0.03, y, txt, fontsize=7, va='center', color='#444444',
                      transform=ax_R.get_yaxis_transform())

            if m.n_baseline is not None:
                ax_R.text(0.92, y, str(m.n_baseline), fontsize=7,
                          va='center', ha='right', color='#888888',
                          transform=ax_R.get_yaxis_transform())

        elif rtype == 'pooled':
            gname, meta = rdata
            color = GROUP_COLORS[gname]
            p = meta["pooled"]
            clo = max(XMIN, meta["ci_lo"])
            chi = min(XMAX, meta["ci_hi"])

            # Diamond
            dh = 0.28
            diamond = plt.Polygon(
                [[clo, y], [p, y - dh], [chi, y], [p, y + dh]],
                closed=True, facecolor=color, edgecolor='white',
                linewidth=0.4, alpha=0.75, zorder=4)
            ax_C.add_patch(diamond)

            # Pooled label
            ax_L.text(0.02, y, f'Pooled (k={meta["k"]})',
                      fontsize=7, fontstyle='italic',
                      color=color, va='center',
                      transform=ax_L.get_yaxis_transform())

            # Pooled numerics
            txt = f"{p:+.1f}  [{meta['ci_lo']:.0f}, {meta['ci_hi']:.0f}]"
            ax_R.text(0.03, y, txt, fontsize=7,
                      color=color, va='center',
                      transform=ax_R.get_yaxis_transform())

    # ── SAVE ──
    plt.savefig(output_path, dpi=600, bbox_inches='tight', pad_inches=0.02)
    plt.savefig(output_path.replace('.pdf', '.png'), dpi=300,
                bbox_inches='tight', pad_inches=0.02)
    print(f"Saved: {output_path}")
    print(f"Saved: {output_path.replace('.pdf', '.png')}")


# ──────────────────────────────────────────────────
# CSV EXPORT
# ──────────────────────────────────────────────────

def export_csv(measurements, path):
    import csv
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id','paper','ref_num','group','comparison',
                     'baseline_pct','treatment_pct','delta_pp',
                     'n_baseline','n_treatment','ci_lo','ci_hi','weight','flags'])
        for m in measurements:
            w.writerow([
                m.id, m.paper, m.ref_num, m.group, m.comparison,
                f"{m.baseline_pct:.1f}" if m.baseline_pct is not None else "",
                f"{m.treatment_pct:.1f}" if m.treatment_pct is not None else "",
                f"{m.delta_pp:.1f}",
                m.n_baseline or "", m.n_treatment or "",
                f"{m.ci_lo:.1f}" if m.ci_lo is not None else "",
                f"{m.ci_hi:.1f}" if m.ci_hi is not None else "",
                f"{m.weight:.3f}", ";".join(m.flags) if m.flags else ""])
    print(f"Exported: {path}")


def print_summary(meta_results):
    print("\n" + "="*72)
    print("META-ANALYSIS SUMMARY (DerSimonian-Laird Random Effects)")
    print("="*72)
    fmt = "{:<26} {:>8} {:>18} {:>6} {:>4}"
    print(fmt.format("Group", "Pooled", "95% CI", "I²", "k"))
    print("-"*72)
    for g in GROUP_ORDER:
        r = meta_results.get(g)
        if r is None:
            print(f"{g:<26} {'(k < 2)':>30}")
        else:
            ci = f"[{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]"
            print(fmt.format(g, f"{r['pooled']:+.1f}pp", ci,
                             f"{r['I2']:.0f}%", str(r['k'])))
    print("="*72)


# ──────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────

if __name__ == "__main__":
    import os

    measurements = build_measurements()
    print(f"Measurements: {len(measurements)}")

    compute_cis(measurements)
    print(f"With CIs: {sum(1 for m in measurements if m.ci_lo is not None)}"
          f"/{len(measurements)}")

    compute_weights(measurements)
    meta_results = run_meta_analysis_per_group(measurements)
    print_summary(meta_results)

    fig_dir = os.path.join(os.path.dirname(__file__), '..', 'figures')
    os.makedirs(fig_dir, exist_ok=True)

    create_forest_plot(measurements, meta_results,
                       os.path.join(fig_dir, 'forest_plot.pdf'))

    export_csv(measurements,
               os.path.join(os.path.dirname(__file__), 'forest_plot_data.csv'))
    print("\nDone!")
