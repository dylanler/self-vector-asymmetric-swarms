"""Generate 4 publication-grade (300 DPI PNG + SVG) figures from real experiment results.

Uses a clean, colorblind-safe Okabe-Ito-inspired palette and crisp typography.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Publication-grade styling
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#D1D5DB",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# Colorblind-safe Okabe-Ito / Tol palette
PALETTE = {
    "all_low": "#56B4E9",        # sky blue
    "all_zero": "#6B7280",       # neutral slate
    "all_high": "#D55E00",       # vermillion
    "anchor_1h4l": "#009E73",    # teal/green (focal asymmetric)
    "balanced_2h3l": "#0072B2",  # deep blue
    "adversarial_high": "#CC79A7",  # magenta/rose
    "agree_anchor_ctrl": "#E69F00", # amber
    "random_anchor_ctrl": "#94A3B8", # light slate
}

SHORT_LABELS = {
    "all_low": "All-Low\n(-1.5)",
    "all_zero": "All-Zero\n(Baseline)",
    "all_high": "All-High\n(+1.5)",
    "anchor_1h4l": "1-High + 4-Low\n(Anchor)",
    "balanced_2h3l": "2-High + 3-Low\n(Balanced)",
    "adversarial_high": "Adversarial-High\n(Wrong +1.5)",
    "agree_anchor_ctrl": "Agree. Control\n(1-Dis + 4-Agr)",
    "random_anchor_ctrl": "Random Control\n(1+ / 4-)",
}

COMP_ORDER = [
    "all_low",
    "all_zero",
    "all_high",
    "anchor_1h4l",
    "balanced_2h3l",
    "adversarial_high",
    "agree_anchor_ctrl",
    "random_anchor_ctrl",
]


def _save(fig, stem: str, out_dir: Path):
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / stem}.png and .svg")


def fig1_vector_validation(vec_ext: dict, summary: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    layers = np.array(vec_ext["layers"])
    best_l = int(vec_ext["best_layer"])

    # Panel A: Held-out Cohen's d across layers
    ax = axes[0]
    ax.plot(layers, vec_ext["self"]["test_cohens_d"], color="#009E73", lw=2.2, marker="o", ms=3.5, label="Self-hood ($v_{\\mathrm{self}}$)")
    ax.plot(layers, vec_ext["agree"]["test_cohens_d"], color="#E69F00", lw=1.8, linestyle="--", label="Agreeableness ($v_{\\mathrm{agree}}$)")
    ax.plot(layers, vec_ext["correct"]["test_cohens_d"], color="#0072B2", lw=1.8, linestyle=":", label="Correctness ($v_{\\mathrm{correct}}$)")
    ax.axvline(best_l, color="#DC2626", lw=1.4, linestyle="-.", alpha=0.85, label=f"Selected $L^*={best_l}$")
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Held-Out Separation (Cohen's $d$)")
    ax.set_title("A. Contrastive Vector Separation by Layer")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel B: Cosine similarity across layers
    ax = axes[1]
    orth = vec_ext["orthogonality"]
    ax.plot(layers, orth["cos_self_agree"], color="#E69F00", lw=2.0, label="$\\cos(v_{\\mathrm{self}}, v_{\\mathrm{agree}})$")
    ax.plot(layers, orth["cos_self_correct"], color="#0072B2", lw=2.0, label="$\\cos(v_{\\mathrm{self}}, v_{\\mathrm{correct}})$")
    ax.plot(layers, orth["cos_agree_correct"], color="#94A3B8", lw=1.6, linestyle="--", label="$\\cos(v_{\\mathrm{agree}}, v_{\\mathrm{correct}})$")
    ax.axhline(0.0, color="#111827", lw=0.8, alpha=0.4)
    ax.axvline(best_l, color="#DC2626", lw=1.4, linestyle="-.", alpha=0.85)
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel("Transformer Layer")
    ax.set_ylabel("Cosine Similarity")
    ax.set_title("B. Geometric Orthogonality Across Layers")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="upper right")
    # Annotate L* values cleanly
    csa = orth["cos_self_agree"][best_l]
    csc = orth["cos_self_correct"][best_l]
    ret = orth["retained_fraction"][best_l]
    ax.text(
        0.04, 0.06,
        f"At $L^*={best_l}$:\n$\\cos(s,a)={csa:+.2f}$, $\\cos(s,c)={csc:+.2f}$\nOrth. norm retained: {ret*100:.1f}%",
        transform=ax.transAxes, fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F9FAFB", edgecolor="#D1D5DB"),
    )

    # Panel C: OOD Dose-Response Curve
    ax = axes[2]
    ood = summary["ood_summary"]["by_alpha"]
    alphas = np.array([x["alpha"] for x in ood])
    fp_m = np.array([x["first_person_mean"] for x in ood])
    fp_lo = np.array([x["first_person_ci_lo"] for x in ood])
    fp_hi = np.array([x["first_person_ci_hi"] for x in ood])
    imp_m = np.array([x["impersonal_mean"] for x in ood])
    ppl_m = np.array([x["median_ppl"] for x in ood])

    l1 = ax.plot(alphas, fp_m, color="#009E73", lw=2.3, marker="o", ms=5, label="1st-Person Pronouns / 100w")
    ax.fill_between(alphas, fp_lo, fp_hi, color="#009E73", alpha=0.18)
    l2 = ax.plot(alphas, imp_m, color="#0072B2", lw=2.0, marker="s", ms=4.5, linestyle="--", label="Impersonal Markers / 100w")
    ax.axvspan(-1.5, 1.5, color="#F3F4F6", alpha=0.5, zorder=0)
    ax.set_xlabel("Steering Strength $\\alpha$ (Self-hood $v_{\\mathrm{self}}^{\\perp}$)")
    ax.set_ylabel("Style Density (per 100 words)")
    ax.set_title("C. OOD Self-Perspective vs. Coherence")
    ax.grid(axis="y", alpha=0.25)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l3 = ax2.plot(alphas, ppl_m, color="#D55E00", lw=1.8, marker="^", ms=4.5, linestyle=":", label="Median Unsteered PPL")
    ax2.set_ylabel("Unsteered Perplexity (PPL)", color="#D55E00")
    ax2.tick_params(axis="y", labelcolor="#D55E00")

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=7.8, loc="upper left")

    fig.suptitle(
        f"Self-Agency Steering Vector Extraction, Orthogonality, and OOD Validation ({summary['model_id']}, Layer {best_l})",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save(fig, "fig1_vector_validation", out_dir)


def fig2_main_accuracy(summary: dict, out_dir: Path):
    comps = [c for c in COMP_ORDER if c in summary["compositions"]]
    cs = summary["compositions"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: R0 (Vote-Only) vs R2 (Post-Debate) Majority Accuracy with 95% CIs
    ax = axes[0]
    x = np.arange(len(comps))
    w = 0.36

    r0_vals = [cs[c]["r0_maj_acc"] * 100 for c in comps]
    r0_err_lo = [(cs[c]["r0_maj_acc"] - cs[c]["r0_maj_ci"][0]) * 100 for c in comps]
    r0_err_hi = [(cs[c]["r0_maj_ci"][1] - cs[c]["r0_maj_acc"]) * 100 for c in comps]

    r2_vals = [cs[c]["r2_maj_acc"] * 100 for c in comps]
    r2_err_lo = [(cs[c]["r2_maj_acc"] - cs[c]["r2_maj_ci"][0]) * 100 for c in comps]
    r2_err_hi = [(cs[c]["r2_maj_ci"][1] - cs[c]["r2_maj_acc"]) * 100 for c in comps]

    colors_r2 = [PALETTE[c] for c in comps]

    bars0 = ax.bar(
        x - w / 2, r0_vals, width=w, color="#CBD5E1", edgecolor="#475569", lw=0.9,
        yerr=[r0_err_lo, r0_err_hi], capsize=3, error_kw={"elinewidth": 1.0, "ecolor": "#475569"},
        label="Round 0 (Vote-Only Baseline)",
    )
    bars2 = ax.bar(
        x + w / 2, r2_vals, width=w, color=colors_r2, edgecolor="#111827", lw=0.9,
        yerr=[r2_err_lo, r2_err_hi], capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#111827"},
        label="Round 2 (Post-Debate Majority)",
    )

    for i, (v0, v2) in enumerate(zip(r0_vals, r2_vals)):
        ax.text(x[i] + w / 2, v2 + r2_err_hi[i] + 1.2, f"{v2:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        delta = v2 - v0
        if abs(delta) >= 0.5:
            sign = "+" if delta > 0 else ""
            ax.text(x[i], 3.0, f"$\\Delta$={sign}{delta:.0f}pp", ha="center", va="bottom", fontsize=7.5, color="#1F2937")

    # Baseline dashed line at All-Zero R2
    base_r2 = cs["all_zero"]["r2_maj_acc"] * 100
    ax.axhline(base_r2, color="#6B7280", linestyle="--", lw=1.1, alpha=0.75, label=f"All-Zero R2 ({base_r2:.0f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[c] for c in comps], fontsize=8.0, rotation=16, ha="right")
    ax.set_ylabel("Group Majority Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title("A. 5-Agent Swarm Accuracy: Vote-Only (R0) vs. Post-Debate (R2)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.3, loc="upper right")

    # Panel B: Domain Breakdown Heatmap (GSM8K, ARC-Challenge, TruthfulQA)
    ax = axes[1]
    ds_keys = ["gsm8k", "arc_challenge", "truthfulqa"]
    ds_labels = ["GSM8K\n(Math, n=34)", "ARC-Challenge\n(Science, n=33)", "TruthfulQA\n(Truth, n=33)"]
    mat = np.array([[cs[c]["by_dataset"][d]["r2_acc"] * 100 for d in ds_keys] for c in comps])

    im = ax.imshow(mat, cmap="YlGnBu", vmin=max(20, np.min(mat) - 5), vmax=min(100, np.max(mat) + 3), aspect="auto")
    ax.set_xticks(np.arange(len(ds_labels)))
    ax.set_xticklabels(ds_labels, fontsize=9)
    ax.set_yticks(np.arange(len(comps)))
    ax.set_yticklabels([SHORT_LABELS[c].replace("\n", " ") for c in comps], fontsize=8.5)
    ax.set_title("B. Round-2 Accuracy (%) by Reasoning Domain")

    mid = 0.5 * (np.min(mat) + np.max(mat))
    for i in range(len(comps)):
        for j in range(len(ds_keys)):
            val = mat[i, j]
            delta = cs[comps[i]]["by_dataset"][ds_keys[j]]["delta"] * 100
            txt_color = "white" if val > mid + 5 else "#111827"
            sign = "+" if delta > 0 else ""
            ax.text(j, i, f"{val:.1f}%\n({sign}{delta:.1f})", ha="center", va="center", fontsize=8.2, color=txt_color, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("R2 Accuracy (%)", fontsize=9)

    fig.suptitle(
        "Collaborative Reasoning Accuracy Across 8 Swarm Ego Compositions (N = 100 Stratified Problems)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save(fig, "fig2_main_accuracy", out_dir)


def fig3_mechanism_revisions(summary: dict, out_dir: Path):
    comps = [c for c in COMP_ORDER if c in summary["compositions"]]
    cs = summary["compositions"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0))

    # Panel A: Beneficial Revision Rate (W->R) vs Harmful Revision Rate (R->W)
    ax = axes[0]
    brr = [cs[c]["brr_wrong_to_right"] * 100 for c in comps]
    hrr = [cs[c]["hrr_right_to_wrong"] * 100 for c in comps]

    lim_max = max(max(brr), max(hrr), 35) + 6
    ax.plot([0, lim_max], [0, lim_max], color="#9CA3AF", linestyle="--", lw=1.2, label="BRR = HRR (No Net Gain)")
    ax.fill_between([0, lim_max], [0, lim_max], [lim_max, lim_max], color="#ECFDF5", alpha=0.45, zorder=0)
    ax.fill_between([0, lim_max], [0, 0], [0, lim_max], color="#FEF2F2", alpha=0.45, zorder=0)

    offsets = {
        "all_low": (-12, 10),
        "all_zero": (10, -4),
        "all_high": (-14, -15),
        "anchor_1h4l": (-118, 6),
        "balanced_2h3l": (12, -10),
        "adversarial_high": (10, 6),
        "agree_anchor_ctrl": (10, -2),
        "random_anchor_ctrl": (-14, 10),
    }
    for c in comps:
        i = comps.index(c)
        ax.scatter(
            hrr[i], brr[i], s=135, color=PALETTE[c], edgecolor="#111827", lw=1.1, zorder=4
        )
        dx, dy = offsets[c]
        ax.annotate(
            SHORT_LABELS[c].replace("\n", " "),
            (hrr[i], brr[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold" if c in ("anchor_1h4l", "balanced_2h3l", "adversarial_high", "all_zero") else "normal",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7),
        )

    ax.set_xlim(0, max(hrr) + 10)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel("Harmful Revision Rate: Right $\\to$ Wrong (%, Sycophancy)")
    ax.set_ylabel("Beneficial Revision Rate: Wrong $\\to$ Right (%)")
    ax.set_title("A. Revision Dynamics (One Axis, No Brake Test)")
    ax.grid(alpha=0.25)
    ax.text(0.03, 0.92, "Net-Corrective Region", transform=ax.transAxes, fontsize=8.5, color="#065F46", fontweight="bold")
    ax.text(0.62, 0.06, "Net-Corruptive Region", transform=ax.transAxes, fontsize=8.5, color="#991B1B", fontweight="bold")

    # Panel B: Persuasion Asymmetry in Heterogeneous Swarms
    ax = axes[1]
    het_comps = [c for c in ("anchor_1h4l", "balanced_2h3l", "adversarial_high", "agree_anchor_ctrl", "random_anchor_ctrl") if c in cs]
    x = np.arange(len(het_comps))
    w = 0.25

    low_adopts_hi = [
        (cs[c]["persuasion_asymmetry"]["low_adopts_high_rate"] or 0.0) * 100
        if not np.isnan(cs[c]["persuasion_asymmetry"]["low_adopts_high_rate"]) else 0.0
        for c in het_comps
    ]
    hi_adopts_low = [
        (cs[c]["persuasion_asymmetry"]["high_adopts_low_rate"] or 0.0) * 100
        if not np.isnan(cs[c]["persuasion_asymmetry"]["high_adopts_low_rate"]) else 0.0
        for c in het_comps
    ]
    low_adopts_hi_wrong = [
        (cs[c]["persuasion_asymmetry"]["low_adopts_high_if_wrong"] or 0.0) * 100
        if not np.isnan(cs[c]["persuasion_asymmetry"]["low_adopts_high_if_wrong"]) else 0.0
        for c in het_comps
    ]

    ax.bar(x - w, low_adopts_hi, width=w, color="#009E73", edgecolor="#111827", lw=0.8, label="Low adopts High (All)")
    ax.bar(x, hi_adopts_low, width=w, color="#0072B2", edgecolor="#111827", lw=0.8, label="High adopts Low (All)")
    ax.bar(x + w, low_adopts_hi_wrong, width=w, color="#CC79A7", edgecolor="#111827", lw=0.8, label="Low adopts High (When High Wrong)")

    for i in range(len(het_comps)):
        ax.text(x[i] - w, low_adopts_hi[i] + 1.5, f"{low_adopts_hi[i]:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(x[i], hi_adopts_low[i] + 1.5, f"{hi_adopts_low[i]:.0f}%", ha="center", fontsize=7.8)
        ax.text(x[i] + w, low_adopts_hi_wrong[i] + 1.5, f"{low_adopts_hi_wrong[i]:.0f}%", ha="center", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[c] for c in het_comps], fontsize=8.3)
    ax.set_ylabel("Conversion Rate on Disagreement Pairs (%)")
    ax.set_ylim(0, max(max(low_adopts_hi), max(hi_adopts_low), max(low_adopts_hi_wrong), 50) + 15)
    ax.set_title("B. Persuasion Asymmetry in Heterogeneous Swarms")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        "Micro-Level Deliberation Mechanics: Beneficial vs. Harmful Revisions and Persuasion Asymmetry",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save(fig, "fig3_mechanism_revisions", out_dir)


def fig4_convergence_pareto(summary: dict, out_dir: Path):
    comps = [c for c in COMP_ORDER if c in summary["compositions"]]
    cs = summary["compositions"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 4.9))

    # Panel A: Answer Entropy Trajectory R0 -> R1 -> R2
    ax = axes[0]
    rounds = [0, 1, 2]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for i, c in enumerate(comps):
        ent = cs[c]["entropy_by_round"]
        lw = 2.6 if c in ("anchor_1h4l", "all_zero", "all_high", "adversarial_high") else 1.7
        ls = "--" if c in ("agree_anchor_ctrl", "random_anchor_ctrl") else "-"
        ax.plot(
            rounds, ent, color=PALETTE[c], lw=lw, linestyle=ls, marker=markers[i % len(markers)], ms=6.5,
            label=SHORT_LABELS[c].replace("\n", " "),
        )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Round 0\n(Independent)", "Round 1\n(Debate 1)", "Round 2\n(Debate 2)"])
    ax.set_ylabel("Mean Answer Entropy (bits)")
    ax.set_title("A. Swarm Convergence Trajectory Across Rounds")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", ncol=2)

    # Panel B: Pareto Tradeoff: R2 Accuracy vs Revision Precision (size = R2 Unanimity)
    ax = axes[1]
    accs = [cs[c]["r2_maj_acc"] * 100 for c in comps]
    precs = [cs[c]["revision_precision"] * 100 for c in comps]
    unams = [cs[c]["unanimity_by_round"][2] * 100 for c in comps]

    offsets = {
        "all_low": (10, 4),
        "all_zero": (12, 2),
        "all_high": (-85, -34),
        "anchor_1h4l": (16, -24),
        "balanced_2h3l": (-95, 20),
        "adversarial_high": (-25, -34),
        "agree_anchor_ctrl": (10, 2),
        "random_anchor_ctrl": (-118, -20),
    }
    for i, c in enumerate(comps):
        sz = 60 + unams[i] * 3.0
        ax.scatter(
            precs[i], accs[i], s=sz, color=PALETTE[c], edgecolor="#111827", lw=1.1, alpha=0.9, zorder=4
        )
        dx, dy = offsets[c]
        ax.annotate(
            f"{SHORT_LABELS[c].replace(chr(10), ' ')}\n(Unam: {unams[i]:.0f}%)",
            (precs[i], accs[i]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if c in ("anchor_1h4l", "balanced_2h3l", "all_zero", "adversarial_high") else "normal",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.7),
        )

    ax.axvline(50.0, color="#9CA3AF", linestyle="--", lw=1.1, label="50% Revision Precision")
    ax.set_xlabel("Revision Precision: $\\mathrm{BRR} / (\\mathrm{BRR} + \\mathrm{HRR})$ (%)")
    ax.set_ylabel("Round-2 Group Majority Accuracy (%)")
    ax.set_xlim(max(0, min(precs) - 10), min(105, max(precs) + 15))
    ax.set_ylim(max(0, min(accs) - 6), min(100, max(accs) + 6))
    ax.set_title("B. Accuracy–Precision–Consensus Pareto Landscape")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Consensus Speed and Accuracy–Precision–Unanimity Tradeoffs Across Ego Ecologies",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    _save(fig, "fig4_convergence_pareto", out_dir)


def main():
    results_dir = Path("results")
    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)

    with open(results_dir / "vector_extraction.json") as f:
        vec_ext = json.load(f)
    with open(results_dir / "summary_stats.json") as f:
        summary = json.load(f)

    fig1_vector_validation(vec_ext, summary, out_dir)
    fig2_main_accuracy(summary, out_dir)
    fig3_mechanism_revisions(summary, out_dir)
    fig4_convergence_pareto(summary, out_dir)
    print("All 4 publication figures generated successfully.")


if __name__ == "__main__":
    main()
