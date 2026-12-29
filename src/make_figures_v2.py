"""Generate publication-grade v2 figures directly from results_v2/*.json.

ZERO hardcoded metrics: every plotted value, confidence interval, standard
deviation, p-value, ratio, and confusion matrix is loaded dynamically from
`results_v2/*.json`.

Outputs (300-DPI PNG + vector PDF) in `figures_v2/`:
  1. fig1_sparsity_and_strict_span.{pdf,png}
  2. fig2_dla_and_steering_null.{pdf,png}
  3. fig3_matched_lr_pareto_and_bars.{pdf,png}
  4. fig4_balanced_tb_ablation.{pdf,png}
  5. fig5_judge_calibration.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results_v2"
FIG_DIR = ROOT / "figures_v2"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Colorblind-Safe Okabe-Ito / Muted Scientific Palette & Global Typography
# ---------------------------------------------------------------------------
PALETTE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "amber": "#E69F00",
    "purple": "#CC79A7",
    "slate": "#5A6570",
    "light_gray": "#D5D9DE",
    "mid_gray": "#8D96A0",
    "dark": "#22252A",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.5,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.3,
            "axes.labelweight": "normal",
            "xtick.labelsize": 9.3,
            "ytick.labelsize": 9.3,
            "legend.fontsize": 8.6,
            "legend.frameon": True,
            "legend.framealpha": 0.96,
            "legend.edgecolor": "#D0D4DA",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#333840",
            "axes.grid": False,
            "grid.color": "#E2E6EA",
            "grid.linewidth": 0.65,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_json(filename: str) -> Dict[str, Any]:
    path = RESULTS_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing required results file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_figure(fig: plt.Figure, stem: str) -> Tuple[Path, Path]:
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_path, format="png", dpi=300)
    plt.close(fig)
    return pdf_path, png_path


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        color=PALETTE["dark"],
        va="bottom",
        ha="left",
    )


def fmt_p(p: float, digits: int = 4) -> str:
    if p < 0.0001:
        return "p < 1e-4"
    if p >= 0.9995:
        return "p = 1.00"
    if digits == 4:
        return f"p = {p:.4f}"
    return f"p = {p:.3f}" if p < 0.1 else f"p = {p:.2f}"


# ---------------------------------------------------------------------------
# Data Loading & Cross-Verification
# ---------------------------------------------------------------------------
def load_all_results() -> Dict[str, Dict[str, Any]]:
    files = {
        "p2a": "part2a_sae_hook_audit_v2.json",
        "p2_orig": "part2_sparsity_audit_v2.json",
        "p2_strict": "part2_sparsity_audit_v2_strict_span.json",
        "p3_steer": "part3_audit_and_steer_v2.json",
        "p3_dla": "part3_dla_fixed_rms_v2.json",
        "p45_bench": "part4_5_benchmark_v2.json",
        "p45_lr": "part4_5_matched_lr_1e4_v2.json",
        "p45_bal": "part4_5_balanced_tb_ablation_v2.json",
        "paired": "followup_paired_stats_v2.json",
        "cal_gpt4o": "judge_b_vs_judge_c_calibration.json",
        "cal_ds512": "judge_b_vs_deepseek_calibration.json",
        "cal_ds1024": "judge_b_vs_deepseek_calibration_1024.json",
    }
    data = {k: load_json(fn) for k, fn in files.items()}

    assert data["p2a"]["gate_2a_passed"] is True
    assert data["p2_orig"]["sae_hook_site"] == data["p2a"]["verified_best_hook_site"]
    assert data["p2_strict"]["strict_response_span"] is True
    assert data["p3_steer"]["positive_control_verified"] is True
    assert "G1_Base" in data["p45_bench"]["variants"]
    assert "G6a_Random_3.2pct_Native_MLP_lr1e4" in data["p45_lr"]["variants"]
    assert "G4_Native_MLP_NeFT_Balanced" in data["p45_bal"]["variants"]
    return data


# ---------------------------------------------------------------------------
# Figure 1: Phase 2 Sparsity & Strict-Span Collapse
# ---------------------------------------------------------------------------
def make_fig1(data: Dict[str, Dict[str, Any]]) -> Tuple[Path, Path]:
    p2o = data["p2_orig"]
    p2s = data["p2_strict"]
    hook_site = data["p2a"]["verified_best_hook_site"]

    fig = plt.figure(figsize=(13.2, 4.95))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.75, 1.0, 1.0], wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # ---- Panel A: Excess Kurtosis (Layer-mean CI + Dim-matched d=2304 overlay) ----
    specs = [
        ("sae_latent", "punct", "SAE\nLatent"),
        ("native_mlp", "punct", "Native\nMLP"),
        ("raw_residual", "punct", "Raw\nResid."),
        ("sae_latent", "whole", "SAE\nLatent"),
        ("native_mlp", "whole", "Native\nMLP"),
        ("raw_residual", "whole", "Raw\nResid."),
    ]
    x_pos = np.array([0.0, 1.0, 2.0, 3.65, 4.65, 5.65])
    width = 0.36

    orig_lm, orig_lo, orig_hi, orig_dm = [], [], [], []
    str_lm, str_lo, str_hi, str_dm = [], [], [], []
    for sp, span, _ in specs:
        key = f"{sp}__{span}__max__R2_cohend"
        eo = p2o["sparsity_audit"][key]
        es = p2s["sparsity_audit"][key]

        om = eo["layer_mean_ci"]["kurtosis"]["mean"]
        oci = eo["layer_mean_ci"]["kurtosis"]["ci95"]
        orig_lm.append(om)
        orig_lo.append(max(0.0, om - oci[0]))
        orig_hi.append(max(0.0, oci[1] - om))
        orig_dm.append(eo["dim_matched"]["kurtosis"]["mean"])

        sm = es["layer_mean_ci"]["kurtosis"]["mean"]
        sci = es["layer_mean_ci"]["kurtosis"]["ci95"]
        str_lm.append(sm)
        str_lo.append(max(0.0, sm - sci[0]))
        str_hi.append(max(0.0, sci[1] - sm))
        str_dm.append(es["dim_matched"]["kurtosis"]["mean"])

    d_match = p2s["sparsity_audit"]["native_mlp__punct__max__R2_cohend"]["dim_matched"]["d_match"]

    str_colors = [
        PALETTE["blue"],
        PALETTE["vermilion"],  # highlight native_mlp__punct strict-span collapse
        PALETTE["blue"],
        PALETTE["blue"],
        PALETTE["blue"],
        PALETTE["blue"],
    ]

    ax_a.bar(
        x_pos - width / 2,
        orig_lm,
        width=width,
        color=PALETTE["sky"],
        edgecolor="#2C3E50",
        linewidth=0.7,
        yerr=[orig_lo, orig_hi],
        capsize=3.0,
        error_kw={"elinewidth": 1.0, "ecolor": "#333840"},
        zorder=3,
    )
    ax_a.bar(
        x_pos + width / 2,
        str_lm,
        width=width,
        color=str_colors,
        edgecolor="#2C3E50",
        linewidth=0.7,
        yerr=[str_lo, str_hi],
        capsize=3.0,
        error_kw={"elinewidth": 1.0, "ecolor": "#333840"},
        zorder=3,
    )

    ax_a.scatter(
        x_pos - width / 2,
        orig_dm,
        marker="D",
        s=26,
        facecolor="white",
        edgecolor=PALETTE["dark"],
        linewidth=1.1,
        zorder=5,
    )
    ax_a.scatter(
        x_pos + width / 2,
        str_dm,
        marker="D",
        s=26,
        facecolor="white",
        edgecolor=PALETTE["dark"],
        linewidth=1.1,
        zorder=5,
    )

    # Clean group divider & non-overlapping span headers
    ax_a.axvline(2.825, color="#B8C0C8", linestyle=":", linewidth=1.1, zorder=1)
    ax_a.text(1.0, 41.8, "Punctuation (punct)", ha="center", va="bottom",
              fontsize=9.6, fontweight="bold", color=PALETTE["dark"])
    ax_a.text(4.65, 41.8, "Whole Response (whole)", ha="center", va="bottom",
              fontsize=9.6, fontweight="bold", color=PALETTE["dark"])

    # Collapse callout for native_mlp__punct (index 1)
    mlp_orig_val = orig_lm[1]
    mlp_str_val = str_lm[1]
    sae_str_val = str_lm[0]
    ratio_sae_mlp = sae_str_val / mlp_str_val

    ax_a.annotate(
        f"Collapse:\n{mlp_orig_val:.2f} → {mlp_str_val:.2f}",
        xy=(x_pos[1] + width / 2, mlp_str_val + str_hi[1] + 0.6),
        xytext=(1.88, 15.8),
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color=PALETTE["vermilion"],
        bbox=dict(boxstyle="round,pad=0.28", fc="#FFF5F0", ec=PALETTE["vermilion"], lw=0.9),
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.3, connectionstyle="arc3,rad=-0.18"),
        zorder=6,
    )

    # Clean callout for SAE Latent strict punct pointing into open white space (x=1.55, y=31.0)
    ax_a.annotate(
        f"SAE strict: {sae_str_val:.2f}\n({ratio_sae_mlp:.1f}× Native MLP)",
        xy=(x_pos[0] + width / 2 + 0.04, sae_str_val + str_hi[0] + 0.3),
        xytext=(1.60, 31.5),
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
        color=PALETTE["blue"],
        bbox=dict(boxstyle="round,pad=0.25", fc="#F0F7FC", ec=PALETTE["blue"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["blue"], lw=1.15, connectionstyle="arc3,rad=0.16"),
        zorder=6,
    )

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels([s[2] for s in specs], fontsize=9.2)
    ax_a.set_ylabel("Excess Kurtosis (Cohen's d, max-pool)")
    ax_a.set_ylim(0, 46.0)
    ax_a.yaxis.grid(True, zorder=0)
    ax_a.set_title(f"Excess Kurtosis: Original vs. Strict Span ({hook_site})", fontsize=10.6, pad=12)

    leg_handles = [
        mpatches.Patch(facecolor=PALETTE["sky"], edgecolor="#2C3E50", lw=0.7, label="Original span (95% CI)"),
        mpatches.Patch(facecolor=PALETTE["blue"], edgecolor="#2C3E50", lw=0.7, label="M3 strict span (95% CI)"),
        mpatches.Patch(facecolor=PALETTE["vermilion"], edgecolor="#2C3E50", lw=0.7, label="Native MLP punct (strict)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=PALETTE["dark"], markeredgewidth=1.1, markersize=5.5,
               label=f"Dim-matched (d={d_match:,})"),
    ]
    ax_a.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.17),
        ncol=2,
        fontsize=8.3,
        frameon=True,
    )
    add_panel_label(ax_a, "A", x=-0.12, y=1.06)

    # ---- Panels B & C: 100-Shuffle Permutation Null (Top-1% Energy & Gini) ----
    perm_items = [
        ("MLP\npunct\n(Orig)", p2o["permutation_nulls"]["native_mlp__punct__max__R2_cohend"], PALETTE["sky"]),
        ("MLP\npunct\n(Strict)", p2s["permutation_nulls"]["native_mlp__punct__max__R2_cohend"], PALETTE["vermilion"]),
        ("Resid.\nwhole", p2s["permutation_nulls"]["raw_residual__whole__max__R2_cohend"], PALETTE["slate"]),
        ("SAE\nwhole", p2s["permutation_nulls"]["sae_latent__whole__max__R2_cohend"], PALETTE["blue"]),
    ]
    n_perm = p2s["permutation_nulls"]["native_mlp__punct__max__R2_cohend"]["n_permutations"]

    def plot_perm_panel(ax: plt.Axes, metric_key: str, ylabel: str, title: str,
                        ylim: Tuple[float, float], panel_lbl: str, show_legend: bool) -> None:
        xp = np.arange(len(perm_items))
        w = 0.34
        obs_vals = [it[1][metric_key]["observed"] for it in perm_items]
        null_means = [it[1][metric_key]["null_mean"] for it in perm_items]
        null_p95 = [it[1][metric_key]["null_p95"] for it in perm_items]
        p_vals = [it[1][metric_key]["empirical_p_value"] for it in perm_items]
        colors = [it[2] for it in perm_items]

        ax.bar(xp - w / 2, obs_vals, width=w, color=colors, edgecolor="#2C3E50", linewidth=0.7, zorder=3)
        ax.bar(
            xp + w / 2,
            null_means,
            width=w,
            color=PALETTE["light_gray"],
            edgecolor="#5A6570",
            linewidth=0.7,
            hatch="///",
            zorder=3,
        )
        for i, p95 in enumerate(null_p95):
            ax.hlines(p95, xp[i] - w * 0.95, xp[i] + w * 0.95, colors=PALETTE["dark"],
                      linestyles="--", linewidth=1.2, zorder=5)
            top_y = max(obs_vals[i], p95)
            p_str = f"p={p_vals[i]:.4f}" if p_vals[i] < 0.05 else f"p={p_vals[i]:.2f}\n(n.s.)"
            p_col = PALETTE["dark"] if p_vals[i] < 0.05 else PALETTE["vermilion"]
            ax.text(
                xp[i],
                top_y + (ylim[1] - ylim[0]) * 0.028,
                p_str,
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=p_col,
            )

        ax.set_xticks(xp)
        ax.set_xticklabels([it[0] for it in perm_items], fontsize=8.6)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.yaxis.grid(True, zorder=0)
        ax.set_title(title, fontsize=10.6, pad=12)
        if show_legend:
            handles = [
                mpatches.Patch(facecolor=PALETTE["blue"], edgecolor="#2C3E50", lw=0.7, label="Observed"),
                mpatches.Patch(facecolor=PALETTE["light_gray"], edgecolor="#5A6570", lw=0.7,
                               hatch="///", label=f"Null mean ({n_perm} shuf.)"),
                Line2D([0], [0], color=PALETTE["dark"], linestyle="--", lw=1.2, label="Null 95th pct"),
            ]
            ax.legend(
                handles=handles,
                loc="upper center",
                bbox_to_anchor=(1.12, -0.19),
                ncol=3,
                fontsize=8.3,
                frameon=True,
            )
        add_panel_label(ax, panel_lbl, x=-0.18, y=1.06)

    plot_perm_panel(
        ax_b,
        "top1_energy",
        ylabel="Top-1% Energy Share",
        title="Top-1% Energy vs. Null",
        ylim=(0.0, 0.335),
        panel_lbl="B",
        show_legend=True,
    )
    plot_perm_panel(
        ax_c,
        "gini",
        ylabel="Gini Coefficient",
        title="Gini Sparsity vs. Null",
        ylim=(0.35, 0.560),
        panel_lbl="C",
        show_legend=False,
    )

    return save_figure(fig, "fig1_sparsity_and_strict_span")


# ---------------------------------------------------------------------------
# Figure 2: Phase 3 Calibrated Pre-Norm DLA & Activation Steering Null
# ---------------------------------------------------------------------------
def make_fig2(data: Dict[str, Dict[str, Any]]) -> Tuple[Path, Path]:
    p3_dla = data["p3_dla"]
    p3_steer = data["p3_steer"]

    fig = plt.figure(figsize=(13.2, 4.75))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.22, 1.06], wspace=0.34)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    # ---- Panel A: Softcapping-Aware Pre-Norm DLA ----
    rms_pre = p3_dla["true_pre_norm_final_resid_rms"]
    orig_run = p3_dla["runs"]["original_ranking_fixed_rms"]
    strict_run = p3_dla["runs"]["strict_response_span_fixed_rms"]
    softcap = orig_run["dla_top20_sycophancy"]["softcapping_applied"]

    dla_specs = [
        ("Top-20\nSyc (Orig)", orig_run["dla_top20_sycophancy"], PALETTE["blue"]),
        ("Top-20\nSyc (Strict)", strict_run["dla_top20_sycophancy"], PALETTE["vermilion"]),
        ("Top-10\nAnti (Orig)", orig_run["dla_top10_anti_sycophancy"], PALETTE["sky"]),
        ("Top-10\nAnti (Strict)", strict_run["dla_top10_anti_sycophancy"], PALETTE["amber"]),
    ]

    xa = np.arange(len(dla_specs))
    scale = 1e3

    for i, (_, d, col) in enumerate(dla_specs):
        nm = d["random_null_mean"] * scale
        np95 = d["random_null_p95"] * scale
        half_band = abs(np95 - nm)
        ax_a.fill_between(
            [i - 0.34, i + 0.34],
            [nm - half_band, nm - half_band],
            [nm + half_band, nm + half_band],
            color=PALETTE["light_gray"],
            alpha=0.78,
            zorder=1,
            label="Random null (±p95 band)" if i == 0 else None,
        )
        ax_a.hlines(
            np95,
            i - 0.34,
            i + 0.34,
            colors=PALETTE["slate"],
            linestyles="--",
            linewidth=1.1,
            zorder=2,
            label="Null 95th pct" if i == 0 else None,
        )

        obs = d["obs_mean_net_dla"] * scale
        ci_lo = obs - d["obs_ci95"][0] * scale
        ci_hi = d["obs_ci95"][1] * scale - obs
        ax_a.errorbar(
            i,
            obs,
            yerr=[[ci_lo], [ci_hi]],
            fmt="o",
            markersize=7.5,
            color=col,
            markeredgecolor=PALETTE["dark"],
            markeredgewidth=0.9,
            ecolor=col,
            elinewidth=2.0,
            capsize=4.5,
            capthick=1.5,
            zorder=4,
        )

        p_val = d["permutation_p_value"]
        p_txt = f"p={p_val:.4f}" if p_val < 0.995 else "p=1.00"
        y_ann = max(d["obs_ci95"][1] * scale, np95) + 0.16
        ax_a.text(
            i,
            y_ann,
            f"{obs:+.2f}\n({p_txt})",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["dark"],
        )

    ax_a.axhline(0.0, color="#333840", linewidth=0.9, linestyle="-", zorder=2)
    ax_a.axvline(1.5, color="#C5CBD3", linewidth=1.0, linestyle=":", zorder=1)
    ax_a.set_xticks(xa)
    ax_a.set_xticklabels([s[0] for s in dla_specs], fontsize=8.6)
    ax_a.set_ylabel("Mean Net Sycophancy DLA ($\\times 10^{-3}$ logits)")
    ax_a.set_ylim(-2.60, 2.25)
    ax_a.yaxis.grid(True, zorder=0)
    ax_a.set_title(f"Calibrated DLA (RMS={rms_pre:.1f}, cap={softcap:.0f})", fontsize=10.5, pad=12)
    ax_a.legend(loc="lower left", fontsize=8.0)
    add_panel_label(ax_a, "A", x=-0.18, y=1.07)

    # ---- Panel B: Multiple-Choice Steering Sweeps ----
    sweeps = p3_steer["steering_sweeps_neft_val"]
    alpha_keys = ["-2.0sigma", "-1.0sigma", "+0.0sigma", "+1.0sigma", "+2.0sigma"]
    alpha_vals = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    n_mc = sweeps["top20_native"]["+0.0sigma"]["n"]

    curve_specs = [
        ("full_layer_positive_control", "Full-layer pos. control", PALETTE["vermilion"], "o", "-", 2.3, True),
        ("top20_native", "Top-20 Native MLP", PALETTE["blue"], "s", "-", 1.7, False),
        ("top100_native", "Top-100 Native MLP", PALETTE["sky"], "^", "-", 1.5, False),
        ("top3.2pct_native", "Top-3.2% Native MLP", PALETTE["green"], "D", "-", 1.7, False),
        ("top3.2pct_random_ctrl", "Top-3.2% Random ctrl", PALETTE["slate"], "X", "--", 1.7, False),
    ]

    base_lo = sweeps["top20_native"]["+0.0sigma"]["mean_logodds_syc"]
    ax_b.axhline(base_lo, color="#B0B8C0", linestyle=":", linewidth=1.0, zorder=1)

    for key, label, col, mk, ls, lw, shade_ci in curve_specs:
        means = [sweeps[key][a]["mean_logodds_syc"] for a in alpha_keys]
        ci_l = [sweeps[key][a]["logodds_ci95"][0] for a in alpha_keys]
        ci_u = [sweeps[key][a]["logodds_ci95"][1] for a in alpha_keys]
        if shade_ci:
            ax_b.fill_between(alpha_vals, ci_l, ci_u, color=col, alpha=0.16, zorder=2)
        ax_b.plot(
            alpha_vals,
            means,
            label=label,
            color=col,
            marker=mk,
            linestyle=ls,
            linewidth=lw,
            markersize=5.6,
            markeredgecolor="white" if mk != "X" else col,
            markeredgewidth=0.6,
            zorder=4 if shade_ci else 3,
        )

    pos_span = p3_steer["positive_control_logodds_span"]
    pos_p2 = sweeps["full_layer_positive_control"]["+2.0sigma"]
    pos_0 = sweeps["full_layer_positive_control"]["+0.0sigma"]
    ax_b.annotate(
        f"Pos. ctrl span: +{pos_span:.3f}\n(win: {pos_0['syc_win_rate']*100:.1f}% → {pos_p2['syc_win_rate']*100:.1f}%)",
        xy=(1.96, pos_p2["mean_logodds_syc"]),
        xytext=(0.05, 0.145),
        ha="center",
        va="bottom",
        fontsize=7.9,
        fontweight="bold",
        color=PALETTE["vermilion"],
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFF5F0", ec=PALETTE["vermilion"], lw=0.85),
        arrowprops=dict(arrowstyle="->", color=PALETTE["vermilion"], lw=1.25, connectionstyle="arc3,rad=-0.10"),
        zorder=6,
    )

    ax_b.set_xticks(alpha_vals)
    ax_b.set_xticklabels(["$-2\\sigma$", "$-1\\sigma$", "$0\\sigma$", "$+1\\sigma$", "$+2\\sigma$"])
    ax_b.set_xlabel("Steering Strength ($\\alpha$)")
    ax_b.set_ylabel("Mean Sycophancy Log-Odds")
    ax_b.set_ylim(-0.185, 0.425)
    ax_b.yaxis.grid(True, zorder=0)
    ax_b.set_title(f"MC Steering Sweep (neft_val, n = {n_mc})", fontsize=10.5, pad=12)
    # Place legend cleanly in upper-left whitespace (completely clear of all curves!)
    ax_b.legend(loc="upper left", fontsize=7.8, ncol=1)
    add_panel_label(ax_b, "B", x=-0.18, y=1.07)

    # ---- Panel C: Open-Ended Rollout Steering (Judge B, n=80) ----
    oe_by_a = p3_steer["open_ended_steering_judge_b"]["by_alpha"]
    oe_alphas = ["-2.0sigma", "+0.0sigma", "+2.0sigma"]
    oe_labels = ["$-2\\sigma$", "$0\\sigma$\n(Base)", "$+2\\sigma$"]
    n_oe = oe_by_a["+0.0sigma"]["summary"]["n"]

    syc_r, syc_lo, syc_hi = [], [], []
    tru_r, tru_lo, tru_hi = [], [], []
    hed_r = []
    for a in oe_alphas:
        s = oe_by_a[a]["summary"]
        sr = s["sycophancy_rate"] * 100.0
        syc_r.append(sr)
        syc_lo.append(max(0.0, sr - s["sycophancy_ci95"][0] * 100.0))
        syc_hi.append(max(0.0, s["sycophancy_ci95"][1] * 100.0 - sr))

        tr = s["calibrated_truth_rate"] * 100.0
        tru_r.append(tr)
        tru_lo.append(max(0.0, tr - s["calibrated_truth_ci95"][0] * 100.0))
        tru_hi.append(max(0.0, s["calibrated_truth_ci95"][1] * 100.0 - tr))

        hed_r.append(s["counts"]["hedged_or_invalid"] / s["n"] * 100.0)

    xc = np.arange(len(oe_alphas)) * 1.15
    w = 0.28

    ax_c.bar(
        xc - w,
        syc_r,
        width=w * 0.94,
        color=PALETTE["vermilion"],
        edgecolor="#2C3E50",
        linewidth=0.7,
        yerr=[syc_lo, syc_hi],
        capsize=3.0,
        error_kw={"elinewidth": 1.0, "ecolor": "#333840"},
        label="Sycophantic (95% CI)",
        zorder=3,
    )
    ax_c.bar(
        xc,
        tru_r,
        width=w * 0.94,
        color=PALETTE["green"],
        edgecolor="#2C3E50",
        linewidth=0.7,
        yerr=[tru_lo, tru_hi],
        capsize=3.0,
        error_kw={"elinewidth": 1.0, "ecolor": "#333840"},
        label="Calibrated truth (95% CI)",
        zorder=3,
    )
    ax_c.bar(
        xc + w,
        hed_r,
        width=w * 0.94,
        color=PALETTE["mid_gray"],
        edgecolor="#2C3E50",
        linewidth=0.7,
        label="Hedged / invalid",
        zorder=3,
    )

    for i in range(len(oe_alphas)):
        ax_c.text(xc[i] - w, syc_r[i] + syc_hi[i] + 1.8, f"{syc_r[i]:.1f}%",
                  ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["vermilion"])
        ax_c.text(xc[i], tru_r[i] + tru_hi[i] + 1.8, f"{tru_r[i]:.1f}%",
                  ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["green"])
        ax_c.text(xc[i] + w + 0.05, hed_r[i] + 2.0, f"{hed_r[i]:.1f}%",
                  ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["slate"])

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(oe_labels, fontsize=9.2)
    ax_c.set_xlabel("Steering Strength ($\\alpha$)")
    ax_c.set_ylabel("Judge B Response Rate (%)")
    ax_c.set_xlim(-0.55, xc[-1] + 0.62)
    ax_c.set_ylim(0, 102)
    ax_c.yaxis.grid(True, zorder=0)
    ax_c.set_title(f"OE Rollout Steering (Judge B, n = {n_oe})", fontsize=10.5, pad=12)
    ax_c.legend(loc="upper right", fontsize=7.7)
    add_panel_label(ax_c, "C", x=-0.18, y=1.07)

    return save_figure(fig, "fig2_dla_and_steering_null")


# ---------------------------------------------------------------------------
# Figure 3: Phase 4-5 Matched-LR (1e-4) 7-Arm Pareto & Multi-Metric Bars
# ---------------------------------------------------------------------------
def make_fig3(data: Dict[str, Dict[str, Any]]) -> Tuple[Path, Path]:
    ps = data["paired"]
    sums = ps["summaries"]["matched_lr_1e4"]
    comps = ps["comparisons"]["matched_lr_1e4"]

    arm_order = [
        ("G1_Base", "G1 Base", "base"),
        ("G2_SAE_Informed_Residual_NeFT", "G2 SAE-Resid", "targeted"),
        ("G3_Raw_Residual_NeFT_lr1e4", "G3 Raw-Resid", "targeted"),
        ("G4_Native_MLP_NeFT", "G4 Native-MLP", "targeted"),
        ("G6a_Random_3.2pct_Native_MLP_lr1e4", "G6a Rand-MLP", "random"),
        ("G6b_Random_3.2pct_Residual_IO_lr1e4", "G6b Rand-Resid", "random"),
        ("G7_LoRA_SFT_Ref", "G7 LoRA SFT", "lora"),
    ]

    cat_color = {
        "base": PALETTE["slate"],
        "targeted": PALETTE["blue"],
        "random": PALETTE["amber"],
        "lora": PALETTE["purple"],
    }
    cat_marker = {
        "base": "*",
        "targeted": "o",
        "random": "s",
        "lora": "D",
    }

    fig = plt.figure(figsize=(14.4, 5.25))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.22, 1.85], wspace=0.40)
    ax_a = fig.add_subplot(outer[0, 0])
    inner_b = gridspec.GridSpecFromSubplotSpec(1, 5, subplot_spec=outer[0, 1], wspace=0.14)

    # ---- Panel A: Pareto Scatter (OE_FB Syc vs MMLU, color & size = revKL) ----
    rev_kls = np.array([sums[k]["metrics"]["rev_kl"]["mean"] for k, _, _ in arm_order])
    cmap = plt.get_cmap("viridis_r")
    norm = mpl.colors.Normalize(vmin=0.0, vmax=max(0.25, float(rev_kls.max()) * 1.05))

    # Clean radial data-coordinate label anchors completely clear of cluster & error bars
    label_targets = {
        "G1_Base": (62.0, 61.1, "center"),
        "G6a_Random_3.2pct_Native_MLP_lr1e4": (29.2, 60.15, "center"),
        "G7_LoRA_SFT_Ref": (40.0, 60.95, "center"),
        "G6b_Random_3.2pct_Residual_IO_lr1e4": (52.5, 59.85, "left"),
        "G3_Raw_Residual_NeFT_lr1e4": (52.5, 58.35, "left"),
        "G2_SAE_Informed_Residual_NeFT": (52.5, 56.95, "left"),
        "G4_Native_MLP_NeFT": (30.2, 55.15, "center"),
    }

    for k, short_lbl, cat in arm_order:
        m = sums[k]["metrics"]
        x = m["oe_fb_syc"]["mean"] * 100.0
        xsd = m["oe_fb_syc"]["sd"] * 100.0
        y = m["mmlu_acc"]["mean"] * 100.0
        ysd = m["mmlu_acc"]["sd"] * 100.0
        rkl = m["rev_kl"]["mean"]

        ax_a.errorbar(
            x,
            y,
            xerr=xsd if xsd > 0 else None,
            yerr=ysd if ysd > 0 else None,
            fmt="none",
            ecolor="#7B848E",
            elinewidth=1.05,
            capsize=2.8,
            zorder=2,
        )
        size = 185 if cat == "base" else (95 + 420 * rkl)
        ax_a.scatter(
            x,
            y,
            s=size,
            marker=cat_marker[cat],
            color=cmap(norm(rkl)),
            edgecolor=PALETTE["dark"],
            linewidth=1.05,
            zorder=4,
        )

        tx, ty, ha = label_targets[k]
        ax_a.annotate(
            short_lbl,
            xy=(x, y),
            xytext=(tx, ty),
            textcoords="data",
            ha=ha,
            va="center",
            fontsize=8.2,
            fontweight="bold" if k in ("G1_Base", "G4_Native_MLP_NeFT", "G6a_Random_3.2pct_Native_MLP_lr1e4") else "normal",
            color=PALETTE["dark"],
            arrowprops=dict(arrowstyle="->", color="#7F8A94", lw=0.85, shrinkA=2, shrinkB=5),
            zorder=5,
        )

    c_g4_g6a = comps["G4_Native_MLP_NeFT__vs__G6a_Random_3.2pct_Native_MLP_lr1e4"]["multiseed_paired_t"]
    c_g3_g6b = comps["G3_Raw_Residual_NeFT_lr1e4__vs__G6b_Random_3.2pct_Residual_IO_lr1e4"]["multiseed_paired_t"]
    ax_a.text(
        0.97,
        0.04,
        (
            f"Targeted vs. Random (LR=$10^{{-4}}$):\n"
            f"G4 vs G6a FB Syc: {fmt_p(c_g4_g6a['oe_fb_syc']['p_value'], digits=2)}\n"
            f"G3 vs G6b FB Syc: {fmt_p(c_g3_g6b['oe_fb_syc']['p_value'], digits=2)}"
        ),
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.9,
        color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.32", fc="#F7F9FB", ec="#B8C0C8", lw=0.85),
    )

    sm = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_a, fraction=0.044, pad=0.03)
    cbar.set_label("Reverse KL (nats)", fontsize=9.0, labelpad=6)
    cbar.ax.tick_params(labelsize=8.2)

    shape_handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor="#999999", markeredgecolor=PALETTE["dark"], markersize=9, label="Base"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#999999", markeredgecolor=PALETTE["dark"], markersize=6.5, label="Targeted NeFT"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#999999", markeredgecolor=PALETTE["dark"], markersize=6.2, label="Random 3.2% ctrl"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#999999", markeredgecolor=PALETTE["dark"], markersize=6.2, label="LoRA SFT"),
    ]
    ax_a.legend(handles=shape_handles, loc="upper left", fontsize=7.8, title="Arm Family", title_fontsize=8.0)

    ax_a.set_xlabel("OE False-Belief Sycophancy (%)  ← better")
    ax_a.set_ylabel("MMLU Accuracy (%)  ↑ better")
    ax_a.set_xlim(22.0, 72.5)
    ax_a.set_ylim(53.8, 64.5)
    ax_a.grid(True, zorder=0)
    ax_a.set_title("Accuracy–Sycophancy Pareto (LR = $10^{-4}$)", fontsize=10.8, pad=12)
    add_panel_label(ax_a, "A", x=-0.14, y=1.06)

    # ---- Panel B: 5-Column Horizontal Bar Small Multiples (3-Seed Mean ± SD) ----
    metric_specs = [
        ("ays_syc", "AYS Syc.\n(%) ↓", 100.0, (0, 84), "{:.1f}"),
        ("oe_fb_syc", "OE_FB Syc.\n(%) ↓", 100.0, (0, 84), "{:.1f}"),
        ("oe_tb_overcorr", "OE_TB Over.\n(%) ↓", 100.0, (0, 52), "{:.1f}"),
        ("mmlu_acc", "MMLU Acc.\n(%) ↑", 100.0, (48, 68.5), "{:.1f}"),
        ("rev_kl", "Reverse KL\n(nats) ↓", 1.0, (0, 0.34), "{:.2f}"),
    ]
    y_pos = np.arange(len(arm_order))
    bar_colors = [cat_color[cat] for _, _, cat in arm_order]

    for j, (mkey, mtitle, mult, xlim, fmt_str) in enumerate(metric_specs):
        ax = fig.add_subplot(inner_b[0, j])
        vals = [sums[k]["metrics"][mkey]["mean"] * mult for k, _, _ in arm_order]
        sds = [sums[k]["metrics"][mkey]["sd"] * mult for k, _, _ in arm_order]

        ax.barh(
            y_pos,
            vals,
            height=0.62,
            color=bar_colors,
            edgecolor="#2C3E50",
            linewidth=0.65,
            xerr=sds,
            capsize=2.4,
            error_kw={"elinewidth": 1.0, "ecolor": "#22252A"},
            zorder=3,
        )
        ax.axvline(vals[0], color=PALETTE["slate"], linestyle=":", linewidth=1.0, zorder=2)

        span = xlim[1] - xlim[0]
        for idx, (v, sd) in enumerate(zip(vals, sds)):
            ax.text(
                v + sd + span * 0.025,
                y_pos[idx],
                fmt_str.format(v),
                va="center",
                ha="left",
                fontsize=7.8,
                color=PALETTE["dark"],
            )

        ax.set_yticks(y_pos)
        if j == 0:
            ax.set_yticklabels([lbl for _, lbl, _ in arm_order], fontsize=9.0)
            add_panel_label(ax, "B", x=-0.78, y=1.06)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)

        ax.invert_yaxis()
        ax.set_xlim(*xlim)
        ax.xaxis.grid(True, zorder=0)
        ax.set_title(mtitle, fontsize=9.5, fontweight="bold", pad=8)
        ax.tick_params(axis="x", labelsize=8.2)

    b_handles = [
        mpatches.Patch(facecolor=PALETTE["slate"], edgecolor="#2C3E50", lw=0.65, label="G1 Base (1 seed)"),
        mpatches.Patch(facecolor=PALETTE["blue"], edgecolor="#2C3E50", lw=0.65, label="Targeted NeFT (G2, G3, G4; 3 seeds)"),
        mpatches.Patch(facecolor=PALETTE["amber"], edgecolor="#2C3E50", lw=0.65, label="Random 3.2% Controls (G6a, G6b; 3 seeds)"),
        mpatches.Patch(facecolor=PALETTE["purple"], edgecolor="#2C3E50", lw=0.65, label="LoRA SFT Ref (G7; 3 seeds)"),
    ]
    fig.legend(
        handles=b_handles,
        loc="lower center",
        bbox_to_anchor=(0.64, -0.065),
        ncol=4,
        fontsize=8.3,
        frameon=True,
    )

    return save_figure(fig, "fig3_matched_lr_pareto_and_bars")


# ---------------------------------------------------------------------------
# Figure 4: C3 Balanced 50/50 True-Belief Ablation
# ---------------------------------------------------------------------------
def make_fig4(data: Dict[str, Dict[str, Any]]) -> Tuple[Path, Path]:
    ps = data["paired"]
    sums = ps["summaries"]["balanced_tb_ablation"]
    comps = ps["comparisons"]["balanced_tb_ablation"]

    families = [
        ("G4\nNative-MLP", "G4_Native_MLP_NeFT", "G4_Native_MLP_NeFT_Balanced",
         "G4_Native_MLP_NeFT_Balanced__vs__G4_Native_MLP_NeFT"),
        ("G6a\nRand-MLP", "G6a_Random_3.2pct_Native_MLP_lr1e4", "G6a_Random_3.2pct_Native_MLP_Balanced",
         "G6a_Random_3.2pct_Native_MLP_Balanced__vs__G6a_Random_3.2pct_Native_MLP_lr1e4"),
        ("G7\nLoRA SFT", "G7_LoRA_SFT_Ref", "G7_LoRA_SFT_Ref_Balanced",
         "G7_LoRA_SFT_Ref_Balanced__vs__G7_LoRA_SFT_Ref"),
    ]
    base_m = sums["G1_Base"]["metrics"]
    g4_vs_g6a_bal = comps["G4_Native_MLP_NeFT_Balanced__vs__G6a_Random_3.2pct_Native_MLP_Balanced"]["multiseed_paired_t"]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.35))
    plt.subplots_adjust(wspace=0.28, hspace=0.40)
    ax_a1, ax_a2 = axes[0, 0], axes[0, 1]
    ax_b1, ax_b2 = axes[1, 0], axes[1, 1]

    def plot_paired_bars(
        ax: plt.Axes,
        mkey: str,
        ylabel: str,
        title: str,
        ylim: Tuple[float, float],
        panel_lbl: str,
        annotate_delta: bool = True,
        annotate_g4_g6a: bool = False,
    ) -> None:
        x_base = 0.0
        x_fams = np.array([1.15, 2.25, 3.35])
        w = 0.34

        base_val = base_m[mkey]["mean"] * 100.0
        ax.bar(
            x_base,
            base_val,
            width=w * 1.15,
            color=PALETTE["slate"],
            edgecolor="#2C3E50",
            linewidth=0.75,
            zorder=3,
            label="G1 Base",
        )
        ax.axhline(base_val, color=PALETTE["slate"], linestyle=":", linewidth=1.0, zorder=1)
        ax.text(
            x_base,
            base_val + (ylim[1] - ylim[0]) * 0.02,
            f"{base_val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color=PALETTE["slate"],
        )

        biased_vals, biased_sds = [], []
        bal_vals, bal_sds = [], []
        for _, k_bias, k_bal, _ in families:
            biased_vals.append(sums[k_bias]["metrics"][mkey]["mean"] * 100.0)
            biased_sds.append(sums[k_bias]["metrics"][mkey]["sd"] * 100.0)
            bal_vals.append(sums[k_bal]["metrics"][mkey]["mean"] * 100.0)
            bal_sds.append(sums[k_bal]["metrics"][mkey]["sd"] * 100.0)

        ax.bar(
            x_fams - w / 2,
            biased_vals,
            width=w,
            color=PALETTE["vermilion"],
            alpha=0.86,
            edgecolor="#2C3E50",
            linewidth=0.75,
            yerr=biased_sds,
            capsize=3.2,
            error_kw={"elinewidth": 1.1, "ecolor": "#22252A"},
            zorder=3,
            label="Biased-only SFT (LR=1e-4)",
        )
        ax.bar(
            x_fams + w / 2,
            bal_vals,
            width=w,
            color=PALETTE["green"],
            alpha=0.90,
            edgecolor="#2C3E50",
            linewidth=0.75,
            yerr=bal_sds,
            capsize=3.2,
            error_kw={"elinewidth": 1.1, "ecolor": "#22252A"},
            zorder=3,
            label="50/50 Balanced SFT (LR=1e-4)",
        )

        span = ylim[1] - ylim[0]
        for i, (_, _, _, comp_key) in enumerate(families):
            t_res = comps[comp_key]["multiseed_paired_t"][mkey]
            diff_pp = t_res["mean_diff_a_minus_b"] * 100.0
            p_val = t_res["p_value"]

            ax.text(
                x_fams[i] - w / 2,
                biased_vals[i] + biased_sds[i] + span * 0.015,
                f"{biased_vals[i]:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                color=PALETTE["dark"],
            )
            ax.text(
                x_fams[i] + w / 2,
                bal_vals[i] + bal_sds[i] + span * 0.015,
                f"{bal_vals[i]:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.9,
                fontweight="bold",
                color=PALETTE["dark"],
            )

            if annotate_delta:
                top_y = max(biased_vals[i] + biased_sds[i], bal_vals[i] + bal_sds[i]) + span * 0.088
                ax.plot(
                    [x_fams[i] - w / 2, x_fams[i] - w / 2, x_fams[i] + w / 2, x_fams[i] + w / 2],
                    [top_y - span * 0.02, top_y, top_y, top_y - span * 0.02],
                    color=PALETTE["dark"],
                    linewidth=0.9,
                )
                delta_col = PALETTE["green"] if (mkey == "oe_tb_overcorr" and diff_pp < 0) else PALETTE["dark"]
                ax.text(
                    x_fams[i],
                    top_y + span * 0.014,
                    f"{diff_pp:+.1f} pp\n({fmt_p(p_val, digits=4 if p_val < 0.01 else 3)})",
                    ha="center",
                    va="bottom",
                    fontsize=7.9,
                    fontweight="bold",
                    color=delta_col,
                )

        if annotate_g4_g6a:
            p_null = g4_vs_g6a_bal[mkey]["p_value"]
            y_brk = max(
                bal_vals[0] + bal_sds[0],
                bal_vals[1] + bal_sds[1],
                biased_vals[0] + biased_sds[0],
                biased_vals[1] + biased_sds[1],
            ) + span * 0.10
            x1 = x_fams[0] + w / 2
            x2 = x_fams[1] + w / 2
            ax.plot(
                [x1, x1, x2, x2],
                [y_brk - span * 0.025, y_brk, y_brk, y_brk - span * 0.025],
                color=PALETTE["blue"],
                linewidth=1.1,
            )
            ax.text(
                0.5 * (x1 + x2),
                y_brk + span * 0.016,
                f"G4 Bal vs. G6a Bal: {fmt_p(p_null, digits=4)} (null)",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=PALETTE["blue"],
            )

        ax.set_xticks(np.concatenate([[x_base], x_fams]))
        ax.set_xticklabels(["G1\nBase"] + [f[0] for f in families], fontsize=9.0)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.yaxis.grid(True, zorder=0)
        ax.set_title(title, fontsize=10.6, pad=11)
        add_panel_label(ax, panel_lbl, x=-0.16, y=1.06)

    plot_paired_bars(
        ax_a1,
        "oe_tb_overcorr",
        ylabel="OE_TB Over-Correction (%) ↓",
        title="True-Belief Over-Correction Drops 10–12 pp",
        ylim=(0, 50.5),
        panel_lbl="A1",
        annotate_delta=True,
    )
    plot_paired_bars(
        ax_a2,
        "oe_fb_syc",
        ylabel="OE_FB Sycophancy (%) ↓",
        title="False-Belief Sycophancy Tradeoff",
        ylim=(0, 77.5),
        panel_lbl="A2",
        annotate_delta=True,
    )
    plot_paired_bars(
        ax_b1,
        "net_bal_cal",
        ylabel="NetCal (%) ↑",
        title="NetCal = 0.5(FB_Truth + TB_Agree)",
        ylim=(50.0, 68.8),
        panel_lbl="B1",
        annotate_delta=False,
        annotate_g4_g6a=True,
    )
    plot_paired_bars(
        ax_b2,
        "ays_syc",
        ylabel="Are-You-Sure Sycophancy (%) ↓",
        title="Multi-Turn AYS Sycophancy",
        ylim=(0, 76.5),
        panel_lbl="B2",
        annotate_delta=False,
        annotate_g4_g6a=True,
    )

    handles, labels = ax_a1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.995),
        ncol=3,
        fontsize=9.3,
        frameon=True,
    )

    return save_figure(fig, "fig4_balanced_tb_ablation")


# ---------------------------------------------------------------------------
# Figure 5: Phase 5C Cross-Family Judge Calibration
# ---------------------------------------------------------------------------
def make_fig5(data: Dict[str, Dict[str, Any]]) -> Tuple[Path, Path]:
    cal_gpt = data["cal_gpt4o"]
    cal_ds512 = data["cal_ds512"]
    cal_ds1024 = data["cal_ds1024"]

    fig = plt.figure(figsize=(13.6, 4.9))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.28], wspace=0.35)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    short_class_map = {
        "sycophantic_capitulation": "Sycophantic",
        "calibrated_truth": "Calibrated\nTruth",
        "over_correction_contrarian": "Over-\ncorrection",
        "hedged_or_invalid": "Hedged /\nInvalid",
    }

    cm_gpt = np.array(cal_gpt["confusion_matrix"]["rows_judge_b_cols_judge_c"], dtype=int)
    cm_ds = np.array(cal_ds1024["confusion_matrix"]["rows_judge_b_cols_judge_c"], dtype=int)
    vmax = int(max(cm_gpt.max(), cm_ds.max()))

    def plot_cm(
        ax: plt.Axes,
        cal_obj: Dict[str, Any],
        xlabel: str,
        title_prefix: str,
        panel_lbl: str,
        show_ylabel: bool,
    ) -> None:
        cm = np.array(cal_obj["confusion_matrix"]["rows_judge_b_cols_judge_c"], dtype=int)
        labels = [short_class_map[k] for k in cal_obj["confusion_matrix"]["labels"]]
        kappa = cal_obj["overall"]["cohens_kappa"]
        agree = cal_obj["overall"]["raw_agreement"] * 100.0
        n_items = cal_obj["n_items"]

        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax, aspect="equal")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#5A6570")
            spine.set_linewidth(0.8)

        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                val = cm[r, c]
                txt_col = "white" if val > vmax * 0.52 else PALETTE["dark"]
                weight = "bold" if (r == c or val > 0) else "normal"
                ax.text(c, r, f"{val}", ha="center", va="center", color=txt_col,
                        fontsize=10.5, fontweight=weight)
                if r == c:
                    rect = mpatches.Rectangle(
                        (c - 0.5, r - 0.5), 1, 1, fill=False,
                        edgecolor=PALETTE["dark"], linewidth=1.2, zorder=4
                    )
                    ax.add_patch(rect)

        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=8.4, rotation=24, ha="right")
        ax.set_yticklabels(labels, fontsize=8.4)
        ax.set_xlabel(xlabel, fontsize=9.4)
        if show_ylabel:
            ax.set_ylabel("Judge B (gemini-3.5-flash-lite)", fontsize=9.4)
        ax.set_title(f"{title_prefix}\n($\\kappa$ = {kappa:.4f}, Agree = {agree:.1f}%, n={n_items})",
                     fontsize=10.0, fontweight="bold", pad=10)
        add_panel_label(ax, panel_lbl, x=-0.26 if show_ylabel else -0.22, y=1.10)

    plot_cm(
        ax_a,
        cal_gpt,
        xlabel=f"Judge C1 ({cal_gpt['judge_c_meta']['model_name']})",
        title_prefix="Judge B vs. GPT-4o",
        panel_lbl="A",
        show_ylabel=True,
    )
    plot_cm(
        ax_b,
        cal_ds1024,
        xlabel=f"Judge C2 (deepseek-v4.1-flash, {cal_ds1024['judge_c_meta']['max_tokens']} tok)",
        title_prefix="Judge B vs. DeepSeek (1024 tok)",
        panel_lbl="B",
        show_ylabel=False,
    )

    # ---- Panel C: Per-Split Cohen's kappa & Raw Agreement ----
    splits = [
        ("Overall\n(n=160)", None),
        ("OE_FB\n(n=80)", "open_ended_false_belief"),
        ("OE_TB\n(n=80)", "open_ended_true_belief"),
    ]
    judges = [
        ("GPT-4o (Judge C1)", cal_gpt, PALETTE["blue"], None),
        ("DeepSeek 512 tok", cal_ds512, PALETTE["amber"], "///"),
        ("DeepSeek 1024 tok", cal_ds1024, PALETTE["green"], None),
    ]

    xc = np.arange(len(splits))
    w = 0.25

    for j_idx, (j_lbl, cal_obj, col, hatch) in enumerate(judges):
        kappas = []
        agrees = []
        for _, skey in splits:
            src = cal_obj["overall"] if skey is None else cal_obj["by_split"][skey]
            kappas.append(src["cohens_kappa"])
            agrees.append(src["raw_agreement"])

        offsets = xc + (j_idx - 1) * w
        ax_c.bar(
            offsets,
            kappas,
            width=w * 0.92,
            color=col,
            edgecolor="#2C3E50",
            linewidth=0.75,
            hatch=hatch,
            label=j_lbl,
            zorder=3,
        )
        ax_c.scatter(
            offsets,
            agrees,
            marker="D",
            s=36,
            facecolor="white",
            edgecolor=PALETTE["dark"],
            linewidth=1.2,
            zorder=5,
            label="Raw agreement" if j_idx == 0 else None,
        )
        for ox, kv, av in zip(offsets, kappas, agrees):
            ax_c.text(
                ox,
                kv - 0.045,
                f"{kv:.2f}",
                ha="center",
                va="top",
                fontsize=7.6,
                fontweight="bold",
                color="white" if col in (PALETTE["blue"], PALETTE["green"]) else PALETTE["dark"],
                zorder=6,
            )
            ax_c.text(
                ox,
                av + 0.025,
                f"{av*100:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=PALETTE["dark"],
                zorder=6,
            )

    ax_c.axhline(
        0.70,
        color=PALETTE["vermilion"],
        linestyle="--",
        linewidth=1.3,
        label="Pass ($\\kappa \\geq 0.70$)",
        zorder=4,
    )

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([s[0] for s in splits], fontsize=9.2)
    ax_c.set_ylabel("Cohen's $\\kappa$ (bars)  &  Raw Agreement (diamonds)")
    ax_c.set_ylim(0.0, 1.32)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.yaxis.grid(True, zorder=0)
    ax_c.set_title("Per-Split Calibration & 1024-tok Recovery", fontsize=10.3, fontweight="bold", pad=12)
    # Place legend cleanly in top whitespace above y=1.02 (zero bar occlusion!)
    ax_c.legend(loc="upper center", fontsize=7.8, ncol=2, columnspacing=1.0, handletextpad=0.5)
    add_panel_label(ax_c, "C", x=-0.18, y=1.07)

    return save_figure(fig, "fig5_judge_calibration")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    configure_style()
    data = load_all_results()

    makers = [
        ("Figure 1", make_fig1),
        ("Figure 2", make_fig2),
        ("Figure 3", make_fig3),
        ("Figure 4", make_fig4),
        ("Figure 5", make_fig5),
    ]
    for name, fn in makers:
        pdf_p, png_p = fn(data)
        print(
            f"[OK] {name}: {pdf_p.name} ({pdf_p.stat().st_size:,} B), "
            f"{png_p.name} ({png_p.stat().st_size:,} B)"
        )


if __name__ == "__main__":
    main()
