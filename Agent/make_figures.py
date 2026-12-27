"""Generate publication-grade 300-DPI Matplotlib experimental figures from recorded results."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#4A5568",
        "axes.linewidth": 0.9,
        "xtick.color": "#2D3748",
        "ytick.color": "#2D3748",
        "text.color": "#1A202C",
    }
)


def render_experiment_figures() -> None:
    """Render publication-grade 300-DPI Matplotlib plots from runs.csv & analysis.json."""
    rows = list(csv.DictReader((ROOT / "results" / "runs.csv").open(encoding="utf-8")))
    stats = json.loads((ROOT / "results" / "analysis.json").read_text(encoding="utf-8"))

    c_rule = "#2B6CB0"  # Deep slate blue
    c_llm = "#805AD5"   # Rich purple
    c_fb = "#D69E2E"    # Amber highlight for fallback seeds

    models = [
        ("schelling", "Schelling Segregation", "Final Happy-Agent Ratio"),
        ("wolf_sheep", "Wolf–Sheep Predation", "Post-Tick Sheep Population"),
        ("bounded_confidence", "Bounded-Confidence Opinion", "Final Opinion Variance"),
    ]

    # Figure 2: 3-panel Primary Outcome Distributions (Boxplot + Seed Points + Means)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), dpi=300)
    rng = np.random.default_rng(42)
    for ax, (key, title, ylabel) in zip(axes, models):
        c_vals = np.array([float(r["outcome"]) for r in rows if r["problem"] == key and r["variant"] == "control"])
        l_vals = np.array([float(r["outcome"]) for r in rows if r["problem"] == key and r["variant"] == "candidate"])
        s = stats[key]

        bp = ax.boxplot(
            [c_vals, l_vals],
            positions=[1, 2],
            widths=0.42,
            patch_artist=True,
            showfliers=False,
            medianprops=dict(color="#1A202C", linewidth=1.6),
            whiskerprops=dict(color="#4A5568", linewidth=1.1),
            capprops=dict(color="#4A5568", linewidth=1.1),
        )
        bp["boxes"][0].set(facecolor="#BEE3F8", edgecolor=c_rule, linewidth=1.3, alpha=0.85)
        bp["boxes"][1].set(facecolor="#E9D8FD", edgecolor=c_llm, linewidth=1.3, alpha=0.85)

        j1 = rng.uniform(-0.10, 0.10, size=len(c_vals))
        j2 = rng.uniform(-0.10, 0.10, size=len(l_vals))
        ax.scatter(1 + j1, c_vals, color=c_rule, s=22, alpha=0.65, edgecolors="white", linewidths=0.4, zorder=3)
        ax.scatter(2 + j2, l_vals, color=c_llm, s=22, alpha=0.65, edgecolors="white", linewidths=0.4, zorder=3)

        # Mean diamonds
        ax.scatter([1, 2], [s["control_mean"], s["candidate_mean"]], marker="D", s=46, color=["#1A365D", "#44337A"], zorder=5, label="Mean")

        fmt = ".3f" if key != "wolf_sheep" else ".2f"
        ymax = max(c_vals.max(), l_vals.max())
        ymin = min(c_vals.min(), l_vals.min())
        span = ymax - ymin if ymax > ymin else 1.0
        ax.set_ylim(ymin - 0.12 * span, ymax + 0.28 * span)

        ax.text(1, ymax + 0.08 * span, f"μ = {s['control_mean']:{fmt}}", ha="center", fontsize=8.5, fontweight="bold", color="#1A365D")
        ax.text(2, ymax + 0.08 * span, f"μ = {s['candidate_mean']:{fmt}}", ha="center", fontsize=8.5, fontweight="bold", color="#44337A")
        p_txt = f"Wilcoxon p = {s['wilcoxon_pvalue']:.1e}" if "wilcoxon_pvalue" in s else ""
        ax.text(1.5, ymax + 0.19 * span, f"Δ = {s['paired_difference_candidate_minus_control']:+{fmt}}  ({p_txt})", ha="center", fontsize=7.8, color="#2D3748", bbox=dict(boxstyle="round,pad=0.25", facecolor="#F7FAFC", edgecolor="#CBD5E0", lw=0.7))

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Rule Control", "LLM Candidate"], fontsize=8.8, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=8, color="#18324A")
        ax.grid(axis="y", linestyle="--", alpha=0.4, color="#A0AEC0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle("Primary Outcome Distributions Across 30 Paired Random Seeds (llama3.2:1b vs. Rule Baseline)", fontsize=11.2, fontweight="bold", color="#18324A", y=1.02)
    plt.tight_layout()
    fig.savefig(OUT / "primary_outcomes.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 3: 3-panel Paired Seed-by-Seed Trajectories (RQ2 Seed Stability)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.2), dpi=300, sharex=True)
    seeds = np.arange(1, 31)
    for ax, (key, title, ylabel) in zip(axes, models):
        c_rows = sorted([r for r in rows if r["problem"] == key and r["variant"] == "control"], key=lambda r: int(r["seed"]))
        l_rows = sorted([r for r in rows if r["problem"] == key and r["variant"] == "candidate"], key=lambda r: int(r["seed"]))
        cv = np.array([float(r["outcome"]) for r in c_rows])
        lv = np.array([float(r["outcome"]) for r in l_rows])
        inv = np.array([int(r["invalid"]) for r in l_rows])

        ax.plot(seeds, cv, marker="o", markersize=4.5, lw=1.6, color=c_rule, label="Rule control")
        ax.plot(seeds, lv, marker="s", markersize=4.5, lw=1.6, color=c_llm, label="LLM candidate (llama3.2:1b)")
        ax.fill_between(seeds, cv, lv, color="#CBD5E0", alpha=0.25)

        if np.any(inv > 0):
            fb_mask = inv > 0
            ax.scatter(
                seeds[fb_mask],
                lv[fb_mask],
                marker="D",
                s=52,
                color=c_fb,
                edgecolors="#744210",
                linewidths=0.9,
                zorder=6,
                label="LLM seed with parser fallback (n = 6)",
            )

        s = stats[key]
        dc = s["direction_counts"]
        dir_str = f"Candidate < Rule: {dc['candidate_less']}/30 | Tie: {dc['equal']}/30 | Candidate > Rule: {dc['candidate_greater']}/30"
        ax.set_title(f"{title}   —   {dir_str}", fontsize=9.5, fontweight="bold", loc="left", color="#18324A")
        ax.set_ylabel(ylabel, fontsize=8.6)
        ax.grid(True, linestyle="--", alpha=0.35, color="#A0AEC0")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if key == "schelling":
            ax.set_ylim(0.34, 1.07)
            ax.legend(loc="lower center", ncol=3, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E0")
        elif key == "wolf_sheep":
            ax.set_ylim(4.2, 14.8)
            ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E0")
        else:
            ax.set_ylim(0.002, 0.165)
            ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E0")

    axes[-1].set_xlabel("Paired Random Seed Index (1–30)", fontsize=9.2, fontweight="bold")
    axes[-1].set_xticks(range(1, 31, 2))
    fig.suptitle("Seed-by-Seed Paired Stability Across Three Classic ABMs (RQ2)", fontsize=11.4, fontweight="bold", color="#18324A", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT / "paired_seeds_all.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 4: Standardized Paired Effects + Schelling Clean vs. Fallback Sensitivity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})

    labels = ["Schelling\n(Happy Ratio)", "Wolf–Sheep\n(Sheep Count)", "Bounded Confidence\n(Opinion Variance)"]
    y_pos = np.arange(len(labels))
    dz_vals = [stats[k]["cohens_dz"] for k, _, _ in models]
    gl_vals = [stats[k]["glass_delta"] for k, _, _ in models]

    bar_h = 0.32
    ax1.axvline(0, color="#2D3748", lw=1.1)
    b1 = ax1.barh(y_pos - bar_h / 2, dz_vals, height=bar_h, color="#3182CE", edgecolor="#1A365D", lw=0.8, label="Paired Cohen's $d_z$")
    b2 = ax1.barh(y_pos + bar_h / 2, gl_vals, height=bar_h, color="#9F7AEA", edgecolor="#44337A", lw=0.8, label="Glass's $\\Delta$ (÷ Control SD)")

    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            offset = 0.14 if w >= 0 else -0.14
            ha = "left" if w >= 0 else "right"
            ax1.text(w + offset, bar.get_y() + bar.get_height() / 2, f"{w:+.2f}", va="center", ha=ha, fontsize=8.2, fontweight="bold", color="#1A202C")

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(-2.6, 6.2)
    ax1.set_xlabel("Standardized Effect Size (Candidate − Control, SD units)", fontsize=8.8)
    ax1.set_title("A. Standardized Paired Effects by ABM", fontsize=9.8, fontweight="bold", color="#18324A")
    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#A0AEC0")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # Right panel: Schelling Clean (n=24) vs Fallback (n=6) sensitivity
    fs = stats["schelling"]["fallback_sensitivity"]
    cats = [f"Clean Seeds\n(0 fallbacks, n={fs['clean_seeds']})", f"Fallback Seeds\n(10–13 fallbacks, n={fs['fallback_seeds']})"]
    x = np.arange(len(cats))
    w = 0.32
    r_means = [fs["clean_control_mean"], fs["fallback_control_mean"]]
    l_means = [fs["clean_candidate_mean"], fs["fallback_candidate_mean"]]
    rb = ax2.bar(x - w / 2, r_means, width=w, color=c_rule, edgecolor="#1A365D", lw=0.8, label="Rule Control")
    lb = ax2.bar(x + w / 2, l_means, width=w, color=c_llm, edgecolor="#44337A", lw=0.8, label="LLM Candidate")

    for bars in (rb, lb):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax2.text(0, 0.96, f"Δ = {fs['clean_paired_diff']:+.3f}", ha="center", fontsize=8.3, fontweight="bold", color="#9B2C2C", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F5", edgecolor="#FEB2B2", lw=0.8))
    ax2.text(1, 0.96, f"Δ = {fs['fallback_paired_diff']:+.3f}", ha="center", fontsize=8.3, fontweight="bold", color="#975A16", bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFF0", edgecolor="#F6E05E", lw=0.8))

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("Mean Happy-Agent Ratio", fontsize=8.8)
    ax2.set_title("B. Schelling Fallback Sensitivity Check", fontsize=9.8, fontweight="bold", color="#18324A")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#A0AEC0")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    plt.tight_layout()
    fig.savefig(OUT / "standardized_effects.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Figure 5: Computational Cost (Log-Scale Runtime & Slowdown) + Action Parse Validity & Tokens
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)
    short_labels = ["Schelling", "Wolf–Sheep", "Bounded\nConfidence"]
    x = np.arange(len(short_labels))
    w = 0.34

    ctrl_ms = [stats[k]["control_runtime_mean_s"] * 1000.0 for k, _, _ in models]
    cand_ms = [stats[k]["candidate_runtime_mean_s"] * 1000.0 for k, _, _ in models]
    slowdowns = [stats[k]["runtime_slowdown_factor"] for k, _, _ in models]

    ax1.bar(x - w / 2, ctrl_ms, width=w, color=c_rule, edgecolor="#1A365D", lw=0.8, label="Rule Baseline")
    ax1.bar(x + w / 2, cand_ms, width=w, color=c_llm, edgecolor="#44337A", lw=0.8, label="LLM Candidate (Ollama)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.02, 110000)

    for i in range(len(short_labels)):
        ax1.text(x[i] - w / 2, ctrl_ms[i] * 1.35, f"{ctrl_ms[i]:.2f} ms", ha="center", va="bottom", fontsize=7.6, color="#1A365D", fontweight="bold")
        ax1.text(x[i] + w / 2, cand_ms[i] * 1.25, f"{cand_ms[i]/1000:.2f} s", ha="center", va="bottom", fontsize=7.6, color="#44337A", fontweight="bold")
        ax1.text(x[i], cand_ms[i] * 3.8, f"{slowdowns[i]:,.0f}× slower", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#9B2C2C", bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFF5F5", edgecolor="#FEB2B2", lw=0.8))

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.8, fontweight="bold")
    ax1.set_ylabel("Mean Runtime per Run (ms, log scale)", fontsize=8.8)
    ax1.set_title("A. Execution Latency & Slowdown Factor (RQ3)", fontsize=9.8, fontweight="bold", color="#18324A")
    ax1.grid(axis="y", linestyle="--", alpha=0.4, color="#A0AEC0")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0, frameon=True, facecolor="white", edgecolor="#CBD5E0")

    # Right panel: Valid Action Rate (%) & Total Whitespace Token Proxy
    valid_pct = [stats[k]["valid_action_rate"] * 100.0 for k, _, _ in models]
    tok_totals = [stats[k]["token_proxy"] for k, _, _ in models]
    bars = ax2.bar(x, valid_pct, width=0.48, color=["#DD6B20", "#2F855A", "#2F855A"], edgecolor="#2D3748", lw=0.9, alpha=0.9)
    ax2.set_ylim(0, 118)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Valid Parsed Action Rate (%)", fontsize=8.8)
    ax2.set_title("B. Parse Reliability & Whitespace Token Proxy", fontsize=9.8, fontweight="bold", color="#18324A")
    ax2.grid(axis="y", linestyle="--", alpha=0.4, color="#A0AEC0")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for i, bar in enumerate(bars):
        h = bar.get_height()
        inv = stats[models[i][0]]["invalid_actions"]
        tot = stats[models[i][0]]["decision_cases"]
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.2, f"{h:.1f}%\n({tot - inv}/{tot} valid)", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1A202C")
        ax2.text(bar.get_x() + bar.get_width() / 2, 12, f"Tokens:\n{tok_totals[i]:,}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="white", bbox=dict(boxstyle="round,pad=0.25", facecolor="#1A202C", alpha=0.55, lw=0))

    plt.tight_layout()
    fig.savefig(OUT / "cost_and_reliability.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render_experiment_figures()
    print("Generated all 300-DPI Matplotlib experimental figures successfully.")
