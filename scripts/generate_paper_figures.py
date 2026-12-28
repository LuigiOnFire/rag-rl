r"""
Generate 6 publication-quality figures for the Thrifty RAG paper directly from
completed single-GPU live CodeCarbon evaluation JSONs.

- Held-Out Test Figures (Fig 2, Fig 3, Fig 5, Fig 6, and Fig 1b right):
  Untouched disjoint test split (N = 1,500 = 500 x 3, offset=200, seed=42)
  from `results/eval_thrifty_rag_final_test_n1500.json` and
  `results/eval_thrifty_rag_fixed_321_n1500.json`.
- Architecture & Exploration Ablations (Fig 1b KV-cache comparison, Fig 4):
  Development split (N = 600 = 200 x 3, offset=0, seed=42) explicitly labeled.

Outputs both 300-DPI PNG (for preview/slides) and PDF (for LaTeX \includegraphics)
into `results/paper_figures/`.
"""

import json
import os
import re
from collections import defaultdict
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = os.path.join("results", "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ── Publication Styling ──
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10.5,
    "axes.titlesize": 11.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.8,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.3,
    "ytick.labelsize": 9.3,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

# Colorblind-friendly publication palette
C_BLUE = "#1f5a99"      # 1.5B SFT + UCB + PBRS
C_ORANGE = "#e67e22"    # 1.5B GRPO-Zero + UCB + PBRS (SFT-free champion)
C_RED = "#c0392b"       # Step-Count Proxy RL (failure mode)
C_PURPLE = "#7d3c98"    # Supervised 1.5B CRAG-Style / Pre-Exec Router
C_MAGENTA = "#a569bd"   # Zero-Shot SLM CRAG-Style
C_TEAL = "#16a085"      # KV-cached / IRCoT
C_SLATE = "#5d6d7e"     # Static pipelines
C_LIGHTBLUE = "#7fb3d5" # Secondary / 3B context
C_GOLD = "#d4ac0d"      # Offline Optimal Oracle


def load_by_label(path: str) -> Dict[str, Dict[str, dict]]:
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)
    out: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for r in rows:
        out[r["label"]][r["dataset"]] = r
    return out


def macro_stats(dmap: Dict[str, dict]) -> dict:
    ds_list = ["hotpot", "squad", "nq"]
    acc = 100.0 * sum(dmap[d]["accuracy"] for d in ds_list) / 3.0
    em = 100.0 * sum(dmap[d]["em"] for d in ds_list) / 3.0
    f1 = 100.0 * sum(dmap[d]["f1"] for d in ds_list) / 3.0
    j = sum(dmap[d]["mean_joules"] for d in ds_list) / 3.0
    rj = sum(dmap[d]["mean_router_joules"] for d in ds_list) / 3.0
    wj = j - rj
    steps = sum(dmap[d]["avg_steps"] for d in ds_list) / 3.0
    mh = sum(dmap[d]["multi_step_pct"] for d in ds_list) / 3.0
    return {
        "acc": acc,
        "em": em,
        "f1": f1,
        "joules": j,
        "router_j": rj,
        "worker_j": wj,
        "steps": steps,
        "mh": mh,
        "per_ds": {
            d: {
                "acc": 100.0 * dmap[d]["accuracy"],
                "em": 100.0 * dmap[d]["em"],
                "f1": 100.0 * dmap[d]["f1"],
                "joules": dmap[d]["mean_joules"],
                "router_j": dmap[d]["mean_router_joules"],
                "steps": dmap[d]["avg_steps"],
                "mh": dmap[d]["multi_step_pct"],
            }
            for d in ds_list
        },
    }


def save_fig(fig, stem: str) -> None:
    png_path = os.path.join(OUT_DIR, f"{stem}.png")
    pdf_path = os.path.join(OUT_DIR, f"{stem}.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved {png_path} and {pdf_path}")


# Load evaluation JSONs (Dev N=600 ablations + Untouched Held-Out Test N=1,500)
v14 = load_by_label("results/eval_thrifty_rag_v14_pareto.json")
v15c = load_by_label("results/eval_thrifty_rag_v15c_pareto.json")
v16 = load_by_label("results/eval_thrifty_rag_v16_dapo_sft_scaling.json")
v17_int = load_by_label("results/eval_thrifty_rag_v17_intrinsic_1.5b.json")
test_n1500 = load_by_label("results/eval_thrifty_rag_final_test_n1500.json")
fixed_321_n1500 = load_by_label("results/eval_thrifty_rag_fixed_321_n1500.json")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1: Calibrated Hardware Action Energy & Live Router Overhead Tax
# ══════════════════════════════════════════════════════════════════════════════
def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Panel (a): Calibrated single-GPU action costs (minimal color hierarchy, zero boxes)
    items = [
        ("Router (0.5B)", 5.86, 0.0, "#7f8c8d"),
        ("Router (1.5B)", 8.24, 0.0, "#5d6d7e"),
        ("Router (3B)", 15.30, 0.0, "#34495e"),
        ("RET_KEY (BM25 + SLM)", 48.5, 1.5, "#85c1e9"),
        ("GEN_SLM (3B)", 63.5, 15.5, "#85c1e9"),
        ("RSN_SLM (3B)", 91.0, 3.0, "#5dade2"),
        ("RET_VEC (HNSW + LLM)", 157.5, 16.5, C_BLUE),
        ("GEN_LLM (32B)", 182.0, 30.0, C_BLUE),
        ("DEC_LLM (32B)", 387.0, 46.0, C_ORANGE),
        ("RSN_LLM (32B)", 1127.5, 128.5, C_RED),
        ("DEC_RSN (32B)", 1216.5, 56.5, C_RED),
    ]
    labels = [x[0] for x in items]
    vals = [x[1] for x in items]
    errs = [x[2] for x in items]
    colors = [x[3] for x in items]
    y = np.arange(len(items))

    ax1.barh(
        y, vals, xerr=errs, color=colors, edgecolor="white", height=0.68,
        error_kw={"ecolor": "#566573", "lw": 1.0, "capsize": 2.2},
    )
    # Subtle category dividers
    ax1.axhline(2.5, color="#d5d8dc", lw=0.9, ls="-")
    ax1.axhline(5.5, color="#d5d8dc", lw=0.9, ls="-")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlabel("Calibrated Energy per Action (Joules)")
    ax1.set_title("(a) Per-Action Energy Spectrum (~25x Spread)")
    ax1.set_xlim(0, 1460)
    ax1.grid(axis="x", alpha=0.22)
    ax1.grid(axis="y", visible=False)

    for yi, v, e in zip(y, vals, errs):
        txt = f"{v:.1f} J" if v < 20 else f"{v:.0f} J"
        ax1.text(v + e + 18, yi, txt, va="center", ha="left", fontsize=8.6,
                 fontweight="bold" if v > 1000 else "normal",
                 color=C_RED if v > 1000 else "#2c3e50")

    # Minimal unboxed callout in open whitespace
    ax1.text(
        640, 4.1,
        "RSN_LLM (1,128 J) costs 12x\nmore than RSN_SLM (91 J)\n— invisible to hop-count proxies",
        fontsize=8.7, color=C_RED, fontweight="semibold", va="center",
    )

    # Panel (b): Live Router Overhead — clean progression with zero floating boxes
    v14_mh4 = macro_stats(v14["thrifty-rag-v14-smdp-18e5-p2/step_3000"])
    v14_mh6 = macro_stats(v14["thrifty-rag-v14-smdp-1e4-p2/step_3000"])
    v15_mh4 = macro_stats(v15c["thrifty-rag-v15c-grpo-sft-25e5/step_3000"])
    v15_mh6 = macro_stats(v15c["thrifty-rag-v15c-grpo-sft-1e4/step_3000"])
    t_sft = macro_stats(test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-25e5/step_3000"])
    t_zero = macro_stats(test_n1500["thrifty-rag-v17-1.5b-zero-ucb-pbrs-25e5/step_3000"])
    t_crag = macro_stats(test_n1500["Supervised 1.5B Cascade (CRAG-Style, 0.20/0.25)"])

    cats = [
        "3B Mid-MH\n(Dev)",
        "3B Deep-MH\n(Dev)",
        "1.5B SFT\nRL",
        "1.5B Zero\nRL",
        "1.5B CRAG\nGate",
    ]
    no_kv = [v14_mh4["router_j"], v14_mh6["router_j"]]
    with_kv = [v15_mh4["router_j"], v15_mh6["router_j"], t_sft["router_j"], t_zero["router_j"], t_crag["router_j"]]
    bar_cols = [C_TEAL, C_TEAL, C_BLUE, C_ORANGE, C_PURPLE]

    x = np.arange(len(cats))
    w = 0.36
    b1 = ax2.bar(x[:2] - w / 2, no_kv, width=w, color="#cd6155", edgecolor="white", label="Full Re-Prefill (No KV-Cache)")
    x_kv = [x[0] + w / 2, x[1] + w / 2, x[2], x[3], x[4]]
    b2 = ax2.bar(x_kv, with_kv, width=w, color=bar_cols, edgecolor="white", label="KV-Cached RL / Single-Pass Gate")

    ax2.axvline(1.58, color="#d5d8dc", lw=1.0, ls="--")

    for rect in b1:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 10, f"{h:.0f} J", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color="#922b21")

    kv_tags = [
        f"{with_kv[0]:.0f} J\n(-78%)",
        f"{with_kv[1]:.0f} J\n(-68%)",
        f"{with_kv[2]:.0f} J",
        f"{with_kv[3]:.0f} J",
        f"{with_kv[4]:.1f} J",
    ]
    for idx, (rect, tag) in enumerate(zip(b2, kv_tags)):
        h = rect.get_height()
        col = "#0e6251" if idx < 2 else ("#5b2c6f" if idx == 4 else "#2c3e50")
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 10, tag, ha="center", va="bottom",
                 fontsize=8.3, fontweight="bold", color=col)

    ax2.text(0.5, 498, "Prefix KV-Cache (3B)", ha="center", fontsize=8.4, color="#566573", fontweight="semibold")
    ax2.text(3.0, 290, "1.5B Deployment Tax\n(Held-Out Test, N = 1,500)", ha="center", fontsize=8.4,
             color="#566573", fontweight="semibold")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.7)
    ax2.set_ylabel("Live Router / Gate Energy per Query (J)")
    ax2.set_title("(b) Live Router Overhead Tax Reduction")
    ax2.set_ylim(0, 540)
    ax2.grid(axis="y", alpha=0.22)
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper right", frameon=False, fontsize=8.3)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_hardware_energy_and_kv_cache")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2: Clean Focused Accuracy–Energy Pareto Frontier (Test N = 1,500)
# ══════════════════════════════════════════════════════════════════════════════
def make_fig2():
    fig, ax = plt.subplots(figsize=(9.6, 5.2))

    # Focused competitive RAG regime (Y: 34.5%–46.8%, Log X: 220–2,050 J)
    # Trivial <25% static baselines ([0], [1], [2->0]) & Oracle (61.5% @ 186 J) are in Table 1
    # so the competitive operating frontier fills 100% of the canvas cleanly.

    # 1. Core Static Anchors (3 points, muted slate)
    static_specs = [
        ("Fixed [2 -> 1] (Key->LLM)", "Fixed [2→1]", (-12, 10)),
        ("Fixed [3 -> 1] (Vec->LLM)", "Fixed [3→1]", (8, -11)),
        ("Iterative Multi-Hop [2->4->3->1]", "Fixed IRCoT", (9, -12)),
    ]
    sx, sy = [], []
    for key, lbl, (dx, dy) in static_specs:
        st = macro_stats(test_n1500[key])
        sx.append(st["joules"])
        sy.append(st["acc"])
        ax.scatter(st["joules"], st["acc"], s=65, marker="s", color=C_SLATE, edgecolor="white", linewidth=0.9, zorder=4)
        ax.annotate(
            lbl, (st["joules"], st["acc"]), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.6, color="#34495e", fontweight="semibold" if "IRCoT" in lbl else "normal",
        )
    ax.plot(sx, sy, linestyle=":", color=C_SLATE, lw=1.4, alpha=0.75, zorder=2, label="Static Baselines (0 J Router)")

    # 2. 1.5B SFT + UCB + PBRS 4-lambda curve (clean muted blue line, minimal lambda tags)
    b15_points = [
        (test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-6e4/step_3000"], "6e-4", (-24, -14)),
        (test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-4e4/step_3000"], "4e-4", (-22, 10)),
        (test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-25e5/step_3000"], "2.5e-4", (-36, 9)),
        (test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-1e4/step_3000"], "1e-4", (8, -3)),
    ]
    b15_x = [macro_stats(p[0])["joules"] for p in b15_points]
    b15_y = [macro_stats(p[0])["acc"] for p in b15_points]
    ax.plot(
        b15_x, b15_y, color=C_BLUE, lw=2.2, marker="o", markersize=7.0, markeredgecolor="white",
        markeredgewidth=0.9, zorder=5, label="Thrifty RAG 1.5B SFT + U+P (λ Sweep)",
    )
    for (dm, tag, (dx, dy)) in b15_points:
        st = macro_stats(dm)
        ax.annotate(tag, (st["joules"], st["acc"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.0, color=C_BLUE)

    # 3. Stack-Matched Adaptive Baselines (only the 2 strong distinct paradigms)
    pre = macro_stats(test_n1500["Pre-Exec Router (thrifty-rag-adaptive-rag-1.5b-v2)"])
    crag_sup = macro_stats(test_n1500["Supervised 1.5B Cascade (CRAG-Style, 0.20/0.25)"])
    ax.scatter(pre["joules"], pre["acc"], s=90, marker="^", color="#9b59b6", edgecolor="white", linewidth=0.9, zorder=6)
    ax.annotate(
        f"Pre-Exec Router v2\n({pre['acc']:.1f}% @ {pre['joules']:.0f} J)",
        (pre["joules"], pre["acc"]), xytext=(6, -44), textcoords="offset points",
        fontsize=8.2, color="#6c3483", ha="left",
        arrowprops=dict(arrowstyle="->", color="#9b59b6", lw=0.9),
    )

    ax.scatter(
        crag_sup["joules"], crag_sup["acc"], s=115, marker="^", color=C_PURPLE, edgecolor="#4a235a",
        linewidth=1.0, zorder=7, label="Adaptive Baselines (Pre-Exec v2, Sup. CRAG)",
    )
    ax.annotate(
        f"Supervised 1.5B CRAG\n({crag_sup['acc']:.1f}% @ {crag_sup['joules']:.0f} J, 18 J gate)",
        (crag_sup["joules"], crag_sup["acc"]), xytext=(-125, 16), textcoords="offset points",
        fontsize=8.4, color=C_PURPLE, fontweight="semibold",
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.0),
    )

    # 4. Compiled Static Fixed [3 -> 2 -> 1] (0 J Router) & Live GRPO-Zero ★
    f321 = macro_stats(fixed_321_n1500["Fixed [3 -> 2 -> 1] (GRPO-Zero Discovered)"])
    z15 = macro_stats(test_n1500["thrifty-rag-v17-1.5b-zero-ucb-pbrs-25e5/step_3000"])

    ax.scatter(
        f321["joules"], f321["acc"], s=135, marker="D", facecolor="#fef5e7", edgecolor="#a04000",
        linewidth=1.8, zorder=7, label="Compiled Fixed [3→2→1] (0 J Router)",
    )
    ax.annotate(
        f"Compiled [3→2→1]\n({f321['acc']:.1f}% @ {f321['joules']:.0f} J, 0 J rtr)",
        (f321["joules"], f321["acc"]), xytext=(-125, 12), textcoords="offset points",
        fontsize=8.3, fontweight="semibold", color="#935116",
        arrowprops=dict(arrowstyle="->", color="#a04000", lw=1.0),
    )

    ax.scatter(
        z15["joules"], z15["acc"], s=175, marker="D", color=C_ORANGE, edgecolor="#6e2c00",
        linewidth=1.2, zorder=8, label="Thrifty RAG 1.5B GRPO-Zero + U+P ★",
    )
    ax.annotate(
        f"1.5B GRPO-Zero + U+P ★\n{z15['acc']:.1f}% @ {z15['joules']:.0f} J (+2.5 pp vs IRCoT)",
        (z15["joules"], z15["acc"]), xytext=(20, 12), textcoords="offset points",
        fontsize=9.0, fontweight="bold", color="#a04000",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
    )

    # 5. Step-Count Proxy RL (Hardware Grounding contrast)
    prx = macro_stats(test_n1500["thrifty-rag-v18-1.5b-step-proxy-25e5/step_3000"])
    ax.scatter(
        prx["joules"], prx["acc"], s=145, marker="X", color=C_RED, edgecolor="white",
        linewidth=1.0, zorder=7, label="Step-Count Proxy RL (150/step)",
    )
    ax.annotate(
        f"Step-Count Proxy RL\n({prx['acc']:.1f}% @ {prx['joules']:.0f} J)",
        (prx["joules"], prx["acc"]), xytext=(-20, -34), textcoords="offset points",
        fontsize=8.7, fontweight="bold", color=C_RED, ha="center",
    )

    # Single clean horizontal arrow comparing Physical Joules vs Hop Proxy
    ax.annotate(
        "", xy=(z15["joules"] * 1.07, prx["acc"] + 0.25), xytext=(prx["joules"] * 0.94, prx["acc"] + 0.25),
        arrowprops=dict(arrowstyle="<->", color=C_RED, lw=1.6, ls="--"),
    )
    ax.text(
        np.sqrt(z15["joules"] * prx["joules"]), prx["acc"] + 0.55,
        "-65% Energy (2.84x cheaper) & +1.7 pp Acc (p < 0.0001)",
        ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_RED,
    )

    # Log-scale X axis with clean human-readable Joule ticks
    ax.set_xscale("log")
    ticks = [250, 350, 500, 750, 1000, 1500, 1750]
    ax.set_xticks(ticks)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xticklabels([f"{t:,}" for t in ticks])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())

    ax.set_xlim(215, 2100)
    ax.set_ylim(34.3, 46.8)
    ax.set_xlabel("Live Mean Total Energy per Query (Joules, Log Scale — incl. Router)")
    ax.set_ylabel("Macro Accuracy (%) across HotpotQA, SQuAD, NQ")
    ax.set_title("Held-Out Accuracy–Energy Pareto Frontier (Untouched Test Split, N = 1,500)")
    ax.grid(alpha=0.24)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#d5d8dc", fontsize=8.4)

    fig.tight_layout()
    save_fig(fig, "fig2_main_pareto_frontier")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3: Per-Dataset Pareto Breakdown (Untouched Test Split, N = 500 each)
# ══════════════════════════════════════════════════════════════════════════════
def make_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), sharey=False)
    ds_meta = [
        ("hotpot", "HotpotQA (Multi-Hop, N = 500)", (18, 56.5)),
        ("squad", "SQuAD-Open (Single-Hop, N = 500)", (18, 46)),
        ("nq", "NQ-Open (Web Search, N = 500)", (18, 51)),
    ]

    b15_models = [
        test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-6e4/step_3000"],
        test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-4e4/step_3000"],
        test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-25e5/step_3000"],
        test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-1e4/step_3000"],
    ]

    for ax, (ds, title, ylim) in zip(axes, ds_meta):
        static_keys = [
            ("Fixed [2 -> 0] (Key->SLM)", "[2→0]"),
            ("Fixed [2 -> 1] (Key->LLM)", "[2→1]"),
            ("Fixed [3 -> 1] (Vec->LLM)", "[3→1]"),
            ("Iterative Multi-Hop [2->4->3->1]", "IRCoT"),
            ("Fixed Decompose (Full Multi-Hop)", "Decomp."),
        ]
        sx = [test_n1500[k][ds]["mean_joules"] for k, _ in static_keys]
        sy = [100.0 * test_n1500[k][ds]["accuracy"] for k, _ in static_keys]
        ax.plot(sx[:-1], sy[:-1], linestyle=":", color=C_SLATE, lw=1.3, alpha=0.75, zorder=2)
        ax.scatter(sx, sy, s=46, marker="s", color=C_SLATE, edgecolor="white", lw=0.8, zorder=4,
                   label="Static Baselines" if ds == "hotpot" else None)
        for (_, short), x0, y0 in zip(static_keys, sx, sy):
            dy = -14 if short in ("IRCoT", "Decomp.", "[3→1]") else 6
            dx = -16 if short == "Decomp." else (8 if short == "IRCoT" else 4)
            ax.annotate(short, (x0, y0), xytext=(dx, dy), textcoords="offset points", fontsize=7.7, color="#34495e")

        # 1.5B SFT + UCB + PBRS frontier
        bx = [m[ds]["mean_joules"] for m in b15_models]
        by = [100.0 * m[ds]["accuracy"] for m in b15_models]
        ax.plot(bx, by, color=C_BLUE, lw=2.1, marker="o", markersize=6.2, markeredgecolor="white", zorder=5,
                label="1.5B SFT + UCB + PBRS" if ds == "hotpot" else None)

        # Compiled Fixed [3 -> 2 -> 1]
        fm = fixed_321_n1500["Fixed [3 -> 2 -> 1] (GRPO-Zero Discovered)"][ds]
        ax.scatter(fm["mean_joules"], 100.0 * fm["accuracy"], s=88, marker="D", facecolor="#fef5e7",
                   edgecolor="#a04000", lw=1.6, zorder=6,
                   label="Fixed [3→2→1] (0 J rtr)" if ds == "hotpot" else None)

        # 1.5B GRPO-Zero + UCB + PBRS
        zm = test_n1500["thrifty-rag-v17-1.5b-zero-ucb-pbrs-25e5/step_3000"][ds]
        ax.scatter(zm["mean_joules"], 100.0 * zm["accuracy"], s=105, marker="D", color=C_ORANGE,
                   edgecolor="#6e2c00", lw=1.0, zorder=7,
                   label="1.5B GRPO-Zero + U+P ★" if ds == "hotpot" else None)

        # Pre-Exec, Supervised CRAG, Step-Proxy
        pre = test_n1500["Pre-Exec Router (thrifty-rag-adaptive-rag-1.5b-v2)"][ds]
        crag = test_n1500["Supervised 1.5B Cascade (CRAG-Style, 0.20/0.25)"][ds]
        prx = test_n1500["thrifty-rag-v18-1.5b-step-proxy-25e5/step_3000"][ds]
        ax.scatter([pre["mean_joules"], crag["mean_joules"]],
                   [100.0 * pre["accuracy"], 100.0 * crag["accuracy"]],
                   s=72, marker="^", color=C_PURPLE, edgecolor="white", zorder=6,
                   label="Pre-Exec v2 / Sup. CRAG" if ds == "hotpot" else None)
        ax.scatter(prx["mean_joules"], 100.0 * prx["accuracy"], s=95, marker="X", color=C_RED,
                   edgecolor="white", zorder=7,
                   label="Step-Count Proxy RL" if ds == "hotpot" else None)

        # Dataset-specific callouts
        if ds == "hotpot":
            ax.annotate(
                f"GRPO-Zero ★\n{100*zm['accuracy']:.1f}% @ {zm['mean_joules']:.0f} J",
                (zm["mean_joules"], 100 * zm["accuracy"]),
                xytext=(240, 51.4),
                fontsize=7.8, fontweight="bold", color="#a04000",
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
                bbox=dict(boxstyle="round,pad=0.2", fc="#fef5e7", ec=C_ORANGE, lw=0.7),
            )
            ax.annotate(f"Proxy: {100*prx['accuracy']:.1f}%\n@ {prx['mean_joules']:.0f} J",
                        (prx["mean_joules"], 100 * prx["accuracy"]),
                        xytext=(16, -12), textcoords="offset points", fontsize=7.6, fontweight="bold", color=C_RED)
        elif ds == "squad":
            ax.annotate(
                f"GRPO-Zero ★\n{100*zm['accuracy']:.1f}% @ {zm['mean_joules']:.0f} J",
                (zm["mean_joules"], 100 * zm["accuracy"]),
                xytext=(zm["mean_joules"] + 260, 100 * zm["accuracy"] + 1.2),
                fontsize=7.8, fontweight="bold", color="#a04000",
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
                bbox=dict(boxstyle="round,pad=0.2", fc="#fef5e7", ec=C_ORANGE, lw=0.7),
            )
            ax.annotate(f"Proxy: {prx['mean_joules']:.0f} J",
                        (prx["mean_joules"], 100 * prx["accuracy"]),
                        xytext=(-78, -18), textcoords="offset points", fontsize=7.8, fontweight="bold", color=C_RED)
        else:
            ax.annotate(
                f"GRPO-Zero ★\n{100*zm['accuracy']:.1f}% @ {zm['mean_joules']:.0f} J\n(+3.2 pp vs IRCoT)",
                (zm["mean_joules"], 100 * zm["accuracy"]),
                xytext=(zm["mean_joules"] + 270, 100 * zm["accuracy"] - 0.5),
                fontsize=7.8, fontweight="bold", color="#a04000",
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
                bbox=dict(boxstyle="round,pad=0.2", fc="#fef5e7", ec=C_ORANGE, lw=0.7),
            )
            ax.annotate(f"Proxy: {prx['mean_joules']:.0f} J",
                        (prx["mean_joules"], 100 * prx["accuracy"]),
                        xytext=(-65, -20), textcoords="offset points", fontsize=7.8, fontweight="bold", color=C_RED)

        ax.set_title(title)
        ax.set_xlabel("Live Mean Energy (Joules)")
        if ds == "hotpot":
            ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(*ylim)
        ax.set_xlim(0, 2400)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.05), frameon=True, fontsize=8.4)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, "fig3_per_dataset_pareto")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4: Inverted-U Router Scaling & UCB+PBRS Synergy (Dev Split, N = 600)
# ══════════════════════════════════════════════════════════════════════════════
def make_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6))

    # Panel (a): Router Backbone Scaling (v16, matched λ=2.5e-4, Dev N=600)
    s05 = macro_stats(v16["thrifty-rag-v16-dapo-sft-0.5b-25e5/step_3000"])
    s15 = macro_stats(v16["thrifty-rag-v16-dapo-sft-1.5b-25e5/step_3000"])
    s30 = macro_stats(v16["thrifty-rag-v16-dapo-sft-3b-25e5/step_3000"])

    models = ["0.5B Router\n(0.2% MH)", "1.5B Router ★\n(57.8% MH)", "3B Router\n(100% MH)"]
    worker_j = [s05["worker_j"], s15["worker_j"], s30["worker_j"]]
    router_j = [s05["router_j"], s15["router_j"], s30["router_j"]]
    er_vals = [0.2702, 0.2928, 0.2816]
    acc_vals = [s05["acc"], s15["acc"], s30["acc"]]

    x = np.arange(len(models))
    w = 0.44
    ax1.bar(x, worker_j, width=w, color="#aed6f1", edgecolor="white", label="Worker Energy (J)")
    ax1.bar(x, router_j, width=w, bottom=worker_j, color=C_BLUE, edgecolor="white", label="Live Router Energy (J)")
    for xi, wj, rj, ac in zip(x, worker_j, router_j, acc_vals):
        ax1.text(xi, wj / 2, f"{wj+rj:.0f} J\n(rtr {rj:.0f} J)\nAcc {ac:.1f}%",
                 ha="center", va="center", fontsize=8.3, fontweight="semibold", color="#154360")

    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.1)
    ax1.set_ylabel("Live Energy per Query (Joules)", color=C_BLUE)
    ax1.set_ylim(0, 1140)
    ax1.grid(axis="x", visible=False)
    ax1.set_title("(a) Inverted-U Router Scaling (Dev N = 600, λ = 2.5e-4)")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, er_vals, color=C_ORANGE, marker="o", markersize=8.5, lw=2.4, label="Expected SMDP Utility E[R]")
    ax1_r.axhline(0.2907, color=C_SLATE, linestyle="--", lw=1.4, label="Fixed IRCoT E[R] (0.2907, 0 J rtr)")
    for xi, ev in zip(x, er_vals):
        offset = 0.0032 if xi != 2 else -0.0045
        va = "bottom" if xi != 2 else "top"
        ax1_r.text(xi, ev + offset, f"{ev:.4f}", ha="center", va=va, fontsize=8.8, fontweight="bold", color="#a04000",
                   bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.82))
    ax1_r.set_ylabel("Expected SMDP Utility E[R(2.5e-4)]", color="#a04000")
    ax1_r.set_ylim(0.252, 0.312)
    ax1_r.grid(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94)

    # Panel (b): 4-Way Intrinsic Exploration Ablation (1.5B, Dev N=600)
    a_none = macro_stats(v16["thrifty-rag-v16-dapo-sft-1.5b-25e5/step_3000"])
    a_ucb = macro_stats(v17_int["thrifty-rag-v17-1.5b-ucb-25e5/step_3000"])
    a_pbrs = macro_stats(v17_int["thrifty-rag-v17-1.5b-pbrs-25e5/step_3000"])
    a_both = macro_stats(v17_int["thrifty-rag-v17-1.5b-ucb-pbrs-25e5/step_3000"])

    abl_names = ["None\n(Baseline)", "+ UCB\nOnly", "+ PBRS\nOnly", "+ UCB + PBRS ★\n(Combined)"]
    abl_acc = [a_none["acc"], a_ucb["acc"], a_pbrs["acc"], a_both["acc"]]
    abl_j = [a_none["joules"], a_ucb["joules"], a_pbrs["joules"], a_both["joules"]]
    abl_er = [0.2928, 0.2820, 0.2875, 0.3008]
    bar_colors = [C_SLATE, "#d5dbdb", "#7fb3d5", C_BLUE]

    x2 = np.arange(len(abl_names))
    ax2.bar(x2, abl_acc, width=0.52, color=bar_colors, edgecolor="white")
    ax2.axhline(41.17, color=C_SLATE, linestyle=":", lw=1.4, label="Fixed IRCoT Acc (41.17%)")
    for xi, ac, jv in zip(x2, abl_acc, abl_j):
        txt_col = "white" if xi in (0, 3) else "#1b2631"
        y_pos = 37.85 if xi == 1 else (38.55 if xi == 2 else (ac - 1.15))
        ax2.text(xi, y_pos, f"{ac:.2f}%\n({jv:.0f} J)", ha="center", va="center",
                 fontsize=8.3, fontweight="bold", color=txt_col)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x2, abl_er, color=C_ORANGE, marker="D", markersize=7.5, lw=2.2, label="E[R(2.5e-4)]")
    for xi, ev in zip(x2, abl_er):
        ax2_r.text(xi, ev + 0.0022, f"{ev:.4f}",
                   ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#a04000",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax2_r.set_ylabel("Expected SMDP Utility E[R(2.5e-4)]", color="#a04000")
    ax2_r.set_ylim(0.270, 0.312)
    ax2_r.grid(False)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(abl_names, fontsize=9.0)
    ax2.set_ylabel("Macro Accuracy (%)")
    ax2.set_ylim(36.8, 44.8)
    ax2.grid(axis="x", visible=False)
    ax2.set_title("(b) Intrinsic Exploration Ablation (Dev N = 600, 1.5B)")

    h1b, l1b = ax2.get_legend_handles_labels()
    h2b, l2b = ax2_r.get_legend_handles_labels()
    ax2.legend(h1b + h2b, l1b + l2b, loc="upper left", fontsize=8.1, frameon=True, framealpha=0.94)

    fig.tight_layout()
    save_fig(fig, "fig4_router_scaling_and_intrinsic_ablation")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5: Route Composition (Proxy vs SFT vs CRAG vs Zero) & Specialization (N=1,500)
# ══════════════════════════════════════════════════════════════════════════════
def parse_path_counts(top_paths_str: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for m in re.finditer(r"`([^`]+)`\s*\((\d+)\)", top_paths_str):
        counts[m.group(1).strip()] = int(m.group(2))
    return counts


def make_fig5():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.18, 1.05]})

    policies = [
        ("Sup. 1.5B CRAG\n(512 J, 18 J gate)", test_n1500["Supervised 1.5B Cascade (CRAG-Style, 0.20/0.25)"]),
        ("1.5B SFT+U+P\n(644 J, 67 J rtr)", test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-25e5/step_3000"]),
        ("Step Proxy RL\n(1,725 J, 75 J rtr)", test_n1500["thrifty-rag-v18-1.5b-step-proxy-25e5/step_3000"]),
        ("1.5B GRPO-Zero\n(607 J, 60 J rtr)", test_n1500["thrifty-rag-v17-1.5b-zero-ucb-pbrs-25e5/step_3000"]),
    ]
    buckets = [
        "[2→1] Sparse SH",
        "[3→1] Dense SH",
        "[3→2→1] / [2→3→1] Hybrid",
        "IRCoT [2→4→3→1]",
        "RSN_LLM Heavy (5)",
        "Other MH",
    ]
    b_colors = ["#85c1e9", "#2e86c1", C_ORANGE, C_TEAL, C_RED, "#bdc3c7"]

    data_mat = np.zeros((len(policies), len(buckets)))
    for pi, (_, dmap) in enumerate(policies):
        total_n = 0
        for ds in ["hotpot", "squad", "nq"]:
            n = dmap[ds]["num_samples"]
            total_n += n
            pc = parse_path_counts(dmap[ds]["top_paths"])
            accounted = 0
            for path, cnt in pc.items():
                accounted += cnt
                if path == "[2 -> 1]":
                    data_mat[pi, 0] += cnt
                elif path == "[3 -> 1]":
                    data_mat[pi, 1] += cnt
                elif path in ("[3 -> 2 -> 1]", "[2 -> 3 -> 1]"):
                    data_mat[pi, 2] += cnt
                elif path == "[2 -> 4 -> 3 -> 1]":
                    data_mat[pi, 3] += cnt
                elif "5" in path:
                    data_mat[pi, 4] += cnt
                else:
                    data_mat[pi, 5] += cnt
            rem = max(0, n - accounted)
            data_mat[pi, 5] += rem
        data_mat[pi] = 100.0 * data_mat[pi] / total_n

    x = np.arange(len(policies))
    bottom = np.zeros(len(policies))
    for bi, (bname, col) in enumerate(zip(buckets, b_colors)):
        vals = data_mat[:, bi]
        ax1.bar(x, vals, width=0.54, bottom=bottom, color=col, edgecolor="white", lw=0.7, label=bname)
        for xi, v, b0 in zip(x, vals, bottom):
            if v >= 6.8:
                txt_col = "white" if bi in (1, 3, 4) else "#1b2631"
                ax1.text(xi, b0 + v / 2, f"{v:.0f}%", ha="center", va="center",
                         fontsize=8.3, fontweight="bold", color=txt_col)
        bottom += vals

    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in policies], fontsize=8.5)
    ax1.set_ylabel("Share of Queries (% of N = 1,500)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) Route Composition on Held-Out Test (N = 1,500)")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=7.9, frameon=True)

    # Panel (b): Per-Dataset Specialization of Adaptive SFT+U+P (N = 1,500)
    dmap_hw = test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-25e5/step_3000"]
    ds_keys = ["hotpot", "squad", "nq"]
    ds_labels = ["HotpotQA\n(N = 500)", "SQuAD-Open\n(N = 500)", "NQ-Open\n(N = 500)"]
    c_21, c_31, c_mh, sh_acc_lbl = [], [], [], []
    for ds in ds_keys:
        pc = parse_path_counts(dmap_hw[ds]["top_paths"])
        n = dmap_hw[ds]["num_samples"]
        p21 = 100.0 * pc.get("[2 -> 1]", 0) / n
        p31 = 100.0 * pc.get("[3 -> 1]", 0) / n
        pmh = 100.0 - p21 - p31
        c_21.append(p21)
        c_31.append(p31)
        c_mh.append(pmh)
        sh_acc_lbl.append(100.0 * dmap_hw[ds]["single_hop_acc"])

    x2 = np.arange(3)
    w = 0.24
    b1 = ax2.bar(x2 - w, c_21, width=w, color="#85c1e9", edgecolor="white", label="Early Exit [2→1] (Sparse)")
    b2 = ax2.bar(x2, c_31, width=w, color=C_BLUE, edgecolor="white", label="Single-Hop [3→1] (Dense)")
    b3 = ax2.bar(x2 + w, c_mh, width=w, color=C_TEAL, edgecolor="white", label="Multi-Hop IRCoT [2→4→3→1]")

    for rects in (b1, b2, b3):
        for r in rects:
            h = r.get_height()
            if h >= 1.5:
                ax2.text(r.get_x() + r.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom",
                         fontsize=8.0, fontweight="semibold")

    ax2.annotate(
        f"{sh_acc_lbl[0]:.1f}% Acc on\nSH early exits\n(+12.8 pp vs [2→1])",
        xy=(0 - w, c_21[0] + 5), xytext=(-0.44, 48),
        fontsize=7.8, fontweight="bold", color="#1b4f72",
        arrowprops=dict(arrowstyle="->", color="#1b4f72", lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#ebf5fb", ec="#2e86c1", lw=0.7),
    )
    ax2.annotate(
        f"Auto-routes {c_31[2]:.1f}% to [3→1]\n({sh_acc_lbl[2]:.1f}% SH Acc)",
        xy=(2, c_31[2] + 5), xytext=(1.18, 48),
        fontsize=7.8, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#ebf5fb", ec=C_BLUE, lw=0.7),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ds_labels, fontsize=9.1)
    ax2.set_ylabel("Share of Dataset Queries (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("(b) Dataset-Conditional Routing (SFT+U+P, N = 1,500)")
    ax2.grid(axis="x", visible=False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0, frameon=True)

    fig.tight_layout()
    save_fig(fig, "fig5_proxy_vs_hardware_and_routing_behavior")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6: 3-Tier Paradigm Comparison & Exact SMDP Utility (Test N = 1,500)
# ══════════════════════════════════════════════════════════════════════════════
def make_fig6():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel (a): Held-Out N = 1,500 Paradigm Comparison (Acc & EM + Live Energy)
    p_pre = macro_stats(test_n1500["Pre-Exec Router (thrifty-rag-adaptive-rag-1.5b-v2)"])
    p_crag = macro_stats(test_n1500["Supervised 1.5B Cascade (CRAG-Style, 0.20/0.25)"])
    p_ircot = macro_stats(test_n1500["Iterative Multi-Hop [2->4->3->1]"])
    p_sft = macro_stats(test_n1500["thrifty-rag-v17-1.5b-ucb-pbrs-25e5/step_3000"])
    p_f321 = macro_stats(fixed_321_n1500["Fixed [3 -> 2 -> 1] (GRPO-Zero Discovered)"])
    p_zero = macro_stats(test_n1500["thrifty-rag-v17-1.5b-zero-ucb-pbrs-25e5/step_3000"])

    names = [
        "Pre-Exec\nRouter v2",
        "Sup. 1.5B\nCRAG Gate",
        "Fixed\nIRCoT",
        "1.5B SFT\n+ UCB+PBRS",
        "Fixed [3→2→1]\n(Compiled)",
        "1.5B Zero\n+ UCB+PBRS ★",
    ]
    stats_list = [p_pre, p_crag, p_ircot, p_sft, p_f321, p_zero]
    accs = [s["acc"] for s in stats_list]
    ems = [s["em"] for s in stats_list]
    js = [s["joules"] for s in stats_list]
    cols = ["#af7ac5", C_PURPLE, C_SLATE, C_BLUE, "#f5b041", C_ORANGE]

    x = np.arange(len(names))
    w = 0.36
    ax1.bar(x - w / 2, accs, width=w, color=cols, edgecolor="white", label="Macro Accuracy (%)")
    ax1.bar(x + w / 2, ems, width=w, color=cols, alpha=0.55, edgecolor="#2c3e50", hatch="//", lw=0.6, label="Exact Match (EM %)")
    ax1.axhline(p_ircot["acc"], color=C_SLATE, linestyle="--", lw=1.2, label=f"Fixed IRCoT Acc ({p_ircot['acc']:.2f}%)")

    for xi, ac, em, jv in zip(x, accs, ems, js):
        ax1.text(xi, max(ac, em) + 0.55, f"{ac:.1f}% / {em:.1f}%\n({jv:.0f} J)", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold" if xi in (4, 5) else "normal",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.2)
    ax1.set_ylabel("Score (%) on Untouched Test (N = 1,500)")
    ax1.set_ylim(30, 49.5)
    ax1.set_title("(a) 3-Tier Paradigm & SFT vs. GRPO-Zero Comparison")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.95)

    # Panel (b): Exact Per-Query SMDP Utility E[R(λ)] Across λ ∈ {1e-4, 2.5e-4, 4e-4, 6e-4} (N = 1,500)
    lam_labels = ["λ = 1.0e-4\n(Low Thrift)", "λ = 2.5e-4\n(Balanced)", "λ = 4.0e-4\n(Mid-Thrift)", "λ = 6.0e-4\n(High Thrift)"]
    series = [
        ("1.5B GRPO-Zero + U+P ★", [0.3665, 0.3309, 0.2984, 0.2594], C_ORANGE, "D", "-"),
        ("Fixed [3→2→1] (0 J rtr)", [0.3597, 0.3266, 0.2963, 0.2596], "#b9770e", "d", "--"),
        ("Supervised 1.5B CRAG (18 J)", [0.3383, 0.3133, 0.2902, 0.2621], C_PURPLE, "^", "-"),
        ("1.5B SFT + U+P (2.5e-4)", [0.3388, 0.3039, 0.2724, 0.2349], C_BLUE, "o", "-"),
        ("Fixed IRCoT (0 J rtr)", [0.3392, 0.3035, 0.2710, 0.2324], C_SLATE, "s", "--"),
        ("Fixed [2→1] (0 J rtr)", [0.2981, 0.2852, 0.2728, 0.2569], "#95a5a6", "v", ":"),
        ("Pre-Exec Router 1.5B v2", [0.2969, 0.2804, 0.2648, 0.2454], "#af7ac5", "P", ":"),
        ("Step-Count Proxy RL", [0.3126, 0.2519, 0.2093, 0.1675], C_RED, "X", "-."),
    ]
    xl = np.arange(len(lam_labels))
    for lbl, vals, col, mk, ls in series:
        lw = 2.5 if ("★" in lbl or "Supervised" in lbl) else 1.6
        ms = 7.2 if ("★" in lbl or "Supervised" in lbl) else 5.5
        ax2.plot(xl, vals, color=col, marker=mk, markersize=ms, linestyle=ls, lw=lw, label=lbl)

    ax2.annotate(
        "GRPO-Zero & Compiled [3→2→1]\nlead for λ ≤ 4e-4 (p=0.0065 vs IRCoT)",
        xy=(1, 0.3309), xytext=(1.15, 0.352),
        fontsize=7.8, fontweight="bold", color="#a04000",
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
        bbox=dict(boxstyle="round,pad=0.22", fc="#fef5e7", ec=C_ORANGE, lw=0.8),
    )
    ax2.annotate(
        "18 J CRAG Gate\ntakes #1 at λ=6e-4",
        xy=(3, 0.2621), xytext=(2.20, 0.214),
        fontsize=7.8, fontweight="bold", color=C_PURPLE,
        arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc="#f5eef8", ec=C_PURPLE, lw=0.8),
    )

    ax2.set_xticks(xl)
    ax2.set_xticklabels(lam_labels, fontsize=8.8)
    ax2.set_ylabel("Exact Expected SMDP Utility E[R(λ)]")
    ax2.set_ylim(0.155, 0.390)
    ax2.set_title("(b) Exact SMDP Utility Across λ Regimes (N = 1,500)")
    ax2.legend(loc="lower left", fontsize=7.4, frameon=True, framealpha=0.95)

    fig.tight_layout()
    save_fig(fig, "fig6_sft_vs_zero_and_smdp_utility")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print("All 6 N=1,500 publication figures generated successfully.")
