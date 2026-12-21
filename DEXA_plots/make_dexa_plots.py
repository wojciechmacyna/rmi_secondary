#!/usr/bin/env python3
"""Generate Springer LNCS (12.2 cm) vector PDF plots for DEXA from ablation_results/<host>/.

Usage:
    python3 make_dexa_plots.py --input ablation_results/cernunnos --out figures_dexa
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LNCS_W = 4.803  # 12.2 cm Springer LNCS text width (in inches)

INDEX_STYLE = {
    "RMI":           {"color": "#0072B2", "marker": "o", "ls": "-",  "hatch": "",    "lw": 1.6, "ms": 3.8},
    "ALEX":          {"color": "#D55E00", "marker": "s", "ls": "--", "hatch": "///", "lw": 1.4, "ms": 3.4},
    "TLX B+ tree":   {"color": "#009E73", "marker": "^", "ls": "-.", "hatch": "...", "lw": 1.4, "ms": 3.8},
    "std::multimap": {"color": "#7A7A7A", "marker": "D", "ls": ":",  "hatch": "xxx", "lw": 1.3, "ms": 3.1},
}
INDEX_ORDER = ["RMI", "ALEX", "TLX B+ tree", "std::multimap"]
DIST_ORDER = ["Uniform", "Normal", "Lognormal"]


def configure_style() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 8,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.6,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.55,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    })


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf")
    fig.savefig(out_dir / f"{stem}.png", format="png", dpi=220)
    plt.close(fig)
    print(f"Saved {out_dir / stem}.pdf (+ .png)")


def plot_seq_search(df_seq: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(LNCS_W, 1.92), sharex=True)
    for i, dist in enumerate(DIST_ORDER):
        ax = axes[i]
        sub = df_seq[df_seq["distribution"] == dist]
        for idx in INDEX_ORDER:
            s = sub[sub["index"] == idx].sort_values("total_keys")
            st = INDEX_STYLE[idx]
            ax.plot(
                s["total_keys"] / 1e6, s["avg_search_ns"],
                color=st["color"], marker=st["marker"], linestyle=st["ls"],
                linewidth=st["lw"], markersize=st["ms"], label=idx,
                markerfacecolor="white" if idx == "std::multimap" else st["color"],
                markeredgewidth=0.9,
            )
        ax.set_title(f"({chr(97+i)}) {dist}", pad=4)
        ax.set_xlabel("Total keys (M)")
        ax.set_xticks([2.0, 3.0, 4.0])
        ax.set_xticks([2.5, 3.5, 4.5], minor=True)
        ax.set_xlim(1.88, 4.62)
        ax.grid(True, axis="y")
        if i == 0:
            ax.set_ylabel("Avg. search latency (ns)")
            ax.set_ylim(0, sub["avg_search_ns"].max() * 1.12)
        elif i == 1:
            ax.set_ylim(0, sub["avg_search_ns"].max() * 1.12)
        else:
            ax.set_yscale("log")
            ax.set_ylim(max(100, sub["avg_search_ns"].min() * 0.72), sub["avg_search_ns"].max() * 1.40)
            ax.set_yticks([300, 500, 1000, 2000, 4000])
            ax.set_yticklabels(["300", "500", "1k", "2k", "4k"])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.07), handlelength=2.1, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.31, top=0.80, bottom=0.22, left=0.10, right=0.99)
    save_fig(fig, out_dir, "fig1_seq_search_latency")


def plot_seq_build_and_insert(df_seq: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax_b, ax_i) = plt.subplots(1, 2, figsize=(LNCS_W, 2.04))
    x = np.arange(len(DIST_ORDER))
    w = 0.19
    offsets = np.array([-1.5, -0.5, 0.5, 1.5]) * w

    s0 = df_seq[df_seq["round"] == 0]
    ymax_b = s0["build_ms"].max() * 1.16
    for j, idx in enumerate(INDEX_ORDER):
        vals = [s0[(s0["distribution"] == d) & (s0["index"] == idx)]["build_ms"].iloc[0] for d in DIST_ORDER]
        st = INDEX_STYLE[idx]
        bars = ax_b.bar(x + offsets[j], vals, width=w, color=st["color"], edgecolor="black",
                        linewidth=0.45, hatch=st["hatch"], label=idx, zorder=3)
        if idx == "RMI":
            for bar, v in zip(bars, vals):
                ax_b.text(bar.get_x() + bar.get_width()/2, v + ymax_b*0.02, f"{v:.0f}",
                          ha="center", va="bottom", fontsize=5.5, color=st["color"], fontweight="bold")
        elif idx == "ALEX":
            for bar, v, d in zip(bars, vals, DIST_ORDER):
                if d == "Lognormal":
                    ax_b.text(bar.get_x() + bar.get_width()/2, v + ymax_b*0.02, f"{v:.0f}",
                              ha="center", va="bottom", fontsize=5.5, color="#8C3D00", fontweight="bold")

    ax_b.set_title("(a) Initial build (2M keys)", pad=4)
    ax_b.set_ylabel("Build time (ms)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(DIST_ORDER)
    ax_b.set_xlim(-0.55, 2.55)
    ax_b.set_ylim(0, ymax_b)
    ax_b.grid(True, axis="y", zorder=0)

    si = df_seq[df_seq["round"] > 0]
    ymax_i = si["avg_insert_ns"].max() * 1.14
    for j, idx in enumerate(INDEX_ORDER):
        means, err_lo, err_hi = [], [], []
        for d in DIST_ORDER:
            vals = si[(si["distribution"] == d) & (si["index"] == idx)]["avg_insert_ns"].values
            m = np.mean(vals)
            means.append(m)
            err_lo.append(m - np.min(vals))
            err_hi.append(np.max(vals) - m)
        st = INDEX_STYLE[idx]
        ax_i.bar(x + offsets[j], means, width=w, color=st["color"], edgecolor="black",
                 linewidth=0.45, hatch=st["hatch"], yerr=[err_lo, err_hi],
                 error_kw={"elinewidth": 0.65, "ecolor": "#222222", "capsize": 1.6, "capthick": 0.65},
                 label=idx, zorder=3)

    ax_i.set_title("(b) Insert latency (mean, range)", pad=4)
    ax_i.set_ylabel("Avg. insert latency (ns)")
    ax_i.set_xticks(x)
    ax_i.set_xticklabels(DIST_ORDER)
    ax_i.set_xlim(-0.55, 2.55)
    ax_i.set_ylim(0, ymax_i)
    ax_i.grid(True, axis="y", zorder=0)

    handles, labels = ax_b.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.06), handlelength=1.8, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.31, top=0.80, bottom=0.17, left=0.095, right=0.99)
    save_fig(fig, out_dir, "fig2_seq_build_and_insert")

    # Optional per-round insert trajectories
    fig, axes = plt.subplots(1, 3, figsize=(LNCS_W, 1.85), sharex=True, sharey=True)
    for i, dist in enumerate(DIST_ORDER):
        ax = axes[i]
        sub = si[si["distribution"] == dist]
        for idx in INDEX_ORDER:
            s = sub[sub["index"] == idx].sort_values("round")
            st = INDEX_STYLE[idx]
            ax.plot(s["round"], s["avg_insert_ns"], color=st["color"], marker=st["marker"],
                    linestyle=st["ls"], linewidth=st["lw"], markersize=st["ms"], label=idx,
                    markerfacecolor="white" if idx == "std::multimap" else st["color"],
                    markeredgewidth=0.9)
        ax.set_title(f"({chr(97+i)}) {dist}", pad=4)
        ax.set_xlabel("Round (+500k keys)")
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_xlim(0.75, 5.25)
        ax.set_ylim(0, si["avg_insert_ns"].max() * 1.10)
        ax.grid(True, axis="y")
        if i == 0:
            ax.set_ylabel("Avg. insert latency (ns)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.07), handlelength=2.1, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.14, top=0.79, bottom=0.22, left=0.095, right=0.99)
    save_fig(fig, out_dir, "fig2b_seq_insert_rounds")


def plot_retrain(df_ret: pd.DataFrame, out_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(LNCS_W, 3.22), sharex="col")
    ret_style = {
        0: {"label": "Buffer only",      "color": "#D55E00", "marker": "s", "ls": "--", "hatch": "///"},
        1: {"label": "Buffer + retrain", "color": "#0072B2", "marker": "o", "ls": "-",  "hatch": ""},
    }
    for col, dist in enumerate(["Normal", "Zipfian"]):
        sub = df_ret[df_ret["distribution"] == dist]
        ax_q, ax_m = axes[0, col], axes[1, col]
        r5 = {}
        for sched in [0, 1]:
            s = sub[sub["use_scheduler"] == sched].sort_values("round")
            st = ret_style[sched]
            y_q = s["avg_query_ns"].values if dist == "Normal" else s["avg_query_ns"].values / 1000.0
            r5[sched] = y_q[-1]
            ax_q.plot(s["round"], y_q, color=st["color"], marker=st["marker"],
                      linestyle=st["ls"], linewidth=1.55, markersize=3.8, label=st["label"])
        speedup = r5[0] / r5[1]
        ax_q.set_title(f"({chr(97+col)}) {dist} — query latency", pad=4)
        ax_q.set_xlim(-0.25, 5.38)
        ax_q.set_xticks([0, 1, 2, 3, 4, 5])
        ax_q.tick_params(axis="x", labelbottom=True)
        ax_q.grid(True, axis="y")
        if dist == "Normal":
            ax_q.set_ylabel("Avg. query latency (ns)")
            ax_q.set_ylim(0, max(r5.values()) * 1.18)
            ax_q.annotate(f"{speedup:.1f}× faster", xy=(5, r5[1]), xytext=(4.88, (r5[0]+r5[1])/2),
                          ha="right", va="center", fontsize=6.4, fontweight="bold", color="#005282")
            ax_q.annotate("", xy=(5.04, r5[1]+10), xytext=(5.04, r5[0]-10),
                          arrowprops=dict(arrowstyle="<->", color="#005282", lw=0.85))
        else:
            ax_q.set_ylabel("Avg. query latency (µs)")
            ax_q.set_yscale("log")
            ax_q.set_ylim(0.4, r5[0] * 2.15)
            ax_q.set_yticks([1, 10, 100])
            ax_q.set_yticklabels(["1", "10", "100"])
            ax_q.annotate(f"{speedup:.1f}× faster", xy=(5, r5[1]), xytext=(4.88, np.sqrt(r5[0]*r5[1])),
                          ha="right", va="center", fontsize=6.4, fontweight="bold", color="#005282")
            ax_q.annotate("", xy=(5.04, r5[1]*1.03), xytext=(5.04, r5[0]*0.97),
                          arrowprops=dict(arrowstyle="<->", color="#005282", lw=0.85))

        rounds = np.array([1, 2, 3, 4, 5])
        bw = 0.36
        totals = {}
        ymax_m = 0.0
        for j, sched in enumerate([0, 1]):
            s = sub[(sub["use_scheduler"] == sched) & (sub["round"] > 0)].sort_values("round")
            tot = (s["insert_ms"] + s["update_ms"] + s["remove_ms"]).values
            ymax_m = max(ymax_m, tot.max())
            totals[sched] = tot.sum()
            st = ret_style[sched]
            ax_m.bar(rounds + (j - 0.5) * bw, tot, width=bw, color=st["color"],
                     edgecolor="black", linewidth=0.45, hatch=st["hatch"], zorder=3)
        pct = (totals[1] / totals[0] - 1.0) * 100.0
        sign_str = f"−{abs(pct):.1f}%" if pct < 0 else f"+{pct:.1f}%"
        ax_m.set_title(f"({chr(99+col)}) {dist} — mutation cost", pad=4)
        ax_m.set_xticks([0, 1, 2, 3, 4, 5])
        ax_m.set_xticklabels(["", "1", "2", "3", "4", "5"])
        ax_m.set_ylim(0, max(188, ymax_m * 1.38))
        ax_m.set_yticks([0, 50, 100, 150])
        ax_m.grid(True, axis="y", zorder=0)
        if col == 0:
            ax_m.set_ylabel("Round time (ms)")
        ax_m.text(0.50, 0.94, f"5-rd total: {totals[0]:.0f} vs {totals[1]:.0f} ms ({sign_str})",
                  transform=ax_m.transAxes, fontsize=5.8, va="top", ha="center",
                  bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#BBBBBB", lw=0.5))

    fig.text(0.54, 0.018, "Round (each round: 100k inserts + 100k updates + 100k removes)",
             ha="center", va="bottom", fontsize=7.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.54, 1.02), handlelength=2.2, columnspacing=1.8)
    fig.subplots_adjust(wspace=0.29, hspace=0.46, top=0.88, bottom=0.14, left=0.10, right=0.99)
    save_fig(fig, out_dir, "fig3_retrain_strategy")


def plot_mutations_and_workload(df_mut: pd.DataFrame, df_wrk: pd.DataFrame, out_dir: Path) -> None:
    fig, (ax_m, ax_w) = plt.subplots(1, 2, figsize=(LNCS_W, 2.18), gridspec_kw={"width_ratios": [1.08, 1.0]})
    stages = ["baseline", "inserts", "updates", "removes"]
    stage_labels = ["Base\n(2M)", "+1M Ins\n(3M)", "1M Upd\n(3M)", "1M Rem\n(2M)"]
    dist_style = {
        "Uniform":     {"color": "#0072B2", "marker": "o", "ls": "-"},
        "Normal":      {"color": "#009E73", "marker": "^", "ls": "--"},
        "Lognormal":   {"color": "#D55E00", "marker": "s", "ls": "-."},
        "Exponential": {"color": "#7A7A7A", "marker": "D", "ls": ":"},
    }
    for d, st in dist_style.items():
        if d not in df_mut["distribution"].values:
            continue
        s = df_mut[df_mut["distribution"] == d].set_index("stage").loc[stages]
        ax_m.plot(range(4), s["avg_search_ns"].values, color=st["color"], marker=st["marker"],
                  linestyle=st["ls"], linewidth=1.45, markersize=3.6, label=d,
                  markerfacecolor="white" if d == "Exponential" else st["color"],
                  markeredgewidth=0.85)
    ax_m.set_title("(a) Search latency across mutations", pad=4)
    ax_m.set_ylabel("Avg. search latency (ns)")
    ax_m.set_xticks(range(4))
    ax_m.set_xticklabels(stage_labels, fontsize=6.4)
    ax_m.set_xlim(-0.22, 3.22)
    ax_m.set_ylim(210, df_mut["avg_search_ns"].max() * 1.25)
    ax_m.grid(True, axis="y")
    ax_m.legend(loc="upper center", frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", fontsize=5.8, ncol=2, handlelength=1.6, columnspacing=0.9,
                borderpad=0.32)

    w_order = ["Uniform", "Normal", "Lognormal", "Zipfian"]
    dw = df_wrk.set_index("workload").loc[w_order]
    xw = np.arange(len(w_order))
    sort_v, train_v = dw["sort_ms"].values, dw["train_ms"].values
    ax_w.bar(xw, sort_v, width=0.56, color="#56B4E9", edgecolor="black", linewidth=0.45, hatch="///", label="Sort", zorder=3)
    ax_w.bar(xw, train_v, width=0.56, bottom=sort_v, color="#0072B2", edgecolor="black", linewidth=0.45, label="Train", zorder=3)
    ymax_w = (sort_v + train_v).max() * 1.34
    for xi, tot, qns, err in zip(xw, sort_v + train_v, dw["avg_query_ns"].values, dw["weighted_avg_error"].values):
        q_str = f"{qns:.0f} ns" if qns < 1000 else f"{qns/1000:.1f} µs"
        e_str = f"e={err:.0f}" if err < 1000 else f"e={err/1000:.1f}k"
        ax_w.text(xi, tot + ymax_w*0.02, f"{q_str}\n{e_str}", ha="center", va="bottom",
                  fontsize=5.35, color="#8C2D00" if qns >= 1000 else "#222222",
                  fontweight="bold" if qns >= 1000 else "normal", linespacing=1.14)
    ax_w.set_title("(b) Build breakdown (2M keys)", pad=4)
    ax_w.set_ylabel("Build time (ms)")
    ax_w.set_xticks(xw)
    ax_w.set_xticklabels(["Unif.", "Norm.", "Logn.", "Zipf."], fontsize=6.9)
    ax_w.set_ylim(0, ymax_w)
    ax_w.grid(True, axis="y", zorder=0)
    ax_w.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95,
                edgecolor="#CCCCCC", fontsize=5.8, handlelength=1.4, borderpad=0.32)

    fig.subplots_adjust(wspace=0.29, top=0.87, bottom=0.19, left=0.095, right=0.99)
    save_fig(fig, out_dir, "fig4_mutations_workload")


def plot_leaf_ecdf(df_leaves: pd.DataFrame, out_dir: Path) -> None:
    """ECDF of leaf max_error and leaf_size from search_experiments_leaves.csv (20M keys, 1000 leaves)."""
    fig, (ax_e, ax_s) = plt.subplots(1, 2, figsize=(LNCS_W, 1.98), sharey=True)
    styles = {
        "Uniform":   {"color": "#0072B2", "ls": "-"},
        "Normal":    {"color": "#009E73", "ls": "--"},
        "Lognormal": {"color": "#D55E00", "ls": "-."},
    }
    print("\n=== Leaf Distribution Percentiles (20M keys, 1000 leaves) ===")
    for d in DIST_ORDER:
        sub = df_leaves[df_leaves["distribution"] == d]
        if sub.empty:
            continue
        st = styles[d]
        for ax, col in [(ax_e, "max_error"), (ax_s, "leaf_size")]:
            vals = np.sort(sub[col].values)
            y = np.arange(1, len(vals) + 1) / len(vals)
            ax.plot(vals, y, color=st["color"], linestyle=st["ls"], linewidth=1.45, label=d)
        p50_e, p95_e, p99_e = np.percentile(sub["max_error"], [50, 95, 99])
        p50_s, p95_s, p99_s = np.percentile(sub["leaf_size"], [50, 95, 99])
        print(f"  {d:9s} | max_error p50={p50_e:7.1f} p95={p95_e:7.1f} p99={p99_e:7.1f} max={sub['max_error'].max():.0f}"
              f" | leaf_size p50={p50_s:7.0f} p95={p95_s:7.0f} p99={p99_s:7.0f} max={sub['leaf_size'].max():.0f}")

    ax_e.set_xscale("log")
    ax_e.set_title("(a) Leaf max error ECDF", pad=4)
    ax_e.set_xlabel("Max leaf error (keys, log scale)")
    ax_e.set_ylabel("Cumulative fraction of leaves")
    ax_e.grid(True)

    ax_s.set_title("(b) Leaf size ECDF", pad=4)
    ax_s.set_xlabel("Keys per leaf (log scale)")
    ax_s.set_xscale("log")
    ax_s.grid(True)

    handles, labels = ax_e.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.07), handlelength=2.2, columnspacing=1.5)
    fig.subplots_adjust(wspace=0.14, top=0.80, bottom=0.22, left=0.10, right=0.99)
    save_fig(fig, out_dir, "fig5_leaf_ecdf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args()

    configure_style()
    args.out.mkdir(parents=True, exist_ok=True)

    for csv_path in sorted(args.input.glob("*.csv")):
        df = pd.read_csv(csv_path)
        if {"found", "queried"}.issubset(df.columns):
            assert (df["found"] == df["queried"]).all(), f"Mismatch found!=queried in {csv_path}"
            print(f"[OK] {csv_path.name}: {len(df)} rows, all found == queried")

    plot_seq_search(pd.read_csv(args.input / "sequence_insert_results.csv"), args.out)
    plot_seq_build_and_insert(pd.read_csv(args.input / "sequence_insert_results.csv"), args.out)
    plot_retrain(pd.read_csv(args.input / "retrain_strategy_results.csv"), args.out)
    plot_mutations_and_workload(
        pd.read_csv(args.input / "mutation_experiments_results.csv"),
        pd.read_csv(args.input / "workload_results.csv"),
        args.out,
    )
    leaves_path = args.input / "search_experiments_leaves.csv"
    if leaves_path.exists():
        plot_leaf_ecdf(pd.read_csv(leaves_path), args.out)


if __name__ == "__main__":
    main()
