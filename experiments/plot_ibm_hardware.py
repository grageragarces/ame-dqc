#!/usr/bin/env python3
"""
Generate publication-grade Figure 5 (paper/figures/fig4_ibm_hardware.pdf) from the
saved live IBM Quantum Heron r2 (ibm_kingston) raw hardware dataset.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JSON = REPO_ROOT / "results" / "ibm_demo_hw_ibm_kingston_dc7cocts2omc738jek30.json"
OUT_PDF = REPO_ROOT / "paper" / "figures" / "fig4_ibm_hardware.pdf"


def parity_expectation(counts, support, sign, checks=()):
    tot = sum(counts.values())
    acc = 0
    vsum = 0.0
    for bitstr, cnt in counts.items():
        L = len(bitstr)
        ok = True
        for chk in checks:
            cp = 0
            for q in chk["support"]:
                cp ^= int(bitstr[L - 1 - q])
            if chk["sign"] * (1 if cp == 0 else -1) != 1:
                ok = False
                break
        if not ok:
            continue
        acc += cnt
        p = 0
        for q in support:
            p ^= int(bitstr[L - 1 - q])
        vsum += cnt * (sign * (1.0 if p == 0 else -1.0))
    mean = vsum / acc
    se = math.sqrt(max(0.0, 1.0 - mean * mean) / acc)
    return mean, se, acc / tot


def main() -> None:
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_JSON
    data = json.loads(in_path.read_text())
    s = data["summary"]
    meta = data["meta"]["experiments"]
    counts = data["counts"]

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.0,
            "axes.titlesize": 9.8,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.8,
            "axes.grid": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.85), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # ------------------------------------------------------------------
    # Panel (a): Dynamic extraction, Ring baseline, (3,3) GHZ, 12q audit
    # ------------------------------------------------------------------
    ap = s["thm2_dynamic_matchings"]["antipodal"]
    adj = s["thm2_dynamic_matchings"]["adjacent"]
    hc = s["thm2_dynamic_matchings"]["hard_class"]
    rng = s["baseline_ring_antipodal"]
    ghz33 = s["prop2_multipartite_ghz33"]
    verif = s["prop3_css_verification"]

    def mean_and_se(pairs_dict, key="F"):
        vals = [v[key] for v in pairs_dict.values()]
        ses = [v["se"] for v in pairs_dict.values()]
        return float(np.mean(vals)), float(math.sqrt(sum(e * e for e in ses)) / len(ses)), vals

    ap_m, ap_se, ap_pts = mean_and_se(ap["pairs"])
    adj_m, adj_se, adj_pts = mean_and_se(adj["pairs"])
    hc_m, hc_se, hc_pts = mean_and_se(hc["pairs"])
    rng_m, rng_se, rng_pts = mean_and_se(rng["pairs"])
    ghz_m, ghz_se, ghz_pts = mean_and_se(ghz33, key="F_GHZ3")
    v_m, v_se = verif["F_AME_lb"], verif["se_lb"]

    x_pos = np.arange(6)
    heights = [ap_m, adj_m, hc_m, rng_m, ghz_m, v_m]
    errs = [ap_se, adj_se, hc_se, rng_se, ghz_se, v_se]
    pts_list = [ap_pts, adj_pts, hc_pts, rng_pts, ghz_pts, []]
    colors = ["#0B6E4F", "#0B6E4F", "#4D9E84", "#FF7F0E", "#7A5195", "#5C6B7A"]
    xlabels = [
        "AME(6,4)\nAntipodal\n(r=3)",
        "AME(6,4)\nAdjacent\n(r=3)",
        "AME(6,4)\nHard class\n(r=3)",
        "Ring $C_6^{\\otimes 2}$\nAntipodal\n(r=3)",
        "AME(6,4)\n(3,3) Two-\nGHZ",
        "AME(6,4)\n12q CSS\nBound",
    ]

    bars = ax1.bar(x_pos, heights, width=0.58, color=colors, edgecolor="none", alpha=0.92, zorder=3)
    ax1.errorbar(x_pos, heights, yerr=errs, fmt="none", ecolor="#222222", elinewidth=1.1, capsize=3, zorder=5)

    # Plot individual extracted Bell / GHZ states as subtle markers on each bar
    for xi, pts in zip(x_pos, pts_list):
        if pts:
            offsets = np.linspace(-0.13, 0.13, len(pts))
            ax1.scatter(
                xi + offsets,
                pts,
                s=22,
                color="white",
                edgecolor="#1A1A1A",
                linewidth=0.85,
                zorder=6,
                label="Individual extracted pairs / GHZ" if xi == 0 else None,
            )

    # Value annotations above each bar
    for xi, h, pts in zip(x_pos, heights, pts_list):
        top = max([h] + pts)
        lbl = f"$\\geq${h:.3f}" if xi == 5 else f"{h:.3f}"
        ax1.text(xi, top + 0.017, lbl, ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#1A1A1A")

    # Entanglement / witness threshold line (placed in legend to avoid crossing bars)
    ax1.axhline(
        0.50,
        color="#333333",
        linestyle="--",
        linewidth=1.15,
        zorder=2,
        label="Entanglement / 12q witness threshold (0.50)",
    )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(xlabels, fontsize=7.7)
    ax1.set_ylim(0.42, 1.03)
    ax1.set_xlim(-0.55, 5.55)
    ax1.set_ylabel("Raw hardware fidelity (higher is better)")
    ax1.set_title("(a) Dynamic Extraction & Verification (ibm_kingston)")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.2)

    # ------------------------------------------------------------------
    # Panel (b): Free non-peak heralding on ibm_kingston (r=2 & r=1)
    # ------------------------------------------------------------------
    e3 = meta["thm3_heralding"]

    def pair_f(stabs, checks=()):
        ms, ses, pas = [], [], []
        for st in stabs:
            m, se, pa = parity_expectation(counts[st["circuit_idx"]], st["support"], st["sign"], checks)
            ms.append(m)
            ses.append(se)
            pas.append(pa)
        return 0.25 * (1.0 + sum(ms)), 0.25 * math.sqrt(sum(e * e for e in ses)), float(np.mean(pas))

    # r=2 active pairs (0,3) and (1,4)
    p03_raw, p03_raw_se, _ = pair_f(e3["r2"]["active_pairs"]["(0,3)"])
    p03_h1, p03_h1_se, p03_acc = pair_f(e3["r2"]["active_pairs"]["(0,3)"], e3["r2"]["checks"])
    p14_raw, p14_raw_se, _ = pair_f(e3["r2"]["active_pairs"]["(1,4)"])
    p14_h1, p14_h1_se, p14_acc = pair_f(e3["r2"]["active_pairs"]["(1,4)"], e3["r2"]["checks"])

    # r=1 active pair (0,3): 0, 1, and 2 checks
    r1_raw, r1_raw_se, _ = pair_f(e3["r1"]["stabilizers"])
    r1_h1, r1_h1_se, r1_acc1 = pair_f(e3["r1"]["stabilizers"], [e3["r1"]["checks"][1]])
    r1_h2, r1_h2_se, r1_acc2 = pair_f(e3["r1"]["stabilizers"], e3["r1"]["checks"])

    bw = 0.24
    # Group positions: 0 -> r=2 (0,3), 1 -> r=2 (1,4), 2.1 -> r=1 (0,3)
    g_pos = [0.0, 1.0, 2.15]

    # Raw bars
    raw_xs = [g_pos[0] - bw / 2, g_pos[1] - bw / 2, g_pos[2] - bw]
    raw_ys = [p03_raw, p14_raw, r1_raw]
    raw_es = [p03_raw_se, p14_raw_se, r1_raw_se]
    ax2.bar(raw_xs, raw_ys, width=bw, color="#C8D4DC", edgecolor="#8F9FA9", linewidth=0.6, label="Raw (0 checks)", zorder=3)
    ax2.errorbar(raw_xs, raw_ys, yerr=raw_es, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=5)

    # 1-check bars
    h1_xs = [g_pos[0] + bw / 2, g_pos[1] + bw / 2, g_pos[2]]
    h1_ys = [p03_h1, p14_h1, r1_h1]
    h1_es = [p03_h1_se, p14_h1_se, r1_h1_se]
    ax2.bar(h1_xs, h1_ys, width=bw, color="#1F77B4", label="1 check ($Z_{(2,5)}$, 92.0% acc.)", zorder=3)
    ax2.errorbar(h1_xs, h1_ys, yerr=h1_es, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=5)

    # 2-check bar (only at r=1)
    h2_x = [g_pos[2] + bw]
    h2_y = [r1_h2]
    h2_e = [r1_h2_se]
    ax2.bar(h2_x, h2_y, width=bw, color="#0B6E4F", label="2 checks ($X_{(1,4)}, Z_{(2,5)}$, 85.8% acc.)", zorder=3)
    ax2.errorbar(h2_x, h2_y, yerr=h2_e, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=5)

    # Delta annotations above heralded bars (shift r=1 1-check slightly left for clean spacing)
    annots = [
        (h1_xs[0], h1_ys[0] + 0.0055, f"+{(p03_h1 - p03_raw)*100:.2f} pp"),
        (h1_xs[1], h1_ys[1] + 0.0055, f"+{(p14_h1 - p14_raw)*100:.2f} pp"),
        (h1_xs[2] - 0.055, h1_ys[2] + 0.0060, f"+{(r1_h1 - r1_raw)*100:.2f} pp"),
        (h2_x[0] + 0.02, h2_y[0] + 0.0055, f"+{(r1_h2 - r1_raw)*100:.2f} pp"),
    ]
    for ax_x, ax_y, txt in annots:
        ax2.text(ax_x, ax_y, txt, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#0B3D2E")

    # Also print exact values softly inside the tops of the bars
    for bx, by, col in (
        list(zip(raw_xs, raw_ys, ["#333333"] * 3))
        + list(zip(h1_xs, h1_ys, ["white"] * 3))
        + [(h2_x[0], h2_y[0], "white")]
    ):
        ax2.text(bx, by - 0.011, f"{by:.3f}", ha="center", va="top", fontsize=6.9, color=col, fontweight="bold")

    ax2.set_xticks(g_pos)
    ax2.set_xticklabels(
        ["$r=2$ active\nPair (0,3)", "$r=2$ active\nPair (1,4)", "$r=1$ active\nPair (0,3)"],
        fontsize=8.2,
    )
    ax2.set_ylim(0.80, 0.948)
    ax2.set_xlim(-0.48, 2.75)
    ax2.set_ylabel("Bell-pair fidelity (higher is better)")
    ax2.set_title("(b) Free Non-Peak Error Heralding (ibm_kingston)")
    ax2.legend(loc="upper left", frameon=True, fontsize=7.3)

    fig.tight_layout()
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    main()
