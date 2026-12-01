#!/usr/bin/env python3
"""
QST-grade calibrated benchmark sweep & publication figure generator:
  - Fair 5-policy 6-QPU data-qubit stall phase diagram (Protocol A & Protocol B,
    exact per-qubit decay, fair m=2 Static Bell, fair GHZ(6,4)+fallback, Ring C_6^2,
    and Hexacode AME(6,4) with intra-hub 2Q gate error eps_2q = 1e-3).
  - Hub 2Q gate-noise and finite inter-layer compute time (tau_comp) sensitivity table.
  - 3 clean, grid-free publication PDF figures in paper/figures/.
"""

from __future__ import annotations

import csv
import os
import sys

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ame_dqc.codes import hexacode_ame64, ring_baseline
from ame_dqc.heralding import build_heralded_plan, exact_heralded_fidelity_homogeneous
from ame_dqc.hypergraph_router import optimize_6qpu_ring_matching_schedule
from ame_dqc.noise import (
    analyze_extracted_matching,
    css_encoding_cnots,
    exact_bell_fidelity_with_hub_noise,
    exact_fidelity_homogeneous,
    exact_ghz_distilled_fidelity,
)
from ame_dqc.router import generate_matchings, optimize_matching_witness
from ame_dqc.simulator import HardwareConfig, simulate_star_buffer_policies

RESULTS_DIR = str(REPO_ROOT / "results")
FIG_DIR = str(REPO_ROOT / "paper" / "figures")


def run_phase_diagram_sweep() -> list[dict]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    # Sweep Protocol A and Protocol B across q_data in {2, 4, 6, 8}, T_coh in {200..8000}
    # with realistic intra-hub 2Q gate error eps_2q = 1e-3
    for proto in ("A", "B"):
        for q_data in (2, 4, 6, 8):
            for t_coh in (200, 500, 1000, 2000, 3000, 5000, 8000):
                cfg = HardwareConfig(
                    n_qpus=6,
                    m_comm_qubits=2,
                    q_data_per_qpu=q_data,
                    p_gen=0.05,
                    t_coh_comm=float(t_coh),
                    t_coh_data=float(t_coh),
                    f_link=0.99,
                    prep_protocol=proto,
                    eps_2q_hub=1e-3,
                    scheduling_mode="causal",
                )
                res = simulate_star_buffer_policies(cfg, n_rounds=2000, seed=2026)
                row = {
                    "protocol": proto,
                    "q_data": q_data,
                    "t_coh": t_coh,
                    "p_gen": 0.05,
                    "f_link": 0.99,
                    "eps_2q_hub": 1e-3,
                    "scheduling_mode": "causal",
                }
                for k, m in res.items():
                    row[f"{k}_lat"] = round(m.avg_online_latency_slots, 2)
                    row[f"{k}_fbell"] = round(m.avg_bell_fidelity, 4)
                    row[f"{k}_feff"] = round(m.avg_effective_round_fidelity, 4)
                    row[f"{k}_feff_se"] = round(m.se_effective_round_fidelity, 4)
                    if m.causal_lead_time_slots is not None:
                        row[f"{k}_lead"] = round(m.causal_lead_time_slots, 1)
                rows.append(row)

    out_csv = os.path.join(RESULTS_DIR, "phase_diagram_6qpu.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {out_csv} ({len(rows)} grid points across Protocols A & B)")

    # Sensitivity sweep with MATCHED n_rounds=2000, seed=2026 so overlapping points match identically
    sens_rows = []
    for eps in (0.0, 1e-3, 3e-3, 5e-3, 1e-2):
        cfg = HardwareConfig(
            q_data_per_qpu=6, t_coh_comm=3000.0, t_coh_data=3000.0,
            prep_protocol="A", eps_2q_hub=eps, scheduling_mode="causal",
        )
        res = simulate_star_buffer_policies(cfg, n_rounds=2000, seed=2026)
        sens_rows.append({
            "sweep": "eps_2q_hub_causal",
            "param": eps,
            "ame_feff": round(res["ame_buffer"].avg_effective_round_fidelity, 4),
            "ame_se": round(res["ame_buffer"].se_effective_round_fidelity, 4),
            "ring_feff": round(res["ring_c6"].avg_effective_round_fidelity, 4),
            "ghz_feff": round(res["ghz_buffer"].avg_effective_round_fidelity, 4),
            "static_feff": round(res["static_bell"].avg_effective_round_fidelity, 4),
            "reactive_feff": round(res["reactive_star"].avg_effective_round_fidelity, 4),
            "ame_lat": round(res["ame_buffer"].avg_online_latency_slots, 2),
            "ame_lead": round(res["ame_buffer"].causal_lead_time_slots or 0.0, 1),
        })
    for mode in ("causal", "eager", "clairvoyant"):
        for tau in (40.0, 60.0, 80.0, 100.0, 120.0, 150.0):
            cfg = HardwareConfig(
                q_data_per_qpu=6, t_coh_comm=3000.0, t_coh_data=3000.0,
                prep_protocol="A", eps_2q_hub=1e-3, tau_comp=tau, scheduling_mode=mode,
            )
            res = simulate_star_buffer_policies(cfg, n_rounds=2000, seed=2026)
            sens_rows.append({
                "sweep": f"tau_comp_{mode}",
                "param": tau,
                "ame_feff": round(res["ame_buffer"].avg_effective_round_fidelity, 4),
                "ame_se": round(res["ame_buffer"].se_effective_round_fidelity, 4),
                "ring_feff": round(res["ring_c6"].avg_effective_round_fidelity, 4),
                "ghz_feff": round(res["ghz_buffer"].avg_effective_round_fidelity, 4),
                "static_feff": round(res["static_bell"].avg_effective_round_fidelity, 4),
                "reactive_feff": round(res["reactive_star"].avg_effective_round_fidelity, 4),
                "ame_lat": round(res["ame_buffer"].avg_online_latency_slots, 2),
                "ame_lead": round(res["ame_buffer"].causal_lead_time_slots or 0.0, 1),
            })

    sens_csv = os.path.join(RESULTS_DIR, "hardware_sensitivity_6qpu.csv")
    with open(sens_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)
    print(f"Saved: {sens_csv} ({len(sens_rows)} sensitivity points)")
    for sr in sens_rows:
        print(f"  {sr['sweep']:10s}={sr['param']:<6} | AME={sr['ame_feff']:.4f} (lat={sr['ame_lat']:.1f}) | Ring={sr['ring_feff']:.4f} | Static={sr['static_feff']:.4f} | GHZ={sr['ghz_feff']:.4f} | Reac={sr['reactive_feff']:.4f}")
    return rows


def generate_figures(phase_rows: list[dict]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
    except ImportError:
        print("matplotlib not installed in this python; skipping PDF plot generation")
        return

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.5,
        "legend.fontsize": 7.8,
        "figure.dpi": 150,
    })

    # =========================================================================
    # Figure 1 (Paper Fig. 2): Matching-Averaged Exact Fidelity + Scaling
    # =========================================================================
    f_grid = [0.90 + 0.005 * i for i in range(21)]
    hex64 = hexacode_ame64()
    perf_scheds = {
        pm: optimize_matching_witness(hex64, pm, include_global_rescaling=True)
        for pm in generate_matchings(6, 3)
    }
    r2_plans = []
    for m2 in generate_matchings(6, 2):
        used = {v for pair in m2 for v in pair}
        rem = [p for p in range(6) if p not in used]
        padded = tuple(sorted(m2 + ((rem[0], rem[1]),)))
        r2_plans.append(build_heralded_plan(hex64, m2, full_schedule=perf_scheds[padded], target_f_link=0.99))

    # Matching-averaged AME(6,4) r=3 peak (10/15 best + 5/15 hard)
    y_ame_best = [exact_fidelity_homogeneous((4, 4, 6), f) for f in f_grid]
    y_ame_hard = [
        (2.0 * exact_fidelity_homogeneous((4, 6, 8), f) + exact_fidelity_homogeneous((6, 6, 10), f)) / 3.0
        for f in f_grid
    ]
    y_ame_avg = [(10.0 * b + 5.0 * h) / 15.0 for b, h in zip(y_ame_best, y_ame_hard)]

    # Exact 45-matching average for AME(6,4) r=2 heralded (1 check)
    y_ame_r2 = [
        sum(
            sum(exact_heralded_fidelity_homogeneous(sx, sz, pl.detection_checks, f)[1] for sx, sz in pl.logical_pairs) / 2.0
            for pl in r2_plans
        ) / len(r2_plans)
        for f in f_grid
    ]
    y_ghz = [exact_fidelity_homogeneous((2, 6, 6), f) for f in f_grid]
    y_ghz_dist = [exact_ghz_distilled_fidelity(6, f)[0] for f in f_grid]

    # Ring C_6^2 exact fidelity-optimal 15-matching average & worst-case antipodal
    c6_2 = ring_baseline(6, 2)
    ring_all_ws = []
    for pm in generate_matchings(6, 3):
        meas = optimize_6qpu_ring_matching_schedule(c6_2, pm, f_link=0.99)
        assert meas is not None
        an = analyze_extracted_matching(c6_2, 6, 2, meas, pm)
        ring_all_ws.append([a.weights for a in an])
    y_ring_avg = [
        sum(sum(exact_fidelity_homogeneous(w, f) for w in ws) / 3.0 for ws in ring_all_ws) / 15.0
        for f in f_grid
    ]
    y_ring_anti = [
        (2.0 * exact_fidelity_homogeneous((7, 8, 9), f) + exact_fidelity_homogeneous((4, 9, 9), f)) / 3.0
        for f in f_grid
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
    ax1.plot(f_grid, y_ghz_dist, "--", color="#D62728", lw=1.6, label=r"GHZ(6,4) $r=1$ distilled (2 copies)")
    ax1.plot(f_grid, y_ame_r2, "-", color="#0B6E4F", lw=2.2, label=r"AME(6,4) $r=2$ heralded (1 check)")
    ax1.plot(f_grid, y_ring_avg, "-", color="#FF7F0E", lw=1.9, label=r"Ring $C_6^{\otimes 2}$ $r=3$ avg (15 matchings)")
    ax1.plot(f_grid, y_ghz, ":", color="#D62728", lw=2.2, label=r"GHZ(6,4) $r=2$ saturation (0 checks)")
    ax1.plot(f_grid, y_ame_avg, "-.", color="#1F77B4", lw=2.0, label="AME(6,4) $r=3$ avg (10/15\u20135/15 band)")
    ax1.fill_between(f_grid, y_ame_hard, y_ame_best, color="#1F77B4", alpha=0.14)
    ax1.plot(f_grid, y_ring_anti, ":", color="#7F7F7F", lw=1.6, label=r"Ring $C_6^{\otimes 2}$ antipodal crossing")
    ax1.set_xlabel(r"Elementary link fidelity $F_{\mathrm{link}}$")
    ax1.set_ylabel("Extracted Bell-pair fidelity")
    ax1.set_title(r"(a) Exact Bell Fidelity on 6-QPU Star ($m=2$)")
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Simultaneous pairs vs GHZ ceiling
    ms = [2, 3, 4, 5]
    ghz_max = [2, 3, 4, 5]
    css_dof = [2 * m - 1 for m in ms]
    verified_pts = [(2, 3), (3, 4), (4, 7)]
    ax2.plot(ms, ghz_max, "s--", color="#D62728", lw=2.0, label=r"GHZ($n, 2^m$) ceiling ($r = m$)")
    ax2.plot(ms, css_dof, "^-", color="#1F77B4", lw=2.0, label=r"Unmixed CSS DOF threshold ($t = 2m - 1$)")
    ax2.scatter([p[0] for p in verified_pts], [p[1] for p in verified_pts],
                s=75, zorder=5, color="#0B6E4F", label="Verified MDS CSS (up to 56q)")
    ax2.annotate("AME(6,4)\n12q (15/15)", (2, 3), textcoords="offset points", xytext=(-4, 30), fontsize=8)
    ax2.annotate("AME(8,8)\n24q (105/105)", (3, 4), textcoords="offset points", xytext=(8, -4), fontsize=8)
    ax2.annotate("AME(14,16)\n56q (8/10)", (4, 7), textcoords="offset points", xytext=(8, -20), fontsize=8)
    ax2.set_xticks(ms)
    ax2.set_xlim(1.85, 5.15)
    ax2.set_ylim(1.5, 9.6)
    ax2.set_xlabel(r"Communication qubits per QPU ($m$)")
    ax2.set_ylabel("Max simultaneous Bell pairs ($r$)")
    ax2.set_title(r"(b) Simultaneous Routing Scaling ($r$ vs. $m$)")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_fidelity_and_scaling.pdf"))
    plt.close(fig)

    # =========================================================================
    # Figure 2 (Paper Fig. 3): Honest 126-Circuit HDH Regime & Fidelity Breakdown
    # =========================================================================
    sweep_csv = os.path.join(RESULTS_DIR, "hdh_sweep_6qpu.csv")
    if os.path.exists(sweep_csv):
        by_fam: dict[str, list[dict]] = {}
        with open(sweep_csv) as f:
            for r in csv.DictReader(f):
                by_fam.setdefault(r["family"], []).append(r)

        fams = ["mqt", "quipper", "qgen", "bloated", "randomfromgraphqiskit", "randomqiskit"]
        labels = ["MQT\n(44)", "Quipper\n(2)", "QGen\n(20)", "Bloated\n(20)", "RandGraph\n(20)", "RandQiskit\n(20)"]
        pct_r2 = [sum(float(r["pct_r_eq_2"]) for r in by_fam[k]) / len(by_fam[k]) for k in fams]
        pct_r3 = [sum(float(r["pct_r_gt_2"]) for r in by_fam[k]) / len(by_fam[k]) for k in fams]
        pct_r1 = [max(0.0, 100.0 - v2 - v3) for v2, v3 in zip(pct_r2, pct_r3)]
        mean_herald = [sum(float(r["ame_f_heralded"]) for r in by_fam[k]) / len(by_fam[k]) for k in fams]
        mean_ghz_fair = [sum(float(r["ghz_f_distilled_fair"]) for r in by_fam[k]) / len(by_fam[k]) for k in fams]
        mean_ring = [sum(float(r["ring_f_uncond"]) for r in by_fam[k]) / len(by_fam[k]) for k in fams]
        mean_r2_ame = []
        for k in fams:
            r2s = [float(r["ame_f_r2_heralded"]) for r in by_fam[k] if int(r["n_r2"]) > 0]
            mean_r2_ame.append(sum(r2s) / len(r2s) if r2s else float("nan"))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
        xs = list(range(len(fams)))
        bw = 0.56
        # 100% stacked bar: r=3 (peak) at bottom, r=2 (saturation) in middle, r=1 (serial) on top
        ax1.bar(xs, pct_r3, width=bw, color="#0B6E4F", label=r"$r = 3$ peak rounds (exceeds GHZ)")
        ax1.bar(xs, pct_r2, width=bw, bottom=pct_r3, color="#1F77B4", label=r"$r = 2$ saturation rounds (AME heralds)")
        bottom_r1 = [v3 + v2 for v3, v2 in zip(pct_r3, pct_r2)]
        ax1.bar(xs, pct_r1, width=bw, bottom=bottom_r1, color="#D8DEE6", edgecolor="#AEB8C4", linewidth=0.5,
                label=r"$r = 1$ serial rounds (single pair)")
        for x, v1, v2, v3 in zip(xs, pct_r1, pct_r2, pct_r3):
            if v3 >= 4.0:
                ax1.text(x, v3 / 2.0, f"{v3:.1f}%", ha="center", va="center", fontsize=7.0, color="white", fontweight="bold")
            if v2 >= 10.0:
                ax1.text(x, v3 + v2 / 2.0, f"{v2:.1f}%", ha="center", va="center", fontsize=7.2, color="white", fontweight="bold")
            if v1 >= 15.0:
                ax1.text(x, v3 + v2 + v1 / 2.0, f"{v1:.0f}%", ha="center", va="center", fontsize=7.2, color="#333333")
        ax1.set_xticks(xs)
        ax1.set_xticklabels(labels, fontsize=8.3)
        ax1.set_ylim(0, 128.0)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.set_ylabel("Share of matching rounds (%)")
        ax1.set_title("(a) Communication Demand Regimes (126 Circuits)")
        ax1.legend(loc="upper center", ncol=1, frameon=True, fontsize=7.3)

        w = 0.25
        ax2.bar([x - w for x in xs], mean_ghz_fair, width=w, color="#D62728", alpha=0.82, label=r"GHZ(6,4) fair ($r=1$ dist.)")
        ax2.bar(xs, mean_herald, width=w, color="#0B6E4F", label="AME(6,4) heralded (overall)")
        ax2.bar([x + w for x in xs], mean_ring, width=w, color="#FF7F0E", alpha=0.88, label=r"Ring $C_6^{\otimes 2}$ uncond.")
        ax2.axhline(0.9547, color="#333333", linestyle="--", lw=1.4, label=r"GHZ(6,4) at $r=2$ saturation (0.9547)")
        # Mark AME r=2 heralded points explicitly
        r2_xs = [x for x, v in zip(xs, mean_r2_ame) if v == v]
        r2_vs = [v for v in mean_r2_ame if v == v]
        r2_all_rows = [r for k in fams for r in by_fam[k] if int(r["n_r2"]) > 0]
        r2_beat_cnt = sum(1 for r in r2_all_rows if float(r["ame_f_r2_heralded"]) > float(r["ghz_f"]))
        ax2.scatter(
            r2_xs, r2_vs, marker="D", s=38, color="#1F77B4", edgecolor="white", linewidth=0.8,
            zorder=6, label=rf"AME(6,4) at $r=2$ ({r2_beat_cnt}/{len(r2_all_rows)} > GHZ)",
        )
        ax2.set_ylim(0.948, 0.996)
        ax2.set_xticks(xs)
        ax2.set_xticklabels(labels, fontsize=8.3)
        ax2.set_ylabel(r"Mean Bell fidelity ($F_{\mathrm{link}}=0.99$)")
        ax2.set_title("(b) Fair Fidelity Comparison Across All 6 Families")
        ax2.legend(loc="upper right", ncol=1, frameon=True, fontsize=7.2)

        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, "fig2_real_circuits_hdh.pdf"))
        plt.close(fig)

    # =========================================================================
    # Figure 3 (Paper Fig. 4): Fair 5-Policy Phase Diagram (Protocols A & B)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9))
    subA6 = [r for r in phase_rows if r["protocol"] == "A" and int(r["q_data"]) == 6]
    ts = [float(r["t_coh"]) for r in subA6]
    # Report latency at baseline T_coh = 3000 in legend (causal L* varies slightly with T_coh)
    ref_row = next(r for r in subA6 if int(r["t_coh"]) == 3000)
    lat_ame = float(ref_row["ame_buffer_lat"])
    lat_ring = float(ref_row["ring_c6_lat"])
    lat_ghz = float(ref_row["ghz_buffer_lat"])
    lat_sta = float(ref_row["static_bell_lat"])
    lat_rea = float(ref_row["reactive_star_lat"])

    ax1.plot(ts, [float(r["ring_c6_feff"]) for r in subA6], "v-", color="#FF7F0E", lw=2.0,
             label=rf"Ring $C_6^{{\otimes 2}}$ ({lat_ring:.1f} sl)")
    ax1.plot(ts, [float(r["ame_buffer_feff"]) for r in subA6], "o-", color="#0B6E4F", lw=2.2,
             label=f"AME(6,4) Hexacode ({lat_ame:.1f} sl)")
    ax1.plot(ts, [float(r["static_bell_feff"]) for r in subA6], "^:", color="#9467BD", lw=1.8,
             label=f"Static Bell m=2 ({lat_sta:.1f} sl)")
    ax1.plot(ts, [float(r["ghz_buffer_feff"]) for r in subA6], "s--", color="#D62728", lw=1.7,
             label=f"GHZ(6,4) + fallback ({lat_ghz:.1f} sl)")
    ax1.plot(ts, [float(r["reactive_star_feff"]) for r in subA6], "d-.", color="#666666", lw=1.6,
             label=f"Reactive 2-Hop ({lat_rea:.1f} sl)")
    ax1.set_xscale("log")
    ax1.set_xticks([200, 500, 1000, 2000, 5000, 8000])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_xlabel(r"Memory coherence time $T_{\mathrm{coh}}$ (link-attempt slots)")
    ax1.set_ylabel("Effective round fidelity (exact joint + data)")
    ax1.set_title(r"(a) Causal Protocol A ($q_{\mathrm{data}}=6$, $\varepsilon_{\mathrm{2Q}}=10^{-3}$)")
    ax1.legend(loc="lower right", frameon=True)

    # Panel (b): Advantage delta (AME - Reactive) vs q_data for Protocol A (solid) & Protocol B (dashed)
    for tc, col, mk in [(1000, "#9467BD", "s"), (3000, "#1F77B4", "o"), (5000, "#0B6E4F", "^")]:
        subA = [r for r in phase_rows if r["protocol"] == "A" and int(r["t_coh"]) == tc]
        subB = [r for r in phase_rows if r["protocol"] == "B" and int(r["t_coh"]) == tc]
        qs = [int(r["q_data"]) for r in subA]
        dA = [float(r["ame_buffer_feff"]) - float(r["reactive_star_feff"]) for r in subA]
        dB = [float(r["ame_buffer_feff"]) - float(r["reactive_star_feff"]) for r in subB]
        ax2.plot(qs, dA, f"{mk}-", color=col, lw=2.0, label=rf"Proto A, $T_{{\mathrm{{coh}}}}={tc}$")
        ax2.plot(qs, dB, f"{mk}--", color=col, lw=1.3, alpha=0.75, label=rf"Proto B, $T_{{\mathrm{{coh}}}}={tc}$")
    ax2.axhline(0.0, color="black", lw=1.0, ls=":")
    ax2.set_xticks([2, 4, 6, 8])
    ax2.set_ylim(-0.175, 0.25)
    ax2.set_xlabel(r"Active computational data qubits per QPU ($q_{\mathrm{data}}$)")
    ax2.set_ylabel(r"Round fidelity gain: $F_{\mathrm{eff}}(\mathrm{AME}) - F_{\mathrm{eff}}(\mathrm{Reactive})$")
    ax2.set_title(r"(b) Causal Protocol A vs. B Gain ($\varepsilon_{\mathrm{2Q}}=10^{-3}$)")
    ax2.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_phase_diagram.pdf"))
    plt.close(fig)
    print(f"Generated 3 clean QST-grade PDF figures in {FIG_DIR}")


if __name__ == "__main__":
    if "--plots-only" in sys.argv:
        with open(os.path.join(RESULTS_DIR, "phase_diagram_6qpu.csv")) as f:
            phase_rows = list(csv.DictReader(f))
    else:
        phase_rows = run_phase_diagram_sweep()
    generate_figures(phase_rows)
