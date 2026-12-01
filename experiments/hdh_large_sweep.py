#!/usr/bin/env python3
"""
Step 1: Large-scale real-circuit HDH benchmark (~120+ OpenQASM 2.0 circuits across all 6
families in Circuit-benchmarking-suite) + partitioner sensitivity check (metis_telegate vs
compute_cut) for 6-QPU Hexacode AME(6, 4) vs GHZ(6, 4).

Precomputes the exact optimal witness + heralded error-detection plan for all 75 possible
non-empty matchings on 6 QPUs (15 single pairs + 45 double pairs + 15 perfect matchings)
once at startup (~0.08s), keeping RAM < 200 MB and total runtime ~15-25s!

Outputs:
  - results/hdh_sweep_6qpu.csv
  - results/hdh_partitioner_sensitivity.csv
  - Printed LaTeX-ready summary tables grouped by circuit family.
"""

from __future__ import annotations

import csv
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from typing import Dict, List, Tuple

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from hdh.converters import from_qasm
from hdh.passes.cut import compute_cut, metis_telegate

from ame_dqc.adapters.hdh_adapter import (
    extract_hdh_communication_layers,
    pack_layer_into_matchings,
)
from ame_dqc.codes import hexacode_ame64, ring_baseline
from ame_dqc.heralding import build_heralded_plan, exact_heralded_fidelity_homogeneous
from ame_dqc.hypergraph_router import optimize_6qpu_ring_matching_schedule
from ame_dqc.noise import (
    analyze_extracted_matching,
    exact_fidelity_homogeneous,
    exact_ghz_distilled_fidelity,
)
from ame_dqc.router import Matching, generate_matchings, optimize_matching_witness
from ame_dqc.simulator import HardwareConfig, simulate_circuit_trace_policies

CIRCUIT_DIR = os.environ.get(
    "AME_DQC_CIRCUIT_DIR",
    str(REPO_ROOT.parent / "Circuit-benchmarking-suite" / "Quantum_Circuits"),
)
RESULTS_DIR = str(REPO_ROOT / "results")


def build_exact_6qpu_lookup(
    f_link: float = 0.99,
) -> Tuple[Dict[Matching, Tuple[float, float, float]], Dict[Matching, float]]:
    """
    Precompute exact (uncond_F, heralded_F, accept_prob) for Hexacode AME(6,4) AND
    exact unconditional fidelity for Ring C_6^{otimes 2} across EVERY non-empty matching
    on 6 QPUs (15 r=1 + 45 r=2 + 15 r=3 = 75 matchings).
    """
    bundle = hexacode_ame64()
    perf_scheds = {}
    for pm in generate_matchings(6, 3):
        sched = optimize_matching_witness(bundle, pm, include_global_rescaling=True)
        assert sched is not None
        perf_scheds[pm] = sched

    lookup: Dict[Matching, Tuple[float, float, float]] = {}

    for pm, sched in perf_scheds.items():
        fs = [exact_fidelity_homogeneous(ws, f_link) for ws in sched.lifted_weights]
        avg_f = sum(fs) / 3.0
        lookup[pm] = (avg_f, avg_f, 1.0)

    for r in (1, 2):
        for m in generate_matchings(6, r):
            used = {v for pair in m for v in pair}
            unused = [p for p in range(6) if p not in used]
            padded = tuple(sorted(m + tuple((unused[i], unused[i + 1]) for i in range(0, len(unused), 2))))
            plan = build_heralded_plan(bundle, m, full_schedule=perf_scheds[padded], target_f_link=f_link)
            fus, fps, paccs = [], [], []
            for sx, sz in plan.logical_pairs:
                fu, fp, pa = exact_heralded_fidelity_homogeneous(sx, sz, plan.detection_checks, f_link)
                fus.append(fu)
                fps.append(fp)
                paccs.append(pa)
            lookup[m] = (sum(fus) / r, sum(fps) / r, sum(paccs) / r)

    # Ring C_6^{otimes 2} exact unconditional fidelity lookup
    # Exact optimal single-copy lifted weights on C_6:
    #   d=1 (0,1) via Z2..5 -> (3,3,4); d=2 (0,2) via X1,X3,X4,X5 -> (3,3,4);
    #   d=3 (0,3) via X1,Y2,Y4,Y5 (unrestricted Pauli) -> (4,4,4)
    ring_lookup: Dict[Matching, float] = {}
    ring_dist_weights = {1: (3, 3, 4), 2: (3, 3, 4), 3: (4, 4, 4)}

    def c6_pair_fid(u: int, v: int) -> float:
        d = min((u - v) % 6, (v - u) % 6)
        return exact_fidelity_homogeneous(ring_dist_weights[d], f_link)

    # For r=1 and r=2, independent single-copy Ring C_6 extracts each pair directly at 100% accept
    for r in (1, 2):
        for m in generate_matchings(6, r):
            ring_lookup[m] = sum(c6_pair_fid(u, v) for u, v in m) / r

    # For r=3, fidelity-optimal unrestricted 2Q Pauli routing on Ring C_6^{\otimes 2}
    c6_2 = ring_baseline(6, 2)
    for pm in generate_matchings(6, 3):
        meas = optimize_6qpu_ring_matching_schedule(c6_2, pm, f_link=f_link)
        assert meas is not None
        an = analyze_extracted_matching(c6_2, 6, 2, meas, pm)
        ring_lookup[pm] = sum(exact_fidelity_homogeneous(a.weights, f_link) for a in an) / 3.0

    return lookup, ring_lookup


def select_circuit_corpus() -> List[Tuple[str, str, str]]:
    """
    Select ~120+ diverse OpenQASM 2.0 circuits spanning all 6 families
    (size 7-31 qubits, file size <= 250 KB for fast exact HDH parsing).
    Returns list of (family, label, full_path).
    """
    all_files = sorted(f for f in os.listdir(CIRCUIT_DIR) if f.endswith(".qasm"))
    by_fam: Dict[str, List[str]] = defaultdict(list)
    for f in all_files:
        parts = f[:-5].split("__")
        if len(parts) >= 4:
            by_fam[parts[1]].append(f)

    selected: List[Tuple[str, str, str]] = []

    def try_add(fam: str, fname: str, max_bytes: int = 260_000) -> bool:
        path = os.path.join(CIRCUIT_DIR, fname)
        if os.path.getsize(path) > max_bytes:
            return False
        parts = fname[:-5].split("__")
        label = f"{parts[2]}({parts[-1]}q)"
        selected.append((fam, label, path))
        return True

    # 1. Quipper: all feasible circuits >= 6q
    for f in by_fam["quipper"]:
        parts = f[:-5].split("__")
        if parts[-1].isdigit() and int(parts[-1]) >= 6:
            try_add("quipper", f, max_bytes=450_000)

    # 2. MQT Bench: up to 2 sizes (12q and 18q, or nearest in 12..22q) per distinct algorithm!
    mqt_by_alg: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for f in by_fam["mqt"]:
        parts = f[:-5].split("__")
        if parts[-1].isdigit():
            nq = int(parts[-1])
            if 12 <= nq <= 22:
                mqt_by_alg[parts[2]].append((nq, f))
    for alg in sorted(mqt_by_alg):
        candidates = sorted(mqt_by_alg[alg])
        picked_here = 0
        for target_n in (12, 18, 13, 14, 16, 20):
            for nq, f in candidates:
                if nq == target_n and try_add("mqt", f, max_bytes=220_000):
                    picked_here += 1
                    break
            if picked_here >= 2:
                break

    # 3. QGen: up to 20 circuits across distinct sub-generators (12..24q, <= 120KB)
    qgen_seen: Dict[str, int] = defaultdict(int)
    qgen_total = 0
    for f in by_fam["qgen"]:
        parts = f[:-5].split("__")
        if not parts[-1].isdigit():
            continue
        nq = int(parts[-1])
        if not (12 <= nq <= 24):
            continue
        base = "_".join(parts[2].split("_")[:2])
        if qgen_seen[base] < 8 and try_add("qgen", f, max_bytes=120_000):
            qgen_seen[base] += 1
            qgen_total += 1
            if qgen_total >= 20:
                break

    # 4. Bloated, RandomFromGraphQiskit, RandomQiskit: 20 circuits each across sizes 12, 15, 18, 21 and depths
    for fam in ("bloated", "randomfromgraphqiskit", "randomqiskit"):
        count = 0
        # Spread across depths and sizes 12, 15, 18, 21
        cands = []
        for f in by_fam[fam]:
            parts = f[:-5].split("__")
            if parts[-1].isdigit() and int(parts[-1]) in (12, 15, 18, 21):
                cands.append((int(parts[-1]), parts[2], f))
        cands.sort()
        # Pick evenly spaced 20
        step = max(1, len(cands) // 20)
        for _, _, f in cands[::step]:
            if try_add(fam, f, max_bytes=200_000):
                count += 1
                if count >= 20:
                    break

    return selected


def evaluate_circuit_6qpu(
    hdh,
    partitions,
    lookup: Dict[Matching, Tuple[float, float, float]],
    ring_lookup: Dict[Matching, float],
    f_link: float = 0.99,
) -> dict:
    comm_layers = extract_hdh_communication_layers(hdh, partitions)
    all_rounds: List[Matching] = []
    for _, ps in sorted(comm_layers.items()):
        all_rounds.extend(pack_layer_into_matchings(ps))

    # Count native multi-QPU cut hyperedges touching k >= 3 partitions (Proposition 2 relevance)
    node_to_qpu = {nid: qpu_idx for qpu_idx, part in enumerate(partitions) for nid in part}
    wire_of = getattr(hdh, "wire_of", {})
    n_cut_he_total = 0
    n_cut_he_k_ge_3 = 0
    for edge in hdh.hyperedges:
        if hdh.hyperedge_types.get(edge, "q") != "q":
            continue
        touched = {
            node_to_qpu[n] if n in node_to_qpu else node_to_qpu[wire_of[n]]
            for n in edge
            if (n in node_to_qpu) or (n in wire_of and wire_of[n] in node_to_qpu)
        }
        if len(touched) >= 2:
            n_cut_he_total += 1
            if len(touched) >= 3:
                n_cut_he_k_ge_3 += 1

    total_cuts = sum(len(ps) for ps in comm_layers.values())
    n_rounds = len(all_rounds)
    if n_rounds == 0:
        return {"total_cuts": 0, "n_rounds": 0}

    r_max = max(len(rd) for rd in all_rounds)
    n_r1 = sum(1 for rd in all_rounds if len(rd) == 1)
    n_r2 = sum(1 for rd in all_rounds if len(rd) == 2)
    n_r3 = sum(1 for rd in all_rounds if len(rd) == 3)
    uniq_m = len(set(all_rounds))

    # Whole-buffer slot count vs independent-copy GHZ_6 ebit accounting (QPU-as-hub: 5 ebits/GHZ_6, 10 ebits/AME(6,4))
    ame_bufs = n_rounds
    ghz_bufs = sum((len(rd) + 1) // 2 for rd in all_rounds)
    slot_save_pct = 100.0 * (ghz_bufs - ame_bufs) / ghz_bufs

    lam = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    ghz_f_uncond = 0.25 * (1.0 + lam**2 + 2.0 * (lam**6))
    ghz_f_dist, ghz_dist_acc = exact_ghz_distilled_fidelity(6, f_link)

    tot_fu = tot_fp = tot_pa = tot_ring = tot_ghz_fair = 0.0
    tot_r2_fp = tot_r2_pa = 0.0
    tot_r2_w = 0
    tot_w = 0
    ame_ebits_retry = 0.0
    for rd in all_rounds:
        fu, fp, pa = lookup[rd]
        rf = ring_lookup[rd]
        w = len(rd)
        tot_fu += fu * w
        tot_fp += fp * w
        tot_pa += pa * w
        tot_ring += rf * w
        # Fair GHZ(6,4): uses 1-round distillation on r=1, unheralded on r=2,3 (zero spare copies)
        gf = ghz_f_dist if w == 1 else ghz_f_uncond
        tot_ghz_fair += gf * w
        if w == 2:
            tot_r2_fp += fp * w
            tot_r2_pa += pa * w
            tot_r2_w += w
        ame_ebits_retry += 10.0 / pa
        tot_w += w

    ghz_indep_ebits = 5.0 * total_cuts
    ame_ebits_uncond = 10.0 * n_rounds

    return {
        "total_cuts": total_cuts,
        "active_layers": len(comm_layers),
        "n_rounds": n_rounds,
        "n_r1": n_r1,
        "n_r2": n_r2,
        "n_r3": n_r3,
        "r_max": r_max,
        "r_gt_2": n_r3,
        "pct_r_eq_2": 100.0 * n_r2 / n_rounds,
        "pct_r_gt_2": 100.0 * n_r3 / n_rounds,
        "uniq_matchings": uniq_m,
        "ame_bufs": ame_bufs,
        "ghz_bufs": ghz_bufs,
        "save_pct": slot_save_pct,
        "ame_ebits_uncond": ame_ebits_uncond,
        "ame_ebits_retry": ame_ebits_retry,
        "ghz_indep_ebits": ghz_indep_ebits,
        "ebit_overhead_vs_indep_ghz": ame_ebits_retry / ghz_indep_ebits,
        "ame_f_uncond": tot_fu / tot_w,
        "ame_f_heralded": tot_fp / tot_w,
        "ame_herald_acc": tot_pa / tot_w,
        "ame_f_r2_heralded": (tot_r2_fp / tot_r2_w) if tot_r2_w > 0 else 0.0,
        "ame_acc_r2": (tot_r2_pa / tot_r2_w) if tot_r2_w > 0 else 0.0,
        "ghz_f": ghz_f_uncond,
        "ghz_f_distilled_fair": tot_ghz_fair / tot_w,
        "ring_f_uncond": tot_ring / tot_w,
        "cut_he_total": n_cut_he_total,
        "cut_he_k_ge_3": n_cut_he_k_ge_3,
        "_rounds": all_rounds,
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    lookup, ring_lookup = build_exact_6qpu_lookup(f_link=0.99)
    print(f"Precomputed exact 6-QPU Hexacode & Ring C_6^2 lookups ({len(lookup)} matchings) in {time.time() - t0:.2f}s")

    corpus = select_circuit_corpus()
    print(f"Selected {len(corpus)} real OpenQASM 2.0 circuits across 6 families.")

    rows_main: List[dict] = []
    rows_sens: List[dict] = []
    saved_traces: Dict[str, List[Matching]] = {}
    by_fam_rows: Dict[str, List[dict]] = defaultdict(list)
    sens_count_by_fam: Dict[str, int] = defaultdict(int)

    t1 = time.time()
    for idx, (fam, label, path) in enumerate(corpus):
        try:
            hdh = from_qasm("file", path)
            n_q = len({hdh.wire_of[nid] for nid in hdh.nodes if hdh.node_types.get(nid) == "q"})
            if n_q < 6:
                continue
            cap = math.ceil(n_q / 6)
            bins, _, _, method = metis_telegate(hdh, 6, cap)
            if len(bins) != 6:
                continue
            res = evaluate_circuit_6qpu(hdh, bins, lookup, ring_lookup, f_link=0.99)
            if res["n_rounds"] == 0:
                continue
            rounds_trace = res.pop("_rounds")
            saved_traces[f"{fam}:{label}"] = rounds_trace
            row = {"family": fam, "circuit": label, "n_qubits": n_q, "partitioner": f"metis_telegate({method})", **res}
            rows_main.append(row)
            by_fam_rows[fam].append(row)

            if sens_count_by_fam[fam] < 6 and len(hdh.nodes) <= 2500:
                try:
                    parts_g, _ = compute_cut(hdh, 6, cap)
                    if len(parts_g) == 6:
                        res_g = evaluate_circuit_6qpu(hdh, parts_g, lookup, ring_lookup, f_link=0.99)
                        if res_g["n_rounds"] > 0:
                            res_g.pop("_rounds", None)
                            rows_sens.append({"family": fam, "circuit": label, "n_qubits": n_q, "partitioner": "metis_telegate", **res})
                            rows_sens.append({"family": fam, "circuit": label, "n_qubits": n_q, "partitioner": "compute_cut", **res_g})
                            sens_count_by_fam[fam] += 1
                except Exception:
                    pass
        except Exception:
            continue

    print(f"Evaluated {len(rows_main)} circuits (metis_telegate) and {len(rows_sens)//2} paired sensitivity circuits in {time.time() - t1:.1f}s")

    if rows_main:
        csv_path = os.path.join(RESULTS_DIR, "hdh_sweep_6qpu.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_main[0].keys()))
            w.writeheader()
            w.writerows(rows_main)
        print(f"Saved: {csv_path}")

    if rows_sens:
        sens_path = os.path.join(RESULTS_DIR, "hdh_partitioner_sensitivity.csv")
        with open(sens_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_sens[0].keys()))
            w.writeheader()
            w.writerows(rows_sens)
        print(f"Saved: {sens_path}")

    print("\n" + "=" * 128)
    print("FAIR PER-FAMILY SUMMARY (6 QPUs, m=2, F_link=0.99 | GHZ uncond=0.9547, GHZ r=1 dist=0.9847)")
    print("=" * 128)
    print(
        f"{'Family':22s} | {'N':>3s} | {'r=2%':>5s} {'r=3%':>5s} | {'UniqM':>5s} | "
        f"{'EbitRat':>7s} | {'AME Unc':>7s} {'AME Her':>7s} {'AME r=2':>7s} | {'GHZ Fair':>8s} {'Ring Unc':>8s}"
    )
    print("-" * 128)
    for fam in ("mqt", "quipper", "qgen", "bloated", "randomfromgraphqiskit", "randomqiskit"):
        rs = by_fam_rows.get(fam, [])
        if not rs:
            continue
        r2_rows = [r for r in rs if r["n_r2"] > 0]
        r2_f = statistics.mean(r["ame_f_r2_heralded"] for r in r2_rows) if r2_rows else 0.0
        print(
            f"{fam:22s} | {len(rs):3d} | {statistics.mean(r['pct_r_eq_2'] for r in rs):4.1f}% "
            f"{statistics.mean(r['pct_r_gt_2'] for r in rs):4.1f}% | "
            f"{statistics.mean(r['uniq_matchings'] for r in rs):5.1f} | "
            f"{statistics.mean(r['ebit_overhead_vs_indep_ghz'] for r in rs):6.2f}x | "
            f"{statistics.mean(r['ame_f_uncond'] for r in rs):7.4f} "
            f"{statistics.mean(r['ame_f_heralded'] for r in rs):7.4f} "
            f"{r2_f:7.4f} | "
            f"{statistics.mean(r['ghz_f_distilled_fair'] for r in rs):8.4f} "
            f"{statistics.mean(r['ring_f_uncond'] for r in rs):8.4f}"
        )
    print("-" * 128)
    r2_all = [r for r in rows_main if r["n_r2"] > 0]
    r2_beat = sum(1 for r in r2_all if r["ame_f_r2_heralded"] > r["ghz_f"])
    print(
        f"{'OVERALL MEAN':22s} | {len(rows_main):3d} | {statistics.mean(r['pct_r_eq_2'] for r in rows_main):4.1f}% "
        f"{statistics.mean(r['pct_r_gt_2'] for r in rows_main):4.1f}% | "
        f"{statistics.mean(r['uniq_matchings'] for r in rows_main):5.1f} | "
        f"{statistics.mean(r['ebit_overhead_vs_indep_ghz'] for r in rows_main):6.2f}x | "
        f"{statistics.mean(r['ame_f_uncond'] for r in rows_main):7.4f} "
        f"{statistics.mean(r['ame_f_heralded'] for r in rows_main):7.4f} "
        f"{statistics.mean(r['ame_f_r2_heralded'] for r in r2_all):7.4f} | "
        f"{statistics.mean(r['ghz_f_distilled_fair'] for r in rows_main):8.4f} "
        f"{statistics.mean(r['ring_f_uncond'] for r in rows_main):8.4f}"
    )
    print(f"r=2 SATURATION BOUNDARY (zero spare GHZ copies): AME(6,4) heralding beats GHZ(6,4) on {r2_beat}/{len(r2_all)} circuits with r=2 layers!")
    tot_he = sum(r["cut_he_total"] for r in rows_main)
    tot_he3 = sum(r["cut_he_k_ge_3"] for r in rows_main)
    circ_he3 = sum(1 for r in rows_main if r["cut_he_k_ge_3"] > 0)
    print(f"MULTI-QPU CUT HYPEREDGES (k >= 3): {tot_he3}/{tot_he} ({100.0*tot_he3/max(1,tot_he):.2f}%) across {circ_he3}/{len(rows_main)} circuits.")

    # Trace-driven causal discrete-event evaluation on top dense real circuits (bridging Sec 6.2 & 6.3)
    dense_cands = sorted(
        [r for r in rows_main if r["n_rounds"] >= 20 and r["pct_r_gt_2"] > 0],
        key=lambda r: (r["pct_r_gt_2"], r["pct_r_eq_2"]),
        reverse=True,
    )
    trace_rows = []
    # Pick top 2 dense MQT + top 2 dense RandomQiskit + top 1 dense RandomFromGraphQiskit
    picked_keys = []
    for fam_target, limit in (("mqt", 2), ("randomqiskit", 2), ("randomfromgraphqiskit", 1)):
        cnt = 0
        for r in dense_cands:
            if r["family"] == fam_target and cnt < limit:
                picked_keys.append((r["family"], r["circuit"], r["n_rounds"], r["pct_r_eq_2"], r["pct_r_gt_2"]))
                cnt += 1
    cfg_trace = HardwareConfig(
        n_qpus=6, m_comm_qubits=2, q_data_per_qpu=6,
        p_gen=0.05, t_coh_comm=3000.0, t_coh_data=3000.0,
        f_link=0.99, prep_protocol="A", eps_2q_hub=1e-3,
        scheduling_mode="causal",
    )
    print("\n" + "=" * 116)
    print("TRACE-DRIVEN CAUSAL DISCRETE-EVENT SIMULATION (Top 5 Dense Real Circuits, Proto A, T_coh=3000, q_data=6, eps_2q=1e-3)")
    print("=" * 116)
    for fam, circ, n_rd, p2, p3 in picked_keys:
        tr = saved_traces[f"{fam}:{circ}"]
        n_trials = max(10, 600 // len(tr))
        res_tr = simulate_circuit_trace_policies(tr, cfg_trace, n_trials=n_trials, seed=2026)
        trow = {
            "family": fam, "circuit": circ, "n_rounds": n_rd,
            "pct_r2": round(p2, 1), "pct_r3": round(p3, 1),
            "ame_feff": round(res_tr["ame_buffer"].avg_effective_round_fidelity, 4),
            "ame_se": round(res_tr["ame_buffer"].se_effective_round_fidelity, 4),
            "ring_feff": round(res_tr["ring_c6"].avg_effective_round_fidelity, 4),
            "ghz_feff": round(res_tr["ghz_buffer"].avg_effective_round_fidelity, 4),
            "static_feff": round(res_tr["static_bell"].avg_effective_round_fidelity, 4),
            "reactive_feff": round(res_tr["reactive_star"].avg_effective_round_fidelity, 4),
            "ame_lat": round(res_tr["ame_buffer"].avg_online_latency_slots, 2),
            "ghz_lat": round(res_tr["ghz_buffer"].avg_online_latency_slots, 2),
            "reac_lat": round(res_tr["reactive_star"].avg_online_latency_slots, 2),
        }
        trace_rows.append(trow)
        print(
            f"  {fam:21s} {circ:24s} (r2={p2:4.1f}%, r3={p3:4.1f}%) | "
            f"Ring={trow['ring_feff']:.4f} GHZ={trow['ghz_feff']:.4f} AME={trow['ame_feff']:.4f} "
            f"Stat={trow['static_feff']:.4f} Reac={trow['reactive_feff']:.4f}"
        )
    if trace_rows:
        tr_csv = os.path.join(RESULTS_DIR, "trace_driven_6qpu.csv")
        with open(tr_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
            w.writeheader()
            w.writerows(trace_rows)
        print(f"Saved: {tr_csv}")

    if rows_sens:
        print("\n" + "=" * 96)
        print(f"PARTITIONER SENSITIVITY ({len(rows_sens)//2} matched circuits across all 6 families)")
        print("=" * 96)
        for pname in ("metis_telegate", "compute_cut"):
            sub = [r for r in rows_sens if r["partitioner"] == pname]
            r2s = [r for r in sub if r["n_r2"] > 0]
            print(
                f"  {pname:16s} | mean r=3={statistics.mean(r['pct_r_gt_2'] for r in sub):4.1f}% | "
                f"mean UniqM={statistics.mean(r['uniq_matchings'] for r in sub):4.1f} | "
                f"AME Her={statistics.mean(r['ame_f_heralded'] for r in sub):.4f} | "
                f"AME r=2={statistics.mean(r['ame_f_r2_heralded'] for r in r2s):.4f} | "
                f"GHZ Fair={statistics.mean(r['ghz_f_distilled_fair'] for r in sub):.4f} | "
                f"Ring={statistics.mean(r['ring_f_uncond'] for r in sub):.4f}"
            )


if __name__ == "__main__":
    main()
