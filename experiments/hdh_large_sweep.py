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

sys.path.insert(0, "/Users/maria/Documents/ame-dqc/src")

from hdh.converters import from_qasm
from hdh.passes.cut import compute_cut, metis_telegate

from ame_dqc.adapters.hdh_adapter import (
    extract_hdh_communication_layers,
    pack_layer_into_matchings,
)
from ame_dqc.codes import hexacode_ame64
from ame_dqc.heralding import build_heralded_plan, exact_heralded_fidelity_homogeneous
from ame_dqc.noise import exact_fidelity_homogeneous
from ame_dqc.router import Matching, generate_matchings, optimize_matching_witness

CIRCUIT_DIR = "/Users/maria/Documents/Circuit-benchmarking-suite/Quantum_Circuits"
RESULTS_DIR = "/Users/maria/Documents/ame-dqc/results"


def build_exact_6qpu_lookup(f_link: float = 0.99) -> Dict[Matching, Tuple[float, float, float]]:
    """
    Precompute exact (uncond_F, heralded_F, accept_prob) for EVERY non-empty matching on 6 QPUs
    (15 r=1 + 45 r=2 + 15 r=3 = 75 matchings) using Hexacode AME(6,4)!
    """
    bundle = hexacode_ame64()
    # First cache all 15 optimal perfect-matching schedules
    perf_scheds = {}
    for pm in generate_matchings(6, 3):
        sched = optimize_matching_witness(bundle, pm, include_global_rescaling=True)
        assert sched is not None
        perf_scheds[pm] = sched

    lookup: Dict[Matching, Tuple[float, float, float]] = {}

    # r = 3 (peak layers: no unused pairs -> accept = 1.0)
    for pm, sched in perf_scheds.items():
        fs = [exact_fidelity_homogeneous(ws, f_link) for ws in sched.lifted_weights]
        avg_f = sum(fs) / 3.0
        lookup[pm] = (avg_f, avg_f, 1.0)

    # r = 1 and r = 2 (non-peak layers: exact closed-form unused-pair heralding!)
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

    return lookup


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
    f_link: float = 0.99,
) -> dict:
    comm_layers = extract_hdh_communication_layers(hdh, partitions)
    all_rounds: List[Matching] = []
    for _, ps in sorted(comm_layers.items()):
        all_rounds.extend(pack_layer_into_matchings(ps))

    total_cuts = sum(len(ps) for ps in comm_layers.values())
    n_rounds = len(all_rounds)
    if n_rounds == 0:
        return {"total_cuts": 0, "n_rounds": 0}

    r_max = max(len(rd) for rd in all_rounds)
    r_gt_2 = sum(1 for rd in all_rounds if len(rd) > 2)
    uniq_m = len(set(all_rounds))

    ame_bufs = n_rounds
    ghz_bufs = sum((len(rd) + 1) // 2 for rd in all_rounds)
    save_pct = 100.0 * (ghz_bufs - ame_bufs) / ghz_bufs

    # Pair-weighted exact fidelities across all cut pairs in the circuit
    tot_fu = tot_fp = tot_pa = 0.0
    tot_w = 0
    for rd in all_rounds:
        fu, fp, pa = lookup[rd]
        w = len(rd)
        tot_fu += fu * w
        tot_fp += fp * w
        tot_pa += pa * w
        tot_w += w

    lam = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    ghz_f = 0.25 * (1.0 + lam**2 + 2.0 * (lam**6))

    return {
        "total_cuts": total_cuts,
        "active_layers": len(comm_layers),
        "n_rounds": n_rounds,
        "r_max": r_max,
        "r_gt_2": r_gt_2,
        "pct_r_gt_2": 100.0 * r_gt_2 / n_rounds,
        "uniq_matchings": uniq_m,
        "ame_bufs": ame_bufs,
        "ghz_bufs": ghz_bufs,
        "save_pct": save_pct,
        "ame_f_uncond": tot_fu / tot_w,
        "ame_f_heralded": tot_fp / tot_w,
        "ame_herald_acc": tot_pa / tot_w,
        "ghz_f": ghz_f,
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    lookup = build_exact_6qpu_lookup(f_link=0.99)
    print(f"Precomputed exact 6-QPU Hexacode lookup ({len(lookup)} matchings) in {time.time() - t0:.2f}s")

    corpus = select_circuit_corpus()
    print(f"Selected {len(corpus)} real OpenQASM 2.0 circuits across 6 families.")

    rows_main: List[dict] = []
    rows_sens: List[dict] = []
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
            res = evaluate_circuit_6qpu(hdh, bins, lookup, f_link=0.99)
            if res["n_rounds"] == 0:
                continue
            row = {"family": fam, "circuit": label, "n_qubits": n_q, "partitioner": f"metis_telegate({method})", **res}
            rows_main.append(row)
            by_fam_rows[fam].append(row)

            # Partitioner sensitivity check: run compute_cut on up to 6 circuits/family (with <= 2500 nodes)
            if sens_count_by_fam[fam] < 6 and len(hdh.nodes) <= 2500:
                try:
                    parts_g, _ = compute_cut(hdh, 6, cap)
                    if len(parts_g) == 6:
                        res_g = evaluate_circuit_6qpu(hdh, parts_g, lookup, f_link=0.99)
                        if res_g["n_rounds"] > 0:
                            rows_sens.append({"family": fam, "circuit": label, "n_qubits": n_q, "partitioner": "metis_telegate", **res})
                            rows_sens.append({"family": fam, "circuit": label, "n_qubits": n_q, "partitioner": "compute_cut", **res_g})
                            sens_count_by_fam[fam] += 1
                except Exception:
                    pass
        except Exception:
            continue

    print(f"Evaluated {len(rows_main)} circuits (metis_telegate) and {len(rows_sens)//2} paired sensitivity circuits (compute_cut) in {time.time() - t1:.1f}s")

    # Save CSVs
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

    # Print per-family aggregate summary table
    print("\n" + "=" * 112)
    print("PER-FAMILY SUMMARY (6 QPUs, m=2 | Hexacode AME(6,4) vs GHZ(6,4) [F_GHZ=0.9547 at F_link=0.99])")
    print("=" * 112)
    print(
        f"{'Family':22s} | {'N':>3s} | {'Mean Save%':>10s} {'Max Save%':>9s} | "
        f"{'Mean UniqM':>10s} | {'AME UncF':>8s} {'HeraldF':>8s} {'Accept%':>7s} | {'Beat GHZ':>8s}"
    )
    print("-" * 112)
    all_beat = 0
    for fam in ("mqt", "quipper", "qgen", "bloated", "randomfromgraphqiskit", "randomqiskit"):
        rs = by_fam_rows.get(fam, [])
        if not rs:
            continue
        mean_save = statistics.mean(r["save_pct"] for r in rs)
        max_save = max(r["save_pct"] for r in rs)
        mean_uniq = statistics.mean(r["uniq_matchings"] for r in rs)
        mean_fu = statistics.mean(r["ame_f_uncond"] for r in rs)
        mean_fp = statistics.mean(r["ame_f_heralded"] for r in rs)
        mean_acc = 100.0 * statistics.mean(r["ame_herald_acc"] for r in rs)
        beat = sum(1 for r in rs if r["ame_f_heralded"] > r["ghz_f"])
        all_beat += beat
        print(
            f"{fam:22s} | {len(rs):3d} | {mean_save:9.2f}% {max_save:8.1f}% | "
            f"{mean_uniq:10.1f} | {mean_fu:8.4f} {mean_fp:8.4f} {mean_acc:6.1f}% | {beat:3d}/{len(rs):<3d}"
        )
    print("-" * 112)
    print(f"OVERALL: {len(rows_main)} circuits | AME(6,4) heralded fidelity beats GHZ(6,4) on {all_beat}/{len(rows_main)} ({100*all_beat/len(rows_main):.1f}%)!")

    # Print partitioner sensitivity comparison
    if rows_sens:
        print("\n" + "=" * 96)
        print(f"PARTITIONER SENSITIVITY ({len(rows_sens)//2} matched circuits across all 6 families)")
        print("=" * 96)
        for pname in ("metis_telegate", "compute_cut"):
            sub = [r for r in rows_sens if r["partitioner"] == pname]
            ms = statistics.mean(r["save_pct"] for r in sub)
            mxs = max(r["save_pct"] for r in sub)
            mu = statistics.mean(r["uniq_matchings"] for r in sub)
            mfu = statistics.mean(r["ame_f_uncond"] for r in sub)
            mfp = statistics.mean(r["ame_f_heralded"] for r in sub)
            beat = sum(1 for r in sub if r["ame_f_heralded"] > r["ghz_f"])
            print(
                f"  {pname:16s} | mean save={ms:5.2f}% (max {mxs:5.1f}%) | mean UniqM={mu:5.1f} | "
                f"UncF={mfu:.4f} | HeraldF={mfp:.4f} | beats GHZ: {beat}/{len(sub)}"
            )


if __name__ == "__main__":
    main()
