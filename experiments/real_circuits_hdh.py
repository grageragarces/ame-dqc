#!/usr/bin/env python3
"""
Benchmark real OpenQASM 2.0 circuits across all 6 families in Circuit-benchmarking-suite
(Quipper, MQT Bench, QGen, Bloated, RandomFromGraphQiskit, RandomQiskit) using:
  - HDH (`from_qasm` + `metis_telegate` / `compute_cut`) to partition circuits across 6 and 8 QPUs
  - `ame_dqc.adapters.hdh_adapter` to extract temporal communication layers, pack them into
    simultaneous matching rounds, and compare:
      * Peak simultaneous pairs per round (r_max) & fraction of rounds with r > m (GHZ bottleneck!)
      * Distinct matching patterns (traffic dynamism — why static Bell allocation fails!)
      * AME(n, 2^m) vs GHZ(n, 2^m) Star-network buffers & ebits
      * Exact average extracted Bell fidelity at F_link = 0.99
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

# Allow running without an editable install of ame-dqc
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from hdh.converters import from_qasm
from hdh.passes.cut import compute_cut, metis_telegate

from ame_dqc.adapters.hdh_adapter import (
    evaluate_hdh_partition_with_ame,
    extract_hdh_communication_layers,
    pack_layer_into_matchings,
)
from ame_dqc.codes import hexacode_ame64, reed_solomon_ame

CIRCUIT_DIR = os.environ.get(
    "AME_DQC_CIRCUIT_DIR",
    str(REPO_ROOT.parent / "Circuit-benchmarking-suite" / "Quantum_Circuits"),
)


def pick_representative_circuits() -> list[tuple[str, str]]:
    """Select diverse real circuits spanning all 6 families (Quipper, MQT, QGen, Bloated, Random)."""
    all_files = sorted(f for f in os.listdir(CIRCUIT_DIR) if f.endswith(".qasm"))
    file_set = set(all_files)

    # First check what non-BV qgen families exist
    qgen_prefixes = {}
    for f in all_files:
        if f.startswith("monolithic__qgen__"):
            parts = f[:-5].split("__")
            nq = int(parts[-1]) if parts[-1].isdigit() else 0
            if 12 <= nq <= 24:
                base = "_".join(parts[2].split("_")[:2])
                qgen_prefixes.setdefault(base, f)

    wanted: list[tuple[str, str]] = [
        # Quipper (real algorithmic circuits beyond MQT Bench!)
        ("quipper/TriangleFind(7q)", "monolithic__quipper__TriangleFinding__7.qasm"),
        ("quipper/BWT(29q)", "monolithic__quipper__BWT__29.qasm"),
        # MQT Bench (diverse structured algorithms at 12-18q)
        ("mqt/qft(12q)", "monolithic__mqt__qft_indep_tket__12.qasm"),
        ("mqt/qft(18q)", "monolithic__mqt__qft_indep_tket__18.qasm"),
        ("mqt/qaoa(12q)", "monolithic__mqt__qaoa_indep_tket__12.qasm"),
        ("mqt/qaoa(18q)", "monolithic__mqt__qaoa_indep_tket__18.qasm"),
        ("mqt/portfolioqaoa(12q)", "monolithic__mqt__portfolioqaoa_indep_tket__12.qasm"),
        ("mqt/portfoliovqe(12q)", "monolithic__mqt__portfoliovqe_indep_tket__12.qasm"),
        ("mqt/vqe(12q)", "monolithic__mqt__vqe_indep_tket__12.qasm"),
        ("mqt/graphstate(12q)", "monolithic__mqt__graphstate_indep_tket__12.qasm"),
        ("mqt/ae(12q)", "monolithic__mqt__ae_indep_tket__12.qasm"),
        ("mqt/ghz(12q)", "monolithic__mqt__ghz_indep_tket__12.qasm"),
        ("mqt/grover-v(13q)", "monolithic__mqt__grover-v-chain_indep_tket__13.qasm"),
        ("mqt/groundstate(12q)", "monolithic__mqt__groundstate_medium_indep_tket__12.qasm"),
        # Bloated, RandomFromGraph, RandomQiskit
        ("bloated/d10(12q)", "monolithic__bloated__10__12.qasm"),
        ("bloated/d10(18q)", "monolithic__bloated__10__18.qasm"),
        ("randgraph/d10(12q)", "monolithic__randomfromgraphqiskit__10__12.qasm"),
        ("randgraph/d10(18q)", "monolithic__randomfromgraphqiskit__10__18.qasm"),
        ("randqiskit/d10(12q)", "monolithic__randomqiskit__10__12.qasm"),
        ("randqiskit/d10(18q)", "monolithic__randomqiskit__10__18.qasm"),
    ]
    # Add up to 3 distinct QGen families
    for base, fname in sorted(qgen_prefixes.items())[:3]:
        nq = fname[:-5].split("__")[-1]
        wanted.append((f"qgen/{base}({nq}q)", fname))

    return [(label, os.path.join(CIRCUIT_DIR, fname)) for label, fname in wanted if fname in file_set]


def partition_hdh(hdh, n_qpus: int):
    """Partition HDH across `n_qpus` using metis_telegate (wire-level) with fallback to compute_cut."""
    n_qubits = len({hdh.wire_of[nid] for nid in hdh.nodes if hdh.node_types.get(nid) == "q"})
    cap = math.ceil(n_qubits / n_qpus)
    try:
        bins, _, fits, _ = metis_telegate(hdh, n_qpus, cap)
        if len(bins) == n_qpus:
            return bins
    except Exception:
        pass
    partitions, _ = compute_cut(hdh, n_qpus, cap)
    return partitions


def run_benchmark(n_qpus: int) -> None:
    bundle = hexacode_ame64() if n_qpus == 6 else reed_solomon_ame(8, 3)
    m = bundle.m
    circuits = pick_representative_circuits()

    print("=" * 116)
    print(f"REAL CIRCUIT BENCHMARK VIA HDH ({n_qpus} QPUs, m={m} comm qubits/QPU | {bundle.name} vs GHZ({n_qpus},{1<<m}))")
    print("=" * 116)
    print(
        f"{'Circuit':24s} | {'Cuts':>5s} {'Lyrs':>4s} {'Rnds':>4s} | {'r_max':>5s} {'r>m':>5s} {'UniqM':>5s} | "
        f"{'AME Buf':>7s} {'GHZ Buf':>7s} {'Save%':>6s} | {'AME F99':>7s} {'HeraldF':>7s} {'GHZ F99':>7s}"
    )
    print("-" * 124)

    for label, path in circuits:
        # Skip 7q circuit on 8 QPUs
        if n_qpus == 8 and "(7q)" in label:
            continue
        t0 = time.time()
        try:
            # Guard very large QASM files (>300KB) so benchmark completes cleanly in seconds
            if os.path.getsize(path) > 350_000:
                print(f"{label:24s} | [skipped: {os.path.getsize(path)//1024}KB QASM]")
                continue
            hdh = from_qasm("file", path)
            partitions = partition_hdh(hdh, n_qpus)
            comm_layers = extract_hdh_communication_layers(hdh, partitions)
        except Exception as e:
            print(f"{label:24s} | [parse/part error: {type(e).__name__}: {str(e)[:45]}]")
            continue

        all_rounds = []
        for _, ps in sorted(comm_layers.items()):
            all_rounds.extend(pack_layer_into_matchings(ps))
        if not all_rounds:
            print(f"{label:24s} | {'0':>5s} {'0':>4s} {'0':>4s} | (no cross-QPU cuts)")
            continue

        r_max = max(len(rd) for rd in all_rounds)
        r_gt_m = sum(1 for rd in all_rounds if len(rd) > m)
        uniq_m = len(set(all_rounds))

        rep = evaluate_hdh_partition_with_ame(comm_layers, n_qpus=n_qpus, bundle=bundle, f_link=0.99)
        save_pct = 100.0 * (rep.ghz_buffers_needed - rep.ame_buffers_needed) / rep.ghz_buffers_needed if rep.ghz_buffers_needed else 0.0
        print(
            f"{label:24s} | {rep.total_cut_pairs:5d} {rep.n_communication_layers:4d} {rep.n_matching_rounds:4d} | "
            f"{r_max:5d} {r_gt_m:5d} {uniq_m:5d} | "
            f"{rep.ame_buffers_needed:7d} {rep.ghz_buffers_needed:7d} {save_pct:5.1f}% | "
            f"{rep.ame_avg_fidelity_99:7.4f} {rep.ame_heralded_fidelity_99:7.4f} {rep.ghz_avg_fidelity_99:7.4f}"
        )


if __name__ == "__main__":
    run_benchmark(6)
    print()
    run_benchmark(8)
