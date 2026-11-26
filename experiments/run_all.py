#!/usr/bin/env python3
"""
One-command reproducible experiment suite for `ame-dqc`.
Reproduces all core theoretical & numerical tables:
  1. Theorem 1: Exact AME(n, 2^m) verification for MDS CSS constructions (n=4, 6, 8, 10)
  2. Theorem 3 (Gate 1): Trace-Orthogonality algebraic decoder coverage & scaling ceiling
  3. Gate 2: Exact noisy-link fidelity curves + witness optimization (Hexacode AME(6,4) vs GHZ & Ring)
  4. Topology preparation lower bounds (Star vs Line vs Ring)
  5. HDH synthetic multi-layer benchmark + Star-switched data-qubit phase diagram
"""

import random
import time

from ame_dqc import (
    ame52_c5,
    ame62_wheel,
    analyze_extracted_matching,
    double_state,
    exact_fidelity_homogeneous,
    generate_matchings,
    ghz_state,
    hexacode_ame64,
    optimize_matching_witness,
    reed_solomon_ame,
    ring_baseline,
    solve_matching_trace_orthogonality,
    topology_prep_lower_bounds,
    verify_ame,
    verify_matching_schedule,
)
from ame_dqc.adapters.hdh_adapter import evaluate_hdh_partition_with_ame
from experiments.phase_diagram import main as run_phase_diagram


def main() -> None:
    print("=" * 84)
    print("1. THEOREM 1: EXACT STABILIZER AME(n, 2^m) VERIFICATION")
    print("=" * 84)
    for label, st, n, m in [
        ("AME(5,2) [C_5]", ame52_c5(), 5, 1),
        ("AME(6,2) [W_6]", ame62_wheel(), 6, 1),
        ("AME(4,4) [RS F_4]", reed_solomon_ame(4, 2).state, 4, 2),
        ("AME(6,4) [Hexacode F_4]", hexacode_ame64().state, 6, 2),
        ("AME(6,2)^x2 [W_6^x2]", double_state(ame62_wheel(), 6, 2), 6, 2),
        ("AME(8,8) [RS F_8]", reed_solomon_ame(8, 3).state, 8, 3),
        ("AME(10,16) [RS F_16]", reed_solomon_ame(10, 4).state, 10, 4),
    ]:
        ok = verify_ame(st, n, m)
        print(f"  {label:28s} (n={n:2d}, m={m}, N={n*m:2d}q): {'EXACT AME' if ok else 'FAIL'}")

    print("\n" + "=" * 84)
    print("2. THEOREM 3 (GATE 1): TRACE-ORTHOGONALITY DECODER COVERAGE")
    print("=" * 84)
    for bundle, max_m in [
        (reed_solomon_ame(4, 2), None),
        (hexacode_ame64(), None),
        (reed_solomon_ame(8, 3), None),
        (reed_solomon_ame(10, 4), 15),
    ]:
        t0 = time.time()
        all_ms = generate_matchings(bundle.n, bundle.n // 2)
        test_ms = all_ms if max_m is None else random.Random(7).sample(all_ms, max_m)
        solved = 0
        verified = 0
        for idx, m_target in enumerate(test_ms):
            sched = solve_matching_trace_orthogonality(
                bundle, m_target, max_orientations=8, max_alpha_trials=2000
            )
            if sched is not None:
                solved += 1
                if idx < 15 and verify_matching_schedule(bundle, sched):
                    verified += 1
        dt = time.time() - t0
        print(
            f"  {bundle.name:24s} | solved {solved:3d} / {len(test_ms):3d} "
            f"({100*solved/len(test_ms):5.1f}%) in {dt:.2f}s | verified {verified}/{min(solved, 15)}"
        )

    print("\n" + "=" * 84)
    print("3. GATE 2: OPTIMAL WITNESS WEIGHTS & EXACT NOISY FIDELITY (n=6, m=2)")
    print("=" * 84)
    hex64 = hexacode_ame64()
    hist: dict[tuple, int] = {}
    for m_target in generate_matchings(6, 3):
        opt = optimize_matching_witness(hex64, m_target, include_global_rescaling=True)
        assert opt is not None
        key = tuple(sorted(opt.lifted_weights))
        hist[key] = hist.get(key, 0) + 1
    for prof, cnt in sorted(hist.items()):
        f99 = sum(exact_fidelity_homogeneous(w, 0.99) for w in prof) / 3.0
        f95 = sum(exact_fidelity_homogeneous(w, 0.95) for w in prof) / 3.0
        print(f"  Hexacode AME(6,4) | {cnt:2d}/15 matchings | weights={prof} | F(0.99)={f99:.4f} | F(0.95)={f95:.4f}")

    # GHZ(6,4) baseline (max r=2)
    ghz64 = ghz_state(6, 2)
    w_ghz = [(1 << (2 * p), 0) for p in [2, 3, 4, 5]] + [(1 << (2 * p + 1), 0) for p in [0, 1, 4, 5]]
    an_ghz = analyze_extracted_matching(ghz64, 6, 2, w_ghz, [(0, 1), (2, 3)])
    f99_g = exact_fidelity_homogeneous(an_ghz[0].weights, 0.99)
    f95_g = exact_fidelity_homogeneous(an_ghz[0].weights, 0.95)
    print(f"  GHZ(6,4) [r=2 max]| weights={an_ghz[0].weights} | F(0.99)={f99_g:.4f} | F(0.95)={f95_g:.4f}")

    print("\n" + "=" * 84)
    print("4. TOPOLOGY PREPARATION LOWER BOUNDS (EBITS)")
    print("=" * 84)
    print(f"  {'(n, m)':>8s} | {'Star AME':>8s} {'Star GHZ':>8s} | {'Line AME':>8s} {'Line GHZ':>8s} | {'Ring AME':>8s} {'Ring GHZ':>8s}")
    for n, m in [(4, 2), (6, 2), (8, 3), (12, 4), (16, 4)]:
        b = topology_prep_lower_bounds(n, m)
        print(
            f"  {str((n, m)):>8s} | {b['star_ame']:8d} {b['star_ghz']:8d} | "
            f"{b['line_ame_lb']:8d} {b['line_ghz']:8d} | {b['ring_ame_lb']:8d} {b['ring_ghz']:8d}"
        )

    print("\n" + "=" * 84)
    print("5. HDH ADAPTER DEMO: 10-LAYER DYNAMIC ALL-TO-ALL CIRCUIT CUT (6 QPUs)")
    print("=" * 84)
    rng = random.Random(99)
    all_15 = generate_matchings(6, 3)
    comm_layers = {t: list(rng.choice(all_15)) for t in range(10)}
    rep = evaluate_hdh_partition_with_ame(comm_layers, n_qpus=6, f_link=0.99)
    print(
        f"  10 layers ({rep.total_cut_pairs} cut pairs) -> AME buffers: {rep.ame_buffers_needed} "
        f"({rep.ame_star_ebits} star ebits, F(0.99)={rep.ame_avg_fidelity_99:.4f}) | "
        f"GHZ buffers: {rep.ghz_buffers_needed} ({rep.ghz_star_ebits} star ebits, F(0.99)={rep.ghz_avg_fidelity_99:.4f})"
    )

    print()
    run_phase_diagram()


if __name__ == "__main__":
    main()
