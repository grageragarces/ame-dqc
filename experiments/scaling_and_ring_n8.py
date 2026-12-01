#!/usr/bin/env python3
"""
Reproducible Table 2 & n >= 8 noisy scaling + Ring C_8^{otimes 3} comparison script.

Saves `results/scaling_table2_and_noisy.csv` with:
  - Exact Table 2 algebraic routing bit surplus, solve rates, and runtime (n=4..16)
  - Exact antipodal noisy Bell fidelity at F_link=0.99 (eps_2q=0 and eps_2q=1e-3)
    for MDS CSS AME(6,4), AME(8,8), AME(10,16), AME(12,16), AME(14,16)
  - Direct n=8 comparison of AME(8,8) vs. 2-uniform Ring C_8^{otimes 3} (24 hub CZs)
    on the maximally crossing antipodal matching ((0,4),(1,5),(2,6),(3,7)).
"""

from __future__ import annotations

import csv
import itertools
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ame_dqc.codes import hexacode_ame64, reed_solomon_ame, ring_baseline
from ame_dqc.heralding import build_heralded_plan, exact_heralded_fidelity_homogeneous
from ame_dqc.noise import (
    analyze_extracted_matching,
    css_encoding_cnots,
    exact_bell_fidelity_with_hub_noise,
    exact_fidelity_homogeneous,
)
from ame_dqc.router import (
    generate_matchings,
    optimize_matching_witness,
    solve_matching_alternating,
)

RESULTS_DIR = REPO_ROOT / "results"


def _active_cz_count(px: int, pz: int, czs: list[tuple[int, int]]) -> int:
    a = 0
    for u, v in reversed(czs):
        if (((px | pz) >> u) & 1) or (((px | pz) >> v) & 1):
            a += 1
        if (px >> u) & 1:
            pz ^= 1 << v
        if (px >> v) & 1:
            pz ^= 1 << u
    return a


def evaluate_ring_c8_cubed_antipodal(f_link: float = 0.99, eps_2q: float = 1e-3) -> dict:
    """
    Evaluate 2-uniform Ring C_8^{otimes 3} (24 qubits, 24 hub CZs) on the maximally
    crossing antipodal matching ((0,4),(1,5),(2,6),(3,7)):
      - Copies 0+1 (C_8^{otimes 2}) reduce via local Y measurements at QPUs {3,7} to
        C_6^{otimes 2} on {0,1,2,4,5,6}, then fuse via unrestricted 2Q Paulis for
        ((0,4),(1,5),(2,6)).
      - Copy 2 (single C_8) extracts (3,7) independently via optimal 1Q helper Paulis.
    """
    c8_2 = ring_baseline(8, 2)
    czs8_2 = [(2 * p + c, 2 * ((p + 1) % 8) + c) for c in range(2) for p in range(8)]
    czs8_1 = [(p, (p + 1) % 8) for p in range(8)]
    all_2q = tuple((x, z) for x in range(4) for z in range(4) if (x, z) != (0, 0))

    st_y = c8_2
    meas_y = []
    for h in (3, 7):
        for c in (0, 1):
            q = 2 * h + c
            l = (1 << q, 1 << q)
            st_y = st_y.measure_pauli(*l)
            meas_y.append(l)

    q6 = [0, 4, 1, 5, 2, 6]
    target3 = ((0, 4), (1, 5), (2, 6))
    lam_l = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    lam_g = 1.0 - 16.0 * eps_2q / 15.0

    # Exhaustively optimize over ALL valid schedules on the Y-reduced C_8^{otimes 2} (48 solutions)
    best_f3_0 = -1.0
    best_an3 = None
    n_valid_scheds = 0

    def dfs6(idx: int, st, chosen: list) -> None:
        nonlocal best_f3_0, best_an3, n_valid_scheds
        if idx == 6:
            if all(st.party_entropy(pair, 2) == 0 and st.party_entropy([pair[0]], 2) == 1 for pair in target3):
                n_valid_scheds += 1
                an = analyze_extracted_matching(c8_2, 8, 2, tuple(meas_y + chosen), target3)
                f_avg = sum(exact_fidelity_homogeneous(a.weights, f_link) for a in an) / 3.0
                if f_avg > best_f3_0 + 1e-12:
                    best_f3_0 = f_avg
                    best_an3 = an
            return
        if idx == 2 and (st.party_entropy((0, 4), 2) > 4 or st.party_entropy([0], 2) < 1):
            return
        if idx == 4 and (
            st.party_entropy((0, 4), 2) > 2
            or st.party_entropy((1, 5), 2) > 2
            or st.party_entropy([1], 2) < 1
        ):
            return
        qpu = q6[idx]
        for op in all_2q:
            l = (op[0] << (2 * qpu), op[1] << (2 * qpu))
            nxt = st.measure_pauli(*l)
            chosen.append(l)
            dfs6(idx + 1, nxt, chosen)
            chosen.pop()

    dfs6(0, st_y, [])
    assert best_an3 is not None
    an3 = best_an3

    f3_0 = [exact_fidelity_homogeneous(a.weights, f_link) for a in an3]
    f3_g = []
    for a in an3:
        tot = 1.0
        for px, pz in a.lifted_triple:
            tot += (lam_l ** (px | pz).bit_count()) * (lam_g ** _active_cz_count(px, pz, czs8_2))
        f3_g.append(0.25 * tot)

    # 4th pair (3,7) on single C_8
    c8_1 = ring_baseline(8, 1)
    p1 = [(1, 0), (0, 1), (1, 1)]
    best_p4 = (-1.0, -1.0, (0, 0, 0))
    for ops in itertools.product(p1, repeat=6):
        st = c8_1
        ms = []
        for q, op in zip([0, 1, 2, 4, 5, 6], ops):
            l = (op[0] << q, op[1] << q)
            st = st.measure_pauli(*l)
            ms.append(l)
        if st.party_entropy([3, 7], 1) == 0 and st.party_entropy([3], 1) == 1:
            a4 = analyze_extracted_matching(c8_1, 8, 1, tuple(ms), ((3, 7),))[0]
            f4_0 = exact_fidelity_homogeneous(a4.weights, f_link)
            tot = 1.0
            for px, pz in a4.lifted_triple:
                tot += (lam_l ** (px | pz).bit_count()) * (lam_g ** _active_cz_count(px, pz, czs8_1))
            f4_g = 0.25 * tot
            if f4_g > best_p4[1]:
                best_p4 = (f4_0, f4_g, a4.weights)

    avg_wsum = (sum(sum(a.weights) for a in an3) + sum(best_p4[2])) / 4.0
    return {
        "state": "Ring_C8^3",
        "n_qpus": 8,
        "m": 3,
        "N_qubits": 24,
        "r_pairs": 4,
        "hub_2q_gates": 24,
        "bit_surplus": "N/A",
        "antipodal_avg_wsum": round(avg_wsum, 2),
        "antipodal_f_eps0": round((sum(f3_0) + best_p4[0]) / 4.0, 4),
        "antipodal_f_eps1e3": round((sum(f3_g) + best_p4[1]) / 4.0, 4),
        "fused3_f_eps0": round(sum(f3_0) / 3.0, 4),
        "fused3_f_eps1e3": round(sum(f3_g) / 3.0, 4),
        "solve_ms": 0.0,
    }


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    configs = [
        ("AME(6,4)", 6, 2),
        ("AME(8,8)", 8, 3),
        ("AME(10,16)", 10, 4),
        ("AME(12,16)", 12, 4),
        ("AME(14,16)", 14, 4),
    ]
    for label, n, m in configs:
        b = hexacode_ame64() if (n, m) == (6, 2) else reed_solomon_ame(n, m)
        cnots = css_encoding_cnots(b.state)
        t = n // 2
        surplus = (2 * t - 1) * m - t * t
        anti = tuple((i, i + t) for i in range(t))
        t0 = time.perf_counter()
        if n == 6:
            sc = optimize_matching_witness(b, anti, include_global_rescaling=True)
        elif n == 8:
            sc = optimize_matching_witness(b, anti, include_global_rescaling=False, max_alpha_trials=300)
        else:
            sc = solve_matching_alternating(b, anti, max_restarts=150, seed=42)
        dt_ms = 1000.0 * (time.perf_counter() - t0)
        assert sc is not None
        an = analyze_extracted_matching(b.state, n, m, sc.measured_paulis, anti)
        f0 = sum(exact_fidelity_homogeneous(a.weights, 0.99) for a in an) / t
        f1 = sum(exact_bell_fidelity_with_hub_noise(a.lifted_triple, cnots, 0.99, 1e-3) for a in an) / t
        avg_w = sum(sum(a.weights) for a in an) / t
        rows.append({
            "state": label,
            "n_qpus": n,
            "m": m,
            "N_qubits": n * m,
            "r_pairs": t,
            "hub_2q_gates": len(cnots),
            "bit_surplus": surplus,
            "antipodal_avg_wsum": round(avg_w, 2),
            "antipodal_f_eps0": round(f0, 4),
            "antipodal_f_eps1e3": round(f1, 4),
            "fused3_f_eps0": "",
            "fused3_f_eps1e3": "",
            "solve_ms": round(dt_ms, 1),
        })

    rows.append(evaluate_ring_c8_cubed_antipodal(f_link=0.99, eps_2q=1e-3))

    out_csv = RESULTS_DIR / "scaling_table2_and_noisy.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved: {out_csv}")
    for r in rows:
        print(
            f"  {r['state']:10s} (N={r['N_qubits']:2d}, 2Q={r['hub_2q_gates']:3d}) | "
            f"wsum={r['antipodal_avg_wsum']:5.2f} | F(eps=0)={r['antipodal_f_eps0']:.4f} | "
            f"F(eps=1e-3)={r['antipodal_f_eps1e3']:.4f} | fused3={r['fused3_f_eps0']}/{r['fused3_f_eps1e3']}"
        )

    # Also save reproducible AME(8,8) 21-matching peak sample & 25-matching r=3 heralding sample
    b8 = reed_solomon_ame(8, 3)
    cnots8 = css_encoding_cnots(b8.state)
    m8_all = generate_matchings(8, 4)
    sample_m8 = [m8_all[i] for i in range(0, len(m8_all), 5)][:21]
    anti8 = ((0, 4), (1, 5), (2, 6), (3, 7))
    if anti8 not in sample_m8:
        sample_m8[0] = anti8
    peak8_rows = []
    for idx, pm in enumerate(sample_m8):
        sc = optimize_matching_witness(b8, pm, include_global_rescaling=False, max_alpha_trials=300)
        assert sc is not None
        an = analyze_extracted_matching(b8.state, 8, 3, sc.measured_paulis, pm)
        f0 = sum(exact_fidelity_homogeneous(a.weights, 0.99) for a in an) / 4.0
        f1 = sum(exact_bell_fidelity_with_hub_noise(a.lifted_triple, cnots8, 0.99, 1e-3) for a in an) / 4.0
        peak8_rows.append({"idx": idx, "matching": str(pm), "f_eps0": round(f0, 4), "f_eps1e3": round(f1, 4)})
    p8_csv = RESULTS_DIR / "ame88_21matching_sample.csv"
    with open(p8_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(peak8_rows[0].keys()))
        w.writeheader()
        w.writerows(peak8_rows)
    print(
        f"Saved: {p8_csv} | 21-avg F(eps=0)={sum(r['f_eps0'] for r in peak8_rows)/len(peak8_rows):.4f}, "
        f"F(eps=1e-3)={sum(r['f_eps1e3'] for r in peak8_rows)/len(peak8_rows):.4f}"
    )

    m8_r3 = generate_matchings(8, 3)
    step3 = max(1, len(m8_r3) // 25)
    sample_r3 = m8_r3[::step3][:25]
    her8_rows = []
    ghz8_f = exact_fidelity_homogeneous((2, 8, 8), 0.99)
    for idx, m3 in enumerate(sample_r3):
        used = {v for pair in m3 for v in pair}
        rem = [p for p in range(8) if p not in used]
        padded = tuple(sorted(m3 + ((rem[0], rem[1]),)))
        sc = optimize_matching_witness(b8, padded, include_global_rescaling=True, max_alpha_trials=120)
        assert sc is not None
        plan = build_heralded_plan(b8, m3, full_schedule=sc, target_f_link=0.99)
        fus, fps, pas = [], [], []
        for sx, sz in plan.logical_pairs:
            fu, fp, pa = exact_heralded_fidelity_homogeneous(sx, sz, plan.detection_checks, 0.99)
            fus.append(fu); fps.append(fp); pas.append(pa)
        her8_rows.append({
            "idx": idx, "matching": str(m3),
            "f_uncond": round(sum(fus)/3.0, 4), "f_heralded": round(sum(fps)/3.0, 4),
            "p_accept": round(sum(pas)/3.0, 4), "beats_ghz8": int((sum(fps)/3.0) > ghz8_f),
        })
    h8_csv = RESULTS_DIR / "ame88_r3_heralding_25sample.csv"
    with open(h8_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(her8_rows[0].keys()))
        w.writeheader()
        w.writerows(her8_rows)
    print(
        f"Saved: {h8_csv} | 25-avg uncond={sum(r['f_uncond'] for r in her8_rows)/25:.4f} -> "
        f"her={sum(r['f_heralded'] for r in her8_rows)/25:.4f} (acc={100*sum(r['p_accept'] for r in her8_rows)/25:.1f}%, "
        f"range={min(r['f_heralded'] for r in her8_rows):.4f}-{max(r['f_heralded'] for r in her8_rows):.4f}, "
        f"beats_ghz8={sum(r['beats_ghz8'] for r in her8_rows)}/25)"
    )


if __name__ == "__main__":
    main()
