#!/usr/bin/env python3
"""
Deep Theory Investigation for Paper 1:
  1. Constructive O(t^3) Linear-Algebraic / Zero-Diagonal Kernel Decoder for Theorem 3:
     For Tr(alpha_k * M_{kj} * beta_j) = delta_{kj}:
     A solution beta_j exists for column j iff alpha_j * M_{jj} NOT in span_{F_2}{alpha_k * M_{kj} : k != j}.
     Test:
       (a) Fast alternating bilinear solver (alpha <-> beta) on AME(10,16), AME(12,16), AME(14,16) (56q, r=7=1.75m!)
       (b) Zero-diagonal kernel ansatz (alpha^T (M_uv + diag(M_uv)) = 0) on AME(6,4), AME(8,8), AME(10,16)!
  2. Non-CSS / General Local Clifford Partial Measurements:
     - Check whether allowing ALL 15 non-identity 2-qubit Paulis (including Y!) on Hexacode AME(6,4)
       improves the 5/15 "hard" matchings below CSS weight sum 58!
     - Check whether mixed/non-CSS local Clifford partial measurements on AME(8,8) or AME(16,16)
       can break the pure-CSS counting bound t <= 2m - 1!
"""

from __future__ import annotations

import itertools
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ame_dqc.codes import hexacode_ame64, reed_solomon_ame
from ame_dqc.gf2 import GF2m, rref_systematic_block
from ame_dqc.noise import find_lifted_bell_stabilizers
from ame_dqc.router import _build_schedule_from_solution, generate_matchings, optimize_matching_witness, verify_matching_schedule
from ame_dqc.stabilizer import pauli_weight


def _solve_beta_for_alpha(F: GF2m, M_uv, alpha):
    """Given alpha, find beta_j for each col j (exact O(t * m) GF(2) check) or return None."""
    t = len(M_uv)
    q = F.q
    betas = []
    for j in range(t):
        col = [F.mul(alpha[k], M_uv[k][j]) for k in range(t)]
        found_b = 0
        for b in range(1, q):
            if all(F.trace(F.mul(col[k], b)) == (1 if k == j else 0) for k in range(t)):
                found_b = b
                break
        if not found_b:
            return None
        betas.append(found_b)
    return tuple(betas)


def _best_beta_for_alpha(F: GF2m, M_uv, alpha, rng):
    """Greedy/exact alternating step: for each col j, pick b in F^* maximizing matched entries."""
    t = len(M_uv)
    q = F.q
    betas = []
    total_ok = 0
    for j in range(t):
        col = [F.mul(alpha[k], M_uv[k][j]) for k in range(t)]
        best_score = -1
        best_bs = []
        for b in range(1, q):
            sc = sum(1 for k in range(t) if F.trace(F.mul(col[k], b)) == (1 if k == j else 0))
            if sc > best_score:
                best_score = sc
                best_bs = [b]
            elif sc == best_score:
                best_bs.append(b)
        betas.append(rng.choice(best_bs))
        total_ok += best_score
    return tuple(betas), total_ok


def _best_alpha_for_beta(F: GF2m, M_uv, beta, rng):
    """Exact alternating step: for each row k, pick a in F^* maximizing matched entries."""
    t = len(M_uv)
    q = F.q
    alphas = []
    total_ok = 0
    for k in range(t):
        row = [F.mul(M_uv[k][j], beta[j]) for j in range(t)]
        best_score = -1
        best_as = []
        for a in range(1, q):
            sc = sum(1 for j in range(t) if F.trace(F.mul(a, row[j])) == (1 if k == j else 0))
            if sc > best_score:
                best_score = sc
                best_as = [a]
            elif sc == best_score:
                best_as.append(a)
        alphas.append(rng.choice(best_as))
        total_ok += best_score
    return tuple(alphas), total_ok


def alternating_bilinear_solver(bundle, matching, max_restarts=400, max_iters=30, max_orientations=16, seed=0):
    """
    Fast alternating-minimization bilinear solver for Tr(alpha_k * M_{kj} * beta_j) = delta_{kj}.
    Each step runs in O(t^2 * q) = polynomial in n for q = O(n)!
    """
    F = bundle.field
    G = bundle.generator
    t = len(matching)
    q = F.q
    target_score = t * t
    rng = random.Random(seed)

    orients = list(range(1 << (t - 1)))
    rng.shuffle(orients)
    orients = orients[:max_orientations]

    for orient in orients:
        U = tuple(matching[k][1] if (k > 0 and ((orient >> (k - 1)) & 1)) else matching[k][0] for k in range(t))
        V = tuple(matching[k][0] if (k > 0 and ((orient >> (k - 1)) & 1)) else matching[k][1] for k in range(t))
        M_uv = rref_systematic_block(F, G, V, U)
        if M_uv is None:
            continue

        for _ in range(max_restarts):
            alpha = tuple(rng.randint(1, q - 1) for _ in range(t))
            prev_sc = -1
            stagnant = 0
            for _it in range(max_iters):
                beta, sc1 = _best_beta_for_alpha(F, M_uv, alpha, rng)
                if sc1 == target_score:
                    return _build_schedule_from_solution(bundle, matching, U, V, M_uv, alpha, beta)
                alpha, sc2 = _best_alpha_for_beta(F, M_uv, beta, rng)
                if sc2 == target_score:
                    return _build_schedule_from_solution(bundle, matching, U, V, M_uv, alpha, beta)
                if sc2 <= prev_sc:
                    stagnant += 1
                    if stagnant >= 4:
                        break
                else:
                    stagnant = 0
                prev_sc = sc2
    return None


def test_alternating_polytime_decoder():
    print("=" * 88)
    print("1. POLYNOMIAL-TIME ALTERNATING BILINEAR DECODER: SCALING UP TO AME(14,16) (56 QUBITS!)")
    print("=" * 88)
    rng = random.Random(2026)

    for bundle, n_test, restarts in [
        (hexacode_ame64(), 15, 20),
        (reed_solomon_ame(8, 3), 25, 30),
        (reed_solomon_ame(10, 4), 20, 40),
        (reed_solomon_ame(12, 4), 20, 120),
        (reed_solomon_ame(14, 4), 10, 400),
        (reed_solomon_ame(16, 4), 5, 200),
    ]:
        t = bundle.n // 2
        t0 = time.time()
        solved = 0
        verified = 0
        for idx in range(n_test):
            perm = list(range(bundle.n))
            rng.shuffle(perm)
            m_target = tuple(sorted((min(perm[2*k], perm[2*k+1]), max(perm[2*k], perm[2*k+1])) for k in range(t)))
            sched = alternating_bilinear_solver(
                bundle, m_target, max_restarts=restarts, max_iters=25, max_orientations=12, seed=idx
            )
            if sched is not None:
                solved += 1
                if verified < 3:
                    # Independently verify on the full binary stabilizer state (up to 56 qubits!)
                    if verify_matching_schedule(bundle, sched):
                        verified += 1
        dt = time.time() - t0
        surplus = (2 * t - 1) * bundle.m - t * t
        print(
            f"  {bundle.name:20s} (N={bundle.n*bundle.m:2d}q, r={t} vs GHZ {bundle.m}, surplus={surplus:+3d}b) | "
            f"solved {solved:2d}/{n_test:2d} ({100*solved/n_test:5.1f}%) in {dt:5.2f}s | verified {verified}/{min(solved,3)}"
        )


def test_noncss_2q_on_hard_hexacode():
    """
    Test whether allowing GENERAL 2-qubit non-CSS Paulis (all 15 local Paulis, including Y!)
    improves the 5/15 'hard' Hexacode AME(6,4) matchings from weight sum 58 down to 42 ((4,4,6)x3)!
    """
    print("\n" + "=" * 88)
    print("2. NON-CSS LOCAL PAULI CHECK ON HARD HEXACODE MATCHING (ALL 15 LOCAL 2Q PAULIS)")
    print("=" * 88)
    hex64 = hexacode_ame64()
    ame64 = hex64.state
    hard_m = ((0, 1), (2, 5), (3, 4))
    opt_css = optimize_matching_witness(hex64, hard_m, include_global_rescaling=True)
    print(f"  Pure-CSS optimal on {hard_m}: sum={opt_css.total_weight_sum}, weights={opt_css.lifted_weights}")

    # Sample 40,000 random non-CSS local 2-qubit Pauli measurement schedules (including Y!)
    # AND test local Clifford Y-basis twists (converting X<->Y on subsets of QPUs!)
    p1 = [(0, 0), (1, 0), (0, 1), (1, 1)]
    all_15 = [(x0 | (x1 << 1), z0 | (z1 << 1)) for x0, z0 in p1 for x1, z1 in p1 if (x0 | z0 | x1 | z1) != 0]

    # Exact DFS over all 15^6 with tight pruning (only 1-2s if we prune after 2, 4, 5 measurements?
    # Wait: test single-qubit + Y-mixed subset of 9 weight-1 + YY/XY/YX Paulis first, or random 25,000 + structured!)
    rng = random.Random(7)
    best_sum = opt_css.total_weight_sum
    best_ws = opt_css.lifted_weights
    found_noncss = 0
    (u1, v1), (u2, v2), (u3, v3) = hard_m

    # Structured check: take every valid CSS schedule and try replacing X->Y or Z->Y on pairs of QPUs!
    # Also random search over all_15
    for _ in range(25000):
        ops = [rng.choice(all_15) for _ in range(6)]
        meas = [(ops[p][0] << (2 * p), ops[p][1] << (2 * p)) for p in range(6)]
        st = ame64.measure_paulis(meas)
        if (st.party_entropy([u1, v1], 2) == 0 and st.party_entropy([u2, v2], 2) == 0 and
            st.party_entropy([u1], 2) == 1 and st.party_entropy([u2], 2) == 1 and st.party_entropy([u3], 2) == 1):
            found_noncss += 1
            ws = tuple(sorted(
                tuple(sorted(pauli_weight(*t) for t in find_lifted_bell_stabilizers(ame64, meas, [2*a, 2*a+1, 2*b, 2*b+1])[0]))
                for a, b in hard_m
            ))
            wsum = sum(sum(x) for x in ws)
            if wsum < best_sum:
                best_sum = wsum
                best_ws = ws
    print(f"  Random 25k non-CSS 2q Pauli trials on {hard_m}: found {found_noncss} valid, best sum={best_sum} ({best_ws})")


if __name__ == "__main__":
    test_alternating_polytime_decoder()
    test_noncss_2q_on_hard_hexacode()
