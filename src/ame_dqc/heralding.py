"""
Exact analytical heralded error detection on non-peak layers (r < n/2) via unused-pair
syndrome recycling in MDS CSS AME(n, 2^m) buffers.

Closed-form Pauli-channel Fourier theorem:
  Given logical Bell stabilizers (S_X, S_Z) and d independent pure-measurement detection
  checks (D_1, ..., D_d) in the original stabilizer group S:
    p_accept        = (1 / 2^d)       * sum_{D in <D_1..D_d>}         E[(-1)^{<E, D>}]
    p_accept_and_ok = (1 / (4 * 2^d)) * sum_{P in <S_X, S_Z, D_1..D_d>} E[(-1)^{<E, P>}]
    F_postselected  = p_accept_and_ok / p_accept

  Exact to machine precision (zero Monte Carlo error) for both homogeneous and
  heterogeneous Werner/depolarizing link models!
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ame_dqc.codes import MDSCodeBundle
from ame_dqc.noise import find_lifted_bell_stabilizers
from ame_dqc.router import Matching, RoutingSchedule, optimize_matching_witness
from ame_dqc.stabilizer import Pauli, StabilizerState, pauli_qpu_support, pauli_weight, symplectic_inner


@dataclass(frozen=True)
class HeraldedExtractionPlan:
    """Exact error-detecting measurement plan recycling unused pairs on non-peak layers (r < n/2)."""
    active_pairs: Matching
    unused_pairs: Matching
    unused_check_bases: Tuple[str, ...]
    measured_paulis: Tuple[Pauli, ...]
    # For each active pair: (S_X, S_Z) lifted stabilizers
    logical_pairs: Tuple[Tuple[Pauli, Pauli], ...]
    detection_checks: Tuple[Pauli, ...]


def extract_detection_checks(
    state: StabilizerState, measured_paulis: Sequence[Pauli]
) -> Tuple[Pauli, ...]:
    """Find a basis of S intersect <measured_paulis> (all independent free syndrome checks)."""
    N = state.N
    rows: List[int] = []
    for mx, mz in measured_paulis:
        r = 0
        for j, (gx, gz) in enumerate(state.gens):
            if symplectic_inner(mx, mz, gx, gz):
                r |= 1 << j
        rows.append(r)

    rref: List[int] = []
    pcols: List[int] = []
    for r in rows:
        x = r
        for row, pc in zip(rref, pcols):
            if (x >> pc) & 1:
                x ^= row
        if x:
            pc = x.bit_length() - 1
            rref = [row ^ x if ((row >> pc) & 1) else row for row in rref]
            rref.append(x)
            pcols.append(pc)

    pset = set(pcols)
    s_comm: List[Pauli] = []
    for fc in [c for c in range(N) if c not in pset]:
        coeff = 1 << fc
        for row, pc in zip(rref, pcols):
            if (row >> fc) & 1:
                coeff |= 1 << pc
        px = pz = 0
        for j in range(N):
            if (coeff >> j) & 1:
                px ^= state.gens[j][0]
                pz ^= state.gens[j][1]
        s_comm.append((px, pz))

    all_mask = (1 << N) - 1
    K, L = len(s_comm), len(measured_paulis)
    pivs: dict[int, Tuple[int, int]] = {}
    det_checks: List[Pauli] = []
    for idx in range(K + L):
        px, pz = s_comm[idx] if idx < K else measured_paulis[idx - K]
        vec = ((px & all_mask) << N) | (pz & all_mask)
        coeff = 1 << idx
        while vec:
            p = vec.bit_length() - 1
            if p in pivs:
                pv, pc = pivs[p]
                vec ^= pv
                coeff ^= pc
            else:
                pivs[p] = (vec, coeff)
                break
        else:
            sx = sz = 0
            for i in range(K):
                if (coeff >> i) & 1:
                    sx ^= s_comm[i][0]
                    sz ^= s_comm[i][1]
            if sx or sz:
                det_checks.append((sx, sz))
    return tuple(det_checks)


def _generate_pauli_subgroup(gens: Sequence[Pauli]) -> List[Pauli]:
    group: List[Pauli] = [(0, 0)]
    for gx, gz in gens:
        group.extend([(px ^ gx, pz ^ gz) for px, pz in group])
    return group


def exact_heralded_fidelity_homogeneous(
    s_x: Pauli,
    s_z: Pauli,
    det_checks: Sequence[Pauli],
    f_link: float,
) -> Tuple[float, float, float]:
    """
    Exact closed-form (unconditional_F, postselected_F, accept_prob) for a single active
    Bell pair under i.i.d. link fidelity `f_link`.
    """
    lam = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    s_xz = (s_x[0] ^ s_z[0], s_x[1] ^ s_z[1])
    f_uncond = 0.25 * (1.0 + lam ** pauli_weight(*s_x) + lam ** pauli_weight(*s_z) + lam ** pauli_weight(*s_xz))

    if not det_checks:
        return f_uncond, f_uncond, 1.0

    det_group = _generate_pauli_subgroup(det_checks)
    full_group = _generate_pauli_subgroup([s_x, s_z, *det_checks])

    sum_det = sum(lam ** pauli_weight(*p) for p in det_group)
    sum_full = sum(lam ** pauli_weight(*p) for p in full_group)

    p_accept = sum_det / len(det_group)
    f_postsel = (0.25 * sum_full) / sum_det
    return f_uncond, f_postsel, p_accept


def exact_heralded_fidelity_heterogeneous(
    s_x: Pauli,
    s_z: Pauli,
    det_checks: Sequence[Pauli],
    n: int,
    m: int,
    link_fidelities: Sequence[float],
) -> Tuple[float, float, float]:
    """Exact closed-form (unconditional_F, postselected_F, accept_prob) under per-QPU link fidelities."""
    lams = [1.0 - 4.0 * (1.0 - f) / 3.0 for f in link_fidelities]

    def expectation(p: Pauli) -> float:
        counts = pauli_qpu_support(p[0], p[1], n, m)
        prod = 1.0
        for idx, c in enumerate(counts):
            prod *= lams[idx] ** c
        return prod

    s_xz = (s_x[0] ^ s_z[0], s_x[1] ^ s_z[1])
    f_uncond = 0.25 * (1.0 + expectation(s_x) + expectation(s_z) + expectation(s_xz))
    if not det_checks:
        return f_uncond, f_uncond, 1.0

    det_group = _generate_pauli_subgroup(det_checks)
    full_group = _generate_pauli_subgroup([s_x, s_z, *det_checks])
    sum_det = sum(expectation(p) for p in det_group)
    sum_full = sum(expectation(p) for p in full_group)
    p_accept = sum_det / len(det_group)
    f_postsel = (0.25 * sum_full) / sum_det
    return f_uncond, f_postsel, p_accept


def build_heralded_plan(
    bundle: MDSCodeBundle,
    active_pairs: Matching,
    full_schedule: Optional[RoutingSchedule] = None,
    target_f_link: float = 0.95,
) -> HeraldedExtractionPlan:
    """
    Build the optimal unused-pair syndrome-recycling plan for a non-peak layer `active_pairs`
    (size r < n/2). Pads `active_pairs` to a full matching, solves for an optimal base schedule,
    and chooses Z or X parity measurements on each unused pair to maximize exact post-selected
    Bell fidelity across the active pairs!
    """
    n, m = bundle.n, bundle.m
    used = {v for pair in active_pairs for v in pair}
    unused_nodes = [p for p in range(n) if p not in used]
    unused_pairs = tuple((unused_nodes[i], unused_nodes[i + 1]) for i in range(0, len(unused_nodes), 2))
    full_matching: Matching = tuple(sorted(active_pairs + unused_pairs))

    if full_schedule is None:
        full_schedule = optimize_matching_witness(
            bundle,
            full_matching,
            include_global_rescaling=(n <= 6),
            max_alpha_trials=500 if n >= 8 else None,
        )
        if full_schedule is None:
            raise RuntimeError(f"No routing schedule found for {full_matching}")

    state = bundle.state
    base_meas = list(full_schedule.measured_paulis)
    st_base = state.measure_paulis(base_meas)

    # For each unused pair (u, v), find valid surviving local Z and X measurement operators
    pair_opts: List[List[Tuple[str, List[Pauli]]]] = []
    for u, v in unused_pairs:
        opts_uv: List[Tuple[str, List[Pauli]]] = []
        for basis_type in ("Z", "X"):
            ops: List[Pauli] = []
            ok = True
            for p in (u, v):
                found_op: Optional[Pauli] = None
                for mask in range(1, 1 << m):
                    op = (mask << (m * p), 0) if basis_type == "X" else (0, mask << (m * p))
                    if any(symplectic_inner(*op, *bm) for bm in base_meas):
                        continue
                    if st_base.measure_pauli(*op).party_entropy([p], m) == 0:
                        found_op = op
                        break
                if found_op is None:
                    ok = False
                    break
                ops.append(found_op)
            if ok:
                opts_uv.append((basis_type, ops))
        pair_opts.append(opts_uv)

    # Optimize Z/X check basis choice across unused pairs using exact closed-form fidelity!
    best_avg_f = -1.0
    best_plan: Optional[HeraldedExtractionPlan] = None
    for choice in itertools.product(*pair_opts):
        extra = [op for _, ops in choice for op in ops]
        m_all = tuple(base_meas + extra)
        det_checks = extract_detection_checks(state, m_all)
        log_pairs: List[Tuple[Pauli, Pauli]] = []
        f_sum = 0.0
        for u, v in active_pairs:
            pqs = [m * u + q for q in range(m)] + [m * v + q for q in range(m)]
            (s1, s2, _), _ = find_lifted_bell_stabilizers(state, m_all, pqs)
            log_pairs.append((s1, s2))
            _, fps, _ = exact_heralded_fidelity_homogeneous(s1, s2, det_checks, target_f_link)
            f_sum += fps
        avg_f = f_sum / len(active_pairs)
        if avg_f > best_avg_f:
            best_avg_f = avg_f
            best_plan = HeraldedExtractionPlan(
                active_pairs=active_pairs,
                unused_pairs=unused_pairs,
                unused_check_bases=tuple(b for b, _ in choice),
                measured_paulis=m_all,
                logical_pairs=tuple(log_pairs),
                detection_checks=det_checks,
            )

    assert best_plan is not None
    return best_plan
