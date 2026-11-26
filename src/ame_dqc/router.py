"""
Trace-Orthogonality Algebraic Router & Minimum-Weight Witness Optimizer (Theorem 3).

Given an MDS CSS AME(n, 2^m) bundle and a target perfect matching M = {(u_1, v_1), ..., (u_t, v_t)},
solves:
    Tr_{F_{2^m}/F_2}( alpha_k * (M_{UV})_{k, j} * beta_j ) = delta_{k, j}
and converts (U, V, alpha, beta) into an exact schedule of n*(m-1) local single-QPU CSS Pauli
measurements, optionally optimizing over all orientations and global F_{2^m}* rescalings to
minimize lifted stabilizer Pauli weight (maximizing noisy Bell-pair fidelity).
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from ame_dqc.codes import MDSCodeBundle
from ame_dqc.gf2 import GF2m, rref_systematic_block
from ame_dqc.stabilizer import Pauli

Matching = Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class RoutingSchedule:
    """Concrete single-QPU LOCC partial-CSS extraction schedule for a target matching."""
    matching: Matching
    U: Tuple[int, ...]
    V: Tuple[int, ...]
    alpha: Tuple[int, ...]
    beta: Tuple[int, ...]
    measured_paulis: Tuple[Pauli, ...]
    # Exact lifted stabilizer weights per pair: ((w_X, w_Z, w_XZ), ...)
    lifted_weights: Tuple[Tuple[int, int, int], ...]

    @property
    def total_weight_sum(self) -> int:
        return sum(sum(w) for w in self.lifted_weights)


def generate_matchings(n: int, r: int) -> List[Matching]:
    """Generate all sets of r vertex-disjoint unordered pairs from {0, ..., n-1}."""
    res: List[Matching] = []

    def backtrack(start_v: int, current: List[Tuple[int, int]], used_mask: int) -> None:
        if len(current) == r:
            res.append(tuple(current))
            return
        for u in range(start_v, n):
            if (used_mask >> u) & 1:
                continue
            for v in range(u + 1, n):
                if (used_mask >> v) & 1:
                    continue
                current.append((u, v))
                backtrack(u + 1, current, used_mask | (1 << u) | (1 << v))
                current.pop()

    backtrack(0, [], 0)
    return res


def _independent_hyperplane_basis(F: GF2m, ortho_vec: int) -> List[int]:
    """Return m-1 linearly independent nonzero vectors in F_2^m orthogonal to `ortho_vec`."""
    # Find any pivot bit where ortho_vec has a 1
    m = F.m
    piv = (ortho_vec & -ortho_vec).bit_length() - 1
    basis = []
    for b in range(m):
        if b == piv:
            continue
        vec = 1 << b
        if (ortho_vec >> b) & 1:
            vec |= 1 << piv
        basis.append(vec)
    assert len(basis) == m - 1
    return basis


def _build_schedule_from_solution(
    bundle: MDSCodeBundle,
    matching: Matching,
    U: Tuple[int, ...],
    V: Tuple[int, ...],
    M_uv: Sequence[Sequence[int]],
    alpha: Tuple[int, ...],
    beta: Tuple[int, ...],
) -> RoutingSchedule:
    """Compile (U, V, alpha, beta) into exact local CSS Pauli measurements + analytical lifted weights."""
    F = bundle.field
    m = bundle.m
    t = len(matching)

    meas_ops: List[Pauli] = []
    for j, u in enumerate(U):
        b_dual = F.to_dual_basis(beta[j])
        for x in _independent_hyperplane_basis(F, b_dual):
            meas_ops.append((x << (m * u), 0))
    for k, v in enumerate(V):
        for z in _independent_hyperplane_basis(F, alpha[k]):
            meas_ops.append((0, z << (m * v)))

    # Analytical lifted Pauli weights directly from systematic generator & dual check matrices!
    lifted_ws: List[Tuple[int, int, int]] = []
    for k in range(t):
        wx = alpha[k].bit_count() + sum(F.mul(alpha[k], M_uv[k][j]).bit_count() for j in range(t))
        b_dual_k = F.to_dual_basis(beta[k])
        wz = b_dual_k.bit_count() + sum(
            F.to_dual_basis(F.mul(beta[k], M_uv[r][k])).bit_count() for r in range(t)
        )
        wxz = 0
        for j in range(t):
            xu = F.mul(alpha[k], M_uv[k][j])
            zu = b_dual_k if j == k else 0
            wxz += (xu | zu).bit_count()
        for r in range(t):
            xv = alpha[k] if r == k else 0
            zv = F.to_dual_basis(F.mul(beta[k], M_uv[r][k]))
            wxz += (xv | zv).bit_count()
        lifted_ws.append(tuple(sorted((wx, wz, wxz))))  # type: ignore[arg-type]

    return RoutingSchedule(
        matching=matching,
        U=U,
        V=V,
        alpha=alpha,
        beta=beta,
        measured_paulis=tuple(meas_ops),
        lifted_weights=tuple(lifted_ws),
    )


def solve_matching_trace_orthogonality(
    bundle: MDSCodeBundle,
    matching: Matching,
    max_orientations: Optional[int] = None,
    max_alpha_trials: Optional[int] = None,
    seed: int = 42,
) -> Optional[RoutingSchedule]:
    """
    Find a valid single-QPU partial-CSS extraction schedule for perfect matching `matching`
    using Theorem 3 (Trace-Orthogonality Duality).
    """
    F = bundle.field
    G = bundle.generator
    t = len(matching)
    q = F.q
    if t != bundle.n // 2:
        raise ValueError(f"Expected a perfect matching of size {bundle.n // 2}, got {t}")

    rng = random.Random(seed)
    all_orients = list(range(1 << (t - 1)))
    if max_orientations is not None and len(all_orients) > max_orientations:
        rng.shuffle(all_orients)
        all_orients = all_orients[:max_orientations]

    total_alphas = (q - 1) ** (t - 1)
    exhaustive = max_alpha_trials is None or total_alphas <= max_alpha_trials

    for orient in all_orients:
        U_list = [matching[0][0]]
        V_list = [matching[0][1]]
        for k in range(1, t):
            if (orient >> (k - 1)) & 1:
                U_list.append(matching[k][1])
                V_list.append(matching[k][0])
            else:
                U_list.append(matching[k][0])
                V_list.append(matching[k][1])
        U, V = tuple(U_list), tuple(V_list)
        M_uv = rref_systematic_block(F, G, V, U)
        if M_uv is None:
            continue

        if exhaustive:
            alpha_iter = ((1,) + rest for rest in itertools.product(range(1, q), repeat=t - 1))
        else:
            alpha_iter = (
                (1,) + tuple(rng.randint(1, q - 1) for _ in range(t - 1))
                for _ in range(max_alpha_trials or 5000)
            )

        for alpha in alpha_iter:
            betas: List[int] = []
            ok_all = True
            for j in range(t):
                col = [F.mul(alpha[k], M_uv[k][j]) for k in range(t)]
                found_b = 0
                for b in range(1, q):
                    if all(F.trace(F.mul(col[k], b)) == (1 if k == j else 0) for k in range(t)):
                        found_b = b
                        break
                if not found_b:
                    ok_all = False
                    break
                betas.append(found_b)
            if ok_all:
                return _build_schedule_from_solution(bundle, matching, U, V, M_uv, alpha, tuple(betas))
    return None


def optimize_matching_witness(
    bundle: MDSCodeBundle,
    matching: Matching,
    include_global_rescaling: bool = True,
    max_orientations: Optional[int] = None,
    max_alpha_trials: Optional[int] = None,
    seed: int = 42,
) -> Optional[RoutingSchedule]:
    """
    Search over orientations, Trace-Orthogonality solutions, and global F_{2^m}* rescalings
    (alpha -> c*alpha, beta -> c^{-1}*beta) to find the MINIMUM lifted Pauli-weight schedule
    (maximizing Bell fidelity under depolarizing link noise).
    """
    F = bundle.field
    G = bundle.generator
    t = len(matching)
    q = F.q

    rng = random.Random(seed)
    all_orients = list(range(1 << (t - 1)))
    if max_orientations is not None and len(all_orients) > max_orientations:
        rng.shuffle(all_orients)
        all_orients = all_orients[:max_orientations]

    total_alphas = (q - 1) ** (t - 1)
    exhaustive = max_alpha_trials is None or total_alphas <= max_alpha_trials
    scales = list(range(1, q)) if include_global_rescaling else [1]

    best: Optional[RoutingSchedule] = None

    for orient in all_orients:
        U_list = [matching[0][0]]
        V_list = [matching[0][1]]
        for k in range(1, t):
            if (orient >> (k - 1)) & 1:
                U_list.append(matching[k][1])
                V_list.append(matching[k][0])
            else:
                U_list.append(matching[k][0])
                V_list.append(matching[k][1])
        U, V = tuple(U_list), tuple(V_list)
        M_uv = rref_systematic_block(F, G, V, U)
        if M_uv is None:
            continue

        if exhaustive:
            alpha_iter = ((1,) + rest for rest in itertools.product(range(1, q), repeat=t - 1))
        else:
            alpha_iter = (
                (1,) + tuple(rng.randint(1, q - 1) for _ in range(t - 1))
                for _ in range(max_alpha_trials or 2000)
            )

        for alpha in alpha_iter:
            beta_opts: List[List[int]] = []
            ok_all = True
            for j in range(t):
                col = [F.mul(alpha[k], M_uv[k][j]) for k in range(t)]
                bs = [
                    b for b in range(1, q)
                    if all(F.trace(F.mul(col[k], b)) == (1 if k == j else 0) for k in range(t))
                ]
                if not bs:
                    ok_all = False
                    break
                beta_opts.append(bs)
            if not ok_all:
                continue
            for beta in itertools.product(*beta_opts):
                for c in scales:
                    c_inv = F.inv(c)
                    sc_a = tuple(F.mul(c, a) for a in alpha)
                    sc_b = tuple(F.mul(c_inv, b) for b in beta)
                    sched = _build_schedule_from_solution(bundle, matching, U, V, M_uv, sc_a, sc_b)
                    if best is None or sched.total_weight_sum < best.total_weight_sum:
                        best = sched
    return best


def verify_matching_schedule(bundle: MDSCodeBundle, schedule: RoutingSchedule) -> bool:
    """Independently verify on the full binary StabilizerState that `schedule` extracts all t Bell pairs."""
    st = bundle.state.measure_paulis(schedule.measured_paulis)
    m = bundle.m
    for u, v in schedule.matching:
        if st.party_entropy([u], m) != 1 or st.party_entropy([u, v], m) != 0:
            return False
    return True


def solve_matching_alternating(
    bundle: MDSCodeBundle,
    matching: Matching,
    max_restarts: int = 200,
    max_iters: int = 25,
    max_orientations: int = 12,
    seed: int = 0,
) -> Optional[RoutingSchedule]:
    """
    Fast polynomial-time alternating bilinear solver for Theorem 3:
        Tr_{F_{2^m}/F_2}( alpha_k * (M_{UV})_{k, j} * beta_j ) = delta_{k, j}.

    Alternates exact column-wise optimization over `beta` (for fixed `alpha`) and
    row-wise optimization over `alpha` (for fixed `beta`), scaling smoothly to 48–56 qubit
    AME(12, 16) and AME(14, 16) states where exhaustive search is intractable.
    """
    F = bundle.field
    G = bundle.generator
    t = len(matching)
    q = F.q
    if t != bundle.n // 2:
        raise ValueError(f"Expected a perfect matching of size {bundle.n // 2}, got {t}")

    target_score = t * t
    rng = random.Random(seed)
    orients = list(range(1 << (t - 1)))
    if len(orients) > max_orientations:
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
                # Optimize beta columns given alpha
                betas: List[int] = []
                sc1 = 0
                for j in range(t):
                    col = [F.mul(alpha[k], M_uv[k][j]) for k in range(t)]
                    best_s = -1
                    best_bs: List[int] = []
                    for b in range(1, q):
                        sc = sum(1 for k in range(t) if F.trace(F.mul(col[k], b)) == (1 if k == j else 0))
                        if sc > best_s:
                            best_s = sc
                            best_bs = [b]
                        elif sc == best_s:
                            best_bs.append(b)
                    betas.append(rng.choice(best_bs))
                    sc1 += best_s
                beta_t = tuple(betas)
                if sc1 == target_score:
                    return _build_schedule_from_solution(bundle, matching, U, V, M_uv, alpha, beta_t)

                # Optimize alpha rows given beta
                alphas: List[int] = []
                sc2 = 0
                for k in range(t):
                    row = [F.mul(M_uv[k][j], beta_t[j]) for j in range(t)]
                    best_s = -1
                    best_as: List[int] = []
                    for a in range(1, q):
                        sc = sum(1 for j in range(t) if F.trace(F.mul(a, row[j])) == (1 if k == j else 0))
                        if sc > best_s:
                            best_s = sc
                            best_as = [a]
                        elif sc == best_s:
                            best_as.append(a)
                    alphas.append(rng.choice(best_as))
                    sc2 += best_s
                alpha = tuple(alphas)
                if sc2 == target_score:
                    return _build_schedule_from_solution(bundle, matching, U, V, M_uv, alpha, beta_t)
                if sc2 <= prev_sc:
                    stagnant += 1
                    if stagnant >= 4:
                        break
                else:
                    stagnant = 0
                prev_sc = sc2
    return None
