"""
Exact Pauli-frame noise propagation for extracted Bell pairs from noisy Star-prepared
stabilizer buffers (homogeneous and heterogeneous Werner/depolarizing link models).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

from ame_dqc.gf2 import gf2_rank
from ame_dqc.stabilizer import (
    Pauli,
    StabilizerState,
    pauli_qpu_support,
    pauli_weight,
    symplectic_inner,
)


@dataclass(frozen=True)
class LiftedBellAnalysis:
    pair: Tuple[int, int]
    lifted_triple: Tuple[Pauli, Pauli, Pauli]  # (S_X, S_Z, S_X * S_Z) in original stabilizer group
    weights: Tuple[int, int, int]
    free_detection_checks: int


def find_lifted_bell_stabilizers(
    state: StabilizerState,
    measured_paulis: Sequence[Pauli],
    pair_qubits: Sequence[int],
) -> Tuple[Tuple[Pauli, Pauli, Pauli], int]:
    """
    Exact GF(2) solver computing the lifted original stabilizers (S_X, S_Z, S_XZ)
    determining the Pauli-frame noise of an extracted Bell pair on `pair_qubits`,
    plus the count of free pure-measurement error-detection checks.
    """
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
    free_cols = [c for c in range(N) if c not in pset]
    s_comm_paulis: List[Pauli] = []
    for fc in free_cols:
        coeff = 1 << fc
        for row, pc in zip(rref, pcols):
            if (row >> fc) & 1:
                coeff |= 1 << pc
        px = pz = 0
        for j in range(N):
            if (coeff >> j) & 1:
                px ^= state.gens[j][0]
                pz ^= state.gens[j][1]
        s_comm_paulis.append((px, pz))

    pair_mask = 0
    for q in pair_qubits:
        pair_mask |= 1 << q
    all_mask = (1 << N) - 1
    out_mask = all_mask ^ pair_mask

    def to_vec(px: int, pz: int, mask: int) -> int:
        return ((px & mask) << N) | (pz & mask)

    meas_vecs_all = [to_vec(mx, mz, all_mask) for mx, mz in measured_paulis]
    scomm_vecs_all = [to_vec(sx, sz, all_mask) for sx, sz in s_comm_paulis]
    n_det_checks = gf2_rank(meas_vecs_all) + gf2_rank(scomm_vecs_all) - gf2_rank(meas_vecs_all + scomm_vecs_all)

    K = len(s_comm_paulis)
    L = len(measured_paulis)
    pivots: dict[int, Tuple[int, int]] = {}
    ker_coeffs: List[int] = []
    for idx in range(K + L):
        vec = to_vec(*(s_comm_paulis[idx] if idx < K else measured_paulis[idx - K]), out_mask)
        coeff = 1 << idx
        while vec:
            p = vec.bit_length() - 1
            if p in pivots:
                pvec, pcoeff = pivots[p]
                vec ^= pvec
                coeff ^= pcoeff
            else:
                pivots[p] = (vec, coeff)
                break
        else:
            ker_coeffs.append(coeff)

    local_meas_pair = [
        to_vec(mx, mz, pair_mask)
        for mx, mz in measured_paulis
        if (mx & out_mask) == 0 and (mz & out_mask) == 0
    ]

    basis_logical: List[Pauli] = []
    basis_vecs = list(local_meas_pair)
    for coeff in ker_coeffs:
        sx = sz = 0
        for i in range(K):
            if (coeff >> i) & 1:
                sx ^= s_comm_paulis[i][0]
                sz ^= s_comm_paulis[i][1]
        if sx == 0 and sz == 0:
            continue
        rx, rz = sx, sz
        for j in range(L):
            if (coeff >> (K + j)) & 1:
                rx ^= measured_paulis[j][0]
                rz ^= measured_paulis[j][1]
        rvec = to_vec(rx, rz, pair_mask)
        if gf2_rank(basis_vecs + [rvec]) > gf2_rank(basis_vecs):
            basis_vecs.append(rvec)
            basis_logical.append((sx, sz))
        if len(basis_logical) == 2:
            break

    if len(basis_logical) != 2:
        raise ValueError(f"Expected 2 logical Bell stabilizers on {pair_qubits}, found {len(basis_logical)}")
    s1, s2 = basis_logical
    s3 = (s1[0] ^ s2[0], s1[1] ^ s2[1])
    return (s1, s2, s3), n_det_checks


def exact_fidelity_homogeneous(weights: Tuple[int, int, int], f_link: float) -> float:
    """Exact Bell fidelity for lifted weights (w_X, w_Z, w_XZ) under i.i.d. link fidelity f_link."""
    lam = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    w1, w2, w3 = weights
    return 0.25 * (1.0 + lam**w1 + lam**w2 + lam**w3)


def exact_fidelity_heterogeneous(
    triple: Tuple[Pauli, Pauli, Pauli], n: int, m: int, link_fidelities: Sequence[float]
) -> float:
    """Exact Bell fidelity under heterogeneous per-QPU link fidelities."""
    lams = [1.0 - 4.0 * (1.0 - f) / 3.0 for f in link_fidelities]
    tot = 1.0
    for px, pz in triple:
        counts = pauli_qpu_support(px, pz, n, m)
        prod = 1.0
        for p, c in enumerate(counts):
            prod *= lams[p] ** c
        tot += prod
    return 0.25 * tot


def exact_fidelity_per_qubit_lambdas(
    triple: Tuple[Pauli, Pauli, Pauli], qubit_lambdas: Sequence[float]
) -> float:
    """Exact Bell fidelity given independent per-qubit depolarizing parameters `qubit_lambdas`."""
    tot = 1.0
    for px, pz in triple:
        supp = px | pz
        prod = 1.0
        q = 0
        while supp:
            if supp & 1:
                prod *= qubit_lambdas[q]
            supp >>= 1
            q += 1
        tot += prod
    return 0.25 * tot


def exact_ghz_distilled_fidelity(n: int, f_link: float) -> Tuple[float, float]:
    """
    Exact 1-round local bilateral-CNOT + X-basis distillation (BBPSSW/DEJMPS targeting the
    dominant Z error) consuming 2 independent copies of n-party GHZ_n to distill 1 Bell pair.

    Returns (f_distilled, p_accept).
    """
    lam = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    p_i = 0.25 * (1.0 + lam**2 + 2.0 * (lam**n))
    p_z = 0.25 * (1.0 + lam**2 - 2.0 * (lam**n))
    p_x = 0.25 * (1.0 - lam**2)
    p_y = p_x
    p_accept = (p_i + p_x) ** 2 + (p_z + p_y) ** 2
    f_dist = (p_i**2 + p_x**2) / p_accept
    return f_dist, p_accept


def css_encoding_cnots(state: StabilizerState) -> List[Tuple[int, int]]:
    """
    Compute an explicit CNOT preparation circuit for a pure N-qubit CSS stabilizer state
    (from |+>^{N/2} |0>^{N/2}) via GF(2) RREF of its X-stabilizer generator matrix.
    """
    N = state.N
    rows = [gx for gx, gz in state.gens if gz == 0]
    k = len(rows)
    if k != N // 2:
        raise ValueError(f"Expected pure CSS state with {N // 2} X-generators, got {k}")
    rref = list(rows)
    pcols: List[int] = []
    r_idx = 0
    for col in range(N):
        piv = None
        for i in range(r_idx, k):
            if (rref[i] >> col) & 1:
                piv = i
                break
        if piv is None:
            continue
        rref[r_idx], rref[piv] = rref[piv], rref[r_idx]
        for i in range(k):
            if i != r_idx and ((rref[i] >> col) & 1):
                rref[i] ^= rref[r_idx]
        pcols.append(col)
        r_idx += 1
    cnots: List[Tuple[int, int]] = []
    for i, pc in enumerate(pcols):
        for col in range(N):
            if col != pc and ((rref[i] >> col) & 1):
                cnots.append((pc, col))
    return cnots


def exact_bell_fidelity_with_hub_noise(
    triple: Tuple[Pauli, Pauli, Pauli],
    cnots: Sequence[Tuple[int, int]],
    f_link: float,
    eps_2q: float,
) -> float:
    """
    Exact Bell fidelity under Werner link noise (`f_link` per qubit) plus 2-qubit
    depolarizing hub encoding gate noise (`eps_2q` per CNOT in `cnots`), computed via
    exact Pauli backpropagation through the CNOT circuit.
    """
    lam_l = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    lam_g = 1.0 - 16.0 * eps_2q / 15.0
    tot = 1.0
    for sx, sz in triple:
        val = lam_l ** pauli_weight(sx, sz)
        if eps_2q > 0.0:
            px, pz = sx, sz
            active_gates = 0
            for ctrl, tgt in reversed(cnots):
                if (((px | pz) >> ctrl) & 1) or (((px | pz) >> tgt) & 1):
                    active_gates += 1
                if (px >> ctrl) & 1:
                    px ^= 1 << tgt
                if (pz >> tgt) & 1:
                    pz ^= 1 << ctrl
            val *= lam_g ** active_gates
        tot += val
    return 0.25 * tot


def analyze_extracted_matching(
    state: StabilizerState,
    n: int,
    m: int,
    measured_paulis: Sequence[Pauli],
    matching: Sequence[Tuple[int, int]],
) -> List[LiftedBellAnalysis]:
    """Run exact lifted-stabilizer analysis across every pair in `matching`."""
    results: List[LiftedBellAnalysis] = []
    for u, v in matching:
        pair_qs = [m * u + q for q in range(m)] + [m * v + q for q in range(m)]
        triple, n_det = find_lifted_bell_stabilizers(state, measured_paulis, pair_qs)
        ws = tuple(sorted(pauli_weight(*t) for t in triple))
        results.append(LiftedBellAnalysis(pair=(u, v), lifted_triple=triple, weights=ws, free_detection_checks=n_det))  # type: ignore[arg-type]
    return results
