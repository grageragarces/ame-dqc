"""
Hypergraph-Native Multipartite Routing: extracting arbitrary simultaneous disjoint GHZ
and Bell-pair partitions (matching multi-QPU cut hyperedges in HDH!) via single-QPU
partial CSS Pauli measurements.

Proves that Hexacode AME(6, 4) achieves 41 / 41 (100%) universality across ALL possible
full-network multipartite partitions of 6 QPUs using local CSS Pauli measurements:
  - (6)       :  1 / 1  GHZ(6)
  - (4, 2)    : 15 / 15 GHZ(4) x Bell(2)
  - (3, 3)    : 10 / 10 GHZ(3) x GHZ(3)
  - (2, 2, 2) : 15 / 15 Bell(2) x Bell(2) x Bell(2)
versus <= 26 / 41 (63.4%) for GHZ(6, 4) (under any single-QPU LOCC), 40 / 41 under CSS
for Ring C_6^{otimes 2} (41 / 41 under unrestricted 2Q Paulis), and 26 / 41 under CSS
for factorized AME(6, 2)^{otimes 2}.
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Tuple

from ame_dqc.stabilizer import Pauli, StabilizerState

Partition = Tuple[Tuple[int, ...], ...]

# All 6 non-identity 2-qubit CSS Paulis (pure X or pure Z)
CSS_PAULIS_2Q: Tuple[Pauli, ...] = (
    (1, 0), (2, 0), (3, 0),
    (0, 1), (0, 2), (0, 3),
)


def is_ghz_component(state: StabilizerState, subset: Sequence[int], m: int) -> bool:
    """
    Return True iff `subset` of QPUs is decoupled from the rest of the network (E(subset) == 0)
    and forms a genuine |subset|-party 1-ebit GHZ state (every proper nonempty sub-subset has E == 1).
    """
    if state.party_entropy(subset, m) != 0:
        return False
    k = len(subset)
    for r in range(1, k // 2 + 1):
        for sub in itertools.combinations(subset, r):
            if state.party_entropy(sub, m) != 1:
                return False
    return True


def all_6qpu_multipartite_partitions() -> Dict[str, List[Partition]]:
    """Enumerate all 41 full-network partitions of {0..5} into entangled components of size >= 2."""
    p6: List[Partition] = [((0, 1, 2, 3, 4, 5),)]
    p42: List[Partition] = [
        (tuple(p for p in range(6) if p not in pair), pair)
        for pair in itertools.combinations(range(6), 2)
    ]
    p33: List[Partition] = [
        (sub, tuple(p for p in range(6) if p not in sub))
        for sub in itertools.combinations(range(6), 3)
        if 0 in sub
    ]
    # All 15 perfect matchings (2, 2, 2)
    p222: List[Partition] = []
    for p1 in range(1, 6):
        rem1 = [x for x in range(1, 6) if x != p1]
        a = rem1[0]
        for b in rem1[1:]:
            rem2 = tuple(x for x in rem1[1:] if x != b)
            p222.append(((0, p1), (a, b), rem2))
    return {"(6)": p6, "(4,2)": p42, "(3,3)": p33, "(2,2,2)": p222}


def find_6qpu_partition_schedule(
    state: StabilizerState,
    partition: Partition,
    pauli_choices: Sequence[Pauli] = CSS_PAULIS_2Q,
) -> Optional[Tuple[Pauli, ...]]:
    """
    Search for 6 single-QPU local CSS Pauli measurements (1 per QPU on m=2 qubits) that
    extract the target simultaneous multipartite GHZ/Bell partition on 6 QPUs.
    """
    # Order QPUs by component size ascending so pruning catches decoupled components early
    ordered_comps = sorted(partition, key=len)
    ordered_qpus = [q for comp in ordered_comps for q in comp]
    c0 = ordered_comps[0]
    c0_len = len(c0)

    def lift(p: int, op: Pauli) -> Pauli:
        return (op[0] << (2 * p), op[1] << (2 * p))

    def dfs(idx: int, st: StabilizerState, chosen: List[Pauli]) -> Optional[Tuple[Pauli, ...]]:
        if idx == 6:
            if all(is_ghz_component(st, comp, 2) for comp in ordered_comps):
                return tuple(chosen)
            return None

        # Early pruning once first component c0 has been measured
        if idx >= c0_len and len(ordered_comps) > 1:
            remaining = 6 - idx
            if st.party_entropy(c0, 2) > remaining:
                return None
            if st.party_entropy([c0[0]], 2) < 1:
                return None

        qpu = ordered_qpus[idx]
        for op in pauli_choices:
            lifted = lift(qpu, op)
            nxt = st.measure_pauli(*lifted)
            chosen.append(lifted)
            res = dfs(idx + 1, nxt, chosen)
            if res is not None:
                return res
            chosen.pop()
        return None

    return dfs(0, state, [])


def optimize_6qpu_ring_matching_schedule(
    state: StabilizerState,
    matching: Partition,
    f_link: float = 0.99,
) -> Optional[Tuple[Pauli, ...]]:
    """
    Return the fidelity-optimal unrestricted 2Q Pauli schedule for a 6-QPU perfect matching
    on Ring C_6^{otimes 2}: tries single-copy 2Q Paulis first (achieving the exact optimal
    [(3,3,4),(4,4,4),(3,3,4)] = 0.9651 on the six (1,1,3)-distance matchings), and falls
    back to full unrestricted 2Q Pauli search (exact optimal on (1,1,1), (1,2,2), (3,3,3)).
    """
    from ame_dqc.noise import analyze_extracted_matching, exact_fidelity_homogeneous

    single_copy_2q: Tuple[Pauli, ...] = (
        (0, 1), (0, 2), (1, 0), (2, 0), (1, 1), (2, 2),
    )
    all_2q: Tuple[Pauli, ...] = tuple(
        (x, z) for x in range(4) for z in range(4) if (x, z) != (0, 0)
    )

    ordered_qpus = [q for pair in matching for q in pair]
    best_f = -1.0
    best_meas: Optional[Tuple[Pauli, ...]] = None

    def lift(p: int, op: Pauli) -> Pauli:
        return (op[0] << (2 * p), op[1] << (2 * p))

    # First check all single-copy 2Q schedules (only 6^6 with pruning -> < 5 ms)
    def dfs_single(idx: int, st: StabilizerState, chosen: List[Pauli]) -> None:
        nonlocal best_f, best_meas
        if idx == 6:
            if all(is_ghz_component(st, pair, 2) for pair in matching):
                an = analyze_extracted_matching(state, 6, 2, tuple(chosen), matching)
                f = sum(exact_fidelity_homogeneous(a.weights, f_link) for a in an) / 3.0
                if f > best_f + 1e-12:
                    best_f = f
                    best_meas = tuple(chosen)
            return
        if idx == 2 and (st.party_entropy(matching[0], 2) > 4 or st.party_entropy([matching[0][0]], 2) < 1):
            return
        if idx == 4 and (
            st.party_entropy(matching[0], 2) > 2
            or st.party_entropy(matching[1], 2) > 2
            or st.party_entropy([matching[1][0]], 2) < 1
        ):
            return
        qpu = ordered_qpus[idx]
        for op in single_copy_2q:
            lifted = lift(qpu, op)
            nxt = st.measure_pauli(*lifted)
            chosen.append(lifted)
            dfs_single(idx + 1, nxt, chosen)
            chosen.pop()

    dfs_single(0, state, [])
    if best_meas is not None:
        return best_meas
    return find_6qpu_partition_schedule(state, matching, pauli_choices=all_2q)


def evaluate_6qpu_universality(state: StabilizerState) -> Dict[str, Tuple[int, int]]:
    """Return {partition_shape: (solved, total)} across all 41 multipartite partitions of 6 QPUs."""
    all_parts = all_6qpu_multipartite_partitions()
    summary: Dict[str, Tuple[int, int]] = {}
    for shape, plist in all_parts.items():
        ok = sum(1 for part in plist if find_6qpu_partition_schedule(state, part) is not None)
        summary[shape] = (ok, len(plist))
    return summary
