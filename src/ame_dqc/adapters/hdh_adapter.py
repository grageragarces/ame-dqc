"""
Drop-in adapter for grageragarces/HDH (Hybrid Dependency Hypergraphs).

Duck-typed against `hdh.hdh.HDH` (`nodes`, `hyperedges`, `time_map`, `hyperedge_types`)
and partitioner outputs `(partitions: list[set[NodeID]], cut_cost: int)` from
`hdh.passes.cut` (`kahypar_cutter`, `metis_telegate`, etc.).

Zero hard dependency on `hdh`: works directly with real `HDH` objects when `hdh` is
installed, or with any duck-typed object / raw `(timestep, qpu_u, qpu_v)` edge list.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ame_dqc.codes import MDSCodeBundle, hexacode_ame64, reed_solomon_ame
from ame_dqc.heralding import (
    HeraldedExtractionPlan,
    build_heralded_plan,
    exact_heralded_fidelity_homogeneous,
)
from ame_dqc.noise import exact_fidelity_homogeneous
from ame_dqc.router import Matching, RoutingSchedule, optimize_matching_witness


@dataclass(frozen=True)
class HDHBufferReport:
    """Comparison of serving an HDH partition's cut hyperedges via AME vs GHZ vs Reactive Bell pairs."""
    n_qpus: int
    m_comm_qubits: int
    total_cut_pairs: int
    n_communication_layers: int
    n_matching_rounds: int
    ame_buffers_needed: int
    ghz_buffers_needed: int
    ame_star_ebits: int
    ghz_star_ebits: int
    reactive_ebits: int
    ame_solved_rounds: int
    ame_avg_fidelity_99: float
    ame_heralded_fidelity_99: float
    ame_heralded_accept_99: float
    ghz_avg_fidelity_99: float


def extract_hdh_communication_layers(
    hdh: Any,
    partitions: Sequence[Set[str]],
    quantum_only: bool = True,
) -> Dict[int, List[Tuple[int, int]]]:
    """
    Given an `HDH` object and `partitions: list[set[NodeID]]` (as returned by `kahypar_cutter`),
    extract the temporal sequence of cross-QPU pairwise communication demands per timestep.

    For a cut hyperedge touching k > 2 partitions, decomposes into a star of k - 1 pairs
    anchored at the lowest-index touched partition (standard telegate/cat-entangler fanout).
    """
    node_to_qpu: Dict[str, int] = {
        nid: qpu_idx for qpu_idx, part in enumerate(partitions) for nid in part
    }
    # Also support wire-level bins (e.g., returned by `metis_telegate`), mapping via `hdh.wire_of`
    wire_of = getattr(hdh, "wire_of", {})
    layers: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for edge in hdh.hyperedges:
        if quantum_only and hdh.hyperedge_types.get(edge, "q") != "q":
            continue
        touched = sorted(
            {
                node_to_qpu[n]
                if n in node_to_qpu
                else node_to_qpu[wire_of[n]]
                for n in edge
                if (n in node_to_qpu) or (n in wire_of and wire_of[n] in node_to_qpu)
            }
        )
        if len(touched) < 2:
            continue
        t_edge = max(hdh.time_map.get(n, 0) for n in edge)
        anchor = touched[0]
        for other in touched[1:]:
            layers[t_edge].append((anchor, other))

    return dict(sorted(layers.items()))


def pack_layer_into_matchings(pairs: Sequence[Tuple[int, int]]) -> List[Matching]:
    """
    Greedily edge-color a multiset of inter-QPU communication pairs into the fewest
    rounds of vertex-disjoint matchings (each round can be served simultaneously).
    """
    remaining = list(pairs)
    rounds: List[Matching] = []
    while remaining:
        used: Set[int] = set()
        current: List[Tuple[int, int]] = []
        nxt: List[Tuple[int, int]] = []
        for u, v in remaining:
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            if a not in used and b not in used:
                current.append((a, b))
                used.add(a)
                used.add(b)
            else:
                nxt.append((u, v))
        if current:
            rounds.append(tuple(sorted(current)))
        remaining = nxt
    return rounds


def _pad_to_perfect_matching(matching: Matching, n: int) -> Matching:
    """Pad a partial matching of size r < n/2 with dummy pairs on unused QPUs so Theorem 3 applies."""
    used = {v for pair in matching for v in pair}
    unused = [p for p in range(n) if p not in used]
    padded = list(matching)
    for i in range(0, len(unused), 2):
        padded.append((unused[i], unused[i + 1]))
    return tuple(sorted(padded))


def evaluate_hdh_partition_with_ame(
    comm_layers: Dict[int, List[Tuple[int, int]]],
    n_qpus: int,
    bundle: Optional[MDSCodeBundle] = None,
    f_link: float = 0.99,
) -> HDHBufferReport:
    """
    Evaluate an HDH partition's temporal communication layers under:
      - Pre-distributed MDS CSS AME(n, 2^m) buffer rounds
      - Pre-distributed GHZ(n, 2^m) buffer rounds (capped at m simultaneous pairs/buffer)
      - Reactive point-to-point Bell pairs

    Supports n_qpus = 4 (AME(4,4)), n_qpus = 6 (Hexacode AME(6,4)), or n_qpus = 8 (RS AME(8,8)).
    """
    if bundle is None:
        if n_qpus == 4:
            bundle = reed_solomon_ame(4, 2)
        elif n_qpus == 6:
            bundle = hexacode_ame64()
        elif n_qpus == 8:
            bundle = reed_solomon_ame(8, 3)
        else:
            bundle = reed_solomon_ame(n_qpus)

    m = bundle.m
    total_pairs = sum(len(ps) for ps in comm_layers.values())
    all_rounds: List[Matching] = []
    for _, pairs in sorted(comm_layers.items()):
        all_rounds.extend(pack_layer_into_matchings(pairs))

    ame_buffers = 0
    ghz_buffers = 0
    solved_rounds = 0
    ame_fids: List[float] = []
    ame_heralded_fids: List[float] = []
    ame_heralded_acc: List[float] = []

    # Cache optimized schedules per perfect matching and heralded plans per non-peak matching
    cache: Dict[Matching, Optional[RoutingSchedule]] = {}
    herald_cache: Dict[Matching, HeraldedExtractionPlan] = {}

    for matching in all_rounds:
        r = len(matching)
        # Each AME buffer serves up to n/2 simultaneous pairs in 1 round!
        ame_buffers += 1
        # Each GHZ(n, 2^m) buffer can serve at most m simultaneous pairs!
        ghz_buffers += (r + m - 1) // m

        padded = _pad_to_perfect_matching(matching, n_qpus)
        if padded not in cache:
            cache[padded] = optimize_matching_witness(
                bundle,
                padded,
                include_global_rescaling=(n_qpus <= 6),
                max_alpha_trials=500 if n_qpus >= 8 else None,
            )
        sched = cache[padded]
        if sched is not None:
            solved_rounds += 1
            req_set = set(matching)
            if r < n_qpus // 2:
                # Non-peak layer: recycle the (n/2 - r) unused pairs as free stabilizer error-detection checks!
                if matching not in herald_cache:
                    herald_cache[matching] = build_heralded_plan(
                        bundle, matching, full_schedule=sched, target_f_link=f_link
                    )
                plan = herald_cache[matching]
                for s_x, s_z in plan.logical_pairs:
                    fu, fps, pacc = exact_heralded_fidelity_homogeneous(
                        s_x, s_z, plan.detection_checks, f_link
                    )
                    ame_fids.append(fu)
                    ame_heralded_fids.append(fps)
                    ame_heralded_acc.append(pacc)
            else:
                for pair, ws in zip(sched.matching, sched.lifted_weights):
                    if pair in req_set:
                        f_val = exact_fidelity_homogeneous(ws, f_link)
                        ame_fids.append(f_val)
                        ame_heralded_fids.append(f_val)
                        ame_heralded_acc.append(1.0)

    lam = 1.0 - 4.0 * (1.0 - f_link) / 3.0
    ghz_fid = 0.25 * (1.0 + lam**2 + 2.0 * (lam**n_qpus))

    return HDHBufferReport(
        n_qpus=n_qpus,
        m_comm_qubits=m,
        total_cut_pairs=total_pairs,
        n_communication_layers=len(comm_layers),
        n_matching_rounds=len(all_rounds),
        ame_buffers_needed=ame_buffers,
        ghz_buffers_needed=ghz_buffers,
        ame_star_ebits=ame_buffers * (n_qpus - 1) * m,
        ghz_star_ebits=ghz_buffers * (n_qpus - 1) * m,
        reactive_ebits=total_pairs,
        ame_solved_rounds=solved_rounds,
        ame_avg_fidelity_99=sum(ame_fids) / len(ame_fids) if ame_fids else 0.0,
        ame_heralded_fidelity_99=sum(ame_heralded_fids) / len(ame_heralded_fids) if ame_heralded_fids else 0.0,
        ame_heralded_accept_99=sum(ame_heralded_acc) / len(ame_heralded_acc) if ame_heralded_acc else 1.0,
        ghz_avg_fidelity_99=ghz_fid,
    )
