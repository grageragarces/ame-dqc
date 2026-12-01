"""
ame_dqc: Reconfigurable AME(n, 2^m) Entanglement Buffers for Distributed Quantum Computing.
"""

from ame_dqc.gf2 import GF2m, gf2_rank, binary_nullspace
from ame_dqc.stabilizer import StabilizerState, verify_ame, uniformity_k
from ame_dqc.codes import (
    MDSCodeBundle,
    graph_state,
    ghz_state,
    double_state,
    ame52_c5,
    ame62_wheel,
    hexacode_ame64,
    reed_solomon_ame,
    ring_baseline,
    topology_prep_lower_bounds,
)
from ame_dqc.router import (
    RoutingSchedule,
    generate_matchings,
    solve_matching_trace_orthogonality,
    solve_matching_alternating,
    optimize_matching_witness,
    verify_matching_schedule,
)
from ame_dqc.noise import (
    LiftedBellAnalysis,
    analyze_extracted_matching,
    exact_fidelity_homogeneous,
    exact_fidelity_heterogeneous,
)
from ame_dqc.heralding import (
    HeraldedExtractionPlan,
    build_heralded_plan,
    exact_heralded_fidelity_homogeneous,
    exact_heralded_fidelity_heterogeneous,
)
from ame_dqc.hypergraph_router import (
    all_6qpu_multipartite_partitions,
    evaluate_6qpu_universality,
    find_6qpu_partition_schedule,
    is_ghz_component,
)
from ame_dqc.verification import (
    CSSVerificationReport,
    adversarial_test_copies_needed,
    analyze_two_setting_verification,
    iid_test_copies_needed,
)
from ame_dqc.simulator import HardwareConfig, PolicyMetrics, simulate_star_buffer_policies

__all__ = [
    "GF2m",
    "gf2_rank",
    "binary_nullspace",
    "StabilizerState",
    "verify_ame",
    "uniformity_k",
    "MDSCodeBundle",
    "graph_state",
    "ghz_state",
    "double_state",
    "ame52_c5",
    "ame62_wheel",
    "hexacode_ame64",
    "reed_solomon_ame",
    "ring_baseline",
    "topology_prep_lower_bounds",
    "RoutingSchedule",
    "generate_matchings",
    "solve_matching_trace_orthogonality",
    "solve_matching_alternating",
    "optimize_matching_witness",
    "verify_matching_schedule",
    "LiftedBellAnalysis",
    "analyze_extracted_matching",
    "exact_fidelity_homogeneous",
    "exact_fidelity_heterogeneous",
    "HeraldedExtractionPlan",
    "build_heralded_plan",
    "exact_heralded_fidelity_homogeneous",
    "exact_heralded_fidelity_heterogeneous",
    "all_6qpu_multipartite_partitions",
    "evaluate_6qpu_universality",
    "find_6qpu_partition_schedule",
    "is_ghz_component",
    "CSSVerificationReport",
    "iid_test_copies_needed",
    "adversarial_test_copies_needed",
    "analyze_two_setting_verification",
    "HardwareConfig",
    "PolicyMetrics",
    "simulate_star_buffer_policies",
]
