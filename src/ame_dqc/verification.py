"""
Constant-Setting (2-Setting) Hub Verification for CSS AME(n, 2^m) States.

Because every MDS CSS AME(n, 2^m) state is a pure CSS stabilizer state (N/2 X-type
generators and N/2 Z-type generators), an untrusted or uncalibrated central hub can be
audited using ONLY TWO local measurement settings:
  - `all-X` (prob 1/2): simultaneously checks all N/2 X-stabilizer parities
  - `all-Z` (prob 1/2): simultaneously checks all N/2 Z-stabilizer parities

Following the Pallister-Linden-Montanaro CSS verification bound (Proposition 3):
  - Every orthogonal stabilizer error state (all 2^N - 1 bad states) is detected with
    probability >= 1/2 (spectral gap nu = 1/2, CONSTANT in n and m!).
  - Under i.i.d. state preparation, certifying target fidelity F >= 1 - eps with
    confidence >= 1 - delta requires only
        K = ceil( ln(1/delta) / (-ln(1 - eps/2)) ) ~ (2 / eps) * ln(1 / delta)
    single-round non-interactive test copies (constant in n and m).
  - Under coherent/adaptive adversarial hub attacks across copies, the Zhu-Hayashi
    adversarial protocol provides the same O(1/eps * ln(1/delta)) scaling up to a
    constant factor via randomized permutation over test copies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from ame_dqc.stabilizer import StabilizerState


@dataclass(frozen=True)
class CSSVerificationReport:
    n_qubits: int
    n_x_stabilizers: int
    n_z_stabilizers: int
    n_measurement_settings: int
    min_detection_prob: float
    count_prob_half: int
    count_prob_one: int


def verify_css_structure(state: StabilizerState) -> Tuple[int, int]:
    """Verify `state` is a pure CSS stabilizer state with N/2 X-gens and N/2 Z-gens."""
    ok, msg = state.verify_valid()
    if not ok:
        raise ValueError(f"Invalid stabilizer state: {msg}")
    x_gens = [g for g in state.gens if g[0] != 0 and g[1] == 0]
    z_gens = [g for g in state.gens if g[1] != 0 and g[0] == 0]
    if len(x_gens) + len(z_gens) != state.N or len(x_gens) != state.N // 2:
        raise ValueError("State is not a balanced pure CSS stabilizer state")
    return len(x_gens), len(z_gens)


def analyze_two_setting_verification(state: StabilizerState) -> CSSVerificationReport:
    """
    Compute the exact adversarial detection spectrum of the 2-setting (all-X / all-Z)
    verification test across all 2^N - 1 orthogonal stabilizer error states.
    """
    nx, nz = verify_css_structure(state)
    # In the stabilizer eigenbasis, an error state has binary syndromes (s_X in F_2^{nx}, s_Z in F_2^{nz}) != (0, 0).
    # Catch prob = 0.5 iff exactly one of s_X, s_Z is nonzero; 1.0 iff both are nonzero.
    count_half = ((1 << nx) - 1) + ((1 << nz) - 1)
    count_one = ((1 << nx) - 1) * ((1 << nz) - 1)
    return CSSVerificationReport(
        n_qubits=state.N,
        n_x_stabilizers=nx,
        n_z_stabilizers=nz,
        n_measurement_settings=2,
        min_detection_prob=0.5,
        count_prob_half=count_half,
        count_prob_one=count_one,
    )


def iid_test_copies_needed(infidelity_eps: float = 0.05, fail_delta: float = 0.01) -> int:
    """
    Number of i.i.d. test copies K needed to certify fidelity >= 1 - eps with confidence
    >= 1 - delta under the 2-setting CSS verification protocol (spectral gap nu = 1/2,
    Proposition 3). For coherent/adaptive adversarial hubs across copies, see Zhu-Hayashi.
    """
    if not (0.0 < infidelity_eps < 1.0) or not (0.0 < fail_delta < 1.0):
        raise ValueError("infidelity_eps and fail_delta must lie in (0, 1)")
    return math.ceil(math.log(1.0 / fail_delta) / (-math.log(1.0 - 0.5 * infidelity_eps)))


# Backward-compatible alias
adversarial_test_copies_needed = iid_test_copies_needed
