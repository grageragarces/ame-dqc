"""
Exact pure-Python GF(2) symplectic stabilizer state simulator.
Supports exact entanglement entropy E(A) = rank(G_A) - |A|, arbitrary multi-qubit Pauli
projective measurements, AME(n, 2^m) verification, and k-uniformity certification.
"""

from __future__ import annotations

import itertools
from typing import Iterable, List, Sequence, Tuple

from ame_dqc.gf2 import gf2_rank

Pauli = Tuple[int, int]  # (x_mask, z_mask)


def symplectic_inner(a_x: int, a_z: int, b_x: int, b_z: int) -> int:
    """Symplectic inner product mod 2 between two Pauli strings (x, z)."""
    return (((a_x & b_z) ^ (a_z & b_x)).bit_count()) & 1


def pauli_weight(px: int, pz: int) -> int:
    """Number of qubits on which Pauli string (px, pz) acts non-trivially."""
    return (px | pz).bit_count()


def pauli_qpu_support(px: int, pz: int, n: int, m: int) -> Tuple[int, ...]:
    """Per-QPU qubit support counts for Pauli string (px, pz) across n QPUs of m qubits."""
    supp = px | pz
    qpu_mask = (1 << m) - 1
    return tuple(((supp >> (p * m)) & qpu_mask).bit_count() for p in range(n))


class StabilizerState:
    """
    Pure stabilizer state on N qubits represented by N independent commuting Pauli generators
    (ignoring +/- phase signs, which only shift the Pauli frame and never affect entanglement
    or post-measurement stabilizer subgroups).
    """

    def __init__(self, n_qubits: int, gens: Sequence[Pauli]) -> None:
        self.N = n_qubits
        self.gens: List[Pauli] = list(gens)
        if len(self.gens) != n_qubits:
            raise ValueError(f"Expected {n_qubits} generators, got {len(self.gens)}")

    def verify_valid(self) -> Tuple[bool, str]:
        """Verify all generators pairwise commute and have full GF(2) rank N."""
        for i in range(self.N):
            for j in range(i + 1, self.N):
                if symplectic_inner(*self.gens[i], *self.gens[j]) != 0:
                    return False, f"Generators {i} and {j} anticommute"
        rows = [(x << self.N) | z for x, z in self.gens]
        r = gf2_rank(rows)
        if r != self.N:
            return False, f"Rank {r} != {self.N}"
        return True, "OK"

    def entropy(self, qubit_subset: Sequence[int]) -> int:
        """Exact entanglement entropy E(A) in ebits: E(A) = rank(G_A) - |A|."""
        k = len(qubit_subset)
        if k == 0 or k == self.N:
            return 0
        mask = 0
        for q in qubit_subset:
            mask |= 1 << q
        rows = [(((x & mask) << self.N) | (z & mask)) for x, z in self.gens]
        return gf2_rank(rows) - k

    def party_qubits(self, parties: Iterable[int], m: int) -> List[int]:
        """Expand party indices into qubit indices assuming m qubits per QPU."""
        return [p * m + q for p in parties for q in range(m)]

    def party_entropy(self, parties: Iterable[int], m: int) -> int:
        """Exact entanglement entropy across a subset of multi-qubit QPUs."""
        return self.entropy(self.party_qubits(parties, m))

    def measure_pauli(self, p_x: int, p_z: int) -> "StabilizerState":
        """Projective measurement of Pauli operator (p_x, p_z); returns new StabilizerState."""
        anti = [
            i for i, (gx, gz) in enumerate(self.gens)
            if symplectic_inner(gx, gz, p_x, p_z) == 1
        ]
        if not anti:
            return StabilizerState(self.N, list(self.gens))
        pivot = anti[0]
        px, pz = self.gens[pivot]
        new_gens = list(self.gens)
        for idx in anti[1:]:
            gx, gz = new_gens[idx]
            new_gens[idx] = (gx ^ px, gz ^ pz)
        new_gens[pivot] = (p_x, p_z)
        return StabilizerState(self.N, new_gens)

    def measure_paulis(self, paulis: Iterable[Pauli]) -> "StabilizerState":
        """Sequentially apply a list of commuting Pauli measurements."""
        st = self
        for px, pz in paulis:
            st = st.measure_pauli(px, pz)
        return st

    def measure_single_qubit(self, q: int, basis: str) -> "StabilizerState":
        """Measure single qubit `q` in basis 'X', 'Y', or 'Z'."""
        bit = 1 << q
        if basis == "X":
            return self.measure_pauli(bit, 0)
        if basis == "Z":
            return self.measure_pauli(0, bit)
        if basis == "Y":
            return self.measure_pauli(bit, bit)
        raise ValueError(f"Unknown Pauli basis: {basis!r}")


def verify_ame(state: StabilizerState, n: int, m: int) -> bool:
    """Return True iff `state` is an exact AME(n, 2^m) stabilizer state."""
    ok, _ = state.verify_valid()
    if not ok:
        return False
    half = n // 2
    target = half * m
    for subset in itertools.combinations(range(n), half):
        if state.party_entropy(subset, m) != target:
            return False
    return True


def uniformity_k(state: StabilizerState, n: int, m: int = 1) -> int:
    """Return the largest k <= floor(n/2) such that `state` is k-uniform across n parties."""
    best_k = 0
    for k in range(1, n // 2 + 1):
        target = k * m
        if all(state.party_entropy(sub, m) == target for sub in itertools.combinations(range(n), k)):
            best_k = k
        else:
            break
    return best_k
