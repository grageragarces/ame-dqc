"""
Stabilizer AME(n, 2^m) and baseline multipartite buffer constructors:
  - Proposition 1: CSS MDS multi-qubit QPU AME(n, 2^m) via Reed-Solomon codes over F_{2^m}
    and the [6, 3, 4]_4 Hexacode over F_4.
  - Qubit graph-state AMEs: AME(5, 2) [C_5], AME(6, 2) [Wheel W_6].
  - Baselines: GHZ(n, 2^m), Ring C_n^⊗m, factorized AME(6, 2)^⊗2.
  - Topology-dependent distributed preparation ebit lower bounds (Star, Line, Ring).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ame_dqc.gf2 import GF2m, binary_nullspace
from ame_dqc.stabilizer import StabilizerState


@dataclass(frozen=True)
class MDSCodeBundle:
    """Packages an MDS CSS AME(n, 2^m) state together with its field and generator matrix."""
    name: str
    n: int
    m: int
    field: GF2m
    generator: List[List[int]]  # t x n over F_{2^m}
    state: StabilizerState


def graph_state(n: int, edges: Sequence[Tuple[int, int]]) -> StabilizerState:
    """Construct an n-qubit graph state from an undirected edge list."""
    adj = [0] * n
    for u, v in edges:
        adj[u] |= 1 << v
        adj[v] |= 1 << u
    gens = [(1 << i, adj[i]) for i in range(n)]
    return StabilizerState(n, gens)


def ghz_state(n: int, m: int = 1) -> StabilizerState:
    """Construct n-party GHZ(n, 2^m) = m independent copies of n-qubit GHZ interleaved across n QPUs."""
    N = n * m
    gens = []
    for copy in range(m):
        x_all = 0
        for p in range(n):
            x_all |= 1 << (p * m + copy)
        gens.append((x_all, 0))
        q0 = copy
        for p in range(1, n):
            qp = p * m + copy
            gens.append((0, (1 << q0) | (1 << qp)))
    return StabilizerState(N, gens)


def double_state(st: StabilizerState, n: int, copies: int = 2) -> StabilizerState:
    """Interleave `copies` independent instances of an n-qubit state across n QPUs (m=copies qubits/QPU)."""
    gens = []
    for gx, gz in st.gens:
        for c in range(copies):
            nx = nz = 0
            for p in range(n):
                if (gx >> p) & 1:
                    nx |= 1 << (copies * p + c)
                if (gz >> p) & 1:
                    nz |= 1 << (copies * p + c)
            gens.append((nx, nz))
    return StabilizerState(n * copies, gens)


def css_state_from_binary_code(n_qubits: int, x_code_basis: Sequence[int]) -> StabilizerState:
    """Build pure CSS stabilizer state |Psi_C> = sum_{c in C} |c> with X-gens=C, Z-gens=C^perp."""
    z_code_basis = binary_nullspace(x_code_basis, n_qubits)
    if len(x_code_basis) + len(z_code_basis) != n_qubits:
        raise ValueError("X basis rows are not linearly independent")
    gens = [(x, 0) for x in x_code_basis] + [(0, z) for z in z_code_basis]
    return StabilizerState(n_qubits, gens)


def css_state_from_gf2m_generator(F: GF2m, G: Sequence[Sequence[int]]) -> StabilizerState:
    """Lift an F_{2^m}-linear [n, n/2] generator matrix G into an (n*m)-qubit CSS StabilizerState."""
    n = len(G[0])
    m = F.m
    x_basis: List[int] = []
    for row in G:
        for bit in range(m):
            beta = 1 << bit
            mask = 0
            for party, entry in enumerate(row):
                mask |= F.mul(beta, entry) << (party * m)
            x_basis.append(mask)
    return css_state_from_binary_code(n * m, x_basis)


def ame52_c5() -> StabilizerState:
    """Qubit AME(5, 2) represented as the 5-cycle graph state C_5."""
    return graph_state(5, [(i, (i + 1) % 5) for i in range(5)])


def ame62_wheel() -> StabilizerState:
    """Qubit AME(6, 2) represented as the 6-vertex wheel graph state W_6."""
    edges = [(i, (i + 1) % 5) for i in range(5)] + [(i, 5) for i in range(5)]
    return graph_state(6, edges)


def ring_baseline(n: int, m: int = 2) -> StabilizerState:
    """2-uniform baseline: m interleaved copies of the n-cycle graph state C_n."""
    c_n = graph_state(n, [(i, (i + 1) % n) for i in range(n)])
    if m == 1:
        return c_n
    return double_state(c_n, n, copies=m)


def hexacode_ame64() -> MDSCodeBundle:
    """
    Irreducible AME(6, 4) CSS stabilizer state (12 qubits = 6 QPUs x 2 comm qubits)
    constructed from the [6, 3, 4]_4 Hexacode over F_4.
    """
    F4 = GF2m(2, 0b111)
    w = 2  # primitive element of F_4
    G_hex = [
        [1, 0, 0, 1, w, w],
        [0, 1, 0, w, 1, w],
        [0, 0, 1, w, w, 1],
    ]
    st = css_state_from_gf2m_generator(F4, G_hex)
    return MDSCodeBundle(name="AME(6,4)[Hexacode]", n=6, m=2, field=F4, generator=G_hex, state=st)


def reed_solomon_ame(n: int, m: Optional[int] = None, poly: Optional[int] = None) -> MDSCodeBundle:
    """
    Construct an exact qubit stabilizer AME(n, 2^m) state via the [n, n/2, n/2+1]_{2^m}
    Reed-Solomon MDS code evaluated at {0, 1, ..., n-1} in F_{2^m} (requires even n <= 2^m).
    For n=6, m=2 use `hexacode_ame64()` instead.
    """
    if n % 2 != 0 or n < 4:
        raise ValueError(f"n must be an even integer >= 4 (got {n})")
    if m is None:
        m = 1
        while (1 << m) < n:
            m += 1
    F = GF2m(m, poly)
    if n > F.q:
        raise ValueError(f"Standard RS evaluation requires n <= 2^m (got n={n}, 2^m={F.q})")
    t = n // 2
    G = [[F.pow(pt, deg) for pt in range(n)] for deg in range(t)]
    st = css_state_from_gf2m_generator(F, G)
    return MDSCodeBundle(name=f"AME({n},{F.q})[RS]", n=n, m=m, field=F, generator=G, state=st)


def topology_prep_lower_bounds(n: int, m: int) -> Dict[str, int]:
    """
    Exact cut-entanglement ebit lower bounds to prepare AME(n, 2^m) vs GHZ(n, 2^m)
    on Star, Line, and Ring physical topologies.
    """
    star_ame = (n - 1) * m
    star_ghz = (n - 1) * m
    line_ame = sum(min(k, n - k) * m for k in range(1, n))
    line_ghz = (n - 1) * m
    # On a ring, every balanced contiguous cut crosses 2 edges carrying floor(n/2)*m ebits
    ring_ame_lb = (n * (n // 2) * m + 1) // 2
    ring_ghz = (n - 1) * m
    return {
        "star_ame": star_ame,
        "star_ghz": star_ghz,
        "line_ame_lb": line_ame,
        "line_ghz": line_ghz,
        "ring_ame_lb": ring_ame_lb,
        "ring_ghz": ring_ghz,
    }
