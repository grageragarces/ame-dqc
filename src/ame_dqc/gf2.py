"""
Fast exact bitwise GF(2) linear algebra and finite-field F_{2^m} arithmetic.
Zero external dependencies (pure Python integer bitmasks).
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence


# Canonical primitive polynomials over GF(2) for m = 1..8
DEFAULT_POLY: dict[int, int] = {
    1: 0b11,          # x + 1
    2: 0b111,         # x^2 + x + 1
    3: 0b1011,        # x^3 + x + 1
    4: 0b10011,       # x^4 + x + 1
    5: 0b100101,      # x^5 + x^2 + 1
    6: 0b1000011,     # x^6 + x + 1
    7: 0b10001001,    # x^7 + x^3 + 1
    8: 0b100011101,   # x^8 + x^4 + x^3 + x^2 + 1
}


def gf2_rank(rows: Iterable[int]) -> int:
    """Exact rank over GF(2) of a collection of integer bitmasks."""
    pivots: dict[int, int] = {}
    for r in rows:
        x = r
        while x:
            p = x.bit_length() - 1
            if p in pivots:
                x ^= pivots[p]
            else:
                pivots[p] = x
                break
    return len(pivots)


def binary_nullspace(basis_rows: Sequence[int], n_bits: int) -> List[int]:
    """Return a basis of the GF(2) orthogonal complement of `basis_rows` in F_2^{n_bits}."""
    rref: List[int] = []
    pivot_cols: List[int] = []
    for r in basis_rows:
        x = r
        for row, pcol in zip(rref, pivot_cols):
            if (x >> pcol) & 1:
                x ^= row
        if x:
            pcol = x.bit_length() - 1
            rref = [row ^ x if ((row >> pcol) & 1) else row for row in rref]
            rref.append(x)
            pivot_cols.append(pcol)

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_bits) if c not in pivot_set]
    null_basis: List[int] = []
    for fc in free_cols:
        vec = 1 << fc
        for row, pcol in zip(rref, pivot_cols):
            if (row >> fc) & 1:
                vec |= 1 << pcol
        null_basis.append(vec)
    return null_basis


def apply_bin_matrix(row_masks: Sequence[int], vec: int) -> int:
    """Multiply binary matrix (given as row bitmasks) by bitmask vector `vec`."""
    res = 0
    for a, row in enumerate(row_masks):
        if (row & vec).bit_count() & 1:
            res |= 1 << a
    return res


class GF2m:
    """Finite field F_{2^m} with precomputed multiplication, inverse, trace, and Gram matrix."""

    def __init__(self, m: int, poly: Optional[int] = None) -> None:
        self.m = m
        self.q = 1 << m
        if poly is None:
            if m not in DEFAULT_POLY:
                raise ValueError(f"No default irreducible polynomial for m={m}; pass `poly` explicitly.")
            poly = DEFAULT_POLY[m]
        self.poly = poly

        # Precompute lookup tables for fast arithmetic (m <= 8 => q <= 256)
        self._inv: List[int] = [0] * self.q
        self._tr: List[int] = [0] * self.q
        for a in range(1, self.q):
            self._inv[a] = self._pow_raw(a, self.q - 2)
        for a in range(self.q):
            t = 0
            cur = a
            for _ in range(m):
                t ^= cur
                cur = self._mul_raw(cur, cur)
            assert t in (0, 1)
            self._tr[a] = t

        # Trace Gram matrix G_tr: (G_tr)_{a, b} = Tr(2^a * 2^b), so Tr(x*y) = <x, G_tr y>_2
        self.trace_gram: List[int] = []
        for a in range(m):
            row = 0
            for b in range(m):
                if self._tr[self._mul_raw(1 << a, 1 << b)]:
                    row |= 1 << b
            self.trace_gram.append(row)

    def add(self, a: int, b: int) -> int:
        return a ^ b

    def _mul_raw(self, a: int, b: int) -> int:
        res = 0
        while b:
            if b & 1:
                res ^= a
            b >>= 1
            a <<= 1
            if a & self.q:
                a ^= self.poly
        return res

    def mul(self, a: int, b: int) -> int:
        return self._mul_raw(a, b)

    def _pow_raw(self, a: int, e: int) -> int:
        res = 1
        base = a
        while e:
            if e & 1:
                res = self._mul_raw(res, base)
            base = self._mul_raw(base, base)
            e >>= 1
        return res

    def pow(self, a: int, e: int) -> int:
        return self._pow_raw(a, e)

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("0 has no inverse in F_{2^m}")
        return self._inv[a]

    def trace(self, a: int) -> int:
        return self._tr[a]

    def to_dual_basis(self, a: int) -> int:
        """Map a in F_{2^m} to G_tr(a) so <x, G_tr(a)>_2 = Tr(x * a)."""
        return apply_bin_matrix(self.trace_gram, a)


def rref_systematic_block(
    F: GF2m, G: Sequence[Sequence[int]], cols_identity: Sequence[int], cols_parity: Sequence[int]
) -> Optional[List[List[int]]]:
    """
    Put t x n matrix G over F_{2^m} into systematic form with identity I_t on `cols_identity`,
    and return the resulting t x t block sitting on `cols_parity` (or None if singular).
    """
    t = len(G)
    A = [[G[r][c] for c in cols_identity] + [G[r][c] for c in cols_parity] for r in range(t)]
    for col in range(t):
        piv = None
        for r in range(col, t):
            if A[r][col] != 0:
                piv = r
                break
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        inv_p = F.inv(A[col][col])
        A[col] = [F.mul(x, inv_p) for x in A[col]]
        for r in range(t):
            if r != col and A[r][col] != 0:
                fac = A[r][col]
                A[r] = [F.add(A[r][c], F.mul(fac, A[col][c])) for c in range(2 * t)]
    return [row[t:] for row in A]
