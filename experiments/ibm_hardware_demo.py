#!/usr/bin/env python3
"""
IBM Quantum Heron Hardware Proof-of-Principle Suite for 12-Qubit Hexacode AME(6, 4).

Executes a surgical 25-circuit static-measurement suite (zero mid-circuit dynamic
feedback; ~2-4 minutes total QPU time on IBM Heron r2 at 8,192 shots/circuit):

  1. Prop. 3  (2 circuits):  2-setting CSS verification (all-X, all-Z) certifying
                             global 12-qubit AME(6, 4) state fidelity.
  2. Thm. 2   (9 circuits):  Dynamic reconfigurability — 3 simultaneous Bell pairs
                             extracted across 3 distinct matchings (antipodal,
                             adjacent weight-(4,4,6), and weight-(4,6,8)/(6,6,10))
                             from the exact same 12-qubit AME(6, 4) state.
  3. Thm. 3   (6 circuits):  Free non-peak error heralding on the antipodal matching
                             at r = 2 (1 cross-pair check) and r = 1 (2 cross-pair
                             checks catching both X- and Z-type hardware errors).
  4. Prop. 2  (5 circuits):  Multipartite (3, 3) extraction — two simultaneous
                             3-QPU GHZ states from the exact same 12-qubit state
                             (full 8-stabilizer exact GHZ fidelity).
  5. Baseline (3 circuits):  2-uniform Ring C_6^{otimes 2} on the antipodal matching
                             using the exact same 12 physical qubits.

Modes:
  --mode ideal                         Noiseless Aer verification (asserts F == 1.0)
  --mode fake --backend marrakesh      Calibrated IBM Heron fake-backend dry run
  --mode hardware --backend ibm_fez    Live IBM Quantum submission via SamplerV2
  --mode analyze --input <file.json>   Offline re-analysis of saved raw counts JSON

Note: Uses standard QiskitRuntimeService() credentials (no keys stored in code).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Clifford, Pauli as QkPauli, StabilizerState as QkStab

# Suppress harmless stevedore plugin version-skew logs when qiskit 1.4 + ibm-runtime 0.44 coexist
logging.getLogger("stevedore.extension").setLevel(logging.CRITICAL)

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ame_dqc.codes import hexacode_ame64, ring_baseline
from ame_dqc.hypergraph_router import (
    find_6qpu_partition_schedule,
    optimize_6qpu_ring_matching_schedule,
)
from ame_dqc.router import generate_matchings, optimize_matching_witness
from ame_dqc.stabilizer import Pauli


# ---------------------------------------------------------------------------
# 1. Exact State-Preparation Circuits (16-CNOT CSE Hexacode & 12-CZ Ring)
# ---------------------------------------------------------------------------

def build_hexacode_cse_circuit() -> QuantumCircuit:
    """
    Build the exact 12-qubit Hexacode AME(6, 4) state using common-subexpression
    CNOT synthesis (16 CNOTs, depth 7 vs. 24 CNOTs systematic; ~38 CZs on Heron r2).
    """
    bundle = hexacode_ame64()
    st = bundle.state
    N = st.N
    rows = [gx for gx, gz in st.gens if gz == 0]
    k = len(rows)
    rref = list(rows)
    pcols: List[int] = []
    r_idx = 0
    for col in range(N):
        piv = next((i for i in range(r_idx, k) if (rref[i] >> col) & 1), None)
        if piv is None:
            continue
        rref[r_idx], rref[piv] = rref[piv], rref[r_idx]
        for i in range(k):
            if i != r_idx and ((rref[i] >> col) & 1):
                rref[i] ^= rref[r_idx]
        pcols.append(col)
        r_idx += 1

    non_pcols = [c for c in range(N) if c not in pcols]
    P_rows: List[int] = []
    for col in non_pcols:
        mask = 0
        for i in range(k):
            if (rref[i] >> col) & 1:
                mask |= 1 << i
        P_rows.append(mask)

    cur = list(P_rows)
    ops_rev: List[Tuple[int, int]] = []
    while any(cur):
        best_gain = 1
        best_op: Optional[Tuple[int, int]] = None
        for a in range(k):
            if cur[a] == 0:
                continue
            for b in range(k):
                if a == b or cur[b] == 0:
                    continue
                gain = cur[b].bit_count() - (cur[b] ^ cur[a]).bit_count()
                if gain > best_gain:
                    best_gain = gain
                    best_op = (a, b)
        if best_op is not None:
            a, b = best_op
            cur[b] ^= cur[a]
            ops_rev.append((non_pcols[a], non_pcols[b]))
        else:
            b = min((i for i in range(k) if cur[i] > 0), key=lambda i: cur[i].bit_count())
            bit = (cur[b] & -cur[b]).bit_length() - 1
            cur[b] ^= 1 << bit
            ops_rev.append((pcols[bit], non_pcols[b]))

    qc = QuantumCircuit(N, name="ame64_hex_cse16")
    for pc in pcols:
        qc.h(pc)
    for ctrl, tgt in reversed(ops_rev):
        qc.cx(ctrl, tgt)

    # Sanity-check exact stabilizer equivalence against systematic 24-CNOT encoder
    qc_sys = QuantumCircuit(N)
    for pc in pcols:
        qc_sys.h(pc)
    for i, pc in enumerate(pcols):
        for col in range(N):
            if col != pc and ((rref[i] >> col) & 1):
                qc_sys.cx(pc, col)
    assert QkStab(qc).equiv(QkStab(qc_sys)), "CSE Hexacode circuit failed equivalence check!"
    return qc


def build_ring_c6_2_circuit() -> QuantumCircuit:
    """12-CZ Ring C_6^{otimes 2} baseline (QPU p holds qubits 2p, 2p+1)."""
    qc = QuantumCircuit(12, name="ring_c6_2")
    for q in range(12):
        qc.h(q)
    for c in range(2):
        for p in range(6):
            qc.cz(2 * p + c, 2 * ((p + 1) % 6) + c)
    return qc


# ---------------------------------------------------------------------------
# 2. Universal Single-QPU Local Pauli Decoder & Exact Stabilizer Extractor
# ---------------------------------------------------------------------------

def _pauli_char_on_qubit(mx: int, mz: int, q: int) -> str:
    bx = (mx >> q) & 1
    bz = (mz >> q) & 1
    if bx and bz:
        return "Y"
    if bx:
        return "X"
    if bz:
        return "Z"
    return "I"


def build_local_decoder(
    measured_paulis: Sequence[Pauli],
) -> Tuple[QuantumCircuit, Dict[int, Tuple[int, int]], Dict[int, str]]:
    """
    Compile 6 single-QPU 2-qubit local Pauli measurements (one per QPU p = 0..5) into
    a minimal local decoding circuit `dec_qc` (0 CNOTs for weight-1 Paulis, 1 CNOT for
    weight-2 Paulis), returning:
      - dec_qc: 12-qubit local single-QPU Clifford circuit
      - qpu_roles: {p: (helper_qubit, active_qubit)}
      - helper_basis: {helper_qubit: 'X'|'Y'|'Z'} measurement basis after dec_qc
    """
    dec = QuantumCircuit(12, name="local_dec")
    qpu_roles: Dict[int, Tuple[int, int]] = {}
    helper_basis: Dict[int, str] = {}

    for mx, mz in measured_paulis:
        supp = mx | mz
        q_low = (supp & -supp).bit_length() - 1
        p = q_low // 2
        q0, q1 = 2 * p, 2 * p + 1
        c0 = _pauli_char_on_qubit(mx, mz, q0)
        c1 = _pauli_char_on_qubit(mx, mz, q1)
        assert c0 != "I" or c1 != "I"

        if c1 == "I":
            qpu_roles[p] = (q0, q1)
            helper_basis[q0] = c0
        elif c0 == "I":
            qpu_roles[p] = (q1, q0)
            helper_basis[q1] = c1
        else:
            # Weight-2 local Pauli c0 x c1: rotate both to Z, apply CNOT(q0, q1) so Z0 Z1 -> I0 Z1
            for q, ch in ((q0, c0), (q1, c1)):
                if ch == "X":
                    dec.h(q)
                elif ch == "Y":
                    dec.sdg(q)
                    dec.h(q)
            dec.cx(q0, q1)
            qpu_roles[p] = (q1, q0)
            helper_basis[q1] = "Z"

    assert len(qpu_roles) == 6
    return dec, qpu_roles, helper_basis


def enumerate_stabilizers_after_decoder(
    prep_qc: QuantumCircuit,
    dec_qc: QuantumCircuit,
    helper_basis: Dict[int, str],
) -> List[Tuple[Dict[int, str], List[int], int]]:
    """
    Enumerate all Hermitian stabilizers of `dec_qc o prep_qc |0^12>` that act solely in
    `helper_basis[q]` (or I) on helper qubits.
    Returns list of (active_paulis_dict, full_support_qubits, sign_pm1).
    """
    full = prep_qc.compose(dec_qc)
    cl = Clifford(full)
    qk_gens = [QkPauli(s) for s in cl.to_dict()["stabilizer"]]
    N = 12

    all_stabs: List[QkPauli] = [QkPauli("I" * N)]
    for g in qk_gens:
        all_stabs = all_stabs + [p.compose(g) for p in all_stabs]

    valid: List[Tuple[Dict[int, str], List[int], int]] = []
    for P in all_stabs:
        if P.phase % 2 != 0:
            continue
        lbl = P.to_label()
        if lbl[0] in "+-":
            sign = -1 if lbl[0] == "-" else +1
            body = lbl[1:]
        else:
            sign = +1
            body = lbl

        ok = True
        active_ops: Dict[int, str] = {}
        support: List[int] = []
        for q in range(N):
            ch = body[N - 1 - q]
            if q in helper_basis:
                if ch not in ("I", helper_basis[q]):
                    ok = False
                    break
                if ch != "I":
                    support.append(q)
            else:
                if ch != "I":
                    active_ops[q] = ch
                    support.append(q)
        if ok:
            valid.append((active_ops, support, sign))
    return valid


def extract_component_stabilizers(
    valid_stabs: Sequence[Tuple[Dict[int, str], List[int], int]],
    comp_active_qubits: Sequence[int],
) -> List[Tuple[Dict[int, str], List[int], int]]:
    """Return the exact 2^k - 1 non-identity stabilizers supported exclusively on `comp_active_qubits`."""
    cset = set(comp_active_qubits)
    found: List[Tuple[Dict[int, str], List[int], int]] = []
    seen_keys = set()
    for active_ops, support, sign in valid_stabs:
        if active_ops and set(active_ops.keys()).issubset(cset):
            key = tuple(sorted(active_ops.items()))
            if key not in seen_keys:
                seen_keys.add(key)
                found.append((active_ops, support, sign))
    expected = (1 << len(comp_active_qubits)) - 1
    assert len(found) == expected, f"Expected {expected} stabilizers on {comp_active_qubits}, got {len(found)}"
    return found


def append_basis_readout(
    prep_qc: QuantumCircuit,
    dec_qc: QuantumCircuit,
    helper_basis: Dict[int, str],
    active_bases: Dict[int, str],
    name: str,
) -> QuantumCircuit:
    """Append local single-qubit basis rotations and terminal Z measurements."""
    qc = prep_qc.compose(dec_qc)
    qc.name = name
    for q in range(12):
        b = helper_basis[q] if q in helper_basis else active_bases.get(q, "Z")
        if b == "X":
            qc.h(q)
        elif b == "Y":
            qc.sdg(q)
            qc.h(q)
    qc.measure_all()
    return qc


# ---------------------------------------------------------------------------
# 3. Build the Complete 25-Circuit Experiment Suite & Metadata
# ---------------------------------------------------------------------------

def build_experiment_suite() -> Tuple[List[QuantumCircuit], Dict[str, Any]]:
    """
    Construct all 25 static circuits plus exact classical decoding metadata for:
      1. Prop. 3:  2-setting CSS verification of 12q AME(6,4)  (2 circuits)
      2. Thm. 2:   3 distinct 3-pair matchings on AME(6,4)     (9 circuits)
      3. Thm. 3:   r=2 (1-check) and r=1 (2-check) heralding   (6 circuits)
      4. Prop. 2:  (3,3) two simultaneous 3-QPU GHZ states     (5 circuits)
      5. Baseline: Ring C_6^{otimes 2} antipodal matching      (3 circuits)
    """
    bundle = hexacode_ame64()
    ame_prep = build_hexacode_cse_circuit()
    ring_prep = build_ring_c6_2_circuit()

    circuits: List[QuantumCircuit] = []
    meta: Dict[str, Any] = {"experiments": {}}

    def add_circuit(qc: QuantumCircuit) -> int:
        idx = len(circuits)
        circuits.append(qc)
        return idx

    # ---- Exp 1: Prop. 3 (2-setting CSS verification) ----
    x_gens = [gx for gx, gz in bundle.state.gens if gz == 0]
    z_gens = [gz for gx, gz in bundle.state.gens if gx == 0]

    qc_vx = ame_prep.copy()
    qc_vx.name = "exp1_verif_X"
    for q in range(12):
        qc_vx.h(q)
    qc_vx.measure_all()
    idx_vx = add_circuit(qc_vx)

    qc_vz = ame_prep.copy()
    qc_vz.name = "exp1_verif_Z"
    qc_vz.measure_all()
    idx_vz = add_circuit(qc_vz)

    meta["experiments"]["prop3_css_verification"] = {
        "circuit_X": idx_vx,
        "circuit_Z": idx_vz,
        "x_gens": x_gens,
        "z_gens": z_gens,
    }

    # ---- Exp 2: Thm. 2 (3 distinct matchings from the SAME 12q AME(6,4) state) ----
    all_m = generate_matchings(6, 3)
    m_antipodal = ((0, 3), (1, 4), (2, 5))
    m_adj = ((0, 1), (2, 3), (4, 5))
    # Pick one of the 5/15 higher-weight matchings with minimal local CNOTs
    m_hard = None
    best_hard_cnot = 99
    for m_cand in all_m:
        sc = optimize_matching_witness(bundle, m_cand)
        assert sc is not None
        if sc.total_weight_sum > 42:
            d_tmp, _, _ = build_local_decoder(sc.measured_paulis)
            nc = d_tmp.count_ops().get("cx", 0)
            if nc < best_hard_cnot:
                best_hard_cnot = nc
                m_hard = m_cand
    assert m_hard is not None

    matching_specs = [
        ("antipodal", m_antipodal),
        ("adjacent", m_adj),
        ("hard_class", m_hard),
    ]
    exp2_meta: Dict[str, Any] = {}
    antipodal_cache: Dict[str, Any] = {}

    for label, matching in matching_specs:
        sched = optimize_matching_witness(bundle, matching)
        assert sched is not None
        dec_qc, qpu_roles, helper_basis = build_local_decoder(sched.measured_paulis)
        valid_stabs = enumerate_stabilizers_after_decoder(ame_prep, dec_qc, helper_basis)

        pair_records: Dict[str, Any] = {}
        # Collect the 3 stabilizers per pair; pair them into 3 simultaneous settings!
        per_pair_stabs = []
        for u, v in matching:
            au, av = qpu_roles[u][1], qpu_roles[v][1]
            st3 = extract_component_stabilizers(valid_stabs, [au, av])
            # Order stably by Pauli on au: X, Y, Z
            st3_sorted = sorted(st3, key=lambda item: item[0][au])
            per_pair_stabs.append(((u, v), (au, av), st3_sorted))

        setting_indices = []
        for s_idx in range(3):
            active_bases: Dict[int, str] = {}
            for (u, v), (au, av), st3_sorted in per_pair_stabs:
                ops, _, _ = st3_sorted[s_idx]
                active_bases[au] = ops[au]
                active_bases[av] = ops[av]
            qc = append_basis_readout(
                ame_prep, dec_qc, helper_basis, active_bases, f"exp2_{label}_s{s_idx}"
            )
            setting_indices.append(add_circuit(qc))

        for (u, v), (au, av), st3_sorted in per_pair_stabs:
            pair_records[f"({u},{v})"] = [
                {
                    "circuit_idx": setting_indices[s_idx],
                    "basis": f"{st3_sorted[s_idx][0][au]}{st3_sorted[s_idx][0][av]}",
                    "support": st3_sorted[s_idx][1],
                    "sign": st3_sorted[s_idx][2],
                }
                for s_idx in range(3)
            ]

        exp2_meta[label] = {
            "matching": [list(p) for p in matching],
            "lifted_weights": [list(w) for w in sched.lifted_weights],
            "local_dec_cnots": int(dec_qc.count_ops().get("cx", 0)),
            "pairs": pair_records,
        }
        if label == "antipodal":
            antipodal_cache = {
                "dec_qc": dec_qc,
                "qpu_roles": qpu_roles,
                "helper_basis": helper_basis,
                "per_pair_stabs": per_pair_stabs,
            }

    meta["experiments"]["thm2_dynamic_matchings"] = exp2_meta

    # ---- Exp 3: Thm. 3 (Free non-peak heralding at r=2 [1 check] and r=1 [2 checks]) ----
    dec_ap = antipodal_cache["dec_qc"]
    roles_ap = antipodal_cache["qpu_roles"]
    hbasis_ap = antipodal_cache["helper_basis"]
    pps = antipodal_cache["per_pair_stabs"]  # [(p0, (a0,b0), st3), (p1, ...), (p2, ...)]

    # Helper to find the pure-Z and pure-X stabilizer on a given pair entry
    def find_basis_stab(st3_list, qa, qb, want_b):
        for ops, supp, sgn in st3_list:
            if ops[qa] == want_b and ops[qb] == want_b:
                return ops, supp, sgn
        raise RuntimeError(f"Missing {want_b}{want_b} stabilizer")

    (_, (a2, b2), st3_p2) = pps[2]
    (_, (a1, b1), st3_p1) = pps[1]
    _, chk_p2_z_supp, chk_p2_z_sgn = find_basis_stab(st3_p2, a2, b2, "Z")
    _, chk_p1_x_supp, chk_p1_x_sgn = find_basis_stab(st3_p1, a1, b1, "X")

    # 3a) r = 2 (active pairs 0 & 1, unused pair 2 measured in Z)
    r2_indices = []
    for s_idx in range(3):
        ab = {}
        for idx_p in (0, 1):
            (_, (au, av), st3_s) = pps[idx_p]
            ops, _, _ = st3_s[s_idx]
            ab[au] = ops[au]
            ab[av] = ops[av]
        ab[a2] = "Z"
        ab[b2] = "Z"
        qc = append_basis_readout(ame_prep, dec_ap, hbasis_ap, ab, f"exp3_r2_herald_s{s_idx}")
        r2_indices.append(add_circuit(qc))

    r2_pairs = {}
    for idx_p in (0, 1):
        (u, v), (au, av), st3_s = pps[idx_p]
        r2_pairs[f"({u},{v})"] = [
            {
                "circuit_idx": r2_indices[s_idx],
                "basis": f"{st3_s[s_idx][0][au]}{st3_s[s_idx][0][av]}",
                "support": st3_s[s_idx][1],
                "sign": st3_s[s_idx][2],
            }
            for s_idx in range(3)
        ]

    # 3b) r = 1 (active pair 0, unused pair 1 in X [X-check] and unused pair 2 in Z [Z-check])
    r1_indices = []
    (u0, v0), (a0, b0), st3_p0 = pps[0]
    for s_idx in range(3):
        ops, _, _ = st3_p0[s_idx]
        ab = {a0: ops[a0], b0: ops[b0], a1: "X", b1: "X", a2: "Z", b2: "Z"}
        qc = append_basis_readout(ame_prep, dec_ap, hbasis_ap, ab, f"exp3_r1_herald_s{s_idx}")
        r1_indices.append(add_circuit(qc))

    r1_pair = [
        {
            "circuit_idx": r1_indices[s_idx],
            "basis": f"{st3_p0[s_idx][0][a0]}{st3_p0[s_idx][0][b0]}",
            "support": st3_p0[s_idx][1],
            "sign": st3_p0[s_idx][2],
        }
        for s_idx in range(3)
    ]

    meta["experiments"]["thm3_heralding"] = {
        "r2": {
            "active_pairs": r2_pairs,
            "checks": [{"name": "Z_(2,5)", "support": chk_p2_z_supp, "sign": chk_p2_z_sgn}],
        },
        "r1": {
            "active_pair": f"({u0},{v0})",
            "stabilizers": r1_pair,
            "checks": [
                {"name": "X_(1,4)", "support": chk_p1_x_supp, "sign": chk_p1_x_sgn},
                {"name": "Z_(2,5)", "support": chk_p2_z_supp, "sign": chk_p2_z_sgn},
            ],
        },
    }

    # ---- Exp 4: Prop. 2 (Multipartite (3,3) two simultaneous 3-QPU GHZ states) ----
    # Search across all 10 (3,3) partitions for the schedule with minimum local decoding CNOTs!
    best_33 = None
    best_33_cnots = 99
    for comp0 in [(0, 1, 2), (0, 1, 3), (0, 2, 4), (0, 1, 4), (0, 2, 3)]:
        comp1 = tuple(p for p in range(6) if p not in comp0)
        meas_33 = find_6qpu_partition_schedule(bundle.state, (comp0, comp1))
        if meas_33 is not None:
            d33, r33, hb33 = build_local_decoder(meas_33)
            nc = d33.count_ops().get("cx", 0)
            if nc < best_33_cnots:
                best_33_cnots = nc
                best_33 = ((comp0, comp1), d33, r33, hb33)
    assert best_33 is not None
    (g1, g2), dec_33, roles_33, hbasis_33 = best_33
    valid_33 = enumerate_stabilizers_after_decoder(ame_prep, dec_33, hbasis_33)

    g1_qs = [roles_33[p][1] for p in g1]
    g2_qs = [roles_33[p][1] for p in g2]
    st_g1 = extract_component_stabilizers(valid_33, g1_qs)  # 7 stabilizers
    st_g2 = extract_component_stabilizers(valid_33, g2_qs)  # 7 stabilizers

    # Split each 7-stabilizer GHZ group into: 3 weight-2 (1 setting!) + 4 weight-3 (4 settings!)
    g1_w2 = [s for s in st_g1 if len(s[0]) == 2]
    g1_w3 = [s for s in st_g1 if len(s[0]) == 3]
    g2_w2 = [s for s in st_g2 if len(s[0]) == 2]
    g2_w3 = [s for s in st_g2 if len(s[0]) == 3]
    assert len(g1_w2) == 3 and len(g1_w3) == 4 and len(g2_w2) == 3 and len(g2_w3) == 4

    # Setting 0: simultaneous weight-2 basis for both GHZ states
    ab_w2: Dict[int, str] = {}
    for ops, _, _ in g1_w2 + g2_w2:
        for q, ch in ops.items():
            if q in ab_w2:
                assert ab_w2[q] == ch
            ab_w2[q] = ch
    idx_ghz_w2 = add_circuit(
        append_basis_readout(ame_prep, dec_33, hbasis_33, ab_w2, "exp4_ghz33_w2")
    )

    # Settings 1..4: pair up the 4 weight-3 stabilizers of G1 with the 4 weight-3 stabilizers of G2
    ghz_w3_indices = []
    for k_idx in range(4):
        ab_w3 = {}
        ab_w3.update(g1_w3[k_idx][0])
        ab_w3.update(g2_w3[k_idx][0])
        ghz_w3_indices.append(
            add_circuit(
                append_basis_readout(ame_prep, dec_33, hbasis_33, ab_w3, f"exp4_ghz33_w3_{k_idx}")
            )
        )

    def pack_ghz_meta(w2_list, w3_list):
        entries = [
            {"circuit_idx": idx_ghz_w2, "support": supp, "sign": sgn, "weight": 2}
            for _, supp, sgn in w2_list
        ]
        for k_idx, (_, supp, sgn) in enumerate(w3_list):
            entries.append(
                {"circuit_idx": ghz_w3_indices[k_idx], "support": supp, "sign": sgn, "weight": 3}
            )
        return entries

    meta["experiments"]["prop2_multipartite_ghz33"] = {
        "partition": [list(g1), list(g2)],
        "local_dec_cnots": int(dec_33.count_ops().get("cx", 0)),
        "groups": {
            f"GHZ{g1}": pack_ghz_meta(g1_w2, g1_w3),
            f"GHZ{g2}": pack_ghz_meta(g2_w2, g2_w3),
        },
    }

    # ---- Exp 5: Ring C_6^{otimes 2} Antipodal Baseline (same 12 physical qubits) ----
    ring_st = ring_baseline(6, m=2)
    ring_meas = optimize_6qpu_ring_matching_schedule(ring_st, m_antipodal)
    assert ring_meas is not None
    dec_ring, roles_ring, hbasis_ring = build_local_decoder(ring_meas)
    valid_ring = enumerate_stabilizers_after_decoder(ring_prep, dec_ring, hbasis_ring)

    ring_per_pair = []
    for u, v in m_antipodal:
        au, av = roles_ring[u][1], roles_ring[v][1]
        st3 = sorted(
            extract_component_stabilizers(valid_ring, [au, av]),
            key=lambda item: item[0][au],
        )
        ring_per_pair.append(((u, v), (au, av), st3))

    ring_indices = []
    for s_idx in range(3):
        ab = {}
        for _, (au, av), st3_s in ring_per_pair:
            ops, _, _ = st3_s[s_idx]
            ab[au] = ops[au]
            ab[av] = ops[av]
        ring_indices.append(
            add_circuit(
                append_basis_readout(ring_prep, dec_ring, hbasis_ring, ab, f"exp5_ring_antipodal_s{s_idx}")
            )
        )

    ring_pairs_meta = {}
    for (u, v), (au, av), st3_s in ring_per_pair:
        ring_pairs_meta[f"({u},{v})"] = [
            {
                "circuit_idx": ring_indices[s_idx],
                "basis": f"{st3_s[s_idx][0][au]}{st3_s[s_idx][0][av]}",
                "support": st3_s[s_idx][1],
                "sign": st3_s[s_idx][2],
            }
            for s_idx in range(3)
        ]

    meta["experiments"]["baseline_ring_antipodal"] = {
        "matching": [list(p) for p in m_antipodal],
        "local_dec_cnots": int(dec_ring.count_ops().get("cx", 0)),
        "pairs": ring_pairs_meta,
    }

    meta["circuit_names"] = [c.name for c in circuits]
    return circuits, meta


# ---------------------------------------------------------------------------
# 4. Calibration-Aware Low-Error 12-Qubit Heavy-Hex Layout Selection
# ---------------------------------------------------------------------------

def score_transpiled_circuit(tqc: QuantumCircuit, backend: Any) -> Tuple[float, int, int]:
    """
    Estimate total circuit success probability from backend target 2Q, 1Q, and readout
    errors: returns (estimated_success_prob, cz_count, cz_depth).
    """
    target = backend.target
    log_surv = 0.0
    cz_count = 0
    for inst in tqc.data:
        name = inst.operation.name
        qargs = tuple(tqc.find_bit(q).index for q in inst.qubits)
        if name in ("cz", "ecr", "cx"):
            cz_count += 1
        if name in target and qargs in target[name]:
            props = target[name][qargs]
            if props is not None and props.error is not None:
                err = min(0.5, max(0.0, float(props.error)))
                log_surv += math.log(1.0 - err)
    cz_depth = tqc.depth(lambda inst: inst.operation.name in ("cz", "ecr", "cx"))
    return math.exp(log_surv), cz_count, cz_depth


def _extract_12q_layout(tqc: QuantumCircuit, orig_qc: QuantumCircuit) -> List[int]:
    """Extract the 12 physical qubit indices ordered by virtual qubit 0..11 of `orig_qc`."""
    vbits = tqc.layout.initial_layout.get_virtual_bits()
    non_anc = [
        (q, phys)
        for q, phys in vbits.items()
        if getattr(q, "_register", None) is None or q._register.name != "ancilla"
    ]
    orig_index = {q: i for i, q in enumerate(orig_qc.qubits)}
    non_anc_sorted = sorted(non_anc, key=lambda item: orig_index.get(item[0], item[1]))
    layout = [int(phys) for _, phys in non_anc_sorted[:12]]
    assert len(layout) == 12 and len(set(layout)) == 12, f"Invalid extracted layout: {layout}"
    return layout


def transpile_suite_for_backend(
    circuits: Sequence[QuantumCircuit],
    backend: Any,
    layout_trials: int = 30,
) -> Tuple[List[QuantumCircuit], Dict[str, Any]]:
    """
    1. Search `layout_trials` SABRE transpilations of the core 12q AME(6,4) circuit
       to find the highest estimated-fidelity 12-qubit physical patch on `backend`.
    2. Independently search `layout_trials` SABRE transpilations for the Ring C_6^2
       antipodal baseline so Ring gets an equally optimal heavy-hex layout (100% fair).
    3. Lock each family to its own optimal 12-qubit layout and pick the best of 8
       routing seeds per circuit by estimated hardware success probability.
    """
    # Use target=backend.target (not backend=backend) to avoid qiskit 1.4 / ibm-runtime 0.44
    # ibm_dynamic_circuits translation-plugin mismatch while preserving full target calibration.
    target = backend.target

    # Anchor 1: AME(6,4) (exp1_verif_Z)
    ame_anchor = circuits[1]
    best_ame_score = -1.0
    best_ame_tqc = None
    best_ame_stats = (0.0, 999, 999)
    for seed in range(layout_trials):
        tqc = transpile(
            ame_anchor,
            target=target,
            optimization_level=3,
            translation_method="translator",
            seed_transpiler=seed,
        )
        sc, ncz, dcz = score_transpiled_circuit(tqc, backend)
        if sc > best_ame_score:
            best_ame_score = sc
            best_ame_tqc = tqc
            best_ame_stats = (sc, ncz, dcz)
    assert best_ame_tqc is not None
    ame_layout = _extract_12q_layout(best_ame_tqc, ame_anchor)

    # Anchor 2: Ring C_6^2 antipodal baseline (own optimal layout for fair comparison!)
    ring_anchor = next(c for c in circuits if c.name.startswith("exp5_ring_"))
    best_ring_score = -1.0
    best_ring_tqc = None
    best_ring_stats = (0.0, 999, 999)
    for seed in range(layout_trials):
        tqc = transpile(
            ring_anchor,
            target=target,
            optimization_level=3,
            translation_method="translator",
            seed_transpiler=seed,
        )
        sc, ncz, dcz = score_transpiled_circuit(tqc, backend)
        if sc > best_ring_score:
            best_ring_score = sc
            best_ring_tqc = tqc
            best_ring_stats = (sc, ncz, dcz)
    assert best_ring_tqc is not None
    ring_layout = _extract_12q_layout(best_ring_tqc, ring_anchor)

    transpiled: List[QuantumCircuit] = []
    per_circuit_stats: List[Dict[str, Any]] = []
    for c in circuits:
        use_layout = ring_layout if c.name.startswith("exp5_ring_") else ame_layout
        best_c = None
        best_c_score = -1.0
        best_c_meta = (0.0, 999, 999)
        for seed in range(8):
            tc = transpile(
                c,
                target=target,
                initial_layout=use_layout,
                optimization_level=3,
                translation_method="translator",
                seed_transpiler=seed,
            )
            sc, ncz, dcz = score_transpiled_circuit(tc, backend)
            if sc > best_c_score:
                best_c_score = sc
                best_c = tc
                best_c_meta = (sc, ncz, dcz)
        assert best_c is not None
        transpiled.append(best_c)
        per_circuit_stats.append(
            {
                "name": c.name,
                "est_success": round(best_c_meta[0], 4),
                "twoq_count": best_c_meta[1],
                "twoq_depth": best_c_meta[2],
            }
        )

    info = {
        "backend_name": backend.name,
        "physical_layout": ame_layout,
        "ring_physical_layout": ring_layout,
        "anchor_est_success": round(best_ame_stats[0], 4),
        "anchor_twoq_count": best_ame_stats[1],
        "anchor_twoq_depth": best_ame_stats[2],
        "ring_anchor_est_success": round(best_ring_stats[0], 4),
        "ring_anchor_twoq_count": best_ring_stats[1],
        "ring_anchor_twoq_depth": best_ring_stats[2],
        "circuits": per_circuit_stats,
    }
    return transpiled, info


# ---------------------------------------------------------------------------
# 5. Exact Statistical Analysis (Expectations, Heralding, CSS Audit, GHZ)
# ---------------------------------------------------------------------------

def parity_expectation(
    counts: Dict[str, int],
    support: Sequence[int],
    sign: int,
    checks: Sequence[Dict[str, Any]] = (),
) -> Tuple[float, float, float]:
    """
    Compute <sign * prod_{q in support} Z_q> optionally post-selected on all
    `checks` evaluating to +1. Returns (mean, std_err, p_accept).
    """
    tot = sum(counts.values())
    acc_shots = 0
    val_sum = 0.0
    for bitstr, cnt in counts.items():
        L = len(bitstr)
        passed = True
        for chk in checks:
            cpar = 0
            for q in chk["support"]:
                cpar ^= int(bitstr[L - 1 - q])
            if chk["sign"] * (1 if cpar == 0 else -1) != 1:
                passed = False
                break
        if not passed:
            continue
        acc_shots += cnt
        par = 0
        for q in support:
            par ^= int(bitstr[L - 1 - q])
        val_sum += cnt * (sign * (1.0 if par == 0 else -1.0))

    p_acc = acc_shots / tot if tot > 0 else 0.0
    if acc_shots == 0:
        return 0.0, 0.0, 0.0
    mean = val_sum / acc_shots
    se = math.sqrt(max(0.0, 1.0 - mean * mean) / acc_shots)
    return mean, se, p_acc


def css_pass_rate(counts: Dict[str, int], gen_masks: Sequence[int]) -> Tuple[float, float]:
    """Fraction of shots simultaneously satisfying all 6 CSS generators (+ binomial SE)."""
    tot = sum(counts.values())
    ok = 0
    for bitstr, cnt in counts.items():
        bits = int(bitstr, 2)
        if all(((bits & g).bit_count() & 1) == 0 for g in gen_masks):
            ok += cnt
    p = ok / tot
    se = math.sqrt(max(0.0, p * (1.0 - p)) / tot)
    return p, se


def analyze_results(meta: Dict[str, Any], all_counts: List[Dict[str, int]], assert_ideal: bool = False) -> Dict[str, Any]:
    """Compute and print publication-ready summary across all 5 experiments."""
    exps = meta["experiments"]
    summary: Dict[str, Any] = {}

    print("\n" + "=" * 82)
    print("EXP 1 — PROPOSITION 3: 2-SETTING CSS VERIFICATION OF 12-QUBIT AME(6, 4)")
    print("=" * 82)
    e1 = exps["prop3_css_verification"]
    px, sex = css_pass_rate(all_counts[e1["circuit_X"]], e1["x_gens"])
    pz, sez = css_pass_rate(all_counts[e1["circuit_Z"]], e1["z_gens"])
    p_avg = 0.5 * (px + pz)
    p_se = 0.5 * math.sqrt(sex * sex + sez * sez)
    f_lb = max(0.0, 1.0 - 2.0 * (1.0 - p_avg))
    f_lb_se = 2.0 * p_se
    print(f"  p_pass(all-X) = {px:.4f} ± {sex:.4f}   |   p_pass(all-Z) = {pz:.4f} ± {sez:.4f}")
    print(f"  Certified 12-qubit global fidelity lower bound: F_AME >= {f_lb:.4f} ± {f_lb_se:.4f}")
    if assert_ideal:
        assert abs(px - 1.0) < 1e-9 and abs(pz - 1.0) < 1e-9
    summary["prop3_css_verification"] = {
        "p_X": px, "se_X": sex, "p_Z": pz, "se_Z": sez, "F_AME_lb": f_lb, "se_lb": f_lb_se
    }

    print("\n" + "=" * 82)
    print("EXP 2 — THEOREM 2: DYNAMIC RECONFIGURABILITY (3 MATCHINGS, 3 PAIRS EACH)")
    print("=" * 82)
    exp2_sum: Dict[str, Any] = {}
    for label, mdata in exps["thm2_dynamic_matchings"].items():
        print(f"  Matching [{label}] {mdata['matching']}  (weights={mdata['lifted_weights']}, local CNOTs={mdata['local_dec_cnots']}):")
        f_list = []
        p_out = {}
        for pname, stabs in mdata["pairs"].items():
            vals, ses = [], []
            for st in stabs:
                m, se, _ = parity_expectation(all_counts[st["circuit_idx"]], st["support"], st["sign"])
                vals.append(m)
                ses.append(se)
            f_val = 0.25 * (1.0 + sum(vals))
            f_se = 0.25 * math.sqrt(sum(s * s for s in ses))
            f_list.append(f_val)
            p_out[pname] = {"F": f_val, "se": f_se}
            basis_str = ", ".join(f"{st['basis']}={v:.3f}" for st, v in zip(stabs, vals))
            print(f"    Pair {pname}: F = {f_val:.4f} ± {f_se:.4f}   ({basis_str})")
            if assert_ideal:
                assert abs(f_val - 1.0) < 1e-9, f"Ideal mismatch on {label} {pname}: {f_val}"
        print(f"    -> Mean 3-pair fidelity: {np.mean(f_list):.4f}")
        exp2_sum[label] = {"mean_F": float(np.mean(f_list)), "pairs": p_out}
    summary["thm2_dynamic_matchings"] = exp2_sum

    print("\n" + "=" * 82)
    print("EXP 3 — THEOREM 3: FREE NON-PEAK ERROR HERALDING (ANTIPODAL MATCHING)")
    print("=" * 82)
    e3 = exps["thm3_heralding"]
    # r = 2 (1 check)
    r2_raw, r2_her, r2_acc = [], [], []
    print("  [r = 2, 1 free check Z_(2,5)]:")
    for pname, stabs in e3["r2"]["active_pairs"].items():
        raw_v, her_v, her_s, pa_v = [], [], [], []
        for st in stabs:
            mr, _, _ = parity_expectation(all_counts[st["circuit_idx"]], st["support"], st["sign"])
            mh, sh, pa = parity_expectation(
                all_counts[st["circuit_idx"]], st["support"], st["sign"], e3["r2"]["checks"]
            )
            raw_v.append(mr)
            her_v.append(mh)
            her_s.append(sh)
            pa_v.append(pa)
        fr = 0.25 * (1.0 + sum(raw_v))
        fh = 0.25 * (1.0 + sum(her_v))
        sh_f = 0.25 * math.sqrt(sum(s * s for s in her_s))
        pa_m = float(np.mean(pa_v))
        r2_raw.append(fr)
        r2_her.append(fh)
        r2_acc.append(pa_m)
        print(f"    Pair {pname}: raw {fr:.4f} -> heralded {fh:.4f} ± {sh_f:.4f}  (ΔF = {(fh-fr)*100:+.2f} pp, p_acc = {pa_m*100:.1f}%)")
        if assert_ideal:
            assert abs(fr - 1.0) < 1e-9 and abs(fh - 1.0) < 1e-9 and abs(pa_m - 1.0) < 1e-9
    print(f"    -> Mean r=2: raw {np.mean(r2_raw):.4f} -> heralded {np.mean(r2_her):.4f} (ΔF = {(np.mean(r2_her)-np.mean(r2_raw))*100:+.2f} pp, p_acc = {np.mean(r2_acc)*100:.1f}%)")

    # r = 1 (2 checks: X_(1,4) and Z_(2,5))
    r1_stabs = e3["r1"]["stabilizers"]
    r1_checks = e3["r1"]["checks"]
    raw_v, c1_v, c2_v, c2_s, pa1_v, pa2_v = [], [], [], [], [], []
    for st in r1_stabs:
        mr, _, _ = parity_expectation(all_counts[st["circuit_idx"]], st["support"], st["sign"])
        m1, _, pa1 = parity_expectation(all_counts[st["circuit_idx"]], st["support"], st["sign"], [r1_checks[1]])
        m2, s2, pa2 = parity_expectation(all_counts[st["circuit_idx"]], st["support"], st["sign"], r1_checks)
        raw_v.append(mr)
        c1_v.append(m1)
        c2_v.append(m2)
        c2_s.append(s2)
        pa1_v.append(pa1)
        pa2_v.append(pa2)
    fr1 = 0.25 * (1.0 + sum(raw_v))
    f1c = 0.25 * (1.0 + sum(c1_v))
    f2c = 0.25 * (1.0 + sum(c2_v))
    s2c = 0.25 * math.sqrt(sum(s * s for s in c2_s))
    pa2_m = float(np.mean(pa2_v))
    print(f"  [r = 1, 2 free checks X_(1,4) & Z_(2,5)] Pair {e3['r1']['active_pair']}:")
    print(f"    raw {fr1:.4f} -> 1-check {f1c:.4f} -> 2-check {f2c:.4f} ± {s2c:.4f}  (ΔF = {(f2c-fr1)*100:+.2f} pp, p_acc = {pa2_m*100:.1f}%)")
    if assert_ideal:
        assert abs(fr1 - 1.0) < 1e-9 and abs(f2c - 1.0) < 1e-9 and abs(pa2_m - 1.0) < 1e-9
    summary["thm3_heralding"] = {
        "r2_raw_mean": float(np.mean(r2_raw)),
        "r2_heralded_mean": float(np.mean(r2_her)),
        "r2_p_accept": float(np.mean(r2_acc)),
        "r1_raw": fr1,
        "r1_1check": f1c,
        "r1_2check": f2c,
        "r1_2check_se": s2c,
        "r1_p_accept": pa2_m,
    }

    print("\n" + "=" * 82)
    print("EXP 4 — PROPOSITION 2: SIMULTANEOUS MULTIPARTITE (3, 3) TWO-GHZ EXTRACTION")
    print("=" * 82)
    e4 = exps["prop2_multipartite_ghz33"]
    print(f"  Partition {e4['partition']}  (local decoding CNOTs={e4['local_dec_cnots']}):")
    e4_sum = {}
    for gname, entries in e4["groups"].items():
        vals, ses = [], []
        for ent in entries:
            m, se, _ = parity_expectation(all_counts[ent["circuit_idx"]], ent["support"], ent["sign"])
            vals.append(m)
            ses.append(se)
        f_ghz = (1.0 + sum(vals)) / 8.0
        f_se = math.sqrt(sum(s * s for s in ses)) / 8.0
        print(f"    {gname}: exact 8-stabilizer F_GHZ3 = {f_ghz:.4f} ± {f_se:.4f}  (> 0.50 genuine tripartite witness)")
        if assert_ideal:
            assert abs(f_ghz - 1.0) < 1e-9, f"Ideal mismatch on {gname}: {f_ghz}"
        e4_sum[gname] = {"F_GHZ3": f_ghz, "se": f_se}
    summary["prop2_multipartite_ghz33"] = e4_sum

    print("\n" + "=" * 82)
    print("EXP 5 — BASELINE: RING C_6^{otimes 2} ANTIPODAL MATCHING (SAME 12 QUBITS)")
    print("=" * 82)
    e5 = exps["baseline_ring_antipodal"]
    print(f"  Matching {e5['matching']}  (local decoding CNOTs={e5['local_dec_cnots']}):")
    rf_list = []
    r_out = {}
    for pname, stabs in e5["pairs"].items():
        vals, ses = [], []
        for st in stabs:
            m, se, _ = parity_expectation(all_counts[st["circuit_idx"]], st["support"], st["sign"])
            vals.append(m)
            ses.append(se)
        f_val = 0.25 * (1.0 + sum(vals))
        f_se = 0.25 * math.sqrt(sum(s * s for s in ses))
        rf_list.append(f_val)
        r_out[pname] = {"F": f_val, "se": f_se}
        print(f"    Pair {pname}: F = {f_val:.4f} ± {f_se:.4f}")
        if assert_ideal:
            assert abs(f_val - 1.0) < 1e-9, f"Ideal mismatch on Ring {pname}: {f_val}"
    print(f"    -> Mean Ring C_6^2 antipodal fidelity: {np.mean(rf_list):.4f}")
    summary["baseline_ring_antipodal"] = {"mean_F": float(np.mean(rf_list)), "pairs": r_out}

    return summary


# ---------------------------------------------------------------------------
# 6. Main CLI (ideal / fake / hardware / analyze)
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="IBM Quantum Heron 12q AME(6,4) hardware proof-of-principle suite.")
    parser.add_argument(
        "--mode",
        choices=["ideal", "fake", "hardware", "analyze"],
        default="ideal",
        help="Execution mode (default: ideal).",
    )
    parser.add_argument(
        "--backend",
        default="marrakesh",
        help="Fake backend short name (marrakesh/fez/torino) or live IBM backend name (e.g. ibm_marrakesh, ibm_fez, auto).",
    )
    parser.add_argument("--shots", type=int, default=8192, help="Shots per circuit (default: 8192).")
    parser.add_argument("--layout-trials", type=int, default=30, help="SABRE layout search trials (default: 30).")
    parser.add_argument("--twirling", action="store_true", help="Enable hardware Pauli twirling on SamplerV2.")
    parser.add_argument("--instance", default=None, help="Optional IBM Quantum Cloud CRN / instance.")
    parser.add_argument("--channel", default=None, help="Optional IBM Quantum channel (ibm_quantum_platform / ibm_cloud).")
    parser.add_argument("--input", default=None, help="Path to saved JSON file for --mode analyze.")
    parser.add_argument("--output", default=None, help="Optional explicit JSON output path.")
    args = parser.parse_args()

    if args.mode == "analyze":
        if not args.input:
            raise SystemExit("--input <path.json> is required for --mode analyze")
        payload = json.loads(Path(args.input).read_text())
        print(f"Loaded {args.input} (mode={payload.get('mode')}, backend={payload.get('backend')}, shots={payload.get('shots')})")
        analyze_results(payload["meta"], payload["counts"], assert_ideal=False)
        return

    print("Building 25-circuit 12-qubit AME(6,4) + Ring C_6^2 suite...")
    circuits, meta = build_experiment_suite()
    print(f"Built {len(circuits)} static circuits (zero mid-circuit dynamic feedback).")

    if args.mode == "ideal":
        from qiskit_aer import AerSimulator

        sim = AerSimulator()
        res = sim.run(circuits, shots=min(args.shots, 4096), seed_simulator=42).result()
        all_counts = [res.get_counts(i) for i in range(len(circuits))]
        analyze_results(meta, all_counts, assert_ideal=True)
        print("\n[OK] All 25 circuits passed exact noiseless F == 1.000000 verification!")
        return

    if args.mode == "fake":
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeFez, FakeMarrakesh, FakeTorino

        fake_map = {
            "marrakesh": FakeMarrakesh,
            "fez": FakeFez,
            "torino": FakeTorino,
        }
        key = args.backend.lower().replace("ibm_", "").replace("fake", "")
        if key not in fake_map:
            raise SystemExit(f"Unknown fake backend '{args.backend}'. Choose from: {list(fake_map)}")
        backend = fake_map[key]()
        print(f"Transpiling {len(circuits)} circuits for {backend.name} ({args.layout_trials} layout trials)...")
        t_circs, trans_info = transpile_suite_for_backend(circuits, backend, layout_trials=args.layout_trials)
        print(
            f"Selected 12-qubit patch {trans_info['physical_layout']} "
            f"(anchor 2Q={trans_info['anchor_twoq_count']}, depth={trans_info['anchor_twoq_depth']}, "
            f"est_success={trans_info['anchor_est_success']:.3f})"
        )
        for st in trans_info["circuits"]:
            if st["name"].endswith("_s0") or "verif" in st["name"] or "w2" in st["name"]:
                print(f"  {st['name']:28s}  2Q={st['twoq_count']:3d}  depth={st['twoq_depth']:2d}  est_p={st['est_success']:.3f}")

        sim = AerSimulator.from_backend(backend)
        res = sim.run(t_circs, shots=args.shots, seed_simulator=12345).result()
        all_counts = [res.get_counts(i) for i in range(len(t_circs))]
        summary = analyze_results(meta, all_counts, assert_ideal=False)

        out_path = Path(args.output) if args.output else REPO_ROOT / "results" / f"ibm_demo_fake_{key}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": "fake",
            "backend": backend.name,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "shots": args.shots,
            "transpilation": trans_info,
            "meta": meta,
            "counts": all_counts,
            "summary": summary,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nSaved full raw counts & summary to {out_path}")
        return

    if args.mode == "hardware":
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

        svc_kwargs: Dict[str, Any] = {}
        if args.channel:
            svc_kwargs["channel"] = args.channel
        if args.instance:
            svc_kwargs["instance"] = args.instance
        service = QiskitRuntimeService(**svc_kwargs)

        if args.backend.lower() == "auto":
            backend = service.least_busy(operational=True, simulator=False, min_num_qubits=100)
        else:
            backend = service.backend(args.backend)

        print(f"Connected to live IBM Quantum backend: {backend.name} ({backend.num_qubits} qubits)")
        print(f"Transpiling {len(circuits)} circuits ({args.layout_trials} calibration-aware layout trials)...")
        t_circs, trans_info = transpile_suite_for_backend(circuits, backend, layout_trials=args.layout_trials)
        print(
            f"Selected 12-qubit patch {trans_info['physical_layout']} "
            f"(anchor 2Q={trans_info['anchor_twoq_count']}, depth={trans_info['anchor_twoq_depth']}, "
            f"est_success={trans_info['anchor_est_success']:.3f})"
        )

        sampler = SamplerV2(mode=backend)
        if args.twirling:
            sampler.options.twirling.enable_gates = True
            sampler.options.twirling.enable_measure = True

        print(f"Submitting 1 SamplerV2 batch ({len(t_circs)} circuits x {args.shots} shots)...")
        job = sampler.run(t_circs, shots=args.shots)
        job_id = job.job_id()
        print(f"Submitted IBM Quantum job_id = {job_id}. Waiting for completion...")
        result = job.result()

        all_counts: List[Dict[str, int]] = []
        for idx in range(len(t_circs)):
            pub_res = result[idx]
            # measure_all() creates classical register named 'meas'
            counts = pub_res.data.meas.get_counts()
            all_counts.append({str(k): int(v) for k, v in counts.items()})

        out_path = (
            Path(args.output)
            if args.output
            else REPO_ROOT / "results" / f"ibm_demo_hw_{backend.name}_{job_id}.json"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Save raw counts IMMEDIATELY before analysis so hardware data is never lost
        payload = {
            "mode": "hardware",
            "backend": backend.name,
            "job_id": job_id,
            "twirling": bool(args.twirling),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "shots": args.shots,
            "transpilation": trans_info,
            "meta": meta,
            "counts": all_counts,
        }
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"Raw hardware counts safely persisted to {out_path}")

        summary = analyze_results(meta, all_counts, assert_ideal=False)
        payload["summary"] = summary
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\nUpdated {out_path} with full analysis summary.")


if __name__ == "__main__":
    main()
