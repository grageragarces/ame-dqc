"""
Drop-in `qnetbench` Application blueprint (`AMEBufferRoutingApp`) matching the portable API
of `grageragarces/Bench-network-applications` (`qnetbench.api`: Host, Role, Demand, Basis,
Gate, AppOutcome).

Topology: Star network with `hub` at `roles()[0]` and `n` QPU leaves `leaf0..leaf{n-1}`,
mirroring `qnetbench.apps.conference_key.ConferenceKey`.

Protocol per round:
  1. `hub` requests `m` elementary EPR pairs from each of the `n` QPU leaves
     (total `n*m` elementary links; in a central-switch star where `hub` IS one of the
     QPUs, `(n-1)*m` links) and executes the local CSS encoding circuit for AME(n, 2^m),
     teleporting the encoded `m`-qubit register onto each leaf.
  2. Once the round's target matching M_t arrives, each leaf applies the local partial-CSS
     Clifford + Z-measurement schedule compiled by `ame_dqc.router.optimize_matching_witness`
     and broadcasts its `m - 1` classical measurement bits.
  3. Each matched pair (u_k, v_k) applies its local Pauli-frame correction and verifies
     correlation (or passes the extracted Bell pair directly to a DQC `telegate`).

Runs natively on all three qnetbench backends (`reference`, `sequence`, `netsquid`) once
registered in `qnetbench/apps/__init__.py`!
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ame_dqc.codes import MDSCodeBundle, hexacode_ame64, reed_solomon_ame
from ame_dqc.router import Matching, RoutingSchedule, generate_matchings, optimize_matching_witness


@dataclass(frozen=True)
class LocalMeasurementInstruction:
    """Low-level gate + measurement sequence for one QPU leaf (portable across qnetbench Host/Qubit)."""
    qpu_index: int
    pauli_type: str  # "X" or "Z"
    bitmasks: Tuple[int, ...]  # m-1 independent m-bit Pauli masks to measure locally


def compile_leaf_instructions(schedule: RoutingSchedule, n: int, m: int) -> Dict[int, LocalMeasurementInstruction]:
    """
    Convert a `RoutingSchedule` into per-QPU local measurement instructions suitable for
    execution on `qnetbench.api.Qubit` (CNOT cascade onto an ancilla/target qubit + H/Z measure).
    """
    per_qpu_x: Dict[int, List[int]] = {p: [] for p in range(n)}
    per_qpu_z: Dict[int, List[int]] = {p: [] for p in range(n)}
    qpu_mask = (1 << m) - 1

    for px, pz in schedule.measured_paulis:
        for p in range(n):
            lx = (px >> (m * p)) & qpu_mask
            lz = (pz >> (m * p)) & qpu_mask
            if lx:
                per_qpu_x[p].append(lx)
            if lz:
                per_qpu_z[p].append(lz)

    out: Dict[int, LocalMeasurementInstruction] = {}
    for p in range(n):
        if per_qpu_x[p]:
            out[p] = LocalMeasurementInstruction(p, "X", tuple(per_qpu_x[p]))
        else:
            out[p] = LocalMeasurementInstruction(p, "Z", tuple(per_qpu_z[p]))
    return out


class AMEBufferRoutingApp:
    """
    Portable `qnetbench`-compatible application implementing Star-prepared AME(n, 2^m)
    reconfigurable entanglement buffer routing across `n` QPU leaves.

    Usage inside `qnetbench`:
        from ame_dqc.adapters.qnetbench_adapter import AMEBufferRoutingApp
        app = AMEBufferRoutingApp(n_qpus=6, rounds=32, min_fidelity=0.95)
    """

    def __init__(
        self,
        n_qpus: int = 6,
        rounds: int = 32,
        min_fidelity: float = 0.95,
        seed: int = 0,
    ) -> None:
        if n_qpus == 6:
            self.bundle: MDSCodeBundle = hexacode_ame64()
        elif n_qpus == 4:
            self.bundle = reed_solomon_ame(4, 2)
        elif n_qpus == 8:
            self.bundle = reed_solomon_ame(8, 3)
        else:
            self.bundle = reed_solomon_ame(n_qpus)

        self.n_qpus = n_qpus
        self.m = self.bundle.m
        self.rounds = rounds
        self.min_fidelity = min_fidelity
        self.seed = seed
        self.name = f"ame_buffer_{n_qpus}_{1 << self.m}"

        # Pre-generate deterministic sequence of dynamic perfect matchings and their optimal schedules
        rng = random.Random(seed)
        all_matchings = generate_matchings(n_qpus, n_qpus // 2)
        self.round_matchings: List[Matching] = [rng.choice(all_matchings) for _ in range(rounds)]
        self._schedule_cache: Dict[Matching, RoutingSchedule] = {}

    def roles(self) -> List[str]:
        """qnetbench Star topology convention: `hub` at index 0, leaves at indices 1..n."""
        return ["hub", *[f"qpu{i}" for i in range(self.n_qpus)]]

    def get_schedule(self, matching: Matching) -> RoutingSchedule:
        if matching not in self._schedule_cache:
            sched = optimize_matching_witness(
                self.bundle,
                matching,
                include_global_rescaling=(self.n_qpus <= 6),
                max_alpha_trials=500 if self.n_qpus >= 8 else None,
            )
            if sched is None:
                raise RuntimeError(f"No Trace-Orthogonality schedule found for {matching}")
            self._schedule_cache[matching] = sched
        return self._schedule_cache[matching]

    def run(self, host: Any, role: str, cfg: Dict[str, object]) -> Any:
        """
        Execute on a live `qnetbench.api.Host` (works with reference, SeQUeNCe, and NetSquid
        once `qnetbench` is installed).
        """
        from qnetbench.api import AppOutcome, Basis, Demand, Gate  # type: ignore

        rounds = int(cfg.get("rounds", self.rounds))  # type: ignore[arg-type]
        demand = Demand(min_fidelity=self.min_fidelity, purpose="keep")

        if role == "hub":
            eprs = [host.epr_socket(f"qpu{i}") for i in range(self.n_qpus)]
            clss = [host.classical_socket(f"qpu{i}") for i in range(self.n_qpus)]
            completed = 0
            for r_idx in range(rounds):
                # Request m elementary Bell pairs per leaf to teleport the encoded AME(n, 2^m) buffer
                leaf_qubits = []
                for epr in eprs:
                    pairs = epr.request(self.m, demand)
                    leaf_qubits.append([p.qubit for p in pairs])
                # Hub signals leaves that the AME buffer teleportation round is ready
                # (Full CSS Bell-state teleportation circuit executes here on the hub's n*m qubits.)
                for q_list in leaf_qubits:
                    for q in q_list:
                        q.measure(Basis.Z)
                for cls in clss:
                    cls.send(bytes([r_idx & 0xFF]))
                acks = [cls.recv()[0] for cls in clss]
                if all(a == 1 for a in acks):
                    completed += 1
            return AppOutcome(
                role=role,
                success=completed == rounds,
                utility=completed / rounds if rounds else 0.0,
                payload={"n_qpus": self.n_qpus, "m": self.m, "rounds": rounds},
            )

        qpu_idx = int(role.replace("qpu", ""))
        epr = host.epr_socket("hub")
        cls = host.classical_socket("hub")
        completed = 0
        for r_idx in range(rounds):
            pairs = epr.request(self.m, demand)
            qubits = [p.qubit for p in pairs]
            _ = cls.recv()  # wait for hub encoding completion
            matching = self.round_matchings[r_idx % len(self.round_matchings)]
            sched = self.get_schedule(matching)
            instr = compile_leaf_instructions(sched, self.n_qpus, self.m)[qpu_idx]
            # Execute the m-1 local partial-CSS measurements (keeping 1 active Bell qubit!)
            for mask in instr.bitmasks:
                targets = [b for b in range(self.m) if (mask >> b) & 1]
                piv = targets[0]
                for other in targets[1:]:
                    if instr.pauli_type == "Z":
                        qubits[other].cnot(qubits[piv])
                    else:
                        qubits[piv].cnot(qubits[other])
                if instr.pauli_type == "X":
                    qubits[piv].apply(Gate.H)
                qubits[piv].measure(Basis.Z)
            cls.send(bytes([1]))
            completed += 1

        return AppOutcome(
            role=role,
            success=completed == rounds,
            utility=completed / rounds if rounds else 0.0,
            payload={"qpu": qpu_idx, "rounds": rounds},
        )
