# `ame-dqc`: Reconfigurable $\text{AME}(n, 2^m)$ Entanglement Buffers for Distributed Quantum Computing

A self-contained, zero-dependency Python library and simulation suite investigating **Absolutely Maximally Entangled ($\text{AME}(n, 2^m)$) states** as reconfigurable multipartite entanglement buffers for modular **Distributed Quantum Computing (DQC)**—with ready-made integration adapters for [`HDH`](https://github.com/grageragarces/HDH) and [`qnetbench`](https://github.com/grageragarces/Bench-network-applications).

---

## Core Scientific Findings

1. **Multi-qubit QPUs dissolve the $n \le 6$ qubit AME barrier (Theorem 1):**
   Grouping $m = \lceil \log_2(n - 1) \rceil$ communication qubits per QPU realizes local dimension $d = 2^m$ on standard qubit hardware. Binary CSS lifts of MDS codes over $\mathbb{F}_{2^m}$ (Hexacode for $n = 6, m = 2$; Reed–Solomon for even $n \le 2^m$) construct exact qubit stabilizer $\text{AME}(n, 2^m)$ states—verified up to 48 qubits ($\text{AME}(12, 16)$).
2. **Whole-node helper LOCC No-Go Theorem ($r \le \lfloor n / 4 \rfloor$, Theorem 2):**
   Extracting $r$ simultaneous full-bandwidth decoupled pairs via complete local stabilizer measurements on $n - 2r$ helper QPUs is obstructed by the Singleton bound: on $n = 6$, both $\text{AME}(6, 2)$ and $\text{AME}(6, 4)$ achieve `0 / 45` for $r = 2$ simultaneous pairs.
3. **Partial-Qubit Single-QPU LOCC Separation via Trace-Orthogonality Duality (Theorem 3):**
   When each QPU measures $m - 1$ local CSS Pauli operators (keeping 1 active communication qubit), extracting any perfect matching $M = \{(u_1, v_1), \dots, (u_t, v_t)\}$ reduces to:
   $$\operatorname{Tr}_{\mathbb{F}_{2^m}/\mathbb{F}_2}\!\big(\alpha_k \cdot (M_{UV})_{k, j} \cdot \beta_j\big) = \delta_{k, j}.$$
   * **Hexacode $\text{AME}(6, 4)$** extracts **`15 / 15` (100%)** of all perfect matchings ($r = 3$ simultaneous Bell pairs = 3 ebits total), while both **`GHZ(6, 4)`** and **factorized $\text{AME}(6, 2)^{\otimes 2}$** get **`0 / 15` (0%)**—at the **same 10-ebit Star-network preparation cost**.
   * **$\text{AME}(8, 8)$** extracts **`105 / 105` (100%)** of all perfect matchings ($r = 4 > 3$ GHZ ceiling) in 0.06s.
   * **Exact scaling ceiling:** Pure-$X$/$Z$ trace-orthogonality satisfies $t^2 \le (2t - 1)m \implies t \le 2m - 1$ (up to $\sim 2\times$ the GHZ ceiling $m$, verified to 48-qubit $\text{AME}(12, 16)$ with $r = 6 > 4$).
4. **Noisy Links, Witness Optimization & Data-Qubit Stall Advantage:**
   * Optimizing the local measurement witness over global $\mathbb{F}_{2^m}^*$ rescalings lowers lifted Pauli weights from `(6, 6, 10)` to `(4, 4, 6)` on `10 / 15` Hexacode matchings—matching `GHZ(6, 4)`'s Bell fidelity (`0.9545` vs. `0.9547` at $F_{\text{link}} = 0.99$) while delivering **+50% simultaneous pairs**.
   * On Star-switched modular QPUs (e.g., trapped ions / neutral atoms), pre-distributing `AME(6, 4)` cuts online stall latency from `~50–120` link-attempt slots down to `1` classical slot—preventing active computational data qubits from decohering during inter-QPU communication layers.
   * On sparse physical topologies (rings/lines) or strongly heterogeneous links, $k$-uniform relaxations such as `Ring C_6^⊗2` localize noise and avoid the $\Omega(n^2 m)$ cut-entanglement preparation tax.

---

## Repository Structure

```text
ame-dqc/
├── docs/
│   └── research_blueprint.md        # Full literature gap analysis, theorems, and paper outline
├── src/ame_dqc/
│   ├── gf2.py                       # Exact bitwise GF(2) linear algebra & F_{2^m} arithmetic
│   ├── stabilizer.py                # Exact pure-Python stabilizer state & entropy engine
│   ├── codes.py                     # MDS CSS AME(n, 2^m) & baseline constructors + topology bounds
│   ├── router.py                    # Trace-Orthogonality algebraic decoder & min-weight optimizer
│   ├── noise.py                     # Exact lifted-stabilizer Pauli-frame error propagation
│   ├── simulator.py                 # Discrete-event Star-switched DQC buffer & data-qubit simulator
│   └── adapters/
│       ├── hdh_adapter.py           # Duck-typed adapter for grageragarces/HDH
│       └── qnetbench_adapter.py     # Portable qnetbench App blueprint (reference/SeQUeNCe/NetSquid)
├── experiments/
│   ├── run_all.py                   # Reproduces all core tables in one command
│   └── phase_diagram.py             # (F_link, T_coh, p_gen, q_data) phase diagram
└── tests/
    └── test_ame_dqc.py              # Full verification test suite
```

---

## Quickstart

Pure Python 3.10+ (zero external dependencies required for core algebra, routing, noise, and tests):

```bash
# Install in editable mode (optional, or set PYTHONPATH=src)
pip install -e .

# Run full test suite
PYTHONPATH=src python3 -m unittest discover -s tests -v

# Reproduce all paper tables & phase diagram
PYTHONPATH=src:. python3 experiments/run_all.py
```

---

## Integration Roadmap (`HDH`, `qnetbench`, `ZNE-DQC`)

* **`HDH` (`src/ame_dqc/adapters/hdh_adapter.py`):** Accepts `(hdh, partitions)` directly from `hdh.passes.cut` (`kahypar_cutter`, `metis_telegate`), packs temporal cut-hyperedge layers into simultaneous matchings, and evaluates AME vs. GHZ vs. reactive buffer costs and fidelities. Ready to port as a pass/cost-model PR into `HDH`.
* **`qnetbench` (`src/ame_dqc/adapters/qnetbench_adapter.py`):** Implements `AMEBufferRoutingApp` following `qnetbench.api` (`roles()`, `run(host, role, cfg) -> AppOutcome`) with Star topology (`hub` + `qpu0..qpu{n-1}`). Ready to drop into a feature branch of `Bench-network-applications` to run across `reference`, `SeQUeNCe`, and `NetSquid`.
* **`ZNE-DQC`:** Distinct valid witnesses on the same pre-distributed `AME(6, 4)` state (e.g. `(4, 6, 8)` vs. `(6, 6, 10)`) provide an exact, zero-extra-ebit noise-scaling knob for teleportation zero-noise extrapolation.

See [docs/research_blueprint.md](docs/research_blueprint.md) for the full literature gap analysis, formal theorem sketches, and paper outline.
