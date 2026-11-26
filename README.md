# `ame-dqc`: Reconfigurable $\text{AME}(n, 2^m)$ Entanglement Buffers for Distributed Quantum Computing

A self-contained, zero-dependency Python library and simulation suite investigating **Absolutely Maximally Entangled ($\text{AME}(n, 2^m)$) states** as reconfigurable multipartite entanglement buffers for modular **Distributed Quantum Computing (DQC)**—with ready-made integration adapters for [`HDH`](https://github.com/grageragarces/HDH) and [`qnetbench`](https://github.com/grageragarces/Bench-network-applications).

---

## Explanation: What We Found & Why It Matters *(Living Summary)*

### The Question
Most distributed quantum computing (DQC) protocols rely on **Bell pairs** or **GHZ states**. Can **Absolutely Maximally Entangled (AME) states**—multipartite states that are maximally entangled across *every* bipartition—genuinely beat Bell pairs and GHZ states on a real DQC routing problem, despite the well-known fact that single-qubit AME states do not exist beyond $n = 6$ qubits?

### The Core Finding (In Plain Terms)
1. **A QPU is a qudit:** In modular DQC, each QPU holds $m$ communication qubits—not just one. Grouping $m = O(\log n)$ communication qubits per QPU naturally realizes local dimension $d = 2^m$ on ordinary qubit hardware, allowing exact **stabilizer $\text{AME}(n, 2^m)$ states** to be built for any even number of QPUs using finite-field MDS codes (no physical qudit hardware needed).
2. **Naive AME routing fails—partial-qubit routing wins:** If you measure *whole* helper QPUs to carve out point-to-point Bell pairs, AME states hit a hard no-go ceiling ($r \le \lfloor n/4 \rfloor$) and lose to simpler graph states. However, if every QPU keeps **1 communication qubit** and locally measures its remaining $m - 1$ qubits in a carefully chosen CSS Pauli basis, **irreducible finite-field $\text{AME}(n, 2^m)$ states** act as universal reconfigurable switches:
   * On **6 QPUs × 2 comm qubits**, **Hexacode $\text{AME}(6, 4)$** extracts **100% (`15 / 15`)** of all full-network 3-pair matchings simultaneously—at the **exact same 10-ebit Star-network preparation cost** and **virtually identical noisy Bell fidelity (`0.9545` vs. `0.9547` at $F_{\text{link}} = 0.99$)** as `GHZ(6, 4)`, which is information-theoretically capped at 2 pairs (`0 / 15` for 3 pairs).
   * On **8 QPUs × 3 comm qubits**, **Reed–Solomon $\text{AME}(8, 8)$** extracts **100% (`105 / 105`)** of all 4-pair matchings (vs. GHZ ceiling 3). Using our polynomial-time **alternating bilinear decoder**, this scales cleanly all the way to the exact bit-counting threshold $t_{\max} = 2m - 1$: **48-qubit $\text{AME}(12, 16)$** (`20/20`, $r = 6 = 1.5\times$ GHZ in `0.38s`) and **56-qubit $\text{AME}(14, 16)$** (`8/10`, **$r = 7 = 1.75\times$ GHZ**), before hitting the exact overconstrained cliff at 64-qubit $\text{AME}(16, 16)$ ($t = 8 = 2m$, surplus $-4$ bits).
3. **Every layer of a real circuit wins — not just peak layers:**
   * **Peak layers ($r = n/2$):** `AME(n, 2^m)` beats GHZ on throughput (up to $1.75\times$ simultaneous pairs) and cuts online stall latency by $30\times\text{–}120\times$.
   * **Non-peak layers ($r < n/2$):** Measuring the $n/2 - r$ unused pairs in $Z \otimes Z$ or $X \otimes X$ recycles unused MDS redundancy into **free cross-pair stabilizer parity checks** (`n_det = n/2 - r`) that detect link errors *on the active pairs*—lifting exact post-selected fidelity **above `GHZ(n, 2^m)`** (e.g., `AME(6, 4)` reaches `0.9601` at $r=2$ and `0.9662` at $r=1$ vs. GHZ `0.9547`; `AME(8, 8)` jumps from `0.9301` to `0.9547` at $r=2$ and $+7.8\%$ at $F_{\text{link}} = 0.95$).
   * **Hypergraph-native routing & untrusted-hub security:** Hexacode $\text{AME}(6, 4)$ is **100% (`41 / 41`) universal** across *all* multipartite GHZ + Bell partitions of 6 QPUs (vs. `26 / 41` for GHZ and $\text{AME}(6, 2)^{\otimes 2}$), and every CSS $\text{AME}(n, 2^m)$ buffer is verifiable against an adversarial hub using **only 2 local measurement settings (`all-X`, `all-Z`)**—certifying infidelity $\le 0.05$ at 99% confidence in **182 test copies (constant in $n$ and $m$)**!

### Why It Is Scientifically Interesting
* **Same entanglement across every cut, totally different routing power:** Factorized qubit AME states ($\text{AME}(6, 2)^{\otimes 2}$) have the *exact same* maximal entanglement across every bipartition as Hexacode $\text{AME}(6, 4)$, yet achieve **`0 / 15`** on 3-pair single-QPU LOCC extraction where Hexacode achieves **`15 / 15`**. Routing power depends on the fine-grained algebraic structure over $\mathbb{F}_{2^m}$, not just bipartite entropy.
* **Exact algebraic duality:** Extracting any simultaneous matching reduces to a single finite-field trace-orthogonality equation, $\operatorname{Tr}_{\mathbb{F}_{2^m}/\mathbb{F}_2}(\alpha_k (M_{UV})_{kj} \beta_j) = \delta_{kj}$, and rescaling $(\alpha, \beta) \mapsto (c\alpha, c^{-1}\beta)$ gives a free local compiler knob that cuts noise weights by up to +8.9% fidelity at $F_{\text{link}} = 0.95$ (and even doubles as a zero-extra-ebit noise-scaling knob for ZNE).

### Why It Is Practically Useful (and Where It Isn't)
* **Matches real modular DQC hardware:** Central optical-switch / star-hub interconnects linking trapped-ion or neutral-atom QPU modules are precisely the topology where $\text{AME}(n, 2^m)$ costs **zero extra preparation ebits** compared to GHZ ($(n - 1)m$ ebits).
* **Eliminates data-qubit stall decoherence:** Pre-distributing an $\text{AME}(6, 4)$ buffer resolves any dynamic 3-pair communication layer in **1 classical slot** instead of stalling active computational data qubits for **30–120 link-generation slots** under reactive swapping or GHZ fallback—boosting effective end-to-end round fidelity from `0.52` to `0.70` (and `0.32` to `0.64` at $p_{\text{gen}} = 0.02$) in trapped-ion/neutral-atom memory regimes.
* **Honest boundaries on real circuits & hardware:**
  * *Workloads:* Across 21 real OpenQASM 2.0 circuits (Quipper, MQT Bench, QGen, Bloated, Random) partitioned with `HDH`, dense parallel circuits (`QFT`, `PortfolioQAOA`, `GroundState`, `AE`, `GraphState`) genuinely hit $r > m$ with 24–50 distinct matchings and save **5%–25% multipartite buffers**, whereas serial-bottleneck circuits (`Quipper/BWT`, `Grover`, `VQE`, `BV`, `DJ`) stay at $r_{\max} \le 2$ and gain `0%`.
  * *Topologies & heterogeneous links:* On sparse rings/lines (without a central switch) or networks with a single severely degraded link, global AME entanglement pays an $\Omega(n^2 m)$ cut tax and spreads weak-link noise—making $k$-uniform relaxations like `Ring C_6^⊗2` (`14 / 15` matchings, localized noise) the better Pareto choice.

### Living Progress Snapshot

| Milestone | Status | Verified Result |
|---|---|---|
| Exact MDS CSS $\text{AME}(n, 2^m)$ & No-Go ($r \le \lfloor n/4 \rfloor$) | Done | Verified up to 56q ($\text{AME}(14, 16)$); $0/45$ whole-node vs. $15/15$ partial-CSS on $n = 6$ |
| Poly-time alternating bilinear decoder & tight $2m - 1$ threshold | Done | `15/15` $\text{AME}(6,4)$, `105/105` $\text{AME}(8,8)$, `20/20` 48q $\text{AME}(12,16)$, `8/10` 56q $\text{AME}(14,16)$ ($1.75\times$ GHZ) |
| Free non-peak error heralding (exact Fourier formula) | Done | `AME(6,4)` beats GHZ (`0.9601`/`0.9662` vs. `0.9547`); `AME(8,8)` gains $+2.5\%$ at $0.99$ and $+7.8\%$ at $0.95$ |
| Universal hypergraph-cut routing & 2-setting hub verification | Done | `41/41` (100%) all 6-QPU GHZ/Bell partitions (vs. `26/41` GHZ); 2 settings, 182 copies constant in $n, m$ |
| Exact noisy-link & discrete-event data-qubit phase diagram | Done | Ties GHZ Bell fidelity (`0.9545` vs. `0.9547`) with $+50\%$ pairs; $+18\text{–}33\%$ round fidelity |
| Real-circuit `HDH` evaluation (6 families, 126 QASM circuits + sensitivity) | Done | `126/126` (100%) beat GHZ fidelity; up to `16%–19%` buffer savings; verified on `metis_telegate` & `compute_cut` (`31/31` each) |
| Cross-backend network simulation (`qnetbench` branch) | Done | Exact 4-decimal match across `reference`, `SeQUeNCe`, and `NetSquid` (`F½util = 0.878`) |
| Full LaTeX manuscript draft (`paper/main.tex` & `paper/main.pdf`) | Done | 11-page draft with formal proofs of Theorems 1–4, 3 publication PDF figures, and full BibTeX |
| General non-CSS local Clifford partial measurements past $2m - 1$ | Open | Open theory question: can $\Theta(m^2)$ local Clifford parameters break $t = 2m$ on 64q $\text{AME}(16, 16)$? |

---

## Detailed Technical Results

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
│   ├── router.py                    # Trace-Orthogonality + poly-time alternating decoder & witness optimizer
│   ├── noise.py                     # Exact lifted-stabilizer Pauli-frame error propagation
│   ├── heralding.py                 # Exact closed-form Fourier heralding on non-peak layers (r < n/2)
│   ├── hypergraph_router.py         # 41/41 universal multipartite GHZ + Bell hyperedge partition router
│   ├── verification.py              # 2-setting (all-X / all-Z) constant-copy untrusted-hub verification
│   ├── simulator.py                 # Discrete-event Star-switched DQC buffer & data-qubit simulator
│   └── adapters/
│       ├── hdh_adapter.py           # Duck-typed adapter for grageragarces/HDH
│       └── qnetbench_adapter.py     # Portable qnetbench App blueprint (reference/SeQUeNCe/NetSquid)
├── experiments/
│   ├── run_all.py                   # Reproduces all core tables in one command
│   ├── phase_diagram.py             # (F_link, T_coh, p_gen, q_data) phase diagram
│   ├── real_circuits_hdh.py         # 21 real OpenQASM 2.0 circuits via HDH (6 families, with heralding)
│   └── theory_decoder_and_noncss.py # Poly-time alternating decoder scaling to 56q AME(14,16) & non-CSS check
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
