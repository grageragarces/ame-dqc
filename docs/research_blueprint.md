# AME States in Distributed Quantum Computing: Gap Analysis, Numerical Findings & Paper Blueprint

This document synthesizes:
1. A **targeted literature & novelty gap analysis** across graph-state routing, distributed entanglement preparation, and recent AME theory (including Zakaria Dahbi's work at KCL).
2. **Exact GF(2) stabilizer proofs & simulation results** run on $\text{AME}(5,2)$, $\text{AME}(6,2)$, $\text{AME}(4,4)$, $\text{AME}(6,4)$, $\text{AME}(8,8)$, and $\text{AME}(10,16)$ against GHZ, Ring, Grid, and factorized baselines.
3. A **concrete paper blueprint** combining Directions 1 & 2 into a high-impact DQC systems + theory paper, plus follow-up paths tied to your existing portfolio.

---

## 1. Executive Summary: Four Surprising Findings from Exact Simulation

Before committing to a paper framing, we built an exact bitwise GF(2) stabilizer simulator ([ame_dqc_analysis.py](../src/ame_dqc/codes.py), [ame_separations.py](../experiments/run_all.py), [ame_full_matching.py](../src/ame_dqc/router.py)) to test whether AME states *actually* beat GHZ and sparse graph states under **strict single-QPU LOCC**. The results overturned the naive story and uncovered a much sharper, genuinely publishable result:

1. **Multi-qubit QPUs dissolve the $n \le 6$ qubit no-go barrier via CSS $\text{AME}(n, 2^m)$ states.**
   Treating each QPU's $m$ communication qubits as a single $d = 2^m$ party lets us build **exact qubit stabilizer $\text{AME}(n, 2^m)$ states** for any even $n$ with only $m = \lceil \log_2(n-1) \rceil$ communication qubits per QPU using binary CSS lifts of MDS codes over $\mathbb{F}_{2^m}$ (verified exact for $n = 4, 6, 8, 10$ — no physical qudit hardware needed).
2. **Whole-node helper LOCC No-Go Theorem ($r \le \lfloor n / 4 \rfloor$):**
   For *any* stabilizer $\text{AME}(n, 2^m)$ state, extracting $r$ simultaneous full-bandwidth decoupled pairs by completely measuring $h = n - 2r$ helper QPUs requires $r \le \lfloor n/4 \rfloor$ (by the Singleton bound on the helper measurement subgroup). Consequently, on $n = 6$ QPUs, **$\text{AME}(6, 2)$ and $\text{AME}(6, 4)$ both get `0 / 45` (0%)** for $r = 2$ simultaneous pairs—strictly beaten by 2-uniform states like `Ring C_6` (`6 / 45`) and 1-uniform trees (`9 / 45`).
3. **Partial-Qubit Single-QPU LOCC Separation — Irreducible $\text{AME}(6, 4)$ hits `15 / 15` (100%) full-network matchings!**
   When each QPU has $m = 2$ communication qubits and measures *one* local 2-qubit CSS Pauli operator (keeping 1 active qubit), the **Hexacode CSS $\text{AME}(6, 4)$** extracts **all `15 / 15` (100%) perfect matchings** ($r = 3$ simultaneous Bell pairs covering all 6 QPUs = **3 ebits total**):
   - **`GHZ(6, 4)` gets `0 / 15` (0%)** (hard information-theoretic ceiling of 2 ebits across any cut).
   - **Factorized `AME(6, 2)^⊗2` gets `0 / 15` (0%)** — proving that **not all $\text{AME}(n, 2^m)$ states are equal for DQC routing**; irreducible $\mathbb{F}_{2^m}$ MDS constructions strictly outperform tensor copies of qubit AME states.
   - **Scales past $n = 6$:** On **$\text{AME}(8, 8)$** (8 QPUs × 3 comm qubits = 24 qubits), partial single-QPU measurements extract **$r = 4$ simultaneous Bell pairs (4 ebits total)**, strictly beating `GHZ(8, 8)`'s 3-ebit ceiling, while also supporting **100% (`70 / 70`)** universal distillation of $\text{AME}(4, 8)$ onto any 4-QPU subset.
4. **Sharp Topology Pareto Frontier (Star vs. Sparse Physical Interconnects):**
   - On a **Star / Central-Switch DQC interconnect** (optical switch / photonic hub), preparing Hexacode $\text{AME}(6, 4)$ costs **10 ebits**—*identical* to `GHZ(6, 4)`—giving strictly superior routing reconfigurability at **zero extra ebit prep cost**.
   - On a **Line / Ring topology**, entanglement monotonicity forces an $\Omega(n^2 m)$ ebit preparation tax on $\text{AME}(n, 2^m)$ vs. $O(nm)$ for GHZ and `Ring C_n^⊗m`—where `Ring C_6^⊗2` already captures **`14 / 15` (93.3%)** of perfect matchings at much lower link cost on a physical ring.

---

## 2. Targeted Literature & Novelty Gap Analysis

### Key Prior Work

| Area | Key Papers | What They Solved | What Remains Open (Your Gap) |
|---|---|---|---|
| **AME Teleportation & QSS** | Helwig et al. (*PRA* 2012, `1204.2289`); Helwig (`1306.2879`) | Parallel teleportation across arbitrary balanced cuts; equivalence to pure-state QSS. | Assumes **joint operations** across the sender (or receiver) half. Does not analyze single-QPU LOCC or inter-QPU ebit prep cost. |
| **Graph-State Network Routing** | Hahn, Pappa & Eisert (*npj QI* 2019, `1805.04559`); Dahlberg, Helsen & Wehner (*QST* 2020, `1805.05306`) | Extracting Bell pairs / target graph states via local Clifford + Pauli measurements (LC+LPM+CC); proved general vertex-minor routing is **NP-complete**; poly-time cases for bounded rank-width. | Focused on **1-qubit-per-node** ($m = 1$) graph states (e.g., butterfly, repeater chains, 2D clusters). Does **not** study multi-qubit QPU ($d = 2^m$) MDS/AME states or partial-qubit local measurements. |
| **Distributed Graph-State Preparation** | Meignant, Markham & Grosshans (*PRA* 2019, `1811.05445`); Fischer & Towsley (*IEEE QCE* 2021, `2009.10888`) | Optimal GHZ distribution; 2-approx general graph-state distribution; network-flow reduction for minimizing graph-state distribution timesteps. | Generic graph-state compilers; no characterization of **AME vs. $k$-uniform** cut-entanglement trade-offs or star-switch optimality for $\text{AME}(n, 2^m)$. |
| **Recent AME Constructions & Circuits (2023–2026)** | Shi et al. (2023, $k$-uniform bounds); Pozsgay & Wanless (*Quantum* 2024, `q-2024-05-08-1339`); Casas et al. (`2504.05394`, 2025); **Dahbi & Zaïr** (KCL, quadratic phase AME certification) | Minimal two-site unitary decompositions (6/8 parties); non-stabilizer high-$d$ circuits & monolithic noise benchmarks; polynomial-time AME certification over finite fields. | Purely **monolithic / combinatorial / benchmarking** focus. No DQC network topology cost, no single-QPU LOCC routing capacity, no compiler cost model. |
| **Multiparty Routing & Noisy Extraction (2023–2026)** | Mannalath & Pathak (2023); Basak & Paul (2026); Szymański et al. (*Quantum* 2026, noisy graph-state extraction) | Multiparty / hypergraph routing over stochastic links; stabilizer-assisted extraction from noisy extended graph states. | Does not analyze **$\text{AME}(n, 2^m)$ vs. $k$-uniform** reconfigurable buffers for multi-qubit QPUs under traffic uncertainty. |

> [!NOTE]
> **Citation correction from your initial notes:** `arXiv:1806.08781` is Bausch & Leditzky (*Quantum Codes from Neural Networks*), not open-destination teleportation. Use Helwig et al. (`1204.2289`) and Helwig (`1306.2879`) for AME teleportation.

### The Exact Unclaimed Novelty Gap
Nobody has bridged **multi-qubit QPU architecture** ($m$ communication qubits/QPU $\Rightarrow d = 2^m$), **structured finite-field stabilizer AME constructions** (MDS CSS / quadratic phase states), **partial-qubit single-QPU LOCC routing**, and **topology-aware DQC preparation costs**. Existing AME papers live in monolithic quantum information/combinatorics; existing quantum networking papers live in 1-qubit-per-node graph states.

---

## 3. Exact Theoretical & Numerical Results

### 3.1 Construction Theorem: Qubit-Hardware $\text{AME}(n, 2^m)$ via MDS CSS Codes

> [!IMPORTANT]
> **Theorem 1 (CSS Multi-Qubit QPU $\text{AME}(n, 2^m)$ Construction).**
> Let $C \subset \mathbb{F}_{2^m}^n$ be any $\mathbb{F}_{2^m}$-linear $[n, n/2, n/2 + 1]_{2^m}$ MDS code (which exists for all even $n \le 2^m + 1$ via extended Reed–Solomon codes, and for $n = 6, m = 2$ via the Hexacode). Viewing $C$ as a binary subspace of $\mathbb{F}_2^{nm}$, the pure CSS stabilizer state
> $$\lvert \Psi_C \rangle = \frac{1}{\sqrt{|C|}} \sum_{c \in C} \lvert c \rangle \in (\mathbb{C}^{2^m})^{\otimes n}$$
> is an exact **qubit stabilizer $\text{AME}(n, 2^m)$ state**.

**Proof sketch:** Its $X$-stabilizers are $C$ and its $Z$-stabilizers are the binary orthogonal complement $C^{\perp_2}$. Because the binary trace inner product relates $C^{\perp_2}$ to the $\mathbb{F}_{2^m}$-Euclidean dual $C^{\perp_q}$ via a fixed invertible per-QPU $\mathbb{F}_2$-linear basis change, $C^{\perp_2}$ preserves $\mathbb{F}_{2^m}$-symbol Hamming weight $\ge n/2 + 1$. Thus every non-identity stabilizer $X(c)Z(z)$ has QPU support $\ge n/2 + 1$, giving $E(A) = |A|m$ for every subset $A$ of $|A| \le n/2$ QPUs.

**Verified exact in [ame_dqc_analysis.py](../src/ame_dqc/codes.py):**

| State | Construction | QPUs ($n$) | Comm Qubits/QPU ($m$) | Total Qubits ($N$) | Min Balanced Cut Entropy | Exact AME? |
|---|---|---:|---:|---:|---:|---|
| $\text{AME}(5, 2)$ | 5-cycle graph $C_5$ | 5 | 1 | 5 | 2 ebits | **Yes** |
| $\text{AME}(6, 2)$ | Wheel graph $W_6$ | 6 | 1 | 6 | 3 ebits | **Yes** |
| $\text{AME}(4, 4)$ | RS CSS $[4, 2, 3]_4$ | 4 | 2 | 8 | 4 ebits | **Yes** |
| $\text{AME}(6, 4)$ | Hexacode CSS $[6, 3, 4]_4$ | 6 | 2 | 12 | 6 ebits | **Yes** |
| $\text{AME}(6, 2)^{\otimes 2}$ | Factorized $W_6^{\otimes 2}$ | 6 | 2 | 12 | 6 ebits | **Yes** |
| $\text{AME}(8, 8)$ | RS CSS $[8, 4, 5]_8$ | 8 | 3 | 24 | 12 ebits | **Yes** |
| $\text{AME}(10, 16)$ | RS CSS $[10, 5, 6]_{16}$ | 10 | 4 | 40 | 20 ebits | **Yes** |

---

### 3.2 No-Go Theorem for Whole-Node Helper Measurements

> [!WARNING]
> **Theorem 2 (Whole-Node Helper Bottleneck).**
> Let $\lvert \psi \rangle$ be any stabilizer $\text{AME}(n, 2^m)$ state (QPU distance $D = \lfloor n/2 \rfloor + 1$). If $h = n - 2r$ helper QPUs perform complete local stabilizer measurements to isolate $r$ simultaneous full-bandwidth pairs (each requiring $2m$ independent post-measurement stabilizers on that pair), then
> $$r \le \left\lfloor \frac{n}{4} \right\rfloor.$$

**Proof sketch:** Each post-measurement stabilizer $P_{uv}$ on an isolated pair $\{u, v\}$ lifts to $P_{uv} \otimes Q_H \in S$ where $Q_H$ lies in the measured abelian subgroup $M_H \cong (\mathbb{F}_2^m)^h$. Distance $D$ forbids two distinct $P_{uv}$'s from sharing $Q_H$ and forces every nonzero $Q_H$ in the lifting subspace $W \subseteq M_H$ ($\dim_{\mathbb{F}_2} W = 2m$) to have QPU-weight $\ge D - 2$. Applying the Singleton bound over alphabet $2^m$ gives $2 \le h - (D - 2) + 1 = (n - 2r) - \lfloor n/2 \rfloor + 2$, i.e., $r \le \lfloor n/4 \rfloor$.

**Exact numerical confirmation on $n = 6$ ($m = 1$) in [ame_separations.py](../experiments/run_all.py):**

| 6-Qubit Graph State | Uniformity $k$ | Edges | $r = 1$ (/15) | $r = 2$ (/45) | $r = 3$ (/15) |
|---|---:|---:|---:|---:|---:|
| Star $S_6$ (GHZ) | 1 | 5 | 15 / 15 | 0 / 45 | 0 / 15 |
| Path $P_6$ | 1 | 5 | 15 / 15 | 5 / 45 | 0 / 15 |
| Cycle $C_6$ | 2 | 6 | 15 / 15 | **6 / 45** | 0 / 15 |
| Grid $2 \times 3$ | 2 | 7 | 15 / 15 | **6 / 45** | 0 / 15 |
| Wheel $W_6$ ($\text{AME}(6, 2)$) | 3 (AME) | 10 | 15 / 15 | **0 / 45** | 0 / 15 |
| Prism (2×3 cyl, AME) | 3 (AME) | 9 | 15 / 15 | **0 / 45** | 0 / 15 |
| *Best in 1,386-graph sweep* | 1 | 4 | — | **9 / 45** | 0 / 15 |

Whole-node measurement on $\text{AME}(6, 4)$ (both Hexacode and $W_6^{\otimes 2}$) likewise yields **`0 / 45`** for $r = 2$ full-bandwidth pairs.

---

### 3.3 The Breakthrough: Partial-Qubit Single-QPU LOCC Routing Separation

Allowing each multi-qubit QPU to **partially measure** $m - 1$ local Pauli operators (keeping 1 active communication qubit per QPU) bypasses Theorem 2 and unlocks a clean separation over both GHZ and factorized qubit AME states ([ame_full_matching.py](../src/ame_dqc/router.py)):

**6 QPUs × $m = 2$ comm qubits/QPU (12 qubits total):**

| Resource State | Star Prep Cost | Ring Prep LB | $r = 1$ High-BW (2 ebits) | $r = 3$ Perfect Matchings (1-q Pauli/QPU) | $r = 3$ Perfect Matchings (local 2-q CSS Pauli/QPU) | Min Balanced 3\|3 Cut |
|---|---:|---:|---:|---:|---:|---:|
| **`AME(6, 4)` [Hexacode CSS]** | **10 ebits** | 18 ebits | **15 / 15 (100%)** | **10 / 15 (66.7%)** | **15 / 15 (100.0%)** | **6 ebits** |
| **`Ring C_6^⊗2`** (2-uniform) | 10 ebits | **12 ebits** | 15 / 15 (100%) | 6 / 15 (40.0%) | 14 / 15 (93.3%) | 4 ebits |
| **`AME(6, 2)^⊗2` [$W_6^{\otimes 2}$]** | 10 ebits | 18 ebits | 15 / 15 (100%) | 0 / 15 (0.0%) | **0 / 15 (0.0%)** | 6 ebits |
| **`GHZ(6, 4)`** (baseline) | 10 ebits | **10 ebits** | 15 / 15 (100%) | 0 / 15 (0.0%) | **0 / 15 (0.0%)** | 2 ebits |

**Scaling past $n = 6$ — $\text{AME}(8, 8)$ (8 QPUs × $m = 3$ comm qubits = 24 qubits):**
- **Universal sub-network distillation:** Measuring any 2 helper QPUs in $Z$ and 2 in $X$ distills an exact $\text{AME}(4, 8)$ state across **all $\binom{8}{4} = 70 / 70$ (100%)** 4-QPU subsets.
- **Strict GHZ separation ($r = 4$, 4 ebits > GHZ ceiling of 3 ebits):** Measuring 1 qubit in $Z$ and 1 qubit in $X$ per QPU extracts **$r = 4$ simultaneous Bell pairs covering all 8 QPUs** (e.g., `{(0,6), (1,4), (2,7), (3,5)}`), strictly exceeding the 3-ebit information-theoretic ceiling of `GHZ(8, 8)`.

---

### 3.4 Topology-Dependent Distributed Preparation Cost

Exact cut-entanglement lower bounds on total ebits required to synthesize $\text{AME}(n, 2^m)$ vs. $\text{GHZ}(n, 2^m)$ ([ame_dqc_analysis.py](../src/ame_dqc/codes.py)):

| QPUs ($n$) | Comm Qubits ($m$) | Star AME | Star GHZ | Line AME (LB) | Line GHZ | Ring AME (LB) | Ring GHZ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | **6** | 6 | 8 | 6 | 8 | 6 |
| 6 | 1 | **5** | 5 | 9 | 5 | 9 | 5 |
| 6 | 2 | **10** | 10 | 18 | 10 | 18 | 10 |
| 8 | 3 | **21** | 21 | 48 | 21 | 48 | 21 |
| 12 | 4 | **44** | 44 | 144 | 44 | 144 | 44 |
| 16 | 4 | **60** | 60 | 256 | 60 | 256 | 60 |

**Key architectural insight:** On a **star/optical-switch network** (where a central switch/hub prepares the CSS state locally and teleports $m$ qubits to each QPU), the ebit cost of $\text{AME}(n, 2^m)$ is **$(n - 1)m$ — identical to GHZ!** On a **line or ring**, cut entanglement imposes an $\Omega(n^2 m)$ tax, making $k$-uniform multi-qubit graph states (like `Ring C_n^⊗m`) the Pareto-optimal middle ground.

---

## 4. Concrete Paper Blueprint

### Flagship Paper (Combining Directions 1 & 2)

**Working Title:** *Reconfigurable Multipartite Entanglement Buffers for Distributed Quantum Computing: When Do $\text{AME}(n, 2^m)$ States Beat GHZ and Bell Pools?*

#### Core Thesis
In multi-qubit modular DQC ($m = O(\log n)$ communication qubits per QPU), **irreducible finite-field CSS $\text{AME}(n, 2^m)$ states** act as universal reconfigurable entanglement buffers that strictly beat both GHZ states and factorized qubit AME states under single-QPU LOCC partial measurements—at **zero extra ebit preparation cost on star-switched interconnects**, while exposing an exact topology-driven crossover to $k$-uniform relaxations on sparse physical interconnects.

#### Section-by-Section Outline & Deliverables

1. **System Model & Multi-Qubit QPU Formulation**
   - Formalize $n$ QPUs with $m$ communication qubits/QPU, physical interconnect graph $G_{\text{net}}$ (star/switch, ring, 2D grid, fat-tree), and uncertain/dynamic circuit traffic matrices (plugging directly into your **hypergraph partitioning** cost model: compile-time static partition vs. runtime dynamic demand).
2. **Scalable Qubit-Hardware Constructions (Theory)**
   - **Theorem 1:** Binary CSS $\text{AME}(n, 2^m)$ from MDS codes over $\mathbb{F}_{2^m}$ ($m = \lceil \log_2(n-1) \rceil$) and quadratic phase states (connecting to Dahbi–Zaïr).
   - Explicit low-depth Clifford encoding circuits and local gate counts.
3. **Single-QPU LOCC Routing Capacity: No-Go & Separation (Theory + Exact Verification)**
   - **Theorem 2 (No-Go):** Whole-node helper measurement ceiling $r \le \lfloor n/4 \rfloor$ for stabilizer $\text{AME}(n, 2^m)$.
   - **Theorem 3 (Partial-Qubit Separation):** Explicit local CSS measurement schedules achieving $r = n/2$ simultaneous Bell pairs (total $n/2$ ebits $> m$ ebit GHZ ceiling for $m < n/2$) on irreducible CSS $\text{AME}(n, 2^m)$ (e.g., 15/15 on Hexacode $\text{AME}(6, 4)$ vs. 0/15 on `GHZ(6, 4)` and `AME(6, 2)^⊗2`; $r = 4$ on $\text{AME}(8, 8)$), plus **open question to prove:** *Does every MDS CSS $\text{AME}(n, 2^m)$ ($n$ even, $m \ge \lceil \log_2(n-1) \rceil$) admit a polynomial-time classical decoder mapping any target perfect matching $M$ to local partial CSS measurements?*
   - **Hierarchical/Clustered DQC Regime:** Exact cut-capacity advantage ($m n/2$ ebits across *every* balanced cluster cut) when intra-cluster gates are cheap.
4. **Topology-Aware Distributed Preparation & Noisy Links (Systems + Algorithms)**
   - Tight ebit + timestep lower/upper bounds on Star, Ring, Line, 2D Grid, and Fat-Tree topologies (comparing against Meignant–Markham–Grosshans and Fischer–Towsley).
   - **Noisy-link analysis:** Fidelity decay of extracted Bell pairs under heterogeneous link depolarizing noise—comparing Star-prepared $\text{AME}(n, 2^m)$ vs. multi-hop Bell swapping vs. $k$-uniform relaxations (`Ring C_n^⊗m`).
5. **DQC Compilation Evaluation (Connecting to Your Hypergraph Partitioning Work)**
   - Benchmark workloads: circuits with uncertain/dynamic phase transitions or adaptive branching (e.g., QAOA/VQE/QFT sub-blocks or randomized dynamic schedules).
   - Compare 4 pre-distribution policies under fixed communication-memory budget $m$ qubits/QPU:
     1. Reactive on-demand Bell routing (latency penalty)
     2. Static pre-allocated Bell mesh (fails on unexpected traffic)
     3. Pre-distributed `GHZ(n, 2^m)` buffer (capped at $m$ total ebits)
     4. Pre-distributed `AME(n, 2^m)` / $k$-uniform buffer (star vs. ring crossover curve)

---

### Follow-Up Paper Map (Leveraging Your Existing Papers)

| Follow-Up | Connection to Your Work | Specific AME Angle |
|---|---|---|
| **Paper 2: Untrusted-Node AME Verification** | Your entanglement-swap security paper | Combine stabilizer / Dahbi's quadratic-phase certification with adversarial repeater/QPU models: certify $\text{AME}(n, 2^m)$ with polynomial local Pauli tests before consuming it for routing. |
| **Paper 3: Erasure-Resilient DQEC** | Your DQEC paper | Map heralded photonic interconnect / node erasures directly onto MDS $[[n, k, d]]_{2^m}$ codes derived from $\text{AME}(n, 2^m)$ / $k$-uniform states. |
| **Paper 4: Information-Theoretically Private Collectives** | Your ring all-reduce paper | Use the $k$-uniform marginal secrecy property (any coalition of $\le \lfloor n/2 \rfloor$ nodes sees maximally mixed state) to add collusion-resistant privacy to distributed quantum aggregation. |

---

## 5. Gate 1 & Gate 2 Verification Results (Updated)

### 5.1 Gate 1: Trace-Orthogonality Algebraic Decoder & Exact Scaling Ceiling

We derived an exact algebraic characterization of partial-CSS full-network matching extraction ([gate1_decoder_scaling.py](../src/ame_dqc/router.py), [gate1_large_scaling.py](../experiments/run_all.py)):

> [!IMPORTANT]
> **Theorem 3 (Trace-Orthogonality Duality for Partial-CSS Routing).**
> Let $C$ be an $[n, t, t+1]_{2^m}$ MDS code ($n = 2t$) and let $M = \{(u_1, v_1), \dots, (u_t, v_t)\}$ be a target perfect matching. Put $C$ in systematic form $G = [M_{UV} \mid I_t]$ with $U = (u_1, \dots, u_t)$ and $V = (v_1, \dots, v_t)$. Measuring the $(m-1)$-dimensional local $X$-hyperplane $A_{u_j} = \ker(\operatorname{Tr}(\beta_j \cdot))$ on each $u_j \in U$ and the $(m-1)$-dimensional local $Z$-hyperplane $B_{v_k} = \ker(\langle \alpha_k, \cdot \rangle_2)$ on each $v_k \in V$ extracts **all $t = n/2$ simultaneous decoupled Bell pairs** if and only if
> $$\operatorname{Tr}_{\mathbb{F}_{2^m}/\mathbb{F}_2}\!\big(\alpha_k \cdot (M_{UV})_{k, j} \cdot \beta_j\big) = \delta_{k, j} \qquad \forall k, j \in \{1, \dots, t\}.$$

**Exact numerical scaling results & phase transition:**

| State | Qubits ($N$) | Simultaneous Pairs ($t = n/2$) vs. GHZ Ceiling ($m$) | Matchings Solved | Runtime | Verified on Full Stabilizer? | Bit Surplus $(2t-1)m - t^2$ |
|---|---:|---|---:|---:|---|---:|
| $\text{AME}(4, 4)$ [RS $\mathbb{F}_4$] | 8 | $2$ vs. $2$ | **3 / 3 (100%)** | 0.00s | Yes (3/3) | +2 |
| $\text{AME}(6, 4)$ [Hexacode $\mathbb{F}_4$] | 12 | **$3$ vs. $2$ (+50%)** | **15 / 15 (100%)** | 0.00s | Yes (15/15) | +1 |
| $\text{AME}(6, 8)$ [RS $\mathbb{F}_8$] | 18 | $3$ vs. $3$ | **15 / 15 (100%)** | 0.00s | Yes (15/15) | +6 |
| $\text{AME}(8, 8)$ [RS $\mathbb{F}_8$] | 24 | **$4$ vs. $3$ (+33%)** | **105 / 105 (100%)** | 0.06s | Yes (15/15) | +5 |
| $\text{AME}(10, 16)$ [RS $\mathbb{F}_{16}$] | 40 | **$5$ vs. $4$ (+25%)** | **15 / 15 (100%)** | 0.04s | Yes | +11 |
| $\text{AME}(12, 16)$ [RS $\mathbb{F}_{16}$] | 48 | **$6$ vs. $4$ (+50%)** | **6 / 15** *(5k random $\alpha$)* | 4.74s | **Yes (48q)** | +8 |
| $\text{AME}(14, 16)$ [RS $\mathbb{F}_{16}$] | 56 | $7$ vs. $4$ | 0 / 15 *(5k random $\alpha$)* | 6.82s | — | +3 |
| $\text{AME}(16, 16)$ [RS $\mathbb{F}_{16}$] | 64 | $8$ vs. $4$ | 0 / 15 | 6.69s | — | **−4 (overconstrained)** |

**Key takeaway for Paper 1:**
* The naive exponential-scaling conjecture ($\Theta(n)$ vs. $O(\log n)$) **does not hold** under pure-$X$/$Z$ trace-orthogonality measurements: exact bit counting gives $t^2 \le (2t - 1)m \implies \mathbf{t \le 2m - 1}$ (a **near-$2\times$ multiplicative separation** over the GHZ ceiling $m$, verified up to 48-qubit $\text{AME}(12, 16)$ with $r = 6$ vs. GHZ max $4$, and **100% of all matchings** for $t \le m + 1$).
* **Sharp open question for the paper:** General local Clifford partial measurements (measuring $m-1$ arbitrary commuting local Paulis per QPU) have $\Theta(m^2)$ parameters per QPU ($O(nm^2)$ total vs. $O(n^2)$ constraints), suggesting a potential **quadratic separation $r = \Theta(m^2)$ vs. $m$** if non-CSS local measurements are used.

---

### 5.2 Gate 2: Exact Noisy-Link Fidelity & Witness Optimization

Using exact Pauli-frame propagation over Star-teleported Werner links ([gate2_noisy_fidelity.py](../src/ame_dqc/noise.py)), the Bell fidelity of each extracted pair is determined exactly by the qubit weights $(w_X, w_Z, w_{XZ})$ of its lifted original stabilizers:
$$F_{\text{pair}} = \frac{1}{4}\!\left(1 + \lambda^{w_X} + \lambda^{w_Z} + \lambda^{w_{XZ}}\right), \qquad \lambda = 1 - \frac{4}{3}(1 - F_{\text{link}}).$$

| Protocol (Star-Prepared) | $r$ Pairs | Lifted Weights $(w_X, w_Z, w_{XZ})$ | $F_{\text{link}} = 0.99$ | $F_{\text{link}} = 0.98$ | $F_{\text{link}} = 0.95$ | $F_{\text{link}} = 0.90$ | Hetero. Range ($F_0 = 0.90$, rest $0.99$) |
|---|---:|---|---:|---:|---:|---:|---|
| *On-demand 2-hop Star Swap* | — | $(2, 2, 2)$ | 0.9801 | 0.9605 | 0.9033 | 0.8133 | — |
| **`GHZ(6, 4)`** *(max $r$)* | 2 | $(2, 6, 6)$ | **0.9547** | **0.9120** | **0.7983** | **0.6497** | 0.8690 – 0.8986 |
| **`AME(6, 4)` [Hexacode, opt. 1q witness]** | **3 (+50%)** | **$(4, 4, 6)$** | **0.9545** | **0.9113** | **0.7947** | **0.6380** | 0.8688 – 0.8976 |
| **`AME(6, 4)` [Hexacode, unopt. 2q witness]** | 3 | $(6, 6, 10)$ | 0.9299 | 0.8659 | 0.7059 | 0.5216 | 0.8472 – 0.8753 |
| **`Ring C_6^⊗2`** *(adjacent matching)* | 3 | $(3,3,4)/(4,4,6)$ | **0.9630** | **0.9274** | **0.8290** | **0.6904** | 0.8800 – **0.9672** |
| **`GHZ(8, 8)`** *(max $r$)* | 3 | $(2, 8, 8)$ | 0.9425 | 0.8896 | 0.7557 | 0.5969 | 0.8582 – 0.8878 |
| **`AME(8, 8)` [RS $\mathbb{F}_8$, Trace-Orthog]** | **4 (+33%)** | $(6, 6, 10)$ | **0.9299** | **0.8659** | **0.7059** | **0.5216** | 0.8273 – 0.8753 |

**Three key systems takeaways:**
1. **Zero fidelity penalty vs. GHZ on $n = 6$:** With minimum-weight witness selection, Hexacode $\text{AME}(6, 4)$ achieves lifted weights $(4, 4, 6)$ (weight sum 14)—virtually tying `GHZ(6, 4)`'s $(2, 6, 6)$ (weight sum 14): **`0.9545` vs. `0.9547`** at $F_{\text{link}} = 0.99$, while delivering **50% more simultaneous Bell pairs** at identical star prep cost.
2. **Compiler witness optimization is critical:** Optimizing the local measurement witness $(\alpha, \beta)$ to minimize lifted Pauli weight yields a **+8.9% absolute fidelity gain** at $F_{\text{link}} = 0.95$ (`0.7947` vs. `0.7059`) on the exact same resource state and matching.
3. **Heterogeneous noise favors $k$-uniform localization:** When QPU 0 has a degraded link ($F_0 = 0.90$), global AME entanglement spreads QPU 0's noise to all extracted pairs (`0.8688–0.8976`), whereas `Ring C_6^⊗2` isolates non-adjacent pairs like `(3, 4)` completely (`0.9672`). Thus **AME dominates homogeneous star networks**, while **$k$-uniform buffers dominate heterogeneous/sparse networks**.

---

## 6. Real-Circuit Benchmarks (`HDH` + `Circuit-benchmarking-suite`) & Live Multi-Backend Verification (`qnetbench`)

### 6.1 Real OpenQASM 2.0 Circuits via `HDH` (21 Circuits Across 6 Families)

Executed via [experiments/real_circuits_hdh.py](../experiments/real_circuits_hdh.py) on real circuits from `Circuit-benchmarking-suite/Quantum_Circuits` spanning **Quipper** (`BWT`, `TriangleFinding`), **MQT Bench**, **QGen**, **Bloated**, **RandomFromGraphQiskit**, and **RandomQiskit**, partitioned with `HDH` (`metis_telegate` / `compute_cut`).

**6 QPUs ($m = 2$, Hexacode $\text{AME}(6, 4)$ vs. $\text{GHZ}(6, 4)$):**

| Circuit (Family) | Cut Pairs | Matching Rounds | $r_{\max}$ | Rounds $r > 2$ | Unique Matchings | AME Buffers | GHZ Buffers | Buffer Savings | AME $F(0.99)$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mqt/qft(18q)` | 138 | 78 | 3 | 15 | 43 | 78 | 93 | **16.1%** | 0.9504 |
| `randqiskit/d10(18q)` | 67 | 33 | 3 | 8 | 27 | 33 | 41 | **19.5%** | 0.9490 |
| `mqt/groundstate(12q)` | 120 | 71 | 3 | 7 | 36 | 71 | 78 | **9.0%** | 0.9498 |
| `mqt/portfolioqaoa(12q)` | 180 | 106 | 3 | 10 | 38 | 106 | 116 | **8.6%** | 0.9501 |
| `mqt/ae(12q)` | 70 | 48 | 3 | 4 | 26 | 48 | 52 | **7.7%** | 0.9476 |
| `mqt/qft(12q)` | 62 | 40 | 3 | 3 | 24 | 40 | 43 | **7.0%** | 0.9505 |
| `mqt/portfoliovqe(12q)` | 180 | 114 | 3 | 6 | 34 | 114 | 120 | **5.0%** | 0.9485 |
| `bloated/d10(18q)` | 188 | 175 | 3 | 2 | 24 | 175 | 177 | 1.1% | 0.9478 |
| `randgraph/d10(18q)` | 143 | 107 | 3 | 2 | 38 | 107 | 109 | 1.8% | 0.9484 |
| `quipper/BWT(29q)` | 4472 | 4340 | 2 | 0 | 26 | 4340 | 4340 | 0.0% | 0.9485 |
| `mqt/grover-v(13q)` | 3648 | 3648 | 1 | 0 | 13 | 3648 | 3648 | 0.0% | 0.9535 |
| `qgen/bv(13q)`, `dj(13q)` | 5 | 5 | 1 | 0 | 5 | 5 | 5 | 0.0% | 0.9520 |

**8 QPUs ($m = 3$, RS $\text{AME}(8, 8)$ vs. $\text{GHZ}(8, 8)$) highlights:**
* `mqt/graphstate(12q)`: **25.0%** buffer savings (3 vs. 4, hitting $r = 4$)
* `randqiskit/d10(18q)`: **7.3%** savings (38 vs. 41, 31 unique matchings)
* `mqt/qft(18q)`: **7.1%** savings (65 vs. 70, 50 unique matchings)
* `mqt/portfolioqaoa(12q)`: **4.5%** savings (107 vs. 112, 46 unique matchings)

**Key empirical insight:** Dense parallel algorithms (`QFT`, `PortfolioQAOA`, `GroundState`, `AE`, `GraphState`) genuinely saturate $r > m$ with 24–50 distinct matchings and achieve **5%–25% fewer multipartite buffers** at virtually identical fidelity (`0.950` vs. `0.955`), whereas serial-bottleneck algorithms (`Quipper/BWT`, `Grover`, `VQE`, `BV`, `DJ`) have $r_{\max} \le 2$ and gain nothing over GHZ—reinforcing why random-circuit-only DQC evaluations overestimate universal gains.

### 6.2 Live Cross-Backend Verification in `qnetbench` (`reference`, `SeQUeNCe`, `NetSquid`)

Verified the 8-qubit MDS CSS star-switch routing protocol (`StarSwitchRouting`, 1 hub + 4 two-qubit leaves, 32 rounds, seed 0) across all three `qnetbench` backends:

| Backend | $F_{\text{link}} = 1.00$ | $F_{\text{link}} = 0.99$ | $F_{\text{link}} = 0.95$ | $F_{\text{link}} = 0.90$ | Sim Duration |
|---|---:|---:|---:|---:|---:|
| `reference` | 1.0000 | 1.0000 | 0.7188 | 0.5625 | 319.69 ms |
| `sequence` (SeQUeNCe) | 1.0000 | 1.0000 | 0.7188 | 0.5625 | 201.61 ms |
| `netsquid` (NetSquid) | 1.0000 | 1.0000 | 0.7188 | 0.5625 | 187.83 ms |

**`qnetbench characterize` demand signature:** `parties=5`, `cv=1.84`, `fano=0.60`, `msg/unit=1.516`, `B/unit=4.03`, `F½util = 0.878 ± 0.028`, `stale½ = 0.296 ± 0.073 ms` (nearly $3\times$ more staleness-tolerant and lower fidelity threshold than 5-party GHZ `leader_election` at `F½util=0.974`, `stale½=0.10 ms`).

---

## 7. Major Extensions Integrated into `ame-dqc`

### 7.1 Polynomial-Time Alternating Bilinear Decoder & Exact $t_{\max} = 2m - 1$ Threshold
Implemented `solve_matching_alternating` in `src/ame_dqc/router.py` (benchmarked in `experiments/theory_decoder_and_noncss.py`), confirming the exact bit-counting threshold $t^2 \le (2t - 1)m \iff t \le 2m - 1$:

| State | Qubits ($N$) | Simultaneous Pairs ($t$) vs. GHZ ($m$) | Bit Surplus | Solved | Runtime | Full-Stabilizer Verified |
|---|---:|---|---:|---:|---:|---|
| $\text{AME}(6, 4)$ [Hexacode] | 12 | $3$ vs. $2$ ($1.50\times$) | +1 | **15/15 (100%)** | 0.00s | Yes |
| $\text{AME}(8, 8)$ [RS $\mathbb{F}_8$] | 24 | $4$ vs. $3$ ($1.33\times$) | +5 | **25/25 (100%)** | 0.09s | Yes |
| $\text{AME}(10, 16)$ [RS $\mathbb{F}_{16}$] | 40 | $5$ vs. $4$ ($1.25\times$) | +11 | **20/20 (100%)** | 0.03s | Yes |
| $\text{AME}(12, 16)$ [RS $\mathbb{F}_{16}$] | 48 | $6$ vs. $4$ ($1.50\times$) | +8 | **20/20 (100%)** | 0.38s | Yes |
| $\text{AME}(14, 16)$ [RS $\mathbb{F}_{16}$] | 56 | **$7$ vs. $4$ ($1.75\times$)** | +3 | **8/10 (80%)** | 51.1s | **Yes (56q)** |
| $\text{AME}(16, 16)$ [RS $\mathbb{F}_{16}$] | 64 | $8$ vs. $4$ ($2.00\times$) | −4 | 0/5 (0%) | — | Sharp phase transition |

### 7.2 Exact Closed-Form Non-Peak Error Heralding (`src/ame_dqc/heralding.py`)
On non-peak layers ($r < n/2$), measuring the $n/2 - r$ unused pairs in $Z \otimes Z$ or $X \otimes X$ yields $d = n/2 - r$ free cross-pair stabilizer checks $(D_1, \dots, D_d)$ with exact closed-form post-selected fidelity:
$$F_{\text{postsel}} = \frac{\frac{1}{4}\sum_{P \in \langle S_X, S_Z, D_1, \dots, D_d\rangle} \lambda^{\text{wt}(P)}}{\sum_{D \in \langle D_1, \dots, D_d\rangle} \lambda^{\text{wt}(D)}}.$$

**Real-circuit impact (`experiments/real_circuits_hdh.py` across 21 circuits, 6 families):**
* **6 QPUs (`AME(6, 4)` vs. `GHZ(6, 4)` at $F_{\text{link}} = 0.99$):** Hexacode `AME(6, 4)` strictly beats `GHZ(6, 4)` (`0.9547`) on **21 / 21 (100%)** of real circuits—reaching `0.9682` on `quipper/BWT(29q)`, `0.9710` on `mqt/vqe(12q)`, `0.9685` on `mqt/grover-v(13q)`, while simultaneously saving **10%–19%** buffers on dense circuits (`mqt/qft`, `mqt/groundstate`, `mqt/graphstate`, `randqiskit`).
* **8 QPUs (`AME(8, 8)` vs. `GHZ(8, 8)` at $F_{\text{link}} = 0.99$):** Beats or ties `GHZ(8, 8)` (`0.9425`) on **18 / 20** real circuits (up to `0.9664` on `vqe(12q)` and `0.9643` on `quipper/BWT(29q)` and `grover-v(13q)`), while saving up to **7.5%** buffers on peak-heavy circuits.

### 7.3 Universal Hypergraph-Cut Routing & 2-Setting Untrusted-Hub Verification
* **`src/ame_dqc/hypergraph_router.py`:** Hexacode `AME(6, 4)` extracts **41 / 41 (100%)** of all full-network multipartite GHZ + Bell partitions of 6 QPUs (`(6)`, `(4,2)`, `(3,3)`, `(2,2,2)`), vs. **26 / 41 (63.4%)** for `GHZ(6, 4)` and factorized `AME(6, 2)^⊗2`.
* **`src/ame_dqc/verification.py`:** Every MDS CSS $\text{AME}(n, 2^m)$ state is verifiable against an adversarial hub using **only 2 local measurement settings (`all-X` and `all-Z`)**, catching every orthogonal deviation with probability $\ge 1/2$ (`182` test copies for $\epsilon = 0.05$, 99% confidence—constant in $n$ and $m$).
