# `ame-dqc`

Companion code, benchmarks, and manuscript source for **Absolutely Maximally Entangled States for Distributed Quantum Computing** (María Gragera Garcés, Quantum Software Lab, School of Informatics, University of Edinburgh).

`ame-dqc` is a pure-Python, zero-dependency library for constructing multi-qubit stabilizer $\mathrm{AME}(n, 2^m)$ states, solving single-QPU local Clifford extraction schedules, computing exact Pauli-frame link and hub-gate noise, evaluating non-peak error heralding, and simulating causal star-switched distributed quantum computing (DQC) networks. It also includes adapters for [`HDH`](https://github.com/grageragarces/HDH) and [`qnetbench`](https://github.com/grageragarces/Bench-network-applications).

## Overview of Results

* **Multi-qubit qubit-hardware $\mathrm{AME}(n, 2^m)$ states (Proposition 1):** Grouping $m = O(\log n)$ communication qubits per QPU enables exact qubit stabilizer $\mathrm{AME}(n, 2^m)$ states for arbitrary even $n$ via binary CSS lifts of classical MDS codes over $\mathbb{F}_{2^m}$ (Hexacode for $n = 6, m = 2$; Reed–Solomon for even $n \le 2^m$), verified directly up to 56 qubits ($\mathrm{AME}(14, 16)$).
* **Whole-node helper no-go ceiling (Theorem 1):** Complete local stabilizer measurements on $n - 2r$ helper QPUs are bounded by $r \le \lfloor (n + 1)/4 \rfloor$ via the Singleton bound, forcing $r \le 1$ on $n = 6$.
* **Partial-qubit single-QPU LOCC extraction (Theorem 2):** Retaining one active communication qubit per QPU and measuring $m - 1$ local CSS Pauli operators reduces simultaneous perfect-matching extraction to a finite-field trace-orthogonality condition, $\mathrm{Tr}_{\mathbb{F}_{2^m}/\mathbb{F}_2}(\alpha_k (M_{UV})_{kj} \beta_j) = \delta_{kj}$. An alternating bilinear heuristic achieves $15/15$ matchings on $\mathrm{AME}(6, 4)$ ($r = 3$), $105/105$ on $\mathrm{AME}(8, 8)$ ($r = 4$), $20/20$ on $\mathrm{AME}(10, 16)$ and $\mathrm{AME}(12, 16)$, and $8/10$ on 56-qubit $\mathrm{AME}(14, 16)$ ($r = 7 = 1.75\times$ the $\mathrm{GHZ}$ ceiling).
* **Multipartite hypergraph extraction and 2-setting verification (Propositions 2–3):** Hexacode $\mathrm{AME}(6, 4)$ extracts all $41/41$ full-network 1-ebit GHZ and Bell partitions on 6 QPUs (vs. $26/41$ for $\mathrm{GHZ}(6, 4)$), and every CSS $\mathrm{AME}(n, 2^m)$ buffer can be audited against an i.i.d. untrusted hub using two local settings (`all-X` and `all-Z`) in $K = 182$ test copies at $\varepsilon = 0.05, \delta = 0.01$ (independent of $n$ and $m$).
* **Witness optimization, hub gate noise, and free non-peak heralding (Theorem 3):** Finite-field rescaling lowers Hexacode lifted weights to $(4, 4, 6)$ on $10/15$ matchings ($F(0.99) = 0.9545$, averaging $0.9490$ across all 15 matchings). On non-peak layers ($r < n/2$), local measurements on unused pairs act as free parity checks, beating $\mathrm{GHZ}(6, 4)$ at the $r = m = 2$ saturation boundary on all $92/92$ real circuits containing $r = 2$ layers ($0.9605$ mean at $97.0\%$ acceptance).
* **Pareto frontier across topologies, real circuits, and causal network simulation:** Evaluated across tight cut-entanglement bounds (Star vs. Line/Ring), 126 OpenQASM 2.0 circuits partitioned with `HDH`, cross-backend `qnetbench` validation (`reference`, SeQUeNCe, NetSquid), and a 5-policy causal discrete-event star simulator accounting for exact 64-term joint fidelity, hub 2Q gate noise, finite compute windows, and active data-qubit decoherence.
* **Single-chip IBM Heron hardware validation (`ibm_kingston`, job `dc7cocts2omc738jek30`):** A 16-CNOT common-subexpression Hexacode circuit compiles to 43 heavy-hex CZs (depth 19). Across 25 raw unmitigated circuits (8,192 shots each), 2-setting CSS verification certifies $F_{\mathrm{AME}} \ge 0.5372 \pm 0.0066$; dynamic extraction reaches `0.8513` (antipodal, `+10.5 pp` over independently placed $\mathrm{Ring}\ C_6^{\otimes 2}$ at `0.7461`), `0.8523` (adjacent), and `0.7586` (higher-weight class); non-peak heralding adds `+1.56 pp` at $r = 2$ and `+4.55 pp` at $r = 1$ (reaching `0.8935 ± 0.0026`); and simultaneous $(3,3)$ two-GHZ extraction yields `0.8163 ± 0.0022` and `0.8275 ± 0.0022`.

## Repository Structure

```text
ame-dqc/
├── src/ame_dqc/
│   ├── gf2.py                   # Exact bitwise GF(2) linear algebra and F_{2^m} arithmetic
│   ├── stabilizer.py            # Pure-Python stabilizer state and bipartition entropy engine
│   ├── codes.py                 # MDS CSS AME(n, 2^m) and baseline constructors + topology bounds
│   ├── router.py                # Trace-orthogonality solver, alternating bilinear heuristic, witness optimizer
│   ├── noise.py                 # Exact Pauli-frame link noise and hub CNOT error backpropagation
│   ├── heralding.py             # Exact closed-form non-peak error heralding (Theorem 3)
│   ├── hypergraph_router.py     # 41/41 multipartite GHZ+Bell router and optimal Ring C_6^2 schedules
│   ├── verification.py          # Constant-copy 2-setting CSS hub verification (Proposition 3)
│   ├── simulator.py             # Causal 5-policy star-switched DQC simulator and trace replay
│   └── adapters/
│       ├── hdh_adapter.py       # Communication-layer extraction adapter for HDH
│       └── qnetbench_adapter.py # Portable StarSwitchRouting benchmark adapter for qnetbench
├── experiments/
│   ├── run_all.py                      # Core algebraic, noise, and topology tables
│   ├── theory_decoder_and_noncss.py    # Alternating bilinear scaling up to 64q AME(16, 16)
│   ├── scaling_and_ring_n8.py          # Table 3: n=6..14 noisy scaling and Ring C_8^3 optimization
│   ├── hdh_large_sweep.py              # Table 5 & trace replay: 126 OpenQASM circuits via HDH
│   ├── qnetbench_calibrated_study.py   # Table 6 & Figs. 2-4: causal phase diagram and figures
│   ├── ibm_hardware_demo.py            # Sec. 6.4: 25-circuit IBM Heron hardware & fake-backend suite
│   ├── plot_ibm_hardware.py            # Fig. 5: publication plot from saved ibm_kingston raw counts
│   ├── phase_diagram.py                # Standalone parameter-grid phase diagram script
│   └── real_circuits_hdh.py            # Compact 21-circuit HDH benchmark
├── results/
│   └── ibm_demo_hw_ibm_kingston_dc7cocts2omc738jek30.json # Saved live ibm_kingston raw hardware counts
├── tests/
│   └── test_ame_dqc.py          # Unit and regression test suite (14 tests)
└── paper/
    ├── main.tex                 # Manuscript source (IOP Publishing iopjournal.cls)
    ├── main.pdf                 # Compiled manuscript
    ├── references.bib           # BibTeX references
    ├── iopjournal.cls           # Official IOP Publishing journal class
    ├── orcid.pdf                # ORCID icon asset for iopjournal.cls
    └── figures/                 # Publication PDF figures (Figs. 2-5)
```

## Installation and Tests

Requires Python 3.10+. The core library and unit tests have no external dependencies.

```bash
# Editable install (optional; alternatively prefix commands with PYTHONPATH=src)
pip install -e .

# Run the full test suite (14 tests)
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Reproducing Paper Results and Figures

| Script | Paper Output | Extra Dependencies |
| :--- | :--- | :--- |
| `PYTHONPATH=src python3 experiments/run_all.py` | Tables 1, 2, and 4 (core constructions, routing, noise, topology bounds) | None |
| `PYTHONPATH=src python3 experiments/theory_decoder_and_noncss.py` | Table 2 ($n = 4\text{--}16$ alternating bilinear scaling) | None |
| `PYTHONPATH=src python3 experiments/scaling_and_ring_n8.py` | Table 3 ($n = 6\text{--}14$ hub gate noise, $\mathrm{Ring}\ C_8^{\otimes 3}$, $\mathrm{AME}(8,8)$ heralding) | None |
| `PYTHONPATH=src python3 experiments/hdh_large_sweep.py` | Table 5 & Table 6 trace replay (126 OpenQASM circuits, partitioner sensitivity) | `hdh`, OpenQASM benchmark suite (`AME_DQC_CIRCUIT_DIR`) |
| `PYTHONPATH=src python3 experiments/qnetbench_calibrated_study.py` | Table 6 & Figs. 2–4 (`paper/figures/*.pdf`, causal phase diagram & sensitivity) | `matplotlib`, `numpy` |
| `python3 experiments/ibm_hardware_demo.py --mode analyze --input results/ibm_demo_hw_ibm_kingston_dc7cocts2omc738jek30.json` | Sec. 6.4 hardware summary from saved `ibm_kingston` raw counts (use `--mode ideal`, `--mode fake`, or `--mode hardware` to re-run) | `qiskit`, `qiskit-aer`, `qiskit-ibm-runtime` |
| `python3 experiments/plot_ibm_hardware.py` | Fig. 5 (`paper/figures/fig4_ibm_hardware.pdf`) from saved `ibm_kingston` counts | `matplotlib`, `numpy` |

Generated CSV outputs are written to `results/`.

To compile the manuscript (`pdflatex` and `bibtex` required):

```bash
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Related Libraries

* [`HDH`](https://github.com/grageragarces/HDH): Hybrid Dependency Hypergraph partitioning for distributed quantum circuits (used in Sec. 6.2).
* [`qnetbench`](https://github.com/grageragarces/Bench-network-applications): Quantum-network application benchmark suite hosting the cross-backend `star_switch_routing` verification across `reference`, SeQUeNCe, and NetSquid (used in Sec. 6.3).

## License

MIT License. See [LICENSE](LICENSE) for details.
