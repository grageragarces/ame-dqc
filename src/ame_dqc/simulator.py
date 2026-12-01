"""
Discrete-event Star-switched DQC buffer simulator.

Models BOTH:
  - Exact joint 3-pair fidelity F_joint (via the exact 64-element stabilizer subgroup G_6
    for AME(6,4) and Ring C_6^{otimes 2}, and exact product F_1 F_2 F_3 for independent-pair
    Reactive, Static Bell, and GHZ(6,4) baselines), including link depolarizing noise,
    physically consistent per-qubit memory decay under Protocol A or Protocol B, and exact
    Pauli backpropagation through intra-hub 2-qubit entangling circuits.
  - Unified single-qubit depolarizing survival probability across all n * q_data active
    computational data qubits during online stalls:
        S_data(tau) = ((1 + 3 * exp(-tau / T_coh)) / 4) ** (n * q_data).
  - Physically CAUSAL fixed-lead-time scheduling (default): controller selects a fixed
    non-clairvoyant lead time L <= tau_comp in advance, charging BOTH early idle memory
    aging max(0, L - t_ready) and late data-qubit stalls max(0, t_ready - L). Also supports
    "eager" (L = tau_comp) and "clairvoyant" (ideal-synchronization upper bound) modes.

Fair baselines on n = 6 QPUs with m = 2 communication qubits/QPU:
  1. `reactive_star`: On-demand 2-hop Bell swapping after traffic arrives.
  2. `static_bell`: Pre-allocated 6-edge 2-regular ring mesh using ALL m = 2 comm qubits/QPU.
  3. `ghz_buffer`: Pre-distributed GHZ(6, 4) = 2 independent GHZ_6 copies + reactive fallback.
  4. `ring_c6`: Pre-distributed 2-uniform Ring C_6^{otimes 2} buffer (12 hub CZs, fidelity-optimal
     unrestricted 2Q Pauli schedules across all 15 matchings).
  5. `ame_buffer`: Pre-distributed Hexacode AME(6, 4) buffer (24 hub CNOTs, 1-slot CSS
     extraction across all 15 matchings).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from ame_dqc.codes import hexacode_ame64, ring_baseline
from ame_dqc.heralding import build_heralded_plan
from ame_dqc.hypergraph_router import optimize_6qpu_ring_matching_schedule
from ame_dqc.noise import (
    analyze_extracted_matching,
    css_encoding_cnots,
    exact_ghz_distilled_fidelity,
)
from ame_dqc.router import Matching, generate_matchings, optimize_matching_witness
from ame_dqc.stabilizer import Pauli


@dataclass(frozen=True)
class HardwareConfig:
    n_qpus: int = 6
    m_comm_qubits: int = 2
    q_data_per_qpu: int = 4           # Active computational data qubits per QPU
    p_gen: float = 0.05               # Elementary link success probability per attempt slot
    t_coh_comm: float = 2000.0        # Communication-qubit memory coherence (in slots)
    t_coh_data: float = 2000.0        # Data-qubit memory coherence (in slots)
    f_link: float = 0.99              # Elementary link Bell-pair fidelity
    classical_latency: int = 1        # Classical signaling round-trip (in slots)
    parallel_ports: int = 1           # Optical ports per QPU (1=sequential, m=parallel)
    prep_protocol: str = "A"          # "A": encode at t=0; "B": links first then hub encode
    tau_comp: Optional[float] = None  # Inter-layer compute budget (None => unconstrained L* <= inf)
    eps_2q_hub: float = 0.0           # Intra-hub 2-qubit depolarizing gate error
    scheduling_mode: str = "causal"   # "causal" (fixed non-clairvoyant L), "eager" (L=tau_comp), or "clairvoyant"
    lead_time: Optional[float] = None # Fixed causal lead time L (None => calibrate optimal L* on separate seed)


@dataclass(frozen=True)
class PolicyMetrics:
    policy: str
    avg_online_latency_slots: float
    avg_bell_fidelity: float             # Mean marginal per-pair fidelity
    avg_data_survival_prob: float        # Unified depolarizing data-qubit survival probability
    avg_effective_round_fidelity: float  # Exact F_joint * S_data
    se_effective_round_fidelity: float = 0.0
    causal_lead_time_slots: Optional[float] = None


def _geom(rng: random.Random, p: float) -> int:
    u = rng.random()
    return int(math.log(1.0 - u) / math.log(1.0 - p)) + 1


def _depol_data_survival(latency: float, total_data_q: int, t_coh_data: float) -> float:
    """Unified single-qubit depolarizing no-error survival probability across total_data_q qubits."""
    p_id = 0.25 * (1.0 + 3.0 * math.exp(-latency / t_coh_data))
    return p_id ** total_data_q


# Cached exact 15-matching lifted stabilizer triples, 64-element G_6 subgroups, and gate counts
_CACHED_AME6_TRIPLES: Optional[List[List[Tuple[Pauli, Pauli, Pauli]]]] = None
_CACHED_RING6_TRIPLES: Optional[List[List[Tuple[Pauli, Pauli, Pauli]]]] = None
_CACHED_AME6_GATE_COUNTS: Optional[List[List[Tuple[int, int, int]]]] = None
_CACHED_RING6_GATE_COUNTS: Optional[List[List[Tuple[int, int, int]]]] = None
_CACHED_AME6_G6: Optional[List[Tuple[List[int], List[int]]]] = None
_CACHED_RING6_G6: Optional[List[Tuple[List[int], List[int]]]] = None


def _active_cnot_count_pauli(px: int, pz: int, cnots: List[Tuple[int, int]]) -> int:
    active = 0
    for ctrl, tgt in reversed(cnots):
        if (((px | pz) >> ctrl) & 1) or (((px | pz) >> tgt) & 1):
            active += 1
        if (px >> ctrl) & 1:
            px ^= 1 << tgt
        if (pz >> tgt) & 1:
            pz ^= 1 << ctrl
    return active


def _active_cz_count_pauli(px: int, pz: int, czs: List[Tuple[int, int]]) -> int:
    active = 0
    for a, b in reversed(czs):
        if (((px | pz) >> a) & 1) or (((px | pz) >> b) & 1):
            active += 1
        if (px >> a) & 1:
            pz ^= 1 << b
        if (px >> b) & 1:
            pz ^= 1 << a
    return active


def _active_cnot_counts_for_triple(
    triple: Tuple[Pauli, Pauli, Pauli], cnots: List[Tuple[int, int]]
) -> Tuple[int, int, int]:
    return (
        _active_cnot_count_pauli(triple[0][0], triple[0][1], cnots),
        _active_cnot_count_pauli(triple[1][0], triple[1][1], cnots),
        _active_cnot_count_pauli(triple[2][0], triple[2][1], cnots),
    )


def _active_cz_counts_for_triple(
    triple: Tuple[Pauli, Pauli, Pauli], czs: List[Tuple[int, int]]
) -> Tuple[int, int, int]:
    """Exact Pauli backpropagation through a CZ graph-state preparation circuit."""
    return (
        _active_cz_count_pauli(triple[0][0], triple[0][1], czs),
        _active_cz_count_pauli(triple[1][0], triple[1][1], czs),
        _active_cz_count_pauli(triple[2][0], triple[2][1], czs),
    )


def _build_g6_subgroup(
    triples: List[Tuple[Pauli, Pauli, Pauli]],
    gates: List[Tuple[int, int]],
    is_cz: bool,
) -> Tuple[List[int], List[int]]:
    """
    Build the exact 64-element stabilizer subgroup G_6 generated by the 6 lifted Bell
    generators (S_{X,k}, S_{Z,k}) for k=1..3, returning (supports, active_gate_counts).
    """
    gens: List[Pauli] = []
    for sx, sz, _ in triples:
        gens.append(sx)
        gens.append(sz)
    supps: List[int] = []
    gcnts: List[int] = []
    for mask in range(64):
        px, pz = 0, 0
        for b in range(6):
            if (mask >> b) & 1:
                px ^= gens[b][0]
                pz ^= gens[b][1]
        supps.append(px | pz)
        gcnts.append(
            _active_cz_count_pauli(px, pz, gates) if is_cz else _active_cnot_count_pauli(px, pz, gates)
        )
    return supps, gcnts


def _get_exact_6qpu_data() -> Tuple[
    List[List[Tuple[Pauli, Pauli, Pauli]]],
    List[List[Tuple[int, int, int]]],
    List[Tuple[List[int], List[int]]],
    List[List[Tuple[Pauli, Pauli, Pauli]]],
    List[List[Tuple[int, int, int]]],
    List[Tuple[List[int], List[int]]],
]:
    global _CACHED_AME6_TRIPLES, _CACHED_RING6_TRIPLES
    global _CACHED_AME6_GATE_COUNTS, _CACHED_RING6_GATE_COUNTS
    global _CACHED_AME6_G6, _CACHED_RING6_G6
    if (
        _CACHED_AME6_TRIPLES is not None
        and _CACHED_RING6_TRIPLES is not None
        and _CACHED_AME6_GATE_COUNTS is not None
        and _CACHED_RING6_GATE_COUNTS is not None
        and _CACHED_AME6_G6 is not None
        and _CACHED_RING6_G6 is not None
    ):
        return (
            _CACHED_AME6_TRIPLES,
            _CACHED_AME6_GATE_COUNTS,
            _CACHED_AME6_G6,
            _CACHED_RING6_TRIPLES,
            _CACHED_RING6_GATE_COUNTS,
            _CACHED_RING6_G6,
        )

    b6 = hexacode_ame64()
    cnots_ame = css_encoding_cnots(b6.state)
    c6_2 = ring_baseline(6, 2)
    # 12 CZ gates for 2 interleaved copies of C_6: qubit 2*p + copy
    czs_ring = [(2 * p + c, 2 * ((p + 1) % 6) + c) for c in range(2) for p in range(6)]
    matchings = generate_matchings(6, 3)

    ame_triples: List[List[Tuple[Pauli, Pauli, Pauli]]] = []
    ame_gcounts: List[List[Tuple[int, int, int]]] = []
    ame_g6: List[Tuple[List[int], List[int]]] = []
    ring_triples: List[List[Tuple[Pauli, Pauli, Pauli]]] = []
    ring_gcounts: List[List[Tuple[int, int, int]]] = []
    ring_g6: List[Tuple[List[int], List[int]]] = []

    for pm in matchings:
        sched = optimize_matching_witness(b6, pm, include_global_rescaling=True)
        assert sched is not None
        an_ame = analyze_extracted_matching(b6.state, 6, 2, sched.measured_paulis, pm)
        tr_a = [a.lifted_triple for a in an_ame]
        ame_triples.append(tr_a)
        ame_gcounts.append([_active_cnot_counts_for_triple(t, cnots_ame) for t in tr_a])
        ame_g6.append(_build_g6_subgroup(tr_a, cnots_ame, is_cz=False))

        meas_r = optimize_6qpu_ring_matching_schedule(c6_2, pm, f_link=0.99)
        assert meas_r is not None
        an_ring = analyze_extracted_matching(c6_2, 6, 2, meas_r, pm)
        tr_r = [a.lifted_triple for a in an_ring]
        ring_triples.append(tr_r)
        ring_gcounts.append([_active_cz_counts_for_triple(t, czs_ring) for t in tr_r])
        ring_g6.append(_build_g6_subgroup(tr_r, czs_ring, is_cz=True))

    _CACHED_AME6_TRIPLES = ame_triples
    _CACHED_AME6_GATE_COUNTS = ame_gcounts
    _CACHED_AME6_G6 = ame_g6
    _CACHED_RING6_TRIPLES = ring_triples
    _CACHED_RING6_GATE_COUNTS = ring_gcounts
    _CACHED_RING6_G6 = ring_g6
    return ame_triples, ame_gcounts, ame_g6, ring_triples, ring_gcounts, ring_g6


def _exact_fid_with_gate_counts(
    triple: Tuple[Pauli, Pauli, Pauli],
    qubit_lambdas: List[float],
    gate_counts: Optional[Tuple[int, int, int]],
    lam_g: float,
) -> float:
    tot = 1.0
    for idx, (px, pz) in enumerate(triple):
        supp = px | pz
        prod = 1.0
        q = 0
        while supp:
            if supp & 1:
                prod *= qubit_lambdas[q]
            supp >>= 1
            q += 1
        if gate_counts is not None and lam_g < 1.0:
            prod *= lam_g ** gate_counts[idx]
        tot += prod
    return 0.25 * tot


def _exact_joint_fid_g6(
    supps: List[int],
    gcnts: List[int],
    qubit_lambdas: List[float],
    lam_g: float,
) -> float:
    """Exact 64-term joint 3-pair fidelity under per-qubit depolarizing decay and hub gate noise."""
    tot = 0.0
    use_g = lam_g < 1.0
    for supp, gc in zip(supps, gcnts):
        prod = 1.0
        s = supp
        q = 0
        while s:
            if s & 1:
                prod *= qubit_lambdas[q]
            s >>= 1
            q += 1
        if use_g and gc:
            prod *= lam_g ** gc
        tot += prod
    return tot / 64.0


def _resolve_wait_and_stall(
    t_ready: float,
    cfg: HardwareConfig,
    lead_time: Optional[float],
) -> Tuple[float, float]:
    """
    Return (queue_stall, idle_wait) for a pre-distributed buffer finishing at stochastic t_ready.
      - "clairvoyant": ideal synchronization upper bound (idle_wait = 0, stall = max(0, t_ready - tau_comp)).
      - "eager": preparation starts at t=0 of compute window (L = tau_comp).
      - "causal": fixed non-clairvoyant lead time L <= tau_comp chosen in advance;
                  early completion ages idle by (L - t_ready), late completion stalls by (t_ready - L).
    """
    if cfg.scheduling_mode == "clairvoyant":
        stall = 0.0 if cfg.tau_comp is None else max(0.0, t_ready - cfg.tau_comp)
        return stall, 0.0
    if cfg.scheduling_mode == "eager":
        if cfg.tau_comp is None:
            raise ValueError("scheduling_mode='eager' requires finite cfg.tau_comp")
        L = cfg.tau_comp
        return max(0.0, t_ready - L), max(0.0, L - t_ready)
    if cfg.scheduling_mode == "causal":
        assert lead_time is not None
        L = min(lead_time, cfg.tau_comp) if cfg.tau_comp is not None else lead_time
        return max(0.0, t_ready - L), max(0.0, L - t_ready)
    raise ValueError(f"Unknown scheduling_mode: {cfg.scheduling_mode!r}")


def _calibrate_causal_lead_times(
    cfg: HardwareConfig,
    calib_rounds: int = 400,
    calib_seed: int = 12026,
) -> Dict[str, float]:
    """
    Select non-clairvoyant hardware-optimal fixed lead time L* <= tau_comp per pre-distributed
    policy on an independent calibration seed (zero oracle knowledge of evaluation realizations).
    """
    base_grid = [20.0, 40.0, 55.0, 70.0, 85.0, 100.0, 115.0, 130.0, 150.0, 175.0]
    if cfg.tau_comp is not None:
        cands = sorted({L for L in base_grid if L <= cfg.tau_comp} | {float(cfg.tau_comp)})
    else:
        cands = base_grid

    best_score: Dict[str, float] = {k: -1.0 for k in ("static_bell", "ghz_buffer", "ring_c6", "ame_buffer")}
    best_L: Dict[str, float] = {k: cands[0] for k in best_score}
    for L in cands:
        res = _run_policies_with_fixed_leads(
            cfg,
            lead_times={k: L for k in best_score},
            n_rounds=calib_rounds,
            seed=calib_seed,
        )
        for k in best_score:
            sc = res[k].avg_effective_round_fidelity
            if sc > best_score[k]:
                best_score[k] = sc
                best_L[k] = L
    return best_L


def _run_policies_with_fixed_leads(
    cfg: HardwareConfig,
    lead_times: Dict[str, Optional[float]],
    n_rounds: int,
    seed: int,
) -> Dict[str, PolicyMetrics]:
    ame_triples, ame_gcounts, ame_g6, ring_triples, ring_gcounts, ring_g6 = _get_exact_6qpu_data()
    matchings = generate_matchings(6, 3)
    ring_edges_set = {(i, (i + 1) % 6) for i in range(6)} | {((i + 1) % 6, i) for i in range(6)}
    static_hits_by_idx = [sum(1 for e in pm if e in ring_edges_set) for pm in matchings]

    rng = random.Random(seed)
    n, m, r = cfg.n_qpus, cfg.m_comm_qubits, cfg.n_qpus // 2
    lam_l = 1.0 - 4.0 * (1.0 - cfg.f_link) / 3.0
    lam_g = 1.0 - 16.0 * cfg.eps_2q_hub / 15.0
    total_data_q = n * cfg.q_data_per_qpu

    def offline_prep_times() -> List[int]:
        times: List[int] = []
        for _ in range(n):
            if cfg.parallel_ports >= m:
                times.extend([_geom(rng, cfg.p_gen), _geom(rng, cfg.p_gen)])
            else:
                t1 = _geom(rng, cfg.p_gen)
                t2 = t1 + _geom(rng, cfg.p_gen)
                times.extend([t1, t2])
        return times

    def buffer_qubit_lambdas(q_times: List[int], t_ready: int, extra_wait: float) -> List[float]:
        out: List[float] = []
        for t_i in q_times:
            if cfg.prep_protocol == "A":
                decay_t = t_ready + extra_wait
            else:
                decay_t = 2.0 * (t_ready - t_i) + extra_wait
            out.append(lam_l * math.exp(-decay_t / cfg.t_coh_comm))
        return out

    def summarize(
        name: str,
        lats: List[float],
        f_bells: List[float],
        f_effs: List[float],
        lead_used: Optional[float] = None,
    ) -> PolicyMetrics:
        k_n = len(f_effs)
        avg_lat = sum(lats) / k_n
        avg_fb = sum(f_bells) / k_n
        avg_ds = sum(_depol_data_survival(lt, total_data_q, cfg.t_coh_data) for lt in lats) / k_n
        avg_ef = sum(f_effs) / k_n
        var_ef = sum((x - avg_ef) ** 2 for x in f_effs) / max(1, k_n - 1)
        se_ef = math.sqrt(var_ef / k_n)
        return PolicyMetrics(name, avg_lat, avg_fb, avg_ds, avg_ef, se_ef, lead_used)

    # 1. Reactive 2-Hop Star Swapping (exact joint = F_1 F_2 F_3 since pairs are disjoint)
    lats_r, fb_r, fe_r = [], [], []
    for _ in range(n_rounds):
        ts = [_geom(rng, cfg.p_gen) for _ in range(n)]
        pair_ready = [max(ts[2 * k], ts[2 * k + 1]) + cfg.classical_latency for k in range(r)]
        lat = max(pair_ready)
        f_pairs = []
        for k in range(r):
            ta, tb = ts[2 * k], ts[2 * k + 1]
            t_swap = max(ta, tb)
            dt_a = 2.0 * (t_swap - ta) + (lat - t_swap)
            dt_b = 2.0 * (t_swap - tb) + (lat - t_swap)
            lam_eff = (lam_l * math.exp(-dt_a / cfg.t_coh_comm)) * (lam_l * math.exp(-dt_b / cfg.t_coh_comm))
            f_pairs.append(0.25 * (1.0 + 3.0 * lam_eff))
        data_surv = _depol_data_survival(float(lat), total_data_q, cfg.t_coh_data)
        lats_r.append(float(lat))
        fb_r.append(sum(f_pairs) / r)
        fe_r.append((f_pairs[0] * f_pairs[1] * f_pairs[2]) * data_surv)

    # Exact depth-3 GHZ_6 hub preparation tree (5 CNOTs per copy): consistent with Sec. 5.1
    cnots_ghz6_tree = [(0, 3), (0, 1), (3, 4), (1, 2), (4, 5)]
    ghz6_pair_gcounts: List[Tuple[int, int, int]] = []
    for u in range(6):
        for v in range(u + 1, 6):
            z_uv = (1 << u) | (1 << v)
            ghz6_pair_gcounts.append(
                _active_cnot_counts_for_triple(((0b111111, 0), (0, z_uv), (0b111111, z_uv)), cnots_ghz6_tree)
            )

    # 2. Fair Static Pre-Allocated Bell Mesh (ALL m=2 qubits/QPU = 6 fixed ring edges)
    lats_s, fb_s, fe_s = [], [], []
    L_s = lead_times["static_bell"]
    for _ in range(n_rounds):
        m_idx = rng.randrange(15)
        k_hits = static_hits_by_idx[m_idx]
        k_miss = r - k_hits
        q_times_s = offline_prep_times()
        edge_links = [(q_times_s[2 * p], q_times_s[2 * ((p + 1) % 6) + 1]) for p in range(6)]
        pair_prep = [max(a, b) for a, b in edge_links]
        t_ready_s = max(pair_prep)
        queue_stall, idle_wait = _resolve_wait_and_stall(float(t_ready_s), cfg, L_s)

        def _prestored_edge_fid(edge_idx: int, extra_online_wait: float) -> float:
            ta, tb = edge_links[edge_idx]
            tp = pair_prep[edge_idx]
            dt_a = 2.0 * (tp - ta) + (t_ready_s - tp) + idle_wait + extra_online_wait
            dt_b = 2.0 * (tp - tb) + (t_ready_s - tp) + idle_wait + extra_online_wait
            lam_eff = (lam_l * math.exp(-dt_a / cfg.t_coh_comm)) * (
                lam_l * math.exp(-dt_b / cfg.t_coh_comm)
            )
            return 0.25 * (1.0 + 3.0 * lam_eff)

        if k_miss == 0:
            lat = queue_stall + cfg.classical_latency
            f_pairs = [_prestored_edge_fid(2 * k, float(cfg.classical_latency)) for k in range(r)]
        else:
            miss_links = [(_geom(rng, cfg.p_gen), _geom(rng, cfg.p_gen)) for _ in range(k_miss)]
            lat_miss = max(max(a, b) for a, b in miss_links) + cfg.classical_latency
            lat = queue_stall + lat_miss
            f_pairs = [_prestored_edge_fid(k, float(lat_miss)) for k in range(k_hits)]
            for a, b in miss_links:
                t_swap = max(a, b)
                dt_a = 2.0 * (t_swap - a) + (lat_miss - t_swap)
                dt_b = 2.0 * (t_swap - b) + (lat_miss - t_swap)
                lam_eff = (lam_l * math.exp(-dt_a / cfg.t_coh_comm)) * (
                    lam_l * math.exp(-dt_b / cfg.t_coh_comm)
                )
                f_pairs.append(0.25 * (1.0 + 3.0 * lam_eff))
        data_surv = _depol_data_survival(float(lat), total_data_q, cfg.t_coh_data)
        lats_s.append(float(lat))
        fb_s.append(sum(f_pairs) / r)
        fe_s.append((f_pairs[0] * f_pairs[1] * f_pairs[2]) * data_surv)

    # 3. Fair Pre-Distributed GHZ(6, 4) Buffer (2 independent GHZ_6 copies + reactive fallback)
    lats_g, fb_g, fe_g = [], [], []
    L_g = lead_times["ghz_buffer"]
    for _ in range(n_rounds):
        q_times = offline_prep_times()
        c1_times = [q_times[2 * p] for p in range(n)]
        c2_times = [q_times[2 * p + 1] for p in range(n)]
        t_r1, t_r2 = max(c1_times), max(c2_times)
        t_ready_all = max(t_r1, t_r2)
        queue_stall, idle_wait = _resolve_wait_and_stall(float(t_ready_all), cfg, L_g)

        t3a, t3b = _geom(rng, cfg.p_gen), _geom(rng, cfg.p_gen)
        t_swap3 = max(t3a, t3b)
        lat_fb = t_swap3 + cfg.classical_latency
        lat = queue_stall + lat_fb

        f_pre_list: List[float] = []
        for copy_times, tr in ((c1_times, t_r1), (c2_times, t_r2)):
            extra_before_meas = max(0.0, t_ready_all - tr) + idle_wait + cfg.classical_latency
            ql = buffer_qubit_lambdas(copy_times, tr, extra_before_meas)
            wait_after_meas = max(0.0, lat_fb - cfg.classical_latency)
            surv_decay = math.exp(-wait_after_meas / cfg.t_coh_comm)
            ql[0] *= surv_decay
            ql[1] *= surv_decay
            prod_all = 1.0
            for v in ql:
                prod_all *= v
            prod_01 = ql[0] * ql[1]
            gx_c, gz_c, gxz_c = ghz6_pair_gcounts[rng.randrange(15)]
            g_x = lam_g**gx_c if cfg.eps_2q_hub > 0.0 else 1.0
            g_z = lam_g**gz_c if cfg.eps_2q_hub > 0.0 else 1.0
            g_xz = lam_g**gxz_c if cfg.eps_2q_hub > 0.0 else 1.0
            f_pre_list.append(0.25 * (1.0 + prod_01 * g_z + prod_all * (g_x + g_xz)))

        dt_3a = 2.0 * (t_swap3 - t3a) + (lat_fb - t_swap3)
        dt_3b = 2.0 * (t_swap3 - t3b) + (lat_fb - t_swap3)
        lam_3 = (lam_l * math.exp(-dt_3a / cfg.t_coh_comm)) * (
            lam_l * math.exp(-dt_3b / cfg.t_coh_comm)
        )
        f_3 = 0.25 * (1.0 + 3.0 * lam_3)
        data_surv = _depol_data_survival(float(lat), total_data_q, cfg.t_coh_data)
        lats_g.append(float(lat))
        fb_g.append((f_pre_list[0] + f_pre_list[1] + f_3) / 3.0)
        fe_g.append((f_pre_list[0] * f_pre_list[1] * f_3) * data_surv)

    # 4. Pre-Distributed Ring C_6^{otimes 2} Buffer (exact 64-term F_joint + 12-CZ backpropagation)
    lats_c, fb_c, fe_c = [], [], []
    L_c = lead_times["ring_c6"]
    for _ in range(n_rounds):
        m_idx = rng.randrange(15)
        q_times = offline_prep_times()
        t_ready = max(q_times)
        queue_stall, idle_wait = _resolve_wait_and_stall(float(t_ready), cfg, L_c)
        lat = queue_stall + cfg.classical_latency
        ql = buffer_qubit_lambdas(q_times, t_ready, idle_wait + float(cfg.classical_latency))
        triples = ring_triples[m_idx]
        gcounts = ring_gcounts[m_idx]
        f_pairs = [
            _exact_fid_with_gate_counts(tr, ql, gc if cfg.eps_2q_hub > 0.0 else None, lam_g)
            for tr, gc in zip(triples, gcounts)
        ]
        supps_r, gcnts_r = ring_g6[m_idx]
        f_joint = _exact_joint_fid_g6(supps_r, gcnts_r, ql, lam_g if cfg.eps_2q_hub > 0.0 else 1.0)
        data_surv = _depol_data_survival(float(lat), total_data_q, cfg.t_coh_data)
        lats_c.append(float(lat))
        fb_c.append(sum(f_pairs) / 3.0)
        fe_c.append(f_joint * data_surv)

    # 5. Pre-Distributed AME(6, 4) Hexacode Buffer (exact 64-term F_joint + 24-CNOT backpropagation)
    lats_a, fb_a, fe_a = [], [], []
    L_a = lead_times["ame_buffer"]
    for _ in range(n_rounds):
        m_idx = rng.randrange(15)
        q_times = offline_prep_times()
        t_ready = max(q_times)
        queue_stall, idle_wait = _resolve_wait_and_stall(float(t_ready), cfg, L_a)
        lat = queue_stall + cfg.classical_latency
        ql = buffer_qubit_lambdas(q_times, t_ready, idle_wait + float(cfg.classical_latency))
        triples = ame_triples[m_idx]
        gcounts = ame_gcounts[m_idx]
        f_pairs = [
            _exact_fid_with_gate_counts(tr, ql, gc if cfg.eps_2q_hub > 0.0 else None, lam_g)
            for tr, gc in zip(triples, gcounts)
        ]
        supps_a, gcnts_a = ame_g6[m_idx]
        f_joint = _exact_joint_fid_g6(supps_a, gcnts_a, ql, lam_g if cfg.eps_2q_hub > 0.0 else 1.0)
        data_surv = _depol_data_survival(float(lat), total_data_q, cfg.t_coh_data)
        lats_a.append(float(lat))
        fb_a.append(sum(f_pairs) / 3.0)
        fe_a.append(f_joint * data_surv)

    return {
        "reactive_star": summarize("Reactive 2-Hop Star", lats_r, fb_r, fe_r, None),
        "static_bell": summarize("Static Bell Mesh (m=2)", lats_s, fb_s, fe_s, L_s),
        "ghz_buffer": summarize("GHZ(6,4) + Fallback", lats_g, fb_g, fe_g, L_g),
        "ring_c6": summarize("Ring C_6^2 Buffer", lats_c, fb_c, fe_c, L_c),
        "ame_buffer": summarize("AME(6,4) Hexacode", lats_a, fb_a, fe_a, L_a),
    }


def simulate_star_buffer_policies(
    cfg: HardwareConfig,
    n_rounds: int = 3000,
    seed: int = 2026,
) -> Dict[str, PolicyMetrics]:
    """
    Compare 5 Star-switched DQC communication policies on dynamic random perfect matchings
    (r = n/2 = 3 simultaneous pairs per round) under fixed m = 2 communication qubits/QPU.
    """
    if cfg.n_qpus != 6 or cfg.m_comm_qubits != 2:
        raise ValueError("Simulator parameterized for n=6, m=2 (Hexacode vs GHZ(6,4) vs Ring C_6^2)")
    if cfg.prep_protocol not in ("A", "B"):
        raise ValueError(f"prep_protocol must be 'A' or 'B', got {cfg.prep_protocol!r}")
    if cfg.scheduling_mode not in ("causal", "eager", "clairvoyant"):
        raise ValueError(f"scheduling_mode must be 'causal', 'eager', or 'clairvoyant', got {cfg.scheduling_mode!r}")

    if cfg.scheduling_mode == "causal":
        if cfg.lead_time is not None:
            eff_L = min(cfg.lead_time, cfg.tau_comp) if cfg.tau_comp is not None else cfg.lead_time
            lead_times: Dict[str, Optional[float]] = {
                k: eff_L for k in ("static_bell", "ghz_buffer", "ring_c6", "ame_buffer")
            }
        else:
            lead_times = dict(_calibrate_causal_lead_times(cfg, calib_rounds=400, calib_seed=seed + 10000))
    elif cfg.scheduling_mode == "eager":
        if cfg.tau_comp is None:
            raise ValueError("scheduling_mode='eager' requires finite cfg.tau_comp")
        lead_times = {k: float(cfg.tau_comp) for k in ("static_bell", "ghz_buffer", "ring_c6", "ame_buffer")}
    else:
        lead_times = {k: None for k in ("static_bell", "ghz_buffer", "ring_c6", "ame_buffer")}

    return _run_policies_with_fixed_leads(cfg, lead_times, n_rounds=n_rounds, seed=seed)


def simulate_circuit_trace_policies(
    rounds: Sequence[Matching],
    cfg: HardwareConfig,
    n_trials: int = 20,
    seed: int = 2026,
) -> Dict[str, PolicyMetrics]:
    """
    Replay a real HDH-partitioned 6-QPU circuit trace (mixed r in {1, 2, 3} matching rounds)
    through the same physically causal discrete-event star simulator (exact joint fidelity on
    r=1,2,3 + unified depolarizing data-qubit survival).
    """
    if not rounds:
        raise ValueError("rounds must be non-empty")
    ame_triples, ame_gcounts, ame_g6, ring_triples, ring_gcounts, ring_g6 = _get_exact_6qpu_data()
    all_pm = generate_matchings(6, 3)
    pm_to_idx = {pm: i for i, pm in enumerate(all_pm)}
    ring_edges_set = {(i, (i + 1) % 6) for i in range(6)} | {((i + 1) % 6, i) for i in range(6)}
    cnots_ghz6_tree = [(0, 3), (0, 1), (3, 4), (1, 2), (4, 5)]
    ghz_g_by_pair: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    for u in range(6):
        for v in range(u + 1, 6):
            z_uv = (1 << u) | (1 << v)
            ghz_g_by_pair[(u, v)] = _active_cnot_counts_for_triple(
                ((0b111111, 0), (0, z_uv), (0b111111, z_uv)), cnots_ghz6_tree
            )

    # Pad each partial matching to a perfect matching for AME/Ring exact lifted generators
    b6 = hexacode_ame64()
    cnots_ame = css_encoding_cnots(b6.state)
    c6_1 = ring_baseline(6, 1)
    czs_c6_1 = [(p, (p + 1) % 6) for p in range(6)]
    ring_single_dist_weights = {1: (3, 3, 4), 2: (3, 3, 4), 3: (4, 4, 4)}
    # Exact active CZ counts on single C_6 from Pauli backpropagation of optimal single-copy schedules:
    # d=1: (3, 4, 4), d=2: (4, 6, 6), d=3: (3, 6, 6)
    ring_single_gcounts = {1: (3, 4, 4), 2: (4, 6, 6), 3: (3, 6, 6)}

    # Build exact 2^(2r)-term subgroup for partial matchings on AME (unconditional; conservative vs heralded)
    ame_sub_cache: Dict[Matching, Tuple[List[int], List[int], List[Tuple[Pauli, Pauli, Pauli]], List[Tuple[int, int, int]]]] = {}

    def get_ame_sub(m: Matching):
        if m in ame_sub_cache:
            return ame_sub_cache[m]
        used = {v for pair in m for v in pair}
        unused = [p for p in range(6) if p not in used]
        padded = tuple(sorted(m + tuple((unused[i], unused[i + 1]) for i in range(0, len(unused), 2))))
        pidx = pm_to_idx[padded]
        req_indices = [padded.index(pair) for pair in m]
        sel_triples = [ame_triples[pidx][i] for i in req_indices]
        sel_gcounts = [ame_gcounts[pidx][i] for i in req_indices]
        gens: List[Pauli] = []
        for sx, sz, _ in sel_triples:
            gens.append(sx)
            gens.append(sz)
        supps, gcnts = [], []
        for mask in range(1 << len(gens)):
            px, pz = 0, 0
            for b in range(len(gens)):
                if (mask >> b) & 1:
                    px ^= gens[b][0]
                    pz ^= gens[b][1]
            supps.append(px | pz)
            gcnts.append(_active_cnot_count_pauli(px, pz, cnots_ame))
        ame_sub_cache[m] = (supps, gcnts, sel_triples, sel_gcounts)
        return ame_sub_cache[m]

    # Calibrate causal lead times on peak-matching helper if needed
    if cfg.scheduling_mode == "causal" and cfg.lead_time is None:
        lead_times = dict(_calibrate_causal_lead_times(cfg, calib_rounds=300, calib_seed=seed + 20000))
    elif cfg.scheduling_mode == "causal":
        eff_L = min(cfg.lead_time, cfg.tau_comp) if cfg.tau_comp is not None else cfg.lead_time  # type: ignore[arg-type]
        lead_times = {k: eff_L for k in ("static_bell", "ghz_buffer", "ring_c6", "ame_buffer")}
    elif cfg.scheduling_mode == "eager":
        assert cfg.tau_comp is not None
        lead_times = {k: float(cfg.tau_comp) for k in ("static_bell", "ghz_buffer", "ring_c6", "ame_buffer")}
    else:
        lead_times = {k: None for k in ("static_bell", "ghz_buffer", "ring_c6", "ame_buffer")}

    rng = random.Random(seed)
    n, m_q = cfg.n_qpus, cfg.m_comm_qubits
    lam_l = 1.0 - 4.0 * (1.0 - cfg.f_link) / 3.0
    lam_g = 1.0 - 16.0 * cfg.eps_2q_hub / 15.0
    total_data_q = n * cfg.q_data_per_qpu

    def offline_prep_times() -> List[int]:
        times: List[int] = []
        for _ in range(n):
            if cfg.parallel_ports >= m_q:
                times.extend([_geom(rng, cfg.p_gen), _geom(rng, cfg.p_gen)])
            else:
                t1 = _geom(rng, cfg.p_gen)
                t2 = t1 + _geom(rng, cfg.p_gen)
                times.extend([t1, t2])
        return times

    def buf_ql(q_times: List[int], t_ready: int, extra_wait: float) -> List[float]:
        return [
            lam_l * math.exp(-((t_ready + extra_wait) if cfg.prep_protocol == "A" else (2.0 * (t_ready - t_i) + extra_wait)) / cfg.t_coh_comm)
            for t_i in q_times
        ]

    # Collect per-round averages across n_trials * len(rounds)
    acc: Dict[str, Tuple[List[float], List[float], List[float]]] = {
        k: ([], [], []) for k in ("reactive_star", "static_bell", "ghz_buffer", "ring_c6", "ame_buffer")
    }

    for _ in range(n_trials):
        for rd in rounds:
            r = len(rd)
            # 1. Reactive 2-Hop
            ts = [_geom(rng, cfg.p_gen) for _ in range(2 * r)]
            lat_r = max(max(ts[2 * k], ts[2 * k + 1]) + cfg.classical_latency for k in range(r))
            fp_r = []
            for k in range(r):
                ta, tb = ts[2 * k], ts[2 * k + 1]
                tsw = max(ta, tb)
                dta = 2.0 * (tsw - ta) + (lat_r - tsw)
                dtb = 2.0 * (tsw - tb) + (lat_r - tsw)
                fp_r.append(0.25 * (1.0 + 3.0 * lam_l * math.exp(-dta / cfg.t_coh_comm) * lam_l * math.exp(-dtb / cfg.t_coh_comm)))
            f_joint_r = 1.0
            for v in fp_r:
                f_joint_r *= v
            acc["reactive_star"][0].append(float(lat_r))
            acc["reactive_star"][1].append(sum(fp_r) / r)
            acc["reactive_star"][2].append(f_joint_r * _depol_data_survival(float(lat_r), total_data_q, cfg.t_coh_data))

            # 2. Static Bell (m=2 ring mesh)
            k_hits = sum(1 for e in rd if e in ring_edges_set)
            k_miss = r - k_hits
            q_s = offline_prep_times()
            edges_s = [(q_s[2 * p], q_s[2 * ((p + 1) % 6) + 1]) for p in range(6)]
            pp_s = [max(a, b) for a, b in edges_s]
            tr_s = max(pp_s)
            st_s, id_s = _resolve_wait_and_stall(float(tr_s), cfg, lead_times["static_bell"])
            if k_miss == 0:
                lat_s = st_s + cfg.classical_latency
                wait_pre = float(cfg.classical_latency)
                miss_f: List[float] = []
            else:
                ml = [(_geom(rng, cfg.p_gen), _geom(rng, cfg.p_gen)) for _ in range(k_miss)]
                lat_m = max(max(a, b) for a, b in ml) + cfg.classical_latency
                lat_s = st_s + lat_m
                wait_pre = float(lat_m)
                miss_f = []
                for a, b in ml:
                    tsw = max(a, b)
                    dta = 2.0 * (tsw - a) + (lat_m - tsw)
                    dtb = 2.0 * (tsw - b) + (lat_m - tsw)
                    miss_f.append(0.25 * (1.0 + 3.0 * lam_l * math.exp(-dta / cfg.t_coh_comm) * lam_l * math.exp(-dtb / cfg.t_coh_comm)))
            fp_s = []
            for k in range(k_hits):
                ta, tb = edges_s[k]
                tp = pp_s[k]
                dta = 2.0 * (tp - ta) + (tr_s - tp) + id_s + wait_pre
                dtb = 2.0 * (tp - tb) + (tr_s - tp) + id_s + wait_pre
                fp_s.append(0.25 * (1.0 + 3.0 * lam_l * math.exp(-dta / cfg.t_coh_comm) * lam_l * math.exp(-dtb / cfg.t_coh_comm)))
            fp_s.extend(miss_f)
            fj_s = 1.0
            for v in fp_s:
                fj_s *= v
            acc["static_bell"][0].append(float(lat_s))
            acc["static_bell"][1].append(sum(fp_s) / r)
            acc["static_bell"][2].append(fj_s * _depol_data_survival(float(lat_s), total_data_q, cfg.t_coh_data))

            # 3. GHZ(6, 4) Buffer: 2 copies ready -> 1-slot for r<=2, fallback for r=3
            q_g = offline_prep_times()
            c1 = [q_g[2 * p] for p in range(n)]
            c2 = [q_g[2 * p + 1] for p in range(n)]
            tr1, tr2 = max(c1), max(c2)
            tr_g = max(tr1, tr2)
            st_g, id_g = _resolve_wait_and_stall(float(tr_g), cfg, lead_times["ghz_buffer"])
            if r <= 2:
                lat_g = st_g + cfg.classical_latency
                wait_after = 0.0
                fp_g = []
                for idx_p, (ct, trc) in enumerate(((c1, tr1), (c2, tr2))[:r]):
                    ql = buf_ql(ct, trc, max(0.0, tr_g - trc) + id_g + cfg.classical_latency)
                    prod_all = 1.0
                    for v in ql:
                        prod_all *= v
                    u, v = rd[idx_p]
                    gx, gz, gxz = ghz_g_by_pair[(min(u, v), max(u, v))]
                    fp_g.append(0.25 * (1.0 + ql[0] * ql[1] * (lam_g**gz if cfg.eps_2q_hub > 0 else 1.0)
                                        + prod_all * ((lam_g**gx + lam_g**gxz) if cfg.eps_2q_hub > 0 else 2.0)))
            else:
                t3a, t3b = _geom(rng, cfg.p_gen), _geom(rng, cfg.p_gen)
                tsw3 = max(t3a, t3b)
                lat_fb = tsw3 + cfg.classical_latency
                lat_g = st_g + lat_fb
                wait_after = max(0.0, lat_fb - cfg.classical_latency)
                fp_g = []
                for idx_p, (ct, trc) in enumerate(((c1, tr1), (c2, tr2))):
                    ql = buf_ql(ct, trc, max(0.0, tr_g - trc) + id_g + cfg.classical_latency)
                    sd = math.exp(-wait_after / cfg.t_coh_comm)
                    ql[0] *= sd
                    ql[1] *= sd
                    prod_all = 1.0
                    for v in ql:
                        prod_all *= v
                    u, v = rd[idx_p]
                    gx, gz, gxz = ghz_g_by_pair[(min(u, v), max(u, v))]
                    fp_g.append(0.25 * (1.0 + ql[0] * ql[1] * (lam_g**gz if cfg.eps_2q_hub > 0 else 1.0)
                                        + prod_all * ((lam_g**gx + lam_g**gxz) if cfg.eps_2q_hub > 0 else 2.0)))
                dt3a = 2.0 * (tsw3 - t3a) + (lat_fb - tsw3)
                dt3b = 2.0 * (tsw3 - t3b) + (lat_fb - tsw3)
                fp_g.append(0.25 * (1.0 + 3.0 * lam_l * math.exp(-dt3a / cfg.t_coh_comm) * lam_l * math.exp(-dt3b / cfg.t_coh_comm)))
            fj_g = 1.0
            for v in fp_g:
                fj_g *= v
            acc["ghz_buffer"][0].append(float(lat_g))
            acc["ghz_buffer"][1].append(sum(fp_g) / r)
            acc["ghz_buffer"][2].append(fj_g * _depol_data_survival(float(lat_g), total_data_q, cfg.t_coh_data))

            # 4. Ring C_6^2 Buffer
            q_c = offline_prep_times()
            tr_c = max(q_c)
            st_c, id_c = _resolve_wait_and_stall(float(tr_c), cfg, lead_times["ring_c6"])
            lat_c = st_c + cfg.classical_latency
            ql_c = buf_ql(q_c, tr_c, id_c + float(cfg.classical_latency))
            if r == 3:
                pidx = pm_to_idx[rd]
                fp_c = [
                    _exact_fid_with_gate_counts(tr, ql_c, gc if cfg.eps_2q_hub > 0 else None, lam_g)
                    for tr, gc in zip(ring_triples[pidx], ring_gcounts[pidx])
                ]
                fj_c = _exact_joint_fid_g6(ring_g6[pidx][0], ring_g6[pidx][1], ql_c, lam_g if cfg.eps_2q_hub > 0 else 1.0)
            else:
                # Independent single-copy C_6 extraction for r<=2
                fp_c = []
                for idx_p, (u, v) in enumerate(rd):
                    d = min((u - v) % 6, (v - u) % 6)
                    ws = ring_single_dist_weights[d]
                    gcs = ring_single_gcounts[d]
                    # Average qubit lambda on copy idx_p
                    copy_ql = [ql_c[2 * p + idx_p] for p in range(6)]
                    lam_bar = sum(copy_ql) / 6.0
                    tot = 1.0 + sum((lam_bar ** w) * (lam_g ** gc if cfg.eps_2q_hub > 0 else 1.0) for w, gc in zip(ws, gcs))
                    fp_c.append(0.25 * tot)
                fj_c = 1.0
                for v in fp_c:
                    fj_c *= v
            acc["ring_c6"][0].append(float(lat_c))
            acc["ring_c6"][1].append(sum(fp_c) / r)
            acc["ring_c6"][2].append(fj_c * _depol_data_survival(float(lat_c), total_data_q, cfg.t_coh_data))

            # 5. AME(6, 4) Buffer
            q_a = offline_prep_times()
            tr_a = max(q_a)
            st_a, id_a = _resolve_wait_and_stall(float(tr_a), cfg, lead_times["ame_buffer"])
            lat_a = st_a + cfg.classical_latency
            ql_a = buf_ql(q_a, tr_a, id_a + float(cfg.classical_latency))
            supps_a, gcnts_a, trs_a, gcs_a = get_ame_sub(rd)
            fp_a = [
                _exact_fid_with_gate_counts(tr, ql_a, gc if cfg.eps_2q_hub > 0 else None, lam_g)
                for tr, gc in zip(trs_a, gcs_a)
            ]
            # Exact 2^(2r)-term joint fidelity
            tot_j = 0.0
            for supp, gc in zip(supps_a, gcnts_a):
                prod = 1.0
                s = supp
                q = 0
                while s:
                    if s & 1:
                        prod *= ql_a[q]
                    s >>= 1
                    q += 1
                if cfg.eps_2q_hub > 0 and gc:
                    prod *= lam_g ** gc
                tot_j += prod
            fj_a = tot_j / len(supps_a)
            acc["ame_buffer"][0].append(float(lat_a))
            acc["ame_buffer"][1].append(sum(fp_a) / r)
            acc["ame_buffer"][2].append(fj_a * _depol_data_survival(float(lat_a), total_data_q, cfg.t_coh_data))

    labels = {
        "reactive_star": "Reactive 2-Hop Star",
        "static_bell": "Static Bell Mesh (m=2)",
        "ghz_buffer": "GHZ(6,4) + Fallback",
        "ring_c6": "Ring C_6^2 Buffer",
        "ame_buffer": "AME(6,4) Hexacode",
    }
    out: Dict[str, PolicyMetrics] = {}
    for k, (lats, fbs, fes) in acc.items():
        k_n = len(fes)
        avg_ef = sum(fes) / k_n
        var_ef = sum((x - avg_ef) ** 2 for x in fes) / max(1, k_n - 1)
        out[k] = PolicyMetrics(
            labels[k],
            sum(lats) / k_n,
            sum(fbs) / k_n,
            sum(_depol_data_survival(lt, total_data_q, cfg.t_coh_data) for lt in lats) / k_n,
            avg_ef,
            math.sqrt(var_ef / k_n),
            lead_times.get(k),
        )
    return out
