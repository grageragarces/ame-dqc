"""
Discrete-event Star-switched DQC buffer simulator (previewing SeQUeNCe / NetSquid physics
for qnetbench integration).

Models BOTH:
  - Extracted Bell-pair fidelity (link depolarizing noise + buffer memory decay)
  - Computational data-qubit survival fidelity during online communication stalls!
    (When Reactive swapping stalls for 50-120 slots waiting for links, all q_data active
    data qubits per QPU sit idle and decohere, whereas a pre-distributed AME(n, 2^m) buffer
    resolves in 1 classical slot!)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class HardwareConfig:
    n_qpus: int = 6
    m_comm_qubits: int = 2
    q_data_per_qpu: int = 4          # Active computational data qubits per QPU
    p_gen: float = 0.05              # Elementary link success probability per attempt slot
    t_coh_comm: float = 2000.0       # Communication-qubit memory coherence (in slots)
    t_coh_data: float = 2000.0       # Data-qubit memory coherence (in slots)
    f_link: float = 0.99             # Elementary link Bell-pair fidelity
    classical_latency: int = 1       # Classical signaling round-trip (in slots)
    parallel_ports: int = 1          # Optical ports per QPU (1=sequential, m=parallel)


@dataclass(frozen=True)
class PolicyMetrics:
    policy: str
    avg_online_latency_slots: float
    avg_bell_fidelity: float
    avg_data_survival_prob: float    # exp(-n * q_data * online_latency / t_coh_data)
    avg_effective_round_fidelity: float  # (avg_bell_fidelity^r) * data_survival


def _geom(rng: random.Random, p: float) -> int:
    u = rng.random()
    return int(math.log(1.0 - u) / math.log(1.0 - p)) + 1


def simulate_star_buffer_policies(
    cfg: HardwareConfig,
    n_rounds: int = 3000,
    seed: int = 2026,
    ame_weights: Tuple[int, int, int] = (4, 4, 6),
) -> Dict[str, PolicyMetrics]:
    """
    Compare 4 Star-switched DQC communication policies on dynamic random perfect matchings
    (r = n/2 simultaneous pairs per round) under fixed m communication qubits/QPU:
      1. `reactive_star`: On-demand 2-hop Bell swapping after traffic arrives.
      2. `static_bell`: Pre-allocated fixed matching (hits with prob 1/(n-1)!!, else reactive).
      3. `ghz_buffer`: Pre-distributed GHZ(n, 2^m) (serves m pairs instantly, reactive fallback for remaining r-m).
      4. `ame_buffer`: Pre-distributed MDS CSS AME(n, 2^m) (serves all r pairs in 1 classical slot).
    """
    if cfg.n_qpus != 6 or cfg.m_comm_qubits != 2:
        raise ValueError("Default simulator currently parameterized for n=6, m=2 (Hexacode vs GHZ(6,4))")

    rng = random.Random(seed)
    n, m, r = cfg.n_qpus, cfg.m_comm_qubits, cfg.n_qpus // 2
    lam_l = 1.0 - 4.0 * (1.0 - cfg.f_link) / 3.0
    total_data_q = n * cfg.q_data_per_qpu

    def offline_prep_times() -> list[int]:
        times = []
        for _ in range(n):
            if cfg.parallel_ports >= m:
                times.extend([_geom(rng, cfg.p_gen) for _ in range(m)])
            else:
                t1 = _geom(rng, cfg.p_gen)
                t2 = t1 + _geom(rng, cfg.p_gen)
                times.extend([t1, t2])
        return times

    def summarize(name: str, lats: list[float], f_bells: list[float], f_effs: list[float]) -> PolicyMetrics:
        avg_lat = sum(lats) / len(lats)
        avg_fb = sum(f_bells) / len(f_bells)
        avg_ds = sum(math.exp(-total_data_q * lt / cfg.t_coh_data) for lt in lats) / len(lats)
        avg_ef = sum(f_effs) / len(f_effs)
        return PolicyMetrics(name, avg_lat, avg_fb, avg_ds, avg_ef)

    # 1. Reactive 2-Hop Star Swapping
    lats_r, fb_r, fe_r = [], [], []
    for _ in range(n_rounds):
        ts = [_geom(rng, cfg.p_gen) for _ in range(n)]
        lat = max(ts) + cfg.classical_latency
        f_pairs = []
        for k in range(r):
            dt_a = lat - ts[2 * k]
            dt_b = lat - ts[2 * k + 1]
            lam_eff = (lam_l * math.exp(-dt_a / cfg.t_coh_comm)) * (lam_l * math.exp(-dt_b / cfg.t_coh_comm))
            f_pairs.append(0.25 * (1.0 + 3.0 * lam_eff))
        data_surv = math.exp(-total_data_q * lat / cfg.t_coh_data)
        lats_r.append(float(lat))
        fb_r.append(sum(f_pairs) / r)
        fe_r.append((f_pairs[0] * f_pairs[1] * f_pairs[2]) * data_surv)

    # 2. Static Pre-Allocated Bell Mesh (3 fixed pairs: hits 1/15 matchings, else reactive)
    lats_s, fb_s, fe_s = [], [], []
    for _ in range(n_rounds):
        if rng.randrange(15) == 0:
            ts = [_geom(rng, cfg.p_gen) for _ in range(n)]
            t_ready = max(ts)
            lat = cfg.classical_latency
            f_pairs = []
            for k in range(r):
                dt_a = t_ready - ts[2 * k] + lat
                dt_b = t_ready - ts[2 * k + 1] + lat
                lam_eff = (lam_l * math.exp(-dt_a / cfg.t_coh_comm)) * (lam_l * math.exp(-dt_b / cfg.t_coh_comm))
                f_pairs.append(0.25 * (1.0 + 3.0 * lam_eff))
        else:
            ts = [_geom(rng, cfg.p_gen) for _ in range(n)]
            lat = max(ts) + cfg.classical_latency
            f_pairs = []
            for k in range(r):
                dt_a = lat - ts[2 * k]
                dt_b = lat - ts[2 * k + 1]
                lam_eff = (lam_l * math.exp(-dt_a / cfg.t_coh_comm)) * (lam_l * math.exp(-dt_b / cfg.t_coh_comm))
                f_pairs.append(0.25 * (1.0 + 3.0 * lam_eff))
        data_surv = math.exp(-total_data_q * lat / cfg.t_coh_data)
        lats_s.append(float(lat))
        fb_s.append(sum(f_pairs) / r)
        fe_s.append((f_pairs[0] * f_pairs[1] * f_pairs[2]) * data_surv)

    # 3. Pre-Distributed GHZ(6, 4) Buffer (2 pairs instant + reactive 3rd pair)
    lats_g, fb_g, fe_g = [], [], []
    for _ in range(n_rounds):
        q_times = offline_prep_times()
        t_ready = max(q_times)
        t3a, t3b = _geom(rng, cfg.p_gen), _geom(rng, cfg.p_gen)
        lat = max(t3a, t3b) + cfg.classical_latency
        avg_wait_pre = sum(t_ready - t + lat for t in q_times) / (n * m)
        lam_pre = lam_l * math.exp(-avg_wait_pre / cfg.t_coh_comm)
        f_pre = 0.25 * (1.0 + lam_pre**2 + 2.0 * lam_pre**6)
        lam_3 = (lam_l * math.exp(-(lat - t3a) / cfg.t_coh_comm)) * (lam_l * math.exp(-(lat - t3b) / cfg.t_coh_comm))
        f_3 = 0.25 * (1.0 + 3.0 * lam_3)
        data_surv = math.exp(-total_data_q * lat / cfg.t_coh_data)
        lats_g.append(float(lat))
        fb_g.append((2.0 * f_pre + f_3) / 3.0)
        fe_g.append((f_pre * f_pre * f_3) * data_surv)

    # 4. Pre-Distributed AME(6, 4) Hexacode Buffer (all 3 pairs in 1 classical slot!)
    lats_a, fb_a, fe_a = [], [], []
    w1, w2, w3 = ame_weights
    for _ in range(n_rounds):
        q_times = offline_prep_times()
        t_ready = max(q_times)
        lat = cfg.classical_latency
        avg_wait = sum(t_ready - t + lat for t in q_times) / (n * m)
        lam_q = lam_l * math.exp(-avg_wait / cfg.t_coh_comm)
        # Exact 10/15 vs 5/15 optimal matching weight distribution on Hexacode AME(6,4)
        if rng.randrange(15) < 10:
            f_pair = 0.25 * (1.0 + lam_q**w1 + lam_q**w2 + lam_q**w3)
            f_prod = f_pair**3
            f_avg = f_pair
        else:
            fa = 0.25 * (1.0 + lam_q**4 + lam_q**6 + lam_q**8)
            fb = 0.25 * (1.0 + lam_q**6 + lam_q**6 + lam_q**10)
            f_prod = fa * fa * fb
            f_avg = (2.0 * fa + fb) / 3.0
        data_surv = math.exp(-total_data_q * lat / cfg.t_coh_data)
        lats_a.append(float(lat))
        fb_a.append(f_avg)
        fe_a.append(f_prod * data_surv)

    return {
        "reactive_star": summarize("Reactive 2-Hop Star", lats_r, fb_r, fe_r),
        "static_bell": summarize("Static Pre-Alloc Bell", lats_s, fb_s, fe_s),
        "ghz_buffer": summarize("GHZ(6,4) + Fallback", lats_g, fb_g, fe_g),
        "ame_buffer": summarize("AME(6,4) Hexacode Buffer", lats_a, fb_a, fe_a),
    }
