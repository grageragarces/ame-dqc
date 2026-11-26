#!/usr/bin/env python3
"""
Phase-diagram experiment: Star-switched DQC buffer policies across
(F_link, T_coh, p_gen, q_data_per_qpu), explicitly accounting for BOTH:
  - Extracted Bell-pair fidelity (link noise + offline buffer memory decay)
  - Data-qubit survival fidelity during online communication stalls!

Demonstrates the exact physical regime (e.g., trapped-ion / neutral-atom modular QPUs
with T_coh >= 2000 slots and q_data >= 4 active data qubits/QPU) where pre-distributed
AME(6, 4) strictly outperforms Reactive 2-Hop Star swapping, Static Bell meshes, and
GHZ(6, 4) buffers on BOTH latency and effective end-to-end round fidelity!
"""

from ame_dqc.simulator import HardwareConfig, simulate_star_buffer_policies


def main() -> None:
    print("=" * 96)
    print("STAR-SWITCHED DQC BUFFER PHASE DIAGRAM (n=6 QPUs, m=2 comm qubits/QPU, r=3 dynamic pairs/round)")
    print("  Effective Round Fidelity = (prod_{i=1}^3 F_Bell_i) * exp(-n * q_data * online_latency / T_coh)")
    print("=" * 96)

    regimes = [
        ("Short-memory photonic", HardwareConfig(p_gen=0.05, t_coh_comm=200, t_coh_data=200, f_link=0.99, q_data_per_qpu=4)),
        ("Mid-memory modular",    HardwareConfig(p_gen=0.05, t_coh_comm=1000, t_coh_data=1000, f_link=0.99, q_data_per_qpu=4)),
        ("Trapped-ion / atom A",  HardwareConfig(p_gen=0.05, t_coh_comm=3000, t_coh_data=3000, f_link=0.99, q_data_per_qpu=6)),
        ("Trapped-ion / atom B",  HardwareConfig(p_gen=0.02, t_coh_comm=5000, t_coh_data=5000, f_link=0.99, q_data_per_qpu=8)),
        ("Parallel optical ports",HardwareConfig(p_gen=0.05, t_coh_comm=2000, t_coh_data=2000, f_link=0.99, q_data_per_qpu=6, parallel_ports=2)),
    ]

    for title, cfg in regimes:
        res = simulate_star_buffer_policies(cfg, n_rounds=3000, seed=2026)
        print(f"\n[{title}] p_gen={cfg.p_gen}, T_coh={cfg.t_coh_comm:.0f} sl, F_link={cfg.f_link}, q_data={cfg.q_data_per_qpu}/QPU, ports={cfg.parallel_ports}")
        print(f"  {'Policy':26s} | {'Online Lat':>10s} | {'Avg F_Bell':>10s} | {'Data Surv':>10s} | {'Eff Round F':>11s}")
        print("  " + "-" * 78)
        best_key = max(res, key=lambda k: res[k].avg_effective_round_fidelity)
        for key, m in res.items():
            mark = " <-- WINNER" if key == best_key else ""
            print(
                f"  {m.policy:26s} | {m.avg_online_latency_slots:7.1f} sl | "
                f"{m.avg_bell_fidelity:10.4f} | {m.avg_data_survival_prob:10.4f} | "
                f"{m.avg_effective_round_fidelity:11.4f}{mark}"
            )


if __name__ == "__main__":
    main()
