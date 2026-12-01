"""Comprehensive test suite for ame_dqc (works with both unittest and pytest)."""

import unittest

from ame_dqc import (
    HardwareConfig,
    ame52_c5,
    ame62_wheel,
    analyze_extracted_matching,
    analyze_two_setting_verification,
    build_heralded_plan,
    double_state,
    evaluate_6qpu_universality,
    exact_fidelity_homogeneous,
    exact_heralded_fidelity_homogeneous,
    generate_matchings,
    ghz_state,
    hexacode_ame64,
    iid_test_copies_needed,
    optimize_matching_witness,
    reed_solomon_ame,
    ring_baseline,
    simulate_star_buffer_policies,
    solve_matching_alternating,
    solve_matching_trace_orthogonality,
    topology_prep_lower_bounds,
    uniformity_k,
    verify_ame,
    verify_matching_schedule,
)
from ame_dqc.adapters.hdh_adapter import (
    evaluate_hdh_partition_with_ame,
    extract_hdh_communication_layers,
    pack_layer_into_matchings,
)
from ame_dqc.adapters.qnetbench_adapter import AMEBufferRoutingApp, compile_leaf_instructions


class TestAMEConstruction(unittest.TestCase):
    def test_qubit_and_mds_css_ame_states(self):
        self.assertTrue(verify_ame(ame52_c5(), 5, 1))
        self.assertTrue(verify_ame(ame62_wheel(), 6, 1))
        self.assertTrue(verify_ame(reed_solomon_ame(4, 2).state, 4, 2))
        self.assertTrue(verify_ame(hexacode_ame64().state, 6, 2))
        self.assertTrue(verify_ame(double_state(ame62_wheel(), 6, 2), 6, 2))
        self.assertTrue(verify_ame(reed_solomon_ame(8, 3).state, 8, 3))
        self.assertTrue(verify_ame(reed_solomon_ame(10, 4).state, 10, 4))

    def test_baselines_not_ame(self):
        self.assertFalse(verify_ame(ghz_state(6, 2), 6, 2))
        self.assertEqual(uniformity_k(ghz_state(6, 1), 6, 1), 1)
        self.assertEqual(uniformity_k(ring_baseline(6, 1), 6, 1), 2)
        self.assertEqual(uniformity_k(ame62_wheel(), 6, 1), 3)


class TestTraceOrthogonalityRouter(unittest.TestCase):
    def test_hexacode_all_15_matchings_and_optimal_weights(self):
        bundle = hexacode_ame64()
        all_15 = generate_matchings(6, 3)
        self.assertEqual(len(all_15), 15)
        n_opt_446 = 0
        for matching in all_15:
            sched = optimize_matching_witness(bundle, matching, include_global_rescaling=True)
            self.assertIsNotNone(sched)
            assert sched is not None
            self.assertTrue(verify_matching_schedule(bundle, sched))
            # Verify analytical lifted weights match exact GF(2) Pauli-frame solver
            analysis = analyze_extracted_matching(bundle.state, 6, 2, sched.measured_paulis, matching)
            self.assertEqual(tuple(a.weights for a in analysis), sched.lifted_weights)
            if sched.lifted_weights == ((4, 4, 6), (4, 4, 6), (4, 4, 6)):
                n_opt_446 += 1
        self.assertEqual(n_opt_446, 10)

    def test_ame88_all_105_matchings(self):
        bundle = reed_solomon_ame(8, 3)
        all_105 = generate_matchings(8, 4)
        self.assertEqual(len(all_105), 105)
        for idx, matching in enumerate(all_105):
            sched = solve_matching_trace_orthogonality(bundle, matching)
            self.assertIsNotNone(sched)
            assert sched is not None
            if idx < 10:
                self.assertTrue(verify_matching_schedule(bundle, sched))

    def test_ame12_16_48qubit_exceeds_ghz_ceiling(self):
        bundle = reed_solomon_ame(12, 4)
        # Verify alternating bilinear decoder reliably solves 48-qubit AME(12, 16) (r=6 > m=4)!
        matching = ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11))
        sched = solve_matching_alternating(bundle, matching, max_restarts=120, seed=0)
        self.assertIsNotNone(sched)
        assert sched is not None
        self.assertTrue(verify_matching_schedule(bundle, sched))


class TestHeraldingHypergraphAndVerification(unittest.TestCase):
    def test_heralded_non_peak_error_detection_beats_ghz(self):
        hex64 = hexacode_ame64()
        # r=2 on AME(6,4): 1 unused pair -> 1 free detection check -> beats GHZ(6,4) fidelity (0.9547)!
        plan_r2 = build_heralded_plan(hex64, ((0, 1), (2, 3)), target_f_link=0.95)
        self.assertEqual(len(plan_r2.detection_checks), 1)
        s_x, s_z = plan_r2.logical_pairs[0]
        f_uncond, f_ps, p_acc = exact_heralded_fidelity_homogeneous(s_x, s_z, plan_r2.detection_checks, 0.99)
        self.assertGreater(f_ps, f_uncond)
        self.assertGreater(f_ps, 0.958)
        self.assertGreater(p_acc, 0.95)

        # r=1 on AME(6,4): 2 unused pairs -> 2 free detection checks -> even higher post-selected fidelity!
        plan_r1 = build_heralded_plan(hex64, ((0, 1),), target_f_link=0.95)
        self.assertEqual(len(plan_r1.detection_checks), 2)
        s_x1, s_z1 = plan_r1.logical_pairs[0]
        f_u1, f_ps1, _ = exact_heralded_fidelity_homogeneous(s_x1, s_z1, plan_r1.detection_checks, 0.99)
        self.assertGreater(f_ps1, f_ps)
        self.assertGreater(f_ps1, f_u1)

    def test_hexacode_41_of_41_universal_hypergraph_routing(self):
        hex_summary = evaluate_6qpu_universality(hexacode_ame64().state)
        self.assertEqual(hex_summary["(6)"], (1, 1))
        self.assertEqual(hex_summary["(4,2)"], (15, 15))
        self.assertEqual(hex_summary["(3,3)"], (10, 10))
        self.assertEqual(hex_summary["(2,2,2)"], (15, 15))

        ghz_summary = evaluate_6qpu_universality(ghz_state(6, 2))
        self.assertEqual(ghz_summary["(2,2,2)"], (0, 15))

    def test_two_setting_untrusted_hub_verification(self):
        rep = analyze_two_setting_verification(hexacode_ame64().state)
        self.assertEqual(rep.n_measurement_settings, 2)
        self.assertEqual(rep.min_detection_prob, 0.5)
        self.assertEqual(rep.count_prob_half + rep.count_prob_one, (1 << 12) - 1)
        self.assertEqual(iid_test_copies_needed(0.05, 0.01), 182)


class TestNoiseAndBounds(unittest.TestCase):
    def test_hexacode_ties_ghz_fidelity_at_099(self):
        f_ame = exact_fidelity_homogeneous((4, 4, 6), 0.99)
        f_ghz = exact_fidelity_homogeneous((2, 6, 6), 0.99)
        self.assertAlmostEqual(f_ame, f_ghz, delta=0.001)

    def test_topology_bounds(self):
        b6 = topology_prep_lower_bounds(6, 2)
        self.assertEqual(b6["star_ame"], 10)
        self.assertEqual(b6["star_ghz"], 10)
        self.assertEqual(b6["line_ame_lb"], 18)
        self.assertEqual(b6["ring_ame_lb"], 18)


class TestAdaptersAndSimulator(unittest.TestCase):
    def test_hdh_duck_typed_adapter(self):
        class DummyHDH:
            def __init__(self):
                self.hyperedges = [
                    frozenset(["q0_t0", "q1_t0"]),
                    frozenset(["q2_t0", "q3_t0"]),
                    frozenset(["q4_t0", "q5_t0"]),
                ]
                self.hyperedge_types = {e: "q" for e in self.hyperedges}
                self.time_map = {f"q{i}_t0": 0 for i in range(6)}

        hdh = DummyHDH()
        partitions = [{f"q{i}_t0"} for i in range(6)]
        layers = extract_hdh_communication_layers(hdh, partitions)
        self.assertEqual(len(layers[0]), 3)
        self.assertEqual(len(pack_layer_into_matchings(layers[0])), 1)
        rep = evaluate_hdh_partition_with_ame(layers, n_qpus=6)
        self.assertEqual(rep.ame_buffers_needed, 1)
        self.assertEqual(rep.ghz_buffers_needed, 2)
        self.assertEqual(rep.ame_star_ebits, 10)
        self.assertEqual(rep.ghz_star_ebits, 20)

    def test_qnetbench_app_compilation(self):
        app = AMEBufferRoutingApp(n_qpus=6, rounds=4, seed=0)
        self.assertEqual(app.roles(), ["hub", "qpu0", "qpu1", "qpu2", "qpu3", "qpu4", "qpu5"])
        sched = app.get_schedule(((0, 1), (2, 3), (4, 5)))
        instrs = compile_leaf_instructions(sched, 6, 2)
        self.assertEqual(len(instrs), 6)

    def test_simulator_runs(self):
        for proto in ("A", "B"):
            cfg = HardwareConfig(
                p_gen=0.05, t_coh_comm=3000, t_coh_data=3000, f_link=0.99,
                q_data_per_qpu=6, prep_protocol=proto, scheduling_mode="causal",
            )
            res = simulate_star_buffer_policies(cfg, n_rounds=200, seed=1)
            self.assertGreaterEqual(res["ame_buffer"].avg_online_latency_slots, 1.0)
            self.assertLess(
                res["ame_buffer"].avg_online_latency_slots,
                res["reactive_star"].avg_online_latency_slots,
            )
            self.assertIn("ring_c6", res)
            self.assertGreater(
                res["ame_buffer"].avg_effective_round_fidelity,
                res["reactive_star"].avg_effective_round_fidelity,
            )
        cfg_cl = HardwareConfig(
            p_gen=0.05, t_coh_comm=3000, t_coh_data=3000, f_link=0.99,
            q_data_per_qpu=6, prep_protocol="A", scheduling_mode="clairvoyant",
        )
        res_cl = simulate_star_buffer_policies(cfg_cl, n_rounds=100, seed=1)
        self.assertEqual(res_cl["ame_buffer"].avg_online_latency_slots, 1.0)

    def test_ghz_distillation_and_hub_gate_noise(self):
        from ame_dqc.noise import css_encoding_cnots, exact_bell_fidelity_with_hub_noise, exact_ghz_distilled_fidelity
        from ame_dqc.noise import analyze_extracted_matching
        f_dist, p_acc = exact_ghz_distilled_fidelity(6, 0.99)
        self.assertAlmostEqual(f_dist, 0.9847, places=3)
        self.assertAlmostEqual(p_acc, 0.9256, places=3)

        b6 = hexacode_ame64()
        cnots = css_encoding_cnots(b6.state)
        self.assertEqual(len(cnots), 24)
        pm = ((0, 1), (2, 3), (4, 5))
        sched = optimize_matching_witness(b6, pm, include_global_rescaling=True)
        assert sched is not None
        an = analyze_extracted_matching(b6.state, 6, 2, sched.measured_paulis, pm)
        f0 = exact_bell_fidelity_with_hub_noise(an[0].lifted_triple, cnots, 0.99, 0.0)
        f1 = exact_bell_fidelity_with_hub_noise(an[0].lifted_triple, cnots, 0.99, 1e-3)
        self.assertAlmostEqual(f0, 0.9545, places=4)
        self.assertLess(f1, f0)


if __name__ == "__main__":
    unittest.main()
