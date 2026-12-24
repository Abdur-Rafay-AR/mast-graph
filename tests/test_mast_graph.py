"""Unit tests for the MAST-Graph topological analysis package."""

from __future__ import annotations

import unittest
from typing import Any, Dict, List

import numpy as np

from mast_graph.constants import METRIC_NAMES, MODES_14
from mast_graph.evaluation import evaluate_always_yes_baseline, evaluate_cv_tier
from mast_graph.intervention import evaluate_counterfactual_interventions
from mast_graph.metrics import compute_12_metrics, extract_corpus_features
from mast_graph.parsers import FRAMEWORK_PARSERS, parse_trace_events
from mast_graph.stats_glmm import bh_fdr, fit_random_intercept_glmm, run_rq1_analysis, wilson_ci


def _make_sample_annotation(fail_modes: tuple[str, ...] = ()) -> Dict[str, int]:
    ann = {m: 0 for m in MODES_14}
    for m in fail_modes:
        ann[m] = 1
    return ann


class TestParsers(unittest.TestCase):
    """Validate framework-specific trace parsers and edge guards."""

    def test_empty_and_unknown_inputs(self) -> None:
        for mas in ("ChatDev", "UnknownFramework"):
            ea, eat, decl = parse_trace_events(mas, "")
            self.assertEqual(ea, [])
            self.assertEqual(eat, [])
            self.assertEqual(decl, set())
        self.assertEqual(parse_trace_events("UnknownFramework", "some text"), ([], [], set()))
        self.assertEqual(len(FRAMEWORK_PARSERS), 7)

    def test_chatdev_parser(self) -> None:
        traj = (
            "[2025-01-01 00:00:01] Chief Executive Officer: **[Start Chat]**\n"
            "[2025-01-01 00:00:02] Programmer: **Chief Executive Officer<->Programmer on : Coding, turn 1** "
            "Implementing module now.\n"
            "[2025-01-01 00:00:03] **[Update Codes]**\n"
            "[2025-01-01 00:00:04] **[Test Reports]**\n"
        )
        ea, eat, decl = parse_trace_events("ChatDev", traj)
        self.assertGreaterEqual(len(ea), 2)
        self.assertGreater(len(eat), len(ea))
        self.assertIn("Programmer", decl)
        self.assertTrue(any("Tool_CodeCompiler" in recs for _, recs, _ in eat))
        self.assertTrue(any("Tool_TestExecutor" in recs for _, recs, _ in eat))

    def test_metagpt_parser(self) -> None:
        traj = (
            "--------------------------------------------------------------------------------\n"
            "FROM: Human TO: ALL\n"
            "--------------------------------------------------------------------------------\n"
            "NEW MESSAGES:\n\nSimpleCoder:\n```python\ndef add(a, b): return a + b\n```\nUser:\nAssistant:\n"
            "--------------------------------------------------------------------------------\n"
            "NEW MESSAGES:\n\nSimpleTester:\nassert add(1, 2) == 3\n"
        )
        ea, eat, decl = parse_trace_events("MetaGPT", traj)
        self.assertEqual(ea[0][0], "Human")
        self.assertEqual(len(ea[0][1]), 3)  # Broadcast to 3 declared roles
        self.assertIn("SimpleReviewer", decl)
        self.assertTrue(any(u.startswith("Tool_") or any(v.startswith("Tool_") for v in r) for u, r, _ in eat))

    def test_magentic_parser(self) -> None:
        traj = (
            "---------- MagenticOneOrchestrator ----------\n"
            "- **WebSurfer**: search documentation\n"
            "---------- WebSurfer ----------\n"
            "Visiting https://example.org\n"
            "---------- Coder ----------\n"
            "```python\nprint('ok')\n```\n"
        )
        ea, eat, decl = parse_trace_events("Magentic", traj)
        self.assertGreaterEqual(len(ea), 3)
        self.assertIn("WebSurfer", decl)
        self.assertTrue(any("Tool_WebBrowser" in r for _, r, _ in eat))
        self.assertTrue(any("Tool_CodeTerminal" in r for _, r, _ in eat))

    def test_ag2_dict_and_yaml_parsers(self) -> None:
        dict_traj = (
            "{'content': 'Start task', 'role': 'user', 'name': 'chat_manager'}, "
            "{'content': 'SUGGESTED NEXT SPEAKER: Agent_Verifier\\n```python\\nx=1\\n```', "
            "'role': 'assistant', 'name': 'Agent_Problem_Solver'}, "
            "{'content': 'Looks good execute', 'role': 'user', 'name': 'Agent_Verifier'}"
        )
        ea, eat, _ = parse_trace_events("AG2", dict_traj)
        self.assertEqual(len(ea), 3)
        self.assertTrue(any("Tool_PythonInterpreter" in r for _, r, _ in eat))

        yaml_traj = (
            "- content: solve equation ```python\nprint(1)\n```\n  role: user\n  name: mathproxyagent\n"
            "- content: solved with sympy\n  role: assistant\n  name: assistant\n"
        )
        ea_y, eat_y, decl_y = parse_trace_events("AG2", yaml_traj)
        self.assertEqual(len(ea_y), 2)
        self.assertGreater(len(eat_y), len(ea_y))
        self.assertIn("assistant", decl_y)

    def test_appworld_hyperagent_openmanus_parsers(self) -> None:
        appworld_traj = (
            "Message to Spotify Agent\n"
            "Response from Spotify Agent\n"
            "apis.spotify.search_songs(query='test')\n"
            "Reply from Spotify Agent to Supervisor\n"
        )
        ea_aw, eat_aw, decl_aw = parse_trace_events("AppWorld", appworld_traj)
        self.assertGreaterEqual(len(ea_aw), 2)
        self.assertIn("Spotify", decl_aw)
        self.assertTrue(any("Tool_spotify_search_songs" in r for _, r, _ in eat_aw))

        hyper_traj = (
            "Planner's Response: inspect repo\n"
            "Intern Name: Editor\n"
            "Inner-Editor-Assistant's Response: edit file\n"
            "Inner-Editor-Assistant's Response: Observation: edited ok\n"
            "INFO - Editor->Planner: Done\n"
        )
        ea_hy, eat_hy, decl_hy = parse_trace_events("HyperAgent", hyper_traj)
        self.assertGreaterEqual(len(ea_hy), 3)
        self.assertGreater(len(eat_hy), len(ea_hy))
        self.assertIn("Planner", decl_hy)

        manus_traj = (
            "app.flow.planning:_create_initial_plan - Creating initial plan\n"
            "app.flow.planning:_create_initial_plan - Plan creation result\n"
            "app.agent.base:run - Executing step 1\n"
            "Activating tool: 'python_execute'\n"
            "Tool 'python_execute' completed its mission!\n"
            "Plan status: completed\n"
        )
        ea_om, eat_om, _ = parse_trace_events("OpenManus", manus_traj)
        self.assertEqual(len(ea_om), 6)
        self.assertTrue(any("Tool_python_execute" in r for _, r, _ in eat_om))


class TestMetricsAndNormalization(unittest.TestCase):
    """Validate Eq. (1) broadcast normalization, bounds, and small-graph guards."""

    def test_broadcast_normalization_preserves_simple_D_and_caps_total_w(self) -> None:
        events = [
            ("Orchestrator", ["WorkerA", "WorkerB", "WorkerC", "WorkerD"], 100),
            ("WorkerA", ["Orchestrator"], 50),
        ]
        m_norm = compute_12_metrics(events, normalize_broadcast=True)
        m_naive = compute_12_metrics(events, normalize_broadcast=False)

        self.assertAlmostEqual(m_norm["D"], m_naive["D"], places=10)
        self.assertAlmostEqual(m_norm["total_w"], 2.0, places=10)
        self.assertAlmostEqual(m_naive["total_w"], 5.0, places=10)
        self.assertLess(m_norm["D_weighted"], m_naive["D_weighted"])

    def test_small_and_empty_graph_degeneracy_guards(self) -> None:
        m_empty = compute_12_metrics([])
        self.assertEqual(m_empty["n_nodes"], 2)
        self.assertEqual(m_empty["D"], 0.0)
        self.assertEqual(m_empty["V_sink_late"], 0.0)

        two_node_events = [("A", ["B"], 20), ("B", ["A"], 20), ("A", ["B"], 20)]
        m_two = compute_12_metrics(two_node_events)
        self.assertEqual(m_two["n_nodes"], 2)
        self.assertEqual(m_two["C_btw"], 0.0)
        self.assertEqual(m_two["Q_mod"], 0.0)
        for name in ("C_out", "C_in", "S_star", "A_turn", "R_dyad", "D", "d_short", "I_iso", "V_sink_late"):
            self.assertGreaterEqual(m_two[name], 0.0)
            self.assertLessEqual(m_two[name], 1.0)
        self.assertGreaterEqual(m_two["rho_adj"], -1.0)
        self.assertLessEqual(m_two["rho_adj"], 1.0)

    def test_corpus_extraction_dedup_and_incomplete_skip(self) -> None:
        sample_traj = (
            "[2025-01-01 00:00:01] Programmer: **Chief Executive Officer<->Programmer on : Coding, turn 1** "
            "Implementing a full clean module with more than fifty characters of trace text.\n"
            "[2025-01-01 00:00:02] **[Test Reports]**\n"
        )
        raw_records: List[Dict[str, Any]] = [
            {
                "mas_name": "ChatDev",
                "llm_name": "gpt-4o",
                "benchmark_name": "SRDD",
                "trace": {"trajectory": sample_traj},
                "mast_annotation": _make_sample_annotation(("1.3",)),
            },
            {
                "mas_name": "ChatDev",
                "llm_name": "gpt-4o",
                "benchmark_name": "SRDD",
                "trace": {"trajectory": sample_traj},  # duplicate trace
                "mast_annotation": _make_sample_annotation(()),
            },
            {
                "mas_name": "ChatDev",
                "llm_name": "gpt-4o",
                "benchmark_name": "SRDD",
                "trace": {"trajectory": sample_traj},
                "mast_annotation": {"1.1": None},  # incomplete -> skipped
            },
        ]
        df = extract_corpus_features(raw_records)
        self.assertEqual(len(df), 2)
        self.assertEqual(int(df["is_unique_nonempty"].sum()), 1)
        self.assertEqual(int(df.iloc[0]["any_failure"]), 1)
        self.assertEqual(int(df.iloc[1]["success"]), 1)


class TestStatsAndIntervention(unittest.TestCase):
    """Validate BH-FDR, Wilson intervals, GLMM estimation, and counterfactual edges."""

    def test_bh_fdr_and_wilson_ci(self) -> None:
        self.assertEqual(len(bh_fdr([])), 0)
        pvals = np.array([0.001, 0.04, 0.03, 0.50])
        qvals = bh_fdr(pvals)
        self.assertTrue(np.all((qvals >= 0.0) & (qvals <= 1.0)))
        self.assertTrue(np.all(qvals >= pvals))
        self.assertLessEqual(qvals[0], qvals[2])

        lo30, hi30 = wilson_ci(18, 30)
        lo300, hi300 = wilson_ci(180, 300)
        self.assertLessEqual(lo30, 0.6)
        self.assertLessEqual(0.6, hi30)
        self.assertGreater(hi30 - lo30, hi300 - lo300)
        self.assertEqual(wilson_ci(0, 0), (0.0, 1.0))

    def test_random_intercept_glmm_nakagawa_r2(self) -> None:
        rng = np.random.RandomState(42)
        n = 120
        groups = np.repeat(["FW_A", "FW_B", "FW_C"], n // 3)
        x = rng.randn(n, 3)
        u_true = np.repeat([-0.8, 0.0, 0.9], n // 3)
        logits = 1.4 * x[:, 0] - 0.9 * x[:, 1] + u_true
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = (rng.rand(n) < probs).astype(float)

        res = fit_random_intercept_glmm(x, y, groups, l2_pen=2.0)
        self.assertGreater(res["beta"][0], 0.0)
        self.assertLess(res["beta"][1], 0.0)
        self.assertGreaterEqual(res["R2_m"], 0.0)
        self.assertLessEqual(res["R2_m"], res["R2_c"])
        self.assertLessEqual(res["R2_c"], 1.0)
        self.assertEqual(set(res["u_intercepts"].keys()), {"FW_A", "FW_B", "FW_C"})

    def test_counterfactual_intervention_shifts_reciprocity(self) -> None:
        # Construct unidirectional failing traces (rho_adj < 0) + balanced successful traces
        unidir_traj = "\n".join([f"Message to App{i} Agent" for i in range(1, 5)])
        recip_traj = (
            "Message to Mail Agent\nResponse from Mail Agent\nReply from Mail Agent to Supervisor\n"
            "apis.mail.read()\nMessage to Calendar Agent\nReply from Calendar Agent to Supervisor\n"
        )
        raw_records: List[Dict[str, Any]] = []
        for idx in range(12):
            is_fail = idx < 6
            traj = unidir_traj + f" #{idx}" if is_fail else recip_traj + f" #{idx}"
            raw_records.append(
                {
                    "mas_name": "AppWorld",
                    "llm_name": "gpt-4o",
                    "benchmark_name": "AppWorld",
                    "trace": {"trajectory": traj + (" " * 40)},
                    "mast_annotation": _make_sample_annotation(("2.3",) if is_fail else ()),
                }
            )
        df = extract_corpus_features(raw_records)
        x_m1 = df[[f"{k}_A" for k in METRIC_NAMES]].values
        x_m2 = df[[f"{k}_AT" for k in METRIC_NAMES] + [f"{k}_delta" for k in METRIC_NAMES]].values
        x_m3 = np.hstack([
            np.log1p(df[["L_A", "V_A", "L_AT", "V_AT", "char_len", "word_len"]].values),
            x_m1,
            x_m2,
            df[["E_A_simple", "E_AT_simple"]].values,
        ])
        out = evaluate_counterfactual_interventions(df, raw_records, x_m3)
        self.assertGreater(out["clarify_recip_unidir"]["n"], 0)
        self.assertGreater(
            out["clarify_recip_unidir"]["rho_adj_after"],
            out["clarify_recip_unidir"]["rho_adj_before"],
        )

    def test_rq1_uses_non_overlapping_binary_tests(self) -> None:
        import pandas as pd

        rng = np.random.RandomState(42)
        n = 40
        # Half success, half overlapping multi-category failures
        rows = []
        for i in range(n):
            is_succ = i < 20
            row = {f"{k}_AT": float(rng.normal(0.8 if is_succ else 0.2, 0.1)) for k in METRIC_NAMES}
            row["success"] = 1 if is_succ else 0
            row["any_failure"] = 0 if is_succ else 1
            row["cat_1"] = 0 if is_succ else 1
            row["cat_2"] = 0 if is_succ else (1 if i % 2 == 0 else 0)
            row["cat_3"] = 0 if is_succ else (1 if i % 3 == 0 else 0)
            rows.append(row)
        df = pd.DataFrame(rows)
        res = run_rq1_analysis(df)
        for k in METRIC_NAMES:
            self.assertNotIn("H", res[k])
            self.assertNotIn("q_kw", res[k])
            for field in ("q_fail_vs_succ", "q_c1", "q_c2", "q_c3", "min_q_cat"):
                self.assertIn(field, res[k])
                self.assertLess(res[k][field], 0.05)

    def test_grouped_and_fold_local_text_cv(self) -> None:
        rng = np.random.RandomState(7)
        # 20 unique groups repeated twice -> 40 rows; grouped CV must never leak groups
        n_groups = 20
        x_base = rng.randn(n_groups, 12)
        y_base = (x_base[:, 0] > 0).astype(int)
        x_mat = np.vstack([x_base, x_base])
        y_cats = np.column_stack([1 - y_base, y_base, y_base, y_base])
        y_cats = np.vstack([y_cats, y_cats])
        y_modes = np.zeros((40, 14), dtype=int)
        y_modes[:, 0] = y_cats[:, 1]
        y_strat = y_cats[:, 1]
        groups = np.array([f"g_{i % n_groups}" for i in range(40)])
        texts = [f"trace_{i % n_groups} error failure loop ok" for i in range(40)]

        res_m2 = evaluate_cv_tier(x_mat, y_cats, y_modes, y_strat, "M2", n_splits=5, groups=groups)
        self.assertGreaterEqual(res_m2["cat_f1_mean"], 0.0)
        self.assertLessEqual(res_m2["cat_f1_mean"], 1.0)

        res_b2 = evaluate_cv_tier(x_mat, y_cats, y_modes, y_strat, "B2", n_splits=5, groups=groups, raw_texts=texts)
        self.assertGreaterEqual(res_b2["cat_auc_mean"], 0.0)
        self.assertLessEqual(res_b2["cat_auc_mean"], 1.0)

    def test_always_yes_baseline(self) -> None:
        rng = np.random.RandomState(42)
        n = 50
        y_cats = (rng.rand(n, 4) < 0.6).astype(int)
        y_modes = (rng.rand(n, 14) < 0.3).astype(int)
        y_strat = y_cats[:, 1]
        mas = np.array(["FW_A" if i < 25 else "FW_B" for i in range(n)])
        res = evaluate_always_yes_baseline(y_cats, y_modes, y_strat, mas_names=mas)
        self.assertAlmostEqual(res["cat_auc_mean"], 0.5)
        self.assertAlmostEqual(res["mode14_auc_mean"], 0.5)
        self.assertGreater(res["cat_f1_mean"], 0.0)
        self.assertLessEqual(res["cat_f1_mean"], 1.0)
        self.assertIn("lofog_cat_f1_mean", res)


if __name__ == "__main__":
    unittest.main()
