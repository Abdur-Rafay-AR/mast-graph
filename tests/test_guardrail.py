"""Unit tests for the live MAST-Graph runtime guardrail and AG2 hooks."""

from __future__ import annotations

import traceback
import unittest
from unittest import mock

import requests

from mast_graph.guardrail import (
    DEFAULT_ROLES,
    MastGraphRuntimeGuardrail,
    PROMPT_DYADIC_LOOP,
    PROMPT_UNIDIRECTIONAL,
    PROMPT_VERIFIER_SINK,
    build_ag2_speaker_selector,
    build_ag2_termination_checker,
    messages_to_events,
)
from scripts.run_live_guardrail_eval import (
    SECTION6_EVIDENCE_SCOPES,
    _call_gemini_rest,
    classify_run_scope,
    extract_latest_python_code,
    format_markdown_table,
    grade_humaneval,
    load_tasks,
    parse_args,
    sanitize_extracted_python_code,
    summarize_results,
)


class _MockAgent:
    def __init__(self, name: str) -> None:
        self.name = name


class _MockGroupChat:
    def __init__(self, agents, messages) -> None:
        self.agents = agents
        self.messages = messages


class TestRuntimeGuardrail(unittest.TestCase):
    """Verify online structural triggers, AG2 hooks, and turn gating without pandas."""

    def test_skips_triggers_before_turn_4(self) -> None:
        gr = MastGraphRuntimeGuardrail(declared_roles=DEFAULT_ROLES)
        msgs = [
            {"name": "Coder", "content": "msg 1", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "msg 2", "recipient": "Coder"},
            {"name": "Coder", "content": "msg 3", "recipient": "Tool_Executor"},
        ]
        dec = gr.evaluate_turn(msgs, turn_index=3, termination_requested=False)
        self.assertFalse(dec.triggered)
        self.assertEqual(gr.stats.checks, 1)
        self.assertGreaterEqual(dec.cpu_latency_ms, 0.0)

    def test_trigger_1_dyadic_loop_lock_routes_to_third_agent(self) -> None:
        gr = MastGraphRuntimeGuardrail(declared_roles=DEFAULT_ROLES)
        # 5 back-and-forth turns strictly between Coder and Tool_Executor -> R_dyad = 1.0 > 0.70
        msgs = [
            {"name": "Coder", "content": "try 1", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "err 1", "recipient": "Coder"},
            {"name": "Coder", "content": "try 2", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "err 2", "recipient": "Coder"},
            {"name": "Coder", "content": "try 3", "recipient": "Tool_Executor"},
        ]
        dec = gr.evaluate_turn(msgs, turn_index=5, termination_requested=False)
        self.assertTrue(dec.triggered)
        self.assertEqual(dec.trigger_type, "dyadic_loop")
        self.assertGreater(dec.metrics["R_dyad"], 0.70)
        self.assertIn(dec.next_speaker, ("Planner", "Reviewer"))
        self.assertEqual(dec.injected_prompt, PROMPT_DYADIC_LOOP)

    def test_trigger_2_unidirectional_flow_injects_reverse_clarification(self) -> None:
        gr = MastGraphRuntimeGuardrail(declared_roles=DEFAULT_ROLES)
        # Sparse one-way pipeline across distinct pairs -> rho_adj < -0.25, R_dyad <= 0.70
        msgs = [
            {"name": "Planner", "content": "step 1", "recipient": "Coder"},
            {"name": "Coder", "content": "step 2", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "step 3", "recipient": "Reviewer"},
            {"name": "Planner", "content": "step 4", "recipient": "Reviewer"},
        ]
        dec = gr.evaluate_turn(msgs, turn_index=4, termination_requested=False)
        self.assertTrue(dec.triggered)
        self.assertEqual(dec.trigger_type, "unidirectional_flow")
        self.assertLess(dec.metrics["rho_adj"], -0.25)
        self.assertIn(PROMPT_UNIDIRECTIONAL, dec.injected_prompt)

    def test_trigger_3_blocks_premature_termination_and_routes_to_reviewer(self) -> None:
        # Include all roles across late turns so Reviewer sink is diluted below 0.15
        roles = ("Planner", "Coder", "Reviewer", "Tester", "Arch", "Tool_Executor")
        gr = MastGraphRuntimeGuardrail(declared_roles=roles, verifier_role="Reviewer")
        msgs = [
            {"name": "Planner", "content": "design", "recipient": "Arch"},
            {"name": "Arch", "content": "spec", "recipient": "Coder"},
            {"name": "Coder", "content": "try 1", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "ok", "recipient": "Tester"},
            {"name": "Tester", "content": "note", "recipient": "Coder"},
            {"name": "Coder", "content": "Done! TERMINATE", "recipient": "Planner"},
        ]
        self.assertTrue(gr.should_block_termination(msgs))
        dec = gr.evaluate_turn(msgs, turn_index=6, termination_requested=True)
        self.assertTrue(dec.triggered)
        self.assertEqual(dec.trigger_type, "missing_verifier_sink")
        self.assertTrue(dec.block_termination)
        self.assertEqual(dec.next_speaker, "Reviewer")
        self.assertEqual(dec.injected_prompt, PROMPT_VERIFIER_SINK)

        # Once Reviewer completes a verification turn and approves TERMINATE, allow exit
        msgs_after = msgs + [{"name": "Reviewer", "content": "Verified tests. TERMINATE", "recipient": "Planner"}]
        self.assertFalse(gr.should_block_termination(msgs_after))
        dec_after = gr.evaluate_turn(msgs_after, turn_index=7, termination_requested=True)
        self.assertFalse(dec_after.block_termination)

    def test_ag2_selector_and_termination_callbacks(self) -> None:
        roles = ("Planner", "Coder", "Reviewer", "Arch", "Tool_Executor")
        gr = MastGraphRuntimeGuardrail(declared_roles=roles)
        agents = [_MockAgent(r) for r in roles]
        gc = _MockGroupChat(
            agents=agents,
            messages=[
                {"name": "Planner", "content": "assign"},
                {"name": "Arch", "content": "spec"},
                {"name": "Coder", "content": "run"},
                {"name": "Tool_Executor", "content": "ok"},
                {"name": "Coder", "content": "All good. TERMINATE"},
            ],
        )
        ref = {"groupchat": gc}
        term_fn = build_ag2_termination_checker(gr, ref)
        selector = build_ag2_speaker_selector(gr, default_order=roles)

        # is_termination_msg must return False so GroupChatManager delegates to select_speaker
        self.assertFalse(term_fn(gc.messages[-1]))
        chosen = selector(agents[1], gc)
        self.assertEqual(chosen.name, "Reviewer")
        self.assertNotIn("TERMINATE", gc.messages[-1]["content"].replace("[TERMINATION_BLOCKED_BY_GUARDRAIL]", ""))
        self.assertIn("MAST-Graph Guardrail", gc.messages[-1]["content"])

    def test_verified_terminate_not_overridden_by_loosened_dyadic_loop(self) -> None:
        """Repro of HumanEval/105 cascade: Reviewer TERMINATE must not be overridden."""
        gr = MastGraphRuntimeGuardrail(
            declared_roles=DEFAULT_ROLES, min_turn=2, r_dyad_threshold=0.30, cooldown_turns=3
        )
        msgs = [
            {"name": "Planner", "content": "Solve HumanEval/105", "recipient": "Coder"},
            {"name": "Coder", "content": "def f(): pass", "recipient": "Reviewer"},
            {"name": "Reviewer", "content": "Looks good! TERMINATE", "recipient": "Planner"},
        ]
        dec = gr.evaluate_turn(msgs, turn_index=3, termination_requested=True)
        self.assertFalse(dec.triggered)
        self.assertFalse(dec.block_termination)

    def test_dyadic_loop_cooldown_prevents_consecutive_refires(self) -> None:
        """After redirecting once at t=5, dyadic_loop must respect cooldown_turns=3."""
        gr = MastGraphRuntimeGuardrail(
            declared_roles=DEFAULT_ROLES, min_turn=4, r_dyad_threshold=0.70, cooldown_turns=3
        )
        msgs = [
            {"name": "Coder", "content": "1", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "2", "recipient": "Coder"},
            {"name": "Coder", "content": "3", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "4", "recipient": "Coder"},
            {"name": "Coder", "content": "5", "recipient": "Tool_Executor"},
        ]
        d5 = gr.evaluate_turn(msgs, turn_index=5, termination_requested=False)
        self.assertTrue(d5.triggered)
        self.assertEqual(d5.trigger_type, "dyadic_loop")

        # Turn 6 (Planner speaks) & Turn 7 (Coder fixes) must NOT immediately re-fire dyadic_loop
        msgs6 = msgs + [{"name": "Planner", "content": "Redirecting", "recipient": "Coder"}]
        d6 = gr.evaluate_turn(msgs6, turn_index=6, termination_requested=False)
        self.assertFalse(d6.triggered)

        msgs7 = msgs6 + [{"name": "Coder", "content": "Revised code", "recipient": "Tool_Executor"}]
        d7 = gr.evaluate_turn(msgs7, turn_index=7, termination_requested=False)
        self.assertFalse(d7.triggered)

        # Even at turn 8, if recent turns broke out of the loop (Planner -> Coder -> Tool -> Reviewer),
        # it should NOT re-fire just because turns 1..5 were dyadic.
        msgs8_fixed = msgs7 + [{"name": "Tool_Executor", "content": "ok", "recipient": "Reviewer"}]
        d8_fixed = gr.evaluate_turn(msgs8_fixed, turn_index=8, termination_requested=False)
        self.assertFalse(d8_fixed.triggered)

        # However, if agents genuinely relapse into dyadic looping after the intervention, it re-fires.
        msgs8_relapse = msgs + [
            {"name": "Coder", "content": "r1", "recipient": "Tool_Executor"},
            {"name": "Tool_Executor", "content": "r2", "recipient": "Coder"},
            {"name": "Coder", "content": "r3", "recipient": "Tool_Executor"},
        ]
        d8_relapse = gr.evaluate_turn(msgs8_relapse, turn_index=8, termination_requested=False)
        self.assertTrue(d8_relapse.triggered)
        self.assertEqual(d8_relapse.trigger_type, "dyadic_loop")

    def test_injected_guardrail_note_does_not_alter_parsed_edges(self) -> None:
        """Guardrail notes appended in AG2 messages must not hijack addressee regex."""
        base_msgs = [
            {"name": "Planner", "content": "Do task"},
            {"name": "Coder", "content": "Draft"},
            {"name": "Reviewer", "content": "Looks okay"},
        ]
        annotated_msgs = [
            {"name": "Planner", "content": "Do task"},
            {
                "name": "Coder",
                "content": "Draft\n\n[MAST-Graph Guardrail (unidirectional_flow)]: [To Planner] Verify constraints",
            },
            {"name": "Reviewer", "content": "Looks okay"},
        ]
        self.assertEqual(
            messages_to_events(base_msgs, DEFAULT_ROLES),
            messages_to_events(annotated_msgs, DEFAULT_ROLES),
        )


class TestCodeExtraction(unittest.TestCase):
    """Regression tests for extracting runnable Python code from agent messages."""

    def test_strips_terminate_and_trailing_text_inside_fence(self) -> None:
        msgs = [
            {
                "name": "Coder",
                "content": (
                    "Here is the verified fix:\n"
                    "```python\n"
                    "def add_two(x, y):\n"
                    "    return x + y\n\n"
                    "TERMINATE\n"
                    "All unit tests passed with zero issues.\n"
                    "```"
                ),
            }
        ]
        extracted = extract_latest_python_code(msgs, entry_point="add_two")
        self.assertNotIn("TERMINATE", extracted)
        self.assertNotIn("All unit tests passed", extracted)
        task = {
            "task_id": "Test/0",
            "entry_point": "add_two",
            "prompt": "def add_two(x, y):\n",
            "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        }
        passed, detail = grade_humaneval(task, extracted)
        self.assertTrue(passed, detail)

    def test_strips_trailing_non_code_prose_without_terminate_keyword(self) -> None:
        code = sanitize_extracted_python_code(
            "def sq(n):\n    return n * n\nNote: This handles negative integers as well."
        )
        self.assertEqual(code, "def sq(n):\n    return n * n")

    def test_preserves_valid_terminate_string_literal_inside_code(self) -> None:
        msgs = [
            {
                "name": "Coder",
                "content": (
                    "```python\n"
                    "def status_word():\n"
                    '    return "TERMINATE"\n\n'
                    "[TERMINATION_BLOCKED_BY_GUARDRAIL]\n"
                    "```"
                ),
            }
        ]
        extracted = extract_latest_python_code(msgs, entry_point="status_word")
        self.assertIn('return "TERMINATE"', extracted)
        self.assertNotIn("TERMINATION_BLOCKED_BY_GUARDRAIL", extracted)


class TestGeminiRestSecurityAndRetry(unittest.TestCase):
    """Verify API key redaction and exponential backoff on 429/5xx HTTP errors."""

    def test_gemini_rest_never_leaks_api_key_in_url_or_exception(self) -> None:
        fake_secret = "AIzaSyFAKE_SECRET_KEY_DO_NOT_LEAK_98765"
        captured_calls = []

        class _FakeResp:
            def __init__(self, status_code: int, text: str) -> None:
                self.status_code = status_code
                self.text = text

        def _fake_post(url, headers=None, json=None, timeout=None):
            captured_calls.append((url, headers))
            # Even if server echoes a URL/key string inside error body, it must be redacted
            return _FakeResp(503, f"Service Unavailable at https://example.test?key={fake_secret}")

        sleeps = []
        with (
            mock.patch("scripts.run_live_guardrail_eval.requests.post", side_effect=_fake_post),
            mock.patch("scripts.run_live_guardrail_eval.time.sleep", side_effect=sleeps.append),
        ):
            tb_text = ""
            with self.assertRaises(RuntimeError) as ctx:
                try:
                    _call_gemini_rest(
                        model="gemini-2.5-flash",
                        system_prompt="test",
                        messages=[{"name": "Planner", "content": "hi"}],
                        temperature=0.2,
                        api_key=fake_secret,
                    )
                except Exception:
                    tb_text = traceback.format_exc()
                    raise

        # Header auth only; never put key in query URL
        self.assertEqual(len(captured_calls), 5)
        for url, headers in captured_calls:
            self.assertNotIn("key=", url)
            self.assertNotIn(fake_secret, url)
            self.assertEqual(headers.get("x-goog-api-key"), fake_secret)

        # Backoff delays: 2s, 4s, 8s, 16s across 5 attempts
        self.assertEqual(sleeps, [2.0, 4.0, 8.0, 16.0])
        # Secret must NEVER appear in raised exception or formatted traceback
        self.assertNotIn(fake_secret, str(ctx.exception))
        self.assertNotIn(fake_secret, tb_text)

    def test_gemini_rest_retries_503_and_429_then_succeeds(self) -> None:
        fake_secret = "AIzaSyTEMP_KEY_123"
        outcomes = [
            mock.Mock(status_code=503, text="Service Unavailable"),
            mock.Mock(status_code=429, text="Rate limit"),
            mock.Mock(
                status_code=200,
                text="ok",
                json=lambda: {
                    "candidates": [{"content": {"parts": [{"text": "Fixed output"}]}}],
                    "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 12},
                },
            ),
        ]
        sleeps = []
        with (
            mock.patch("scripts.run_live_guardrail_eval.requests.post", side_effect=outcomes),
            mock.patch("scripts.run_live_guardrail_eval.time.sleep", side_effect=sleeps.append),
        ):
            text, pt, ct = _call_gemini_rest(
                model="gemini-2.5-flash",
                system_prompt="test",
                messages=[{"name": "Planner", "content": "hi"}],
                temperature=0.2,
                api_key=fake_secret,
            )
        self.assertEqual(text, "Fixed output")
        self.assertEqual((pt, ct), (50, 12))
        self.assertEqual(sleeps, [2.0, 4.0])


class TestStratifiedSummaryAndScopes(unittest.TestCase):
    """Verify trigger-stratified noise quarantine and explicit evidence scope labels."""

    def test_stratified_summary_separates_noise_floor_and_suppresses_small_n_pct(self) -> None:
        records = [
            # Two dormant (non-triggered) pairs where sampling flipped 1 -> passes=50% vs 100%
            {"task_id": "HE/1", "condition": "baseline", "passed": True, "guardrail_triggered": False, "n_triggers": 0, "turns": 2, "total_tokens": 300, "guardrail_checks": 0, "mean_guardrail_cpu_ms": 0.0},
            {"task_id": "HE/1", "condition": "guardrail", "passed": True, "guardrail_triggered": False, "n_triggers": 0, "turns": 2, "total_tokens": 300, "guardrail_checks": 1, "mean_guardrail_cpu_ms": 1.2},
            {"task_id": "HE/2", "condition": "baseline", "passed": False, "guardrail_triggered": False, "n_triggers": 0, "turns": 2, "total_tokens": 300, "guardrail_checks": 0, "mean_guardrail_cpu_ms": 0.0},
            {"task_id": "HE/2", "condition": "guardrail", "passed": True, "guardrail_triggered": False, "n_triggers": 0, "turns": 2, "total_tokens": 300, "guardrail_checks": 1, "mean_guardrail_cpu_ms": 1.4},
            # One triggered pair (n=1 < 5): must suppress percentage and print count only
            {"task_id": "HE/3", "condition": "baseline", "passed": False, "guardrail_triggered": False, "n_triggers": 0, "turns": 10, "total_tokens": 1200, "guardrail_checks": 0, "mean_guardrail_cpu_ms": 0.0},
            {"task_id": "HE/3", "condition": "guardrail", "passed": True, "guardrail_triggered": True, "n_triggers": 1, "turns": 6, "total_tokens": 800, "guardrail_checks": 5, "mean_guardrail_cpu_ms": 1.6},
        ]
        summary = summarize_results(records)
        nt = summary["stratified"]["non_triggered_pairs"]
        tr = summary["stratified"]["triggered_pairs"]

        self.assertEqual((nt["n"], nt["baseline_passed"], nt["guardrail_passed"]), (2, 1, 2))
        self.assertEqual((nt["baseline_pass_rate_pct"], nt["guardrail_pass_rate_pct"]), (50.0, 100.0))

        self.assertEqual((tr["n"], tr["baseline_passed"], tr["guardrail_passed"]), (1, 0, 1))
        self.assertTrue(tr["small_sample_count_only"])
        self.assertIsNone(tr["baseline_pass_rate_pct"])
        self.assertIsNone(tr["guardrail_pass_rate_pct"])

        table = format_markdown_table(summary, active_scope="evidence_1_live_dormancy_audit")
        self.assertIn("Non-Triggered Subset (Noise Floor, n=2)", table)
        self.assertIn("1/1 (n=1 < 5, count only)", table)
        self.assertIn("evidence_1_live_dormancy_audit", table)

    def test_scope_classifier_and_default_temperature_zero(self) -> None:
        args = parse_args([])
        self.assertEqual(args.temperature, 0.0)
        self.assertEqual(
            classify_run_scope(args.min_turn, args.r_dyad_threshold, args.rho_adj_threshold, args.v_sink_threshold),
            "evidence_1_live_dormancy_audit",
        )
        self.assertEqual(
            classify_run_scope(2, 0.30, -0.25, 0.15),
            "evidence_2_live_stress_test",
        )
        self.assertEqual(len(SECTION6_EVIDENCE_SCOPES), 3)

    def test_exclude_task_ids_yields_non_overlapping_humaneval_slice(self) -> None:
        stress5_ids = {"HumanEval/42", "HumanEval/61", "HumanEval/104", "HumanEval/105", "HumanEval/145"}
        fresh = load_tasks("humaneval", num_tasks=5, seed=99, exclude_task_ids=sorted(stress5_ids))
        self.assertEqual(len(fresh), 5)
        self.assertTrue(all(t["task_id"] not in stress5_ids for t in fresh))

    def test_specific_task_ids_filter_preserves_order(self) -> None:
        selected = load_tasks("humaneval", num_tasks=30, seed=42, task_ids=["123", "124,130", "HumanEval/132", "109"])
        self.assertEqual(
            [t["task_id"] for t in selected],
            ["HumanEval/123", "HumanEval/124", "HumanEval/130", "HumanEval/132", "HumanEval/109"],
        )


if __name__ == "__main__":
    unittest.main()
