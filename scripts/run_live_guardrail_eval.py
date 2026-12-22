#!/usr/bin/env python3
"""Live Baseline vs. MAST-Graph Runtime Guardrail evaluation runner.

Runs an identical multi-agent team (``Planner``, ``Coder``, ``Reviewer``,
``Tool_Executor``) under two matched conditions on 20-30 auto-graded tasks:
    - Condition A (baseline): standard turn routing with no guardrail.
    - Condition B (guardrail): intercepts speaker selection after each turn
      ``t >= 4`` via ``mast_graph.guardrail.MastGraphRuntimeGuardrail``.

Supports:
    - Native AG2 (``--engine ag2``) hooking ``GroupChat.select_speaker`` and
      ``is_termination_msg``.
    - Dependency-minimal Gemini/OpenAI-compatible HTTP client (``--engine rest``).
    - Deterministic offline smoke test (``--dry-run``) to validate plumbing
      before spending API tokens.

Example (PowerShell, Gemini API via REST or AG2):
    $env:GEMINI_API_KEY = "YOUR_KEY"
    python scripts/run_live_guardrail_eval.py --engine rest --provider gemini --model gemini-2.5-flash --task humaneval --num-tasks 30 --temperature 0.2 --max-turns 16
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mast_graph.guardrail import (  # noqa: E402
    DEFAULT_ROLES,
    MastGraphRuntimeGuardrail,
    build_ag2_speaker_selector,
    build_ag2_termination_checker,
)

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

ROLE_SYSTEM_PROMPTS: Dict[str, str] = {
    "Planner": (
        "You are Planner in a 4-agent software engineering team (Planner, Coder, "
        "Reviewer, Tool_Executor). Decompose requirements cleanly, monitor progress, "
        "resolve loops if flagged, and concisely specify the next concrete action for Coder or Reviewer."
    ),
    "Coder": (
        "You are Coder. Write clean, complete Python code in a single ```python ... ``` "
        "code block solving the specification. Avoid redundant rewrites without changes. "
        "Only emit TERMINATE after Reviewer confirms tests pass."
    ),
    "Reviewer": (
        "You are Reviewer. Critically verify Coder's implementation against edge cases "
        "and Tool_Executor test outputs. If defects remain, explain them concretely to Coder. "
        "Only output TERMINATE when the solution is complete and verified."
    ),
}


# ---------------------------------------------------------------------------
# Benchmark loading and auto-grading
# ---------------------------------------------------------------------------


HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
GSM8K_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows?dataset=openai%2Fgsm8k&config=main&split=test&offset=0&length=100"
)


def _ensure_humaneval_cache(cache_path: Path) -> List[Dict[str, Any]]:
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(HUMANEVAL_URL, timeout=60)
        resp.raise_for_status()
        decompressed = gzip.decompress(resp.content).decode("utf-8")
        cache_path.write_text(decompressed, encoding="utf-8")
    return [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ensure_gsm8k_cache(cache_path: Path) -> List[Dict[str, Any]]:
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(GSM8K_ROWS_URL, timeout=60)
        resp.raise_for_status()
        rows = [entry["row"] for entry in resp.json().get("rows", [])]
        with open(cache_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        return rows
    return [json.loads(line) for line in cache_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_excluded_ids(exclude_paths: Sequence[Path]) -> set[str]:
    excluded: set[str] = set()
    for p in exclude_paths:
        if p and p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if "task_id" in rec:
                        excluded.add(str(rec["task_id"]))
    return excluded


def _normalize_task_ids(raw_ids: Sequence[str], benchmark: str) -> List[str]:
    prefix = "HumanEval/" if benchmark == "humaneval" else "GSM8K/"
    normalized: List[str] = []
    for item in raw_ids:
        for tok in str(item).split(","):
            tok = tok.strip()
            if not tok:
                continue
            normalized.append(tok if "/" in tok else f"{prefix}{tok}")
    return normalized


def load_tasks(
    benchmark: str,
    num_tasks: int,
    seed: int,
    tasks_file: Optional[Path] = None,
    exclude_task_ids: Optional[Sequence[str]] = None,
    task_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Load auto-graded HumanEval or GSM8K tasks without requiring ``datasets``/``pandas``."""
    excluded = set(exclude_task_ids or ())
    wanted = _normalize_task_ids(task_ids or (), benchmark)
    if tasks_file is not None:
        with open(tasks_file, "r", encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        if excluded:
            records = [r for r in records if str(r.get("task_id", "")) not in excluded]
        if wanted:
            by_id = {str(r["task_id"]): r for r in records}
            missing = [tid for tid in wanted if tid not in by_id]
            if missing:
                raise ValueError(f"Requested task_ids not found in {tasks_file}: {missing}")
            return [by_id[tid] for tid in wanted]
        return records[:num_tasks]

    bench_dir = REPO_ROOT / "data" / "benchmarks"
    if benchmark == "humaneval":
        ds = _ensure_humaneval_cache(bench_dir / "HumanEval.jsonl")
        if excluded:
            ds = [row for row in ds if str(row["task_id"]) not in excluded]
        if wanted:
            by_id = {str(row["task_id"]): row for row in ds}
            missing = [tid for tid in wanted if tid not in by_id]
            if missing:
                raise ValueError(f"Requested HumanEval task_ids not found: {missing}")
            return [
                {
                    "task_id": by_id[tid]["task_id"],
                    "benchmark": "humaneval",
                    "prompt": by_id[tid]["prompt"],
                    "test": by_id[tid]["test"],
                    "entry_point": by_id[tid]["entry_point"],
                }
                for tid in wanted
            ]
        rng_indices = _sample_indices(len(ds), num_tasks, seed)
        return [
            {
                "task_id": ds[i]["task_id"],
                "benchmark": "humaneval",
                "prompt": ds[i]["prompt"],
                "test": ds[i]["test"],
                "entry_point": ds[i]["entry_point"],
            }
            for i in rng_indices
        ]

    if benchmark == "gsm8k":
        raw_ds = _ensure_gsm8k_cache(bench_dir / "gsm8k_test.jsonl")
        indexed = [(f"GSM8K/{i}", row) for i, row in enumerate(raw_ds)]
        if excluded:
            indexed = [(tid, row) for tid, row in indexed if tid not in excluded]
        if wanted:
            by_id = dict(indexed)
            missing = [tid for tid in wanted if tid not in by_id]
            if missing:
                raise ValueError(f"Requested GSM8K task_ids not found: {missing}")
            return [
                {
                    "task_id": tid,
                    "benchmark": "gsm8k",
                    "question": by_id[tid]["question"],
                    "answer": by_id[tid]["answer"],
                }
                for tid in wanted
            ]
        rng_indices = _sample_indices(len(indexed), num_tasks, seed)
        return [
            {
                "task_id": indexed[i][0],
                "benchmark": "gsm8k",
                "question": indexed[i][1]["question"],
                "answer": indexed[i][1]["answer"],
            }
            for i in rng_indices
        ]

    raise ValueError(f"Unsupported benchmark: {benchmark}")


def _sample_indices(total: int, k: int, seed: int) -> List[int]:
    import random

    rng = random.Random(seed)
    idx = list(range(total))
    rng.shuffle(idx)
    return sorted(idx[: min(k, total)])


def _dry_run_tasks(benchmark: str, num_tasks: int) -> List[Dict[str, Any]]:
    """Small deterministic local fixtures used strictly when ``--dry-run`` is passed."""
    tasks: List[Dict[str, Any]] = []
    for idx in range(num_tasks):
        if benchmark == "humaneval":
            tasks.append(
                {
                    "task_id": f"DryRun/HumanEval_{idx}",
                    "benchmark": "humaneval",
                    "prompt": "def add_two(x: int, y: int) -> int:\n    \"\"\"Return x + y.\"\"\"\n",
                    "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
                    "entry_point": "add_two",
                }
            )
        else:
            tasks.append(
                {
                    "task_id": f"DryRun/GSM8K_{idx}",
                    "benchmark": "gsm8k",
                    "question": "If Ana has 3 apples and buys 4 more, how many does she have?",
                    "answer": "She has 3 + 4 = 7 apples.\n#### 7",
                }
            )
    return tasks


_TERMINATE_LINE_RE = re.compile(
    r"^\s*(?:[*_`'\"]*)TERMINATE(?:[*_`'\"]*)\s*[:.!]*\s*(?:#.*)?$",
    flags=re.IGNORECASE,
)
_GUARDRAIL_MARKER_RE = re.compile(
    r"\[(?:TERMINATION_BLOCKED_BY_GUARDRAIL|MAST-Graph\s+Guardrail[^\]]*)\].*",
    flags=re.IGNORECASE,
)


def sanitize_extracted_python_code(code: str) -> str:
    """Strip ``TERMINATE`` sentinels, guardrail annotations, and trailing non-code text."""
    if not code:
        return ""

    cleaned_lines: List[str] = []
    for line in code.splitlines():
        line_no_marker = _GUARDRAIL_MARKER_RE.sub("", line).rstrip()
        if _TERMINATE_LINE_RE.match(line_no_marker):
            # Drop standalone TERMINATE line and any trailing prose after it
            break
        cleaned_lines.append(line_no_marker)

    candidate = "\n".join(cleaned_lines).strip()
    if not candidate:
        return ""

    # If trailing un-commented prose inside an unclosed/noisy fence fails parsing,
    # trim trailing lines one at a time until valid Python AST parses.
    try:
        ast.parse(candidate)
        return candidate
    except SyntaxError:
        lines = candidate.splitlines()
        for end in range(len(lines) - 1, 0, -1):
            # Strip trailing standalone TERMINATE token at end of preceding line if present
            trial_lines = list(lines[:end])
            trial = "\n".join(trial_lines).strip()
            if not trial:
                continue
            try:
                ast.parse(trial)
                return trial
            except SyntaxError:
                continue
    return candidate


def extract_latest_python_code(
    messages: Sequence[Dict[str, Any]],
    entry_point: Optional[str] = None,
) -> str:
    """Extract and sanitize the latest Python code block from conversation history."""
    fallback_code = ""
    for msg in reversed(messages):
        if msg.get("name") == "Tool_Executor":
            continue
        content = str(msg.get("content") or "")
        matches = re.findall(r"```(?:python)?\s*\n(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
        if not matches:
            # Handle truncated fence lacking a closing delimiter
            m_open = re.search(r"```(?:python)?\s*\n(.*)", content, flags=re.DOTALL | re.IGNORECASE)
            if m_open:
                matches = [m_open.group(1)]
        for raw_block in reversed(matches):
            cleaned = sanitize_extracted_python_code(raw_block)
            if not cleaned:
                continue
            if entry_point and re.search(rf"\bdef\s+{re.escape(entry_point)}\b", cleaned):
                return cleaned
            if not fallback_code:
                fallback_code = cleaned
    return fallback_code


def grade_humaneval(task: Dict[str, Any], code: str, timeout_s: int = 10) -> Tuple[bool, str]:
    """Run HumanEval unit tests in an isolated subprocess."""
    if not code.strip():
        return False, "No Python code block extracted"
    entry = task["entry_point"]
    if f"def {entry}" not in code:
        candidate_src = f"{task['prompt']}\n{code}"
    else:
        # Preserve top-level imports (e.g. `from typing import List`) from task prompt
        header_imports = "\n".join(
            ln for ln in task["prompt"].splitlines() if ln.startswith(("import ", "from "))
        )
        candidate_src = f"{header_imports}\n\n{code}" if header_imports else code
    harness = f"{candidate_src}\n\n{task['test']}\n\ncheck({entry})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(harness)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            return True, "PASS"
        err = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["Non-zero exit"]
        return False, err[0][:300]
    except subprocess.TimeoutExpired:
        return False, f"Timeout after {timeout_s}s"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def _extract_gsm8k_number(text: str) -> Optional[str]:
    m_hash = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", text)
    if m_hash:
        return m_hash.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def grade_gsm8k(task: Dict[str, Any], messages: Sequence[Dict[str, Any]]) -> Tuple[bool, str]:
    """Exact-match comparison on GSM8K final numeric answer."""
    gold = _extract_gsm8k_number(task["answer"])
    pred = None
    for msg in reversed(messages):
        if msg.get("name") != "Tool_Executor":
            pred = _extract_gsm8k_number(str(msg.get("content") or ""))
            if pred is not None:
                break
    ok = gold is not None and pred is not None and float(pred) == float(gold)
    return ok, f"pred={pred} gold={gold}"


def format_task_prompt(task: Dict[str, Any]) -> str:
    if task["benchmark"] == "humaneval":
        return (
            f"Solve {task['task_id']} in Python. Only output a complete solution for:\n\n"
            f"```python\n{task['prompt']}```\n\n"
            "Write code, test/review edge cases cleanly, and output TERMINATE once verified."
        )
    return (
        f"Solve {task['task_id']} step-by-step and give the final integer/number after ####:\n\n"
        f"{task['question']}\n\nOutput TERMINATE once Reviewer verifies the arithmetic."
    )


# ---------------------------------------------------------------------------
# Tool_Executor local sandbox execution for Coder verification during chat
# ---------------------------------------------------------------------------


def execute_python_snippet(code: str, timeout_s: int = 8) -> str:
    """Syntax- and assertion-check a proposed snippet for Tool_Executor turns."""
    if not code.strip():
        return "Tool_Executor: No Python code block found to execute."
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [sys.executable, tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        out = (proc.stdout or "").strip()[:400]
        err = (proc.stderr or "").strip()[:400]
        return f"exitcode: {proc.returncode}\nstdout: {out}\nstderr: {err}".strip()
    except subprocess.TimeoutExpired:
        return f"exitcode: 1\nstderr: Execution timed out after {timeout_s}s"
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# LLM Client Adapters (REST Gemini/OpenAI-compatible + Native AG2 + Dry-Run)
# ---------------------------------------------------------------------------


def _redact_secret(text: str, secret: str) -> str:
    """Strip API keys from error text and query parameters before logging or raising."""
    if not text:
        return ""
    redacted = text
    if secret:
        redacted = redacted.replace(secret, "[REDACTED_API_KEY]")
    return re.sub(r"([?&]key=)[^&\s\"']+", r"\1[REDACTED_API_KEY]", redacted, flags=re.IGNORECASE)


def _post_with_retry(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    api_key: str,
    provider_label: str,
    max_attempts: int = 5,
    base_delay_s: float = 2.0,
) -> Dict[str, Any]:
    """POST JSON payload with exponential backoff (2s/4s/8s/16s) and redacted errors."""
    last_err = "Unknown HTTP error"
    for attempt in range(max_attempts):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
        except requests.RequestException as exc:
            last_err = _redact_secret(f"{type(exc).__name__}: {exc}", api_key)
            if attempt + 1 < max_attempts:
                time.sleep(base_delay_s * (2 ** attempt))
                continue
            raise RuntimeError(f"{provider_label} network request failed after {max_attempts} attempts: {last_err}") from None

        if resp.status_code == 429 or 500 <= resp.status_code < 600:
            snippet = _redact_secret(resp.text[:240], api_key)
            last_err = f"HTTP {resp.status_code} from {provider_label}: {snippet}"
            if attempt + 1 < max_attempts:
                time.sleep(base_delay_s * (2 ** attempt))
                continue
            raise RuntimeError(f"{provider_label} exhausted {max_attempts} retry attempts ({last_err})") from None

        if resp.status_code >= 400:
            snippet = _redact_secret(resp.text[:240], api_key)
            safe_url = _redact_secret(url, api_key)
            raise RuntimeError(f"{provider_label} HTTP {resp.status_code} at {safe_url}: {snippet}") from None

        return resp.json()
    raise RuntimeError(f"{provider_label} exhausted retries ({last_err})") from None


def _call_gemini_rest(
    model: str,
    system_prompt: str,
    messages: Sequence[Dict[str, Any]],
    temperature: float,
    api_key: str,
) -> Tuple[str, int, int]:
    """Call Gemini ``generateContent`` REST API via ``x-goog-api-key`` header."""
    url = f"{GEMINI_NATIVE_BASE_URL}/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    transcript = "\n\n".join(f"[{m['name']}]: {m['content']}" for m in messages)
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": transcript}]}],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": 1024},
    }
    data = _post_with_retry(url, headers, payload, api_key=api_key, provider_label="Gemini REST API")
    candidates = data.get("candidates") or []
    text = ""
    if candidates:
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)
    usage = data.get("usageMetadata") or {}
    ptok = int(usage.get("promptTokenCount", 0))
    ctok = int(usage.get("candidatesTokenCount", 0))
    return text.strip(), ptok, ctok


def _call_openai_compat_rest(
    model: str,
    system_prompt: str,
    messages: Sequence[Dict[str, Any]],
    temperature: float,
    api_key: str,
    base_url: str,
) -> Tuple[str, int, int]:
    """Call any OpenAI-compatible ``/chat/completions`` endpoint with backoff and key redaction."""
    url = base_url.rstrip("/") + "/chat/completions"
    transcript = "\n\n".join(f"[{m['name']}]: {m['content']}" for m in messages)
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": transcript},
        ],
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    data = _post_with_retry(url, headers, payload, api_key=api_key, provider_label="OpenAI-compatible REST API")
    text = data["choices"][0]["message"]["content"] or ""
    usage = data.get("usage") or {}
    return text.strip(), int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0))


def _dry_run_reply(
    speaker: str,
    messages: Sequence[Dict[str, Any]],
    task: Dict[str, Any],
    turn: int,
    sys_prompt: str = "",
) -> Tuple[str, int, int]:
    """Deterministic local stub used ONLY when ``--dry-run`` is specified."""
    if speaker == "Planner":
        if "Loop detected" in sys_prompt:
            txt = "Loop broken: Coder should fix the sign bug (use x + y) and send to Reviewer."
        else:
            txt = "Plan: Coder implements the function and verifies via Tool_Executor and Reviewer."
    elif speaker == "Coder":
        loop_redirected = any("Loop broken" in str(m.get("content", "")) for m in messages)
        if not loop_redirected:
            if task["benchmark"] == "humaneval":
                txt = f"Draft implementation:\n```python\n{task['prompt']}    return x - y\n```"
            else:
                txt = "Working on arithmetic... @Tool_Executor verify"
        elif task["benchmark"] == "humaneval":
            txt = f"Fixed implementation:\n```python\n{task['prompt']}    return x + y\n```\nTERMINATE"
        else:
            txt = "3 + 4 = 7.\n#### 7\nTERMINATE"
    else:  # Reviewer
        code = extract_latest_python_code(messages)
        if task["benchmark"] == "humaneval" and "return x + y" not in code:
            txt = "Bug detected in Coder snippet: subtracts instead of adding. Coder, please fix."
        else:
            txt = "Verified test cases and edge conditions cleanly. TERMINATE"
    return txt, 120, 45


# ---------------------------------------------------------------------------
# Condition Runners
# ---------------------------------------------------------------------------


def run_single_rest(
    task: Dict[str, Any],
    condition: str,
    provider: str,
    model: str,
    temperature: float,
    max_turns: int,
    api_key: str,
    base_url: str,
    dry_run: bool = False,
    guardrail_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one (task, condition) rollout via explicit turn loop."""
    assert condition in ("baseline", "guardrail")
    guardrail = (
        MastGraphRuntimeGuardrail(declared_roles=DEFAULT_ROLES, **(guardrail_kwargs or {}))
        if condition == "guardrail"
        else None
    )

    messages: List[Dict[str, Any]] = [
        {"name": "Planner", "content": format_task_prompt(task), "recipient": "Coder"}
    ]
    total_prompt_tokens = 0
    total_completion_tokens = 0
    pending_directive: Optional[str] = None
    next_speaker = "Coder"

    for turn in range(1, max_turns + 1):
        if next_speaker == "Tool_Executor":
            code = extract_latest_python_code(messages)
            reply = execute_python_snippet(code)
            ptok, ctok = 0, 0
        else:
            sys_prompt = ROLE_SYSTEM_PROMPTS[next_speaker]
            if pending_directive:
                sys_prompt = f"{sys_prompt}\n\n[MAST-Graph Runtime Guardrail]: {pending_directive}"
                pending_directive = None

            if dry_run:
                reply, ptok, ctok = _dry_run_reply(next_speaker, messages, task, turn, sys_prompt=sys_prompt)
            elif provider == "gemini" and not base_url:
                reply, ptok, ctok = _call_gemini_rest(model, sys_prompt, messages, temperature, api_key)
            else:
                effective_url = base_url or (GEMINI_OPENAI_BASE_URL if provider == "gemini" else "https://api.openai.com/v1")
                reply, ptok, ctok = _call_openai_compat_rest(
                    model, sys_prompt, messages, temperature, api_key, effective_url
                )

        total_prompt_tokens += ptok
        total_completion_tokens += ctok

        # In baseline dry-run simulate ping-pong between Coder and Tool_Executor
        messages.append({"name": next_speaker, "content": reply})
        want_terminate = "TERMINATE" in reply.upper()

        if guardrail is not None:
            decision = guardrail.evaluate_turn(
                messages, turn_index=len(messages), termination_requested=want_terminate
            )
            if decision.triggered:
                pending_directive = decision.injected_prompt
                if decision.block_termination:
                    want_terminate = False
                if decision.next_speaker and not want_terminate:
                    next_speaker = decision.next_speaker
                    continue
        if want_terminate:
            break

        # Standard deterministic role cycle: Planner -> Coder -> Tool_Executor -> Reviewer -> Planner
        if dry_run and next_speaker == "Coder" and not any("Loop broken" in str(m.get("content", "")) for m in messages):
            next_speaker = "Tool_Executor"
        elif dry_run and next_speaker == "Tool_Executor":
            next_speaker = "Coder"
        else:
            order = ["Planner", "Coder", "Tool_Executor", "Reviewer"]
            next_speaker = order[(order.index(next_speaker) + 1) % len(order)]

    if task["benchmark"] == "humaneval":
        passed, grade_detail = grade_humaneval(
            task, extract_latest_python_code(messages, entry_point=task.get("entry_point"))
        )
    else:
        passed, grade_detail = grade_gsm8k(task, messages)

    return {
        "task_id": task["task_id"],
        "benchmark": task["benchmark"],
        "condition": condition,
        "engine": "dry_run" if dry_run else f"rest:{provider}",
        "model": model,
        "temperature": temperature,
        "max_turns": max_turns,
        "passed": bool(passed),
        "grade_detail": grade_detail,
        "turns": len(messages),
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "guardrail_checks": guardrail.stats.checks if guardrail else 0,
        "guardrail_triggered": guardrail.stats.triggered_any if guardrail else False,
        "n_triggers": len(guardrail.stats.triggers) if guardrail else 0,
        "blocked_terminations": guardrail.stats.blocked_terminations if guardrail else 0,
        "mean_guardrail_cpu_ms": guardrail.stats.mean_latency_ms if guardrail else 0.0,
        "triggers": [dataclasses.asdict(t) for t in guardrail.stats.triggers] if guardrail else [],
        "messages": messages,
    }


def run_single_ag2(
    task: Dict[str, Any],
    condition: str,
    provider: str,
    model: str,
    temperature: float,
    max_turns: int,
    api_key: str,
    base_url: str,
    guardrail_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute one (task, condition) rollout using native AG2 ``GroupChat`` hooks."""
    try:
        from autogen import AssistantAgent, GroupChat, GroupChatManager, UserProxyAgent
    except ImportError as exc:
        raise RuntimeError(
            "Native AG2 engine requires `ag2` (`pip install ag2[openai]`). "
            "Alternatively run with `--engine rest --provider gemini`."
        ) from exc

    effective_url = base_url or (GEMINI_OPENAI_BASE_URL if provider == "gemini" else "https://api.openai.com/v1")
    llm_config = {
        "config_list": [{"model": model, "api_key": api_key, "base_url": effective_url}],
        "temperature": temperature,
        "cache_seed": None,
    }

    guardrail = (
        MastGraphRuntimeGuardrail(declared_roles=DEFAULT_ROLES, **(guardrail_kwargs or {}))
        if condition == "guardrail"
        else None
    )
    groupchat_ref: Dict[str, Any] = {"groupchat": None}
    term_fn = (
        build_ag2_termination_checker(guardrail, groupchat_ref)
        if guardrail is not None
        else (lambda msg: "TERMINATE" in str(msg.get("content", "")).upper())
    )

    planner = AssistantAgent(
        name="Planner",
        system_message=ROLE_SYSTEM_PROMPTS["Planner"],
        llm_config=llm_config,
        is_termination_msg=term_fn,
    )
    coder = AssistantAgent(
        name="Coder",
        system_message=ROLE_SYSTEM_PROMPTS["Coder"],
        llm_config=llm_config,
        is_termination_msg=term_fn,
    )
    reviewer = AssistantAgent(
        name="Reviewer",
        system_message=ROLE_SYSTEM_PROMPTS["Reviewer"],
        llm_config=llm_config,
        is_termination_msg=term_fn,
    )
    tool_executor = UserProxyAgent(
        name="Tool_Executor",
        human_input_mode="NEVER",
        max_consecutive_auto_reply=max_turns,
        code_execution_config={"use_docker": False},
        is_termination_msg=term_fn,
    )

    agents = [planner, coder, reviewer, tool_executor]
    speaker_selector = (
        build_ag2_speaker_selector(guardrail, default_order=DEFAULT_ROLES)
        if guardrail is not None
        else "round_robin"
    )
    groupchat = GroupChat(
        agents=agents,
        messages=[],
        max_round=max_turns,
        speaker_selection_method=speaker_selector,
    )
    groupchat_ref["groupchat"] = groupchat

    manager = GroupChatManager(groupchat=groupchat, llm_config=llm_config, is_termination_msg=term_fn)
    planner.initiate_chat(manager, message=format_task_prompt(task))

    ptok, ctok = 0, 0
    for ag in agents:
        usage = ag.get_total_usage() or {}
        for _, u_dict in usage.items():
            if isinstance(u_dict, dict):
                ptok += int(u_dict.get("prompt_tokens", 0))
                ctok += int(u_dict.get("completion_tokens", 0))

    if task["benchmark"] == "humaneval":
        passed, grade_detail = grade_humaneval(
            task, extract_latest_python_code(groupchat.messages, entry_point=task.get("entry_point"))
        )
    else:
        passed, grade_detail = grade_gsm8k(task, groupchat.messages)

    return {
        "task_id": task["task_id"],
        "benchmark": task["benchmark"],
        "condition": condition,
        "engine": f"ag2:{provider}",
        "model": model,
        "temperature": temperature,
        "max_turns": max_turns,
        "passed": bool(passed),
        "grade_detail": grade_detail,
        "turns": len(groupchat.messages),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "total_tokens": ptok + ctok,
        "guardrail_checks": guardrail.stats.checks if guardrail else 0,
        "guardrail_triggered": guardrail.stats.triggered_any if guardrail else False,
        "n_triggers": len(guardrail.stats.triggers) if guardrail else 0,
        "blocked_terminations": guardrail.stats.blocked_terminations if guardrail else 0,
        "mean_guardrail_cpu_ms": guardrail.stats.mean_latency_ms if guardrail else 0.0,
        "triggers": [dataclasses.asdict(t) for t in guardrail.stats.triggers] if guardrail else [],
        "messages": groupchat.messages,
    }


# ---------------------------------------------------------------------------
# Aggregation & Section VI 4-Row Summary Table
# ---------------------------------------------------------------------------


SECTION6_EVIDENCE_SCOPES: Dict[str, str] = {
    "evidence_1_live_dormancy_audit": (
        "Live Default-Threshold Specificity & Dormancy Audit (t >= 4, R_dyad > 0.70, "
        "rho_adj < -0.25, V_sink_late < 0.15): measures trigger rate, CPU check latency, "
        "and non-triggered sampling variance floor. Non-triggered pass deltas reflect API "
        "sampling noise and MUST NOT be attributed to the guardrail."
    ),
    "evidence_2_live_stress_test": (
        "Live Loosened-Threshold Routing Stress Test (e.g., t >= 2, R_dyad > 0.30): "
        "verifies online metric->trigger->reroute mechanics without runaway cascades on live "
        "LLM rollouts; NOT a standalone efficacy metric."
    ),
    "evidence_3_offline_counterfactual": (
        "Offline Historical Counterfactual Simulation (N = 263 flagged failing MAST-Data "
        "traces in data/mast_graph_empirical_results.json): quantifies structural metric "
        "and classifier risk shifts on pathological traces, distinct from live pass rates."
    ),
}


def classify_run_scope(
    min_turn: int,
    r_dyad_threshold: float,
    rho_adj_threshold: float,
    v_sink_threshold: float,
) -> str:
    """Tag whether a run evaluates default-threshold dormancy or loosened stress-test."""
    is_default = (
        min_turn == 4
        and abs(r_dyad_threshold - 0.70) < 1e-9
        and abs(rho_adj_threshold - (-0.25)) < 1e-9
        and abs(v_sink_threshold - 0.15) < 1e-9
    )
    return "evidence_1_live_dormancy_audit" if is_default else "evidence_2_live_stress_test"


def summarize_results(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute Section VI metrics with trigger-stratified pairing to isolate sampling noise."""
    summary: Dict[str, Any] = {}
    for cond in ("baseline", "guardrail"):
        sub = [r for r in records if r["condition"] == cond]
        n = len(sub)
        if n == 0:
            summary[cond] = {"n": 0}
            continue
        passed = sum(1 for r in sub if r["passed"])
        trig = sum(1 for r in sub if r["guardrail_triggered"])
        all_lat = [r["mean_guardrail_cpu_ms"] for r in sub if r["guardrail_checks"] > 0]
        summary[cond] = {
            "n": n,
            "passed": passed,
            "pass_rate_pct": round(100.0 * passed / n, 1),
            "trigger_rate_pct": round(100.0 * trig / n, 1),
            "mean_turns": round(sum(r["turns"] for r in sub) / n, 2),
            "mean_total_tokens": round(sum(r["total_tokens"] for r in sub) / n, 1),
            "mean_cpu_latency_ms": round(sum(all_lat) / len(all_lat), 3) if all_lat else 0.0,
        }

    # Trigger-stratified paired analysis across identical task_ids
    by_task: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(str(r["task_id"]), {})[str(r["condition"])] = r
    paired = [pair for pair in by_task.values() if "baseline" in pair and "guardrail" in pair]

    non_trig = [p for p in paired if p["guardrail"].get("n_triggers", 0) == 0]
    trig_pairs = [p for p in paired if p["guardrail"].get("n_triggers", 0) > 0]

    n_nt = len(non_trig)
    b_nt_p = sum(1 for p in non_trig if p["baseline"]["passed"])
    g_nt_p = sum(1 for p in non_trig if p["guardrail"]["passed"])
    b_nt_pct = round(100.0 * b_nt_p / n_nt, 1) if n_nt > 0 else None
    g_nt_pct = round(100.0 * g_nt_p / n_nt, 1) if n_nt > 0 else None

    n_tr = len(trig_pairs)
    b_tr_p = sum(1 for p in trig_pairs if p["baseline"]["passed"])
    g_tr_p = sum(1 for p in trig_pairs if p["guardrail"]["passed"])
    small_tr = n_tr < 5

    summary["stratified"] = {
        "paired_tasks_total": len(paired),
        "non_triggered_pairs": {
            "n": n_nt,
            "baseline_passed": b_nt_p,
            "guardrail_passed": g_nt_p,
            "baseline_pass_rate_pct": b_nt_pct,
            "guardrail_pass_rate_pct": g_nt_pct,
            "noise_floor_diff_pp": round(g_nt_pct - b_nt_pct, 1) if n_nt > 0 else None,
            "note": (
                "Dormant pairs (triggers == 0): both conditions run unmodified baseline "
                "routing; any pass-rate difference is sampling noise floor."
            ),
        },
        "triggered_pairs": {
            "n": n_tr,
            "baseline_passed": b_tr_p,
            "guardrail_passed": g_tr_p,
            "small_sample_count_only": small_tr,
            "baseline_pass_rate_pct": round(100.0 * b_tr_p / n_tr, 1) if (n_tr >= 5) else None,
            "guardrail_pass_rate_pct": round(100.0 * g_tr_p / n_tr, 1) if (n_tr >= 5) else None,
            "note": (
                "No triggered pairs observed (n = 0)."
                if n_tr == 0
                else (
                    f"Small sample (n = {n_tr} < 5): report raw counts only, not percentage."
                    if small_tr
                    else "Causal intervention subset (triggers > 0)."
                )
            ),
        },
    }
    return summary


def _fmt_strat_cell(passed: int, n: int, pct: Optional[float], force_count_only: bool = False) -> str:
    if n == 0:
        return "0/0 (n=0)"
    if force_count_only or pct is None:
        return f"{passed}/{n} (n={n} < 5, count only)"
    return f"{pct:.1f}% ({passed}/{n})"


def format_markdown_table(summary: Dict[str, Any], active_scope: Optional[str] = None) -> str:
    """Format the 4-row Section VI comparison table + trigger-stratified noise quarantine."""
    b = summary.get("baseline", {})
    g = summary.get("guardrail", {})
    st = summary.get("stratified", {})
    nt = st.get("non_triggered_pairs", {})
    tr = st.get("triggered_pairs", {})

    lines = [
        "| Metric | Baseline (No Guardrail) | MAST-Graph Runtime Guardrail |",
        "|---|---|---|",
        f"| Task Success / Pass Rate (Overall) | {b.get('pass_rate_pct', 0.0):.1f}% ({b.get('passed', 0)}/{b.get('n', 0)}) | {g.get('pass_rate_pct', 0.0):.1f}% ({g.get('passed', 0)}/{g.get('n', 0)}) |",
        f"| Guardrail Trigger Rate (%) | 0.0% (0/{b.get('n', 0)}) | {g.get('trigger_rate_pct', 0.0):.1f}% |",
        f"| Mean Turns & LLM Tokens / Task | {b.get('mean_turns', 0.0):.2f} turns / {b.get('mean_total_tokens', 0.0):.0f} tok | {g.get('mean_turns', 0.0):.2f} turns / {g.get('mean_total_tokens', 0.0):.0f} tok |",
        f"| Guardrail CPU Latency (ms/check) | N/A | {g.get('mean_cpu_latency_ms', 0.0):.3f} ms |",
        f"| Non-Triggered Subset (Noise Floor, n={nt.get('n', 0)}) | {_fmt_strat_cell(nt.get('baseline_passed', 0), nt.get('n', 0), nt.get('baseline_pass_rate_pct'))} | {_fmt_strat_cell(nt.get('guardrail_passed', 0), nt.get('n', 0), nt.get('guardrail_pass_rate_pct'))} |",
        f"| Triggered Subset (Guardrail Effect, n={tr.get('n', 0)}) | {_fmt_strat_cell(tr.get('baseline_passed', 0), tr.get('n', 0), tr.get('baseline_pass_rate_pct'), tr.get('small_sample_count_only', False))} | {_fmt_strat_cell(tr.get('guardrail_passed', 0), tr.get('n', 0), tr.get('guardrail_pass_rate_pct'), tr.get('small_sample_count_only', False))} |",
    ]
    if active_scope:
        lines.append("")
        lines.append(f"**Active Scope Tag:** `{active_scope}` -- {SECTION6_EVIDENCE_SCOPES.get(active_scope, '')}")
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live Baseline vs. MAST-Graph Runtime Guardrail Evaluator")
    parser.add_argument("--engine", choices=("rest", "ag2"), default="rest", help="Multi-agent execution backend.")
    parser.add_argument("--provider", choices=("gemini", "openai"), default="gemini", help="LLM API provider.")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Model ID (identical across both conditions).")
    parser.add_argument("--base-url", default="", help="Optional custom OpenAI-compatible endpoint URL.")
    parser.add_argument("--task", choices=("humaneval", "gsm8k"), default="humaneval", help="Auto-graded benchmark.")
    parser.add_argument("--tasks-file", type=Path, default=None, help="Optional local JSONL benchmark file.")
    parser.add_argument(
        "--exclude-from",
        type=Path,
        nargs="*",
        default=[],
        help="Optional JSONL trace file(s) whose task_ids will be excluded before sampling.",
    )
    parser.add_argument(
        "--task-ids",
        nargs="*",
        default=[],
        help="Specific task IDs or numbers to run (e.g. --task-ids 109 123 124 130 132).",
    )
    parser.add_argument("--num-tasks", type=int, default=30, help="Number of tasks (20-30 recommended).")
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (default: 0.0 to reduce API sampling variance across conditions).",
    )
    parser.add_argument("--max-turns", type=int, default=16, help="Maximum group-chat turns per task.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for task sampling.")
    parser.add_argument(
        "--min-turn",
        type=int,
        default=4,
        help="Minimum conversation length (t >= min-turn) before guardrail triggers fire (default: 4).",
    )
    parser.add_argument(
        "--r-dyad-threshold",
        type=float,
        default=0.70,
        help="Dyadic Loop Lock trigger threshold R_dyad > tau (default: 0.70).",
    )
    parser.add_argument(
        "--rho-adj-threshold",
        type=float,
        default=-0.25,
        help="Unidirectional Flow trigger threshold rho_adj < tau (default: -0.25).",
    )
    parser.add_argument(
        "--v-sink-threshold",
        type=float,
        default=0.15,
        help="Missing Verifier Sink trigger threshold V_sink_late < tau (default: 0.15).",
    )
    parser.add_argument(
        "--cooldown-turns",
        type=int,
        default=3,
        help="Minimum turns between repeated dyadic_loop or unidirectional_flow triggers (default: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "live_guardrail",
        help="Directory for checkpoint JSONL traces and summary JSON.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from existing live_guardrail_traces.jsonl.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate full runner + grading + table generation locally without making API calls.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    api_key = ""
    if not args.dry_run:
        env_var = "GEMINI_API_KEY" if args.provider == "gemini" else "OPENAI_API_KEY"
        api_key = os.environ.get(env_var) or os.environ.get("GOOGLE_API_KEY") or ""
        if not api_key:
            raise EnvironmentError(
                f"Missing API key. Set `{env_var}` in your terminal environment, "
                "or pass `--dry-run` to test local plumbing."
            )

    excluded_ids = _load_excluded_ids(args.exclude_from)
    tasks = _dry_run_tasks(args.task, min(args.num_tasks, 3)) if args.dry_run else load_tasks(
        args.task,
        args.num_tasks,
        args.seed,
        tasks_file=args.tasks_file,
        exclude_task_ids=excluded_ids,
        task_ids=args.task_ids,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_jsonl = args.output_dir / "live_guardrail_traces.jsonl"
    summary_json = args.output_dir / "live_guardrail_summary.json"

    completed_keys = set()
    records: List[Dict[str, Any]] = []
    if args.resume and trace_jsonl.exists():
        with open(trace_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    records.append(rec)
                    completed_keys.add((rec["task_id"], rec["condition"]))
        print(f"[resume] Loaded {len(records)} existing records from {trace_jsonl}")

    guardrail_kwargs = {
        "min_turn": args.min_turn,
        "r_dyad_threshold": args.r_dyad_threshold,
        "rho_adj_threshold": args.rho_adj_threshold,
        "v_sink_late_threshold": args.v_sink_threshold,
        "cooldown_turns": args.cooldown_turns,
    }

    mode_write = "a" if args.resume else "w"
    with open(trace_jsonl, mode_write, encoding="utf-8") as log_f:
        for idx, task in enumerate(tasks, 1):
            for condition in ("baseline", "guardrail"):
                if (task["task_id"], condition) in completed_keys:
                    continue
                if args.engine == "ag2" and not args.dry_run:
                    rec = run_single_ag2(
                        task,
                        condition,
                        args.provider,
                        args.model,
                        args.temperature,
                        args.max_turns,
                        api_key,
                        args.base_url,
                        guardrail_kwargs=guardrail_kwargs,
                    )
                else:
                    rec = run_single_rest(
                        task,
                        condition,
                        args.provider,
                        args.model,
                        args.temperature,
                        args.max_turns,
                        api_key,
                        args.base_url,
                        dry_run=args.dry_run,
                        guardrail_kwargs=guardrail_kwargs,
                    )
                records.append(rec)
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(
                    f"[{idx}/{len(tasks)}] {task['task_id']} | {condition:9s} | "
                    f"pass={rec['passed']} | turns={rec['turns']:2d} | "
                    f"tok={rec['total_tokens']:5d} | triggers={rec['n_triggers']} | "
                    f"cpu={rec['mean_guardrail_cpu_ms']:.3f}ms"
                )

    active_scope = classify_run_scope(
        args.min_turn, args.r_dyad_threshold, args.rho_adj_threshold, args.v_sink_threshold
    )
    summary = summarize_results(records)
    table_md = format_markdown_table(summary, active_scope=active_scope)
    payload = {
        "active_scope": active_scope,
        "scope_claims": SECTION6_EVIDENCE_SCOPES,
        "run_config": {
            "engine": args.engine,
            "provider": args.provider,
            "model": args.model,
            "task": args.task,
            "num_tasks": args.num_tasks,
            "temperature": args.temperature,
            "max_turns": args.max_turns,
            "min_turn": args.min_turn,
            "r_dyad_threshold": args.r_dyad_threshold,
            "rho_adj_threshold": args.rho_adj_threshold,
            "v_sink_threshold": args.v_sink_threshold,
            "cooldown_turns": args.cooldown_turns,
            "dry_run": args.dry_run,
        },
        "summary": summary,
        "table_markdown": table_md,
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n=== Section VI Comparison Table (Trigger-Stratified) ===")
    print(table_md)
    print("\n=== Distinct Section VI Evidence Scopes (Do Not Conflate) ===")
    for k, desc in SECTION6_EVIDENCE_SCOPES.items():
        marker = "[ACTIVE] " if k == active_scope else "         "
        print(f"  {marker}{k}: {desc}")
    print(f"\nSaved trace log: {trace_jsonl}\nSaved summary:   {summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
