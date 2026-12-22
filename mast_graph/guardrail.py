"""Online MAST-Graph structural guardrail for multi-agent speaker selection.

Intercepts multi-agent group-chat turns at ``t >= 4``, converts the partial
conversation log into ``(sender, [recipient], token_estimate)`` events, runs
``compute_12_metrics``, and enforces the three Section VI structural triggers:

1. Dyadic Loop Lock (``R_dyad > 0.70``): route the next turn to a 3rd agent.
2. Unidirectional Flow (``rho_adj < -0.25``): inject a reverse clarification turn.
3. Missing Verifier Sink (``V_sink_late < 0.15`` on termination attempt):
   block premature termination and route once to ``Reviewer``.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .metrics import compute_12_metrics
from .parsers import Event

DEFAULT_ROLES: Tuple[str, ...] = ("Planner", "Coder", "Reviewer", "Tool_Executor")

MIN_TURN_THRESHOLD = 4
R_DYAD_THRESHOLD = 0.70
RHO_ADJ_THRESHOLD = -0.25
V_SINK_LATE_THRESHOLD = 0.15

PROMPT_DYADIC_LOOP = "Loop detected; review progress and redirect."
PROMPT_UNIDIRECTIONAL = "Verify constraints or ask clarifying questions before proceeding."
PROMPT_VERIFIER_SINK = (
    "Premature termination blocked: verify solution correctness, edge cases, "
    "and test results before finalizing."
)


@dataclass
class TriggerRecord:
    """Single runtime guardrail firing record for trajectory audit logs."""

    turn: int
    trigger_type: str
    metric_name: str
    metric_value: float
    threshold: float
    from_agent: str
    to_agent: str
    injected_prompt: str
    cpu_latency_ms: float


@dataclass
class GuardrailDecision:
    """Decision returned by the guardrail evaluator after a conversation turn."""

    triggered: bool
    trigger_type: Optional[str]
    next_speaker: Optional[str]
    injected_prompt: Optional[str]
    block_termination: bool
    metrics: Dict[str, float]
    cpu_latency_ms: float


@dataclass
class GuardrailStats:
    """Per-run accumulated guardrail telemetry."""

    checks: int = 0
    triggers: List[TriggerRecord] = field(default_factory=list)
    latencies_ms: List[float] = field(default_factory=list)
    blocked_terminations: int = 0

    @property
    def triggered_any(self) -> bool:
        return len(self.triggers) > 0

    @property
    def mean_latency_ms(self) -> float:
        return (sum(self.latencies_ms) / len(self.latencies_ms)) if self.latencies_ms else 0.0


def _estimate_tokens(text: str) -> int:
    words = len((text or "").split())
    return max(5, int(words * 1.3))


def messages_to_events(
    messages: Sequence[Dict[str, Any]],
    declared_roles: Sequence[str] = DEFAULT_ROLES,
    verifier_role: str = "Reviewer",
) -> List[Event]:
    """Convert partial multi-agent messages into `(u, [v], tok)` graph events.

    Supports both AG2 message dicts (``{"name": ..., "content": ...}``) and
    custom REST runner message dicts carrying optional ``"recipient"`` metadata.
    """
    events: List[Event] = []
    role_set = set(declared_roles)
    non_tool_roles = [r for r in declared_roles if not r.startswith("Tool_")]

    for idx, msg in enumerate(messages):
        sender = str(msg.get("name") or msg.get("role") or "Planner").strip()
        content = str(msg.get("content") or "")
        cleaned_content = re.sub(r"\[MAST-Graph Guardrail[^\n]*", "", content).strip()
        toks = _estimate_tokens(cleaned_content)

        explicit_rec = msg.get("recipient")
        if explicit_rec and explicit_rec in role_set and explicit_rec != sender:
            events.append((sender, [str(explicit_rec)], toks))
            continue

        # Check explicit addressee tags outside injected guardrail system notes
        rec: Optional[str] = None
        m_tag = re.search(r"(?:@|TO:\s*|\[To\s+)([A-Za-z0-9_]+)", cleaned_content)
        if m_tag:
            cand = m_tag.group(1).strip()
            if cand in role_set and cand != sender:
                rec = cand

        if rec is None:
            if idx + 1 < len(messages):
                nxt = str(messages[idx + 1].get("name") or messages[idx + 1].get("role") or "").strip()
                if nxt and nxt != sender:
                    rec = nxt
            if rec is None:
                if idx > 0:
                    prev = str(messages[idx - 1].get("name") or "").strip()
                    if prev and prev != sender:
                        rec = prev
                if rec is None:
                    fallback = next((r for r in non_tool_roles if r != sender), verifier_role)
                    rec = fallback

        events.append((sender, [rec], toks))
    return events


def is_termination_message(msg: Dict[str, Any]) -> bool:
    """Return True if a message attempts to terminate the multi-agent rollout."""
    content = str(msg.get("content") or "")
    return "TERMINATE" in content.upper()


class MastGraphRuntimeGuardrail:
    """Stateful turn-by-turn MAST-Graph structural guardrail monitor."""

    def __init__(
        self,
        declared_roles: Sequence[str] = DEFAULT_ROLES,
        verifier_role: str = "Reviewer",
        planner_role: str = "Planner",
        min_turn: int = MIN_TURN_THRESHOLD,
        r_dyad_threshold: float = R_DYAD_THRESHOLD,
        rho_adj_threshold: float = RHO_ADJ_THRESHOLD,
        v_sink_late_threshold: float = V_SINK_LATE_THRESHOLD,
        cooldown_turns: int = 3,
    ) -> None:
        self.declared_roles = tuple(declared_roles)
        self.verifier_role = verifier_role
        self.planner_role = planner_role
        self.min_turn = int(min_turn)
        self.r_dyad_threshold = float(r_dyad_threshold)
        self.rho_adj_threshold = float(rho_adj_threshold)
        self.v_sink_late_threshold = float(v_sink_late_threshold)
        self.cooldown_turns = max(1, int(cooldown_turns))
        self.stats = GuardrailStats()
        self._awaiting_verification = False
        self._last_clarify_pair: Optional[Tuple[str, str]] = None
        self._last_trigger_turn: Dict[str, int] = {}
        self._dyadic_anchor_idx: int = 0

    def reset(self) -> None:
        """Reset per-task runtime statistics."""
        self.stats = GuardrailStats()
        self._awaiting_verification = False
        self._last_clarify_pair = None
        self._last_trigger_turn = {}
        self._dyadic_anchor_idx = 0

    def _agent_candidates(self) -> List[str]:
        agents = [r for r in self.declared_roles if not r.startswith("Tool_")]
        return agents if agents else list(self.declared_roles)

    def _pick_third_agent(self, a: str, b: str) -> str:
        cands = [r for r in self._agent_candidates() if r not in (a, b)]
        for preferred in (self.planner_role, self.verifier_role):
            if preferred in cands:
                return preferred
        return cands[0] if cands else self.planner_role

    def _pick_imbalanced_edge(self, events: List[Event]) -> Tuple[str, str]:
        directed: Counter[Tuple[str, str]] = Counter()
        for u, recs, _ in events:
            for v in recs:
                if u != v and not u.startswith("Tool_") and not v.startswith("Tool_"):
                    directed[(u, v)] += 1
        if not directed:
            for u, recs, _ in events:
                for v in recs:
                    if u != v:
                        directed[(u, v)] += 1
        best_pair: Optional[Tuple[str, str]] = None
        best_skew = -10**9
        for (u, v), cnt in directed.items():
            skew = cnt - directed[(v, u)]
            if skew > best_skew:
                best_skew = skew
                best_pair = (u, v)
        if best_pair is not None:
            return best_pair
        agents = self._agent_candidates()
        return (agents[0], agents[min(1, len(agents) - 1)])

    def _pick_dominant_pair(self, events: List[Event]) -> Tuple[str, str]:
        undir: Counter[Tuple[str, str]] = Counter()
        for u, recs, _ in events:
            for v in recs:
                if u != v:
                    undir[(min(u, v), max(u, v))] += 1
        if not undir:
            agents = self._agent_candidates()
            return (agents[0], agents[min(1, len(agents) - 1)])
        return undir.most_common(1)[0][0]

    def _verifier_late_sink(self, events: List[Event]) -> float:
        """Compute late-tertile verifier sink score specifically for ``self.verifier_role``."""
        num_events = len(events)
        if num_events == 0:
            return 0.0
        late_events = events[(2 * num_events) // 3 :] if num_events >= 3 else events
        late_in = 0.0
        late_out = 0.0
        late_tot = 0.0
        for sender, recs, _ in late_events:
            k = max(1, len(recs))
            w = 1.0 / k
            for rec in recs:
                if sender == rec:
                    continue
                late_tot += w
                if rec == self.verifier_role:
                    late_in += w
                if sender == self.verifier_role:
                    late_out += w
        if late_tot <= 0.0:
            return 0.0
        return float((late_in / late_tot) * (late_in / (late_in + late_out + 1e-6)))

    def should_block_termination(self, messages: Sequence[Dict[str, Any]]) -> bool:
        """Read-only pre-check for AG2 ``is_termination_msg`` callbacks.

        Prevents AG2 ``GroupChatManager`` from exiting before ``select_speaker``
        runs when global or verifier-specific ``V_sink_late < v_sink_late_threshold``.
        """
        if not messages or len(messages) < self.min_turn:
            return False
        if not is_termination_message(messages[-1]):
            return False
        last_sender = str(messages[-1].get("name") or "")
        if last_sender == self.verifier_role or self._awaiting_verification:
            return False
        events = messages_to_events(messages, self.declared_roles, verifier_role=self.verifier_role)
        metrics = compute_12_metrics(events, declared_roles=self.declared_roles, normalize_broadcast=True)
        v_sink_ver = self._verifier_late_sink(events)
        return (metrics["V_sink_late"] < self.v_sink_late_threshold) or (v_sink_ver < self.v_sink_late_threshold)

    def evaluate_turn(
        self,
        messages: Sequence[Dict[str, Any]],
        turn_index: int,
        termination_requested: Optional[bool] = None,
    ) -> GuardrailDecision:
        """Compute 12 metrics on partial log and return a routing/injection decision."""
        t0 = time.perf_counter()
        events = messages_to_events(messages, self.declared_roles, verifier_role=self.verifier_role)
        last_sender = str(messages[-1].get("name") or "") if messages else ""
        if termination_requested is None:
            termination_requested = bool(messages) and is_termination_message(messages[-1])

        metrics = compute_12_metrics(events, declared_roles=self.declared_roles, normalize_broadcast=True)
        v_sink_ver = self._verifier_late_sink(events)
        metrics["V_sink_late_verifier"] = v_sink_ver
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.stats.checks += 1
        self.stats.latencies_ms.append(elapsed_ms)

        if turn_index < self.min_turn:
            return GuardrailDecision(
                triggered=False,
                trigger_type=None,
                next_speaker=None,
                injected_prompt=None,
                block_termination=False,
                metrics=metrics,
                cpu_latency_ms=elapsed_ms,
            )

        # If the verifier just executed a verification turn after a block, clear lock cleanly
        if self._awaiting_verification and last_sender == self.verifier_role:
            self._awaiting_verification = False
            if termination_requested:
                return GuardrailDecision(
                    triggered=False,
                    trigger_type=None,
                    next_speaker=None,
                    injected_prompt=None,
                    block_termination=False,
                    metrics=metrics,
                    cpu_latency_ms=elapsed_ms,
                )

        # Trigger 3 (Missing Verifier Sink on termination attempt): check before other routes
        if (
            termination_requested
            and (metrics["V_sink_late"] < self.v_sink_late_threshold or v_sink_ver < self.v_sink_late_threshold)
            and last_sender != self.verifier_role
        ):
            self._awaiting_verification = True
            self.stats.blocked_terminations += 1
            reported_sink = min(float(metrics["V_sink_late"]), float(v_sink_ver))
            self.stats.triggers.append(
                TriggerRecord(
                    turn=turn_index,
                    trigger_type="missing_verifier_sink",
                    metric_name="V_sink_late",
                    metric_value=reported_sink,
                    threshold=self.v_sink_late_threshold,
                    from_agent=last_sender,
                    to_agent=self.verifier_role,
                    injected_prompt=PROMPT_VERIFIER_SINK,
                    cpu_latency_ms=elapsed_ms,
                )
            )
            return GuardrailDecision(
                triggered=True,
                trigger_type="missing_verifier_sink",
                next_speaker=self.verifier_role,
                injected_prompt=PROMPT_VERIFIER_SINK,
                block_termination=True,
                metrics=metrics,
                cpu_latency_ms=elapsed_ms,
            )

        # Do not let non-termination routing triggers (dyadic_loop / unidirectional_flow)
        # override a verified/allowed termination attempt (e.g. Reviewer confirming TERMINATE).
        if termination_requested:
            return GuardrailDecision(
                triggered=False,
                trigger_type=None,
                next_speaker=None,
                injected_prompt=None,
                block_termination=False,
                metrics=metrics,
                cpu_latency_ms=elapsed_ms,
            )

        # Trigger 1 (Dyadic Loop Lock): R_dyad > threshold -> force-route to a 3rd agent.
        # Once fired, subsequent checks after cooldown evaluate ONLY new post-intervention
        # events so stale pre-intervention history cannot cause runaway re-triggering.
        dyadic_cooldown_ok = (turn_index - self._last_trigger_turn.get("dyadic_loop", -10**9)) >= self.cooldown_turns
        if dyadic_cooldown_ok:
            eval_events = events[self._dyadic_anchor_idx :] if self._dyadic_anchor_idx > 0 else events
            if len(eval_events) >= 2:
                eval_r_dyad = (
                    metrics["R_dyad"]
                    if self._dyadic_anchor_idx == 0
                    else compute_12_metrics(
                        eval_events, declared_roles=self.declared_roles, normalize_broadcast=True
                    )["R_dyad"]
                )
                if eval_r_dyad > self.r_dyad_threshold:
                    pa, pb = self._pick_dominant_pair(eval_events)
                    third = self._pick_third_agent(pa, pb)
                    if third != last_sender:
                        self._last_trigger_turn["dyadic_loop"] = turn_index
                        self._dyadic_anchor_idx = len(events)
                        self.stats.triggers.append(
                            TriggerRecord(
                                turn=turn_index,
                                trigger_type="dyadic_loop",
                                metric_name="R_dyad",
                                metric_value=float(eval_r_dyad),
                                threshold=self.r_dyad_threshold,
                                from_agent=last_sender,
                                to_agent=third,
                                injected_prompt=PROMPT_DYADIC_LOOP,
                                cpu_latency_ms=elapsed_ms,
                            )
                        )
                        return GuardrailDecision(
                            triggered=True,
                            trigger_type="dyadic_loop",
                            next_speaker=third,
                            injected_prompt=PROMPT_DYADIC_LOOP,
                            block_termination=False,
                            metrics=metrics,
                            cpu_latency_ms=elapsed_ms,
                        )

        # Trigger 2 (Unidirectional Flow): rho_adj < threshold -> reverse clarification turn v -> u
        uni_cooldown_ok = (
            turn_index - self._last_trigger_turn.get("unidirectional_flow", -10**9)
        ) >= self.cooldown_turns
        if metrics["rho_adj"] < self.rho_adj_threshold and uni_cooldown_ok:
            u, v = self._pick_imbalanced_edge(events)
            if (u, v) != self._last_clarify_pair and v in self._agent_candidates():
                self._last_clarify_pair = (u, v)
                self._last_trigger_turn["unidirectional_flow"] = turn_index
                prompt = f"[To {u}] {PROMPT_UNIDIRECTIONAL}"
                self.stats.triggers.append(
                    TriggerRecord(
                        turn=turn_index,
                        trigger_type="unidirectional_flow",
                        metric_name="rho_adj",
                        metric_value=float(metrics["rho_adj"]),
                        threshold=self.rho_adj_threshold,
                        from_agent=u,
                        to_agent=v,
                        injected_prompt=prompt,
                        cpu_latency_ms=elapsed_ms,
                    )
                )
                return GuardrailDecision(
                    triggered=True,
                    trigger_type="unidirectional_flow",
                    next_speaker=v,
                    injected_prompt=prompt,
                    block_termination=False,
                    metrics=metrics,
                    cpu_latency_ms=elapsed_ms,
                )

        return GuardrailDecision(
            triggered=False,
            trigger_type=None,
            next_speaker=None,
            injected_prompt=None,
            block_termination=False,
            metrics=metrics,
            cpu_latency_ms=elapsed_ms,
        )


def build_ag2_speaker_selector(
    guardrail: MastGraphRuntimeGuardrail,
    default_order: Sequence[str] = DEFAULT_ROLES,
    inject_into_messages: bool = True,
) -> Callable[[Any, Any], Any]:
    """Create an AG2/AutoGen ``GroupChat(select_speaker=...)`` callback.

    Parameters
    ----------
    guardrail:
        Configured :class:`MastGraphRuntimeGuardrail` instance.
    default_order:
        Fallback deterministic speaker cycle when no guardrail rule fires.
    inject_into_messages:
        When True and a trigger fires, appends a lightweight `[MAST-Graph Guardrail]`
        system note to ``groupchat.messages[-1]["content"]`` (preserving speaker
        ownership) so the forced speaker sees the exact remediation directive.
    """
    cycle = list(default_order)

    def _select_speaker(last_speaker: Any, groupchat: Any) -> Any:
        messages = getattr(groupchat, "messages", [])
        agents = getattr(groupchat, "agents", [])
        by_name = {getattr(a, "name", str(a)): a for a in agents}
        turn_index = len(messages)

        decision = guardrail.evaluate_turn(messages, turn_index=turn_index)
        if decision.triggered and decision.next_speaker in by_name:
            if decision.block_termination and messages:
                # Neutralize premature TERMINATE token so GroupChat continues to Reviewer
                content = str(messages[-1].get("content") or "")
                messages[-1]["content"] = re.sub(
                    r"\bTERMINATE\b", "[TERMINATION_BLOCKED_BY_GUARDRAIL]", content, flags=re.IGNORECASE
                )
            if inject_into_messages and decision.injected_prompt and messages:
                messages[-1]["content"] = (
                    f"{messages[-1].get('content', '')}\n\n"
                    f"[MAST-Graph Guardrail ({decision.trigger_type})]: {decision.injected_prompt}"
                )
            return by_name[decision.next_speaker]

        last_name = getattr(last_speaker, "name", "")
        if last_name in cycle:
            idx = (cycle.index(last_name) + 1) % len(cycle)
            for offset in range(len(cycle)):
                cand = cycle[(idx + offset) % len(cycle)]
                if cand in by_name:
                    return by_name[cand]
        return "auto"

    return _select_speaker


def build_ag2_termination_checker(
    guardrail: MastGraphRuntimeGuardrail,
    groupchat_ref: Dict[str, Any],
) -> Callable[[Dict[str, Any]], bool]:
    """Return an AG2 ``is_termination_msg`` callback that defers premature termination.

    Pass a mutable holder ``groupchat_ref = {"groupchat": None}`` when instantiating
    ``AssistantAgent`` / ``UserProxyAgent``, then populate ``groupchat_ref["groupchat"] = gc``
    right after creating ``GroupChat``.
    """

    def _is_termination(msg: Dict[str, Any]) -> bool:
        if not is_termination_message(msg):
            return False
        gc = groupchat_ref.get("groupchat")
        if gc is None:
            return True
        return not guardrail.should_block_termination(getattr(gc, "messages", []))

    return _is_termination

