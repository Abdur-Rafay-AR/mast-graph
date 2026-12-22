"""Framework-specific execution trace parsers for MAST-Data.

Each parser converts a raw trajectory string into:
- ``events_A``: Agent-Only interaction events ``(sender, recipients, token_estimate)``
- ``events_AT``: Agent+Tool heterogeneous events augmenting agents with tool nodes
- ``declared_roles``: Set of declared/observed agent role identifiers
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Set, Tuple

Event = Tuple[str, List[str], int]
ParseResult = Tuple[List[Event], List[Event], Set[str]]


def _parse_chatdev(traj: str) -> ParseResult:
    """Parse ChatDev phase-segmented dialogue and tool-execution logs."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    declared_roles: Set[str] = set()

    known_roles = [
        "Chief Executive Officer",
        "Chief Product Officer",
        "Chief Technology Officer",
        "Programmer",
        "Code Reviewer",
        "Software Test Engineer",
        "Counselor",
    ]
    for rname in known_roles:
        if rname in traj:
            declared_roles.add(rname)

    pattern = re.compile(
        r"\[2025-[^\]]+\]\s+(?:"
        r"([^:\n]+):\s+\*\*([^<>\n\*]+)<->([^<>\n\*]+)\s+on\s*:\s*([^,\*\n]+),\s*turn\s*(\d+)\*\*(.*?)(?=\[2025-|\Z)"
        r"|([^:\n]+):\s+\*\*\[Start Chat\]\*\*"
        r"|\*\*\[(Update Codes|Execute Detail|Test Reports|Software Info)\]\*\*"
        r")",
        re.DOTALL,
    )
    last_initiator = None
    for match in pattern.finditer(traj):
        if match.group(1):
            spk = match.group(1).strip()
            role_a = match.group(2).strip()
            role_b = match.group(3).strip()
            body = match.group(6) or ""
            toks = max(15, len(body.split()))
            rec = role_b if spk == role_a else role_a
            if last_initiator and last_initiator != spk:
                events_a.append((last_initiator, [spk], 80))
                events_at.append((last_initiator, [spk], 80))
                last_initiator = None
            events_a.append((spk, [rec], toks))
            events_at.append((spk, [rec], toks))
        elif match.group(7):
            spk = match.group(7).strip()
            if spk != "System":
                last_initiator = spk
        elif match.group(8):
            ev_type = match.group(8)
            if ev_type == "Update Codes":
                events_at.append(("Programmer", ["Tool_CodeCompiler"], 90))
                events_at.append(("Tool_CodeCompiler", ["Programmer"], 60))
            elif ev_type in ("Execute Detail", "Test Reports"):
                events_at.append(("Software Test Engineer", ["Tool_TestExecutor"], 100))
                events_at.append(("Tool_TestExecutor", ["Software Test Engineer"], 120))
    return events_a, events_at, declared_roles


def _parse_metagpt(traj: str) -> ParseResult:
    """Parse MetaGPT publish-subscribe blocks and internal code/test repair turns."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    declared_roles: Set[str] = {"Human", "SimpleCoder", "SimpleTester", "SimpleReviewer"}

    blocks = traj.split("--------------------------------------------------------------------------------")
    prev_spk = "Human"
    for blk in blocks:
        if "FROM: Human TO:" in blk:
            recipients = ["SimpleCoder", "SimpleTester", "SimpleReviewer"]
            events_a.append(("Human", recipients, 100))
            events_at.append(("Human", recipients, 100))
            prev_spk = "Human"
            continue

        m_nm = re.search(r"NEW MESSAGES:\s*\n+([A-Za-z_][A-Za-z0-9_]*):", blk)
        if not m_nm:
            continue

        spk = m_nm.group(1).strip()
        toks = max(10, len(blk.split()))
        if spk == "SimpleCoder":
            rec = "SimpleTester"
        elif spk == "SimpleTester":
            rec = "SimpleReviewer"
        elif spk == "SimpleReviewer":
            rec = "SimpleTester" if "test" in blk.lower() else "SimpleCoder"
        else:
            rec = prev_spk

        events_a.append((spk, [rec], toks))
        events_at.append((spk, [rec], toks))

        sub_turns = re.findall(r"\n(User|Assistant):", blk)
        for st in sub_turns:
            if "Tester" in spk:
                tool_n = "Tool_PytestRunner"
            elif "Reviewer" in spk:
                tool_n = "Tool_CodeAnalyzer"
            else:
                tool_n = "Tool_CodeSynthesizer"
            if st == "User":
                events_at.append((tool_n, [spk], 60))
            else:
                events_at.append((spk, [tool_n], toks // max(1, len(sub_turns))))

        if not sub_turns and ("```python" in blk or "def " in blk or "assert " in blk):
            tool_node = "Tool_PytestRunner" if "Tester" in spk else "Tool_CodeSynthesizer"
            events_at.append((spk, [tool_node], toks // 2))
            events_at.append((tool_node, [spk], 50))
        prev_spk = spk
    return events_a, events_at, declared_roles


def _parse_magentic(traj: str) -> ParseResult:
    """Parse Magentic-One orchestrator-ledger trajectories and web/shell tool calls."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    valid_agents = {
        "WebSurfer",
        "FileSurfer",
        "Coder",
        "ComputerTerminal",
        "MagenticOneOrchestrator",
        "user",
    }
    declared_roles: Set[str] = {r for r in valid_agents if r in traj}

    parts = re.split(r"-{8,}\s*([A-Za-z0-9_]+)\s*-{8,}", traj)
    speakers = [parts[idx].strip() for idx in range(1, len(parts) - 1, 2)]
    contents = [parts[idx + 1] for idx in range(1, len(parts) - 1, 2)]

    for idx, (spk, cnt) in enumerate(zip(speakers, contents)):
        toks = max(10, len(cnt.split()))
        next_spk = speakers[idx + 1] if idx + 1 < len(speakers) else "MagenticOneOrchestrator"
        delegated = list(dict.fromkeys(re.findall(r"-\s*\*\*([A-Za-z0-9_]+)\*\*:", cnt)))
        delegated = [d for d in delegated if d in valid_agents and d != spk]
        recs = delegated if delegated else ([next_spk] if next_spk != spk else ["MagenticOneOrchestrator"])
        events_a.append((spk, recs, toks))
        events_at.append((spk, recs, toks))

        if spk == "WebSurfer" or "http" in cnt or "search" in cnt.lower():
            events_at.append((spk, ["Tool_WebBrowser"], toks // 2))
            events_at.append(("Tool_WebBrowser", [spk], 80))
        if spk in ("Coder", "ComputerTerminal") or "```python" in cnt or "```sh" in cnt:
            events_at.append((spk, ["Tool_CodeTerminal"], toks // 2))
            events_at.append(("Tool_CodeTerminal", [spk], 60))
    return events_a, events_at, declared_roles


def _parse_ag2(traj: str) -> ParseResult:
    """Parse AG2 / AutoGen dictionary-serialized or YAML group-chat trajectories."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    declared_roles: Set[str] = set()

    dict_matches = list(re.finditer(r"'role':\s*'([^']+)',\s*'name':\s*'([^']+)'", traj))
    if dict_matches:
        prev_pos = 0
        turn_list = []
        for m in dict_matches:
            seg = traj[prev_pos : m.start()]
            prev_pos = m.end()
            spk = m.group(2).strip()
            turn_list.append((spk, seg))
            declared_roles.add(spk)
        for rname in ["Agent_Code_Executor", "Agent_Problem_Solver", "Agent_Verifier", "chat_manager"]:
            if rname in traj:
                declared_roles.add(rname)

        all_agents = list(dict.fromkeys(s for s, _ in turn_list if s != "chat_manager"))
        for idx, (spk, seg) in enumerate(turn_list):
            toks = max(5, len(seg.split()))
            if spk == "chat_manager" and idx <= 1 and len(all_agents) > 1:
                recs = [a for a in all_agents if a != spk]
            else:
                m_sug = re.search(r"SUGGESTED NEXT SPEAKER:\s*([A-Za-z0-9_]+)", seg)
                if m_sug and m_sug.group(1) != spk:
                    recs = [m_sug.group(1).strip()]
                elif idx + 1 < len(turn_list):
                    recs = [turn_list[idx + 1][0]]
                else:
                    recs = [turn_list[idx - 1][0]] if idx > 0 else ["assistant"]
            events_a.append((spk, recs, toks))
            events_at.append((spk, recs, toks))
            if "```python" in seg or "execute" in seg.lower() or "Code_Executor" in spk:
                events_at.append((spk, ["Tool_PythonInterpreter"], toks // 2))
                events_at.append(("Tool_PythonInterpreter", [spk], 40))
    else:
        declared_roles.update(["mathproxyagent", "assistant"])
        yaml_matches = list(
            re.finditer(r"content:\s*(.*?)\s*role:\s*([^\n]+)\s*\n\s*name:\s*([^\n]+)", traj, re.DOTALL)
        )
        for idx, m in enumerate(yaml_matches):
            seg = m.group(1)
            spk = m.group(3).strip()
            toks = max(5, len(seg.split()))
            next_spk = (
                yaml_matches[idx + 1].group(3).strip()
                if idx + 1 < len(yaml_matches)
                else ("assistant" if spk != "assistant" else "mathproxyagent")
            )
            events_a.append((spk, [next_spk], toks))
            events_at.append((spk, [next_spk], toks))
            if "```python" in seg or "sympy" in seg or "print(" in seg:
                events_at.append((spk, ["Tool_PythonInterpreter"], toks // 2))
                events_at.append(("Tool_PythonInterpreter", [spk], 35))
    return events_a, events_at, declared_roles


def _parse_appworld(traj: str) -> ParseResult:
    """Parse AppWorld multi-app supervisor logs and REST API invocations."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    declared_roles: Set[str] = {"Supervisor"}
    cur_spk = "Supervisor"

    for line in traj.splitlines():
        ls = line.strip()
        m_resp = re.match(r"Response from ([A-Za-z0-9_ ]+) Agent", ls)
        m_msg = re.match(r"Message to ([A-Za-z0-9_ ]+) Agent", ls)
        m_rep = re.match(r"Reply from ([A-Za-z0-9_ ]+) Agent to ([A-Za-z0-9_ ]+)", ls)
        m_send = re.search(r"send_message\(app_name=['\"]([^'\"]+)['\"]", ls)
        m_api = re.search(r"apis\.([a-z0-9_]+)\.([a-z0-9_]+)", ls)

        if m_resp:
            cur_spk = m_resp.group(1).strip()
            declared_roles.add(cur_spk)
        elif m_send:
            target = m_send.group(1).strip()
            declared_roles.add(target)
            events_a.append((cur_spk, [target], 60))
            events_at.append((cur_spk, [target], 60))
        elif m_msg:
            target = m_msg.group(1).strip()
            declared_roles.add(target)
            if target != cur_spk:
                events_a.append((cur_spk, [target], 50))
                events_at.append((cur_spk, [target], 50))
                cur_spk = target
        elif m_rep:
            s_ag, r_ag = m_rep.group(1).strip(), m_rep.group(2).strip()
            declared_roles.update([s_ag, r_ag])
            events_a.append((s_ag, [r_ag], 70))
            events_at.append((s_ag, [r_ag], 70))
            cur_spk = r_ag
        elif m_api:
            app_domain = m_api.group(1).strip()
            app_tool = f"Tool_{app_domain}_{m_api.group(2)}"
            events_at.append((cur_spk, [app_tool], 40))
            events_at.append((app_tool, [cur_spk], 45))
    return events_a, events_at, declared_roles


def _parse_hyperagent(traj: str) -> ParseResult:
    """Parse HyperAgent planner-intern delegation and inner environment logs."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    declared_roles: Set[str] = {"Planner", "Navigator", "Editor", "Executor"}

    for line in traj.splitlines():
        ls = line.strip()
        if "Planner's Response:" in ls:
            toks = max(10, len(ls.split()))
            events_a.append(("Planner", ["Navigator"], toks))
            events_at.append(("Planner", ["Navigator"], toks))
        elif "Intern Name:" in ls:
            intern = ls.split("Intern Name:")[-1].strip().split()[-1]
            events_a.append(("Planner", [intern], 40))
            events_at.append(("Planner", [intern], 40))
        elif "Inner-" in ls and "-Assistant's Response:" in ls:
            m_in = re.search(r"Inner-([A-Za-z]+)-Assistant's Response:\s*(.*)", ls)
            if m_in:
                role = m_in.group(1).strip()
                body = m_in.group(2)
                toks = max(10, len(body.split()))
                if body.startswith("Observation:"):
                    events_at.append((f"Tool_{role}Env", [role], toks))
                    events_a.append((role, [role], toks // 2))
                else:
                    events_at.append((role, [f"Tool_{role}Env"], toks))
        elif "->Planner:" in ls:
            m_ret = re.search(r"INFO\s*-\s*([A-Za-z]+)->Planner:\s*(.*)", ls)
            if m_ret:
                role = m_ret.group(1).strip()
                toks = max(10, len(m_ret.group(2).split()))
                events_a.append((role, ["Planner"], toks))
                events_at.append((role, ["Planner"], toks))
    return events_a, events_at, declared_roles


def _parse_openmanus(traj: str) -> ParseResult:
    """Parse OpenManus planning-flow and tool-execution logs."""
    events_a: List[Event] = []
    events_at: List[Event] = []
    declared_roles: Set[str] = {"User", "PlanningFlow", "Manus"}

    for line in traj.splitlines():
        if "_create_initial_plan" in line and "Creating initial plan" in line:
            events_a.append(("User", ["PlanningFlow"], 50))
            events_at.append(("User", ["PlanningFlow"], 50))
        elif "_create_initial_plan" in line and "Plan creation result" in line:
            events_a.append(("PlanningFlow", ["Manus"], 120))
            events_at.append(("PlanningFlow", ["Manus"], 120))
        elif "app.agent.base:run" in line and "Executing step" in line:
            events_a.append(("PlanningFlow", ["Manus"], 30))
            events_at.append(("PlanningFlow", ["Manus"], 30))
        elif "Activating tool:" in line:
            m_t = re.search(r"Activating tool:\s*'([^']+)'", line)
            tname = m_t.group(1) if m_t else "tool"
            events_a.append(("Manus", ["PlanningFlow"], 60))
            events_at.append(("Manus", [f"Tool_{tname}"], 60))
        elif "completed its mission!" in line:
            m_t = re.search(r"Tool\s+'([^']+)'\s+completed", line)
            tname = m_t.group(1) if m_t else "tool"
            events_a.append(("PlanningFlow", ["Manus"], 80))
            events_at.append((f"Tool_{tname}", ["Manus"], 80))
        elif "Plan status:" in line or "finalizes" in line.lower():
            events_a.append(("Manus", ["PlanningFlow"], 40))
            events_at.append(("Manus", ["PlanningFlow"], 40))
    return events_a, events_at, declared_roles


FRAMEWORK_PARSERS: Dict[str, Callable[[str], ParseResult]] = {
    "ChatDev": _parse_chatdev,
    "MetaGPT": _parse_metagpt,
    "Magentic": _parse_magentic,
    "AG2": _parse_ag2,
    "AppWorld": _parse_appworld,
    "HyperAgent": _parse_hyperagent,
    "OpenManus": _parse_openmanus,
}


def parse_trace_events(mas_name: str, traj: str) -> ParseResult:
    """Parse a raw execution trajectory into Agent-Only and Agent+Tool event sequences.

    Parameters
    ----------
    mas_name:
        Framework name (one of ``FRAMEWORK_PARSERS`` keys).
    traj:
        Raw trajectory text from ``MAD_full_dataset.json``.
    """
    if not traj or not isinstance(traj, str) or not traj.strip():
        return [], [], set()
    parser = FRAMEWORK_PARSERS.get(mas_name)
    if parser is None:
        return [], [], set()
    return parser(traj)
