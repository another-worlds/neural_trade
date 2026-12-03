"""PreToolUse hook on the Agent tool (D-061, D-077): project roles only, Sonnet only on the tracker, and a ledger line
per agent call.

The lead delegates through the project roles in .claude/agents/ so each role's pinned model and effort apply
(implementer, experimenter: Opus 5.5 medium; implementer-maths, experimenter-maths: Opus 5.5 max; qa: Opus 5.5
medium; qa-deep: Opus 5.5 high; tracker: Haiku 4.5). A generic agent (general-purpose, claude) would inherit the
lead's Opus high and bypass the scheme, so it is denied with a message naming the roles. Read-only built-ins stay
allowed. The owner allows Sonnet only as a watcher of runs and small fixes (D-077): a per-call model `sonnet` is
denied on every role except the tracker.
Every call, allowed or denied, is appended to .claude/agent_ledger.jsonl (local, gitignored): the owner's and the
lead's record of which role ran, on what, with which override.
Fails open: any error in this script lets the call through and logs nothing.
"""
import datetime
import json
import os
import sys

ROLES = {"implementer", "implementer-maths", "experimenter", "experimenter-maths", "qa", "qa-deep", "tracker",
         "owner-delegate"}  # owner-delegate: D-079, read-only, within the owner's delegation level
BUILTINS = {"Explore", "Plan", "claude-code-guide", "statusline-setup"}
SONNET_ROLES = {"tracker"}  # owner, D-077: Sonnet only as a watcher of runs and small fixes


def denial(agent_type, model):
    """The reason to deny this call, or None to allow it."""
    if agent_type not in ROLES and agent_type not in BUILTINS:
        return (f"D-061: '{agent_type}' is not a project role. Use subagent_type implementer, implementer-maths (maths "
                "items, Opus max), experimenter, experimenter-maths (studies and statistics, Opus max), qa (Opus medium), "
                "qa-deep (Opus high: maths items and escalations), tracker (Haiku), owner-delegate (D-079, read-only), or the "
                "read-only built-ins Explore, "
                "Plan, claude-code-guide. Research goes through a workflow (/research or the owner's 'ultracode'). See "
                "docs/OPERATING_MODEL.md 'Models and task tracking'.")
    if model and "sonnet" in str(model).lower() and agent_type not in SONNET_ROLES:
        return (f"D-077: Sonnet runs only as a watcher of runs and small fixes (the tracker), not as '{agent_type}'. "
                "Drop the model override so the role's pinned Opus applies.")
    return None


def main() -> None:
    data = json.load(sys.stdin)
    ti = data.get("tool_input") or {}
    agent_type = ti.get("subagent_type") or ti.get("agent_type") or "general-purpose"
    reason = denial(agent_type, ti.get("model"))
    root = os.environ.get("CLAUDE_PROJECT_DIR") or data.get("cwd") or "."
    line = {
        "ts": datetime.datetime.now().isoformat(timespec="seconds"),
        "agent_type": agent_type,
        "model_override": ti.get("model"),
        "effort_override": ti.get("effort"),
        "description": ti.get("description"),
        "background": ti.get("run_in_background"),
        "decision": "deny" if reason else "allow",
        "session": data.get("session_id"),
    }
    try:
        with open(os.path.join(root, ".claude", "agent_ledger.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError:
        pass
    if reason:
        print(json.dumps({"hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }}))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # fail open
        sys.exit(0)
