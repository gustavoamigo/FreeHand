"""The sparse reminder that pruning would help at the end of the status line, and the off-by-default experiment that masks
old tool output before each request."""
from __future__ import annotations

import importlib
import importlib.util
import json
import logging
import sys
import types
from pathlib import Path

import pytest

from fakes import FakeResponses, call, developer_texts, load_runtime, make_session, say, transcript

WINDOW = 262_144            # 25% = 65,536 tokens


def journal(h, kind):
    lines = (h / "log" / "journal.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["kind"] == kind]


def agent_at(tmp_path, **config):
    h = make_session(tmp_path, "http://127.0.0.1:9", **{"context_window": WINDOW, **config})
    agent = load_runtime(h).Agent(h)
    agent.start()
    return h, agent


def turn(agent, tokens):
    """One turn's end as run_turn does it: the hint decided once, then the status line (twice: note and log)."""
    agent.meta["turn"] += 1
    agent.meta["last_context_tokens"] = tokens
    agent.update_context_hint()
    line = agent.status_line()
    assert agent.status_line() == line
    return line


CUE = " min elapsed | decide whether your context needs pruning or reorganizing"


def hinted(line):
    return line.endswith("%: pruning would help you stay more focused and do better work")


# ---- the reminder ----------------------------------------------------------------------------------------------- #
def test_below_the_threshold_the_status_line_names_the_decision(tmp_path):
    _, agent = agent_at(tmp_path)
    line = turn(agent, 65_000)
    assert line.startswith("[harness] turn 1 | context 65,000 tokens (24% of the 262,144-token limit) | total in ")
    assert line.endswith(CUE)


def test_the_first_reminder_comes_at_the_crossing(tmp_path):
    h, agent = agent_at(tmp_path)
    assert not hinted(turn(agent, 60_000))
    line = turn(agent, 70_000)
    assert line.endswith(" min elapsed | context over 25%: pruning would help you stay more focused and do better work")
    assert [(r["turn"], r["context_tokens"], r["percent"]) for r in journal(h, "context_hint")] == [(2, 70_000, 26)]


def test_a_second_reminder_needs_both_growth_and_turns(tmp_path):
    h, agent = agent_at(tmp_path)
    assert hinted(turn(agent, 70_000))           # turn 1
    between = turn(agent, 80_000)                # +10K, but 1 turn
    assert not hinted(between) and between.endswith(CUE)     # past the threshold, between reminders: the usual ending
    assert not hinted(turn(agent, 74_000))       # 2 turns, but +4K
    assert hinted(turn(agent, 75_000))           # +5K and 3 turns
    assert not hinted(turn(agent, 90_000))       # +15K, 1 turn since the last
    assert [r["turn"] for r in journal(h, "context_hint")] == [1, 4]


def test_both_spacings_are_settings(tmp_path):
    _, agent = agent_at(tmp_path, context_hint_tokens=0, context_hint_turns=1)
    assert [hinted(turn(agent, 70_000)) for _ in range(3)] == [True, True, True]


def test_falling_below_the_threshold_resets_the_reminder(tmp_path):
    _, agent = agent_at(tmp_path)
    assert hinted(turn(agent, 70_000))
    assert not hinted(turn(agent, 40_000))       # pruned
    assert hinted(turn(agent, 66_000))           # crossing again: reminded at once, without +5K or 2 turns


def test_growth_counts_from_the_smaller_context_after_a_partial_prune(tmp_path):
    _, agent = agent_at(tmp_path)
    assert hinted(turn(agent, 100_000))
    assert not hinted(turn(agent, 70_000))       # pruned, still above 25%
    assert hinted(turn(agent, 75_000))           # +5K from 70K, 2 turns since the last


def test_the_spacing_survives_a_restart(tmp_path):
    h, agent = agent_at(tmp_path)
    assert hinted(turn(agent, 70_000))
    agent.save_meta()
    again = load_runtime(h).Agent(h)
    again.start()
    assert not hinted(turn(again, 80_000))       # 1 turn since the reminder before the restart
    assert hinted(turn(again, 80_000))


def test_no_reminder_without_a_window(tmp_path):
    h, agent = agent_at(tmp_path, context_window=None)
    line = turn(agent, 200_000)
    assert "context 200,000 tokens | total in " in line and line.endswith(CUE)
    assert not (h / "log" / "journal.jsonl").exists() or not journal(h, "context_hint")


def test_a_run_writes_the_reminder_once_per_reminded_turn(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [call("bash", 2, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, context_window=2000)       # 1,000 tokens: 50%
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status = [t for t in developer_texts(transcript(h)) if t.startswith("[harness] turn")]
    assert [hinted(t) for t in status] == [True, False, False]
    assert status[0].endswith(" | context over 25%: pruning would help you stay more focused and do better work")
    assert [r["turn"] for r in journal(h, "context_hint")] == [1]
    assert "pruning would help" in (h / "log" / "harness.log").read_text()


@pytest.mark.parametrize("key", ["context_hint_tokens", "context_hint_turns", "context_mask_keep_tokens"])
@pytest.mark.parametrize("value", [-1, 2.5, "5", True, None])
def test_an_invalid_spacing_keeps_the_previous_settings(tmp_path, key, value):
    _, agent = agent_at(tmp_path, **{key: value})
    assert any(f"{key} must be a whole number of 0 or more" in n for n in agent.notes)


def test_an_invalid_mask_switch_keeps_the_previous_settings(tmp_path):
    _, agent = agent_at(tmp_path, context_mask_every_turn="yes")
    assert any("context_mask_every_turn must be true or false" in n for n in agent.notes)
    assert agent.cfg["context_mask_every_turn"] is False


# ---- masking ---------------------------------------------------------------------------------------------------- #
LONG = "first line of the old output\n" + "x" * 2000
STUB = "[harness: output masked to save context: first line of the old output]"
RECENT = "recent line\n" + "y" * 2000       # about 500 tokens: keep_tokens=400 keeps only this one


def responses_items(mod):
    return [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
        {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c1", "output": LONG},
        {"type": "function_call", "call_id": "c2", "name": "bash", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c2", "output": "short"},
        {"type": "function_call", "call_id": "c3", "name": "bash", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c3", "output": mod.MASK_PREFIX + "earlier]" + "z" * 500},
        {"type": "function_call", "call_id": "c4", "name": "bash", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c4", "output": RECENT},
    ]


def test_masking_responses_items(tmp_path):
    mod = load_runtime(tmp_path / "s")
    items = responses_items(mod)
    calls = [dict(i) for i in items if i["type"] == "function_call"]
    done = mod.mask_tool_results(items, 400)
    assert done == {"masked": 1, "chars_before": len(LONG), "chars_after": len(STUB), "first_index": 2}
    assert [i.get("output") for i in items if i["type"] == "function_call_output"] == [
        STUB, "short", mod.MASK_PREFIX + "earlier]" + "z" * 500, RECENT]
    assert [i for i in items if i["type"] == "function_call"] == calls
    assert [i["call_id"] for i in items if i["type"] == "function_call_output"] == ["c1", "c2", "c3", "c4"]
    assert mod.mask_tool_results(items, 400) is None                     # idempotent


def test_a_large_budget_masks_nothing(tmp_path):
    mod = load_runtime(tmp_path / "s")
    items = responses_items(mod)
    before = json.dumps(items)
    assert mod.mask_tool_results(items, 100_000) is None and json.dumps(items) == before


def test_masking_chat_completions_items(tmp_path):
    mod = load_runtime(tmp_path / "s")
    items = [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "\n\n  " + LONG},
        {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": "a" * 130 + "\n" + "b" * 500}]},
        {"role": "user", "content": "[harness] turn 1"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c3", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c3", "content": RECENT},
    ]
    done = mod.mask_tool_results(items, 400)
    assert done["masked"] == 2 and done["first_index"] == 2
    assert items[2]["content"] == STUB                                   # the first line that has text
    assert items[3]["content"] == [{"type": "text", "text": mod.MASK_PREFIX + "a" * 120 + "]"}]
    assert items[6]["content"] == RECENT and items[4]["content"] == "[harness] turn 1"
    assert [c["id"] for c in items[1]["tool_calls"]] == ["c1", "c2"]


def test_masking_messages_items(tmp_path):
    mod = load_runtime(tmp_path / "s")
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    items = [
        {"role": "user", "content": [{"type": "text", "text": "task"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}},
                                          {"type": "tool_use", "id": "t2", "name": "bash", "input": {}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": LONG},
            {"type": "tool_result", "tool_use_id": "t2", "content": [{"type": "text", "text": LONG}, image]},
            {"type": "text", "text": "[harness] turn 1 " + "n" * 600}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t3", "name": "bash", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t3", "content": RECENT}]},
    ]
    done = mod.mask_tool_results(items, 400)
    assert done["masked"] == 2 and done["first_index"] == 2
    results = items[2]["content"]
    assert results[0] == {"type": "tool_result", "tool_use_id": "t1", "content": STUB}
    assert results[1]["content"] == [{"type": "text", "text": STUB}, image]          # the image part stays
    assert results[2]["text"].startswith("[harness] turn 1 ")                        # a note is not a tool result
    assert items[4]["content"][0]["content"] == RECENT
    assert [b["id"] for b in items[1]["content"]] == ["t1", "t2"]
    assert mod.mask_tool_results(items, 400) is None



@pytest.mark.parametrize("fmt", ["responses", "chat", "messages"])
def test_the_results_of_the_calls_just_made_are_never_masked(tmp_path, fmt):
    # Two ~10K-token outputs from one turn, then a large note: none of it has reached the model yet. Once the model
    # has replied to them they are masked like any old output.
    mod = load_runtime(tmp_path / "s")
    big = "head\n" + "x" * 40_000
    note = "[harness] note " + "n" * 40_000
    if fmt == "responses":
        items = [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]},
                 {"type": "reasoning", "id": "r1", "summary": []},
                 {"type": "function_call", "call_id": "c1", "name": "bash", "arguments": "{}"},
                 {"type": "function_call", "call_id": "c2", "name": "bash", "arguments": "{}"},
                 {"type": "function_call_output", "call_id": "c1", "output": big},
                 {"type": "function_call_output", "call_id": "c2", "output": big},
                 {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": note}]}]
        reply = [{"type": "function_call", "call_id": "c3", "name": "bash", "arguments": "{}"},
                 {"type": "function_call_output", "call_id": "c3", "output": "short"}]
    elif fmt == "chat":
        items = [{"role": "user", "content": "task"},
                 {"role": "assistant", "content": None, "tool_calls": [
                     {"id": c, "type": "function", "function": {"name": "bash", "arguments": "{}"}}
                     for c in ("c1", "c2")]},
                 {"role": "tool", "tool_call_id": "c1", "content": big},
                 {"role": "tool", "tool_call_id": "c2", "content": big},
                 {"role": "user", "content": note}]
        reply = [{"role": "assistant", "content": "next"}, {"role": "user", "content": "go on"}]
    else:
        items = [{"role": "user", "content": [{"type": "text", "text": "task"}]},
                 {"role": "assistant", "content": [{"type": "tool_use", "id": c, "name": "bash", "input": {}}
                                                   for c in ("c1", "c2")]},
                 # one user item per result, as the Messages provider's tool_result() makes them
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": big}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c2", "content": big}]},
                 {"role": "user", "content": [{"type": "text", "text": note}]}]
        reply = [{"role": "assistant", "content": [{"type": "text", "text": "next"}]},
                 {"role": "user", "content": [{"type": "text", "text": "go on"}]}]
    before = json.dumps(items)
    assert mod.mask_tool_results(items, 8000) is None and json.dumps(items) == before
    items += reply
    done = mod.mask_tool_results(items, 0)
    assert done["masked"] == 2 and "head]" in json.dumps(items) and "x" * 1000 not in json.dumps(items)


def test_without_a_reply_from_the_model_nothing_is_masked(tmp_path):
    mod = load_runtime(tmp_path / "s")
    items = [{"type": "function_call_output", "call_id": "c1", "output": LONG}]
    assert mod.mask_tool_results(items, 0) is None


def masked_run(tmp_path, **config):
    long = "python3 -c \"print('head of output'); print('x' * 2000)\""
    srv = FakeResponses([[call("bash", 1, command=long)], [call("bash", 2, command="echo short")],
                         [call("bash", 3, command=long)], [say("ok")]])
    try:
        # without the login profile, which can print a banner above the output on some machines
        h = make_session(tmp_path, srv.url, bash_profile=False, **config)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    return h, srv


def test_masking_is_off_by_default(tmp_path):
    h, srv = masked_run(tmp_path, context_mask_keep_tokens=0)
    assert "masked to save context" not in json.dumps(transcript(h))
    assert not journal(h, "context_mask")


def test_masking_before_each_request(tmp_path):
    h, srv = masked_run(tmp_path, context_mask_every_turn=True, context_mask_keep_tokens=200)
    stub = "[harness: output masked to save context: head of output]"
    outputs = lambda items: [i["output"] for i in items if i.get("type") == "function_call_output"]  # noqa: E731
    sent = srv.requests[-1]["input"]
    assert outputs(sent)[0] == stub and outputs(sent)[1].startswith("short\n")
    assert outputs(sent)[2].startswith("head of output")                 # the newest output is kept
    assert outputs(transcript(h)) == outputs(sent)                       # transcript.json is what was sent
    events = journal(h, "context_mask")
    # Before turn 3's request only a short output came after the first one, so it was still among the newest 200.
    assert [(e["turn"], e["masked"], e["chars_after"]) for e in events] == [(4, 1, len(stub))]
    assert events[0]["chars_before"] > 2000 and isinstance(events[0]["first_index"], int)
    assert transcript(h)[events[0]["first_index"]]["output"] == stub


# ---- Harbor ------------------------------------------------------------------------------------------------------ #
def test_the_harbor_adapter_takes_the_four_settings(monkeypatch):
    # Harbor is not a dependency (it needs Python 3.12); stand-ins for the three names the adapter imports are enough
    # to run its _config.
    for name in ("harbor", "harbor.agents", "harbor.agents.base", "harbor.environments", "harbor.environments.base",
                 "harbor.models", "harbor.models.agent", "harbor.models.agent.context"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    for module, attr in (("harbor.agents.base", "BaseAgent"), ("harbor.environments.base", "BaseEnvironment"),
                         ("harbor.models.agent.context", "AgentContext")):
        if not hasattr(sys.modules[module], attr):
            monkeypatch.setattr(sys.modules[module], attr, type(attr, (), {}), raising=False)
    # Loaded under a private name and kept out of sys.modules: a stub-based freehand.integrations.harbor left behind
    # would be what a later test gets where the real harbor is installed.
    path = Path(importlib.import_module("freehand.integrations").__file__).parent / "harbor.py"
    spec = importlib.util.spec_from_file_location("_harbor_adapter_on_stubs", path)
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    agent = object.__new__(adapter.FreehandAgent)
    agent.model_name = "gw/fake"
    agent.logger = logging.getLogger("test")
    agent.overrides = {"context_hint_tokens": "3000", "context_hint_turns": "4", "context_hint_percent": "30",
                       "context_mask_every_turn": "true", "context_mask_keep_tokens": "12000"}
    cfg = agent._config()
    assert (cfg["context_hint_tokens"], cfg["context_hint_turns"], cfg["context_hint_percent"]) == (3000, 4, 30)
    assert cfg["context_mask_every_turn"] is True and cfg["context_mask_keep_tokens"] == 12000
    agent.overrides = {}
    cfg = agent._config()
    assert (cfg["context_hint_tokens"], cfg["context_hint_turns"]) == (5000, 2)
    assert cfg["context_mask_every_turn"] is False and cfg["context_mask_keep_tokens"] == 8000
