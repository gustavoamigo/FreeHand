"""Context window: from the model list (cached) or the built-in table, in the status line and bar; overflow."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler

import pytest

from fakes import FakeAuth, FakeResponses, call, developer_texts, say, load_runtime, make_session, send_json, transcript
from freehand import session, ui
from test_runtime import serve


def test_the_model_sees_the_window_in_its_status_line(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, context_window=500000)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status = [t for t in developer_texts(transcript(h)) if "[harness] turn 1" in t][0]
    assert "context 1,000 tokens (0% of the 500,000-token limit) |" in status
    # below the hint threshold: the usual ending, not the reminder
    assert status.endswith(" min elapsed | decide whether your context needs pruning or reorganizing")


def test_benchmark_sessions_without_a_window_keep_the_old_status_line(tmp_path):
    srv = FakeResponses([[call("bash", 1, command="true")], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url)
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    status = [t for t in developer_texts(transcript(h)) if "[harness] turn 1" in t][0]
    assert "context 1,000 tokens |" in status


def test_new_sessions_take_the_window_from_the_cache_then_the_table(tmp_path, monkeypatch):
    d = session.create(tmp_path, interactive=True, overrides={"model": "gpt-6-astra"})
    assert json.loads((d / "config.json").read_text())["context_window"] == 272000
    fake = FakeAuth()
    try:
        session.refresh_models("t", fake.url + "/v1")           # the fake lists gpt-6.1-sol without a window
    finally:
        fake.close()
    cache = json.loads((session.auth.home() / "models.json").read_text())
    assert "gpt-6.1-sol" in cache["models"] and cache["fetched"] > 0
    cache["models"]["gpt-6.1-sol"]["context_window"] = 123456
    (session.auth.home() / "models.json").write_text(json.dumps(cache))
    d2 = session.create(tmp_path, interactive=True, overrides={"model": "gpt-6.1-sol"})
    assert json.loads((d2 / "config.json").read_text())["context_window"] == 123456
    assert session.context_window("unknown-model") is None


def test_an_overflow_ends_the_turn_as_context_full(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            send_json(self, 400, {"error": {"code": "context_length_exceeded", "type": "invalid_request_error",
                                            "message": "Your input exceeds the context window of this model."}})

    server, url = serve(Handler)
    try:
        h = make_session(tmp_path, url, context_window=272000)
        agent = load_runtime(h).Agent(h)
        agent.start()
        status, summary = agent.submit("hello")
    finally:
        server.shutdown()
        server.server_close()
    assert status == "context_full" and "272,000" in summary


def test_status_bar_shows_used_over_window(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:1", context_window=500000, model="gpt-6.1-sol")
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.meta["last_context_tokens"] = 450000
    assert "context 450.0K/500.0K (90%)" in ui.status_text(agent)


def test_every_current_claude_model_through_a_gateway_has_its_window():
    # a model without a window has no context meter, and the model is never told how full its context is
    for name in ("claude-sonnet-4-6", "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-8", "claude-haiku-5-5"):
        assert session.context_window(f"gw-anthropic-{name}") == 1000000, name
    assert session.context_window("gw-anthropic-claude-haiku-4-5") == 200000


def test_every_claude_or_gpt_model_with_a_window_has_a_price():
    # The two tables are kept by hand; a model in one and not the other showed no cost (sonnet-4-6 did)
    from freehand.runtime import agent
    missing = [m for m in session.CONTEXT_WINDOWS if m.startswith(("claude-", "gpt-")) and m not in agent.PRICING]
    assert not missing, missing


def status_lines(tmp_path, tokens, **config):
    """The status line after each turn at these context sizes, one turn apart, as run_turn makes it."""
    h = make_session(tmp_path, "http://127.0.0.1:9", context_window=262_144, **config)
    agent = load_runtime(h).Agent(h)
    agent.start()
    lines = {}
    for n in tokens:
        agent.meta["turn"] += 1
        agent.meta["last_context_tokens"] = n
        agent.update_context_hint()
        lines[n] = agent.status_line()
    return lines


def test_from_a_quarter_of_the_window_the_status_line_says_pruning_would_help(tmp_path):
    lines = status_lines(tmp_path, (65_000, 65_536))
    assert "context 65,000 tokens (24% of the 262,144-token limit)" in lines[65_000]
    assert lines[65_000].endswith(" min elapsed | decide whether your context needs pruning or reorganizing")
    assert "(25% of the 262,144-token limit)" in lines[65_536]
    assert lines[65_536].endswith(" min elapsed | context over 25%: pruning would help you stay more focused and do "
                                  "better work")
    assert "(99% of the 262,144-token limit)" in status_lines(tmp_path / "b", (261_000,))[261_000]   # rounded down


@pytest.mark.parametrize("percent,tokens,hinted", [(50, 130_000, False), (50, 131_072, True), (100, 261_000, False),
                                                       (100, 300_000, False)])
def test_the_hint_threshold_is_a_setting_and_100_turns_it_off(tmp_path, percent, tokens, hinted):
    line = status_lines(tmp_path, (tokens,), context_hint_percent=percent)[tokens]
    assert line.endswith(f"context over {percent}%: pruning would help you stay more focused and do better work") == hinted
    assert hinted or line.endswith(" | decide whether your context needs pruning or reorganizing")


@pytest.mark.parametrize("value", [0, 101, 2.5, "25", True])
def test_an_invalid_hint_threshold_keeps_the_previous_settings(tmp_path, value):
    h = make_session(tmp_path, "http://127.0.0.1:9", context_window=262_144, context_hint_percent=value)
    agent = load_runtime(h).Agent(h)
    agent.start()
    assert any("context_hint_percent must be a whole number from 1 to 100" in n for n in agent.notes)
