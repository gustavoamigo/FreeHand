"""bash_profile: false runs commands without the person's profile, so nothing it prints reaches the model."""
from __future__ import annotations

import json

import pytest

from fakes import FakeResponses, call, load_runtime, make_session, say
from freehand import inputs, session

PROFILE_BANNER = "Setting up SDK environment"


@pytest.fixture
def noisy_home(tmp_path, monkeypatch):
    """A home whose profile prints a banner, as an SDK's setup script does."""
    home = tmp_path / "home"
    home.mkdir()
    for name in (".bash_profile", ".bashrc", ".profile"):
        (home / name).write_text(f'echo "{PROFILE_BANNER}"\nexport FROM_PROFILE=1\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("FROM_PARENT", "1")
    return home


def tool_output(h):
    out = sorted((h / "log" / "outputs").glob("t*_c1.txt"))[0]
    return out.read_text()


@pytest.mark.parametrize("profile", [True, False])
def test_the_setting_decides_whether_the_profile_runs_and_the_model_is_told_which(tmp_path, noisy_home, profile):
    srv = FakeResponses([[call("bash", 1, command='echo "parent=$FROM_PARENT profile=$FROM_PROFILE"')], [say("ok")]])
    try:
        h = make_session(tmp_path, srv.url, bash_profile=profile)
        agent = load_runtime(h).Agent(h)
        assert agent.run() == 0
    finally:
        srv.close()
    shown = tool_output(h)
    assert "parent=1" in shown                                 # the environment Freehand runs in is inherited
    assert (PROFILE_BANNER in shown) == profile
    assert ("profile=1" in shown) == profile
    label = "bash -lc" if profile else "bash --noprofile --norc -c"
    assert f"Run a bash command ({label})" in srv.requests[0]["tools"][0]["description"]
    assert f"commands run in {label}" in session.environment(tmp_path, profile)


@pytest.mark.parametrize("profile", [True, False])
def test_the_persons_own_command_follows_the_setting(tmp_path, noisy_home, profile):
    rc, output = inputs.run_shell("echo done", tmp_path, profile=profile)
    assert rc == 0 and "done" in output
    assert (PROFILE_BANNER in output) == profile


def test_new_sessions_take_the_setting_from_the_persons_config(tmp_path, monkeypatch):
    assert "bash_profile" in session.USER_SETTINGS


@pytest.mark.parametrize("value", ["false", 0, None])
def test_a_setting_that_is_not_true_or_false_keeps_the_previous_settings(tmp_path, value):
    h = make_session(tmp_path, "http://127.0.0.1:9", bash_profile=value)
    agent = load_runtime(h).Agent(h)
    agent.start()
    assert any("bash_profile must be true or false" in n for n in agent.notes)
    assert json.loads((h / "config.json").read_text())["bash_profile"] == value
