"""Viewing an image by adding it to transcript.json: the image is stored as it was when added, and it arrives after the
turn that asked for it."""
from __future__ import annotations

import base64
import json

import pytest

from fakes import load_runtime, make_session, transcript

PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(32))
FIRST = {"role": "user", "content": "Build the game."}
TAIL = [{"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "screenshot saved"}]


def image_part(shape, url):
    return {"chat": {"type": "image_url", "image_url": {"url": url}},
            "chat-string": {"type": "image_url", "image_url": url},
            "responses": {"type": "input_image", "image_url": url},
            "messages": {"type": "image", "source": {"type": "url", "url": url}}}[shape]


def payload(part):
    if part["type"] == "image":
        assert part["source"]["type"] == "base64" and part["source"]["media_type"] == "image/png"
        return base64.b64decode(part["source"]["data"])
    url = part["image_url"]["url"] if isinstance(part["image_url"], dict) else part["image_url"]
    assert url.startswith("data:image/png;base64,")
    return base64.b64decode(url.split(",", 1)[1])


def started(tmp_path):
    h = make_session(tmp_path, "http://127.0.0.1:9")
    agent = load_runtime(h).Agent(h)
    agent.start()
    agent.items = [dict(FIRST)]
    agent.save_transcript()
    return h, agent


def edit_mid_turn(h, agent, items):
    """A bash command of the current turn rewrites transcript.json; the turn's call and result are not in it yet."""
    agent.items.extend(json.loads(json.dumps(TAIL)))
    (h / "transcript.json").write_text(json.dumps({"items": items}))
    agent.load_transcript_if_edited(when="mid-turn")


@pytest.mark.parametrize("shape", ["chat", "chat-string", "responses", "messages"])
@pytest.mark.parametrize("form", ["absolute", "file-url", "relative"])
def test_an_image_added_by_path_is_kept_as_its_bytes_after_the_current_turn(tmp_path, shape, form):
    h, agent = started(tmp_path)
    work = tmp_path / "work"
    (work / "shots").mkdir()
    shot = work / "shots" / "race.png"
    shot.write_bytes(PNG)
    url = {"absolute": str(shot), "file-url": shot.as_uri(), "relative": "shots/race.png"}[form]
    view = {"role": "user", "content": [{"type": "text", "text": "Race screenshot:"}, image_part(shape, url)]}

    edit_mid_turn(h, agent, [FIRST, view])

    assert agent.items[:3] == [FIRST] + TAIL                       # the image comes after the call that added it
    assert payload(agent.items[3]["content"][1]) == PNG
    assert any("placed after the 2 items of the current turn" in n for n in agent.notes)
    shot.write_bytes(b"\x89PNG\r\n\x1a\n" + b"overwritten")       # a later screenshot under the same name
    agent.save_transcript()
    shot.unlink()
    assert payload(transcript(h)[3]["content"][1]) == PNG          # still what the model looked at


@pytest.mark.parametrize("shape", ["chat", "responses", "messages"])
@pytest.mark.parametrize("problem", ["missing", "not-an-image"])
def test_an_unreadable_image_becomes_text_and_a_note(tmp_path, shape, problem):
    h, agent = started(tmp_path)
    path = tmp_path / "work" / "page.png"
    if problem == "not-an-image":
        path.write_text("<html>404</html>")
    view = {"role": "user", "content": [image_part(shape, str(path))]}

    edit_mid_turn(h, agent, [FIRST, view])

    part = agent.items[-1]["content"][0]
    assert part["type"] == ("input_text" if shape == "responses" else "text")
    assert part["text"].startswith("[harness] image not attached: ") and str(path) in part["text"]
    assert any(n.startswith("[harness] image not attached") and str(path) in n for n in agent.notes)


@pytest.mark.parametrize("url", ["data:image/png;base64," + base64.b64encode(PNG).decode(),
                                 "https://example.com/shot.png"])
def test_data_and_remote_images_are_left_as_they_are(tmp_path, url):
    h, agent = started(tmp_path)
    view = {"role": "user", "content": [image_part("chat", url)]}

    edit_mid_turn(h, agent, [FIRST, view])

    assert agent.items[-1] == view


def test_an_edit_that_changes_earlier_items_keeps_the_current_turn_after_them(tmp_path):
    h, agent = started(tmp_path)
    shorter = {"role": "user", "content": "Build the game (summary)."}
    view = {"role": "user", "content": [image_part("chat", "https://example.com/shot.png")]}

    edit_mid_turn(h, agent, [shorter, view])

    assert agent.items == [shorter, view] + TAIL
    assert any("the 2 items of the current turn were appended after them" in n for n in agent.notes)


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": "url", "path": "shots/race.png"},        # the address put beside the field
    {"type": "image_url", "url": "file://{work}/shots/race.png"},               # a top-level url
    {"type": "image", "url": "shots/race.png"},                                  # an image block with no source
    {"type": "input_image", "path": "{work}/shots/race.png"},
], ids=["path-beside-placeholder", "top-level-url", "image-without-source", "input-image-path"])
def test_an_image_whose_path_is_in_the_wrong_field_is_still_attached(tmp_path, part):
    """Shapes a small model wrote while guessing the format: what they mean is clear, so they are read, not refused."""
    h, agent = started(tmp_path)
    work = tmp_path / "work"
    (work / "shots").mkdir()
    (work / "shots" / "race.png").write_bytes(PNG)
    part = json.loads(json.dumps(part).replace("{work}", str(work)))

    edit_mid_turn(h, agent, [FIRST, {"role": "user", "content": [part]}])

    shown = agent.items[-1]["content"][0]
    assert shown["type"] == part["type"] and payload(shown) == PNG
    assert set(shown) == ({"type", "source"} if part["type"] == "image" else {"type", "image_url"})
    assert not any("not attached" in n for n in agent.notes)


def test_a_remote_url_in_the_wrong_field_is_moved_where_the_api_reads_it(tmp_path):
    h, agent = started(tmp_path)

    misplaced = {"type": "image_url", "url": "https://x.test/a.png"}

    edit_mid_turn(h, agent, [FIRST, {"role": "user", "content": [misplaced]}])

    assert agent.items[-1]["content"][0] == {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}


def test_the_note_for_an_unattached_image_shows_the_shape_that_works(tmp_path):
    h, agent = started(tmp_path)

    edit_mid_turn(h, agent, [FIRST, {"role": "user", "content": [{"type": "image_url", "image_url": "url"}]}])

    note = next(n for n in agent.notes if n.startswith("[harness] image not attached"))
    assert "no file at url" in note
    assert agent.provider.image_example in note and agent.provider.image_example.startswith('{"type": "input_image"')
