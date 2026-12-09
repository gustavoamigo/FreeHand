"""view_image: the model asks to look at an image file and gets it right after the turn's tool results."""
from __future__ import annotations

import base64
import json

from fakes import FakeResponses, call, load_runtime, make_session, say, transcript

# A PNG header that says 640x480; the tool reads the type and the size from it.
PNG = (b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR" + (640).to_bytes(4, "big") + (480).to_bytes(4, "big")
       + bytes(range(32)))


def journal(h, kind):
    return [r for r in map(json.loads, (h / "log" / "journal.jsonl").read_text().splitlines()) if r["kind"] == kind]


def run(tmp_path, turns, **config):
    srv = FakeResponses(turns)
    try:
        h = make_session(tmp_path, srv.url, **config)
        (tmp_path / "work" / "shot.png").write_bytes(PNG)
        (tmp_path / "work" / "notes.txt").write_text("not a picture")
        assert load_runtime(h).Agent(h).run() == 0
    finally:
        srv.close()
    return h, srv


def outputs(items):
    return [i["output"] for i in items if i.get("type") == "function_call_output"]


def images(items):
    """(text, image URL) of every message that shows an image."""
    found = []
    for i in items:
        c = i.get("content")
        if i.get("role") == "user" and isinstance(c, list) and len(c) == 2 and c[1].get("type") == "input_image":
            found.append((c[0]["text"], c[1]["image_url"]))
    return found


def test_the_tool_is_offered_beside_bash(tmp_path):
    _, srv = run(tmp_path, [[say("ok")]])
    tools = {t["name"]: t for t in srv.requests[0]["tools"]}
    assert list(tools) == ["bash", "view_image"]
    assert tools["view_image"]["description"] == ("Look at an image file (PNG, JPEG, WebP or GIF). The image is shown "
                                                  "to you right after this call.")
    assert tools["view_image"]["parameters"]["required"] == ["path"]


def test_an_image_is_shown_right_after_the_call(tmp_path):
    h, srv = run(tmp_path, [[call("view_image", 1, path="shot.png")], [say("I see it.")]])
    sent = srv.requests[1]["input"]
    assert outputs(sent) == ["Attached: shot.png (640x480). The image follows."]
    (text, url), = images(sent)
    assert text == "[harness] view_image: shot.png"
    assert base64.b64decode(url.split("base64,", 1)[1]) == PNG and url.startswith("data:image/png;base64,")
    kinds = [i.get("type") or i.get("role") for i in sent]
    assert kinds.index("function_call_output") < next(k for k, i in enumerate(sent) if i.get("role") == "user"
                                                       and isinstance(i.get("content"), list)
                                                       and i["content"][0]["text"].startswith("[harness] view_image"))
    assert images(transcript(h)) == [(text, url)]             # kept as its bytes: a later overwrite changes nothing
    (entry,) = journal(h, "view_image")
    assert (entry["w"], entry["h"]) == (640, 480) and entry["path"].endswith("/work/shot.png")


def test_an_absolute_path_works_too(tmp_path):
    _, srv = run(tmp_path, [[call("view_image", 1, path=str(tmp_path / "work" / "shot.png"))], [say("ok")]])
    assert outputs(srv.requests[1]["input"])[0].startswith("Attached: ") and len(images(srv.requests[1]["input"])) == 1


def test_every_result_of_the_turn_comes_before_the_images(tmp_path):
    _, srv = run(tmp_path, [[call("view_image", 1, path="shot.png"), call("bash", 2, command="echo hi"),
                             call("view_image", 3, path="shot.png")], [say("ok")]])
    sent = srv.requests[1]["input"]
    last_result = max(k for k, i in enumerate(sent) if i.get("type") == "function_call_output")
    shown = [k for k, i in enumerate(sent) if i.get("role") == "user" and isinstance(i.get("content"), list)
             and len(i["content"]) == 2 and i["content"][1].get("type") == "input_image"]
    assert len(shown) == 2 and min(shown) > last_result


def test_a_file_that_is_missing_or_not_an_image_shows_nothing_and_says_why(tmp_path):
    h, srv = run(tmp_path, [[call("view_image", 1, path="nope.png"), call("view_image", 2, path="notes.txt")],
                            [say("ok")]])
    first, second = outputs(srv.requests[1]["input"])
    assert first.startswith("view_image: cannot read nope.png (") and first.endswith("nothing is shown")
    assert second == "view_image: notes.txt is not a PNG, JPEG, GIF or WebP image; nothing is shown"
    assert images(srv.requests[1]["input"]) == [] and not journal(h, "view_image")


def test_an_image_over_the_size_limit_is_refused_with_what_to_do(tmp_path):
    _, srv = run(tmp_path, [[call("view_image", 1, path="shot.png")], [say("ok")]], image_max_bytes=40)
    (out,) = outputs(srv.requests[1]["input"])
    assert out.startswith(f"view_image: shot.png is {len(PNG):,} bytes and the limit is 40;") and "smaller copy" in out
    assert images(srv.requests[1]["input"]) == []


def test_a_call_without_a_path_runs_nothing(tmp_path):
    _, srv = run(tmp_path, [[call("view_image", 1)], [say("ok")]])
    (out,) = outputs(srv.requests[1]["input"])
    assert out.startswith("view_image: missing or invalid argument(s) path; nothing was run")
