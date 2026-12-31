import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gso101.brain import BrainError, GeminiBrain, load_key, parse_decision, pixel_to_point, point_to_pixel

GOOD = {"seen": "a red cube and a plate", "action": "pick", "target": "cube", "point": [400, 550], "reason": "hand is empty"}


@pytest.fixture
def fake_api():
    """A fake Gemini endpoint: records the requests and answers with reply."""
    box = SimpleNamespace(requests=[], reply=json.dumps(GOOD), status=200, headers={}, drop=0)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if box.drop > 0:                    # drop the connection half way and send nothing
                box.drop -= 1
                self.close_connection = True
                self.connection.close()
                return
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            box.requests.append((self.path, dict(self.headers), body))
            if box.status != 200:
                out = {"error": {"code": box.status, "message": "secret-key-123 not allowed", "status": "PERMISSION_DENIED"}}
            else:
                out = {"id": "x", "status": "completed", "model": body["model"], "created": "2026-12-23T00:00:00Z", "updated": "2026-12-23T00:00:00Z",
                       "steps": [{"type": "model_output", "content": [{"type": "text", "text": box.reply}]}]}
            data = json.dumps(out).encode()
            self.send_response(box.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in box.headers.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    box.url = f"http://127.0.0.1:{server.server_port}"
    yield box
    server.shutdown()


def scene():
    return SimpleNamespace(image=np.full((720, 1280, 3), 90, np.uint8), cam=SimpleNamespace(size=(1280, 720)))


def test_request_is_what_the_api_expects(fake_api, task):
    brain = GeminiBrain(base_url=fake_api.url, key="secret-key-123")
    d = brain.decide(scene(), task, None, [{"action": "pick", "target": "cube", "ok": False, "result": "missed"}])
    assert (d.action, d.target, d.point) == ("pick", "cube", [400, 550])
    path, headers, body = fake_api.requests[0]
    assert "interactions" in path and "secret-key-123" not in path
    assert body["model"] == "gemini-robotics-er-2-preview" and body["store"] is False
    image, text = body["input"][0]["content"]
    picture = cv2.imdecode(np.frombuffer(base64.b64decode(image["data"]), np.uint8), 1)
    assert picture.shape == (720, 1280, 3) and image["mime_type"] == "image/jpeg"
    assert task["instruction"] in text["text"] and "missed" in text["text"] and "The hand is empty" in text["text"]
    schema = body["response_format"]["schema"]
    assert set(schema["required"]) == {"seen", "action", "target", "point", "reason"}
    assert "secret-key-123" not in json.dumps(body)


def test_api_failure_stops_and_hides_the_key(fake_api, task):
    fake_api.status = 403
    with pytest.raises(BrainError) as e:
        GeminiBrain(base_url=fake_api.url, key="secret-key-123").decide(scene(), task, None, [])
    assert "secret-key-123" not in str(e.value) and "403" in str(e.value)


@pytest.mark.parametrize("wait, says, again_in", [("22544", "6.3 h", 0), ("20", "try again in a while", 20)])
def test_used_up_quota_is_reported_at_once(fake_api, task, wait, says, again_in):
    """When the quota is used up the server asks to wait hours. By default the library just does, silently; not acceptable while holding something."""
    fake_api.status, fake_api.headers = 429, {"retry-after": wait}
    start = time.monotonic()
    with pytest.raises(BrainError, match=says) as e:
        GeminiBrain(base_url=fake_api.url, key="secret-key-123").decide(scene(), task, None, [])
    assert time.monotonic() - start < 5 and len(fake_api.requests) == 1
    assert e.value.wait_s == again_in          # a per-minute limit is worth waiting out, a used-up day is not


def test_never_waits_longer_than_the_limit(fake_api, task):
    """A temporary server fault may also ask for a long wait; again it must not wait forever."""
    fake_api.status, fake_api.headers = 503, {"retry-after": "3600"}
    start = time.monotonic()
    with pytest.raises(BrainError, match="did not answer"):
        GeminiBrain(base_url=fake_api.url, key="secret-key-123", limit_s=1.5).decide(scene(), task, None, [])
    assert time.monotonic() - start < 4


def test_reconnects_when_the_network_is_flaky(fake_api, task, monkeypatch):
    """On our server about a third of the connections to Google drop. It must reconnect by itself without stopping the task."""
    monkeypatch.setattr("gso101.brain.time.sleep", lambda _: None)
    fake_api.drop = 5
    assert GeminiBrain(base_url=fake_api.url, key="secret-key-123").decide(scene(), task, None, []).target == "cube"
    fake_api.drop = 10 ** 6
    with pytest.raises(BrainError, match="cannot connect"):
        GeminiBrain(base_url=fake_api.url, key="secret-key-123").decide(scene(), task, None, [])


@pytest.mark.parametrize("change, holding, why", [
    ({"target": "bottle"}, None, "unknown object"), ({"point": [400]}, None, "bad point"), ({"point": [400, 1400]}, None, "bad point"),
    ({"action": "throw"}, None, "does not match the contract"), ({}, "cube", "cannot pick"), ({"action": "place", "target": "plate"}, None, "cannot place")])
def test_bad_answers_are_refused(task, change, holding, why):
    with pytest.raises(BrainError, match=why):
        parse_decision(json.dumps({**GOOD, **change}), task, holding)


def test_text_that_is_not_json_is_refused(task):
    for text in ("", "I will pick the cube", "[]", '{"action": "pick"}'):
        with pytest.raises(BrainError):
            parse_decision(text, task, None)
    assert parse_decision("```json\n" + json.dumps(GOOD) + "\n```", task, None).target == "cube"


def test_points_follow_the_real_image_size():
    assert point_to_pixel([500, 250], (1280, 720)) == (320.0, 360.0)
    assert pixel_to_point(point_to_pixel([123, 877], (1280, 720)), (1280, 720)) == [123, 877]


def test_key_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "abc")
    assert load_key() == "abc"
