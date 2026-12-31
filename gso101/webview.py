"""A tiny server to watch live pictures in a browser. It listens on this machine only; from another computer forward
the port over ssh."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2


class Viewer:
    """The working thread writes pictures in, the web threads read them out."""

    def __init__(self):
        self.cond = threading.Condition()
        self.live, self.photo, self.frames, self.photos, self.viewers = b"", b"", 0, 0, 0

    def show(self, bgr, photo=False):
        jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 84])[1].tobytes()
        with self.cond:
            if photo:
                self.photo, self.photos = jpg, self.photos + 1
            else:
                self.live, self.frames = jpg, self.frames + 1
            self.cond.notify_all()


def serve(viewer: Viewer, port: int, page: str, state, command):
    """state() returns the progress for the page; command(params) handles actions on the page and raises ValueError on bad input."""

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/":
                    self.reply(page.encode(), "text/html; charset=utf-8")
                elif url.path == "/photo":
                    self.reply(viewer.photo, "image/jpeg")
                elif url.path == "/state":
                    self.reply(json.dumps(state()).encode(), "application/json")
                elif url.path == "/set":
                    command({k: v[0] for k, v in parse_qs(url.query).items()})
                    self.reply(b"ok", "text/plain")
                elif url.path == "/live":
                    self.stream()
                else:
                    self.send_error(404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except ValueError:
                self.send_error(400)

        def stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            with viewer.cond:
                viewer.viewers += 1
                viewer.cond.notify_all()
            last = -1
            try:
                while True:
                    with viewer.cond:
                        viewer.cond.wait_for(lambda: viewer.frames != last, timeout=2)
                        jpg, last = viewer.live, viewer.frames
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpg), jpg))
            finally:
                with viewer.cond:
                    viewer.viewers -= 1

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
