import json
import threading
import urllib.request

from sim import watch


def test_browser_view_shows_a_full_run():
    """Open the page, receive a moving picture, see the recognition photo, and really finish one pick and place."""
    screen = watch.Screen()
    screen.speed = 8.0
    server = watch.open_page(screen, 0)
    base = f"http://127.0.0.1:{server.server_port}"

    def get(path):
        return urllib.request.urlopen(base + path, timeout=10)

    assert "Live simulation" in get("/").read().decode()
    video = get("/live")
    worker = threading.Thread(target=lambda: watch.play(screen, *watch.start(screen), times=1), daemon=True)
    worker.start()
    pictures = set()
    while len(pictures) < 20:
        line = video.readline()
        if line.startswith(b"Content-Length"):
            video.readline()
            jpg = video.read(int(line.split(b":")[1]))
            if jpg:
                assert jpg[:2] == b"\xff\xd8"
                pictures.add(hash(jpg))
    get("/set?az=30&el=-10&zoom=0.9&speed=8")
    threading.Thread(target=lambda: [video.read(4096) for _ in iter(int, 1)], daemon=True).start()
    worker.join(40)
    state = json.loads(get("/state").read())
    assert state["good"] == state["tries"] == 1 and state["photo"] >= 3, state["log"]
    assert get("/photo").read(2) == b"\xff\xd8"
    server.shutdown()
