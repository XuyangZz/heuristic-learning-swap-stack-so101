import json
import subprocess

import numpy as np

from gso101 import record


def test_settings_are_recorded_without_what_identifies_the_owner():
    rig = {"follower": {"port": "/dev/serial/by-id/usb-X_ABC123-if00", "calibration": "/home/someone/so101.json"},
           "cameras": {"top": {"path": "/dev/v4l/by-id/usb-cam-index0", "width": 1280}},
           "files": {"table": "config/table.json"}, "note": "copied from /Users/someone/x", "list": [1, {"path": "a"}]}
    assert record.public(rig) == {"follower": {}, "cameras": {"top": {"width": 1280}}, "files": {"table": "config/table.json"},
                                  "note": "(local path)", "list": [1, {}]}


def test_the_code_version_tells_a_frozen_copy_from_a_changed_one(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)

    assert record.code_version(tmp_path) == {"commit": None, "changed": None}
    git("init", "-q")
    (tmp_path / "policy.py").write_text("a = 1\n")
    git("add", "-A")
    git("commit", "-qm", "one")
    frozen = record.code_version(tmp_path)
    assert len(frozen["commit"]) == 40 and frozen["changed"] == []
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "trials.jsonl").write_text("{}\n")          # writing results does not unfreeze the code
    assert record.code_version(tmp_path)["changed"] == []
    (tmp_path / "policy.py").write_text("a = 2\n")
    (tmp_path / "new.py").write_text("")
    assert sorted(record.code_version(tmp_path)["changed"]) == ["new.py", "policy.py"]


def test_the_commit_named_is_the_one_that_last_changed_the_code(tmp_path):
    """The robot's copy commits its own records after every batch; those commits are not in the published history."""
    def git(*args):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (tmp_path / "policy.py").write_text("a = 1\n")
    git("add", "-A")
    git("commit", "-qm", "code")
    code = git("rev-parse", "HEAD")
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "trials.jsonl").write_text("{}\n")
    git("add", "-A")
    git("commit", "-qm", "records only")
    assert git("rev-parse", "HEAD") != code == record.code_version(tmp_path)["commit"]
    (tmp_path / "policy.py").write_text("a = 2\n")
    git("commit", "-qam", "code again")
    assert record.code_version(tmp_path) == {"commit": git("rev-parse", "HEAD"), "changed": []}


def test_a_run_record_is_written(tmp_path):
    table = tmp_path / "table.json"
    table.write_text(json.dumps({"camera": {"meta": {"time": "2026-12-29T17:41"}}, "report": {"correction": {}}, "wrist": {}}))
    brain = type("Brain", (), {"name": "local"})()
    data = record.write(tmp_path / "run", brain=brain, rig={}, task={"name": "cube_plate"}, table=table, trial=3)
    assert json.loads((tmp_path / "run" / "run.json").read_text())["trial"] == 3 == data["trial"]
    assert data["brain"] == "local" and data["calibration"]["overhead_camera"] == "2026-12-29T17:41" and not data["calibration"]["arm"]


def test_measured_sizes_can_be_declared_without_touching_the_task_file():
    from gso101.config import sizes_measured

    assert not sizes_measured("cube_plate", {"measured": False}, {})
    assert sizes_measured("cube_plate", {"measured": False}, {"measured_tasks": ["cube_plate"]})
    assert sizes_measured("cube_plate", {"measured": True}, {})


def test_the_joints_of_a_run_are_kept_and_never_in_its_way(bench, tmp_path, capsys):
    _, robot = bench
    robot.start()
    with record.Joints(robot.arm, tmp_path):
        robot.ready()
    log = np.load(tmp_path / "joints.npz")["log"]
    assert log.shape[1] == 25 and 0 <= log[0, 0] < 0.05 and np.allclose(np.diff(log[:, 0]), 0.02, atol=1e-3) and np.allclose(log[-1, 7:12], robot.arm.measured[:5], atol=0.2)
    with record.Joints(object(), tmp_path / "nowhere"):                 # an older service, a full disk: said, not raised
        pass
    assert "could not keep" in capsys.readouterr().out
