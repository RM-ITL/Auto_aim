#!/usr/bin/env python3
"""No-fire real-process smoke test for sim_node + rm_aim_sim (stdlib only).

Run from a sourced Auto_aim workspace. --image additionally requires a graphical
DISPLAY and the detector's existing model files; ideal cases need neither.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time
import uuid

WORKSPACE = Path(__file__).resolve().parents[3]


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def stop(process):
    if process is None or process.poll() is not None:
        return
    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run_case(sim_root, artifacts, enabled, forced, mode):
    label = f"{mode}_{'auto' if enabled else 'forced' if forced else 'off'}"
    folder = artifacts / label
    folder.mkdir()
    channel = "autoaim_test_" + uuid.uuid4().hex
    mailbox = Path("/dev/shm/rm_aim_sim_" + channel)
    assert not mailbox.exists(), "isolated channel must not already exist"
    scenario = folder / "scenario.cfg"
    scenario.write_text(f'[ipc]\nchannel = "{channel}"\n')
    config = folder / "sim.yaml"
    text = (WORKSPACE / "src/config/sim.yaml").read_text()
    assert text.count("  dual_model_enabled: true\n") == 1
    assert text.count("  single_plate_debug: false\n") == 1
    text = text.replace("  dual_model_enabled: true\n", f"  dual_model_enabled: {str(enabled).lower()}\n")
    text = text.replace("  single_plate_debug: false\n", f"  single_plate_debug: {str(forced).lower()}\n")
    config.write_text(text)
    node = simulator = None
    try:
        with (folder / "godot.log").open("w") as godot_log, (folder / "node.log").open("w") as node_log:
            command = [str(sim_root / "run.sh")]
            if mode == "ideal":
                command.append("--headless")
            else:
                command += ["--script", "res://tests/vision_live_smoke.gd"]
            command += ["--", "--remote", f"--config={scenario}"]
            if mode == "image":
                command.append(f"--vision-capture={folder / 'overlay.png'}")
            simulator = subprocess.Popen(command, cwd=sim_root, stdout=godot_log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 12
            while not read_json(mailbox / "state.json"):
                assert simulator.poll() is None, f"{label}: simulator failed; see {folder}"
                assert time.monotonic() < deadline, f"{label}: state startup timeout; see {folder}"
                time.sleep(0.02)
            node = subprocess.Popen([
                str(WORKSPACE / "install/sim_bridge/lib/sim_bridge/sim_node"),
                f"--channel={channel}", f"--config={config}", f"--mode={mode}", "--duration=7",
            ], cwd=WORKSPACE, stdout=node_log, stderr=subprocess.STDOUT)
            expected = "SingleArmor" if enabled or forced else "Vehicle11D"
            seen = set()
            model_frames = correct_detections = controlled = 0
            # Detector/OpenVINO construction happens before sim_node's --duration clock starts.
            deadline = time.monotonic() + 30
            while node.poll() is None and time.monotonic() < deadline:
                state = read_json(mailbox / "state.json")
                feedback = read_json(mailbox / "detection.json")
                if feedback and feedback.get("seq") not in seen:
                    seen.add(feedback["seq"])
                    assert feedback["publisher_id"] == state["publisher_id"], "publisher pairing"
                    assert feedback["session_id"] == state["session_id"], "session pairing"
                    assert feedback["mode"] == mode and not feedback["plan"]["fire"], "mode/no-fire contract"
                    assert not state["stats"]["fired"], "test must never fire"
                    for armor in feedback["armors"]:
                        if armor["name"] == "three" and armor["pnp"]["success"]:
                            correct_detections += 1
                    if feedback["tracker"]["active_model"] == expected:
                        model_frames += 1
                        controlled += int(feedback["plan"]["control"])
                        if expected == "SingleArmor" and feedback["plan"]["control"]:
                            assert feedback["plan"]["aim_index"] == feedback["tracker"]["last_id"], "single model plate choice"
                    (folder / "last_feedback.json").write_text(json.dumps(feedback, indent=2))
                time.sleep(0.01)
            assert node.poll() == 0, f"{label}: node failed or hung; see {folder}"
            assert model_frames >= 5 and controlled >= 5 and correct_detections >= 5, \
                f"{label}: insufficient healthy frames: model={model_frames}, control={controlled}, correct={correct_detections}; see {folder}"
            assert not (mailbox / "detection.json").exists(), "client exit clears feedback mailbox"
            if mode == "image":
                assert simulator.wait(timeout=5) == 0, f"live UI validation failed; see {folder / 'godot.log'}"
            print(f"PASS {label}: packets={len(seen)} {expected}={model_frames} control={controlled} correct_PnP={correct_detections}")
    finally:
        stop(node)
        stop(simulator)
        # Only this test's UUID channel, after both owned processes have stopped.
        shutil.rmtree(mailbox, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-root", type=Path, default=WORKSPACE.parent / "rm_aim_sim")
    parser.add_argument("--image", action="store_true", help="also test real rendered frames and detector")
    parser.add_argument("--artifacts", type=Path, help="new directory for logs and final feedback JSON")
    args = parser.parse_args()
    artifacts = args.artifacts or Path(tempfile.mkdtemp(prefix="autoaim_sim_feedback_"))
    if args.artifacts:
        artifacts.mkdir(parents=True, exist_ok=False)
    print(f"Artifacts: {artifacts}")
    if args.image and not os.environ.get("DISPLAY"):
        parser.error("--image requires a usable DISPLAY")
    for enabled, forced in [(True, False), (False, False), (False, True)]:
        run_case(args.sim_root.resolve(), artifacts.resolve(), enabled, forced, "ideal")
    if args.image:
        run_case(args.sim_root.resolve(), artifacts.resolve(), True, False, "image")


if __name__ == "__main__":
    main()
