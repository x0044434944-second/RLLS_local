"""Build and verify character assets through this project's isolated Unity MCP."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools" / "MLAgents"))
from unity_rpc import command, execute

STATE = ROOT / ".mlagents" / "character"
STATE.mkdir(parents=True, exist_ok=True)
PROTECTED = ["Assets/Model/Idle (1).fbx", "Assets/Model/Idle (1).fbx.meta", "Assets/Scenes/SampleScene.unity",
             "ProjectSettings/TimeManager.asset", "ProjectSettings/DynamicsManager.asset", "Packages/manifest.json"]


def result(value):
    return value["data"]["result"]


def state():
    return result(execute('''
var scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
return new { playing = EditorApplication.isPlaying, compiling = EditorApplication.isCompiling,
    updating = EditorApplication.isUpdating, scene = scene.path, dirty = scene.isDirty,
    roots = scene.GetRootGameObjects().Select(g => g.name).ToArray(),
    builderReady = System.AppDomain.CurrentDomain.GetAssemblies().Any(a => a.GetType("Project.PhysicalHumanoid.Editor.HumanoidBuilder") != null) };
'''))


def wait_ready(timeout=120):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            last = state()
            if last["builderReady"] and not last["compiling"] and not last["updating"]:
                return last
        except (OSError, RuntimeError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"Character scripts did not become ready: {last}")


def snapshot():
    initial = state()
    if initial["playing"]:
        raise RuntimeError("Stop the existing user Play Mode before building character assets")
    report = {"scene": initial, "sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in PROTECTED}}
    (STATE / "original-state.json").write_text(json.dumps(report, indent=2))
    print("Original model, project physics and scene state recorded", flush=True)


def refresh():
    try:
        command("refresh_unity", {"mode": "force", "scope": "all", "compile": "request", "wait_for_ready": False}, timeout=60)
    except (OSError, RuntimeError):
        pass
    wait_ready()
    print("Character scripts compiled and Unity is ready", flush=True)


def build():
    wait_ready()
    report = result(execute("return Project.PhysicalHumanoid.Editor.HumanoidBuilder.Build();", timeout=90))
    (STATE / "build-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


def preserve(editor_state=None):
    original = json.loads((STATE / "original-state.json").read_text())
    current = state()
    expected_scene = editor_state if editor_state is not None else original["scene"]
    for field in ["scene", "dirty", "roots"]:
        assert current[field] == expected_scene[field], (field, expected_scene[field], current[field])
    for path, expected in original["sha256"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    report = {"passed": True, "protected_files": PROTECTED, "scene": current}
    (STATE / "preservation-report.json").write_text(json.dumps(report, indent=2))
    print("Original FBX, scene and project physics settings preserved", flush=True)


def run_in_play_mode(code):
    wait_ready()
    if state()["playing"]:
        raise RuntimeError("The verifier will not interrupt an existing user Play Mode")
    try:
        execute("EditorApplication.isPlaying = true; return true;")
        end = time.monotonic() + 90
        while time.monotonic() < end:
            try:
                s = state()
                if s["playing"] and not s["compiling"] and not s["updating"]:
                    break
            except (OSError, RuntimeError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError("Unity did not enter Play Mode")
        report = result(execute(code, timeout=180))
        print(json.dumps(report, indent=2), flush=True)
    finally:
        execute("EditorApplication.isPlaying = false; return true;")
        end = time.monotonic() + 60
        while time.monotonic() < end:
            try:
                if not state()["playing"]:
                    break
            except (OSError, RuntimeError):
                pass
            time.sleep(1)


def physics():
    run_in_play_mode("return Project.PhysicalHumanoid.Editor.HumanoidPhysicsValidator.Run();")


def preview():
    run_in_play_mode("return Project.PhysicalHumanoid.Editor.HumanoidPreview.Capture();")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["snapshot", "refresh", "build", "physics", "preview", "preserve", "all"])
    args = parser.parse_args()
    if args.action == "all":
        snapshot(); refresh(); build(); physics(); preserve()
    else:
        {"snapshot": snapshot, "refresh": refresh, "build": build, "physics": physics, "preview": preview, "preserve": preserve}[args.action]()
