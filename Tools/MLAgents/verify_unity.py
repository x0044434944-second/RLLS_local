"""Short CUDA PPO training, checkpoint resume and Barracuda inference in a temporary scene."""
from pathlib import Path
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
from runtime import ROOT, STATE, configure
from unity_rpc import command, execute

configure()
TOOLS = Path(__file__).parent
ASSETS = ROOT / "Assets" / "__MLAgentsValidation"
OWNER = "New_RL.MLAgents.EnvironmentValidation.v1"
SNAPSHOT = STATE / "unity-original-state.json"
RUN_ID = "environment-validation"
REPORT = STATE / "unity-verification.json"


def record(phase, value):
    report = json.loads(REPORT.read_text()) if REPORT.exists() else {}
    if report.get("run_id") != RUN_ID:
        report = {"run_id": RUN_ID}
    report[phase] = value
    report["passed"] = all(report.get(key, {}).get("passed") for key in
                           ["cuda_training", "checkpoint_resume", "barracuda_inference", "cleanup"])
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")


def data(result):
    return result.get("data", {}).get("result")


def state():
    return data(execute('''
var scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene();
bool validationType = System.AppDomain.CurrentDomain.GetAssemblies().Any(
    a => a.GetType("Project.MLAgentsValidation.IsolationSmokeAgent") != null);
return new { playing = EditorApplication.isPlaying, compiling = EditorApplication.isCompiling,
    updating = EditorApplication.isUpdating, activeScene = scene.path,
    activeDirty = scene.isDirty, validationType = validationType };
'''))


def wait_editor(predicate, timeout=120):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = state()
            if predicate(last):
                return last
        except (OSError, RuntimeError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError(f"Unity did not reach the expected state: {last}")


def stop_play():
    if state()["playing"]:
        execute("EditorApplication.isPlaying = false; return true;")
        wait_editor(lambda s: not s["playing"] and not s["compiling"])


def prepare():
    initial = state()
    if initial["playing"]:
        raise RuntimeError("Unity is already in Play Mode; the verifier will not interrupt it")
    if ASSETS.exists():
        marker = ASSETS / "owner.json"
        if not marker.exists() or json.loads(marker.read_text()).get("owner") != OWNER:
            raise RuntimeError("Validation asset directory already exists and is not owned by this verifier")
    else:
        ASSETS.mkdir()
        (ASSETS / "owner.json").write_text(json.dumps({"owner": OWNER}))
        SNAPSHOT.write_text(json.dumps(initial, indent=2))
    shutil.copy2(TOOLS / "IsolationSmokeAgent.cs", ASSETS / "IsolationSmokeAgent.cs")
    try:
        command("refresh_unity", {"mode": "force", "scope": "all", "compile": "request",
                                  "wait_for_ready": False}, timeout=60)
    except (OSError, RuntimeError):
        pass  # Domain reload may close the request after the refresh was accepted.
    wait_editor(lambda s: s["validationType"] and not s["compiling"] and not s["updating"])
    result = execute((TOOLS / "PrepareSmokeScene.cs.txt").read_text(), timeout=60)
    print("Temporary Unity validation scene prepared:", data(result), flush=True)


def train(resume=False):
    stop_play()
    import yaml
    config = yaml.safe_load((TOOLS / "smoke.yaml").read_text())
    if resume:
        config["behaviors"]["IsolationSmoke"]["max_steps"] = 1536
    config_path = STATE / ("smoke-resume.yaml" if resume else "smoke-first.yaml")
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    log = STATE / ("smoke-resume.log" if resume else "smoke-training.log")
    arguments = [sys.executable, "-B", str(TOOLS / "train.py"), str(config_path),
                 "--run-id", RUN_ID, "--seed", "17", "--torch-device", "cuda"]
    if resume:
        arguments.append("--resume")
    elif (STATE / "results" / RUN_ID).exists():
        raise RuntimeError("Validation run already exists; choose a new run ID or explicitly resume")
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(arguments, cwd=ROOT, stdout=output, stderr=output,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
    print(f"{'Resume' if resume else 'CUDA training'} started (PID {process.pid}); log: {log}", flush=True)
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            text = log.read_text(encoding="utf-8", errors="replace")
            if "Listening on port" in text:
                break
            if process.poll() is not None:
                raise RuntimeError("Trainer exited before connecting:\n" + text[-6000:])
            time.sleep(0.5)
        else:
            raise RuntimeError("Trainer did not become ready:\n" + text[-6000:])
        execute("EditorApplication.isPlaying = true; return true;")
        deadline = time.monotonic() + 240
        while process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.5)
        if process.poll() is None:
            raise RuntimeError("Short validation training timed out:\n" + log.read_text(errors="replace")[-6000:])
        if process.returncode != 0:
            raise RuntimeError("Training failed:\n" + log.read_text(errors="replace")[-7000:])
        model = STATE / "results" / RUN_ID / "IsolationSmoke.onnx"
        if not model.exists():
            raise RuntimeError("Training did not export an ONNX model")
        import torch
        checkpoint = STATE / "results" / RUN_ID / "IsolationSmoke" / "checkpoint.pt"
        saved = torch.load(str(checkpoint), weights_only=False)
        def devices(value):
            if isinstance(value, torch.Tensor):
                return {str(value.device)}
            if isinstance(value, dict):
                return set().union(*(devices(v) for v in value.values()))
            if isinstance(value, (list, tuple)):
                return set().union(*(devices(v) for v in value))
            return set()
        tensor_devices = sorted(devices(saved))
        assert any(d.startswith("cuda") for d in tensor_devices), tensor_devices
        status = json.loads((STATE / "results" / RUN_ID / "run_logs" / "training_status.json").read_text())
        final_step = status["IsolationSmoke"]["final_checkpoint"]["steps"]
        assert final_step >= (1536 if resume else 1024), final_step
        if resume:
            assert "Resuming" in log.read_text(errors="replace")
        stop_play()
        record("checkpoint_resume" if resume else "cuda_training", {
            "passed": True, "final_step": final_step, "checkpoint_tensor_devices": tensor_devices,
            "model": str(model), "log": str(log)})
        print(f"{'Resume' if resume else 'CUDA training'} and ONNX export passed", flush=True)
        return str(model)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


def inference():
    stop_play()
    model = STATE / "results" / RUN_ID / "IsolationSmoke.onnx"
    import onnx
    onnx.checker.check_model(onnx.load(str(model)))
    target = ASSETS / "IsolationSmoke.onnx"
    shutil.copy2(model, target)
    execute('AssetDatabase.ImportAsset("Assets/__MLAgentsValidation/IsolationSmoke.onnx", ImportAssetOptions.ForceSynchronousImport); return true;', timeout=60)
    result = execute('''
var model = AssetDatabase.LoadAssetAtPath<Unity.Barracuda.NNModel>("Assets/__MLAgentsValidation/IsolationSmoke.onnx");
if (model == null) throw new System.InvalidOperationException("Barracuda failed to import the ONNX model");
var loaded = Unity.Barracuda.ModelLoader.Load(model);
foreach (var agent in UnityEngine.Object.FindObjectsOfType<Project.MLAgentsValidation.IsolationSmokeAgent>())
{
    var behavior = agent.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
    behavior.BehaviorType = Unity.MLAgents.Policies.BehaviorType.InferenceOnly;
    behavior.Model = model;
    behavior.InferenceDevice = Unity.MLAgents.Policies.InferenceDevice.CPU;
}
var scene = UnityEngine.SceneManagement.SceneManager.GetSceneByPath("Assets/__MLAgentsValidation/Smoke.unity");
UnityEditor.SceneManagement.EditorSceneManager.SaveScene(scene);
return new { layerCount = loaded.layers.Count, imported = true };
''', timeout=60)
    imported = data(result)
    execute("EditorApplication.isPlaying = true; return true;")
    wait_editor(lambda s: s["playing"] and not s["compiling"])
    deadline = time.monotonic() + 30
    counters = None
    while time.monotonic() < deadline:
        counters = data(execute('''
return new { actions = Project.MLAgentsValidation.IsolationSmokeAgent.ActionCount,
    episodes = Project.MLAgentsValidation.IsolationSmokeAgent.EpisodeCount,
    nonFinite = Project.MLAgentsValidation.IsolationSmokeAgent.NonFiniteAction };
'''))
        if counters["actions"] >= 64:
            break
        time.sleep(0.5)
    assert counters and counters["actions"] >= 64, counters
    assert not counters["nonFinite"], counters
    stop_play()
    print("Barracuda model import and live inference passed:", counters, flush=True)
    verification = {"passed": True, "import": imported, "runtime": counters}
    record("barracuda_inference", verification)
    return verification


def cleanup():
    if not ASSETS.exists():
        return
    marker = ASSETS / "owner.json"
    if not marker.exists() or json.loads(marker.read_text()).get("owner") != OWNER:
        raise RuntimeError("Refusing to remove a validation directory without the ownership marker")
    stop_play()
    original = json.loads(SNAPSHOT.read_text()) if SNAPSHOT.exists() else {}
    active = json.dumps(original.get("activeScene", "Assets/Scenes/SampleScene.unity"))
    execute(f'''
var original = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({active});
if (original.IsValid() && original.isLoaded) UnityEngine.SceneManagement.SceneManager.SetActiveScene(original);
var validation = UnityEngine.SceneManagement.SceneManager.GetSceneByPath("Assets/__MLAgentsValidation/Smoke.unity");
if (validation.IsValid() && validation.isLoaded) UnityEditor.SceneManagement.EditorSceneManager.CloseScene(validation, true);
if (!AssetDatabase.DeleteAsset("Assets/__MLAgentsValidation"))
    throw new System.InvalidOperationException("Could not remove owned validation assets");
return true;
''', timeout=60, safety_checks=False)  # Only this owned, fixed validation asset directory is removed.
    print("Original Unity scene restored and temporary validation assets removed", flush=True)
    final = wait_editor(lambda s: not s["compiling"] and not s["updating"])
    assert final["activeScene"] == original.get("activeScene"), final
    assert final["activeDirty"] == original.get("activeDirty"), final
    record("cleanup", {"passed": not ASSETS.exists(), "restored_scene": final["activeScene"],
                       "original_dirty_state_preserved": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["prepare", "train", "resume", "inference", "cleanup", "all"])
    parser.add_argument("--run-id", default=RUN_ID)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        parser.error("run-id must contain only letters, numbers, underscores or hyphens")
    RUN_ID = args.run_id
    if args.action == "all":
        try:
            prepare()
            train()
            train(resume=True)
            inference()
        finally:
            cleanup()
        print(REPORT.read_text(), flush=True)
    else:
        {"prepare": prepare, "train": train, "resume": lambda: train(True),
         "inference": inference, "cleanup": cleanup}[args.action]()
