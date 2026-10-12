"""Short CUDA PPO integration check for the physical humanoid, preserving the user's scene."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools" / "MLAgents"))
from runtime import configure, STATE
from unity_rpc import execute
from character_pipeline import state, wait_ready, preserve, result

configure()
CHARACTER = STATE / "character"
SCENE = "Assets/Scenes/RL/CharacterValidation.unity"


def wait_play(playing, timeout=90):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            s = state()
            if s["playing"] == playing and not s["compiling"] and not s["updating"]:
                return
        except (OSError, RuntimeError):
            pass
        time.sleep(1)
    raise RuntimeError("Unity did not reach requested Play Mode state")


def verify(run_id):
    if not all(c.isalnum() or c in "_-" for c in run_id):
        raise ValueError("Invalid run ID")
    initial = wait_ready()
    if initial["playing"]:
        raise RuntimeError("The verifier will not interrupt existing user Play Mode")
    if (STATE / "results" / run_id).exists():
        raise RuntimeError("Use a new verification run ID; existing training results are preserved")
    scene = json.dumps(SCENE)
    opened = False
    process = None
    report = {"run_id": run_id}
    log = CHARACTER / "training-smoke.log"
    try:
        preparation = result(execute(f'''
var existing = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({scene});
if (existing.IsValid() && existing.isLoaded) throw new System.InvalidOperationException("Validation scene is already open; preserve its user changes.");
var scene = UnityEditor.SceneManagement.EditorSceneManager.OpenScene({scene}, UnityEditor.SceneManagement.OpenSceneMode.Additive);
UnityEngine.SceneManagement.SceneManager.SetActiveScene(scene);
var prefab = AssetDatabase.LoadAssetAtPath<GameObject>("Assets/Characters/PhysicalHumanoid/Prefabs/RLHumanoid.prefab");
int count = 1;
for (int z = -1; z <= 1 && count < 8; z++)
    for (int x = -1; x <= 1 && count < 8; x++)
    {{
        if (x == 0 && z == 0) continue;
        var character = (GameObject)PrefabUtility.InstantiatePrefab(prefab, scene);
        character.name = "ValidationHumanoid" + count;
        character.transform.position = new Vector3(x * 3f, 0f, z * 3f);
        foreach (var renderer in character.GetComponentsInChildren<Renderer>()) renderer.enabled = false;
        count++;
    }}
return new {{ agents = count, scene = scene.path }};
''', timeout=60))
        opened = True
        report["scene"] = preparation
        import yaml
        config = yaml.safe_load((ROOT / "Tools/MLAgents/config/standing.yaml").read_text())
        behavior = config["behaviors"]["HumanoidStanding"]
        behavior["max_steps"] = 2048
        behavior["summary_freq"] = 256
        behavior["checkpoint_interval"] = 1024
        behavior["time_horizon"] = 32
        behavior["hyperparameters"]["batch_size"] = 64
        behavior["hyperparameters"]["buffer_size"] = 256
        behavior["network_settings"]["hidden_units"] = 64
        config["engine_settings"]["time_scale"] = 20
        config_path = CHARACTER / "training-smoke.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.Popen([sys.executable, "-B", str(ROOT / "Tools/MLAgents/train.py"), str(config_path),
                                        "--run-id", run_id, "--seed", "23", "--torch-device", "cuda"],
                                       cwd=ROOT, stdout=output, stderr=output,
                                       creationflags=subprocess.CREATE_NO_WINDOW)
        print(f"Humanoid CUDA PPO verification started (PID {process.pid})", flush=True)
        end = time.monotonic() + 90
        while time.monotonic() < end:
            text = log.read_text(errors="replace")
            if "Listening on port" in text:
                break
            if process.poll() is not None:
                raise RuntimeError("Trainer exited before connecting:\n" + text[-7000:])
            time.sleep(0.5)
        else:
            raise RuntimeError("Trainer did not become ready")
        execute("EditorApplication.isPlaying = true; return true;")
        wait_play(True)
        end = time.monotonic() + 300
        while process.poll() is None and time.monotonic() < end:
            time.sleep(0.5)
        if process.poll() is None:
            raise RuntimeError("Short humanoid training timed out:\n" + log.read_text(errors="replace")[-7000:])
        if process.returncode != 0:
            raise RuntimeError("Humanoid trainer failed:\n" + log.read_text(errors="replace")[-7000:])
        model = STATE / "results" / run_id / "HumanoidStanding.onnx"
        import onnx
        onnx.checker.check_model(onnx.load(str(model)))
        status = json.loads((STATE / "results" / run_id / "run_logs/training_status.json").read_text())
        steps = status["HumanoidStanding"]["final_checkpoint"]["steps"]
        assert steps >= 2048, steps
        import torch
        saved = torch.load(str(STATE / "results" / run_id / "HumanoidStanding/checkpoint.pt"), weights_only=False)
        def devices(value):
            if isinstance(value, torch.Tensor):
                return {str(value.device)}
            if isinstance(value, dict):
                return set().union(*(devices(v) for v in value.values()))
            if isinstance(value, (list, tuple)):
                return set().union(*(devices(v) for v in value))
            return set()
        tensor_devices = sorted(devices(saved))
        assert any(d.startswith("cuda:") for d in tensor_devices)
        report.update(passed=True, final_step=steps, checkpoint_devices=tensor_devices, model=str(model), log=str(log))
        print("Physical humanoid CUDA PPO and ONNX export passed", flush=True)
    finally:
        if process is not None and process.poll() is None:
            process.terminate(); process.wait(timeout=10)
        if state()["playing"]:
            execute("EditorApplication.isPlaying = false; return true;")
            wait_play(False)
        if opened:
            original = json.dumps(initial["scene"])
            execute(f'''
var original = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({original});
if (original.IsValid() && original.isLoaded) UnityEngine.SceneManagement.SceneManager.SetActiveScene(original);
var validation = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({scene});
if (validation.IsValid() && validation.isLoaded) UnityEditor.SceneManagement.EditorSceneManager.CloseScene(validation, true);
return true;
''', timeout=60)
        preserve()
        (CHARACTER / "training-verification.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="humanoid-integration-validation")
    verify(parser.parse_args().run_id)
