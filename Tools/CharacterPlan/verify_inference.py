"""Verify this humanoid's exported policy in Unity, then remove owned temporary assets."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/MLAgents"))
from unity_rpc import execute
from character_pipeline import wait_ready, state, preserve, result
from verify_training import wait_play

ASSET_PATH = "Assets/__HumanoidInferenceValidation"
SCENE = "Assets/Scenes/RL/CharacterValidation.unity"
OWNER = "New_RL physical humanoid inference validation"


def verify(run_id):
    if not run_id or not all(c.isalnum() or c in "_-" for c in run_id):
        raise ValueError("Invalid run ID")
    initial = wait_ready()
    if initial["playing"]:
        raise RuntimeError("The verifier will not interrupt existing user Play Mode")
    opened = False
    owned = False
    target = ROOT / ASSET_PATH
    if target.exists():
        raise RuntimeError("Temporary inference directory already exists; preserve its contents")
    model = ROOT / ".mlagents/results" / run_id / "HumanoidStanding.onnx"
    if not model.is_file():
        raise FileNotFoundError(model)
    report = {"run_id": run_id, "passed": False}
    try:
        is_open = result(execute(f'var s = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({json.dumps(SCENE)}); return s.IsValid() && s.isLoaded;'))
        if is_open:
            raise RuntimeError("Validation scene is already open; preserve its user changes")
        target.mkdir()
        (target / "owner.txt").write_text(OWNER)
        owned = True
        shutil.copy2(model, target / "HumanoidStanding.onnx")
        execute(f'AssetDatabase.ImportAsset("{ASSET_PATH}/HumanoidStanding.onnx", ImportAssetOptions.ForceSynchronousImport); return true;', timeout=60)
        execute(f'''
var scene = UnityEditor.SceneManagement.EditorSceneManager.OpenScene({json.dumps(SCENE)}, UnityEditor.SceneManagement.OpenSceneMode.Additive);
UnityEngine.SceneManagement.SceneManager.SetActiveScene(scene); return true;
''', timeout=60)
        opened = True
        imported = result(execute(f'''
var model = AssetDatabase.LoadAssetAtPath<Unity.Barracuda.NNModel>("{ASSET_PATH}/HumanoidStanding.onnx");
if (model == null) throw new System.InvalidOperationException("Barracuda failed to import this humanoid policy");
var scene = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({json.dumps(SCENE)});
var agent = scene.GetRootGameObjects().SelectMany(g => g.GetComponentsInChildren<Project.PhysicalHumanoid.HumanoidAgent>()).Single();
var behavior = agent.GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
behavior.Model = model;
behavior.BehaviorType = Unity.MLAgents.Policies.BehaviorType.InferenceOnly;
behavior.InferenceDevice = Unity.MLAgents.Policies.InferenceDevice.CPU;
return new {{ layers = Unity.Barracuda.ModelLoader.Load(model).layers.Count, imported = true }};
''', timeout=60))
        execute("EditorApplication.isPlaying = true; return true;")
        wait_play(True)
        counters = None
        end = time.monotonic() + 60
        while time.monotonic() < end:
            counters = result(execute(f'''
var scene = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({json.dumps(SCENE)});
var agent = scene.GetRootGameObjects().SelectMany(g => g.GetComponentsInChildren<Project.PhysicalHumanoid.HumanoidAgent>()).Single();
var controller = agent.GetComponent<Project.PhysicalHumanoid.JointPoseController>();
return new {{ actions = agent.ActionCount, episodes = agent.EpisodeCount, observations = agent.ObservationSnapshot().Length,
    finite = agent.GetComponent<Project.PhysicalHumanoid.PhysicalHumanoidRig>().IsFinite(), rejectedActions = controller.RejectedNonFiniteActions,
    finiteActions = controller.LastActions.All(Project.PhysicalHumanoid.PhysicalHumanoidRig.Finite) }};
'''))
            if not counters["finite"] or not counters["finiteActions"] or counters["rejectedActions"]:
                raise RuntimeError(f"Invalid policy or physics state: {counters}")
            if counters["actions"] >= 128:
                break
            time.sleep(0.5)
        assert counters and counters["actions"] >= 128 and counters["observations"] == 335, counters
        report.update(passed=True, model_import=imported, runtime=counters)
        print("Humanoid ONNX import and live Barracuda inference passed:", counters, flush=True)
    finally:
        if opened:
            if state()["playing"]:
                execute("EditorApplication.isPlaying = false; return true;")
                wait_play(False)
            execute(f'''
var original = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({json.dumps(initial["scene"])});
if (original.IsValid() && original.isLoaded) UnityEngine.SceneManagement.SceneManager.SetActiveScene(original);
var validation = UnityEngine.SceneManagement.SceneManager.GetSceneByPath({json.dumps(SCENE)});
if (validation.IsValid() && validation.isLoaded) UnityEditor.SceneManagement.EditorSceneManager.CloseScene(validation, true);
return true;
''', timeout=60)
        if owned:
            assert target.resolve().is_relative_to((ROOT / "Assets").resolve())
            assert (target / "owner.txt").read_text() == OWNER
            # The fixed directory was created by this invocation and its marker was checked.
            execute(f'AssetDatabase.Refresh(); if (!AssetDatabase.DeleteAsset("{ASSET_PATH}")) throw new System.InvalidOperationException("Temporary model cleanup failed"); return true;', timeout=60, safety_checks=False)
            report["temporary_assets_removed"] = not target.exists()
        preserve()
        (ROOT / ".mlagents/character/inference-verification.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="humanoid-integration-20261010")
    verify(parser.parse_args().run_id)
