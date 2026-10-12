"""Project-isolated obstacle walking build, bounded CUDA training, and evaluation."""
from pathlib import Path
from collections import Counter
import argparse
import json
import hashlib
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/MLAgents"))
from runtime import configure, STATE
from unity_rpc import execute
from character_pipeline import refresh, result, preserve, run_in_play_mode, state, wait_ready

configure()
from fast_protobuf import enable as enable_observation_decoder
enable_observation_decoder()
WALK = STATE / "walk"
WALK.mkdir(exist_ok=True)
PLAYER = STATE / "builds/obstacle-walk/ObstacleWalk.exe"
CONFIG = ROOT / "Tools/MLAgents/config/obstacle-walk.yaml"
BEHAVIOR = "HumanoidObstacleWalk"


def physics_inputs():
    paths = sorted((ROOT / "Assets/Characters/PhysicalHumanoid/Runtime").glob("*.cs"))
    paths += [ROOT / p for p in ["Assets/Characters/PhysicalHumanoid/Definitions/HumanoidDefinition.asset",
              "Assets/Characters/PhysicalHumanoid/Definitions/StandingPose.asset",
              "Assets/Characters/PhysicalHumanoid/Prefabs/ObstacleWalker.prefab", "Assets/Scenes/RL/ObstacleCourse.unity"]]
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def native_files():
    return {p.relative_to(PLAYER.parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(PLAYER.parent.rglob("*"))
            if p.is_file() and "/ML-Agents/Timers/" not in p.relative_to(PLAYER.parent).as_posix()}


def verify_preparation():
    validation = json.loads((WALK / "validation.json").read_text())
    support = validation.get("loaded_standing", {})
    assert validation.get("passed") and support.get("solverIterations") == 64 and support.get("solverVelocityIterations") == 16, "Run the corrected loaded-standing validation first"
    assert len(support.get("trials", [])) == 3 and all(t["seconds"] >= 30 for t in support["trials"]), "Three 30-second support trials are required"
    manifest = json.loads((WALK / "player-manifest.json").read_text())
    assert manifest["physics_inputs"] == physics_inputs(), "Physics assets changed; rebuild the training player"
    assert manifest["player_sha256"] == hashlib.sha256(PLAYER.read_bytes()).hexdigest(), "Training player changed after verification"
    configuration = {"solverIterations": 64, "solverVelocityIterations": 16, "player_sha256": manifest["player_sha256"]}
    artifacts = manifest.get("native_artifacts")
    if artifacts is None and "native_files" in manifest:
        artifacts = {k: v for k, v in manifest["native_files"].items() if "/ML-Agents/Timers/" not in k}
    if artifacts is not None:
        assert artifacts == native_files(), "Native player artifacts changed after the verified build"
        configuration["native_manifest_sha256"] = hashlib.sha256(json.dumps(artifacts, sort_keys=True).encode()).hexdigest()
    return configuration


def build():
    initial = wait_ready()
    refresh()
    report = result(execute("return Project.PhysicalHumanoid.Editor.ObstacleWalkBuilder.Build();", timeout=90))
    (WALK / "build-report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    preserve(initial)


def validate():
    initial = wait_ready()
    refresh()
    run_in_play_mode("return Project.PhysicalHumanoid.Editor.ObstacleWalkValidator.Run();")
    preserve(initial)


def player():
    initial = wait_ready()
    refresh()
    marker = WALK / "player-build.json"
    if marker.exists():
        marker.unlink()
    try:
        execute("return Project.PhysicalHumanoid.Editor.ObstacleWalkBuilder.BuildPlayer();", timeout=600)
    except (OSError, RuntimeError) as error:
        # A long native Unity build can disconnect the MCP transport; its durable report is authoritative.
        print(f"Waiting for build completion report after transport interruption: {str(error)[:200]}", flush=True)
    end = time.monotonic() + 900
    while time.monotonic() < end:
        if marker.exists() and PLAYER.is_file():
            native = json.loads(marker.read_text())
            assert native.get("solverIterations") == 64 and native.get("solverVelocityIterations") == 16, "Native player physics configuration is stale"
            (WALK / "player-manifest.json").write_text(json.dumps({"physics_inputs": physics_inputs(),
                "player_sha256": hashlib.sha256(PLAYER.read_bytes()).hexdigest(), "native_artifacts": native_files(),
                "manifest_format": 2, "native": native}, indent=2))
            print("Isolated walk player built:", marker.read_text(), flush=True)
            preserve(initial)
            return
        time.sleep(2)
    raise RuntimeError("Walk player build did not finish; inspect Unity console")


def train(run_id, smoke=False, resume=False, config_path=CONFIG, initialize_from=None, seed=71):
    import yaml
    if not run_id or not all(c.isalnum() or c in "_-" for c in run_id):
        raise ValueError("Invalid run ID")
    if not PLAYER.is_file():
        raise FileNotFoundError("Build the isolated walk player first")
    physical_config = verify_preparation()
    run_dir = STATE / "results" / run_id
    if run_dir.exists() and not resume:
        raise RuntimeError("Use a fresh run ID; existing results will not be overwritten")
    config_path = Path(config_path).resolve()
    if not config_path.is_relative_to(ROOT):
        raise ValueError("Training configuration must remain inside this project")
    if resume and initialize_from:
        raise ValueError("Resume and initialization are mutually exclusive")
    if initialize_from:
        if not all(c.isalnum() or c in "_-" for c in initialize_from):
            raise ValueError("Invalid initialization run ID")
        if not (STATE / "results" / initialize_from / BEHAVIOR / "checkpoint.pt").is_file():
            raise FileNotFoundError("Initialization checkpoint is missing")
    if smoke:
        config = yaml.safe_load(config_path.read_text())
        task = config["behaviors"][BEHAVIOR]
        task.update(max_steps=8192, summary_freq=1024, checkpoint_interval=4096, time_horizon=32)
        task["hyperparameters"].update(batch_size=128, buffer_size=1024)
        task["network_settings"].update(hidden_units=64, num_layers=2)
        config_path = WALK / "smoke.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    max_steps = int(yaml.safe_load(config_path.read_text())["behaviors"][BEHAVIOR]["max_steps"])
    if max_steps <= 0: raise ValueError("Positive training budget required")
    directory = WALK / run_id
    directory.mkdir(exist_ok=True)
    config_snapshot = directory / "training-config.yaml"
    if config_snapshot.exists() and config_snapshot.read_bytes() != config_path.read_bytes():
        raise RuntimeError("Preserve the original configuration of an existing run")
    if not config_snapshot.exists(): shutil.copy2(config_path, config_snapshot)
    log = WALK / f"{run_id}.log"
    episode_log = WALK / f"{run_id}-episodes.jsonl"
    args = [sys.executable, "-B", str(ROOT / "Tools/MLAgents/train.py"), str(config_path), "--run-id", run_id,
            "--env", str(PLAYER), "--no-graphics", "--torch-device", "cuda", "--seed", str(seed), "--base-port", "5020", "--project-direct-env",
            "--results-dir", str(STATE / "results")]
    if resume:
        args += ["--resume"]
    if initialize_from:
        args += ["--initialize-from", initialize_from]
    args += ["--env-args", "--walk-log", str(episode_log), "--walk-seed", str(seed), "-job-worker-count", "4", "-logFile", str(WALK / f"{run_id}-player.log")]
    with log.open("a" if resume else "w", encoding="utf-8") as output:
        process = subprocess.Popen(args, cwd=ROOT, stdout=output, stderr=output, creationflags=subprocess.CREATE_NO_WINDOW)
    started = time.monotonic()
    status = {"run_id": run_id, "pid": process.pid, "smoke": smoke, "max_steps": max_steps,
              "config": str(config_snapshot), "initialize_from": initialize_from, "seed": seed,
              "physical_config": physical_config,
              "lanes": 16, "log": str(log), "episodes": str(episode_log), "state": "running"}
    (WALK / "active-training.json").write_text(json.dumps(status, indent=2))
    print(f"CUDA training started: {run_id}, PID {process.pid}, 16 lanes, max_steps={status['max_steps']}", flush=True)
    previous_summary = ""
    try:
        while process.poll() is None:
            text = log.read_text(errors="replace")
            summaries = [line for line in text.splitlines() if "HumanoidObstacleWalk. Step:" in line or "lesson" in line.lower()]
            if summaries and summaries[-1] != previous_summary:
                previous_summary = summaries[-1]
                print(previous_summary, flush=True)
            if smoke and time.monotonic() - started > 600:
                raise RuntimeError("Short training did not finish within ten minutes")
            time.sleep(2)
        if process.returncode != 0:
            raise RuntimeError(f"Trainer failed ({process.returncode}):\n{log.read_text(errors='replace')[-7000:]}")
        if initialize_from:
            trainer_log = log.read_text(errors="replace")
            assert "Initializing from" in trainer_log and "Failed to load for module" not in trainer_log, "Checkpoint initialization did not succeed"
        player_log = (WALK / f"{run_id}-player.log").read_text(errors="replace")
        assert "[Walk Physics] schema=physical-humanoid-obstacle-walk-v2; solver=64/16; bodies=16" in player_log, "Player did not confirm corrected physics at runtime"
        for message in ["Fewer observations", "More observations", "Exception", "NaN"]:
            assert message not in player_log, f"Invalid Unity training log: {message}"
        training_status = json.loads((run_dir / "run_logs/training_status.json").read_text())
        final_step = training_status[BEHAVIOR]["final_checkpoint"]["steps"]
        assert final_step >= status["max_steps"], final_step
        import onnx
        model = run_dir / f"{BEHAVIOR}.onnx"
        onnx.checker.check_model(onnx.load(str(model)))
        import torch
        checkpoint = torch.load(str(run_dir / BEHAVIOR / "checkpoint.pt"), weights_only=False)
        def devices(value):
            if isinstance(value, torch.Tensor): return {str(value.device)}
            if isinstance(value, dict): return set().union(*(devices(v) for v in value.values()))
            if isinstance(value, (list, tuple)): return set().union(*(devices(v) for v in value))
            return set()
        tensor_devices = sorted(devices(checkpoint))
        assert any(d.startswith("cuda:") for d in tensor_devices), tensor_devices
        records = read_episodes(episode_log)
        assert {r["lane"] for r in records} == set(range(16)), "All sixteen lanes must produce episodes"
        status.update(state="complete", final_step=final_step, seconds=time.monotonic() - started,
                      checkpoint_devices=tensor_devices, model=str(model), stage_episodes=dict(Counter(r["stage"] for r in records)))
        (WALK / f"{run_id}-training.json").write_text(json.dumps(status, indent=2))
        print("Bounded training and ONNX export completed:", json.dumps(status), flush=True)
    except Exception as error:
        status.update(state="failed", error=str(error)[-3000:])
        raise
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=20)
            status["state"] = "interrupted"
        (WALK / "active-training.json").write_text(json.dumps(status, indent=2))


def read_episodes(path):
    if not path.exists(): return []
    records = []
    for line in path.read_text(errors="replace").splitlines():
        try: records.append(json.loads(line))
        except json.JSONDecodeError: pass  # A final line may still be being written by the player.
    return records


def publish(run_id, artifact_name="2m"):
    if not all(c.isalnum() or c in "_-" for c in artifact_name): raise ValueError("Invalid artifact name")
    initial = wait_ready()
    if initial["playing"]: raise RuntimeError("Preserve existing user Play Mode")
    source = STATE / "results" / run_id / f"{BEHAVIOR}.onnx"
    model_path = f"Assets/Characters/PhysicalHumanoid/Models/HumanoidObstacleWalk_{artifact_name}.onnx"
    preview_path = f"Assets/Scenes/RL/ObstacleWalkPreview_{artifact_name}.unity"
    destination = ROOT / model_path
    destination.parent.mkdir(exist_ok=True)
    if destination.exists() and destination.read_bytes() != source.read_bytes():
        raise RuntimeError("A different published walking model exists; preserve it")
    shutil.copy2(source, destination)
    refresh()
    code = "return Project.PhysicalHumanoid.Editor.WalkModelPublisher.Publish();" if artifact_name == "2m" else (
        f"return Project.PhysicalHumanoid.Editor.WalkModelPublisher.Publish({json.dumps(model_path)}, {json.dumps(preview_path)});")
    published = result(execute(code, timeout=90))
    published.update(run_id=run_id, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    report_name = "published-model.json" if artifact_name == "2m" else f"published-model-{artifact_name}.json"
    (WALK / run_id / report_name).write_text(json.dumps(published, indent=2))
    preserve(initial)
    print("Unity walking model and single-road preview published:", json.dumps(published), flush=True)
    return published


def transition_play_mode(playing, timeout=120):
    try:
        execute(f"EditorApplication.isPlaying = {'true' if playing else 'false'}; return true;")
    except (OSError, RuntimeError) as error:
        # A domain reload can disconnect the command after Unity has applied it. Verify state rather than replay it.
        print(f"Waiting for Unity Play Mode transition after MCP interruption: {str(error)[:160]}", flush=True)
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            current = state()
            if current["playing"] == playing and not current["compiling"] and not current["updating"]:
                return current
        except (OSError, RuntimeError):
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Unity did not finish the Play Mode transition to {playing}")


def verify_inference(run_id, artifact_name="2m"):
    if not all(c.isalnum() or c in "_-" for c in artifact_name): raise ValueError("Invalid artifact name")
    initial = wait_ready()
    if initial["playing"]: raise RuntimeError("Preserve existing user Play Mode")
    scene_path = f"Assets/Scenes/RL/ObstacleWalkPreview_{artifact_name}.unity"
    initial_timestep = result(execute("return Time.fixedDeltaTime;"))
    opened = False
    try:
        execute(f'''
var existing = UnityEngine.SceneManagement.SceneManager.GetSceneByPath("{scene_path}");
if (existing.IsValid() && existing.isLoaded) throw new System.Exception("Preserve already open preview");
var preview = UnityEditor.SceneManagement.EditorSceneManager.OpenScene("{scene_path}", UnityEditor.SceneManagement.OpenSceneMode.Additive);
UnityEngine.SceneManagement.SceneManager.SetActiveScene(preview); return true;
''')
        opened = True
        transition_play_mode(True)
        execute(f'''
var original=UnityEngine.SceneManagement.SceneManager.GetSceneByPath({json.dumps(initial["scene"])});
if(original.IsValid() && original.isLoaded) foreach(var root in original.GetRootGameObjects()) root.SetActive(false);
Time.fixedDeltaTime=0.01f; return true;
''')
        end = time.monotonic() + 90
        while time.monotonic() < end:
            probe = result(execute(f'''
var scene = UnityEngine.SceneManagement.SceneManager.GetSceneByPath("{scene_path}");
var actor = scene.GetRootGameObjects().SelectMany(g=>g.GetComponentsInChildren<Project.PhysicalHumanoid.HumanoidWalkAgent>()).Single();
var actions = actor.GetStoredActionBuffers().ContinuousActions;
return new {{ observations=actor.ObservationSnapshot().Length, steps=Unity.MLAgents.Academy.Instance.TotalStepCount,
    finite=actor.GetComponent<Project.PhysicalHumanoid.PhysicalHumanoidRig>().IsFinite(),
    actions=actions.Length, finiteActions=actions.ToArray().All(Project.PhysicalHumanoid.PhysicalHumanoidRig.Finite),
    nonzeroActions=actions.ToArray().Any(a=>System.Math.Abs(a)>0.0001f),
    rejected=actor.GetComponent<Project.PhysicalHumanoid.JointPoseController>().RejectedNonFiniteActions }};
'''))
            assert probe["finite"] and probe["finiteActions"] and probe["rejected"] == 0, probe
            if probe["steps"] >= 128 and probe["actions"] == 34 and probe["nonzeroActions"]: break
            time.sleep(0.5)
        else: raise RuntimeError("Live Barracuda inference did not produce walking actions")
        assert probe["observations"] == 430, probe
        probe.update(passed=True, run_id=run_id)
        report_name = "unity-inference.json" if artifact_name == "2m" else f"unity-inference-{artifact_name}.json"
        (WALK / run_id / report_name).write_text(json.dumps(probe, indent=2))
        print("Live Unity Barracuda walking inference passed:", json.dumps(probe), flush=True)
    finally:
        if opened:
            if wait_ready()["playing"]:
                transition_play_mode(False)
            execute(f'''
var original=UnityEngine.SceneManagement.SceneManager.GetSceneByPath({json.dumps(initial["scene"])});
if(original.IsValid() && original.isLoaded) UnityEngine.SceneManagement.SceneManager.SetActiveScene(original);
var preview=UnityEngine.SceneManagement.SceneManager.GetSceneByPath("{scene_path}");
if(preview.IsValid() && preview.isLoaded) UnityEditor.SceneManagement.EditorSceneManager.CloseScene(preview,true); return true;
''')
            execute(f"Time.fixedDeltaTime={initial_timestep:.9g}f; return true;")
        preserve(initial)


def assess(run_id):
    training = json.loads((WALK / f"{run_id}-training.json").read_text())
    directory = WALK / run_id
    reports = [json.loads((directory / f"evaluation-{label}.json").read_text())
               for label in ["stage3-rfc1", "stage1-rfc1", "stage3-rfc0"]]
    records = read_episodes(WALK / f"{run_id}-episodes.jsonl")
    stages = {str(s): {"episodes": sum(r["stage"] == s for r in records),
                       "successes": sum(r["stage"] == s and r["success"] for r in records)} for s in range(4)}
    report = {"training": training, "stage_results": stages, "evaluations": reports,
              "target_success_rate": 0.8, "target_met": reports[0]["success_rate"] >= 0.8}
    (directory / "assessment.json").write_text(json.dumps(report, indent=2))
    lines = ["# 200 万步障碍行走评估", "", f"运行 `{run_id}`，16 条道路汇总决策步 `{training['final_step']:,}`，CUDA 检查点 `{training['checkpoint_devices']}`。",
             f"实际训练时间 {training['seconds']/60:.1f} 分钟。训练课程的逐回合统计：`{json.dumps(stages)}`。", "",
             "| 独立评估 | 回合 | 成功率 | 平均进度 m | 平均有效交替步 | RFC RMS N | 平均胸部倾角 ° |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, r in zip(["完整道路，RFC=1", "平地，RFC=1", "完整道路，RFC=0"], reports):
        lines.append(f"| {label} | {r['episodes']} | {r['success_rate']:.0%} | {r['mean_progress_m']:.3f} | {r['mean_valid_steps']:.2f} | {r['mean_rfc_force_rms_N']:.1f} | {r['mean_torso_tilt_degrees']:.1f} |")
    lines += ["", "完整道路达到本轮 80% 通关目标。" if report["target_met"] else "完整道路未达到 80% 通关目标。此次结果不能视为已经学会稳定障碍行走。",
              "", "评估固定种子 91，使用导出兼容的随机策略，完全关闭训练更新。带 RFC 为本阶段正式结果，关闭 RFC 仅用于比较辅助依赖。", ""]
    for label, r in zip(["完整道路带辅助", "平地带辅助", "完整道路无辅助"], reports):
        lines += [f"{label}失败/结束原因：`{json.dumps(r['failure_reasons'])}`。最大进度 {r['maximum_progress_m']:.3f} m，平均双脚腾空事件 {r['mean_jump_events']:.2f}，RFC 饱和比例 {r['mean_rfc_saturation']:.2%}。", ""]
    lines += ["机器报告及逐回合日志：`.mlagents/walk/" + run_id + "/`。训练检查点与 ONNX：`.mlagents/results/" + run_id + "/`。", "",
              "训练严格止于本轮预算，仅有最后并行批次的步数粒度误差，没有追加训练。原模型、编辑场景和项目物理设置已保留。"]
    (ROOT / "Tools/CharacterPlan/WALK_2M_EVALUATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Assessment written, full-course target met:", report["target_met"], flush=True)
    return report


def evaluate(run_id, episodes=100, stage=3, strength=1.0, config_path=CONFIG, seed=91, tag=None):
    import numpy as np
    import torch
    import yaml
    from mlagents_envs.environment import UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
    from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel
    from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
    from mlagents.trainers.settings import TrainerSettings
    from mlagents.trainers.policy.torch_policy import TorchPolicy
    from mlagents_envs.base_env import ActionTuple
    label = f"stage{stage}-rfc{strength:g}"
    if tag:
        if not all(c.isalnum() or c in "_-" for c in tag): raise ValueError("Invalid evaluation tag")
        label += f"-{tag}"
    directory = WALK / run_id
    directory.mkdir(exist_ok=True)
    log = directory / f"evaluation-{label}.jsonl"
    if log.exists(): raise RuntimeError("Evaluation log already exists; preserve previous evaluation")
    channel = EngineConfigurationChannel()
    stats_channel = StatsSideChannel()
    parameters = EnvironmentParametersChannel()
    parameters.set_float_parameter("walk_obstacle_scale", 0.25)
    channel.set_configuration_parameters(time_scale=20, target_frame_rate=-1, capture_frame_rate=0)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    environment = UnityEnvironment(file_name=str(PLAYER), seed=seed, no_graphics=True, base_port=5025, timeout_wait=120,
        side_channels=[channel, stats_channel, parameters], additional_args=["--walk-eval", "--walk-stage", str(stage), "--walk-rfc", str(strength),
        "--walk-log", str(log), "--walk-seed", str(seed), "-job-worker-count", "4", "-logFile", str(directory / f"player-{label}.log")])
    policy = None
    started = time.monotonic()
    try:
        environment.reset()
        name = next(iter(environment.behavior_specs))
        spec = environment.behavior_specs[name]
        assert spec.action_spec.continuous_size == 34 and spec.observation_specs[0].shape == (430,), spec
        settings = TrainerSettings.structure(yaml.safe_load(Path(config_path).read_text())["behaviors"][BEHAVIOR], TrainerSettings)
        policy = TorchPolicy(seed, spec, settings, condition_sigma_on_obs=False, separate_critic=True)
        saved = torch.load(str(STATE / "results" / run_id / BEHAVIOR / "checkpoint.pt"), weights_only=False)
        policy.actor.load_state_dict(saved["Policy"], strict=True)
        policy.actor.eval()
        while time.monotonic() - started < 1800:
            decisions, terminals = environment.get_steps(name)
            if len(decisions):
                assert all(np.isfinite(obs).all() for obs in decisions.obs)
                # Match this pinned ML-Agents version's exported stochastic policy and its /3 action scaling.
                with torch.no_grad(): action = policy.get_action(decisions, 0).env_action
                assert np.isfinite(action.continuous).all()
                environment.set_actions(name, action)
            environment.step()
            stats_channel.get_and_reset_stats()
            records = read_episodes(log)
            if len(records) >= episodes: break
        else: raise RuntimeError("Evaluation timed out")
    finally:
        environment.close()
    records = read_episodes(log)[:episodes]
    assert len(records) == episodes
    assert all(abs(r["obstacleScale"] - 1.0) < 1e-6 for r in records), "Evaluation must ignore reduced training obstacle heights"
    report = {"run_id": run_id, "episodes": episodes, "stage": stage, "rfc_strength": strength,
              "seed": seed, "policy": "export-compatible stochastic PPO, no training updates", "seconds": time.monotonic() - started,
              "obstacle_scale": 1.0, "evaluation_height_guard_passed": True,
              "success_rate": sum(r["success"] for r in records) / episodes,
              "failure_reasons": dict(Counter(r["reason"] for r in records)),
              "mean_progress_m": float(np.mean([r["progress"] for r in records])),
              "maximum_progress_m": max(r["progress"] for r in records),
              "mean_valid_steps": float(np.mean([r["validSteps"] for r in records])),
              "mean_valid_step_distance_m": float(np.mean([r["validStepDistance"] for r in records])),
              "mean_jump_events": float(np.mean([r["jumps"] for r in records])),
              "mean_episode_seconds": float(np.mean([r["seconds"] for r in records])),
              "mean_rfc_force_rms_N": float(np.mean([r["rfcForceRms"] for r in records])),
              "mean_rfc_saturation": float(np.mean([r["rfcSaturation"] for r in records])),
              "mean_torso_tilt_degrees": float(np.mean([r["meanTiltDegrees"] for r in records])),
              "mean_foot_slip_m2_s2": float(np.mean([r["footSlip"] for r in records])),
              "mean_velocity_error_m_s": float(np.mean([r["velocityError"] for r in records])), "episode_log": str(log)}
    (directory / f"evaluation-{label}.json").write_text(json.dumps(report, indent=2))
    print("Evaluation completed:", json.dumps(report), flush=True)
    return report


def run_pipeline(run_id, episodes=100, smoke=False, resume=False):
    if not run_id or not all(c.isalnum() or c in "_-" for c in run_id):
        raise ValueError("Invalid run ID")
    directory = WALK / run_id
    directory.mkdir(exist_ok=True)
    status_path = directory / "pipeline-status.json"
    status = {"run_id": run_id, "pid": os.getpid(), "state": "running", "stage": "preparation",
              "max_steps": 2000000, "lanes": 16, "evaluation_episodes_per_group": episodes,
              "started_unix": time.time()}
    def stage(name):
        status.update(stage=name, updated_unix=time.time())
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(status, indent=2))
        temporary.replace(status_path)
    try:
        stage("preparation"); verify_preparation()
        if smoke:
            stage("preflight"); train(run_id + "-preflight", smoke=True)
        stage("training"); train(run_id, resume=resume)
        for name, walk_stage, strength in [("full-course-rfc",3,1.0),("flat-rfc",1,1.0),("full-course-no-rfc",3,0.0)]:
            stage("evaluation-"+name); evaluate(run_id,episodes,walk_stage,strength)
        stage("assessment"); assess(run_id)
        stage("unity-publish"); publish(run_id)
        stage("unity-inference"); verify_inference(run_id)
        status["state"] = "complete"; stage("complete")
    except Exception as error:
        status.update(state="failed", error=str(error)[-3000:]); stage(status["stage"])
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["build", "validate", "player", "smoke", "train", "evaluate", "publish", "inference", "assess", "start", "run", "all"])
    parser.add_argument("--run-id", default="obstacle-walk-2m-physics64-20261012")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    if args.action == "build": build()
    elif args.action == "validate": validate()
    elif args.action == "player": player()
    elif args.action == "smoke": train(args.run_id, smoke=True, resume=args.resume)
    elif args.action == "train": train(args.run_id, resume=args.resume)
    elif args.action == "publish": publish(args.run_id)
    elif args.action == "inference": verify_inference(args.run_id)
    elif args.action == "assess": assess(args.run_id)
    elif args.action == "evaluate":
        evaluate(args.run_id, args.episodes, 3, 1.0)
        evaluate(args.run_id, args.episodes, 1, 1.0)
        evaluate(args.run_id, args.episodes, 3, 0.0)
    elif args.action in ["start", "run", "all"]:
        if args.action == "all": build(); validate(); player()
        run_pipeline(args.run_id,args.episodes,smoke=args.action == "start",resume=args.resume)
