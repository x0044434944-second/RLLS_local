"""Continue a preserved baseline using measured curriculum success and held-out evaluation."""
import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import time

import walk_pipeline as walk


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def process_alive(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return ctypes.get_last_error() == 5  # Do not assume an inaccessible process has stopped.
    try:
        code = ctypes.c_ulong()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value == 259
    finally:
        kernel.CloseHandle(handle)


@contextmanager
def single_owner(path):
    import msvcrt
    with path.open("a+b") as stream:
        if stream.tell() == 0: stream.write(b"0"); stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError("Another continuation controller owns this target") from error
        try:
            yield
        finally:
            stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def curriculum_metrics(run_id, stage, count=200):
    episodes = [r for r in walk.read_episodes(walk.WALK / f"{run_id}-episodes.jsonl") if r["stage"] == stage][-count:]
    if not episodes:
        return {"episodes": 0, "success_rate": 0.0, "mean_progress_m": 0.0}
    return {"episodes": len(episodes), "success_rate": sum(r["success"] for r in episodes) / len(episodes),
            "mean_progress_m": sum(r["progress"] for r in episodes) / len(episodes)}


def config_for(path, stage, scale, steps, round_number, stagnation):
    import yaml
    config = yaml.safe_load(walk.CONFIG.read_text())
    task = config["behaviors"][walk.BEHAVIOR]
    task.update(max_steps=steps, checkpoint_interval=100000, summary_freq=10000, keep_checkpoints=5)
    # Warm-start the compatible actor, critic, normalization and optimizer; reset only the new run's budget.
    # Restore exploration when progress stalls; otherwise use smaller PPO updates than the baseline.
    exploring = stagnation >= 3 and round_number % 3 == 0
    learning_rate = 0.0003 if exploring else (0.0001 if stagnation >= 2 else 0.0002)
    beta = 0.005 if exploring else 0.002
    task["hyperparameters"].update(learning_rate=learning_rate, beta=beta, learning_rate_schedule="linear")
    config["environment_parameters"] = {
        "walk_stage": {"curriculum": [{"name": f"SuccessGatedStage{stage}", "value": stage}]},
        "walk_obstacle_scale": {"curriculum": [{"name": "TrainingObstacleHeight", "value": scale}]},
    }
    text = yaml.safe_dump(config, sort_keys=False)
    if path.exists() and path.read_text() != text:
        raise RuntimeError("Continuation configuration changed after this round was created")
    if not path.exists(): path.write_text(text, encoding="utf-8")
    return {"learning_rate": learning_rate, "beta": beta, "training_stage": stage, "obstacle_scale": scale}


def evaluation(run_id, config_path, seed, tag):
    label = f"stage3-rfc1-{tag}"
    report_path = walk.WALK / run_id / f"evaluation-{label}.json"
    if report_path.exists():
        report = json.loads(report_path.read_text())
        assert report["seed"] == seed and report["episodes"] == 100 and report["stage"] == 3 and report["rfc_strength"] == 1
        return report
    # Keep interrupted evaluation logs, using a separate attempt rather than overwriting evidence.
    base_tag = tag
    attempt = 1
    while (walk.WALK / run_id / f"evaluation-stage3-rfc1-{tag}.jsonl").exists():
        attempt += 1; tag = f"{base_tag}-attempt{attempt}"
        existing = walk.WALK / run_id / f"evaluation-stage3-rfc1-{tag}.json"
        if existing.exists(): return json.loads(existing.read_text())
    return walk.evaluate(run_id, 100, 3, 1.0, config_path=config_path, seed=seed, tag=tag)


def score(report):
    return (report["success_rate"], report["mean_progress_m"], report["mean_valid_steps"])


def documentation(status, directory):
    baseline = status.get("baseline_evaluation", {})
    rows = ["# 完整障碍道路 50% 目标训练", "",
            f"状态：`{status['state']}`；阶段：`{status['stage']}`；控制器：`{status['target_id']}`。",
            "目标为原完整道路（Stage 3）、RFC=1，冻结策略评估 100 回合成功率 >50%，随后换一个未用于训练的种子复测 100 回合也 >50%。",
            "评估固定原障碍高度、路线、有效交替步与终点稳定要求。训练可以降低横跨道路障碍的高度，转弯挡块保持原高度。", "",
            f"基线：`{status['baseline']}`；完整道路成功率 {baseline.get('success_rate', 0):.0%}。",
            "当前 200 万步基线独立保存，后续每轮在新目录继承兼容检查点，不覆盖原始结果。每轮 50 万步，16 路合计。", "",
            "| 后续运行 | 训练课程 | 高度系数 | 末 200 回合成功率 | 完整道路 100 回合 | 平均进度 m |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in status.get("rounds", []):
        rows.append(f"| `{r['run_id']}` | {r['training_stage']} | {r['obstacle_scale']:.2f} | {r['curriculum']['success_rate']:.0%} | {r['evaluation']['success_rate']:.0%} | {r['evaluation']['mean_progress_m']:.2f} |")
    rows += ["", "策略：以最近 200 回合至少 65% 的真实通关率晋级课程；完整课程从较低横向障碍逐渐增加到原高度。较小学习率和熵权重用于微调，连续停滞时提高探索并回退一个训练难度。评估始终使用原完整课程。",
             f"状态文件：`{directory.relative_to(walk.ROOT).as_posix()}/status.json`。每轮配置、日志、检查点、评估单独保存。", ""]
    if status.get("confirmation"):
        c = status["confirmation"]
        rows += [f"复测：种子 {c['seed']}，100 回合成功率 {c['success_rate']:.0%}。", ""]
    if status.get("published"):
        rows += [f"达标模型：`{status['published']['model']}`；预览：`{status['published']['preview']}`。", ""]
    if status.get("paused_scene_application"):
        a = status["paused_scene_application"]
        rows += [f"暂停后应用的模型：`{a['run_id']}`，最近完整道路评估 {a['success_rate']:.0%}。预览场景：`{a['preview']}`，按 Play 使用 RFC=1、原高度障碍运行。", ""]
    if status.get("error"): rows += [f"错误：`{status['error']}`。", ""]
    (walk.ROOT / "Tools/CharacterPlan/WALK_TARGET50_PROGRESS.md").write_text("\n".join(rows), encoding="utf-8")


def run(baseline, target_id, round_steps=500000, resume_paused=False):
    if not all(c.isalnum() or c in "_-" for c in target_id): raise ValueError("Invalid target ID")
    directory = walk.WALK / target_id
    directory.mkdir(exist_ok=True)
    status_path = directory / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        assert status["baseline"] == baseline and status["round_steps"] == round_steps
        if status["state"] == "complete": print("Target already achieved", flush=True); return
        if status["state"] == "paused" and not resume_paused:
            print("Training is paused by the user. Use --resume only when resuming is authorized.", flush=True)
            return
        if status["state"] == "paused" and resume_paused:
            pause_marker = directory / "pause-request.json"
            if pause_marker.exists(): pause_marker.unlink()
    else:
        status = {"target_id": target_id, "baseline": baseline, "state": "running", "stage": "waiting-baseline",
                  "round_steps": round_steps, "lanes": 16, "threshold": 0.5, "rounds": [], "confirmation_attempts": 0,
                  "started_unix": time.time()}
    def update(stage, **values):
        status.update(stage=stage, pid=os.getpid(), updated_unix=time.time(), **values)
        write_json(status_path, status)
        write_json(walk.WALK / "target-training.json", {"target_id": target_id, "status_path": str(status_path),
                   "pid": os.getpid(), "state": status["state"], "stage": stage, "current_run": status.get("current_run")})
        documentation(status, directory)
        print(json.dumps({"stage": stage, **values}), flush=True)
    try:
        update("waiting-baseline", state="running", error=None)
        while True:
            pipeline_path = walk.WALK / baseline / "pipeline-status.json"
            base = json.loads(pipeline_path.read_text())
            if base["state"] == "complete": break
            if base["state"] == "failed": raise RuntimeError(f"Baseline pipeline failed: {base.get('error')}")
            if not process_alive(base["pid"]): raise RuntimeError("Baseline process stopped before completing its assessment")
            time.sleep(10)
        baseline_eval = json.loads((walk.WALK / baseline / "evaluation-stage3-rfc1.json").read_text())
        low = curriculum_metrics(baseline, 2)
        if "baseline_evaluation" not in status:
            status.update(baseline_evaluation=baseline_eval, baseline_low_curriculum=low,
                          training_stage=3 if low["episodes"] >= 100 and low["success_rate"] >= 0.65 else 2,
                          obstacle_scale=0.5 if low["episodes"] >= 100 and low["success_rate"] >= 0.65 else 1.0,
                          source_run=baseline, best_run=baseline, best_evaluation=baseline_eval, stagnation=0)
        update("baseline-assessed")
        # Publishing the baseline updates the prefab, so the native build manifest must be renewed.
        try: walk.verify_preparation()
        except AssertionError:
            update("rebuild-player"); walk.player()
        update("prepared", physical_config=walk.verify_preparation())
        while True:
            candidate = status.get("candidate", {"run_id": baseline, "evaluation": baseline_eval,
                                                 "config": str(walk.CONFIG)})
            if candidate["evaluation"]["success_rate"] > status["threshold"]:
                attempt = status["confirmation_attempts"]
                seed = 113 + 997 * attempt
                update("confirmation", current_run=candidate["run_id"], confirmation_seed=seed)
                confirmation = evaluation(candidate["run_id"], candidate["config"], seed, f"confirm-{seed}")
                status["confirmation_attempts"] = attempt + 1
                update("confirmation-assessed", confirmation=confirmation)
                if confirmation["success_rate"] > status["threshold"]:
                    artifact = "target50_" + target_id
                    published_path = walk.WALK / candidate["run_id"] / f"published-model-{artifact}.json"
                    update("publish-qualified-model")
                    if published_path.exists() and json.loads(published_path.read_text()).get("preview", "").endswith(f"_{artifact}.unity"):
                        published = json.loads(published_path.read_text())
                    else:
                        published = walk.publish(candidate["run_id"], artifact_name=artifact)
                    update("verify-unity-inference", published=published)
                    walk.verify_inference(candidate["run_id"], artifact_name=artifact)
                    update("complete", state="complete", qualified_run=candidate["run_id"],
                           total_additional_steps=sum(r["final_step"] for r in status["rounds"]))
                    return
            index = len(status["rounds"]) + 1
            run_id = f"{target_id}-r{index:03d}"
            # Keep logs from an interrupted run which never reached its first checkpoint.
            suffix = 0
            original_id = run_id
            while (walk.STATE / "results" / run_id).exists() and not (walk.STATE / "results" / run_id / walk.BEHAVIOR / "checkpoint.pt").is_file():
                suffix += 1; run_id = f"{original_id}-retry{suffix}"
            config_path = directory / f"round-{index:03d}.yaml"
            strategy = config_for(config_path, status["training_stage"], status["obstacle_scale"], round_steps, index, status["stagnation"])
            update("training", current_run=run_id, current_strategy=strategy, initialization=status["source_run"])
            training_path = walk.WALK / f"{run_id}-training.json"
            if not training_path.exists():
                resume = (walk.STATE / "results" / run_id).exists()
                walk.train(run_id, config_path=config_path, resume=resume,
                           initialize_from=None if resume else status["source_run"], seed=71 + index)
            training = json.loads(training_path.read_text())
            metrics = curriculum_metrics(run_id, status["training_stage"])
            update("evaluate-full-course", current_run=run_id)
            full = evaluation(run_id, config_path, 91, "target-seed91")
            improved = score(full) > score(status["best_evaluation"])
            if improved: status.update(best_run=run_id, best_evaluation=full, stagnation=0)
            else: status["stagnation"] += 1
            round_record = {"run_id": run_id, **strategy, "curriculum": metrics, "evaluation": full,
                            "final_step": training["final_step"], "initialization": status["source_run"]}
            status["rounds"].append(round_record)
            status["candidate"] = {"run_id": run_id, "evaluation": full, "config": str(config_path)}
            # A success gate is based on actual alternating-walk completions, rather than accumulated reward.
            if metrics["episodes"] >= 100 and metrics["success_rate"] >= 0.65:
                if status["training_stage"] == 2: status.update(training_stage=3, obstacle_scale=0.5)
                elif status["obstacle_scale"] < 1: status["obstacle_scale"] = min(1.0, status["obstacle_scale"] + 0.25)
                status["source_run"] = run_id
                status["stagnation"] = 0
            elif status["stagnation"] >= 4:
                # Rehearse easier obstacles while retaining the same full route and unchanged evaluation.
                status["obstacle_scale"] = max(0.25, status["obstacle_scale"] - 0.25)
                status["source_run"] = status["best_run"]
            elif metrics["success_rate"] >= 0.25 or improved:
                status["source_run"] = run_id
            else:
                status["source_run"] = status["best_run"]
            update("round-assessed", last_round=round_record,
                   total_additional_steps=sum(r["final_step"] for r in status["rounds"]))
    except Exception as error:
        update(status["stage"], state="failed", error=str(error)[-3000:])
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="obstacle-walk-2m-physics64-20261012")
    parser.add_argument("--target-id", default="walk-target50-physics64-20261012")
    parser.add_argument("--round-steps", type=int, default=500000)
    parser.add_argument("--resume", action="store_true", help="Explicitly resume a user-paused controller")
    args = parser.parse_args()
    lock_dir = walk.WALK / args.target_id
    lock_dir.mkdir(exist_ok=True)
    with single_owner(lock_dir / "controller.lock"):
        run(args.baseline, args.target_id, args.round_steps, resume_paused=args.resume)
