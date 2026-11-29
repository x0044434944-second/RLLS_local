"""Run Recover PPO in 200,000-step rounds and select the next experiment."""

import argparse
import json
import os
import subprocess
import sys
import time

import yaml

from pathlib import Path
from runtime import ROOT, STATE
from verify_recover import BEHAVIOR, DEFAULT_CONFIG, recover_parameter, run as evaluate

PLAYER = STATE / "builds" / "wasd-recover-position" / "RecoverWalk.exe"
RESULTS = STATE / "results"
TERRAINS = ("Flat", "Obstacle", "Stairs")
LESSONS = ("flat-walk", "controller", "flat-push", "obstacle-and-stairs")
CONTROL_SETTINGS = (
    "recover_step_lead", "recover_swing_time", "recover_support_time",
    "recover_predictive_steps", "recover_landing_radius", "recover_active_upper_body",
    "recover_rfc_boost", "recover_episode_seconds",
    "recover_target_swing_travel", "recover_counter_lean", "recover_terrain_lift",
)


def save_report(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def metric(report, name, terrain="Flat", field="mean"):
    key = name if name.startswith("Recover/") else f"Recover/{terrain}/{name}"
    return report["metrics"].get(key, {}).get(field, 0.0)


def assess(report, level, whole_body=False):
    survival = 1 - metric(report, "Fell")
    distance = metric(report, "Distance")
    steps = metric(report, "Steps")
    swaps = metric(report, "PositionSwaps")
    chain = metric(report, "LongestSwapChain")
    if level == 0:
        score = 2 * survival + min(2, distance / 4) + .10 * swaps + .12 * chain
        passed = (metric(report, "Fell", field="count") >= 12 and
                  distance >= 1.2 and steps >= 4 and survival >= .35 and chain >= 2)
        if whole_body:
            passed &= survival >= .90 and distance >= 2.3
            if report["control_parameters"].get("recover_target_swing_travel", 0.0) > 0.0:
                travel = metric(report, "ActualSwingTravel")
                score += .60 * max(0.0, 1.0 - abs(travel - .45) / .20)
                passed &= .40 <= travel <= .50
    elif level == 1:
        complete = metric(report, "Recover/Commands/Complete")
        coverage = min(metric(report, f"Recover/Commands/{case}", field="count")
                       for case in ("Stop", "Left", "Right", "Reverse", "CameraTurn", "Reversal", "Restart", "Diagonal"))
        score = complete + survival / 2 + .20 * metric(report, "Recover/Commands/Reverse")
        passed = (coverage >= 2 and complete >= .60 and survival >= .35 and
                  metric(report, "Recover/Commands/Stop") >= .40 and
                  metric(report, "Recover/Commands/Reverse") >= .35)
        if whole_body:
            passed &= complete >= .80 and survival >= .85
    elif level == 2:
        reached = metric(report, "Impacts")
        no_fall = metric(report, "NoFall3s")
        resume = metric(report, "Resume5s")
        score = reached * (no_fall + resume) + survival / 2
        passed = (metric(report, "NoFall3s", field="count") >= 12 and reached >= .7 and
                  no_fall >= .40 and resume >= .25)
        if whole_body:
            passed &= no_fall >= .75 and resume >= .60
    else:
        obstacle, stairs = (metric(report, "Traversed", terrain) for terrain in TERRAINS[1:])
        score = min(obstacle, stairs) + .35 * (obstacle + stairs)
        passed = (min(obstacle, stairs) >= .25 and
                  min(metric(report, "Traversed", terrain, "count") for terrain in TERRAINS[1:]) >= 12)
        if whole_body:
            obstacle = metric(report, "ClearedObstacle", "Obstacle")
            stairs = metric(report, "TopTread", "Stairs")
            score = min(obstacle, stairs) + .35 * (obstacle + stairs)
            passed = (obstacle >= .60 and stairs >= .40 and
                      min(metric(report, event, terrain, "count") for event, terrain in
                          (("ClearedObstacle", "Obstacle"), ("TopTread", "Stairs"))) >= 12)
    return score, passed


def revise(report, level, params):
    params = dict(params)
    walking = max(1, metric(report, "WalkingLandings"))
    short = metric(report, "ShortTargets") / walking
    missed = metric(report, "MissedTargets") / walking
    error = metric(report, "PlacementErrorSum") / walking
    timeouts = metric(report, "LandingTimeouts")
    if level == 0:
        target_travel = params.get("recover_target_swing_travel", 0.0)
        actual_travel = metric(report, "ActualSwingTravel")
        planned_travel = metric(report, "PlannedSwingTravel")
        if target_travel > 0 and actual_travel < .40 and planned_travel - actual_travel > .045 and params["recover_swing_time"] < 1.24:
            key, value = "recover_swing_time", min(1.24, params["recover_swing_time"] + .08)
            reason = "Extended swing time after measured tracking shortfall on long steps"
        elif target_travel > 0 and actual_travel < .40 and planned_travel < .43 and target_travel < .55:
            key, value = "recover_target_swing_travel", min(.55, target_travel + .035)
            reason = "Expanded preferred landing distance after planned travel stayed short"
        elif short >= .30 and params["recover_step_lead"] < 1.5:
            key, value = "recover_step_lead", min(1.5, params["recover_step_lead"] + .15)
            reason = "Too many planned contacts failed to pass the front foot"
        elif (missed >= .25 or timeouts >= 1 or error >= .12) and params["recover_swing_time"] < 1.2:
            key, value = "recover_swing_time", min(1.2, params["recover_swing_time"] + .10)
            reason = "The physical swing missed reachable targets"
        elif metric(report, "PositionSwaps") >= 1.25 and metric(report, "Fell") >= .65 and params["recover_support_time"] < .22:
            key, value = "recover_support_time", min(.22, params["recover_support_time"] + .04)
            reason = "Alternation occurred but stance transfer still ended in falls"
        elif params["recover_tracking_shape"] < 1:
            key, value = "recover_tracking_shape", min(1, params["recover_tracking_shape"] + .5)
            reason = "Tightened low-speed tracking so standing pays less during walking commands"
        elif params["recover_position_reward"] < .06:
            key, value = "recover_position_reward", min(.06, params["recover_position_reward"] + .01)
            reason = "Strengthened the signal for useful left/right position swaps"
        elif params["recover_support_time"] < .22:
            key, value = "recover_support_time", min(.22, params["recover_support_time"] + .04)
            reason = "Tested a longer double-support transfer after persistent falls"
        elif params["recover_swing_time"] < 1.2:
            key, value = "recover_swing_time", min(1.2, params["recover_swing_time"] + .10)
            reason = "Tested more time to realize the target foot trajectory"
        else:
            return params, "The measured flat-walk failures need another control method"
    elif (level == 1 and params.get("recover_predictive_steps", 0.0) > 0.0 and
          metric(report, "Recover/Commands/Reverse") < .35 and params.get("recover_reverse_practice", 0.0) < .38):
        key, value = "recover_reverse_practice", min(.38, params.get("recover_reverse_practice", 0.0) + .12)
        reason = "Increased reverse-command practice after measured 180-degree failures"
    elif level == 1 and params["recover_command_difficulty"] > .60:
        key, value = "recover_command_difficulty", max(.60, params["recover_command_difficulty"] - .15)
        reason = "Rehearsed simpler turns and stops while keeping the frozen controller suite"
    elif (level == 2 and params.get("recover_predictive_steps", 0.0) > 0.0 and
          metric(report, "RfcSaturation") > .10 and params.get("recover_rfc_boost", 0.0) < .85):
        key, value = "recover_rfc_boost", min(.85, params.get("recover_rfc_boost", 0.0) + .15)
        reason = "Raised grounded RFC budget after saturation during flat push checks"
    elif level == 2 and params["recover_push_scale"] > .55:
        key, value = "recover_push_scale", max(.55, params["recover_push_scale"] - .15)
        reason = "Reduced training impulses while preserving fixed evaluation pushes"
    elif (level == 3 and params.get("recover_predictive_steps", 0.0) > 0.0 and
          max(metric(report, "BlockingTerrainContacts", terrain) for terrain in TERRAINS[1:]) >= 1.0 and
          params["recover_swing_time"] < 1.21):
        key, value = "recover_swing_time", min(1.21, params["recover_swing_time"] + .07)
        reason = "Allowed more swing time after measured obstacle and riser contacts"
    elif level == 3 and params["recover_terrain_scale"] > .55:
        key, value = "recover_terrain_scale", max(.55, params["recover_terrain_scale"] - .15)
        reason = "Rehearsed lower obstacles and stairs while preserving held-out geometry"
    else:
        return params, "The measured failures need another control method"
    previous = params.get(key, 0.0)
    params[key] = round(value, 3)
    return params, f"{reason}. {key}: {previous:g} -> {params[key]:g}"


def frozen(args, location, name, run_id, level, params, *, seed=None, fast=False, no_adjustment=False):
    checkpoint = RESULTS / run_id / BEHAVIOR / "checkpoint.pt"
    report = evaluate(
        args.player, level=level, base_port=args.eval_port, steps=args.eval_steps,
        lanes=18, workers=args.workers, seed=args.eval_seed if seed is None else seed,
        checkpoint=checkpoint, evaluate=True, without_push=level < 2,
        walk_speed=.55 if fast else args.walk_speed,
        control_parameters={key: params[key] for key in CONTROL_SETTINGS if key in params},
        without_step_adjustment=no_adjustment, player_log=location / f"{name}-player.log",
    )
    save_report(location / f"{name}.json", report)
    return report


def train(args):
    args.player = args.player.resolve()
    if not args.player.is_file():
        raise FileNotFoundError(args.player)
    location = STATE / "recover" / args.series
    location.mkdir(parents=True, exist_ok=False)
    config = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    ppo = config["behaviors"][BEHAVIOR]
    ppo["hyperparameters"]["learning_rate_schedule"] = "constant"
    if args.learning_rate is not None:
        ppo["hyperparameters"]["learning_rate"] = args.learning_rate
    level = args.initial_level
    params = {
        "recover_walk_speed": args.walk_speed, "recover_push_scale": 1.0, "recover_rfc_cost": .009,
        "recover_position_reward": .03, "recover_tracking_shape": 0.0, "recover_step_lead": 1.0,
        "recover_swing_time": 1.0, "recover_support_time": .14, "recover_command_difficulty": 1.0,
        "recover_terrain_scale": .85,
    }
    params.update(dict(args.parameter))
    params["recover_walk_speed"] = args.walk_speed
    whole_body = params.get("recover_predictive_steps", 0.0) > 0.0
    status = {"series": args.series, "state": "running", "lanes": args.lanes, "workers": args.workers,
              "interval": args.round_steps, "budget": args.total_steps, "rounds": [], "owner_pid": None}
    status_path = location / "status.json"
    source = args.initial_run
    trained_steps = 0
    best_score = None

    def update(**values):
        status.update(level=level, lesson=LESSONS[level], parameters=params, source=source,
                      trained_steps=trained_steps, updated_at=time.time(), **values)
        save_report(status_path, status)

    status["owner_pid"] = os.getpid()
    try:
        while trained_steps < args.total_steps:
            if source is not None and best_score is None:
                update(phase="evaluating_reference")
                label = f"{LESSONS[level]}-reference"
                reference = frozen(args, location, label, source, level, params)
                best_score, _ = assess(reference, level, whole_body)
                if level == 0:
                    frozen(args, location, label + "-speed055", source, level, params, fast=True)

            index = len(status["rounds"]) + 1
            run_id = f"{args.series}-r{index:02d}"
            if (RESULTS / run_id).exists():
                raise FileExistsError(f"Existing training run: {run_id}")

            batch_steps = min(args.round_steps, args.total_steps - trained_steps)
            ppo.update(max_steps=batch_steps, summary_freq=min(10000, batch_steps),
                       checkpoint_interval=min(50000, batch_steps))
            config["environment_parameters"] = {"recover_level": float(level), **params}
            target_travel = params.get("recover_target_swing_travel", 0.0)
            if args.ramp_swing_travel and index == 1 and level == 0 and target_travel > 0:
                config["environment_parameters"]["recover_target_swing_travel"] = {"curriculum": [
                    {"name": label, "value": round(target_travel * scale, 3), "completion_criteria": {
                        "measure": "progress", "behavior": BEHAVIOR, "signal_smoothing": False,
                        "min_lesson_length": 96, "threshold": threshold,
                    }}
                    for label, scale, threshold in (("PrepareLongStride", .78, .28), ("ExtendStride", .90, .60))
                ] + [{"name": "FullStride", "value": target_travel}]}
            config_path = location / f"{run_id}.yaml"
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            command = [
                sys.executable, "-u", str(ROOT / "Tools" / "MLAgents" / "train.py"),
                str(config_path), "--env", str(args.player), "--run-id", run_id, "--no-graphics",
                "--project-direct-env", "--base-port", str(args.train_port), "--time-scale", "20",
                "--seed", str(args.seed + index),
            ]
            if source:
                command.extend(["--initialize-from", source])
            command.extend(["--env-args", "--recover-lanes", str(args.lanes), "--recover-seed", str(args.seed + index),
                            "-job-worker-count", str(args.workers),
                            "-logFile", str(location / f"{run_id}-player.log")])
            started = time.monotonic()
            update(phase="training", current_run=run_id, round_started_at=time.time())
            print(f"{run_id}: {batch_steps:,} steps on {args.lanes} lanes, {LESSONS[level]}", flush=True)
            with (location / f"{run_id}.log").open("w", encoding="utf-8") as stream:
                subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)

            elapsed = time.monotonic() - started
            directory = RESULTS / run_id / BEHAVIOR
            last_steps = max(int(model.stem.removeprefix(f"{BEHAVIOR}-"))
                             for model in directory.glob(f"{BEHAVIOR}-*.pt"))
            trained_steps += batch_steps
            update(phase="evaluating", steps_per_second=round(last_steps / elapsed, 1))
            report = frozen(args, location, f"{run_id}-assessment", run_id, level, params)
            score, passed = assess(report, level, whole_body)
            if level == 0:
                frozen(args, location, f"{run_id}-speed055", run_id, level, params, fast=True)
            if level >= 2 and not any(result["level"] == level for result in status["rounds"]):
                frozen(args, location, f"{run_id}-no-adjustment", run_id, level, params, no_adjustment=True)
            if passed:
                confirmation = frozen(args, location, f"{run_id}-confirmation", run_id, level, params, seed=args.eval_seed + 101)
                _, passed = assess(confirmation, level, whole_body)
            if passed and level == len(LESSONS) - 1:
                for prior_level in range(level):
                    regression = frozen(args, location, f"{run_id}-regression-{LESSONS[prior_level]}",
                                        run_id, prior_level, params, seed=args.eval_seed + 101)
                    _, retained_skill = assess(regression, prior_level, whole_body)
                    passed &= retained_skill

            experiment = {"run_id": run_id, "initial_run": source, "level": level,
                          "scheduled_steps": batch_steps, "actual_steps": last_steps, "cumulative_steps": trained_steps,
                          "parameters": dict(params), "training_seconds": round(elapsed, 1), "score": score}
            keep = passed or best_score is None or score >= best_score + .025
            if keep:
                source = run_id
                best_score = score
                decision = "Retained checkpoint after frozen evaluation"
            else:
                previous_controls = {key: params.get(key) for key in CONTROL_SETTINGS}
                params, decision = revise(report, level, params)
                if previous_controls != {key: params.get(key) for key in CONTROL_SETTINGS}:
                    best_score = None
            experiment.update(kept=keep, passed=passed, decision=decision)
            status["rounds"].append(experiment)

            if passed and level == len(LESSONS) - 1:
                update(phase="assessed", state="qualified", qualified_run=run_id, decision=decision)
                return
            if passed:
                level += 1
                best_score = None
                if level == 1: params["recover_command_difficulty"] = .75
                if level == 2: params["recover_push_scale"] = .8
                decision = f"Promoted using two evaluation seeds to {LESSONS[level]}"
            update(phase="assessed", decision=decision)
            print(f"{run_id}: {decision}", flush=True)

            if (location / "pause-after-round").exists():
                update(state="paused_after_round")
                return
            if not keep and decision.endswith("control method"):
                update(state="method_review")
                return

        update(state="budget_finished", phase="assessed")
    except (Exception, KeyboardInterrupt) as error:
        update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", help="Unique local series name")
    parser.add_argument("--player", type=Path, default=PLAYER)
    parser.add_argument("--initial-run")
    parser.add_argument("--initial-level", type=int, choices=range(4), default=0)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--ramp-swing-travel", action="store_true")
    parser.add_argument("--parameter", action="append", type=recover_parameter, default=[])
    parser.add_argument("--lanes", type=int, choices=range(1, 49), default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--round-steps", type=int, default=200000)
    parser.add_argument("--total-steps", type=int, default=2400000)
    parser.add_argument("--walk-speed", type=float, default=.33)
    parser.add_argument("--eval-steps", type=int, default=650)
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--eval-seed", type=int, default=4199)
    parser.add_argument("--train-port", type=int, default=5062)
    parser.add_argument("--eval-port", type=int, default=5065)
    args = parser.parse_args()
    if not args.series or not all(c.isascii() and (c.isalnum() or c in "_-") for c in args.series):
        parser.error("Use ASCII letters, digits, underscores, or hyphens in the series name")
    if min(args.round_steps, args.total_steps, args.eval_steps, args.workers) < 1:
        parser.error("Step counts and worker count must be positive")
    if not .32 <= args.walk_speed <= .65:
        parser.error("Walk speed must be within the controller's 0.32–0.65 m/s range")
    if args.learning_rate is not None and not 0 < args.learning_rate <= .01:
        parser.error("Learning rate must be positive and at most 0.01")
    train(args)
