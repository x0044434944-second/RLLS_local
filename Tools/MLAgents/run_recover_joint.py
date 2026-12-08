"""Train the complete Recover policy and assess it every 200,000 decisions."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
from secrets import randbelow
from statistics import mean
import subprocess
import sys

import yaml

from benchmark_recover_planning import train_command, write_status
from runtime import ROOT, STATE


BEHAVIOR = "HumanoidRecoverJoint"
CONFIG = ROOT / "Tools/MLAgents/config/wasd-recover-joint.yaml"
PLAYER = ROOT / ".utmp/recover-joint-build/.mlagents/builds/recover-joint/RecoverJoint.exe"
CAMPAIGN = STATE / "recover/recover-joint"
SOURCE = STATE / "results/recover-longstride-v1-r01/HumanoidRecoverWalk/HumanoidRecoverWalk-450042.pt"
VERIFY = ROOT / "Tools/MLAgents/verify_recover_planning.py"
STEPS = 200_000
PROGRESS = re.compile(r"HumanoidRecoverJoint\. Step: (\d+)")
SUITES = (
    ("flat", .33, 8011, 36, None),
    ("commands", .55, 7917, 48, None),
    ("reverse", .33, 7901, 48, None),
    ("reverse", .55, 7901, 48, None),
    ("reverse", .33, 7979, 48, None),
    ("reverse", .55, 7979, 48, None),
    ("terrain", .55, 7927, 36, None),
    ("terrain", .55, 7997, 36, None),
    ("push", .55, 8011, 36, (10, 25)),
    ("push", .55, 8027, 36, (25, 40)),
    ("push", .55, 8081, 36, (40, 55)),
    ("push", .33, 8083, 24, (25, 40)),
)
RANDOM_SEEDS_PER_SCENARIO = 2
RANDOM_LANES = 18


def initialize(destination):
    from mlagents.torch_utils import set_torch_config, torch
    from mlagents.trainers.optimizer.torch_optimizer import TorchOptimizer
    from mlagents.trainers.policy.torch_policy import TorchPolicy
    from mlagents.trainers.ppo.optimizer_torch import TorchPPOOptimizer
    from mlagents.trainers.settings import TorchSettings, TrainerSettings
    from mlagents_envs.base_env import ActionSpec, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType

    set_torch_config(TorchSettings(device="cpu"))
    torch.set_num_threads(2)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    settings = TrainerSettings.structure(config["behaviors"][BEHAVIOR], TrainerSettings)
    spec = BehaviorSpec([ObservationSpec((671,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "VectorSensor")],
                        ActionSpec(56, (6,)))
    policy = TorchPolicy(7819, spec, settings, condition_sigma_on_obs=False, separate_critic=True)
    optimizer: TorchOptimizer = TorchPPOOptimizer(policy, settings)
    modules = {**policy.get_modules(), **optimizer.get_modules()}
    checkpoint = {name: module.state_dict() for name, module in modules.items()}
    source = torch.load(SOURCE, map_location="cpu", weights_only=True)
    for name in ("Policy", "Optimizer:critic"):
        old = source[name]
        for key, tensor in checkpoint[name].items():
            if key not in old or key.endswith("act_size_vector") or "deprecated" in key:
                continue
            value = old[key]
            if tensor.shape == value.shape:
                tensor.copy_(value)
                continue
            if key.endswith("running_variance"):
                steps = old[key.replace("running_variance", "normalization_steps")]
                tensor.fill_(steps.item())
            elif ".seq_layers.0.weight" in key or ".mu." in key:
                tensor.zero_()
            if tensor.ndim != value.ndim or any(before > after for before, after in zip(value.shape, tensor.shape)):
                raise ValueError(f"Cannot extend {name}.{key} from {tuple(value.shape)} to {tuple(tensor.shape)}")
            tensor[tuple(slice(0, size) for size in value.shape)].copy_(value)
        modules[name].load_state_dict(checkpoint[name], strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, destination)


def evaluate_case(player, checkpoint, folder, port, case):
    suite, speed, seed, lanes, push = case
    suffix = f"-{push[0]}" if push else ""
    report = folder / f"{suite}-{speed}-{seed}{suffix}.json"
    if not report.is_file():
        command = [sys.executable, "-u", str(VERIFY), str(player), "--joint-training", "--mode", "joint",
                   "--fixed-episodes", "--checkpoint", str(checkpoint), "--base-port", str(port),
                   "--steps", "5000", "--json", str(report), "--suite", suite, "--lanes", str(lanes),
                   "--walk-speed", str(speed), "--seed", str(seed)]
        if push:
            command.extend(("--push-min", str(push[0]), "--push-max", str(push[1])))
        if suite == "push" and speed == .33:
            command.append("--idle-push")
        with report.with_suffix(".console.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=450)
    result = json.loads(report.read_text(encoding="utf-8"))
    episodes = list(result["first_episodes"].values())
    if len(episodes) != lanes:
        raise ValueError(f"{report.name} has {len(episodes)} of {lanes} requested episodes")
    scores = {"episodes": len(episodes), "highest_tread": max(ep.get("HighestTread", 0) for ep in episodes)}
    for key in ("Fell", "Passed", "ClearedObstacle", "TopTread", "NoFall3s", "Resume5s", "Impacts"):
        samples = [ep[key] for ep in episodes if key in ep]
        if samples:
            scores[key] = [int(sum(samples)), len(samples)]
    for key in ("LandingDecisions", "ChangedLandings"):
        scores[key] = int(sum(ep.get(key, 0) for ep in episodes))
    for key in ("SwingTravel", "ChestTiltRms", "ArmSwingQuality", "PeakRescue", "PeakPelvisForce",
                "PeakChestTorque", "PeakCounterLean"):
        samples = [ep[key] for ep in episodes if key in ep]
        if samples:
            scores[key] = mean(samples)
    return report.stem, scores


def randomized_cases(folder):
    manifest = folder / "seed-manifest.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))

    used = {case[2] for case in SUITES}
    for prior in folder.parent.parent.glob("*/randomized/seed-manifest.json"):
        used.update(case[2] for case in json.loads(prior.read_text(encoding="utf-8")))
    scenarios = dict.fromkeys((suite, speed, push) for suite, speed, _, _, push in SUITES)
    cases = []
    for suite, speed, push in scenarios:
        for _ in range(RANDOM_SEEDS_PER_SCENARIO):
            seed = 100_000 + randbelow(1_900_000_000)
            while seed in used:
                seed = 100_000 + randbelow(1_900_000_000)
            used.add(seed)
            cases.append((suite, speed, seed, RANDOM_LANES, push))
    temporary = manifest.with_suffix(".tmp")
    temporary.write_text(json.dumps(cases, indent=2), encoding="utf-8")
    temporary.replace(manifest)
    return cases


def assess(player, checkpoint, folder, port, report_progress):
    randomized = folder / "randomized"
    randomized.mkdir(parents=True, exist_ok=True)
    random_cases = randomized_cases(randomized)
    fixed_scores, random_scores = {}, {}
    jobs = [(folder, fixed_scores, case) for case in SUITES]
    jobs.extend((randomized, random_scores, case) for case in random_cases)

    def publish():
        report_progress(fixed_cases=len(fixed_scores), fixed_total=len(SUITES),
                        random_cases=len(random_scores), random_total=len(random_cases))

    publish()
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(evaluate_case, player, checkpoint, output, port + index, case): scores
                   for index, (output, scores, case) in enumerate(jobs)}
        for future in as_completed(pending):
            name, score = future.result()
            pending[future][name] = score
            publish()
    (randomized / "summary.json").write_text(json.dumps(random_scores, indent=2, sort_keys=True), encoding="utf-8")
    summary = folder / "summary.json"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(fixed_scores, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(summary)
    return fixed_scores


def tune(config, scores, round_number):
    hyper = config["behaviors"][BEHAVIOR]["hyperparameters"]
    env = config["environment_parameters"]
    flat = scores["flat-0.33-8011"]
    changes = []
    if flat["Fell"][0] > flat["Fell"][1] * .15:
        hyper["learning_rate"] = .0002
        changes.append("Flat-walk fall rate exceeded 15%; learning rate set to 2e-4.")
    else:
        env["recover_terrain_scale"] = min(1., .78 + .1 * round_number)
        env["recover_push_scale"] = min(1.5, 1. + .12 * round_number)
        env["recover_planning_push_probability"] = min(.62, .37 + .06 * round_number)
        changes.append("Increased training terrain and push difficulty after the flat-walk check.")
    choices = sum(score["LandingDecisions"] for score in scores.values())
    changed = sum(score["ChangedLandings"] for score in scores.values())
    if choices >= 300 and changed / choices < .01:
        hyper["beta"] = min(.015, hyper["beta"] + .002)
        changes.append("Alternative landings remained under 1%; increased PPO entropy weight.")
    return changes


def tune_upper_body(config, scores):
    """Apply measured posture and swing adjustments after the initial campaign."""
    flat = scores["flat-0.33-8011"]
    env = config["environment_parameters"]
    changes = []
    if flat["ChestTiltRms"] > 7:
        env["recover_torso_upright_reward"] = max(.105, env["recover_torso_upright_reward"])
        changes.append("Flat chest tilt exceeded 7 degrees RMS; upright reward set to at least 0.105.")
    if flat["ArmSwingQuality"] < .18:
        env["recover_arm_swing_reward"] = max(.075, env["recover_arm_swing_reward"])
        changes.append("Flat arm swing quality was under 0.18; arm swing reward set to at least 0.075.")
    return changes


def run(args):
    player, directory = args.player.resolve(), args.output.resolve()
    results = STATE / "results"
    models = results / args.run_id / BEHAVIOR
    initialize_id = args.run_id + "-init"
    warm = results / initialize_id / BEHAVIOR / "checkpoint.pt"
    directory.mkdir(parents=True, exist_ok=True)
    if not player.is_file():
        raise FileNotFoundError(player)
    try:
        if not warm.exists() and not (models / "checkpoint.pt").exists():
            write_status(directory, phase="initializing")
            initialize(warm)
        config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        for round_number in range(1, args.rounds + 1):
            target = round_number * STEPS
            folder = directory / f"{target // 1000}k"
            folder.mkdir(exist_ok=True)
            summary = folder / "summary.json"
            if summary.is_file():
                scores = json.loads(summary.read_text(encoding="utf-8"))
                tune(config, scores, round_number)
                if round_number >= 5:
                    tune_upper_body(config, scores)
                continue
            config["behaviors"][BEHAVIOR]["max_steps"] = target
            schedule = folder / "training.yaml"
            schedule.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            completed = sorted((int(path.stem.rsplit("-", 1)[-1]), path)
                               for path in models.glob(BEHAVIOR + "-*.pt"))
            if not completed or completed[-1][0] < target:
                command = train_command(player, schedule, args.run_id, results, args.base_port,
                                        (args.workers, args.lanes, 3), 7819, with_push=True)
                launch_args = ["--resume"] if completed else ["--initialize-from", initialize_id]
                command[command.index("--env-args"):command.index("--env-args")] = launch_args
                write_status(directory, phase="training", target=target, steps=completed[-1][0] if completed else 0)
                with (folder / "training.log").open("a", encoding="utf-8") as log:
                    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, encoding="utf-8", errors="replace") as process:
                        for line in process.stdout:
                            log.write(line)
                            log.flush()
                            progress = PROGRESS.search(line)
                            if progress:
                                write_status(directory, phase="training", target=target, steps=int(progress[1]))
                        if process.wait():
                            raise subprocess.CalledProcessError(process.returncode, command)
                completed = sorted((int(path.stem.rsplit("-", 1)[-1]), path)
                                   for path in models.glob(BEHAVIOR + "-*.pt"))
            step, checkpoint = completed[-1]
            if step < target:
                raise RuntimeError(f"Round {target} stopped at {step}")
            def evaluation_progress(**counts):
                write_status(directory, phase="evaluating", target=target, steps=step,
                             checkpoint=str(checkpoint), **counts)

            scores = assess(player, checkpoint, folder, args.base_port + 30, evaluation_progress)
            changes = tune(config, scores, round_number)
            if round_number >= 5:
                changes.extend(tune_upper_body(config, scores))
            (folder / "adjustments.json").write_text(json.dumps(changes, indent=2), encoding="utf-8")
            write_status(directory, phase="evaluated", target=target, steps=step, checkpoint=str(checkpoint),
                         assessment=str(summary), next_changes=changes)
        write_status(directory, phase="completed", target=args.rounds * STEPS)
    except Exception as error:
        write_status(directory, phase="failed", error=str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", type=Path, default=PLAYER)
    parser.add_argument("--output", type=Path, default=CAMPAIGN)
    parser.add_argument("--run-id", default="recover-joint-r01")
    parser.add_argument("--base-port", type=int, default=5800)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lanes", type=int, default=12)
    run(parser.parse_args())
