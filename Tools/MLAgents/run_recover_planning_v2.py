"""Train the joint planning policy after a confirmed throughput improvement."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

from benchmark_recover_planning import BEHAVIOR, SUMMARY, train_command, write_status
from runtime import ROOT, STATE


CAMPAIGN = STATE / "recover/recover-planning/v2"
BENCHMARK = CAMPAIGN.parent / "throughput-v2/status.json"
PLAYER = STATE / "builds/recover-planning-v2/RecoverPlanningV2.exe"
CONFIG = ROOT / "Tools/MLAgents/config/wasd-recover-planning-v2.yaml"
VERIFY = ROOT / "Tools/MLAgents/verify_recover_planning.py"
RUN_ID = "recover-planning-v2-r01"


def verify(output, port, options):
    command = [sys.executable, "-u", str(VERIFY), str(PLAYER), "--base-port", str(port),
               "--json", str(output), "--fixed-episodes", *options]
    subprocess.run(command, cwd=ROOT, check=True, timeout=450)


def run_evaluation(folder, checkpoint, port, suite, speed, seed, lanes, mode):
    output = folder / f"{suite}-{speed:.2f}-{seed}-{mode}.json"
    options = ["--suite", suite, "--mode", mode, "--lanes", str(lanes), "--walk-speed", str(speed),
               "--seed", str(seed), "--steps", "5000"]
    if mode != "rule":
        options.extend(("--checkpoint", str(checkpoint)))
    verify(output, port, options)
    return output


def report_scores(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    episodes = list(report["first_episodes"].values())
    scores = {"suite": report["suite"], "mode": report["mode"], "speed": report["speed"],
              "seed": report["seed"], "episodes": len(episodes)}
    for metric in ("Fell", "Passed", "PostCommandFall", "ClearedObstacle", "TopTread", "NoFall3s", "Resume5s"):
        values = [episode[metric] for episode in episodes if metric in episode]
        if values:
            scores[metric] = [int(sum(values)), len(values)]
    treads = [episode["HighestTread"] for episode in episodes if "HighestTread" in episode]
    if treads:
        scores["HighestTread"] = int(max(treads))
    for metric in ("LandingDecisions", "ChangedLandings"):
        scores[metric] = int(sum(episode.get(metric, 0) for episode in episodes))
    travel = [episode["SwingTravel"] for episode in episodes if "SwingTravel" in episode]
    if travel:
        scores["SwingTravel"] = statistics.mean(travel)
    return scores


def evaluate(campaign, base_port, step, checkpoint, context):
    folder = campaign / "assessment"
    folder.mkdir(exist_ok=True)
    suites = (("reverse", .33, 7901, 48), ("reverse", .55, 7901, 48), ("terrain", .55, 7927, 36))
    repeats = (("reverse", .33, 7979, 48), ("reverse", .55, 7979, 48), ("terrain", .55, 7997, 36),
               ("push", .55, 8011, 36), ("flat", .33, 8011, 36))
    jobs = [(*suite, mode) for suite, mode in itertools.product(suites, ("rule", "landing", "torso", "joint"))]
    jobs.extend((*suite, mode) for suite, mode in itertools.product(repeats, ("rule", "joint")))
    scores = {}
    failures = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {}
        for index, job in enumerate(jobs):
            suite, speed, seed, lanes, mode = job
            output = folder / f"{suite}-{speed:.2f}-{seed}-{mode}.json"
            if output.is_file():
                score = report_scores(output)
                if score["episodes"] == lanes:
                    scores[output.stem] = score
                    continue
            pending[pool.submit(run_evaluation, folder, checkpoint, base_port + 40 + index, *job)] = job
        write_status(campaign, phase="evaluating", steps=step, finished=sorted(scores), failures=failures,
                     **context)
        for future in as_completed(pending):
            try:
                output = future.result()
                scores[output.stem] = report_scores(output)
            except Exception as error:
                failures[str(pending[future])] = str(error)
            write_status(campaign, phase="evaluating", steps=step, finished=sorted(scores), failures=failures,
                         **context)
    (folder / "summary.json").write_text(json.dumps(scores, indent=2, sort_keys=True), encoding="utf-8")
    write_status(campaign, phase="evaluated" if not failures else "evaluation_incomplete",
                 steps=step, finished=sorted(scores), failures=failures, **context)


def latest_checkpoint(target):
    models = STATE / "results" / RUN_ID / BEHAVIOR
    step, checkpoint = max((int(path.stem.rsplit("-", 1)[1]), path) for path in models.glob(BEHAVIOR + "-*.pt"))
    if step < target:
        raise ValueError(f"Training stopped at {step} steps")
    return step, checkpoint


def run(campaign, base_port):
    throughput = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    if throughput.get("phase") != "completed" or not throughput.get("winner"):
        raise ValueError("A confirmed throughput improvement is required")
    if not PLAYER.is_file():
        raise FileNotFoundError(PLAYER)
    case = tuple(throughput["winner"]["case"])
    baseline = throughput["baseline"]
    campaign.mkdir(parents=True, exist_ok=False)
    context = {"case": case, "throughput_baseline": baseline, "throughput_winner": throughput["winner"],
               "target": 450000}
    try:
        write_status(campaign, phase="verifying_terrain", **context)
        verify(campaign / "terrain-smoke.json", base_port + 30, ["--steps", "2200"])
        log = campaign / "training.log"
        command = train_command(PLAYER, CONFIG, RUN_ID, STATE / "results", base_port, case, 7819,
                                with_push=True, manager=throughput["winner"].get("manager", "native"))
        with log.open("w", encoding="utf-8") as out:
            with subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT) as process:
                while process.poll() is None:
                    samples = SUMMARY.findall(log.read_text(encoding="utf-8", errors="replace"))
                    step, elapsed = samples[-1] if samples else (0, 0)
                    write_status(campaign, phase="training", steps=int(step), elapsed_seconds=float(elapsed), **context)
                    time.sleep(12)
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command)
        step, checkpoint = latest_checkpoint(context["target"])
        evaluate(campaign, base_port, step, checkpoint, context)
    except Exception as error:
        write_status(campaign, phase="failed", error=str(error), **context)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CAMPAIGN)
    parser.add_argument("--base-port", type=int, default=5660)
    parser.add_argument("--resume-evaluation", action="store_true")
    args = parser.parse_args()
    destination = args.output.resolve()
    if args.resume_evaluation:
        status = json.loads((destination / "status.json").read_text(encoding="utf-8"))
        if status.get("phase") != "evaluation_incomplete":
            parser.error("Resume requires an incomplete evaluation.")
        keys = ("case", "throughput_baseline", "throughput_winner", "target")
        context = {key: status[key] for key in keys}
        step, checkpoint = latest_checkpoint(context["target"])
        if step != status["steps"]:
            parser.error("The checkpoint has changed since evaluation.")
        evaluate(destination, args.base_port, step, checkpoint, context)
    else:
        run(destination, args.base_port)
