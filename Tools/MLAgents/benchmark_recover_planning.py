"""Compare Recover PPO throughput with several Unity process and lane layouts."""

import argparse
import ctypes
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import yaml

from runtime import ROOT, STATE


BEHAVIOR = "HumanoidRecoverPlanning"
CONFIG = ROOT / "Tools/MLAgents/config/wasd-recover-planning.yaml"
SUMMARY = re.compile(r"HumanoidRecoverPlanning\. Step: (\d+)\. Time Elapsed: ([\d.]+) s")
CASES = ((1, 32, 4), (2, 16, 4), (1, 48, 4), (4, 12, 3), (6, 10, 2), (8, 8, 2), (12, 6, 1), (16, 5, 1))
THREADED_CASES = ((4, 12, 3), (8, 8, 2), (12, 6, 1), (16, 5, 1))
MIB = 1024 * 1024


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("total_page", ctypes.c_uint64), ("available_page", ctypes.c_uint64),
                ("total_virtual", ctypes.c_uint64), ("available_virtual", ctypes.c_uint64),
                ("extended_virtual", ctypes.c_uint64)]


def free_memory():
    status = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Could not read available memory")
    return min(status.available, status.available_page) // MIB


def stop_subtree(process):
    if process.poll() is None:
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)


def train_command(player, config, run_id, results, port, case, seed, *, with_push=False, manager="native"):
    processes, lanes, workers = case
    mode = "--project-threaded-env" if manager == "threaded" else (
        "--project-direct-env" if processes == 1 else "--project-parallel-env"
    )
    command = [sys.executable, "-u", str(ROOT / "Tools/MLAgents/train.py"), str(config),
            "--env", str(player), "--run-id", run_id, "--results-dir", str(results),
            mode, "--num-envs", str(processes), "--no-graphics", "--base-port", str(port),
            "--time-scale", "20", "--seed", str(seed), "--torch-device", "cuda", "--env-args",
            "--recover-lanes", str(lanes), "--recover-seed", str(seed), "-job-worker-count", str(workers)]
    if not with_push:
        command.append("--recover-no-push")
    return command


def metric_samples(path):
    samples = [(int(step), float(elapsed)) for step, elapsed in SUMMARY.findall(
        path.read_text(encoding="utf-8", errors="replace")) if int(step) >= 10000]
    metrics = {"samples": samples}
    if len(samples) >= 4:
        first, last = samples[0], samples[-1]
        windows = [(b[0] - a[0]) / (b[1] - a[1]) for a, b in zip(samples, samples[1:])]
        metrics.update(decisions_per_second=round((last[0] - first[0]) / (last[1] - first[1]), 2),
                       window_median=round(statistics.median(windows), 2))
    return metrics


def measure(player, config, directory, case, seed, port, suffix="", manager="native"):
    processes, lanes, workers = case
    tag = f"{processes}x{lanes}-w{workers}{'-threads' if manager == 'threaded' else ''}{suffix}"
    path = directory / (tag + ".log")
    initial_free = lowest_free = free_memory()
    record = {"case": list(case), "tag": tag, "manager": manager, "initial_free_mib": initial_free}
    print(f"Starting {tag}, {initial_free} MiB available", flush=True)
    command = train_command(player, config, tag, directory / "results", port, case, seed, manager=manager)
    started = time.monotonic()
    failure = None
    with path.open("w", encoding="utf-8") as out:
        with subprocess.Popen(command, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT) as process:
            try:
                while process.poll() is None:
                    lowest_free = min(lowest_free, free_memory())
                    if lowest_free < 1100:
                        failure = "available-memory floor reached"
                    if lowest_free < 640:
                        break
                    if time.monotonic() - started > 360:
                        failure = "training benchmark timed out"
                        break
                    time.sleep(2)
            finally:
                stop_subtree(process)
            if process.returncode and failure is None:
                failure = f"trainer exit code {process.returncode}"
    record.update(lowest_free_mib=lowest_free, wall_seconds=round(time.monotonic() - started, 2))
    record.update(metric_samples(path))
    if failure or "decisions_per_second" not in record:
        record["error"] = failure or "not enough logged training windows"
    print(json.dumps(record), flush=True)
    return record


def write_status(directory, **values):
    temp = directory / "status.tmp"
    temp.write_text(json.dumps(values, indent=2), encoding="utf-8")
    temp.replace(directory / "status.json")


def benchmark(player, directory, base_port, resume=False):
    directory.mkdir(parents=True, exist_ok=resume)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    config["behaviors"][BEHAVIOR].update(max_steps=25000, summary_freq=5000)
    trial_config = directory / "config.yaml"
    trial_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    records = json.loads((directory / "status.json").read_text(encoding="utf-8"))["records"] if resume else []
    if resume and not any(row["tag"] == "8x8-w2" for row in records) and (directory / "8x8-w2.log").is_file():
        records.append({"case": [8, 8, 2], "tag": "8x8-w2", "manager": "native",
                        "error": "available-memory floor reached", **metric_samples(directory / "8x8-w2.log")})
    for index, case in enumerate(CASES):
        if any(row["case"] == list(case) and row.get("manager", "native") == "native" for row in records):
            continue
        if case[0] > 8:
            earlier = next((row for row in records if row["case"][0] == case[0] - 4), None)
            if earlier is None or "error" in earlier:
                break
            observed = (earlier["initial_free_mib"] - earlier["lowest_free_mib"]) / earlier["case"][0]
            if free_memory() - max(0, observed) * case[0] < 1800:
                break
        write_status(directory, phase="measuring", case=case, records=records)
        records.append(measure(player, trial_config, directory, case, 7611, base_port + index * 20))
        if case == CASES[0] and "error" in records[-1]:
            raise RuntimeError("The single-Player reference could not be measured.")

    for index, case in enumerate(THREADED_CASES):
        if any(row["case"] == list(case) and row.get("manager") == "threaded" for row in records):
            continue
        if case[0] > 8:
            earlier = next((row for row in records if row["case"][0] == case[0] - 4
                            and row.get("manager") == "threaded"), None)
            if earlier is None or "error" in earlier:
                break
            observed = (earlier["initial_free_mib"] - earlier["lowest_free_mib"]) / earlier["case"][0]
            if free_memory() - max(0, observed) * case[0] < 1500:
                break
        write_status(directory, phase="measuring", case=case, manager="threaded", records=records)
        records.append(measure(player, trial_config, directory, case, 7611, base_port + 200 + index * 20,
                               manager="threaded"))

    reference = records[0]["decisions_per_second"]
    contenders = sorted((row for row in records[1:] if "error" not in row and "decisions_per_second" in row
                         and row["decisions_per_second"] >= reference * 1.10),
                        key=lambda row: row["decisions_per_second"], reverse=True)
    winner = None
    for candidate in contenders[:2]:
        case = tuple(candidate["case"])
        manager = candidate.get("manager", "native")
        write_status(directory, phase="confirming", case=case, records=records)
        confirmation = measure(player, trial_config, directory, case, 7717, base_port + 300,
                               "-confirm", manager=manager)
        records.append(confirmation)
        speeds = [row.get("decisions_per_second", 0) for row in (candidate, confirmation)]
        if "error" not in confirmation and min(speeds) >= reference * 1.10:
            winner = {"case": case, "manager": manager, "decisions_per_second": round(statistics.mean(speeds), 2),
                      "minimum_speedup": round(min(speeds) / reference, 3)}
            break
    write_status(directory, phase="completed", baseline=reference, winner=winner, records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    parser.add_argument("--output", type=Path, default=STATE / "recover/recover-planning/throughput-v2")
    parser.add_argument("--base-port", type=int, default=5400)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    benchmark(args.player.resolve(strict=True), args.output.resolve(), args.base_port, args.resume)
