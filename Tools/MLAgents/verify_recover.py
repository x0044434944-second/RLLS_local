"""Measure the Recover player's interface, throughput, or frozen policy."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from runtime import ROOT, configure

configure()
from fast_protobuf import enable

enable()

import numpy as np
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
from mlagents_envs.side_channel.stats_side_channel import StatsSideChannel

BEHAVIOR = "HumanoidRecoverWalk"
ACTIONS = 53
OBSERVATIONS = 419
DEFAULT_CONFIG = ROOT / "Tools" / "MLAgents" / "config" / "wasd-recover.yaml"


def policy_actions(spec, checkpoint, config, seed):
    if checkpoint is None:
        return lambda decisions: ActionTuple(continuous=np.zeros((len(decisions), ACTIONS), np.float32))

    import torch
    import yaml
    from mlagents.trainers.policy.torch_policy import TorchPolicy
    from mlagents.trainers.settings import TrainerSettings

    torch.set_num_threads(2)
    settings = TrainerSettings.structure(
        yaml.safe_load(config.read_text(encoding="utf-8-sig"))["behaviors"][BEHAVIOR], TrainerSettings
    )
    policy = TorchPolicy(seed, spec, settings, condition_sigma_on_obs=False, separate_critic=True)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = policy.actor
    actor.load_state_dict(saved["Policy"], strict=True)
    actor.eval()
    device = next(actor.parameters()).device

    def infer(decisions):
        with torch.inference_mode():
            observations = [torch.as_tensor(decisions.obs[0], device=device)]
            encoded, _ = actor.network_body(observations)
            gaussian = actor.action_model._get_dists(encoded, None).continuous
            continuous = torch.clamp(gaussian.mean, -3, 3).cpu().numpy() / 3
        if continuous.shape != (len(decisions), ACTIONS) or not np.isfinite(continuous).all():
            raise ValueError("Policy produced invalid continuous actions")
        return ActionTuple(continuous=continuous)

    return infer


def recover_parameter(value):
    name, sep, setting = value.partition("=")
    if not sep or not name.startswith("recover_"):
        raise argparse.ArgumentTypeError("Expected recover_parameter=value")
    try:
        return name, float(setting)
    except ValueError:
        raise argparse.ArgumentTypeError("The parameter value must be numeric") from None


def run(player, level=3, base_port=5061, steps=340, trace=False, *, lanes=16,
        workers=4, seed=713, checkpoint=None, config=DEFAULT_CONFIG,
        evaluate=False, without_step_adjustment=False, without_push=False,
        walk_speed=None, control_parameters=None, player_log=None):
    engine = EngineConfigurationChannel()
    engine.set_configuration_parameters(time_scale=20, target_frame_rate=-1)
    parameters = EnvironmentParametersChannel()
    parameters.set_float_parameter("recover_level", float(level))
    for name, value in (control_parameters or {}).items():
        parameters.set_float_parameter(name, float(value))
    if walk_speed is not None:
        parameters.set_float_parameter("recover_walk_speed", walk_speed)
    stats = StatsSideChannel()
    args = ["--recover-lanes", str(lanes), "--recover-seed", str(seed),
            "-job-worker-count", str(workers)]
    if evaluate:
        args.append("--recover-evaluate")
    if without_push:
        args.append("--recover-no-push")
    if without_step_adjustment:
        args.append("--recover-no-step-adjustment")
    if player_log is not None:
        args.extend(["-logFile", str(player_log.resolve())])
    env = UnityEnvironment(
        file_name=str(player.resolve()), base_port=base_port, no_graphics=True,
        side_channels=[engine, parameters, stats], seed=seed, additional_args=args,
    )
    try:
        env.reset()
        name = f"{BEHAVIOR}?team=0"
        spec = env.behavior_specs[name]
        if spec.action_spec.continuous_size != ACTIONS or spec.action_spec.discrete_size != 0:
            raise ValueError(f"Unexpected action spec: {spec.action_spec}")
        if [entry.shape for entry in spec.observation_specs] != [(OBSERVATIONS,)]:
            raise ValueError(f"Unexpected observation spec: {spec.observation_specs}")
        infer = policy_actions(spec, checkpoint, config, seed)
        terminals = decisions_sent = 0
        agents = set()
        measurements = defaultdict(list)
        started = time.monotonic()
        for tick in range(steps):
            decision, terminal = env.get_steps(name)
            for group in (decision, terminal):
                if not np.isfinite(group.obs[0]).all() or not np.isfinite(group.reward).all():
                    raise ValueError(f"Non-finite simulation data at decision batch {tick}")
            if trace and tick % 2 == 0 and len(decision):
                row = decision.obs[0][0]
                root_height = .75 - row[363] if row[364] else np.nan
                print(f"{tick}: target={row[243]:.2f} rootY={root_height:.2f} up={row[3:6].round(2)} "
                      f"feetY={(row[[181, 226]] + root_height).round(2)} "
                      f"support={row[254:256]} swing={row[256:259]} phase={row[260]:.2f} "
                      f"v={np.round(row[248:251] * 4, 2)}")
            terminals += len(terminal)
            agents.update(decision.agent_id.tolist())
            if len(decision):
                env.set_actions(name, infer(decision))
                decisions_sent += len(decision)
            env.step()
            for stat, values in stats.get_and_reset_stats().items():
                if stat.startswith("Recover/"):
                    measurements[stat].extend(value for value, _ in values)
        seconds = time.monotonic() - started
        if len(agents) != lanes:
            raise ValueError(f"Expected {lanes} active agents, saw {len(agents)}")
        if terminals == 0 and steps >= 340:
            raise ValueError("No training episode ended during validation")
        report = {
            "lanes": lanes, "workers": workers, "level": level, "seed": seed,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "policy": "deterministic Gaussian mean" if checkpoint else "zero actions",
            "held_out": evaluate, "step_adjustment": not without_step_adjustment, "push_enabled": not without_push,
            "episode_endings": terminals, "observations": OBSERVATIONS, "actions": ACTIONS, "walk_speed": walk_speed,
            "control_parameters": control_parameters or {},
            "decisions": decisions_sent, "seconds": round(seconds, 3),
            "decisions_per_second": round(decisions_sent / seconds, 1),
            "metrics": {key: {"count": len(values), "mean": float(np.mean(values)), "max": float(np.max(values))}
                        for key, values in sorted(measurements.items())},
        }
        print(f"Level {level}: {lanes} agents, {terminals} episode endings, "
              f"{report['decisions_per_second']} decisions/s, finite {OBSERVATIONS}/{ACTIONS} interface")
        for key, value in report["metrics"].items():
            print(f"  {key}: n={value['count']}, mean={value['mean']:.3f}")
        return report
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    parser.add_argument("--level", type=int, choices=range(4), default=3)
    parser.add_argument("--base-port", type=int, default=5061)
    parser.add_argument("--steps", type=int, default=340)
    parser.add_argument("--lanes", type=int, choices=range(1, 49), default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--walk-speed", type=float)
    parser.add_argument("--seed", type=int, default=713)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--parameter", action="append", type=recover_parameter, default=[])
    parser.add_argument("--json", type=Path)
    parser.add_argument("--player-log", type=Path)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--without-step-adjustment", action="store_true")
    parser.add_argument("--without-push", action="store_true")
    args = parser.parse_args()
    report = run(args.player, args.level, args.base_port, args.steps, args.trace, lanes=args.lanes,
                 workers=args.workers, seed=args.seed, checkpoint=args.checkpoint, config=args.config,
                 evaluate=args.evaluate, without_step_adjustment=args.without_step_adjustment, without_push=args.without_push,
                 walk_speed=args.walk_speed, control_parameters=dict(args.parameter), player_log=args.player_log)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")
