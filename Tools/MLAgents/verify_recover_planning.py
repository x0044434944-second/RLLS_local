"""Verify the frozen lower-level policy and the mixed-action planning interface."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from verify_recover import (
    ActionTuple, EngineConfigurationChannel, EnvironmentParametersChannel, ROOT, StatsSideChannel, UnityEnvironment,
)


CONTEXT = 39
GRID = 7 * 9 * 2
CHOICES = 6
CANDIDATE = 14
BEHAVIOR = "HumanoidRecoverPlanning?team=0"
JOINT_BEHAVIOR = "HumanoidRecoverJoint?team=0"
JOINT_CONTEXT = 422
JOINT_ACTIONS = 56
SUITES = {"flat": 0, "commands": 1, "reverse": 1, "push": 2, "terrain": 3}
CONFIG = ROOT / "Tools/MLAgents/config/wasd-recover-planning.yaml"
JOINT_CONFIG = ROOT / "Tools/MLAgents/config/wasd-recover-joint.yaml"


def frozen_policy(spec, checkpoint, seed, behavior):
    import torch
    import yaml
    from mlagents.torch_utils import set_torch_config
    from mlagents.trainers.policy.torch_policy import TorchPolicy
    from mlagents.trainers.settings import TorchSettings, TrainerSettings

    set_torch_config(TorchSettings(device="cpu"))
    torch.set_num_threads(2)
    config = JOINT_CONFIG if behavior == JOINT_BEHAVIOR else CONFIG
    settings = TrainerSettings.structure(
        yaml.safe_load(config.read_text(encoding="utf-8"))["behaviors"][behavior.split("?")[0]], TrainerSettings)
    policy = TorchPolicy(seed, spec, settings, condition_sigma_on_obs=False, separate_critic=True)
    actor = policy.actor
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["Policy"], strict=True)
    actor.eval()

    def infer(decisions):
        with torch.inference_mode():
            obs = torch.as_tensor(decisions.obs[0])
            allowed = torch.as_tensor(~decisions.action_mask[0], dtype=torch.float32)
            encoded, _ = actor.network_body([obs])
            distributions = actor.action_model._get_dists(encoded, allowed)
            continuous = torch.clamp(distributions.continuous.mean, -3, 3).numpy() / 3
            discrete = distributions.discrete[0].logits.argmax(dim=1, keepdim=True).numpy().astype(np.int32)
        return continuous, discrete

    return infer


def verify(player, base_port, steps, output, *, suite="terrain", mode="smoke", speed=.55, seed=6421,
           lanes=9, checkpoint=None, reference_scale=1.0, fixed_episodes=False, joint_training=False,
           push_min=10, push_max=25, idle_push=False):
    engine = EngineConfigurationChannel()
    parameters = EnvironmentParametersChannel()
    stats = StatsSideChannel()
    engine.set_configuration_parameters(time_scale=20, target_frame_rate=-1)
    parameters.set_float_parameter("recover_level", float(SUITES[suite]))
    parameters.set_float_parameter("recover_walk_speed", speed)
    parameters.set_float_parameter("recover_eval_push_min", float(push_min))
    parameters.set_float_parameter("recover_eval_push_max", float(push_max))
    parameters.set_float_parameter("recover_eval_idle_push", float(idle_push))
    parameters.set_float_parameter("recover_learn_landing", 0.0 if mode in ("rule", "torso") else 1.0)
    parameters.set_float_parameter("recover_learn_reference", reference_scale)
    if fixed_episodes:
        parameters.set_float_parameter("recover_eval_one_episode", 1.0)
        parameters.set_float_parameter("recover_eval_reverse_only", float(suite == "reverse"))
    parameters.set_float_parameter("recover_terrain_approach", .55)
    parameters.set_float_parameter("recover_predictive_steps", .73)
    parameters.set_float_parameter("recover_active_upper_body", .40)
    parameters.set_float_parameter("recover_counter_lean", 1.0)
    parameters.set_float_parameter("recover_landing_radius", 1.5)
    parameters.set_float_parameter("recover_target_swing_travel", .46)
    parameters.set_float_parameter("recover_terrain_lift", .8)
    args = ["--recover-lanes", str(lanes), "--recover-seed", str(seed), "--recover-evaluate",
            "-job-worker-count", "4", "-logFile", str(output.with_suffix(".log").resolve())]
    if suite != "push":
        args.append("--recover-no-push")
    env = UnityEnvironment(
        file_name=str(player.resolve()), base_port=base_port, no_graphics=True, seed=seed,
        side_channels=[engine, parameters, stats],
        additional_args=args,
    )
    try:
        env.reset()
        behavior = JOINT_BEHAVIOR if joint_training else BEHAVIOR
        if set(env.behavior_specs) != {behavior}:
            raise ValueError(f"Expected only {behavior}, got {list(env.behavior_specs)}")
        spec = env.behavior_specs[behavior]
        context = CONTEXT + (JOINT_CONTEXT if joint_training else 0)
        shape = context + GRID + CHOICES * CANDIDATE
        if [obs.shape for obs in spec.observation_specs] != [(shape,)]:
            raise ValueError(f"Unexpected planning observation shape: {spec}")
        num_actions = JOINT_ACTIONS if joint_training else 3
        if spec.action_spec.continuous_size != num_actions or tuple(spec.action_spec.discrete_branches) != (CHOICES,):
            raise ValueError(f"Unexpected planning action space: {spec.action_spec}")
        infer = frozen_policy(spec, checkpoint, seed, behavior) if checkpoint else None
        decisions_count = endings = selection_count = raised_options = applied_alternatives = 0
        terrain_relief = 0.0
        measurements = defaultdict(list)
        first_episodes = defaultdict(dict)
        for _ in range(steps):
            decisions, terminals = env.get_steps(behavior)
            endings += len(terminals)
            for batch in (decisions, terminals):
                if not np.isfinite(batch.obs[0]).all() or not np.isfinite(batch.reward).all():
                    raise ValueError("Non-finite planner simulation data")
            if len(decisions):
                features = decisions.obs[0]
                grid = features[:, context:context + GRID:2]
                options = features[:, context + GRID:].reshape(-1, CHOICES, CANDIDATE)
                present = options[:, :, 0] > .5
                expected_mask = ~present
                expected_mask[:, 0] = False
                np.testing.assert_array_equal(decisions.action_mask[0], expected_mask)
                terrain_relief = max(terrain_relief, float(np.ptp(grid, axis=1).max()))
                raised_options += int(np.sum(present & (options[:, :, 2] > .06)))
                available = np.count_nonzero(present, axis=1)
                continuous = np.zeros((len(decisions), num_actions), dtype=np.float32)
                discrete = (available > 1).astype(np.int32).reshape(-1, 1) if mode == "smoke" else np.zeros(
                    (len(decisions), 1), dtype=np.int32
                )
                if infer is not None:
                    continuous, discrete = infer(decisions)
                    if mode == "landing":
                        continuous[:, -3:] = 0
                if not np.isfinite(continuous).all() or decisions.action_mask[0][np.arange(len(decisions)), discrete[:, 0]].any():
                    raise ValueError("Invalid policy action")
                selection_count += int(np.count_nonzero(discrete))
                decisions_count += len(decisions)
                env.set_actions(behavior, ActionTuple(continuous=continuous, discrete=discrete))
            env.step()
            for key, samples in stats.get_and_reset_stats().items():
                if key.startswith("Recover/FirstEpisode/"):
                    _, _, lane, metric = key.split("/")
                    first_episodes[int(lane)][metric] = samples[0][0]
                    continue
                if key == "Recover/Planning/ChangedLanding":
                    applied_alternatives += sum(value > 0 for value, _ in samples)
                if key.startswith("Recover/") and mode != "smoke":
                    measurements[key].extend(value for value, _ in samples)
            if fixed_episodes and sum("Fell" in episode for episode in first_episodes.values()) == lanes:
                break
        completed_episodes = len(first_episodes) if fixed_episodes else endings
        report = {"suite": suite, "mode": mode, "speed": speed, "seed": seed, "lanes": lanes,
                  "checkpoint": str(checkpoint) if checkpoint else None,
                  "push_ns": [push_min, push_max] if suite == "push" else None, "idle_push": idle_push,
                  "observations": shape, "decisions": decisions_count, "completed_episodes": completed_episodes,
                  "alternative_selections": selection_count, "raised_options": raised_options,
                  "applied_alternative_batches": applied_alternatives,
                  "max_grid_relief_m": terrain_relief / 2,
                  "first_episodes": dict(sorted(first_episodes.items())),
                  "metrics": {key: {"count": len(values), "mean": float(np.mean(values)), "max": max(values)}
                              for key, values in sorted(measurements.items()) if values}}
        if fixed_episodes:
            received = {lane for lane, episode in first_episodes.items() if "Fell" in episode}
            if received != set(range(lanes)):
                raise ValueError(f"Only {len(received)} of {lanes} fixed episodes finished")
        if not completed_episodes or (mode == "smoke" and not joint_training and
                                      (not applied_alternatives or not raised_options or terrain_relief < .12)):
            raise ValueError(f"Expected completed episodes and observed terrain decisions: {report}")
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        excluded = ("metrics", "first_episodes")
        print(json.dumps({key: value for key, value in report.items() if key not in excluded}), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    parser.add_argument("--base-port", type=int, default=5163)
    parser.add_argument("--steps", type=int, default=1400)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, default="terrain")
    parser.add_argument("--mode", choices=("smoke", "rule", "joint", "torso", "landing"), default="smoke")
    parser.add_argument("--walk-speed", type=float, default=.55)
    parser.add_argument("--seed", type=int, default=6421)
    parser.add_argument("--lanes", type=int, default=9)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference-scale", type=float, default=1.0)
    parser.add_argument("--fixed-episodes", action="store_true")
    parser.add_argument("--joint-training", action="store_true")
    parser.add_argument("--push-min", type=float, default=10)
    parser.add_argument("--push-max", type=float, default=25)
    parser.add_argument("--idle-push", action="store_true")
    args = parser.parse_args()
    if (args.mode in ("joint", "torso", "landing")) != (args.checkpoint is not None):
        parser.error("Joint, torso and landing modes require a checkpoint. Rule and smoke modes use the fixed controller.")
    if args.suite == "reverse" and not args.fixed_episodes:
        parser.error("The reverse suite requires --fixed-episodes.")
    verify(args.player, args.base_port, args.steps, args.json, suite=args.suite, mode=args.mode, speed=args.walk_speed,
           seed=args.seed, lanes=args.lanes, checkpoint=args.checkpoint, reference_scale=args.reference_scale,
           fixed_episodes=args.fixed_episodes, joint_training=args.joint_training,
           push_min=args.push_min, push_max=args.push_max, idle_push=args.idle_push)
