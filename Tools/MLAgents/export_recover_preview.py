"""Export a deterministic Recover checkpoint with the same actions as evaluation."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import torch
import yaml
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.torch_utils import set_torch_config
from mlagents.trainers.settings import TorchSettings, TrainerSettings
from mlagents.trainers.torch.distributions import CategoricalDistInstance, GaussianDistInstance
from mlagents.trainers.torch.model_serialization import ModelSerializer
from mlagents_envs.base_env import ActionSpec, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType
from onnx.reference import ReferenceEvaluator

from verify_recover import ACTIONS, BEHAVIOR, DEFAULT_CONFIG, OBSERVATIONS
from verify_recover_planning import CANDIDATE, CHOICES, CONTEXT, GRID, JOINT_ACTIONS, JOINT_BEHAVIOR, JOINT_CONFIG, JOINT_CONTEXT


def export(checkpoint, output, config, joint=False):
    set_torch_config(TorchSettings(device="cpu"))
    torch.set_num_threads(2)
    observations = JOINT_CONTEXT + CONTEXT + GRID + CHOICES * CANDIDATE if joint else OBSERVATIONS
    actions = JOINT_ACTIONS if joint else ACTIONS
    behavior = JOINT_BEHAVIOR.split("?")[0] if joint else BEHAVIOR
    observation = ObservationSpec((observations,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "")
    action_spec = ActionSpec(actions, (CHOICES,)) if joint else ActionSpec.create_continuous(actions)
    spec = BehaviorSpec([observation], action_spec)
    settings = TrainerSettings.structure(
        yaml.safe_load(config.read_text(encoding="utf-8-sig"))["behaviors"][behavior], TrainerSettings
    )
    policy = TorchPolicy(4199, spec, settings, condition_sigma_on_obs=False, separate_critic=True)
    actor = policy.actor.cpu()
    actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["Policy"], strict=True)
    actor.eval()
    directory = output.parent
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / (output.stem + "-pending.onnx")
    if output.exists():
        raise FileExistsError(output)
    try:
        with patch.object(GaussianDistInstance, "exported_model_output", lambda dist: dist.mean), patch.object(
            CategoricalDistInstance, "exported_model_output",
            lambda dist: dist.logits.argmax(dim=1, keepdim=True),
        ):
            ModelSerializer(policy).export_policy_model(str(temporary.with_suffix("")))
        model = onnx.load(temporary)
        onnx.checker.check_model(model)
        sample = np.random.default_rng(4199).normal(0, .2, size=(3, observations)).astype(np.float32)
        inputs = {"obs_0": sample}
        outputs = ["continuous_actions"]
        mask = None
        if joint:
            mask = np.array([[1] * CHOICES, [1, 0, 1, 0, 0, 0], [1, 0, 0, 0, 0, 0]], dtype=np.float32)
            inputs["action_masks"] = mask
            outputs.append("discrete_actions")
        actual, *discrete = ReferenceEvaluator(model).run(outputs, inputs)
        with torch.inference_mode():
            encoded, _ = actor.network_body([torch.as_tensor(sample)])
            dist = actor.action_model._get_dists(encoded, None if mask is None else torch.as_tensor(mask))
            expected = torch.clamp(dist.continuous.mean, -3, 3).numpy() / 3
            if joint:
                expected_discrete = dist.discrete[0].logits.argmax(dim=1, keepdim=True).numpy()
                np.testing.assert_array_equal(discrete[0], expected_discrete)
        if actual.shape != (len(sample), actions):
            raise ValueError(f"Unexpected exported action shape {actual.shape}")
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified deterministic {observations}/{actions} preview model: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--joint", action="store_true")
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.config or (JOINT_CONFIG if args.joint else DEFAULT_CONFIG), args.joint)
