"""Export a frozen Recover checkpoint using the same Gaussian mean as evaluation."""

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
from mlagents.trainers.torch.distributions import GaussianDistInstance
from mlagents.trainers.torch.model_serialization import ModelSerializer
from mlagents_envs.base_env import ActionSpec, BehaviorSpec, DimensionProperty, ObservationSpec, ObservationType
from onnx.reference import ReferenceEvaluator

from verify_recover import ACTIONS, BEHAVIOR, DEFAULT_CONFIG, OBSERVATIONS


def export(checkpoint, output, config):
    set_torch_config(TorchSettings(device="cpu"))
    torch.set_num_threads(2)
    observation = ObservationSpec((OBSERVATIONS,), (DimensionProperty.NONE,), ObservationType.DEFAULT, "")
    spec = BehaviorSpec([observation], ActionSpec.create_continuous(ACTIONS))
    settings = TrainerSettings.structure(
        yaml.safe_load(config.read_text(encoding="utf-8-sig"))["behaviors"][BEHAVIOR], TrainerSettings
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
        with patch.object(GaussianDistInstance, "exported_model_output", lambda dist: dist.mean):
            ModelSerializer(policy).export_policy_model(str(temporary.with_suffix("")))
        model = onnx.load(temporary)
        onnx.checker.check_model(model)
        sample = np.random.default_rng(4199).normal(0, .2, size=(2, OBSERVATIONS)).astype(np.float32)
        actual, = ReferenceEvaluator(model).run(["continuous_actions"], {"obs_0": sample})
        with torch.inference_mode():
            encoded, _ = actor.network_body([torch.as_tensor(sample)])
            mean = actor.action_model._get_dists(encoded, None).continuous.mean
            expected = torch.clamp(mean, -3, 3).numpy() / 3
        if actual.shape != (2, ACTIONS):
            raise ValueError(f"Unexpected exported action shape {actual.shape}")
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified deterministic {OBSERVATIONS}/{ACTIONS} preview model: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    export(args.checkpoint, args.output, args.config)
