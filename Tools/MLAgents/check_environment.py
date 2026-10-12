"""Verify the copied torch, GPU computation, version pairing and YAML parsing."""
from runtime import ROOT, STATE, configure
configure()

from importlib.metadata import version
import json
import sys
import numpy as np
import torch
from mlagents_envs.environment import UnityEnvironment
from mlagents.trainers.learn import parse_command_line

assert torch.__version__ == "2.13.0+cu130"
assert str(ROOT / ".venv-mlagents").lower() in torch.__file__.lower()
assert torch.cuda.is_available()
assert UnityEnvironment.API_VERSION == "1.5.0"
x = torch.from_numpy(np.arange(16, dtype=np.float32).reshape(4, 4)).cuda()
y = x @ x
torch.cuda.synchronize()
assert np.isfinite(y.cpu().numpy()).all()
options = parse_command_line([str(ROOT / "Tools/MLAgents/smoke.yaml"), "--torch-device", "cuda"])
assert options.behaviors["IsolationSmoke"].max_steps == 1024
report = {
    "python": sys.version.split()[0], "torch": torch.__version__, "torch_path": torch.__file__,
    "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
    "capability": torch.cuda.get_device_capability(0), "numpy": np.__version__,
    "mlagents": version("mlagents"), "mlagents_envs": version("mlagents-envs"),
    "protobuf": version("protobuf"), "grpcio": version("grpcio"),
    "onnx": version("onnx"), "tensorboard": version("tensorboard"),
    "communication_api": UnityEnvironment.API_VERSION,
    "cuda_numpy_matmul_passed": True, "smoke_configuration_parsed": True,
    "site_packages_isolated": not any("Python312/Lib/site-packages" in p.replace("\\", "/") for p in sys.path)
}
assert report["site_packages_isolated"]
(STATE / "environment-verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
