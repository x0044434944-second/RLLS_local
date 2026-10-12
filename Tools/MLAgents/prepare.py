"""Copy existing CUDA PyTorch and prepare a reproducible ML-Agents compatibility fork."""
from pathlib import Path
from importlib.metadata import distribution
import hashlib
import json
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".mlagents"
SOURCE = STATE / "source"
SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text())


def replace_once(path, old, new):
    text = path.read_text(encoding="utf-8-sig")
    if text.count(old) != 1:
        raise RuntimeError(f"Expected one patch match in {path}: {old[:60]}")
    path.write_text(text.replace(old, new), encoding="utf-8")


def check_base():
    if sys.version_info[:2] != tuple(map(int, SETTINGS["python"].split("."))):
        raise RuntimeError("Run preparation using the Python interpreter containing the original torch")
    dist = distribution("torch")
    if dist.version != SETTINGS["torch"]:
        raise RuntimeError(f"Expected installed CUDA torch {SETTINGS['torch']}, got {dist.version}")
    return dist


def copy_torch():
    dist = check_base()
    target = ROOT / ".venv-mlagents" / "Lib" / "site-packages"
    if not target.is_dir():
        raise RuntimeError("Create the project venv before copying torch")
    origin = Path(dist.locate_file(""))
    marker = STATE / "torch-copy.json"
    metadata_dir = f"torch-{dist.version}.dist-info"
    installed_metadata = target / metadata_dir
    if marker.exists() and installed_metadata.is_dir() and (target / "torch" / "__init__.py").exists():
        copied = json.loads(marker.read_text())
        if copied["version"] == dist.version and copied["source"] == str(origin):
            print("Existing project CUDA torch copy retained")
            return
    for name in ["torch", "torchgen", "functorch", metadata_dir]:
        source = origin / name
        if not source.is_dir():
            raise RuntimeError(f"Missing bundled torch directory: {source}")
        shutil.copytree(source, target / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    info = {"version": dist.version, "source": str(origin), "destination": str(target),
            "metadata_sha256": hashlib.sha256((installed_metadata / "METADATA").read_bytes()).hexdigest()}
    marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Copied CUDA torch {dist.version} into the independent project venv")


def prepare_source():
    commit = subprocess.check_output(["git", "-c", f"safe.directory={SOURCE.as_posix()}",
                                      "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    if commit != SETTINGS["commit"]:
        raise RuntimeError(f"Unexpected upstream revision {commit}")
    compat = STATE / "compat"
    for name in ["ml-agents", "ml-agents-envs"]:
        shutil.copytree(SOURCE / name, compat / name, dirs_exist_ok=True)
    trainer = compat / "ml-agents" / "mlagents"
    trainers = trainer / "trainers"
    envs = compat / "ml-agents-envs" / "mlagents_envs"
    for folder in [trainer, envs]:
        for path in folder.rglob("*.py"):
            text = path.read_text(encoding="utf-8-sig")
            text = re.sub(r"\bnp\.float\b", "float", text)
            text = re.sub(r"\bnp\.bool\b", "np.bool_", text)
            path.write_text(text, encoding="utf-8")
    path = trainer / "torch_utils" / "torch.py"
    text = path.read_text(encoding="utf-8")
    start = text.index("from distutils.version import LooseVersion")
    end = text.index("from mlagents.torch_utils import cpu_utils")
    text = text[:start] + "from packaging.version import Version\nfrom importlib.metadata import version, PackageNotFoundError\n" + text[end:]
    start = text.index("def assert_torch_installed():")
    end = text.index("\n\nassert_torch_installed()", start)
    text = text[:start] + '''def assert_torch_installed():
    try:
        installed = version("torch")
    except PackageNotFoundError as error:
        raise RuntimeError("The project CUDA torch copy is missing") from error
    if Version(installed) != Version("2.13.0+cu130"):
        raise RuntimeError(f"Expected the existing CUDA torch 2.13.0+cu130, got {installed}")
''' + text[end:]
    path.write_text(text, encoding="utf-8")
    path = envs / "environment.py"
    replace_once(path, "from distutils.version import StrictVersion", "from packaging.version import Version as StrictVersion")
    text = path.read_text(encoding="utf-8").replace("unity_communicator_version.version", "unity_communicator_version.release").replace("api_version.version", "api_version.release")
    path.write_text(text, encoding="utf-8")
    replace_once(envs / "rpc_communicator.py", 'self.server.add_insecure_port("[::]:" + str(self.port))',
                 'self.server.add_insecure_port("127.0.0.1:" + str(self.port))')
    replace_once(trainers / "model_saver" / "torch_model_saver.py",
                 "saved_state_dict = torch.load(model_path)",
                 "saved_state_dict = torch.load(model_path, weights_only=False)  # Only load trusted local training checkpoints.")
    replace_once(trainers / "torch" / "model_serialization.py", "opset_version=SerializationSettings.onnx_opset,",
                 "dynamo=False,  # Preserve the legacy Barracuda-compatible export.\n                opset_version=SerializationSettings.onnx_opset,")
    # Yield the GIL while awaiting the first subprocess response. The old busy poll
    # starves the multiprocessing queue feeder on Windows and wastes rollout time.
    replace_once(trainers / "subprocess_env_manager.py",
                 "                    step: EnvironmentResponse = self.step_queue.get_nowait()",
                 "                    step: EnvironmentResponse = (self.step_queue.get(timeout=0.1)\n"
                 "                        if not worker_steps else self.step_queue.get_nowait())")
    # Modern cattrs dispatch registers parameterized typing forms by predicates.
    path = trainers / "settings.py"
    replace_once(path,
                 "cattr.register_structure_hook(\n        Dict[RewardSignalType, RewardSignalSettings], RewardSignalSettings.structure\n    )",
                 "cattr.register_structure_hook_func(\n        lambda t: t == Dict[RewardSignalType, RewardSignalSettings], RewardSignalSettings.structure\n    )")
    replace_once(path,
                 "cattr.register_structure_hook(\n        Dict[str, EnvironmentParameterSettings], EnvironmentParameterSettings.structure\n    )",
                 "cattr.register_structure_hook_func(\n        lambda t: t == Dict[str, EnvironmentParameterSettings], EnvironmentParameterSettings.structure\n    )")
    path = trainer / "plugins" / "stats_writer.py"
    replace_once(path,
                 "    if ML_AGENTS_STATS_WRITER not in importlib_metadata.entry_points():",
                 "    entry_points = importlib_metadata.entry_points(group=ML_AGENTS_STATS_WRITER)\n    if not entry_points:")
    replace_once(path,
                 "    entry_points = importlib_metadata.entry_points()[ML_AGENTS_STATS_WRITER]\n",
                 "")
    # The old build imports the trainer merely to discover its version. Avoid that
    # bootstrap cycle while keeping runtime metadata and package versions intact.
    for name in ["ml-agents", "ml-agents-envs"]:
        path = compat / name / "setup.py"
        text = path.read_text(encoding="utf-8-sig")
        if name == "ml-agents":
            text = text.replace("from mlagents.plugins import ML_AGENTS_STATS_WRITER",
                                'ML_AGENTS_STATS_WRITER = "mlagents.stats_writer"')
            text = text.replace("import mlagents.trainers", "")
            text = text.replace("VERSION = mlagents.trainers.__version__", 'VERSION = "0.26.0"')
            text = text.replace("EXPECTED_TAG = mlagents.trainers.__release_tag__", 'EXPECTED_TAG = "release_17"')
            text = re.sub(r'        "torch>=[^\n]+\n', "", text)
            text = text.replace('"cattrs>=1.1.0,<1.7; python_version>=\'3.8\'"', '"cattrs==23.2.3"')
            text = text.replace('        \'pypiwin32==223;platform_system=="Windows"\',\n', "")
            text = text.replace('"tensorboard>=1.15",', '"tensorboard==2.16.2",\n        "onnx==1.17.0",\n        "packaging==24.2",\n        "torch==2.13.0+cu130",')
        else:
            text = text.replace("import mlagents_envs", "")
            text = text.replace("VERSION = mlagents_envs.__version__", 'VERSION = "0.26.0"')
            text = text.replace("EXPECTED_TAG = mlagents_envs.__release_tag__", 'EXPECTED_TAG = "release_17"')
            text = text.replace('"pyyaml>=3.1.0",', '"pyyaml>=3.1.0",\n        "packaging==24.2",')
        path.write_text(text, encoding="utf-8")
    (STATE / "installation.json").write_text(json.dumps(SETTINGS, indent=2), encoding="utf-8")
    print("Prepared project compatibility fork for ML-Agents 0.26.0")


if __name__ == "__main__":
    if "--check-base" in sys.argv[1:]:
        check_base()
        print("Base Python and existing CUDA torch versions verified")
        sys.exit(0)
    STATE.mkdir(exist_ok=True)
    copy_torch()
    prepare_source()
