"""Launch the project's pinned ML-Agents trainer with isolated process settings."""
import json
import os
import sys
from runtime import ROOT, STATE, configure

configure()
threaded_recover = "--project-threaded-env" in sys.argv
parallel_recover = "--project-parallel-env" in sys.argv or threaded_recover
if parallel_recover:
    os.environ["RLLS_FAST_OBSERVATIONS"] = "1"
if "--project-direct-env" in sys.argv or os.environ.get("RLLS_FAST_OBSERVATIONS") == "1":
    from fast_protobuf import enable
    enable()
def add_trainer_arguments(*values):
    # --env-args consumes everything that follows; trainer flags must precede it.
    position = sys.argv.index("--env-args") if "--env-args" in sys.argv else len(sys.argv)
    sys.argv[position:position] = values

if not sys.executable.lower().startswith(str(ROOT / ".venv-mlagents").lower()):
    raise SystemExit("Use .venv-mlagents/Scripts/python.exe to launch this script")
if "--results-dir" not in sys.argv[1:]:
    add_trainer_arguments("--results-dir", str(STATE / "results"))
settings = json.loads((ROOT / "Tools/MLAgents/settings.json").read_text())
from mlagents_envs.environment import UnityEnvironment
UnityEnvironment.DEFAULT_EDITOR_PORT = settings["training_port"]
if "--base-port" not in sys.argv[1:]:
    add_trainer_arguments("--base-port", str(settings["training_port"]))
if "--torch-device" not in sys.argv[1:]:
    add_trainer_arguments("--torch-device", "cuda")
from mlagents.trainers import learn
if parallel_recover:
    modes = ("--project-direct-env", "--project-parallel-env", "--project-threaded-env")
    if sum(mode in sys.argv for mode in modes) != 1:
        raise SystemExit("Choose either direct or parallel project environments.")
    sys.argv.remove("--project-threaded-env" if threaded_recover else "--project-parallel-env")
    from parallel_recover_env import with_worker_seeds
    learn.create_environment_factory = with_worker_seeds(learn.create_environment_factory)
if threaded_recover:
    from threaded_recover_env import ThreadedRecoverEnvManager
    learn.SubprocessEnvManager = ThreadedRecoverEnvManager
if "--project-direct-env" in sys.argv:
    sys.argv.remove("--project-direct-env")
    from single_process_env import SingleProcessEnvManager
    learn.SubprocessEnvManager = SingleProcessEnvManager

if __name__ == "__main__":
    learn.main()
