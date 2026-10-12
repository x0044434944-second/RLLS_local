"""Display project training logs on loopback using the isolated Python environment."""
import sys
from runtime import ROOT, STATE, configure

configure()
if not sys.executable.lower().startswith(str(ROOT / ".venv-mlagents").lower()):
    raise SystemExit("Use the project ML-Agents Python environment")
from tensorboard import program

board = program.TensorBoard()
board.configure(argv=["tensorboard", "--logdir", str(STATE / "results"),
                      "--host", "127.0.0.1", "--port", "6007", *sys.argv[1:]])
sys.exit(board.main())
