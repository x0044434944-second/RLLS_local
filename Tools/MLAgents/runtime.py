"""Apply process-local cache and output isolation before starting training tools."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".mlagents"


def configure():
    directories = {
        "TORCH_HOME": STATE / "cache" / "torch",
        "TORCHINDUCTOR_CACHE_DIR": STATE / "cache" / "inductor",
        "TRITON_CACHE_DIR": STATE / "cache" / "triton",
        "CUDA_CACHE_PATH": STATE / "cache" / "cuda",
        "XDG_CACHE_HOME": STATE / "cache",
        "TEMP": STATE / "tmp",
        "TMP": STATE / "tmp",
    }
    for key, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["MLAGENTS_DISABLE_ANALYTICS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
