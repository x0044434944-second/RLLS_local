"""Use the existing isolated Unity MCP service without sharing its Python environment."""
from pathlib import Path
import hashlib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
MCP_SETTINGS = json.loads((ROOT / "Tools/UnityMCP/settings.json").read_text())
BASE = f"http://{MCP_SETTINGS['host']}:{MCP_SETTINGS['port']}"
INSTANCE = hashlib.sha1((ROOT / "Assets").as_posix().encode()).hexdigest()[:16]


def command(name, params, timeout=30):
    with urllib.request.urlopen(BASE + "/project-isolation", timeout=5) as response:
        identity = json.load(response)
    if Path(identity["project_path"]).resolve() != ROOT:
        raise RuntimeError("MCP service is connected to a different Unity project")
    payload = json.dumps({"type": name, "params": params, "unity_instance": INSTANCE}).encode()
    request = urllib.request.Request(BASE + "/api/command", data=payload,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    if result.get("status") == "success" and "result" in result:
        result = result["result"]
    if not result.get("success"):
        raise RuntimeError(json.dumps(result, ensure_ascii=False))
    return result


def execute(code, timeout=30, safety_checks=True):
    return command("execute_code", {"action": "execute", "code": code,
                                    "compiler": "auto", "safety_checks": safety_checks}, timeout)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("script", type=Path)
    args = parser.parse_args()
    print(json.dumps(execute(args.script.read_text(encoding="utf-8-sig")), indent=2, ensure_ascii=False))
