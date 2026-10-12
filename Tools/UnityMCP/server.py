"""Project-only Unity MCP server lifecycle and registration boundary."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".unity-mcp"
SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text())
URL = f"http://{SETTINGS['host']}:{SETTINGS['port']}"


def identity():
    try:
        with urllib.request.urlopen(URL + "/project-isolation", timeout=2) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def is_ours(info):
    return (info and info.get("project_path") == str(ROOT)
            and info.get("commit") == SETTINGS["commit"])


def ensure():
    info = identity()
    if is_ours(info):
        return
    if info:
        raise RuntimeError("The configured port belongs to another project server.")
    logs = STATE / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "server-output.log").open("a", encoding="utf-8") as output:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve"],
                         cwd=ROOT, stdout=output, stderr=output,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(100):
        info = identity()
        if is_ours(info):
            return
        if info:
            raise RuntimeError("The configured port belongs to another project server.")
        time.sleep(0.2)
    raise RuntimeError("Server did not become ready; see .unity-mcp/logs/server-output.log")


def stop():
    info = identity()
    if not is_ours(info):
        return
    marker = json.loads((STATE / "server.json").read_text())
    if marker["pid"] != info["pid"] or marker["project_path"] != str(ROOT):
        raise RuntimeError("Server process identity did not match; refusing to stop it.")
    os.kill(info["pid"], signal.SIGTERM)


def serve():
    import msvcrt
    STATE.mkdir(exist_ok=True)
    # Exclusive process-lifetime lock prevents concurrent reloads spawning duplicates.
    lock = (STATE / "server.lock").open("a+b")
    lock.seek(0)
    if not lock.read(1):
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    try:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        lock.close()
        return
    env = {
        "UNITY_MCP_LOG_DIR": str(STATE / "logs"),
        "UNITY_MCP_DISABLE_TELEMETRY": "1",
        "DISABLE_TELEMETRY": "1",
        "MCP_DISABLE_TELEMETRY": "1",
        "UNITY_MCP_SKIP_STARTUP_CONNECT": "1",
        "UNITY_MCP_PROJECT_SCOPED_TOOLS": "true",
        "XDG_CACHE_HOME": str(STATE / "cache"),
        "XDG_STATE_HOME": str(STATE / "state"),
    }
    os.environ.update(env)
    import main as upstream
    from starlette.responses import JSONResponse
    from transport.plugin_hub import PluginHub

    original_register = PluginHub._handle_register

    async def register_only_this_project(self, websocket, payload):
        supplied = payload.project_path
        if not supplied or os.path.normcase(os.path.realpath(supplied)) != os.path.normcase(str(ROOT)):
            await websocket.close(code=4403, reason="This server only accepts its own Unity project")
            raise ValueError("Unity project is outside the configured project boundary")
        await original_register(self, websocket, payload)

    PluginHub._handle_register = register_only_this_project
    create_server = upstream.create_mcp_server

    def create_isolated_server(*args, **kwargs):
        server = create_server(*args, **kwargs)

        @server.custom_route("/project-isolation", methods=["GET"])
        async def project_isolation(_request):
            return JSONResponse({"project_path": str(ROOT), "pid": os.getpid(),
                                 "version": SETTINGS["version"], "commit": SETTINGS["commit"]})
        return server

    upstream.create_mcp_server = create_isolated_server
    marker = {"project_path": str(ROOT), "pid": os.getpid(), "port": SETTINGS["port"]}
    (STATE / "server.json").write_text(json.dumps(marker, indent=2))
    # Unity hashes the Assets path with SHA1 to identify its instance.
    instance = hashlib.sha1((ROOT / "Assets").as_posix().encode()).hexdigest()[:16]
    sys.argv = ["mcp-for-unity", "--transport", "http", "--http-host", SETTINGS["host"],
                "--http-port", str(SETTINGS["port"]), "--http-url", URL,
                "--project-scoped-tools", "--default-instance", instance]
    upstream.main()
    lock.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ensure", action="store_true")
    mode.add_argument("--serve", action="store_true")
    mode.add_argument("--stop", action="store_true")
    args = parser.parse_args()
    try:
        (serve if args.serve else stop if args.stop else ensure)()
    except Exception as exc:
        logs = STATE / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with (logs / "launcher.log").open("a", encoding="utf-8") as output:
            output.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {exc}\n")
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
