"""Verify real MCP connectivity, project isolation, and read-only Unity queries."""
import asyncio
import hashlib
import json
from pathlib import Path
import urllib.request

from fastmcp import Client
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = json.loads(Path(__file__).with_name("settings.json").read_text())
BASE = f"http://{SETTINGS['host']}:{SETTINGS['port']}"


async def verify():
    with urllib.request.urlopen(BASE + "/project-isolation", timeout=5) as response:
        identity = json.load(response)
    assert identity["project_path"] == str(ROOT), identity
    assert identity["commit"] == SETTINGS["commit"], identity
    # A different project must be refused before it enters the Unity registry.
    async with connect(BASE.replace("http:", "ws:") + "/hub/plugin") as socket:
        await socket.recv()  # welcome
        await socket.send(json.dumps({"type": "register", "project_name": "IsolationProbe",
                                      "project_hash": "foreign-project-probe",
                                      "project_path": str(ROOT.parent / "OtherProject"),
                                      "unity_version": "2022.3.33f1"}))
        try:
            await socket.recv()
            raise AssertionError("The server accepted another Unity project")
        except ConnectionClosed as error:
            assert error.rcvd and error.rcvd.code == 4403, str(error)
    report = {"server": identity, "foreign_project_rejected": True}
    async with Client(BASE + "/mcp", timeout=30) as client:
        tools = await client.list_tools()
        assert any(tool.name == "manage_scene" for tool in tools)
        report["tool_count"] = len(tools)
        resources = await client.read_resource("mcpforunity://instances")
        instances = json.loads(resources[0].text)
        report["instances"] = instances
        assert instances.get("instance_count") == 1, instances
        expected_hash = hashlib.sha1((ROOT / "Assets").as_posix().encode()).hexdigest()[:16]
        text = json.dumps(instances)
        assert expected_hash in text, "This project's Unity Editor is not connected"
        result = await client.call_tool("manage_scene", {"action": "get_active"})
        assert not result.is_error, str(result)
        scene = result.data
        if not isinstance(scene, dict):
            scene = json.loads(result.content[0].text)
        assert scene.get("success"), scene
        report["active_scene"] = scene
        project = await client.read_resource("mcpforunity://project/info")
        report["project"] = json.loads(project[0].text)
        assert Path(report["project"]["data"]["projectRoot"]).resolve() == ROOT
    (ROOT / ".unity-mcp" / "verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(verify())
