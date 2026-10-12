"""Prepare the pinned Unity package with a small, reproducible isolation patch."""
from pathlib import Path
import json
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / ".unity-mcp"
SETTINGS = json.loads((Path(__file__).with_name("settings.json")).read_text())
SOURCE = STATE / "source"
PACKAGE = STATE / "unity-package"


def replace_method_body(text, signature, body):
    start = text.index(signature)
    opening = text.index("{", start)
    depth = 1
    end = opening + 1
    while depth:
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
        end += 1
    return text[:opening + 1] + "\n" + body + "\n        " + text[end - 1:]


def main():
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={SOURCE.as_posix()}",
         "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != SETTINGS["commit"]:
        raise SystemExit(f"Unexpected upstream commit: {commit}")
    # Always start from the unmodified, pinned source. No recursive deletion.
    shutil.copytree(SOURCE / "MCPForUnity", PACKAGE, dirs_exist_ok=True)
    shutil.copy2(SOURCE / "LICENSE", PACKAGE / "LICENSE")
    editor = PACKAGE / "Editor"
    keys = editor / "Constants" / "EditorPrefKeys.cs"
    text = keys.read_text(encoding="utf-8-sig")
    text = text.replace("internal const string", "internal static readonly string")
    text = text.replace('= "MCPForUnity.', '= ProjectPrefix + "')
    text = text.replace(
        "internal static class EditorPrefKeys\n    {",
        "internal static class EditorPrefKeys\n    {\n"
        "        // Local isolation patch: preferences belong to this project path.\n"
        "        private static readonly string ProjectPrefix = BuildProjectPrefix();\n"
        "        private static string BuildProjectPrefix()\n"
        "        {\n"
        "            string path = System.IO.Path.GetFullPath(UnityEngine.Application.dataPath)\n"
        "                .Replace('\\\\', '/').TrimEnd('/').ToLowerInvariant();\n"
        "            using (var sha = System.Security.Cryptography.SHA256.Create())\n"
        "            {\n"
        "                string hash = System.BitConverter.ToString(sha.ComputeHash(\n"
        "                    System.Text.Encoding.UTF8.GetBytes(path))).Replace(\"-\", \"\");\n"
        "                return \"MCPForUnity.Project.\" + hash.Substring(0, 16) + \".\";\n"
        "            }\n"
        "        }"
    )
    if "BuildProjectPrefix" not in text:
        raise SystemExit("EditorPrefKeys patch did not match upstream source")
    keys.write_text(text, encoding="utf-8")
    # A few upstream constants alias these keys. They must become readonly too.
    for file in editor.rglob("*.cs"):
        text = file.read_text(encoding="utf-8-sig")
        updated = re.sub(
            r"\bconst string (\w+\s*=\s*EditorPrefKeys\.)",
            r"static readonly string \1", text
        )
        if updated != text:
            file.write_text(updated, encoding="utf-8")
    # Do not migrate/delete preferences belonging to other installations.
    file = editor / "Services" / "HttpBridgeReloadHandler.cs"
    text = file.read_text(encoding="utf-8")
    text = text.replace("EditorPrefs.DeleteKey(ResumeSessionKey);",
                        "// Project installation does not migrate machine-wide preferences.")
    file.write_text(text, encoding="utf-8")
    # Disable machine-wide client rewrites even before bootstrap initialization.
    file = editor / "Services" / "StartupConfigRewrite.cs"
    text = file.read_text(encoding="utf-8")
    text = text.replace("EditorPrefKeys.AutoRegisterEnabled, true",
                        "EditorPrefKeys.AutoRegisterEnabled, false")
    file.write_text(text, encoding="utf-8")
    file = editor / "Helpers" / "ScreenshotPreferences.cs"
    text = file.read_text(encoding="utf-8")
    text = text.replace(
        'public const string EditorPrefsKey = "MCPForUnity_ScreenshotsFolder";',
        'public static readonly string EditorPrefsKey = '
        'MCPForUnity.Editor.Constants.EditorPrefKeys.SessionId + ".ScreenshotsFolder";'
    )
    file.write_text(text, encoding="utf-8")
    # Upstream's test optimization writes Unity's machine-wide interaction prefs.
    # Keep test execution available without changing other editors' preferences.
    file = editor / "Services" / "TestRunnerNoThrottle.cs"
    text = file.read_text(encoding="utf-8")
    text = replace_method_body(text, "private static void ApplyNoThrottling()",
                              "            // Disabled for project isolation: preserve global Unity interaction preferences.")
    text = replace_method_body(text, "private static void RestoreThrottling()",
                              "            SetSettingsCaptured(false);\n            SetTestRunActive(false);")
    file.write_text(text, encoding="utf-8")
    shutil.copy2(Path(__file__).with_name("ProjectBootstrap.cs"),
                 editor / "ProjectBootstrap.cs")
    # All MCP runtime helpers stay out of player builds in this project.
    file = PACKAGE / "Runtime" / "MCPForUnity.Runtime.asmdef"
    data = json.loads(file.read_text(encoding="utf-8-sig"))
    data["includePlatforms"] = ["Editor"]
    file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    manifest_path = ROOT / "Packages" / "manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    data["dependencies"]["com.coplaydev.unity-mcp"] = "file:../.unity-mcp/unity-package"
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    STATE.mkdir(exist_ok=True)
    (STATE / "installation.json").write_text(json.dumps(SETTINGS, indent=2) + "\n")
    print(f"Prepared Unity MCP {SETTINGS['version']} at {PACKAGE}")


if __name__ == "__main__":
    main()
