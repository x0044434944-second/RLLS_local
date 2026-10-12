using System;
using System.Diagnostics;
using System.IO;
using MCPForUnity.Editor.Constants;
using MCPForUnity.Editor.Helpers;
using MCPForUnity.Editor.Services;
using MCPForUnity.Editor.Services.Transport;
using UnityEditor;
using UnityEngine;

namespace MCPForUnity.Editor
{
    // Copied into the local package so its internal preference keys stay accessible.
    [InitializeOnLoad]
    internal static class ProjectBootstrap
    {
        private static Process ensureProcess;
        private static double nextAttempt;
        private static bool connecting;
        private static string ProjectRoot => Directory.GetParent(Application.dataPath).FullName;

        static ProjectBootstrap()
        {
            if (Application.isBatchMode || AssetDatabase.IsAssetImportWorkerProcess()) return;
            EditorPrefs.SetBool(EditorPrefKeys.AutoRegisterEnabled, false);
            EditorPrefs.SetBool(EditorPrefKeys.AutoStartOnLoad, false);
            EditorPrefs.SetBool(EditorPrefKeys.SetupCompleted, true);
            EditorPrefs.SetBool(EditorPrefKeys.TelemetryDisabled, true);
            EditorPrefs.SetBool(EditorPrefKeys.AllowLanHttpBind, false);
            EditorPrefs.SetBool(EditorPrefKeys.UseHttpTransport, true);
            EditorPrefs.SetString(EditorPrefKeys.HttpTransportScope, "local");
            var settings = JsonUtility.FromJson<ConnectionSettings>(
                File.ReadAllText(Path.Combine(ProjectRoot, "Tools/UnityMCP/settings.json")));
            HttpEndpointUtility.SaveLocalBaseUrl($"http://{settings.host}:{settings.port}");
            EditorConfigurationCache.Instance.Refresh();
            EditorApplication.delayCall += Start;
            EditorApplication.quitting += () => RunServerCommand("--stop");
        }

        [Serializable]
        private class ConnectionSettings { public string host; public int port; }

        [MenuItem("Tools/Unity MCP/Connect Project")]
        private static void Start()
        {
            ensureProcess = RunServerCommand("--ensure");
            if (ensureProcess == null) return;
            nextAttempt = EditorApplication.timeSinceStartup;
            EditorApplication.update -= ConnectWhenReady;
            EditorApplication.update += ConnectWhenReady;
        }

        private static Process RunServerCommand(string option)
        {
            string python = Path.Combine(ProjectRoot, ".unity-mcp/venv/Scripts/python.exe");
            if (!File.Exists(python))
            {
                UnityEngine.Debug.LogWarning("[Unity MCP] Run Tools/UnityMCP/setup.ps1 first.");
                return null;
            }
            try
            {
                return Process.Start(new ProcessStartInfo
                {
                    FileName = python,
                    Arguments = "\"" + Path.Combine(ProjectRoot, "Tools/UnityMCP/server.py") + "\" " + option,
                    WorkingDirectory = ProjectRoot,
                    UseShellExecute = false,
                    CreateNoWindow = true
                });
            }
            catch (Exception ex)
            {
                UnityEngine.Debug.LogError("[Unity MCP] Could not start project server: " + ex.Message);
                return null;
            }
        }

        private static async void ConnectWhenReady()
        {
            if (connecting || EditorApplication.isCompiling || EditorApplication.isUpdating ||
                EditorApplication.timeSinceStartup < nextAttempt || !ensureProcess.HasExited) return;
            if (ensureProcess.ExitCode != 0)
            {
                EditorApplication.update -= ConnectWhenReady;
                UnityEngine.Debug.LogError("[Unity MCP] Project server failed. See .unity-mcp/logs/launcher.log.");
                return;
            }
            nextAttempt = EditorApplication.timeSinceStartup + 5;
            connecting = true;
            try
            {
                if (MCPServiceLocator.TransportManager.IsRunning(TransportMode.Http) ||
                    await MCPServiceLocator.TransportManager.StartAsync(TransportMode.Http))
                {
                    EditorApplication.update -= ConnectWhenReady;
                    UnityEngine.Debug.Log("[Unity MCP] Connected to the isolated project server.");
                }
            }
            catch (Exception ex) { UnityEngine.Debug.LogWarning("[Unity MCP] Connection retry: " + ex.Message); }
            finally { connecting = false; }
        }
    }
}
