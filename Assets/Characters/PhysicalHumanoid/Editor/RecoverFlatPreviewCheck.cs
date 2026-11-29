using System;
using System.Globalization;
using System.IO;
using Unity.Barracuda;
using Unity.MLAgents.Policies;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Project.PhysicalHumanoid.Editor
{
    [InitializeOnLoad]
    public static class RecoverFlatPreviewCheck
    {
        const string Running = "RecoverFlatPreviewCheck.Running";
        const string Started = "RecoverFlatPreviewCheck.Started";
        static RecoverWalkAgent actor;
        static Vector3 start;

        static RecoverFlatPreviewCheck()
        {
            if (SessionState.GetBool(Running, false)) EditorApplication.update += Check;
        }

        public static void PublishAndCheck()
        {
            AssetDatabase.ImportAsset(RecoverWalkBuilder.ModelPath, ImportAssetOptions.ForceSynchronousImport);
            var model = AssetDatabase.LoadAssetAtPath<NNModel>(RecoverWalkBuilder.ModelPath);
            if (model == null) throw new InvalidOperationException("Recover preview ONNX import failed.");

            var scene = EditorSceneManager.OpenScene(RecoverWalkBuilder.PreviewScene);
            var preview = UnityEngine.Object.FindObjectOfType<RecoverWalkAgent>();
            if (preview == null || preview.terrain.training)
                throw new InvalidOperationException("Recover preview scene is missing its player-controlled walker.");

            var behavior = preview.GetComponent<BehaviorParameters>();
            behavior.Model = model;
            behavior.BehaviorType = BehaviorType.InferenceOnly;
            behavior.InferenceDevice = InferenceDevice.CPU;
            preview.previewWalkSpeed = .33f;
            preview.terrain.Configure(RecoverTerrain.TerrainKind.Flat, .10f, .48f);
            var camera = preview.viewCamera.transform;
            camera.position = new Vector3(0f, 3f, -5.5f);
            camera.LookAt(new Vector3(0f, .8f, .7f));
            EditorSceneManager.MarkSceneDirty(scene);
            if (!EditorSceneManager.SaveScene(scene))
                throw new InvalidOperationException("Recover preview scene could not be saved.");

            SessionState.SetBool(Running, true);
            SessionState.SetString(Started, DateTime.UtcNow.ToString("O"));
            EditorApplication.update += Check;
            EditorApplication.isPlaying = true;
        }

        static void Check()
        {
            try
            {
                DateTime started = DateTime.Parse(SessionState.GetString(Started, ""), null, DateTimeStyles.RoundtripKind);
                if ((DateTime.UtcNow - started).TotalSeconds > 90)
                    throw new TimeoutException("Timed out testing the Recover preview scene.");
                if (!EditorApplication.isPlaying) return;
                if (actor == null)
                {
                    var candidate = UnityEngine.Object.FindObjectOfType<RecoverWalkAgent>();
                    if (candidate == null || candidate.Locomotion == null) return;
                    actor = candidate;
                    actor.ReadKeyboard = false;
                    start = actor.GetComponent<PhysicalHumanoidRig>().Pelvis.position;
                    Time.timeScale = 5f;
                }
                actor.SetPreviewMove(Vector2.up, actor.viewCamera.transform.forward);
                if (actor.Clock < 15f && !actor.Fallen) return;

                var rig = actor.GetComponent<PhysicalHumanoidRig>();
                float distance = Vector3.Dot(rig.Pelvis.position - start, Vector3.forward);
                int swaps = actor.Planner.PositionSwaps;
                bool passed = !actor.Fallen && distance >= 1.2f && swaps >= 4 &&
                    actor.Locomotion.State == RecoverLocomotion.Mode.Walk;
                string path = ".mlagents/recover/recover-v3/preview-flat-check.json";
                Directory.CreateDirectory(Path.GetDirectoryName(path));
                File.WriteAllText(path, Newtonsoft.Json.JsonConvert.SerializeObject(new
                {
                    passed, distance, swaps, seconds = actor.Clock, fallen = actor.Fallen,
                    onnx = RecoverWalkBuilder.ModelPath, scene = RecoverWalkBuilder.PreviewScene
                }, Newtonsoft.Json.Formatting.Indented));
                Debug.Log($"Recover preview ONNX check: passed={passed}, {actor.Clock:F2}s, {distance:F2}m, {swaps} swaps.");
                Finish(passed ? 0 : 1);
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                Finish(1);
            }
        }

        static void Finish(int exitCode)
        {
            EditorApplication.update -= Check;
            SessionState.EraseBool(Running);
            SessionState.EraseString(Started);
            EditorApplication.Exit(exitCode);
        }
    }
}
