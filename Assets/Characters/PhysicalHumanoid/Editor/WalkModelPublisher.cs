using System;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Unity.Barracuda;
using Unity.MLAgents.Policies;

namespace Project.PhysicalHumanoid.Editor
{
    public static class WalkModelPublisher
    {
        public const string ModelPath = HumanoidBuilder.Root + "/Models/HumanoidObstacleWalk_2m.onnx";
        public const string PreviewPath = "Assets/Scenes/RL/ObstacleWalkPreview_2m.unity";

        public static object Publish() => Publish(ModelPath, PreviewPath);

        public static object Publish(string modelPath, string previewPath)
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) throw new InvalidOperationException("Publish in Edit Mode.");
            if (!modelPath.StartsWith(HumanoidBuilder.Root + "/Models/") || !modelPath.EndsWith(".onnx") ||
                !previewPath.StartsWith("Assets/Scenes/RL/ObstacleWalkPreview_") || !previewPath.EndsWith(".unity") ||
                modelPath.Contains("..") || previewPath.Contains("..")) throw new InvalidOperationException("Use project walking artifact paths.");
            AssetDatabase.ImportAsset(modelPath, ImportAssetOptions.ForceSynchronousImport);
            var model = AssetDatabase.LoadAssetAtPath<NNModel>(modelPath);
            if (model == null) throw new InvalidOperationException("Walking policy import failed.");
            var contents = PrefabUtility.LoadPrefabContents(ObstacleWalkBuilder.PrefabPath);
            try
            {
                contents.GetComponent<BehaviorParameters>().Model = model;
                PrefabUtility.SaveAsPrefabAsset(contents, ObstacleWalkBuilder.PrefabPath);
            }
            finally { PrefabUtility.UnloadPrefabContents(contents); }
            if (AssetDatabase.LoadAssetAtPath<SceneAsset>(previewPath) != null)
                return new { model = modelPath, preview = previewPath, created = false };

            var original = SceneManager.GetActiveScene();
            var source = SceneManager.GetSceneByPath(ObstacleWalkBuilder.ScenePath);
            bool opened = !source.IsValid() || !source.isLoaded;
            if (opened) source = EditorSceneManager.OpenScene(ObstacleWalkBuilder.ScenePath, OpenSceneMode.Additive);
            var preview = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
            try
            {
                SceneManager.SetActiveScene(preview);
                ObstacleWalkCourse course = null; HumanoidWalkAgent actor = null;
                foreach (var root in source.GetRootGameObjects())
                {
                    if (root.name != "Course_00" && root.name != "Walker_00" && root.name != "CourseCamera" && root.name != "CourseLight") continue;
                    var copy = UnityEngine.Object.Instantiate(root); copy.name = root.name;
                    SceneManager.MoveGameObjectToScene(copy, preview);
                    if (copy.GetComponent<ObstacleWalkCourse>() != null) course = copy.GetComponent<ObstacleWalkCourse>();
                    if (copy.GetComponent<HumanoidWalkAgent>() != null) actor = copy.GetComponent<HumanoidWalkAgent>();
                }
                if (course == null || actor == null) throw new InvalidOperationException("Missing preview character or road.");
                actor.course = course; course.lane = 0; course.Configure(3);
                var behavior = actor.GetComponent<BehaviorParameters>(); behavior.Model = model;
                behavior.BehaviorType = BehaviorType.InferenceOnly; behavior.InferenceDevice = InferenceDevice.CPU;
                var settings = new GameObject("WalkPreviewSession");
                var session = settings.AddComponent<WalkTrainingSession>(); session.evaluation = true; session.evaluationStage = 3;
                session.seed = 91; session.assistanceStrength = 1f; settings.AddComponent<HumanoidSimulationSettings>();
                if (!EditorSceneManager.SaveScene(preview, previewPath)) throw new InvalidOperationException("Preview scene save failed.");
                AssetDatabase.SaveAssets();
                return new { model = modelPath, preview = previewPath, created = true, layers = ModelLoader.Load(model).layers.Count };
            }
            finally
            {
                SceneManager.SetActiveScene(original); EditorSceneManager.CloseScene(preview, true);
                if (opened) EditorSceneManager.CloseScene(source, true);
            }
        }
    }
}
