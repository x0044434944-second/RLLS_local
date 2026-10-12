using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

namespace Project.PhysicalHumanoid.Editor
{
    public static class ObstacleWalkBuilder
    {
        public const string PrefabPath = HumanoidBuilder.Root + "/Prefabs/ObstacleWalker.prefab";
        public const string ScenePath = "Assets/Scenes/RL/ObstacleCourse.unity";
        public static string PlayerPath => Path.GetFullPath(Path.Combine(Application.dataPath, "../.mlagents/builds/obstacle-walk/ObstacleWalk.exe"));

        [MenuItem("Tools/RL Humanoid/Build Obstacle Walk Assets")]
        public static void BuildMenu() { Debug.Log(Build()); }

        public static object Build()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) throw new InvalidOperationException("Build in Edit Mode.");
            var original = SceneManager.GetActiveScene();
            var staging = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
            try
            {
                var source = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidBuilder.PrefabPath);
                if (source == null) throw new InvalidOperationException("Build the base physical humanoid first.");
                var character = (GameObject)PrefabUtility.InstantiatePrefab(source, staging);
                // A generated standalone prefab avoids a removed Agent being restored by variant inheritance.
                PrefabUtility.UnpackPrefabInstance(character, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);
                character.name = "ObstacleWalker";
                var oldRequester = character.GetComponent<DecisionRequester>();
                int decisionPeriod = oldRequester.DecisionPeriod;
                UnityEngine.Object.DestroyImmediate(oldRequester);
                UnityEngine.Object.DestroyImmediate(character.GetComponent<HumanoidAgent>());
                var controller = character.GetComponent<JointPoseController>();
                controller.actionRangeByBody = new[] { 0f, 0.3f, 0.3f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0.65f, 1f, 0.8f, 0.65f, 1f, 0.8f };
                character.GetComponent<ReferencePoseSampler>().enabled = false;
                var rig = character.GetComponent<PhysicalHumanoidRig>();
                foreach (var body in rig.bodies) body.rigidbody.interpolation = RigidbodyInterpolation.None;
                var point = new GameObject("RfcAssistPoint"); point.transform.SetParent(rig.bodies[2].rigidbody.transform, false);
                point.transform.localPosition = (rig.definition.bodies[1].bindPosition - rig.definition.bodies[2].bindPosition) * 0.5f;
                var assistance = character.AddComponent<TorsoResidualController>(); assistance.assistPoint = point.transform;
                character.AddComponent<HumanoidWalkAgent>();
                character.AddComponent<DecisionRequester>().DecisionPeriod = decisionPeriod;
                var behavior = character.GetComponent<BehaviorParameters>();
                behavior.BehaviorName = "HumanoidObstacleWalk"; behavior.Model = null;
                behavior.BrainParameters.VectorObservationSize = HumanoidWalkAgent.ObservationCount;
                behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(HumanoidWalkAgent.ActionCount);
                var existing = AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
                if (existing != null && existing.GetComponent<HumanoidWalkAgent>() == null) throw new InvalidOperationException("Unrelated walking prefab exists.");
                var prefab = PrefabUtility.SaveAsPrefabAsset(character, PrefabPath);
                if (prefab.GetComponents<Agent>().Length != 1 || prefab.GetComponent<HumanoidAgent>() != null)
                    throw new InvalidOperationException("Walker must contain exactly one walking Agent.");
                UnityEngine.Object.DestroyImmediate(character);
                bool createdScene = AssetDatabase.LoadAssetAtPath<SceneAsset>(ScenePath) == null;
                if (createdScene)
                {
                    var settings = new GameObject("WalkTrainingSession"); settings.AddComponent<WalkTrainingSession>(); settings.AddComponent<HumanoidSimulationSettings>();
                    var groundMaterial = AssetDatabase.LoadAssetAtPath<Material>(HumanoidBuilder.Root + "/Physics/DebugGround.mat");
                    var obstacleMaterial = AssetDatabase.LoadAssetAtPath<Material>(HumanoidBuilder.Root + "/Physics/Obstacle.mat");
                    if (obstacleMaterial == null) { obstacleMaterial = new Material(Shader.Find("Standard")) { color = new Color(0.75f, 0.38f, 0.13f) }; AssetDatabase.CreateAsset(obstacleMaterial, HumanoidBuilder.Root + "/Physics/Obstacle.mat"); }
                    for (int lane = 0; lane < 16; lane++)
                    {
                        var laneObject = new GameObject("Course_" + lane.ToString("D2"));
                        laneObject.transform.position = new Vector3((lane % 4) * 4f, 0f, (lane / 4) * 18f);
                        var course = laneObject.AddComponent<ObstacleWalkCourse>(); course.lane = lane;
                        course.surfaces = new WalkCourseSurface[6];
                        course.surfaces[0] = Surface(course, "Platform", new Vector3(0f, 0.35f, 0f), new Vector3(2.4f, 0.3f, 14f), true, groundMaterial);
                        course.surfaces[1] = Surface(course, "LowBar_A", new Vector3(0f, 0f, -3.5f), new Vector3(2.4f, 0.06f, 0.18f), true, obstacleMaterial);
                        course.surfaces[2] = Surface(course, "Step", new Vector3(0f, 0f, -1.4f), new Vector3(2.4f, 0.10f, 0.6f), true, obstacleMaterial);
                        course.surfaces[3] = Surface(course, "LowBar_B", new Vector3(0f, 0f, 0.4f), new Vector3(2.4f, 0.15f, 0.20f), true, obstacleMaterial);
                        course.surfaces[4] = Surface(course, "TurnBlock_Right", new Vector3(0.55f, 0f, 3.1f), new Vector3(1.1f, 0.45f, 0.5f), false, obstacleMaterial);
                        course.surfaces[5] = Surface(course, "TurnBlock_Left", new Vector3(-0.55f, 0f, 4.6f), new Vector3(1.1f, 0.45f, 0.5f), false, obstacleMaterial);
                        course.Configure(3);
                        var actor = (GameObject)PrefabUtility.InstantiatePrefab(prefab, staging);
                        actor.transform.position = course.Start;
                        actor.name = "Walker_" + lane.ToString("D2"); actor.GetComponent<HumanoidWalkAgent>().course = course;
                    }
                    var cameraObject = new GameObject("CourseCamera"); var camera = cameraObject.AddComponent<Camera>();
                    cameraObject.transform.position = new Vector3(-4f, 4f, -10f); cameraObject.transform.LookAt(new Vector3(0f, 1f, -3f));
                    camera.fieldOfView = 55f; camera.nearClipPlane = 0.05f;
                    var lightObject = new GameObject("CourseLight"); lightObject.transform.rotation = Quaternion.Euler(40f, -30f, 0f);
                    var light = lightObject.AddComponent<Light>(); light.type = LightType.Directional; light.intensity = 1.2f;
                    if (!EditorSceneManager.SaveScene(staging, ScenePath)) throw new InvalidOperationException("Could not save obstacle course scene.");
                }
                AssetDatabase.SaveAssets();
                return new { prefab = PrefabPath, scene = ScenePath, lanes = 16, createdScene, actions = HumanoidWalkAgent.ActionCount,
                    observations = HumanoidWalkAgent.ObservationCount, maximumRfcForce = 800, maximumRfcTorque = 160, schema = HumanoidWalkAgent.Schema };
            }
            finally { SceneManager.SetActiveScene(original); EditorSceneManager.CloseScene(staging, true); }
        }

        static WalkCourseSurface Surface(ObstacleWalkCourse course, string name, Vector3 position, Vector3 size, bool walkable, Material material)
        {
            var go = GameObject.CreatePrimitive(PrimitiveType.Cube); go.name = name; go.transform.SetParent(course.transform, false);
            go.transform.localPosition = position; go.transform.localScale = size;
            go.GetComponent<Renderer>().sharedMaterial = material;
            go.AddComponent<GroundSurface>(); var collider = go.GetComponent<Collider>();
            collider.sharedMaterial = AssetDatabase.LoadAssetAtPath<HumanoidDefinition>(HumanoidBuilder.DefinitionPath).footMaterial;
            var s = go.AddComponent<WalkCourseSurface>(); s.course = course; s.surface = collider; s.walkable = walkable; s.fullHeight = size.y; return s;
        }

        [MenuItem("Tools/RL Humanoid/Build Isolated Walk Player")]
        public static void BuildPlayerMenu() { Debug.Log(BuildPlayer()); }
        public static object BuildPlayer()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) throw new InvalidOperationException("Build player in Edit Mode.");
            Directory.CreateDirectory(Path.GetDirectoryName(PlayerPath));
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions { scenes = new[] { ScenePath }, locationPathName = PlayerPath,
                target = BuildTarget.StandaloneWindows64, options = BuildOptions.None });
            if (report.summary.result != BuildResult.Succeeded) throw new InvalidOperationException("Walk player build failed: " + report.summary.result);
            var definition = AssetDatabase.LoadAssetAtPath<HumanoidDefinition>(HumanoidBuilder.DefinitionPath);
            var result = new { player = PlayerPath, seconds = report.summary.totalTime.TotalSeconds, bytes = report.summary.totalSize,
                solverIterations = definition.solverIterations, solverVelocityIterations = definition.solverVelocityIterations, schema = HumanoidWalkAgent.Schema };
            string directory = Path.GetFullPath(Path.Combine(Application.dataPath, "../.mlagents/walk")); Directory.CreateDirectory(directory);
            File.WriteAllText(Path.Combine(directory, "player-build.json"), Newtonsoft.Json.JsonConvert.SerializeObject(result));
            return result;
        }
    }
}
