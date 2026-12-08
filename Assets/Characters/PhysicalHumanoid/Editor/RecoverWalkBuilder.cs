using System;
using System.IO;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using Unity.Barracuda;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace Project.PhysicalHumanoid.Editor
{
    public static class RecoverWalkBuilder
    {
        public const string TrainingScene = "Assets/Scenes/RL/RecoverWalkTraining.unity";
        public const string PreviewScene = "Assets/Scenes/RL/RecoverWalkPreview.unity";
        public const string ModelPath = HumanoidBuilder.Root + "/Models/HumanoidRecoverWalk.onnx";
        public const string LongStrideModelPath = HumanoidBuilder.Root + "/Models/HumanoidRecoverWalk_LongStride450k.onnx";
        public const string JointPreviewResource = "RecoverPreview/HumanoidRecoverJoint_1000009";

        [MenuItem("Tools/RL Humanoid/Recover/Build Scenes")]
        public static void BuildScenes()
        {
            if (string.IsNullOrEmpty(SceneManager.GetActiveScene().path))
            {
                if (!Application.isBatchMode)
                    throw new InvalidOperationException("Open a saved scene before generating Recover assets.");
                EditorSceneManager.OpenScene("Assets/Scenes/RL/CharacterValidation.unity");
            }
            BuildScene(TrainingScene, true);
            BuildScene(PreviewScene, false);
            AssetDatabase.SaveAssets();
        }

        [MenuItem("Tools/RL Humanoid/Recover/Build Training Player")]
        public static void BuildTrainingPlayer()
        {
            BuildScenes();
            string path = Path.GetFullPath(".mlagents/builds/wasd-recover-position/RecoverWalk.exe");
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { TrainingScene },
                locationPathName = path,
                target = BuildTarget.StandaloneWindows64,
                options = BuildOptions.None
            });
            if (report.summary.result != BuildResult.Succeeded)
                throw new InvalidOperationException("Recover training build failed: " + report.summary.result);
            Debug.Log("Recover training player: " + path);
        }

        [MenuItem("Tools/RL Humanoid/Recover/Build Planning Training Player")]
        public static void BuildPlanningPlayer() => BuildPlanningPlayer(".mlagents/builds/recover-planning/RecoverPlanning.exe");

        public static void BuildPlanningV2Player() =>
            BuildPlanningPlayer(".mlagents/builds/recover-planning-v2/RecoverPlanningV2.exe");

        [MenuItem("Tools/RL Humanoid/Recover/Build Joint Training Player")]
        public static void BuildJointPlayer() =>
            BuildPlanningPlayer(".mlagents/builds/recover-joint/RecoverJoint.exe", true);

        static void BuildPlanningPlayer(string targetPath, bool joint = false)
        {
            const string copy = "Assets/Scenes/RL/RecoverPlanningBuild.unity";
            if (File.Exists(copy)) throw new InvalidOperationException("Build scene already exists at " + copy);
            string path = Path.GetFullPath(targetPath);
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            var model = joint ? null : AssetDatabase.LoadAssetAtPath<NNModel>(LongStrideModelPath);
            if (!joint && model == null) throw new InvalidOperationException("The 450k walker model is required.");
            var source = EditorSceneManager.OpenScene(TrainingScene, OpenSceneMode.Single);
            var layout = UnityEngine.Object.FindObjectOfType<RecoverTrainingLayout>();
            layout.frozenPlanningWalker = model;
            layout.jointTraining = joint;
            try
            {
                if (!EditorSceneManager.SaveScene(source, copy, true))
                    throw new InvalidOperationException("Could not save the planning build scene.");
                var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
                {
                    scenes = new[] { copy },
                    locationPathName = path,
                    target = BuildTarget.StandaloneWindows64,
                    options = BuildOptions.None
                });
                if (report.summary.result != BuildResult.Succeeded)
                    throw new InvalidOperationException("Recover planning build failed: " + report.summary.result);
                Debug.Log("Recover planning player: " + path);
            }
            finally
            {
                layout.frozenPlanningWalker = null;
                layout.jointTraining = false;
                AssetDatabase.DeleteAsset(copy);
            }
        }

        static void BuildScene(string path, bool training)
        {
            var previous = SceneManager.GetActiveScene();
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
            SceneManager.SetActiveScene(scene);
            try
            {
                new GameObject("Simulation").AddComponent<HumanoidSimulationSettings>();
                var camera = new GameObject("Recover Camera").AddComponent<Camera>();
                camera.transform.position = new Vector3(0f, 3f, -5.5f);
                camera.transform.LookAt(new Vector3(0f, .8f, .7f));
                var light = new GameObject("Sun").AddComponent<Light>();
                light.type = LightType.Directional;
                light.transform.rotation = Quaternion.Euler(45f, -30f, 0f);

                var source = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidBuilder.PrefabPath);
                var model = AssetDatabase.LoadAssetAtPath<NNModel>(ModelPath);
                const int i = 0;
                {
                    var lane = new GameObject("Recover lane " + i);
                    lane.transform.position = new Vector3(i % 4 * 19f, 0f, i / 4 * 24f);
                    var terrain = lane.AddComponent<RecoverTerrain>();
                    terrain.training = training;
                    terrain.lane = i;
                    var material = AssetDatabase.LoadAssetAtPath<Material>(HumanoidBuilder.Root + "/Physics/DebugGround.mat");
                    var obstacleMaterial = AssetDatabase.LoadAssetAtPath<Material>(HumanoidBuilder.Root + "/Physics/Obstacle.mat");
                    var friction = source.GetComponent<PhysicalHumanoidRig>().definition.footMaterial;
                    Surface(lane.transform, "Floor", material, friction, new Vector3(0f, -.15f, 1f), new Vector3(18f, .3f, 21f));
                    terrain.obstacle = Surface(lane.transform, "Obstacle", obstacleMaterial, friction, Vector3.zero, Vector3.one);
                    terrain.steps = new Transform[5];
                    for (int step = 0; step < terrain.steps.Length; step++)
                        terrain.steps[step] = Surface(lane.transform, "Step " + (step + 1), obstacleMaterial, friction, Vector3.zero, Vector3.one);
                    terrain.Configure(RecoverTerrain.TerrainKind.Flat, .1f, .48f);

                    var actor = (GameObject)PrefabUtility.InstantiatePrefab(source, scene);
                    PrefabUtility.UnpackPrefabInstance(actor, PrefabUnpackMode.Completely, InteractionMode.AutomatedAction);
                    actor.name = "Recover Walker " + i;
                    actor.transform.position = lane.transform.position + Vector3.back * 1.4f;
                    UnityEngine.Object.DestroyImmediate(actor.GetComponent<DecisionRequester>());
                    UnityEngine.Object.DestroyImmediate(actor.GetComponent<HumanoidAgent>());
                    var sampler = actor.GetComponent<ReferencePoseSampler>();
                    if (sampler != null) sampler.enabled = false;
                    var residual = actor.GetComponent<ResidualWrenchAdapter>();
                    if (residual != null) residual.enabled = false;
                    var joints = actor.GetComponent<JointPoseController>();
                    joints.allowUpperBodyActions = true;
                    joints.actionRangeByBody = new[] { 0f, .22f, .22f, .12f, .34f, .3f, .15f, .34f, .3f, .15f, .35f, .42f, .36f, .35f, .42f, .36f };
                    var rig = actor.GetComponent<PhysicalHumanoidRig>();
                    var assist = new GameObject("Chest force application");
                    assist.transform.SetParent(rig.bodies[2].rigidbody.transform, false);
                    assist.transform.localPosition = (rig.definition.bodies[1].bindPosition - rig.definition.bodies[2].bindPosition) * -.5f;
                    var torso = actor.AddComponent<TorsoResidualController>();
                    torso.stiffness = 260f;
                    torso.damping = 32f;
                    torso.assistPoint = assist.transform;
                    var behavior = actor.GetComponent<BehaviorParameters>();
                    behavior.BehaviorName = RecoverWalkAgent.Behavior;
                    behavior.BrainParameters.VectorObservationSize = RecoverWalkAgent.ObservationCount;
                    behavior.BrainParameters.NumStackedVectorObservations = 1;
                    behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(RecoverWalkAgent.ActionCount);
                    behavior.Model = training ? null : model;
                    behavior.BehaviorType = training ? BehaviorType.Default : model == null ? BehaviorType.HeuristicOnly : BehaviorType.InferenceOnly;
                    var agent = actor.AddComponent<RecoverWalkAgent>();
                    agent.MaxStep = 0;
                    agent.terrain = terrain;
                    agent.viewCamera = camera;
                    if (!training && model != null)
                    {
                        agent.predictiveFootPlacement = .55f;
                        agent.activeUpperBody = .22f;
                        agent.longStridePreviewModel = AssetDatabase.LoadAssetAtPath<NNModel>(LongStrideModelPath);
                        agent.jointPreviewResource = JointPreviewResource;
                    }
                    actor.AddComponent<DecisionRequester>().DecisionPeriod = 5;
                    if (training)
                        new GameObject("Recover Training Layout").AddComponent<RecoverTrainingLayout>().template = agent;
                }
                if (!EditorSceneManager.SaveScene(scene, path)) throw new InvalidOperationException("Could not save " + path);
            }
            finally
            {
                if (previous.IsValid() && previous.isLoaded) SceneManager.SetActiveScene(previous);
                EditorSceneManager.CloseScene(scene, true);
            }
        }

        static Transform Surface(Transform parent, string name, Material material, PhysicMaterial friction, Vector3 position, Vector3 scale)
        {
            var surface = GameObject.CreatePrimitive(PrimitiveType.Cube);
            surface.name = name;
            surface.transform.SetParent(parent, false);
            surface.transform.localPosition = position;
            surface.transform.localScale = scale;
            surface.GetComponent<Renderer>().sharedMaterial = material;
            surface.GetComponent<Collider>().sharedMaterial = friction;
            surface.AddComponent<GroundSurface>();
            return surface.transform;
        }
    }
}
