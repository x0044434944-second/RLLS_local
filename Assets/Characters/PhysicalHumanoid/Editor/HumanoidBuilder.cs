using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine.SceneManagement;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;

namespace Project.PhysicalHumanoid.Editor
{
    public static class HumanoidBuilder
    {
        public const string Root = "Assets/Characters/PhysicalHumanoid";
        public const string Source = "Assets/Model/Idle (1).fbx";
        public const string PrefabPath = Root + "/Prefabs/RLHumanoid.prefab";
        public const string ScenePath = "Assets/Scenes/RL/CharacterValidation.unity";
        public const string DefinitionPath = Root + "/Definitions/HumanoidDefinition.asset";
        public const string PosePath = Root + "/Definitions/StandingPose.asset";

        [MenuItem("Tools/RL Humanoid/Build Character Assets")]
        public static void BuildMenu() { Debug.Log(Build()); }

        public static object Build()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) throw new InvalidOperationException("Build character assets in Edit Mode.");
            var source = AssetDatabase.LoadAssetAtPath<GameObject>(Source);
            if (source == null) throw new InvalidOperationException("Source FBX is missing: " + Source);
            foreach (string directory in new[] { Root + "/Prefabs", Root + "/Definitions", Root + "/Physics", "Assets/Scenes/RL" }) EnsureFolder(directory);
            var previousScene = SceneManager.GetActiveScene();
            var staging = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Additive);
            GameObject character = null;
            try
            {
                character = new GameObject("RLHumanoid");
                SceneManager.MoveGameObjectToScene(character, staging);
                GameObject visual = UnityEngine.Object.Instantiate(source, character.transform);
                visual.name = "VisualRig";
                visual.transform.SetLocalPositionAndRotation(Vector3.zero, Quaternion.identity);
                RestoreBindPose(visual);
                var bones = visual.GetComponentsInChildren<Transform>(true).Where(t => t.name.StartsWith("mixamorig:")).ToDictionary(t => t.name);
                HumanoidDefinition definition = AssetDatabase.LoadAssetAtPath<HumanoidDefinition>(DefinitionPath);
                if (definition == null)
                {
                    definition = ScriptableObject.CreateInstance<HumanoidDefinition>();
                    definition.bodies = CreateBodyDefinitions(bones);
                    definition.bodyMaterial = Material("BodyPhysicsMaterial", 0.5f, 0.6f);
                    definition.footMaterial = Material("FootPhysicsMaterial", 0.8f, 1f);
                    AssetDatabase.CreateAsset(definition, DefinitionPath);
                }
                definition.Validate();
                HumanoidPose pose = AssetDatabase.LoadAssetAtPath<HumanoidPose>(PosePath);
                if (pose == null)
                {
                    pose = ScriptableObject.CreateInstance<HumanoidPose>();
                    pose.jointAngles[4] = new Vector3(0f, 0f, 75f);
                    pose.jointAngles[7] = new Vector3(0f, 0f, -75f);
                    pose.jointAngles[5] = pose.jointAngles[8] = new Vector3(15f, 0f, 0f);
                    pose.jointAngles[10] = pose.jointAngles[13] = new Vector3(-3f, 0f, 0f);
                    pose.jointAngles[11] = pose.jointAngles[14] = new Vector3(6f, 0f, 0f);
                    pose.jointAngles[12] = pose.jointAngles[15] = new Vector3(-3f, 0f, 0f);
                    AssetDatabase.CreateAsset(pose, PosePath);
                }
                var rig = character.AddComponent<PhysicalHumanoidRig>();
                rig.definition = definition;
                rig.standingPose = pose;
                var physics = Child(character.transform, "PhysicsBodies");
                for (int i = 0; i < definition.bodies.Length; i++)
                {
                    var d = definition.bodies[i];
                    var go = Child(physics, d.name).gameObject;
                    go.transform.localPosition = d.bindPosition;
                    var rb = go.AddComponent<Rigidbody>();
                    rb.mass = d.mass;
                    rb.drag = 0.02f;
                    rb.angularDrag = 0.05f;
                    rb.solverIterations = definition.solverIterations;
                    rb.solverVelocityIterations = definition.solverVelocityIterations;
                    rb.maxAngularVelocity = definition.maximumAngularVelocity;
                    rb.interpolation = RigidbodyInterpolation.Interpolate;
                    rb.collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
                    var shape = Child(go.transform, "CollisionShape");
                    shape.localPosition = d.colliderCenter;
                    shape.localRotation = d.colliderRotation;
                    Collider collider;
                    if (d.shape == BodyShape.Box)
                    {
                        var box = shape.gameObject.AddComponent<BoxCollider>(); box.size = d.colliderSize; collider = box;
                    }
                    else if (d.shape == BodyShape.Sphere)
                    {
                        var sphere = shape.gameObject.AddComponent<SphereCollider>(); sphere.radius = d.radius; collider = sphere;
                    }
                    else
                    {
                        var capsule = shape.gameObject.AddComponent<CapsuleCollider>(); capsule.radius = d.radius; capsule.height = d.height; collider = capsule;
                    }
                    collider.sharedMaterial = d.foot ? definition.footMaterial : definition.bodyMaterial;
                    var sensor = go.AddComponent<BodyContactSensor>(); sensor.owner = rig; sensor.bodyIndex = i;
                    ConfigurableJoint joint = i == 0 ? null : ConfigureJoint(go, rb, rig.bodies[d.parent].rigidbody, d);
                    rig.bodies[i] = new PhysicalBody { rigidbody = rb, collider = collider, contact = sensor, joint = joint };
                    rb.ResetCenterOfMass(); rb.ResetInertiaTensor();
                }
                var follower = character.AddComponent<PhysicsToSkeleton>();
                follower.bindings = BuildBindings(bones, definition);
                character.AddComponent<JointPoseController>();
                character.AddComponent<HumanoidResetter>();
                character.AddComponent<HumanoidDebugView>();
                var residual = character.AddComponent<ResidualWrenchAdapter>(); residual.enabled = false;
                var referenceContainer = Child(character.transform, "ReferenceRig");
                var referenceModel = UnityEngine.Object.Instantiate(visual, referenceContainer);
                referenceModel.name = "ReferenceModel";
                foreach (var renderer in referenceModel.GetComponentsInChildren<Renderer>(true)) renderer.enabled = false;
                var sampler = character.AddComponent<ReferencePoseSampler>();
                sampler.referenceModel = referenceModel;
                var referenceBones = referenceModel.GetComponentsInChildren<Transform>(true).ToDictionary(t => t.name);
                for (int i = 0; i < rig.bodies.Length; i++) sampler.referenceBones[i] = referenceBones[definition.bodies[i].boneName];
                sampler.idleClip = AssetDatabase.LoadAllAssetsAtPath(Source).OfType<AnimationClip>().First(c => !c.name.StartsWith("__preview__"));
                sampler.useIdleReference = false;
                foreach (int hand in new[] { 6, 9 })
                {
                    var grip = Child(rig.bodies[hand].rigidbody.transform, "GripAttachment");
                    grip.localPosition = definition.bodies[hand].colliderCenter;
                    Child(grip, "AttackOrigin");
                }
                var behavior = character.AddComponent<BehaviorParameters>();
                behavior.BehaviorName = "HumanoidStanding";
                behavior.BrainParameters.VectorObservationSize = HumanoidDefinition.ObservationCount;
                behavior.BrainParameters.NumStackedVectorObservations = 1;
                behavior.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(HumanoidDefinition.ActionCount);
                behavior.BehaviorType = BehaviorType.Default;
                character.AddComponent<HumanoidAgent>();
                var requester = character.AddComponent<DecisionRequester>(); requester.DecisionPeriod = 2; requester.TakeActionsBetweenDecisions = true;
                var existing = AssetDatabase.LoadAssetAtPath<GameObject>(PrefabPath);
                if (existing != null && existing.GetComponent<PhysicalHumanoidRig>() == null) throw new InvalidOperationException("Refusing to replace an unrelated prefab.");
                var prefab = PrefabUtility.SaveAsPrefabAsset(character, PrefabPath);
                if (prefab == null) throw new InvalidOperationException("Prefab creation failed.");
                UnityEngine.Object.DestroyImmediate(character); character = null;
                bool createdScene = AssetDatabase.LoadAssetAtPath<SceneAsset>(ScenePath) == null;
                if (createdScene)
                {
                    var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
                    floor.name = "TrainingGround"; SceneManager.MoveGameObjectToScene(floor, staging);
                    floor.transform.position = new Vector3(0f, -0.1f, 0f); floor.transform.localScale = new Vector3(12f, 0.2f, 12f);
                    floor.AddComponent<GroundSurface>(); floor.GetComponent<Collider>().sharedMaterial = definition.footMaterial;
                    var groundMaterial = AssetDatabase.LoadAssetAtPath<UnityEngine.Material>(Root + "/Physics/DebugGround.mat");
                    if (groundMaterial == null)
                    {
                        groundMaterial = new UnityEngine.Material(Shader.Find("Standard")) { color = new Color(0.2f, 0.25f, 0.3f) };
                        AssetDatabase.CreateAsset(groundMaterial, Root + "/Physics/DebugGround.mat");
                    }
                    floor.GetComponent<Renderer>().sharedMaterial = groundMaterial;
                    PrefabUtility.InstantiatePrefab(prefab, staging);
                    var camera = new GameObject("CharacterCamera"); SceneManager.MoveGameObjectToScene(camera, staging);
                    camera.transform.position = new Vector3(3f, 2f, 4f); camera.transform.LookAt(new Vector3(0f, 1f, 0f));
                    var cam = camera.AddComponent<Camera>(); cam.depth = 10f; cam.fieldOfView = 42f; cam.nearClipPlane = 0.05f;
                    var lightObject = new GameObject("CharacterLight"); SceneManager.MoveGameObjectToScene(lightObject, staging);
                    lightObject.transform.rotation = Quaternion.Euler(45f, -30f, 0f);
                    var light = lightObject.AddComponent<Light>(); light.type = LightType.Directional; light.intensity = 1.15f; light.shadows = LightShadows.Soft;
                    var settings = new GameObject("SimulationSettings"); SceneManager.MoveGameObjectToScene(settings, staging);
                    settings.AddComponent<HumanoidSimulationSettings>();
                    if (!EditorSceneManager.SaveScene(staging, ScenePath)) throw new InvalidOperationException("Scene save failed.");
                }
                AssetDatabase.SaveAssets();
                return new { prefab = PrefabPath, scene = ScenePath, createdScene = createdScene, bodies = definition.bodies.Length,
                    joints = definition.bodies.Length - 1, actions = HumanoidDefinition.ActionCount, observations = HumanoidDefinition.ObservationCount, mass = definition.TotalMass };
            }
            finally
            {
                if (character != null) UnityEngine.Object.DestroyImmediate(character);
                SceneManager.SetActiveScene(previousScene);
                EditorSceneManager.CloseScene(staging, true);
            }
        }

        static void RestoreBindPose(GameObject model)
        {
            var matrices = new Dictionary<Transform, Matrix4x4>();
            foreach (var renderer in model.GetComponentsInChildren<SkinnedMeshRenderer>(true))
            {
                var bind = renderer.sharedMesh.bindposes;
                for (int i = 0; i < renderer.bones.Length; i++) matrices[renderer.bones[i]] = renderer.transform.localToWorldMatrix * bind[i].inverse;
            }
            foreach (var pair in matrices.OrderBy(p => Depth(p.Key))) pair.Key.SetPositionAndRotation(pair.Value.GetColumn(3), pair.Value.rotation);
        }

        static int Depth(Transform t) { int n = 0; while (t.parent != null) { t = t.parent; n++; } return n; }
        static Transform Child(Transform parent, string name) { var go = new GameObject(name); go.transform.SetParent(parent, false); return go.transform; }
        static void EnsureFolder(string path)
        {
            if (AssetDatabase.IsValidFolder(path)) return;
            int split = path.LastIndexOf('/'); string parent = path.Substring(0, split); EnsureFolder(parent); AssetDatabase.CreateFolder(parent, path.Substring(split + 1));
        }
        static PhysicMaterial Material(string name, float dynamicFriction, float staticFriction)
        {
            string path = Root + "/Physics/" + name + ".physicMaterial";
            var material = AssetDatabase.LoadAssetAtPath<PhysicMaterial>(path);
            if (material != null) return material;
            material = new PhysicMaterial(name) { dynamicFriction = dynamicFriction, staticFriction = staticFriction, bounciness = 0f,
                frictionCombine = PhysicMaterialCombine.Average, bounceCombine = PhysicMaterialCombine.Minimum };
            AssetDatabase.CreateAsset(material, path); return material;
        }

        static ConfigurableJoint ConfigureJoint(GameObject go, Rigidbody rb, Rigidbody parent, BodyDefinition d)
        {
            var joint = go.AddComponent<ConfigurableJoint>();
            joint.connectedBody = parent; joint.autoConfigureConnectedAnchor = false;
            joint.anchor = d.anchor; joint.connectedAnchor = d.connectedAnchor;
            joint.axis = d.axis; joint.secondaryAxis = d.secondaryAxis;
            joint.xMotion = joint.yMotion = joint.zMotion = ConfigurableJointMotion.Locked;
            joint.angularXMotion = d.activeAxes.x == 0 ? ConfigurableJointMotion.Locked : ConfigurableJointMotion.Limited;
            joint.angularYMotion = d.activeAxes.y == 0 ? ConfigurableJointMotion.Locked : ConfigurableJointMotion.Limited;
            joint.angularZMotion = d.activeAxes.z == 0 ? ConfigurableJointMotion.Locked : ConfigurableJointMotion.Limited;
            // Native joint twist is measured connected-to-child; our action angles
            // describe child-to-connected rotation, so asymmetric X limits invert.
            joint.lowAngularXLimit = new SoftJointLimit { limit = -d.maximumAngles.x };
            joint.highAngularXLimit = new SoftJointLimit { limit = -d.minimumAngles.x };
            joint.angularYLimit = new SoftJointLimit { limit = d.maximumAngles.y };
            joint.angularZLimit = new SoftJointLimit { limit = d.maximumAngles.z };
            var drive = new JointDrive { positionSpring = d.stiffness, positionDamper = d.damping, maximumForce = d.maximumTorque };
            joint.rotationDriveMode = d.DofCount == 3 ? RotationDriveMode.Slerp : RotationDriveMode.XYAndZ;
            joint.slerpDrive = drive; joint.angularXDrive = drive; joint.angularYZDrive = drive;
            joint.enableCollision = false; joint.projectionMode = JointProjectionMode.None;
            return joint;
        }

        static BonePhysicsBinding[] BuildBindings(Dictionary<string, Transform> bones, HumanoidDefinition definition)
        {
            var result = new List<BonePhysicsBinding>();
            var byBone = definition.bodies.Select((b, i) => new { b.boneName, index = i }).ToDictionary(v => v.boneName, v => v.index);
            foreach (var bone in bones.Values.OrderBy(Depth))
            {
                var ancestor = bone;
                while (ancestor != null && !byBone.ContainsKey(ancestor.name)) ancestor = ancestor.parent;
                int body = ancestor == null ? 0 : byBone[ancestor.name];
                var binding = new BonePhysicsBinding { bone = bone, body = body, localPosition = bone.position - definition.bodies[body].bindPosition,
                    localRotation = bone.rotation };
                if (bone.name == "mixamorig:Spine1" || bone.name == "mixamorig:Neck")
                {
                    int secondary = bone.name == "mixamorig:Spine1" ? 2 : 3;
                    binding.secondaryBody = secondary; binding.secondaryPosition = bone.position - definition.bodies[secondary].bindPosition;
                    binding.secondaryRotation = bone.rotation; binding.blend = 0.5f;
                }
                result.Add(binding);
            }
            return result.ToArray();
        }

        static BodyDefinition[] CreateBodyDefinitions(Dictionary<string, Transform> bones)
        {
            string[] names = { "Pelvis", "Abdomen", "Chest", "Head", "LeftUpperArm", "LeftForearm", "LeftHand", "RightUpperArm", "RightForearm", "RightHand", "LeftThigh", "LeftShin", "LeftFoot", "RightThigh", "RightShin", "RightFoot" };
            string[] sourceBones = { "Hips", "Spine", "Spine2", "Head", "LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand", "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot" };
            int[] parents = { -1, 0, 1, 2, 2, 4, 5, 2, 7, 8, 0, 10, 11, 0, 13, 14 };
            float[] masses = { 11f, 10f, 17f, 5f, 2.5f, 1.5f, 0.8f, 2.5f, 1.5f, 0.8f, 5.5f, 2.3f, 0.9f, 5.5f, 2.3f, 0.9f };
            var definitions = new BodyDefinition[names.Length];
            for (int i = 0; i < definitions.Length; i++)
            {
                var bone = bones["mixamorig:" + sourceBones[i]];
                var d = definitions[i] = new BodyDefinition { name = names[i], boneName = bone.name, parent = parents[i], mass = masses[i],
                    bindPosition = bone.position, boneBindRotation = bone.rotation, activeAxes = i == 0 ? Vector3Int.zero : Vector3Int.one,
                    minimumAngles = new Vector3(-25f, -25f, -20f), maximumAngles = new Vector3(25f, 25f, 20f) };
                if (i > 0) { d.anchor = Vector3.zero; d.connectedAnchor = d.bindPosition - definitions[d.parent].bindPosition; }
            }
            Box(definitions[0], new Vector3(0f, -0.012f, 0f), new Vector3(0.245f, 0.18f, 0.19f));
            Box(definitions[1], new Vector3(0f, 0.085f, 0.015f), new Vector3(0.22f, 0.19f, 0.18f));
            Box(definitions[2], new Vector3(0f, 0.075f, 0f), new Vector3(0.29f, 0.24f, 0.18f));
            for (int i = 1; i <= 2; i++) { definitions[i].stiffness = 2200f; definitions[i].damping = 180f; definitions[i].maximumTorque = 500f; }
            definitions[2].minimumAngles.y = -35f; definitions[2].maximumAngles.y = 35f;
            var head = definitions[3]; head.shape = BodyShape.Sphere; head.radius = 0.105f; head.height = 0.21f; head.colliderCenter = new Vector3(0f, 0.085f, 0f);
            head.activeAxes = new Vector3Int(1, 1, 0); head.minimumAngles = new Vector3(-35f, -65f, 0f); head.maximumAngles = new Vector3(35f, 65f, 0f);
            head.anchor = bones["mixamorig:Neck"].position - head.bindPosition;
            head.connectedAnchor = bones["mixamorig:Neck"].position - definitions[2].bindPosition;
            head.stiffness = 160f; head.damping = 16f; head.maximumTorque = 40f;
            for (int arm = 4; arm <= 7; arm += 3)
            {
                float side = arm == 4 ? -1f : 1f;
                var upper = definitions[arm]; Capsule(upper, definitions[arm + 1].bindPosition - upper.bindPosition, 0.042f);
                upper.minimumAngles = new Vector3(-110f, -85f, -100f); upper.maximumAngles = new Vector3(110f, 85f, 100f);
                upper.stiffness = 500f; upper.damping = 45f; upper.maximumTorque = 120f;
                var forearm = definitions[arm + 1]; Capsule(forearm, definitions[arm + 2].bindPosition - forearm.bindPosition, 0.033f);
                forearm.axis = side < 0f ? Vector3.up : Vector3.down; forearm.secondaryAxis = Vector3.forward;
                forearm.activeAxes = new Vector3Int(1, 0, 0); forearm.minimumAngles = Vector3.zero; forearm.maximumAngles = new Vector3(145f, 0f, 0f);
                forearm.stiffness = 350f; forearm.damping = 35f; forearm.maximumTorque = 100f;
                var hand = definitions[arm + 2]; Capsule(hand, Vector3.right * side * 0.14f, 0.04f);
                hand.axis = forearm.axis; hand.secondaryAxis = Vector3.forward; hand.activeAxes = new Vector3Int(1, 1, 0);
                hand.minimumAngles = new Vector3(-55f, -35f, 0f); hand.maximumAngles = new Vector3(55f, 35f, 0f);
                hand.stiffness = 100f; hand.damping = 15f; hand.maximumTorque = 60f; hand.hand = true;
            }
            for (int leg = 10; leg <= 13; leg += 3)
            {
                var thigh = definitions[leg]; Capsule(thigh, definitions[leg + 1].bindPosition - thigh.bindPosition, 0.065f);
                thigh.minimumAngles = new Vector3(-80f, -35f, -35f); thigh.maximumAngles = new Vector3(35f, 35f, 35f);
                thigh.stiffness = 1800f; thigh.damping = 140f; thigh.maximumTorque = 400f;
                var shin = definitions[leg + 1]; Capsule(shin, definitions[leg + 2].bindPosition - shin.bindPosition, 0.047f);
                shin.activeAxes = new Vector3Int(1, 0, 0); shin.minimumAngles = Vector3.zero; shin.maximumAngles = new Vector3(140f, 0f, 0f);
                shin.stiffness = 1600f; shin.damping = 120f; shin.maximumTorque = 300f;
                var foot = definitions[leg + 2]; Box(foot, new Vector3(0f, -0.065f, 0.065f), new Vector3(0.105f, 0.07f, 0.255f));
                foot.activeAxes = new Vector3Int(1, 0, 1); foot.minimumAngles = new Vector3(-35f, 0f, -25f); foot.maximumAngles = new Vector3(35f, 0f, 25f);
                foot.stiffness = 1400f; foot.damping = 100f; foot.maximumTorque = 300f; foot.foot = true;
            }
            return definitions;
        }
        static void Box(BodyDefinition d, Vector3 center, Vector3 size) { d.shape = BodyShape.Box; d.colliderCenter = center; d.colliderSize = size; }
        static void Capsule(BodyDefinition d, Vector3 endpoint, float radius)
        {
            d.shape = BodyShape.Capsule; d.radius = radius; d.height = Mathf.Max(endpoint.magnitude, 2f * radius);
            d.colliderCenter = endpoint * 0.5f; d.colliderRotation = Quaternion.FromToRotation(Vector3.up, endpoint.normalized);
        }
    }
}
