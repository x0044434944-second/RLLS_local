using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEditor;
using UnityEngine.SceneManagement;
using Unity.MLAgents;
using Newtonsoft.Json;

namespace Project.PhysicalHumanoid.Editor
{
    public static class ObstacleWalkValidator
    {
        public static object ValidateSteps()
        {
            var reports = new List<object>();
            var tracker = new AlternatingStepTracker();
            Vector3 left = new Vector3(-0.1f, 0f, 0f), right = new Vector3(0.1f, 0f, -0.25f), root = Vector3.zero;
            tracker.Reset(left, right, Vector3.forward);
            TickGrounded(tracker, root, left, right);
            Swing(tracker, 1, ref root, ref left, ref right, 0.3f, 0.2f, true, 0.08f);
            Check(tracker.ValidSteps == 1, "Right foot crossing must produce one genuine step");
            Swing(tracker, 0, ref root, ref left, ref right, 0.65f, 0.4f, true, 0.08f);
            Check(tracker.ValidSteps == 2, "Left foot crossing must alternate with right");
            reports.Add(new { test = "genuine_left_right", passed = true, steps = tracker.ValidSteps });
            for (int i = 0; i < 50; i++) TickGrounded(tracker, root, left, right);
            Check(tracker.ValidSteps == 2, "Stable landing must not repeat reward");
            reports.Add(new { test = "duplicate_contact", passed = true });
            Swing(tracker, 0, ref root, ref left, ref right, 1f, 0.6f, true, 0.08f);
            Check(tracker.ValidSteps == 2, "Same foot cannot be counted twice");
            reports.Add(new { test = "same_foot_repeated", passed = true });

            foreach (var scenario in new[] { "treadmill", "no_lift", "jump" })
            {
                left = new Vector3(-0.1f, 0f, 0f); right = new Vector3(0.1f, 0f, -0.25f); root = Vector3.zero;
                tracker.Reset(left, right, Vector3.forward); TickGrounded(tracker, root, left, right);
                Swing(tracker, 1, ref root, ref left, ref right, 0.3f, scenario == "treadmill" ? 0f : 0.2f,
                    scenario != "jump", scenario == "no_lift" ? 0.001f : 0.08f);
                Check(tracker.ValidSteps == 0, scenario + " must not count as a walking step");
                if (scenario == "jump") Check(tracker.JumpEvents == 1, "Double flight must be logged once");
                reports.Add(new { test = scenario, passed = true });
            }
            tracker.Reset(left, right, Vector3.forward);
            for (int i = 0; i < 100; i++) tracker.Tick(0.01f, root, i < 50 ? Vector3.forward : Vector3.back, left, right, true, true, 0f, 0f);
            Check(tracker.ValidSteps == 0, "Rotating route frame must not generate steps");
            reports.Add(new { test = "turn_without_swing", passed = true });
            tracker.Reset(left, right, Vector3.forward); Check(tracker.ValidSteps == 0, "Reset must clear steps");
            reports.Add(new { test = "reset", passed = true });
            return reports;
        }

        static void TickGrounded(AlternatingStepTracker tracker, Vector3 root, Vector3 left, Vector3 right)
        { tracker.Tick(0.01f, root, Vector3.forward, left, right, true, true, 0f, 0f); }
        static void Swing(AlternatingStepTracker tracker, int foot, ref Vector3 root, ref Vector3 left, ref Vector3 right,
            float endFootZ, float endRootZ, bool otherGrounded, float clearance)
        {
            Vector3 initial = foot == 0 ? left : right; Vector3 initialRoot = root;
            for (int i = 0; i < 35; i++)
            {
                float t = i / 34f; Vector3 p = initial; p.z = Mathf.Lerp(initial.z, endFootZ, t);
                root.z = Mathf.Lerp(initialRoot.z, endRootZ, t);
                if (foot == 0) left = p; else right = p;
                tracker.Tick(0.01f, root, Vector3.forward, left, right, foot == 0 ? false : otherGrounded, foot == 1 ? false : otherGrounded,
                    foot == 0 ? clearance : 0f, foot == 1 ? clearance : 0f);
            }
            for (int i = 0; i < 6; i++) TickGrounded(tracker, root, left, right);
        }

        public static object Run()
        {
            if (!EditorApplication.isPlaying) throw new InvalidOperationException("Run physical checks in Play Mode.");
            var previous = SceneManager.GetActiveScene();
            var scene = SceneManager.CreateScene("__ObstacleWalkValidation", new CreateSceneParameters(LocalPhysicsMode.Physics3D));
            SceneManager.SetActiveScene(scene);
            var report = new Dictionary<string, object>();
            try
            {
                report["step_logic"] = ValidateSteps();
                var floor = GameObject.CreatePrimitive(PrimitiveType.Cube); floor.transform.position = new Vector3(0f, 0.35f, 0f); floor.transform.localScale = new Vector3(2.4f, 0.3f, 14f);
                floor.AddComponent<GroundSurface>();
                var courseObject = new GameObject("ValidationCourse"); var course = courseObject.AddComponent<ObstacleWalkCourse>();
                var surface = floor.AddComponent<WalkCourseSurface>(); surface.surface = floor.GetComponent<Collider>(); surface.course = course;
                course.surfaces = new[] { surface }; course.Configure(3);
                Check(course.Sample(course.Start, out float height, out bool walkable) && walkable && Mathf.Abs(height - 0.5f) < 0.001f, "Platform terrain height");
                Check(!course.Sample(course.Start + Vector3.right * 4f, out _, out _), "Terrain must not query neighboring lane");
                course.Configure(1);
                var goal = course.WorldPoint(course.route.Length - 1);
                var cruising = course.CommandVelocity(goal - Vector3.forward * 2f, 1, 0.55f);
                var approaching = course.CommandVelocity(goal - Vector3.forward * 0.5f, 1, 0.55f);
                var overshooting = course.CommandVelocity(goal + Vector3.forward * 0.5f, 1, 0.55f);
                Check(cruising.z > 0.5f && approaching.z > 0f && approaching.magnitude < cruising.magnitude,
                    "The final segment must brake before the goal");
                Check(course.CommandVelocity(goal, 1, 0.55f).sqrMagnitude < 0.000001f,
                    "The goal must command zero target velocity");
                Check(overshooting.z < 0f, "Goal overshoot must command return instead of forward acceleration");
                report["goal_command"] = new { passed = true, cruisingSpeed = cruising.magnitude,
                    approachingSpeed = approaching.magnitude, overshootVelocityZ = overshooting.z };
                course.Configure(3);
                var container = new GameObject("ValidationWalkerContainer"); container.SetActive(false);
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(ObstacleWalkBuilder.PrefabPath);
                var character = UnityEngine.Object.Instantiate(prefab, container.transform);
                var agent = character.GetComponent<HumanoidWalkAgent>(); agent.enabled = false; agent.course = course;
                UnityEngine.Object.DestroyImmediate(character.GetComponent<DecisionRequester>());
                var controller = character.GetComponent<JointPoseController>(); controller.enabled = false;
                var rfc = character.GetComponent<TorsoResidualController>(); rfc.enabled = false;
                container.SetActive(true);
                var rig = character.GetComponent<PhysicalHumanoidRig>(); rig.InitializeRig(); rig.ResetToPose(origin: course.Start + Vector3.up);
                var values = agent.ObservationSnapshot(); Check(values.Length == 430 && values.All(PhysicalHumanoidRig.Finite), "Observation schema or invalid observation");
                report["schema"] = new { actions = 34, observations = values.Length, lanes = 16, rfcForceLimit = rfc.maximumForce, rfcTorqueLimit = rfc.maximumTorque };
                // Exercise the complete loaded chain. Anchored joint trials alone miss solver-induced falls.
                var supportTrials = new List<object>();
                foreach (float yaw in new[] {-5f,0f,5f})
                {
                    rig.ResetToPose(origin: course.Start, heading: Quaternion.Euler(0f,yaw,0f)); rfc.ResetAssistance(); rfc.strength = 1f;
                    float minimumHeight = float.PositiveInfinity, maximumTilt = 0f, maximumAnchorError = 0f;
                    int supported = 0;
                    for (int step=0; step<3000; step++)
                    {
                        controller.ApplyTargets(); rfc.Apply(.01f); scene.GetPhysicsScene().Simulate(.01f);
                        float pelvisHeight = rig.Pelvis.position.y - course.platformTop;
                        float tilt = Vector3.Angle(rig.bodies[2].rigidbody.rotation*Vector3.up,Vector3.up);
                        minimumHeight = Mathf.Min(minimumHeight,pelvisHeight); maximumTilt = Mathf.Max(maximumTilt,tilt);
                        maximumAnchorError = Mathf.Max(maximumAnchorError,rig.MaximumAnchorError);
                        if (rig.bodies[12].contact.IsGrounded || rig.bodies[15].contact.IsGrounded) supported++;
                        Check(rig.IsFinite() && pelvisHeight > .8f && tilt < 10f, "Loaded neutral stance failed: yaw="+yaw+", second="+(step*.01f)+", height="+pelvisHeight+", tilt="+tilt);
                        for (int i=0; i<16; i++) Check(rig.definition.bodies[i].foot || !rig.bodies[i].contact.IsGrounded, "Non-foot floor contact during neutral stance");
                    }
                    Check(supported > 2900, "Feet failed to support neutral stance");
                    Check(maximumAnchorError < .02f, "Excessive loaded anchor separation");
                    supportTrials.Add(new { yaw, seconds=30, minimumPelvisHeight=minimumHeight, maximumChestTilt=maximumTilt, maximumAnchorError, supportedSamples=supported });
                }
                report["loaded_standing"] = new { solverIterations=rig.Pelvis.solverIterations, solverVelocityIterations=rig.Pelvis.solverVelocityIterations, trials=supportTrials };
                foreach (var body in rig.bodies) body.rigidbody.useGravity = false;
                var trials = new List<object>(); float worstVelocity = 0f;
                foreach (Vector3 axis in new[] { Vector3.right, Vector3.forward }) foreach (float sign in new[] { -1f, 1f })
                {
                    rig.ResetToPose(origin: course.Start + Vector3.up); controller.ApplyTargets(); rfc.ResetAssistance();
                    var chest = rig.bodies[2].rigidbody; chest.rotation = Quaternion.AngleAxis(sign * 10f, axis);
                    Physics.SyncTransforms(); rfc.Apply(0.01f);
                    Check(Vector3.Dot(rfc.AppliedTorque, axis * -sign) > 0.1f, "RFC must oppose torso tilt");
                    Check(rfc.AppliedForce.magnitude <= 800.01f && rfc.AppliedTorque.magnitude <= 160.01f, "RFC limit exceeded");
                    scene.GetPhysicsScene().Simulate(0.01f);
                    Vector3 momentum = Vector3.zero; foreach (var body in rig.bodies) momentum += body.rigidbody.mass * body.rigidbody.velocity;
                    float velocity = momentum.magnitude / rig.definition.TotalMass; worstVelocity = Mathf.Max(worstVelocity, velocity);
                    Check(velocity < 0.01f, "RFC pair produced net linear propulsion: " + velocity);
                    trials.Add(new { axis = axis == Vector3.right ? "pitch" : "roll", sign, force = rfc.AppliedForce.magnitude, torque = rfc.AppliedTorque.magnitude, centerOfMassVelocity = velocity });
                }
                rig.ResetToPose(origin: course.Start + Vector3.up); rfc.ResetAssistance();
                rig.bodies[2].rigidbody.rotation = Quaternion.Euler(40f, 0f, 0f); rfc.SetRequest(1f, 1f); rfc.Apply(1f);
                Check(rfc.AppliedForce.magnitude <= 800.01f && rfc.AppliedTorque.magnitude <= 160.01f, "Saturated RFC must obey both limits");
                rfc.SetRequest(float.NaN, 0f); Check(rfc.InvalidRequest, "RFC invalid action guard"); rfc.ResetAssistance();
                Check(!rfc.InvalidRequest && rfc.AppliedForce == Vector3.zero, "RFC reset must clear force and invalid request");
                report["rfc"] = new { trials, maximumNetCenterOfMassVelocity = worstVelocity, saturationAndResetPassed = true };
                report["passed"] = true; return report;
            }
            catch (Exception e) { report["passed"] = false; report["error"] = e.ToString(); throw; }
            finally
            {
                string directory = Path.GetFullPath(Path.Combine(Application.dataPath, "../.mlagents/walk")); Directory.CreateDirectory(directory);
                try { File.WriteAllText(Path.Combine(directory, "validation.json"), JsonConvert.SerializeObject(report, Formatting.Indented)); }
                finally { SceneManager.SetActiveScene(previous); SceneManager.UnloadSceneAsync(scene); }
            }
        }
        static void Check(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    }
}
