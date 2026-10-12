using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using UnityEngine;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine.SceneManagement;
using Unity.MLAgents;
using Unity.MLAgents.Policies;

namespace Project.PhysicalHumanoid.Editor
{
    public static class HumanoidPhysicsValidator
    {
        [MenuItem("Tools/RL Humanoid/Validate Physics and Reset (Play Mode)")]
        public static void ValidateMenu() { Debug.Log(Run()); }

        public static object Run()
        {
            if (!EditorApplication.isPlaying) throw new InvalidOperationException("Run the isolated physics validation in Play Mode.");
            var previous = SceneManager.GetActiveScene();
            var scene = SceneManager.CreateScene("__HumanoidPhysicsValidation", new CreateSceneParameters(LocalPhysicsMode.Physics3D));
            SceneManager.SetActiveScene(scene);
            var report = new Dictionary<string, object>();
            try
            {
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidBuilder.PrefabPath);
                Check(prefab != null, "Character prefab missing");
                var container = new GameObject("ValidationCharacterContainer"); container.SetActive(false);
                var go = UnityEngine.Object.Instantiate(prefab, container.transform);
                go.GetComponent<HumanoidAgent>().enabled = false;
                UnityEngine.Object.DestroyImmediate(go.GetComponent<DecisionRequester>());
                go.GetComponent<JointPoseController>().enabled = false;
                container.SetActive(true);
                var rig = go.GetComponent<PhysicalHumanoidRig>(); rig.InitializeRig();
                var controller = go.GetComponent<JointPoseController>(); controller.ResetTargets(rig.standingPose);
                go.GetComponent<ReferencePoseSampler>().ResetReference();
                foreach (var b in rig.bodies) b.rigidbody.interpolation = RigidbodyInterpolation.None;
                Check(go.GetComponentsInChildren<Rigidbody>().Length == 16, "Rigid body count");
                Check(go.GetComponentsInChildren<Joint>().Length == 15, "Joint count");
                Check(go.GetComponentsInChildren<Collider>().Length == 16, "Collider count");
                Check(Mathf.Abs(rig.definition.TotalMass - 70f) < 0.01f, "Total mass");
                Check(go.GetComponent<PhysicsToSkeleton>().bindings.Length == 65, "Display skeleton bindings");
                Check(!go.GetComponent<ResidualWrenchAdapter>().enabled, "Residual forces must be disabled");
                Check(go.GetComponentsInChildren<Transform>().Count(t => t.name == "GripAttachment") == 2, "Hand attachments");
                rig.ResetToPose();
                var observations = go.GetComponent<HumanoidAgent>().ObservationSnapshot();
                Check(observations.Length == 335 && observations.All(PhysicalHumanoidRig.Finite), "Observation schema or nonfinite values");
                var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
                floor.name = "ValidationGround"; floor.transform.position = new Vector3(0f, -0.1f, 0f); floor.transform.localScale = new Vector3(20f, 0.2f, 20f);
                floor.AddComponent<GroundSurface>(); floor.GetComponent<Collider>().sharedMaterial = rig.definition.footMaterial;
                Physics.SyncTransforms();
                PhysicsScene physics = scene.GetPhysicsScene();
                float maximumAnchorError = 0f;
                int supportedFeetSamples = 0;
                float lowestPelvis = rig.Pelvis.position.y;
                for (int step = 0; step < 300; step++)
                {
                    controller.ApplyTargets(); physics.Simulate(0.01f);
                    maximumAnchorError = Mathf.Max(maximumAnchorError, rig.MaximumAnchorError);
                    lowestPelvis = Mathf.Min(lowestPelvis, rig.Pelvis.position.y);
                    if (rig.bodies[12].contact.IsGrounded || rig.bodies[15].contact.IsGrounded) supportedFeetSamples++;
                    Check(rig.IsFinite(), "Nonfinite body state during ground simulation");
                }
                Check(maximumAnchorError < 0.06f, "Excessive joint separation: " + maximumAnchorError);
                report["ground_simulation"] = new { seconds = 3f, maximumAnchorError, lowestPelvis, contactCallbackSamples = supportedFeetSamples };

                rig.ResetToPose(origin: Vector3.up);
                rig.Pelvis.isKinematic = true;
                var trials = new List<object>();
                report["joint_drive_trials"] = trials;
                float worstDriveError = 0f;
                for (int body = 1; body < rig.bodies.Length; body++)
                    for (int axis = 0; axis < 3; axis++)
                    {
                        var d = rig.definition.bodies[body];
                        if (d.activeAxes[axis] == 0) continue;
                        rig.ResetToPose(origin: Vector3.up);
                        controller.ApplyTargets();
                        for (int warmup = 0; warmup < 50; warmup++) { controller.ApplyTargets(); physics.Simulate(0.01f); }
                        float before = Angle(rig, body, axis);
                        var target = controller.TargetAngles[body];
                        float delta = target[axis] + 8f <= d.maximumAngles[axis] ? 8f : -8f;
                        target[axis] += delta; controller.TargetAngles[body] = target;
                        for (int step = 0; step < 100; step++) { controller.ApplyTargets(); physics.Simulate(0.01f); }
                        float after = Angle(rig, body, axis);
                        float movement = Mathf.DeltaAngle(before, after);
                        Quaternion actual = Quaternion.Inverse(rig.bodies[d.parent].rigidbody.rotation) * rig.bodies[body].rigidbody.rotation;
                        float error = Quaternion.Angle(actual, d.RelativeRotation(target));
                        worstDriveError = Mathf.Max(worstDriveError, error);
                        trials.Add(new { body = d.name, axis, before, after, requestedChange = delta, measuredChange = movement, targetError = error });
                        Check(rig.IsFinite(), "Nonfinite body state in joint trial: " + d.name);
                        Check(movement * Mathf.Sign(delta) > 2f, "Joint failed to move in target direction: " + d.name + "/" + axis + " moved " + movement);
                        Check(error < 15f, "Joint tracking error: " + d.name + "/" + axis + " error " + error);
                    }
                Check(trials.Count == 32, "Every controlled axis must be exercised");
                report["joint_drives"] = new { axesTested = trials.Count, worstTargetErrorDegrees = worstDriveError, trials };

                rig.Pelvis.isKinematic = false;
                float resetError = 0f;
                for (int iteration = 0; iteration < 30; iteration++)
                {
                    foreach (var b in rig.bodies) { b.rigidbody.velocity = UnityEngine.Random.insideUnitSphere; b.rigidbody.angularVelocity = UnityEngine.Random.insideUnitSphere; }
                    rig.ResetToPose();
                    foreach (var b in rig.bodies)
                    {
                        Check(b.rigidbody.velocity.sqrMagnitude < 0.000001f && b.rigidbody.angularVelocity.sqrMagnitude < 0.000001f, "Residual reset velocity");
                        Check(!b.contact.HasExternalContact, "Residual contact state");
                    }
                    resetError = Mathf.Max(resetError, rig.MaximumAnchorError);
                    Check(rig.IsFinite(), "Nonfinite reset state");
                }
                Check(resetError < 0.0002f, "Reset anchor mismatch: " + resetError);
                rig.GetComponent<PhysicsToSkeleton>().SyncSkeleton();
                float boneMismatch = 0f;
                foreach (var binding in rig.GetComponent<PhysicsToSkeleton>().bindings)
                {
                    if (binding.secondaryBody >= 0) continue;
                    var rb = rig.bodies[binding.body].rigidbody;
                    boneMismatch = Mathf.Max(boneMismatch, Vector3.Distance(binding.bone.position, rb.position + rb.rotation * binding.localPosition));
                }
                Check(boneMismatch < 0.0002f, "Physics-to-skeleton binding mismatch");
                report["reset"] = new { repetitions = 30, maximumAnchorError = resetError, boneMismatch };
                report["schema"] = new { bodies = 16, joints = 15, actions = 32, observations = 335, visualBones = 65, massKg = rig.definition.TotalMass };
                report["passed"] = true;
                return report;
            }
            catch (Exception error) { report["passed"] = false; report["error"] = error.ToString(); throw; }
            finally
            {
                string directory = Path.GetFullPath(Path.Combine(Application.dataPath, "../.mlagents/character")); Directory.CreateDirectory(directory);
                File.WriteAllText(Path.Combine(directory, "physics-validation.json"), JsonConvert.SerializeObject(report, Formatting.Indented));
                SceneManager.SetActiveScene(previous);
                SceneManager.UnloadSceneAsync(scene);
            }
        }

        static float Angle(PhysicalHumanoidRig rig, int body, int axis)
        {
            var d = rig.definition.bodies[body]; var frame = d.JointFrame;
            Quaternion relative = Quaternion.Inverse(rig.bodies[d.parent].rigidbody.rotation) * rig.bodies[body].rigidbody.rotation;
            return Mathf.DeltaAngle(0f, (Quaternion.Inverse(frame) * relative * frame).eulerAngles[axis]);
        }
        static void Check(bool passed, string message) { if (!passed) throw new InvalidOperationException(message); }
    }
}
