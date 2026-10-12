using System;
using System.IO;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json;
using UnityEngine;
using UnityEditor;
using UnityEngine.SceneManagement;
using Unity.MLAgents;

namespace Project.PhysicalHumanoid.Editor
{
    // Audit the actual training prefab in an isolated physics scene; never edit source assets.
    public static class HumanoidModelAudit
    {
        static object V(Vector3 p) => new { x = p.x, y = p.y, z = p.z };
        static float Angle(PhysicalHumanoidRig rig, int i)
        {
            var d = rig.definition.bodies[i];
            var relative = Quaternion.Inverse(rig.bodies[d.parent].rigidbody.rotation) * rig.bodies[i].rigidbody.rotation;
            return Mathf.DeltaAngle(0, (Quaternion.Inverse(d.JointFrame) * relative * d.JointFrame).eulerAngles.x);
        }
        static object State(PhysicalHumanoidRig rig, JointPoseController controller, TorsoResidualController rfc, float seconds)
        {
            var feet = new[] { rig.bodies[12], rig.bodies[15] };
            return new { seconds, pelvis = V(rig.Pelvis.position), com = V(rig.CenterOfMass),
                pelvisTilt = Vector3.Angle(rig.Pelvis.rotation * Vector3.up, Vector3.up),
                chestTilt = Vector3.Angle(rig.bodies[2].rigidbody.rotation * Vector3.up, Vector3.up),
                anchorError = rig.MaximumAnchorError, poseError = controller.MeanPoseError(controller.TargetAngles),
                rfcForce = rfc.AppliedForce.magnitude, rfcTorque = rfc.AppliedTorque.magnitude,
                ankleTorques = new[] {12,15}.Select(i => new { body = rig.definition.bodies[i].name, torque = V(rig.bodies[i].joint.currentTorque) }).ToArray(),
                groundedBodies = Enumerable.Range(0,16).Where(i => rig.bodies[i].contact.IsGrounded).Select(i => rig.definition.bodies[i].name).ToArray(),
                feet = feet.Select(b => new { position = V(b.rigidbody.position), min = V(b.collider.bounds.min), max = V(b.collider.bounds.max), velocity = V(b.rigidbody.velocity) }).ToArray(),
                legAnglesX = new[] { 10,11,12,13,14,15 }.Select(i => new { body = rig.definition.bodies[i].name, actual = Angle(rig,i), target = controller.TargetAngles[i].x }).ToArray() };
        }
        public static object Run()
        {
            if (!EditorApplication.isPlaying) throw new InvalidOperationException("Audit requires Play Mode.");
            var previous = SceneManager.GetActiveScene();
            var scene = SceneManager.CreateScene("__HumanoidModelAudit", new CreateSceneParameters(LocalPhysicsMode.Physics3D));
            SceneManager.SetActiveScene(scene);
            var report = new Dictionary<string, object>();
            report["editorSceneAtEntry"] = previous.path;
            try
            {
                var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
                floor.name = "AuditFloor"; floor.transform.position = new Vector3(0,-.1f,0); floor.transform.localScale = new Vector3(20,.2f,20);
                floor.AddComponent<GroundSurface>();
                var holder = new GameObject("AuditHolder"); holder.SetActive(false);
                var character = UnityEngine.Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(ObstacleWalkBuilder.PrefabPath), holder.transform);
                UnityEngine.Object.DestroyImmediate(character.GetComponent<DecisionRequester>());
                character.GetComponent<HumanoidWalkAgent>().enabled = false;
                var controller = character.GetComponent<JointPoseController>(); controller.enabled = false;
                var rfc = character.GetComponent<TorsoResidualController>(); rfc.enabled = false;
                holder.SetActive(true);
                var rig = character.GetComponent<PhysicalHumanoidRig>(); rig.InitializeRig(); rig.ResetToPose();
                var follower = character.GetComponent<PhysicsToSkeleton>(); follower.SyncSkeleton();
                report["asset"] = ObstacleWalkBuilder.PrefabPath;
                report["structure"] = new { mass = rig.definition.TotalMass, rigidbodies = character.GetComponentsInChildren<Rigidbody>().Length,
                    joints = character.GetComponentsInChildren<Joint>().Length, colliders = character.GetComponentsInChildren<Collider>().Length,
                    agents = character.GetComponents<Agent>().Select(a => a.GetType().Name).ToArray(), scale = V(character.transform.lossyScale),
                    selfCollisionsIgnored = rig.ignoreNonAdjacentSelfCollision };
                report["bodyGeometry"] = rig.bodies.Select((b,i) => new { body = rig.definition.bodies[i].name, position = V(b.rigidbody.position),
                    mass = b.rigidbody.mass, com = V(b.rigidbody.worldCenterOfMass), inertia = V(b.rigidbody.inertiaTensor),
                    min = V(b.collider.bounds.min), max = V(b.collider.bounds.max),
                    jointAnchorError = i == 0 ? 0 : Vector3.Distance(b.joint.transform.TransformPoint(b.joint.anchor), b.joint.connectedBody.transform.TransformPoint(b.joint.connectedAnchor)),
                    lowXLimit = i == 0 ? 0 : b.joint.lowAngularXLimit.limit, highXLimit = i == 0 ? 0 : b.joint.highAngularXLimit.limit }).ToArray();
                report["toeDirections"] = new[] { "Left", "Right" }.Select(side => {
                    var foot = character.GetComponentsInChildren<Transform>().First(t => t.name == "mixamorig:" + side + "Foot");
                    var toe = character.GetComponentsInChildren<Transform>().First(t => t.name == "mixamorig:" + side + "ToeBase");
                    return new { side, foot = V(foot.position), toe = V(toe.position), direction = V(toe.position - foot.position) }; }).ToArray();
                var trials = new List<object>(); report["trials"] = trials;
                foreach (string trial in new[] { "standing_no_rfc", "standing_rfc", "straight_legs_rfc", "standing_stiff4_rfc", "standing_stiff40_rfc", "standing_torque100_rfc", "standing_solver24_rfc", "standing_solver32_rfc", "standing_solver48_rfc", "standing_solver64_rfc", "ankle_plus5_rfc", "ankle_plus10_rfc", "ankle_minus5_rfc" })
                {
                    var pose = UnityEngine.Object.Instantiate(rig.standingPose);
                    if (trial == "straight_legs_rfc") foreach (int i in new[] { 10,11,12,13,14,15 }) pose.jointAngles[i] = Vector3.zero;
                    int solver = trial == "standing_solver24_rfc" ? 24 : trial == "standing_solver32_rfc" ? 32 : trial == "standing_solver48_rfc" ? 48 : trial == "standing_solver64_rfc" ? 64 : rig.definition.solverIterations;
                    int velocitySolver = trial.StartsWith("standing_solver") ? Mathf.Max(8,solver/4) : rig.definition.solverVelocityIterations;
                    foreach (var b in rig.bodies) { b.rigidbody.solverIterations = solver; b.rigidbody.solverVelocityIterations = velocitySolver; }
                    rig.ResetToPose(pose, Vector3.zero, Quaternion.identity); controller.ResetTargets(pose); rfc.ResetAssistance();
                    float ankleOffset = trial == "ankle_plus5_rfc" ? 5 : trial == "ankle_plus10_rfc" ? 10 : trial == "ankle_minus5_rfc" ? -5 : 0;
                    foreach (int i in new[] {12,15}) controller.TargetAngles[i] += Vector3.right * ankleOffset;
                    rfc.strength = trial == "standing_no_rfc" ? 0 : 1;
                    foreach (var b in rig.bodies) if (b.joint != null)
                    {
                        int i = Array.IndexOf(rig.bodies,b); var d = rig.definition.bodies[i];
                        float multiplier = trial == "standing_stiff4_rfc" ? 4 : trial == "standing_stiff40_rfc" ? 40 : 1;
                        var drive = new JointDrive { positionSpring = d.stiffness * multiplier, positionDamper = d.damping * Mathf.Sqrt(multiplier), maximumForce = d.maximumTorque * (trial == "standing_torque100_rfc" ? 100 : 1) };
                        b.joint.slerpDrive = b.joint.angularXDrive = b.joint.angularYZDrive = drive;
                    }
                    var samples = new List<object> { State(rig,controller,rfc,0) };
                    float maximumAnchorError = 0, firstNonFootContact = -1, firstLowPelvis = -1;
                    string firstContactBody = null;
                    for (int step = 1; step <= 1000; step++)
                    {
                        controller.ApplyTargets(); rfc.Apply(.01f); scene.GetPhysicsScene().Simulate(.01f);
                        maximumAnchorError = Mathf.Max(maximumAnchorError,rig.MaximumAnchorError);
                        for (int i=0; i<16; i++) if (!rig.definition.bodies[i].foot && rig.bodies[i].contact.IsGrounded && firstNonFootContact < 0)
                        { firstNonFootContact = step*.01f; firstContactBody = rig.definition.bodies[i].name; }
                        if (rig.Pelvis.position.y < .48f && firstLowPelvis < 0) firstLowPelvis = step*.01f;
                        if (new[] { 10,25,50,100,200,300,500,1000 }.Contains(step)) samples.Add(State(rig,controller,rfc,step*.01f));
                    }
                    trials.Add(new { name = trial, firstNonFootContact, firstContactBody, firstLowPelvis, maximumAnchorError, finite = rig.IsFinite(), samples });
                    UnityEngine.Object.DestroyImmediate(pose);
                }
                report["completed"] = true; return report;
            }
            finally
            {
                var path = Path.GetFullPath(Path.Combine(Application.dataPath,"../.mlagents/walk/model-audit.json"));
                Directory.CreateDirectory(Path.GetDirectoryName(path)); File.WriteAllText(path,JsonConvert.SerializeObject(report,Formatting.Indented));
                SceneManager.SetActiveScene(previous); SceneManager.UnloadSceneAsync(scene);
            }
        }
    }
}
