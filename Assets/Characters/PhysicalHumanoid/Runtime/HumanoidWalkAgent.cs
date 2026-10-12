using System;
using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

namespace Project.PhysicalHumanoid
{
    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class HumanoidWalkAgent : Agent
    {
        public const int ActionCount = 34, ObservationCount = 430;
        public const string Schema = "physical-humanoid-obstacle-walk-v2";
        public ObstacleWalkCourse course;
        public float gaitPeriod = 1.1f, rfcPenalty = 0.005f;
        public int EpisodeCount { get; private set; }
        public readonly AlternatingStepTracker steps = new AlternatingStepTracker();
        public float[] LastObservation { get; private set; }
        public Vector3[] ReferenceAngles { get; private set; } = new Vector3[16];
        readonly List<float> observations = new List<float>(ObservationCount);
        readonly float[] actions = new float[32];
        readonly float[] previousActions = new float[32];
        PhysicalHumanoidRig rig;
        JointPoseController controller;
        TorsoResidualController assistance;
        int next, samples;
        float elapsed, phase, bestProgress, lastProgressTime, progress, crossTrack, targetSpeed, goalHold, tiltIntegral,
            forceIntegral, saturatedIntegral, slipIntegral, velocityIntegral, rewardSum, progressMilestone, gaitBlend;
        Vector3 forward = Vector3.forward;
        Vector3 desiredVelocity;
        Vector2 previousRfcRequest;
        bool ending;

        public override void Initialize()
        {
            rig = GetComponent<PhysicalHumanoidRig>(); rig.InitializeRig();
            if (course != null && course.lane == 0)
                Debug.Log("[Walk Physics] schema="+Schema+"; solver="+rig.Pelvis.solverIterations+"/"+rig.Pelvis.solverVelocityIterations+"; bodies="+rig.bodies.Length);
            controller = GetComponent<JointPoseController>(); assistance = GetComponent<TorsoResidualController>();
            MaxStep = 0;
            if (Application.isBatchMode || course.lane > 0)
            {
                foreach (var renderer in GetComponentsInChildren<Renderer>()) renderer.enabled = false;
                GetComponent<PhysicsToSkeleton>().enabled = false;
            }
        }

        public override void OnEpisodeBegin()
        {
            if (rig == null) Initialize();
            course.Configure(WalkTrainingSession.Instance == null ? 1 : WalkTrainingSession.Instance.Stage);
            if (course.Stage == 0)
                controller.actionRangeByBody = new[] { 0f, 0.15f, 0.15f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0.15f, 0.18f, 0.25f, 0.15f, 0.18f, 0.25f };
            else
                controller.actionRangeByBody = new[] { 0f, 0.3f, 0.3f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0.65f, 1f, 0.8f, 0.65f, 1f, 0.8f };
            assistance.residualForce = course.Stage == 0 ? 90f : 180f;
            rig.ResetToPose(origin: course.Start, heading: Quaternion.Euler(0f, UnityEngine.Random.Range(-5f, 5f), 0f));
            assistance.ResetAssistance(); assistance.strength = WalkTrainingSession.Instance == null ? 1f : WalkTrainingSession.Instance.assistanceStrength;
            Array.Clear(actions, 0, actions.Length); Array.Clear(previousActions, 0, previousActions.Length);
            elapsed = bestProgress = lastProgressTime = progress = goalHold = tiltIntegral = forceIntegral = saturatedIntegral = slipIntegral = velocityIntegral = rewardSum = progressMilestone = gaitBlend = 0f;
            samples = 0; ending = false; next = 1; EpisodeCount++;
            previousRfcRequest = Vector2.zero;
            phase = UnityEngine.Random.value < 0.5f ? 0f : Mathf.PI;
            forward = Vector3.forward; desiredVelocity = Vector3.zero; targetSpeed = 0f;
            steps.Reset(FootPosition(0), FootPosition(1), forward); SampleGait();
        }

        public override void OnActionReceived(ActionBuffers received)
        {
            for (int i = 0; i < 32; i++) actions[i] = received.ContinuousActions[i];
            SampleGait(); controller.SetActions(actions, ReferenceAngles);
            assistance.SetRequest(received.ContinuousActions[32], received.ContinuousActions[33]);
        }
        public override void Heuristic(in ActionBuffers buffer)
        { var continuous = buffer.ContinuousActions; for (int i = 0; i < continuous.Length; i++) continuous[i] = 0f; }

        void SampleGait()
        {
            Array.Copy(rig.standingPose.jointAngles, ReferenceAngles, 16);
            gaitBlend = course.Stage == 0 ? 0f : Mathf.Clamp01((elapsed - 0.3f) / 0.5f) * Mathf.Clamp01(targetSpeed / 0.35f);
            for (int leg = 0; leg < 2; leg++)
            {
                float p = phase + leg * Mathf.PI; int thigh = leg == 0 ? 10 : 13;
                float hip = 18f * Mathf.Cos(p);
                float knee = 6f + 42f * Mathf.Max(0f, Mathf.Sin(p));
                ReferenceAngles[thigh].x = Mathf.Lerp(-3f, hip, gaitBlend);
                ReferenceAngles[thigh + 1].x = Mathf.Lerp(6f, knee, gaitBlend);
                ReferenceAngles[thigh + 2].x = Mathf.Lerp(-3f, Mathf.Clamp(-hip - knee, -35f, 35f), gaitBlend);
            }
        }

        Vector3 FootPosition(int foot) => rig.bodies[foot == 0 ? 12 : 15].rigidbody.worldCenterOfMass;
        float FootClearance(int foot, out bool walkable, out float height)
        {
            var body = rig.bodies[foot == 0 ? 12 : 15];
            bool hit = course.Sample(FootPosition(foot), out height, out walkable);
            walkable &= hit;
            return Mathf.Clamp(body.collider.bounds.min.y - height, -1f, 2f);
        }

        void FixedUpdate()
        {
            if (rig == null || !enabled || ending) return;
            float dt = Time.fixedDeltaTime; elapsed += dt;
            if (!rig.IsFinite() || controller.RejectedNonFiniteActions > 0 || assistance.InvalidRequest)
            { Finish(false, "invalid_state"); return; }
            progress = course.Progress(rig.Pelvis.position, ref next, out forward, out crossTrack);
            desiredVelocity = course.CommandVelocity(rig.Pelvis.position, next, course.Stage >= 2 ? 0.45f : 0.55f);
            targetSpeed = desiredVelocity.magnitude;
            float remaining = Vector3.ProjectOnPlane(rig.Pelvis.position - course.WorldPoint(course.route.Length - 1), Vector3.up).magnitude;
            if (course.Stage > 0 && targetSpeed > 0.05f) phase = Mathf.Repeat(phase + dt * Mathf.PI * 2f / gaitPeriod, Mathf.PI * 2f);
            SampleGait(); controller.SetActions(actions, ReferenceAngles);
            float clearanceL = FootClearance(0, out bool canLandL, out float groundL);
            float clearanceR = FootClearance(1, out bool canLandR, out float groundR);
            bool groundedL = rig.bodies[12].contact.IsGrounded && canLandL;
            bool groundedR = rig.bodies[15].contact.IsGrounded && canLandR;
            bool validStep = steps.Tick(dt, rig.Pelvis.position, forward, FootPosition(0), FootPosition(1), groundedL, groundedR, clearanceL, clearanceR);
            if (validStep) Reward(0.2f * Mathf.Clamp(steps.LastStepLength / 0.3f, 0.5f, 1.5f));
            float gain = Mathf.Max(0f, progress - bestProgress);
            if (gain > 0f && Mathf.Abs(crossTrack) < 0.6f)
            {
                if (bestProgress < 0.4f || steps.Age < 1.5f) Reward(gain);
                bestProgress = progress;
                if (bestProgress - progressMilestone >= 0.05f) { lastProgressTime = elapsed; progressMilestone = bestProgress; }
            }
            Vector3 velocity = Vector3.ProjectOnPlane(rig.Pelvis.velocity, Vector3.up);
            float velocityError = (velocity - desiredVelocity).sqrMagnitude;
            float tilt = Vector3.Angle(rig.bodies[2].rigidbody.rotation * Vector3.up, Vector3.up);
            float upright = Mathf.Exp(-Mathf.Pow(Mathf.Max(tilt - 8f, 0f) / 25f, 2f));
            float slip = 0f;
            if (groundedL) slip += Vector3.ProjectOnPlane(rig.bodies[12].rigidbody.velocity, Vector3.up).sqrMagnitude;
            if (groundedR) slip += Vector3.ProjectOnPlane(rig.bodies[15].rigidbody.velocity, Vector3.up).sqrMagnitude;
            float effort = 0f, change = 0f;
            for (int i = 0; i < 32; i++)
            { float a = controller.LastActions[i]; effort += a * a; change += Mathf.Pow(a - previousActions[i], 2f); previousActions[i] = a; }
            float referenceScore = Mathf.Exp(-controller.MeanPoseError(ReferenceAngles) / 30f);
            float forceCost = assistance.AppliedForce.sqrMagnitude / (assistance.maximumForce * assistance.maximumForce);
            Reward(dt * (0.3f * Mathf.Exp(-velocityError * 4f) + 0.2f * upright + 0.08f * referenceScore
                - 0.08f * Mathf.Min(slip, 5f) - 0.04f * crossTrack * crossTrack - 0.002f * effort / 32f - rfcPenalty * forceCost - 0.015f));
            Reward(-0.001f * change / 32f);
            Reward(-0.001f * (assistance.Request - previousRfcRequest).sqrMagnitude);
            previousRfcRequest = assistance.Request;
            tiltIntegral += tilt * dt; forceIntegral += assistance.AppliedForce.sqrMagnitude * dt;
            saturatedIntegral += assistance.Saturation * dt; slipIntegral += slip * dt; velocityIntegral += velocityError * dt; samples++;
            float supportHeight = course.transform.position.y + course.platformTop;
            if (groundedL) supportHeight = Mathf.Max(supportHeight, groundL);
            if (groundedR) supportHeight = Mathf.Max(supportHeight, groundR);
            bool nonFootGround = false;
            for (int i = 0; i < 16; i++) if (!rig.definition.bodies[i].foot && rig.bodies[i].contact.IsGrounded) nonFootGround = true;
            if (course.Outside(rig.Pelvis.position)) { Finish(false, "outside_platform"); return; }
            if (elapsed > 0.2f && (rig.Pelvis.position.y - supportHeight < 0.48f || tilt > 65f || nonFootGround))
            { Finish(false, "fall"); return; }
            if (course.Stage == 0 && elapsed >= 10f) { Finish(true, "standing_complete"); return; }
            bool gaitValid = steps.ValidSteps >= Mathf.Max(3, Mathf.FloorToInt(course.Length / 0.75f)) && steps.ValidDistance >= course.Length * 0.35f;
            if (course.Stage > 0 && next == course.route.Length - 1 && remaining < 0.35f && gaitValid && (groundedL || groundedR) && tilt < 25f) goalHold += dt;
            else goalHold = 0f;
            if (goalHold >= 0.5f) { Finish(true, "course_complete"); return; }
            if (course.Stage > 0 && elapsed > 6f && (elapsed - lastProgressTime > 4f || steps.Age > 6f)) { Finish(false, "no_valid_walk"); return; }
            if (elapsed >= (course.Stage == 0 ? 12f : course.Stage == 1 ? 20f : 45f)) Finish(false, "timeout");
        }

        void Reward(float amount) { AddReward(amount); rewardSum += amount; }
        void Finish(bool success, string reason)
        {
            if (ending) return; ending = true;
            Reward(success ? (course.Stage == 0 ? 4f : 5f) : -2f);
            var report = new WalkEpisodeResult { lane = course.lane, stage = course.Stage, episode = EpisodeCount,
                success = success, reason = reason, seconds = elapsed, progress = bestProgress, length = course.Length,
                validSteps = steps.ValidSteps, invalidLandings = steps.InvalidLandings, jumps = steps.JumpEvents,
                validStepDistance = steps.ValidDistance, reward = rewardSum, assistanceStrength = assistance.strength,
                obstacleScale = course.ObstacleScale, endingPosition = course.transform.InverseTransformPoint(rig.Pelvis.position),
                endingCrossTrack = crossTrack, pelvisClearance = rig.Pelvis.position.y - course.transform.position.y - course.platformTop,
                groundBody = FirstGroundBody(),
                meanTiltDegrees = tiltIntegral / Mathf.Max(elapsed, 0.001f), rfcForceRms = Mathf.Sqrt(forceIntegral / Mathf.Max(elapsed, 0.001f)),
                rfcSaturation = saturatedIntegral / Mathf.Max(elapsed, 0.001f), footSlip = slipIntegral / Mathf.Max(elapsed, 0.001f),
                velocityError = Mathf.Sqrt(velocityIntegral / Mathf.Max(elapsed, 0.001f)) };
            WalkTrainingSession.Instance?.Record(report); EndEpisode();
        }

        int FirstGroundBody()
        {
            for (int i = 0; i < 16; i++)
                if (!rig.definition.bodies[i].foot && rig.bodies[i].contact.IsGrounded) return i;
            return -1;
        }

        public float[] ObservationSnapshot() { FillObservations(); return observations.ToArray(); }
        public override void CollectObservations(VectorSensor sensor) { FillObservations(); sensor.AddObservation(observations); }
        void FillObservations()
        {
            if (rig == null) Initialize(); observations.Clear();
            var root = rig.Pelvis; Quaternion heading = Quaternion.Euler(0f, root.rotation.eulerAngles.y, 0f); Quaternion inverse = Quaternion.Inverse(heading);
            Add((root.position.y - course.transform.position.y - course.platformTop) / 2f);
            Add(inverse * (root.rotation * Vector3.up)); Add(inverse * (root.rotation * Vector3.forward));
            Add(inverse * root.velocity / 5f); Add(inverse * root.angularVelocity / 20f);
            foreach (var b in rig.bodies)
            { var rb = b.rigidbody; Add(inverse * (rb.position - root.position) / 2f); Add(inverse * (rb.rotation * Vector3.up)); Add(inverse * (rb.rotation * Vector3.forward)); Add(inverse * rb.velocity / 5f); Add(inverse * rb.angularVelocity / 20f); }
            Vector3 command = inverse * desiredVelocity; Add(command.x / 2f); Add(command.z / 2f);
            Vector3 direction = inverse * forward; Add(direction.x); Add(direction.z);
            Add(Mathf.Sin(phase)); Add(Mathf.Cos(phase));
            Add(rig.bodies[12].contact.IsGrounded ? 1f : 0f); Add(rig.bodies[15].contact.IsGrounded ? 1f : 0f);
            Add(rig.bodies[6].contact.HasExternalContact ? 1f : 0f); Add(rig.bodies[9].contact.HasExternalContact ? 1f : 0f);
            bool badContact = false; for (int i = 0; i < 16; i++) if (!rig.definition.bodies[i].foot && rig.bodies[i].contact.IsGrounded) badContact = true;
            Add(badContact ? 1f : 0f);
            foreach (float a in controller.LastActions) Add(a);
            for (int i = 0; i < 16; i++) for (int axis = 0; axis < 3; axis++) if (rig.definition.bodies[i].activeAxes[axis] != 0) Add(ReferenceAngles[i][axis] / 180f);
            Vector3 waypoint = course.WorldPoint(Mathf.Clamp(next, 1, course.route.Length - 1)) - root.position;
            Add(inverse * waypoint / 10f); Add(waypoint.magnitude / 15f); Add(progress / 15f); Add((course.Length - progress) / 15f);
            Add(crossTrack); Add((1.2f - Mathf.Abs(course.transform.InverseTransformPoint(root.position).x)) / 1.2f);
            Add(course.Stage / 3f); Add(elapsed / 45f); Add((elapsed - lastProgressTime) / 6f); Add(next / 6f);
            Vector3 right = Vector3.Cross(Vector3.up, forward);
            for (int z = 0; z < 5; z++) for (int x = -1; x <= 1; x++)
            { bool hit = course.Sample(root.position + forward * (z * 0.4f) + right * (x * 0.3f), out float height, out bool canStand);
                Add((height - course.transform.position.y - course.platformTop) / 0.5f); Add(hit ? 1f : 0f); Add(canStand && hit ? 1f : 0f); }
            for (int i = 0; i < 3; i++) Add(steps.Leader == i - 1 ? 1f : 0f);
            foreach (var s in steps.feet) Add(s.swinging ? 1f : 0f);
            foreach (var s in steps.feet) Add(s.landTime / 0.1f);
            foreach (var s in steps.feet) Add(s.airTime);
            foreach (var s in steps.feet) Add(s.maximumClearance / 0.3f);
            foreach (var s in steps.feet) Add(s.travel);
            foreach (var s in steps.feet) Add(s.rootTravel);
            Add(steps.BothAirTime); Add(steps.Separation); Add(Mathf.Min(steps.Age, 10f) / 10f); Add(steps.LastStepLength); Add(steps.ValidDistance / 15f);
            foreach (var s in steps.feet) { var d = inverse * s.direction; Add(d.x); Add(d.z); }
            foreach (var s in steps.feet) Add(s.supportedTime / Mathf.Max(s.airTime, 0.01f));
            Add(inverse * assistance.AppliedForce / assistance.maximumForce); Add(inverse * assistance.AppliedTorque / assistance.maximumTorque);
            Add(assistance.Request.x); Add(assistance.Request.y); Add(assistance.strength); Add(assistance.Saturation);
            float cL = FootClearance(0, out _, out float hL), cR = FootClearance(1, out _, out float hR);
            Add(cL); Add(cR); Add((hL - course.transform.position.y - course.platformTop) / 0.5f); Add((hR - course.transform.position.y - course.platformTop) / 0.5f);
            Add(targetSpeed / 2f); Add(goalHold / 0.5f); Add(steps.ValidSteps / 50f); Add(steps.ValidDistance / Mathf.Max(bestProgress, 0.1f)); Add(gaitBlend);
            if (observations.Count != ObservationCount) throw new InvalidOperationException("Walk observation schema mismatch: " + observations.Count);
        }
        void Add(float value) => observations.Add(PhysicalHumanoidRig.Finite(value) ? Mathf.Clamp(value, -10f, 10f) : 0f);
        void Add(Vector3 value) { Add(value.x); Add(value.y); Add(value.z); }
    }
}
