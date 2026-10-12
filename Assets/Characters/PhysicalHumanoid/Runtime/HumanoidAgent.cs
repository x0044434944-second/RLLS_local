using System;
using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

namespace Project.PhysicalHumanoid
{
    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class HumanoidAgent : Agent
    {
        public Vector2 desiredLocalVelocity;
        public Vector3 desiredWorldHeading = Vector3.forward;
        public Transform attackTarget;
        [Range(0, 2)] public int taskMode;
        public bool attackRequested;
        public float episodeSeconds = 12f;
        public bool randomizeHeading = true;
        public int EpisodeCount { get; private set; }
        public int ActionCount { get; private set; }
        public int LastObservationCount { get; private set; }
        public float LongestEpisodeSeconds { get; private set; }
        public float EpisodeElapsed => elapsed;
        readonly List<float> observations = new List<float>(HumanoidDefinition.ObservationCount);
        readonly float[] actions = new float[HumanoidDefinition.ActionCount];
        readonly float[] previousActions = new float[HumanoidDefinition.ActionCount];
        PhysicalHumanoidRig rig;
        JointPoseController controller;
        ReferencePoseSampler reference;
        float elapsed;

        public override void Initialize()
        {
            rig = GetComponent<PhysicalHumanoidRig>();
            rig.InitializeRig();
            controller = GetComponent<JointPoseController>();
            reference = GetComponent<ReferencePoseSampler>();
            MaxStep = 0; // Episode duration is measured in physical seconds.
        }

        public override void OnEpisodeBegin()
        {
            if (rig == null) Initialize();
            float yaw = transform.eulerAngles.y + (randomizeHeading ? UnityEngine.Random.Range(-180f, 180f) : 0f);
            rig.ResetToPose(heading: Quaternion.Euler(0f, yaw, 0f));
            elapsed = 0f;
            Array.Clear(actions, 0, actions.Length);
            Array.Clear(previousActions, 0, previousActions.Length);
            EpisodeCount++;
        }

        public override void OnActionReceived(ActionBuffers received)
        {
            for (int i = 0; i < actions.Length; i++) actions[i] = received.ContinuousActions[i];
            reference.SampleReference(elapsed);
            controller.SetActions(actions, reference.TargetAngles);
            ActionCount++;
        }

        public override void Heuristic(in ActionBuffers output)
        {
            var continuous = output.ContinuousActions;
            for (int i = 0; i < continuous.Length; i++) continuous[i] = 0f;
        }

        void FixedUpdate()
        {
            if (rig == null || !enabled) return;
            float dt = Time.fixedDeltaTime;
            elapsed += dt;
            if (!rig.IsFinite() || controller.RejectedNonFiniteActions > 0)
            {
                AddReward(-1f);
                EndEpisode();
                return;
            }
            Vector3 up = rig.Pelvis.rotation * Vector3.up;
            float height = rig.Pelvis.position.y - rig.groundPoint.y;
            float poseScore = Mathf.Exp(-controller.MeanPoseError(reference.TargetAngles) / 25f);
            Quaternion actorHeading = Quaternion.Euler(0f, transform.eulerAngles.y, 0f);
            Vector3 wantedVelocity = actorHeading * new Vector3(desiredLocalVelocity.x, 0f, desiredLocalVelocity.y);
            Vector3 horizontalVelocity = Vector3.ProjectOnPlane(rig.Pelvis.velocity, Vector3.up);
            float speedScore = Mathf.Exp(-(horizontalVelocity - wantedVelocity).sqrMagnitude);
            float upright = Mathf.Clamp01(Vector3.Dot(up, Vector3.up));
            float slip = 0f;
            foreach (int foot in new[] { 12, 15 })
                if (rig.bodies[foot].contact.IsGrounded) slip += Vector3.ProjectOnPlane(rig.bodies[foot].rigidbody.velocity, Vector3.up).sqrMagnitude;
            float change = 0f;
            float effort = 0f;
            for (int i = 0; i < actions.Length; i++)
            {
                float current = controller.LastActions[i];
                change += (current - previousActions[i]) * (current - previousActions[i]);
                effort += current * current;
                previousActions[i] = current;
            }
            AddReward(dt * (0.4f * upright + 0.3f * poseScore + 0.3f * speedScore - 0.025f * slip - 0.002f * effort));
            AddReward(-0.002f * change / actions.Length);
            bool nonFootGround = false;
            for (int i = 0; i < rig.bodies.Length; i++) if (!rig.definition.bodies[i].foot && rig.bodies[i].contact.IsGrounded) nonFootGround = true;
            if (height < 0.52f || upright < 0.45f || nonFootGround)
            {
                AddReward(-1f);
                LongestEpisodeSeconds = Mathf.Max(LongestEpisodeSeconds, elapsed);
                EndEpisode();
            }
            else if (elapsed >= episodeSeconds)
            {
                LongestEpisodeSeconds = Mathf.Max(LongestEpisodeSeconds, elapsed);
                EndEpisode();
            }
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            FillObservations();
            sensor.AddObservation(observations);
        }

        public float[] ObservationSnapshot() { FillObservations(); return observations.ToArray(); }

        void FillObservations()
        {
            if (rig == null) Initialize();
            observations.Clear();
            var root = rig.Pelvis;
            Quaternion heading = Quaternion.Euler(0f, root.rotation.eulerAngles.y, 0f);
            Quaternion inverse = Quaternion.Inverse(heading);
            Add((root.position.y - rig.groundPoint.y) / 2f);
            Add(inverse * (root.rotation * Vector3.up));
            Add(inverse * (root.rotation * Vector3.forward));
            Add(inverse * root.velocity / 5f);
            Add(inverse * root.angularVelocity / 20f);
            foreach (var b in rig.bodies)
            {
                var rb = b.rigidbody;
                Add(inverse * (rb.position - root.position) / 2f);
                Add(inverse * (rb.rotation * Vector3.up));
                Add(inverse * (rb.rotation * Vector3.forward));
                Add(inverse * rb.velocity / 5f);
                Add(inverse * rb.angularVelocity / 20f);
            }
            Vector3 command = inverse * (Quaternion.Euler(0f, transform.eulerAngles.y, 0f) * new Vector3(desiredLocalVelocity.x, 0f, desiredLocalVelocity.y));
            Add(command.x / 5f); Add(command.z / 5f);
            Vector3 desiredHeading = inverse * desiredWorldHeading.normalized;
            Add(desiredHeading.x); Add(desiredHeading.z);
            Add(Mathf.Sin(reference.Phase * Mathf.PI * 2f)); Add(Mathf.Cos(reference.Phase * Mathf.PI * 2f));
            for (int i = 0; i < 3; i++) Add(taskMode == i ? 1f : 0f);
            Add(attackTarget == null ? Vector3.zero : inverse * (attackTarget.position - root.position) / 5f);
            Add(attackRequested ? 1f : 0f);
            Add(rig.bodies[12].contact.IsGrounded ? 1f : 0f); Add(rig.bodies[15].contact.IsGrounded ? 1f : 0f);
            Add(rig.bodies[6].contact.HasExternalContact ? 1f : 0f); Add(rig.bodies[9].contact.HasExternalContact ? 1f : 0f);
            bool nonFootGround = false;
            for (int i = 0; i < rig.bodies.Length; i++) if (!rig.definition.bodies[i].foot && rig.bodies[i].contact.IsGrounded) nonFootGround = true;
            Add(nonFootGround ? 1f : 0f);
            foreach (float value in controller.LastActions) Add(value);
            for (int i = 0; i < rig.bodies.Length; i++)
                for (int axis = 0; axis < 3; axis++)
                    if (rig.definition.bodies[i].activeAxes[axis] != 0) Add(reference.TargetAngles[i][axis] / 180f);
            LastObservationCount = observations.Count;
            if (LastObservationCount != HumanoidDefinition.ObservationCount) throw new InvalidOperationException("Observation schema mismatch: " + LastObservationCount);
        }

        void Add(float value) => observations.Add(PhysicalHumanoidRig.Finite(value) ? Mathf.Clamp(value, -10f, 10f) : 0f);
        void Add(Vector3 value) { Add(value.x); Add(value.y); Add(value.z); }
    }
}
