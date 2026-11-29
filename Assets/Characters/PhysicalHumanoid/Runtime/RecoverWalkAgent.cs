using System;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [DefaultExecutionOrder(-30)]
    [RequireComponent(typeof(PhysicalHumanoidRig), typeof(JointPoseController), typeof(TorsoResidualController))]
    public sealed class RecoverWalkAgent : Agent
    {
        public const int ActionCount = 53;
        public const int ObservationCount = 419;
        public const string Behavior = "HumanoidRecoverWalk";
        public RecoverTerrain terrain;
        public Camera viewCamera;
        [Range(.32f, .65f)] public float previewWalkSpeed = .33f;
        public bool ReadKeyboard { get; set; } = true;
        public RecoverForceLimit pelvisLimit = new RecoverForceLimit(65f, 110f);
        public RecoverForceLimit leftLimit = new RecoverForceLimit(32f, 32f);
        public RecoverForceLimit rightLimit = new RecoverForceLimit(32f, 32f);
        public bool adjustSteps = true;
        public RecoverLocomotion Locomotion { get; private set; }
        public RecoverStepPlanner Planner { get; private set; }
        public RecoverForces Forces { get; private set; }
        public float Clock { get; private set; }
        public int Impacts { get; private set; }
        public Vector3 LastImpulse { get; private set; }
        public bool Fallen { get; private set; }
        public event Action<RecoverWalkAgent> PhysicsSample;

        PhysicalHumanoidRig rig;
        JointPoseController joints;
        TorsoResidualController chest;
        readonly float[] action = new float[ActionCount];
        readonly float[] jointAction = new float[HumanoidDefinition.ActionCount];
        readonly Vector3[] reference = new Vector3[HumanoidDefinition.BodyCount];
        System.Random random;
        Vector3 intent, resumedPosition;
        float fallTime, pushClock, pushAt, nextCommand, episodeDistance, level, pushScale, rfcCost;
        int recoveriesAtPush, lastRewardedLanding;
        float positionReward, trackingShape, commandDifficulty, terrainScale;
        float swapRewardTotal, landingRewardTotal;
        RecoverCommandTrial commandTrial;
        Vector3 pushHeading;
        bool testedFallWindow, testedResumeWindow;
        bool movingAfterPush;

        public override void Initialize()
        {
            rig = GetComponent<PhysicalHumanoidRig>();
            rig.InitializeRig();
            joints = GetComponent<JointPoseController>();
            chest = GetComponent<TorsoResidualController>();
            chest.enabled = false;
            Forces = new RecoverForces(rig, chest);
            int seed = RecoverTrainingLayout.Seed;
            random = new System.Random(seed + terrain.lane * 997);
            ResetControl();
        }

        public override void OnEpisodeBegin()
        {
            if (terrain.training)
            {
                var parameters = Academy.Instance.EnvironmentParameters;
                level = parameters.GetWithDefault("recover_level", 0f);
                pushScale = Mathf.Clamp(parameters.GetWithDefault("recover_push_scale", 1f), .35f, 1.5f);
                rfcCost = Mathf.Clamp(parameters.GetWithDefault("recover_rfc_cost", .009f), 0f, .04f);
                positionReward = parameters.GetWithDefault("recover_position_reward", .03f);
                trackingShape = parameters.GetWithDefault("recover_tracking_shape", 0f);
                commandDifficulty = parameters.GetWithDefault("recover_command_difficulty", 1f);
                terrainScale = parameters.GetWithDefault("recover_terrain_scale", 1f);
                SetCourse();
            }
            ResetControl();
        }

        void ResetControl()
        {
            rig.ResetToPose(origin: terrain.transform.position + Vector3.back * 1.4f);
            Locomotion = new RecoverLocomotion { CruiseSpeed = previewWalkSpeed };
            if (terrain.training)
            {
                float suggestedSpeed = RecoverTrainingLayout.Evaluation || level >= 2f ? .55f : .43f;
                Locomotion.CruiseSpeed = Mathf.Clamp(Academy.Instance.EnvironmentParameters.GetWithDefault(
                    "recover_walk_speed", suggestedSpeed), .32f, .65f);
            }
            Planner = new RecoverStepPlanner(rig, terrain);
            if (terrain.training)
            {
                var parameters = Academy.Instance.EnvironmentParameters;
                Planner.PlannedLeadScale = parameters.GetWithDefault("recover_step_lead", 1f);
                Planner.SwingTimeScale = parameters.GetWithDefault("recover_swing_time", 1f);
                Planner.SupportTransferSeconds = parameters.GetWithDefault("recover_support_time", .14f);
            }
            commandTrial = CreateCommandTrial();
            lastRewardedLanding = 0;
            swapRewardTotal = landingRewardTotal = 0f;
            Forces.Reset();
            Array.Clear(action, 0, action.Length);
            Array.Clear(jointAction, 0, jointAction.Length);
            intent = Vector3.zero;
            Clock = fallTime = nextCommand = episodeDistance = 0f;
            pushAt = RecoverTrainingLayout.Evaluation ? Range(.85f, 1.35f) :
                level >= 2f ? Range(1.25f, 5.1f) : Range(.90f, 2.3f);
            recoveriesAtPush = 0;
            pushHeading = Vector3.zero;
            pushClock = -1f;
            Impacts = 0;
            Fallen = false;
            testedFallWindow = testedResumeWindow = false;
            LastImpulse = Vector3.zero;
        }

        void SetCourse()
        {
            if (RecoverTrainingLayout.Evaluation)
            {
                var heldOut = level >= 3f ? (RecoverTerrain.TerrainKind)(terrain.lane % 3) :
                    RecoverTerrain.TerrainKind.Flat;
                terrain.Configure(heldOut, Range(.10f, .14f),
                    heldOut == RecoverTerrain.TerrainKind.Obstacle ? Range(.19f, .24f) : Range(.40f, .49f));
                return;
            }

            RecoverTerrain.TerrainKind kind = RecoverTerrain.TerrainKind.Flat;
            if (level >= 3f && random.NextDouble() < .74)
                kind = random.Next(2) == 0 ? RecoverTerrain.TerrainKind.Obstacle : RecoverTerrain.TerrainKind.Stairs;
            float minimumRise = .075f * terrainScale;
            float maximumRise = .145f * terrainScale;
            terrain.Configure(kind, Range(minimumRise, maximumRise), kind == RecoverTerrain.TerrainKind.Obstacle ? Range(.14f, .26f) : Range(.38f, .57f));
        }

        float Range(float low, float high) => Mathf.Lerp(low, high, (float)random.NextDouble());

        void Update()
        {
            if (terrain == null || terrain.training || viewCamera == null) return;
            if (ReadKeyboard)
            {
                float x = (Input.GetKey(KeyCode.D) ? 1f : 0f) - (Input.GetKey(KeyCode.A) ? 1f : 0f);
                float z = (Input.GetKey(KeyCode.W) ? 1f : 0f) - (Input.GetKey(KeyCode.S) ? 1f : 0f);
                SetPreviewMove(new Vector2(x, z), viewCamera.transform.forward);
            }
            if (Input.GetKeyDown(KeyCode.Alpha1)) SelectTerrain(RecoverTerrain.TerrainKind.Flat);
            if (Input.GetKeyDown(KeyCode.Alpha2)) SelectTerrain(RecoverTerrain.TerrainKind.Obstacle);
            if (Input.GetKeyDown(KeyCode.Alpha3)) SelectTerrain(RecoverTerrain.TerrainKind.Stairs);
            if (Input.GetKeyDown(KeyCode.P)) Push(viewCamera.transform.right * 22f);
            if (Input.GetKeyDown(KeyCode.R)) ResetControl();
        }

        public void SetPreviewMove(Vector2 move, Vector3 forward)
        {
            intent = RecoverLocomotion.ResolveMove(move, forward);
        }

        void SelectTerrain(RecoverTerrain.TerrainKind kind)
        {
            terrain.Configure(kind, .10f, kind == RecoverTerrain.TerrainKind.Obstacle ? .20f : .48f);
            ResetControl();
        }

        void FixedUpdate()
        {
            if (Planner == null) return;
            float dt = Time.fixedDeltaTime;
            Clock += dt;
            if (terrain.training) AdvanceTrainingCommand();
            if (!rig.IsFinite())
            {
                FinishFall();
                return;
            }
            if (Fallen) return;

            Planner.Sense();
            float measured = Vector3.ProjectOnPlane(Planner.Velocity, Vector3.up).magnitude;
            Locomotion.Tick(intent, measured, Planner.SupportMask != 0, dt);
            float speed = Locomotion.Speed * (Planner.Correcting ? .62f : 1f);
            Planner.Tick(Locomotion.Heading, speed, dt, new Vector3(action[50], action[52], action[51]),
                adjustSteps && !RecoverTrainingLayout.CorrectionDisabled);
            Planner.WritePose(reference, Locomotion.Heading, speed);
            joints.SetActions(jointAction, reference);
            Forces.Apply(Planner, Locomotion.Heading, speed, dt, action, pelvisLimit, leftLimit, rightLimit);
            PhysicsSample?.Invoke(this);

            bool bodyContact = rig.bodies[0].contact.IsGrounded || rig.bodies[2].contact.IsGrounded ||
                rig.bodies[3].contact.IsGrounded;
            float localHeight = rig.Pelvis.position.y - terrain.transform.position.y;
            fallTime = bodyContact ? fallTime + dt : 0f;
            if (fallTime > .16f || localHeight < .33f)
            {
                FinishFall();
                return;
            }
            if (terrain.training) MeasureAndReward(dt);
        }

        RecoverCommandTrial CreateCommandTrial()
        {
            if (!terrain.training || level < 1f) return null;
            bool evaluation = RecoverTrainingLayout.Evaluation;
            bool useTrial = evaluation ? level == 1f : level == 1f ||
                terrain.kind == RecoverTerrain.TerrainKind.Flat && random.NextDouble() < .30;
            if (!useTrial) return null;

            bool rehearseBasics = !evaluation && level == 1f && commandDifficulty < .8f &&
                random.NextDouble() < .55;
            int choice = evaluation ? terrain.lane % 8 : random.Next(rehearseBasics ? 3 : 8);
            float changeAt = evaluation ? 1.15f + (terrain.lane % 3) * .18f : Range(.9f, 2.1f);
            float side = evaluation ? terrain.lane % 2 == 0 ? -1f : 1f : random.Next(2) == 0 ? -1f : 1f;
            return new RecoverCommandTrial((RecoverCommandTrial.Kind)choice, changeAt, side,
                evaluation ? 1f : commandDifficulty);
        }

        void AdvanceTrainingCommand()
        {
            if (commandTrial != null) intent = commandTrial.Intent(Clock);
            else if (Clock >= nextCommand)
            {
                bool steadyPushTrial = level >= 2f && (pushAt < 90f || pushClock >= 0f && Clock - pushClock < 5f);
                if (terrain.kind == RecoverTerrain.TerrainKind.Flat && !steadyPushTrial && !RecoverTrainingLayout.Evaluation)
                {
                    nextCommand = Clock + Range(1.5f, 3.8f);
                    intent = random.NextDouble() < .27 ? Vector3.zero :
                        Quaternion.Euler(0f, Range(-65f, 65f), 0f) * Vector3.forward * Range(.5f, 1f);
                }
                else
                {
                    intent = Vector3.forward;
                    nextCommand = Clock + 2f;
                }
            }

            if (level < 2f || Clock < pushAt || Planner.SupportMask == 0 || RecoverTrainingLayout.WithoutPush) return;
            bool evaluateOnTerrain = RecoverTrainingLayout.Evaluation && terrain.lane % 6 >= 3 &&
                terrain.kind != RecoverTerrain.TerrainKind.Flat;
            if (evaluateOnTerrain && terrain.transform.InverseTransformPoint(rig.Pelvis.position).z < 1.20f) return;
            if (RecoverTrainingLayout.Evaluation || random.NextDouble() < .8)
            {
                Vector3 direction = Quaternion.AngleAxis(Range(0f, 360f), Vector3.up) * Vector3.forward;
                float impulse = RecoverTrainingLayout.Evaluation ? Range(10f, 25f) :
                    pushScale * Range(6f, level >= 3f ? 36f : 23f);
                Push(direction * impulse);
            }
            pushAt = 100f;
        }

        public void Push(Vector3 impulse)
        {
            if (Fallen || !PhysicalHumanoidRig.Finite(impulse)) return;
            rig.bodies[2].rigidbody.AddForce(impulse, ForceMode.Impulse);
            LastImpulse = impulse;
            Impacts++;
            pushClock = Clock;
            resumedPosition = rig.Pelvis.position;
            movingAfterPush = intent.sqrMagnitude > .01f;
            pushHeading = intent.normalized;
            recoveriesAtPush = Planner.RecoveryLandings;
            testedFallWindow = testedResumeWindow = false;
        }

        void FinishFall()
        {
            if (Fallen) return;
            Fallen = true;
            PhysicsSample?.Invoke(this);
            if (!terrain.training) return;
            ReportPush(true);
            RecordEpisode(true);
            AddReward(-1f);
            EndEpisode();
        }

        void ReportPush(bool failed)
        {
            if (pushClock < 0f) return;
            var stats = Academy.Instance.StatsRecorder;
            string prefix = "Recover/" + terrain.kind + "/";
            float since = Clock - pushClock;
            if (!testedFallWindow && (failed || since >= 3f))
            {
                stats.Add(prefix + "NoFall3s", failed ? 0f : 1f);
                if (!failed && level >= 2f) AddReward(.04f);
                testedFallWindow = true;
            }
            if (!testedResumeWindow && (failed || since >= 5f))
            {
                float forward = Vector3.Dot(rig.Pelvis.position - resumedPosition, pushHeading);
                if (movingAfterPush)
                {
                    bool resumed = !failed && forward >= .55f;
                    stats.Add(prefix + "Resume5s", resumed ? 1f : 0f);
                    if (resumed && level >= 2f) AddReward(.03f);
                }
                stats.Add(prefix + "ProtectiveAfterPush", Planner.RecoveryLandings - recoveriesAtPush);
                testedResumeWindow = true;
            }
        }

        void MeasureAndReward(float dt)
        {
            Vector3 planarVelocity = Vector3.ProjectOnPlane(Planner.Velocity, Vector3.up);
            float velocityError = (planarVelocity - Locomotion.Heading * Locomotion.Speed).sqrMagnitude;
            float pace = Mathf.Max(.22f, Locomotion.Speed);
            float trackingGain = Mathf.Lerp(5f, 2f / (pace * pace), trackingShape);
            float reward = .40f * Mathf.Exp(-trackingGain * velocityError) +
                .10f * Mathf.Clamp01(Vector3.Dot(rig.Pelvis.transform.up, Vector3.up));
            if (commandTrial != null && Clock >= commandTrial.TargetStartsAt)
            {
                if (intent.sqrMagnitude > .01f)
                    reward += .08f * Mathf.Clamp01(Vector3.Dot(rig.Pelvis.transform.forward, Locomotion.Heading));
                else
                    reward += .08f * Mathf.Exp(-25f * planarVelocity.sqrMagnitude);
                if (commandTrial.Observe(Clock, dt, intent, rig.Pelvis.position,
                    rig.Pelvis.transform.forward, planarVelocity, Planner.SupportMask != 0))
                    AddReward(.04f);
            }
            for (int side = 0; side < 2; side++)
            {
                if (!Planner.Supported(side)) continue;
                var foot = rig.bodies[RecoverStepPlanner.FootIndex(side)].rigidbody;
                reward -= .13f * Mathf.Clamp01(Vector3.ProjectOnPlane(foot.velocity, Vector3.up).magnitude);
            }
            reward -= rfcCost * (Forces.Torque[0].magnitude / Mathf.Max(1f, chest.maximumTorque) +
                Usage(1, pelvisLimit) + Usage(2, leftLimit) + Usage(3, rightLimit));
            AddReward(reward * dt);
            if (Planner.Landings != lastRewardedLanding)
            {
                lastRewardedLanding = Planner.Landings;
                float swapReward = positionReward * Planner.LastSwapQuality;
                float landingReward = level >= 1f && (Planner.LastLandingWasRecovery || Planner.LastSwapQuality == 0f)
                    ? .02f * Mathf.Clamp01(1f - Planner.LastLandingError / .18f) : 0f;
                swapRewardTotal += swapReward;
                landingRewardTotal += landingReward;
                AddReward(swapReward + landingReward);
            }
            ReportPush(false);

            float progress = terrain.transform.InverseTransformPoint(rig.Pelvis.position).z;
            if (terrain.kind != RecoverTerrain.TerrainKind.Flat && progress > episodeDistance)
            {
                AddReward(.075f * Mathf.Min(progress - episodeDistance, .1f));
                episodeDistance = progress;
            }
            if (Clock < 15f && progress < 6f) return;
            // Keep the full post-impact evaluation window on short successful traversals.
            if (pushClock >= 0f && Clock - pushClock < 5f && Clock < 15f) return;
            RecordEpisode(false);
            EndEpisode();
        }

        void RecordEpisode(bool fell)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("Recover/Fall", fell ? 1f : 0f);
            string prefix = "Recover/" + terrain.kind + "/";
            stats.Add(prefix + "Duration", Clock);
            stats.Add(prefix + "Steps", Planner.Landings);
            stats.Add(prefix + "PositionSwaps", Planner.PositionSwaps);
            stats.Add(prefix + "LongestSwapChain", Planner.LongestChain);
            stats.Add(prefix + "WalkingLandings", Planner.WalkingLandings);
            stats.Add(prefix + "ShortTargets", Planner.ShortTargets);
            stats.Add(prefix + "MissedTargets", Planner.MissedTargets);
            stats.Add(prefix + "LandingTimeouts", Planner.LandingTimeouts);
            stats.Add(prefix + "PlacementErrorSum", Planner.PlanningErrorTotal);
            stats.Add(prefix + "PositionReward", swapRewardTotal);
            stats.Add(prefix + "LandingReward", landingRewardTotal);
            if (commandTrial != null)
            {
                float complete = commandTrial.Completed && !fell ? 1f : 0f;
                stats.Add("Recover/Commands/Complete", complete);
                stats.Add("Recover/Commands/" + commandTrial.Scenario, complete);
                if (complete > 0f) stats.Add("Recover/Commands/Seconds", commandTrial.CompletionTime);
            }
            stats.Add(prefix + "ProtectiveSteps", Planner.RecoveryLandings);
            stats.Add(prefix + "Impacts", Impacts);
            float forward = terrain.transform.InverseTransformPoint(rig.Pelvis.position).z;
            stats.Add(prefix + "Distance", Mathf.Max(0f, forward + 1.4f));
            float finish = terrain.kind == RecoverTerrain.TerrainKind.Stairs
                ? terrain.steps[terrain.steps.Length - 1].localPosition.z : 2.25f;
            stats.Add(prefix + "Traversed", !fell && forward >= finish ? 1f : 0f);
            stats.Add(prefix + "Fell", fell ? 1f : 0f);
        }

        float Usage(int slot, RecoverForceLimit limit) =>
            Forces.Force[slot].magnitude / Mathf.Max(limit.force, 1f) +
            Forces.Torque[slot].magnitude / Mathf.Max(limit.torque, 1f);

        public override void OnActionReceived(ActionBuffers received)
        {
            for (int i = 0; i < ActionCount; i++)
            {
                float value = received.ContinuousActions[i];
                action[i] = PhysicalHumanoidRig.Finite(value) ? Mathf.Clamp(value, -1f, 1f) : 0f;
            }
            Array.Copy(action, jointAction, jointAction.Length);
        }

        public override void Heuristic(in ActionBuffers buffers)
        {
            var continuous = buffers.ContinuousActions;
            for (int i = 0; i < continuous.Length; i++) continuous[i] = 0f;
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            var root = rig.Pelvis;
            Quaternion frame = Quaternion.Inverse(Quaternion.LookRotation(Locomotion.Heading));
            foreach (var body in rig.bodies)
            {
                var rb = body.rigidbody;
                sensor.AddObservation(frame * (rb.position - root.position));
                sensor.AddObservation(frame * (rb.rotation * Vector3.up));
                sensor.AddObservation(frame * (rb.rotation * Vector3.forward));
                sensor.AddObservation(frame * rb.velocity * .25f);
                sensor.AddObservation(frame * rb.angularVelocity * .05f);
            }
            sensor.AddObservation(frame * intent);
            sensor.AddObservation(Locomotion.Speed);
            sensor.AddObservation(Locomotion.State == RecoverLocomotion.Mode.Walk);
            sensor.AddObservation(frame * (Planner.Center - root.position));
            sensor.AddObservation(frame * Planner.Velocity * .25f);
            sensor.AddObservation(frame * (Planner.Predicted - root.position));
            sensor.AddObservation(Planner.Supported(0));
            sensor.AddObservation(Planner.Supported(1));
            for (int foot = -1; foot < 2; foot++) sensor.AddObservation(Planner.SwingFoot == foot);
            sensor.AddObservation(Planner.Remaining);
            sensor.AddObservation(Planner.Phase);
            sensor.AddObservation(Planner.Margin);
            sensor.AddObservation(Planner.Correcting);
            bool hasStep = Planner.SwingFoot >= 0;
            sensor.AddObservation(hasStep ? frame * (Planner.Nominal - root.position) : Vector3.zero);
            sensor.AddObservation(hasStep ? frame * (Planner.Selected - root.position) : Vector3.zero);
            sensor.AddObservation(hasStep ? frame * (Planner.Target - root.position) : Vector3.zero);
            foreach (float value in action) sensor.AddObservation(value);
            for (int i = 0; i < Forces.Force.Length; i++)
            {
                sensor.AddObservation(frame * Forces.Force[i] / 160f);
                sensor.AddObservation(frame * Forces.Torque[i] / 160f);
            }
            Vector3 right = Vector3.Cross(Vector3.up, Locomotion.Heading);
            for (int z = -1; z <= 5; z++)
            for (int x = -2; x <= 2; x++)
            {
                Vector3 point = root.position + .24f * (right * x + Locomotion.Heading * z);
                point.y -= .75f;
                bool hit = terrain.Sample(point, out var surface);
                sensor.AddObservation(hit ? surface.y - point.y : 0f);
                sensor.AddObservation(hit);
            }
        }
    }
}
