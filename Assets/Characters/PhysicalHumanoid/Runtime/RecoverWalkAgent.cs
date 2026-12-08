using System;
using Unity.Barracuda;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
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
        public const string JointBehavior = "HumanoidRecoverJoint";
        public const int JointActionCount = ActionCount + RecoverPlanningAgent.ReferenceActions;
        public const int JointObservationCount = ObservationCount + RecoverPlanningAgent.ObservationCount + 3;
        internal bool UsesJointPolicy { get; set; }
        RecoverPlanningControl planning;
        public RecoverTerrain terrain;
        public Camera viewCamera;
        public NNModel longStridePreviewModel;
        public string jointPreviewResource;
        public bool LongStridePreview { get; private set; }
        public bool CanComparePreviewModels => defaultPreviewModel != null && longStridePreviewModel != null;
        public bool HasJointPreview => jointPreviewModel != null;
        public string ActivePreviewModelName => PreviewModel != null ? PreviewModel.name : "No model bound";
        public float ActualCounterLean => Mathf.Asin(Mathf.Clamp(-Vector3.Dot(Balance.FallDirection,
            rig.bodies[2].rigidbody.rotation * Vector3.up), -1f, 1f)) * Mathf.Rad2Deg;
        public string ActivePreviewVersion
        {
            get
            {
                var model = PreviewModel;
                if (model == null) return "No model bound";
                if (model == jointPreviewModel) return "Joint PPO / " +
                    jointPreviewResource.Substring(jointPreviewResource.LastIndexOf('_') + 1) + " steps";
                if (model == longStridePreviewModel) return "Long stride / 450k";
                if (model == defaultPreviewModel) return "Default controller / 50k";
                return "Custom preview model";
            }
        }
        [Range(.32f, .65f)] public float previewWalkSpeed = .33f;
        public bool ReadKeyboard { get; set; } = true;
        public RecoverForceLimit pelvisLimit = new RecoverForceLimit(65f, 110f);
        public RecoverForceLimit leftLimit = new RecoverForceLimit(32f, 32f);
        public RecoverForceLimit rightLimit = new RecoverForceLimit(32f, 32f);
        public bool adjustSteps = true;
        [Range(0f, .15f)] public float turnStepWidth = .07f;
        [Range(0f, 1f)] public float predictiveFootPlacement;
        [Range(.20f, 1.50f)] public float maximumLandingRadius = 1.50f;
        [Range(0f, .70f)] public float targetSwingTravel;
        [Range(0f, 1f)] public float counterLean;
        [Range(0f, 1f)] public float terrainLift;
        [Range(0f, 1f)] public float activeUpperBody;
        [Range(0f, 1f)] public float rfcBoost;
        public RecoverLocomotion Locomotion { get; private set; }
        public RecoverStepPlanner Planner { get; private set; }
        public RecoverForces Forces { get; private set; }
        public RecoverBodyBalance Balance { get; private set; }
        public float Clock { get; private set; }
        public int Impacts { get; private set; }
        public Vector3 LastImpulse { get; private set; }
        public bool Fallen { get; private set; }
        public event Action<RecoverWalkAgent> PhysicsSample;
        internal RecoverPlanningAgent PlanningAgent { get; set; }
        internal Vector3 CommandIntent => intent;

        PhysicalHumanoidRig rig;
        JointPoseController joints;
        TorsoResidualController chest;
        BehaviorParameters previewBehavior;
        NNModel defaultPreviewModel, jointPreviewModel;
        static readonly string[] PreviewOptions = { "Default", "Long stride", "Joint PPO" };
        NNModel PreviewModel => previewBehavior != null ? previewBehavior.Model : null;
        GUIStyle hudHeading, hudAsset, hudNote;
        readonly float[] action = new float[ActionCount];
        readonly float[] jointAction = new float[HumanoidDefinition.ActionCount];
        readonly Vector3[] reference = new Vector3[HumanoidDefinition.BodyCount];
        System.Random random;
        Vector3 intent, resumedPosition;
        float fallTime, pushClock, pushAt, nextCommand, episodeDistance, level, pushScale, rfcCost;
        int recoveriesAtPush, lastRewardedLanding;
        float positionReward, trackingShape, commandDifficulty, terrainScale;
        float swapRewardTotal, landingRewardTotal;
        float armSwingWeight, torsoSwayWeight, reversePractice, reverseCompletionBonus;
        float torsoUprightWeight, rescueCost, evaluationPushMin, evaluationPushMax;
        float maxRescue, maxCounterLean, maxPelvisForce, maxChestTorque;
        float filteredRecoverySpeed;
        bool pushDuringIdle;
        float chestTiltSquared, chestSwaySquared, pelvisSwaySquared, relativeSwaySquared;
        float armSwingTotal;
        int torsoSamples, armSwingSamples;
        float swingErrorTotal, swingRelativeRollSquared, angularMomentumTotal, stanceSlipTotal, limitedSamples, balanceCost;
        int swingSamples, balanceSamples;
        int highestTread;
        float episodeLimit = 15f, evaluationPushScale = 1f, terrainApproachAdvance;
        bool clearedObstacle;
        float swingTravelReward;
        float landingFollowThrough, lastLandingTime, planningPushProbability;
        int counterSamples, actualCounterSamples, counterMotionSamples;
        RecoverCommandTrial commandTrial;
        Vector3 pushHeading;
        bool testedFallWindow, testedResumeWindow;
        bool survivedPush, resumedAfterPush;
        bool movingAfterPush;
        bool fixedEvaluation, reverseOnlyEvaluation, reportedFixedEpisode;

        public override void Initialize()
        {
            rig = GetComponent<PhysicalHumanoidRig>();
            rig.InitializeRig();
            joints = GetComponent<JointPoseController>();
            chest = GetComponent<TorsoResidualController>();
            chest.enabled = false;
            Forces = new RecoverForces(rig, chest);
            planning = UsesJointPolicy ? new RecoverPlanningControl(this, RequestDecision) : PlanningAgent?.Control;
            if (!terrain.training && previewBehavior == null)
            {
                previewBehavior = GetComponent<BehaviorParameters>();
                defaultPreviewModel = previewBehavior.Model;
                if (!string.IsNullOrEmpty(jointPreviewResource))
                    jointPreviewModel = Resources.Load<NNModel>(jointPreviewResource);
            }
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
                armSwingWeight = parameters.GetWithDefault("recover_arm_swing_reward", .025f);
                torsoSwayWeight = parameters.GetWithDefault("recover_torso_sway_cost", .03f);
                torsoUprightWeight = parameters.GetWithDefault("recover_torso_upright_reward", .075f);
                rescueCost = parameters.GetWithDefault("recover_emergency_rfc_cost", .004f);
                reversePractice = parameters.GetWithDefault("recover_reverse_practice", 0f);
                reverseCompletionBonus = parameters.GetWithDefault("recover_reverse_completion_bonus", 0f);
                balanceCost = Mathf.Max(0f, parameters.GetWithDefault("recover_active_balance_cost", 0f));
                episodeLimit = Mathf.Clamp(parameters.GetWithDefault("recover_episode_seconds", 15f), 15f, 35f);
                evaluationPushScale = Mathf.Clamp(parameters.GetWithDefault("recover_eval_push_scale", 1f), .5f, 2f);
                evaluationPushMin = parameters.GetWithDefault("recover_eval_push_min", 10f);
                evaluationPushMax = parameters.GetWithDefault("recover_eval_push_max", 25f);
                pushDuringIdle = parameters.GetWithDefault("recover_eval_idle_push", 0f) > .5f;
                terrainApproachAdvance = Mathf.Clamp(parameters.GetWithDefault("recover_terrain_approach", 0f), 0f, .95f);
                swingTravelReward = Mathf.Clamp01(parameters.GetWithDefault("recover_swing_travel_reward", 0f));
                landingFollowThrough = Mathf.Clamp01(parameters.GetWithDefault("recover_landing_follow_through", 0f));
                planningPushProbability = parameters.GetWithDefault("recover_planning_push_probability", -1f);
                fixedEvaluation = RecoverTrainingLayout.Evaluation &&
                    parameters.GetWithDefault("recover_eval_one_episode", 0f) > .5f;
                reverseOnlyEvaluation = fixedEvaluation && parameters.GetWithDefault("recover_eval_reverse_only", 0f) > .5f;
                SetCourse();
            }
            ResetControl();
        }

        void ResetControl()
        {
            float advance = terrain.training && !RecoverTrainingLayout.Evaluation && terrain.kind != RecoverTerrain.TerrainKind.Flat
                ? terrainApproachAdvance : 0f;
            rig.ResetToPose(origin: terrain.transform.position + Vector3.back * (1.4f - advance));
            Locomotion = new RecoverLocomotion { CruiseSpeed = previewWalkSpeed };
            if (terrain.training)
            {
                float suggestedSpeed = RecoverTrainingLayout.Evaluation || level >= 2f ? .55f : .43f;
                var parameters = Academy.Instance.EnvironmentParameters;
                var alternateSpeeds = planning != null && !RecoverTrainingLayout.Evaluation &&
                    parameters.GetWithDefault("recover_planning_mixed_speeds", 1f) > .5f;
                Locomotion.CruiseSpeed = alternateSpeeds ? (Range(0f, 1f) < .5f ? .33f : .55f) :
                    Mathf.Clamp(parameters.GetWithDefault("recover_walk_speed", suggestedSpeed), .32f, .65f);
            }
            bool advancedPreview = LongStridePreview || UsesJointPolicy && !terrain.training;
            Planner = new RecoverStepPlanner(rig, terrain)
            {
                TurnWidth = turnStepWidth,
                PredictiveStrength = advancedPreview ? .73f : predictiveFootPlacement,
                MaximumLandingRadius = advancedPreview ? 1.50f : maximumLandingRadius,
                TargetSwingTravel = advancedPreview ? .46f : targetSwingTravel,
                TerrainLift = advancedPreview ? .80f : terrainLift,
                PlanningAgent = planning,
                JointRecovery = UsesJointPolicy
            };
            Balance = new RecoverBodyBalance(rig)
            {
                Strength = advancedPreview ? .40f : activeUpperBody,
                CounterLean = advancedPreview ? 1f : counterLean
            };
            Forces.Boost = rfcBoost;
            if (terrain.training)
            {
                var parameters = Academy.Instance.EnvironmentParameters;
                Planner.PlannedLeadScale = parameters.GetWithDefault("recover_step_lead", 1f);
                Planner.SwingTimeScale = parameters.GetWithDefault("recover_swing_time", 1f);
                Planner.SupportTransferSeconds = parameters.GetWithDefault("recover_support_time", .14f);
                Planner.TurnWidth = parameters.GetWithDefault("recover_turn_width", turnStepWidth);
                Planner.PredictiveStrength = Mathf.Clamp01(parameters.GetWithDefault("recover_predictive_steps", predictiveFootPlacement));
                Planner.MaximumLandingRadius = Mathf.Clamp(parameters.GetWithDefault("recover_landing_radius", maximumLandingRadius), .20f, 1.50f);
                Planner.TargetSwingTravel = Mathf.Clamp(parameters.GetWithDefault("recover_target_swing_travel", targetSwingTravel), 0f, .70f);
                Planner.TerrainLift = Mathf.Clamp01(parameters.GetWithDefault("recover_terrain_lift", terrainLift));
                Balance.Strength = Mathf.Clamp01(parameters.GetWithDefault("recover_active_upper_body", activeUpperBody));
                Balance.CounterLean = Mathf.Clamp01(parameters.GetWithDefault("recover_counter_lean", counterLean));
                Forces.Boost = Mathf.Clamp01(parameters.GetWithDefault("recover_rfc_boost", rfcBoost));
            }
            commandTrial = CreateCommandTrial();
            lastRewardedLanding = 0;
            swapRewardTotal = landingRewardTotal = 0f;
            chestTiltSquared = chestSwaySquared = pelvisSwaySquared = relativeSwaySquared = armSwingTotal = 0f;
            torsoSamples = armSwingSamples = 0;
            swingErrorTotal = swingRelativeRollSquared = angularMomentumTotal = stanceSlipTotal = limitedSamples = 0f;
            swingSamples = balanceSamples = 0;
            counterSamples = actualCounterSamples = counterMotionSamples = 0;
            maxRescue = maxCounterLean = maxPelvisForce = maxChestTorque = 0f;
            filteredRecoverySpeed = 0f;
            highestTread = 0;
            clearedObstacle = false;
            Forces.Reset();
            Array.Clear(action, 0, action.Length);
            Array.Clear(jointAction, 0, jointAction.Length);
            intent = Vector3.zero;
            Clock = fallTime = nextCommand = episodeDistance = 0f;
            pushAt = RecoverTrainingLayout.Evaluation ? Range(.85f, 1.35f) :
                level >= 2f ? Range(1.25f, 5.1f) : Range(.90f, 2.3f);
            if (planning != null && !RecoverTrainingLayout.Evaluation && planningPushProbability >= 0f)
                pushAt = Range(0f, 1f) < planningPushProbability ?
                    Range(UsesJointPolicy ? 1.1f : 3.4f, 8f) : float.PositiveInfinity;
            lastLandingTime = -1f;
            recoveriesAtPush = 0;
            pushHeading = Vector3.zero;
            pushClock = -1f;
            Impacts = 0;
            Fallen = false;
            testedFallWindow = testedResumeWindow = false;
            survivedPush = resumedAfterPush = false;
            LastImpulse = Vector3.zero;
            planning?.ResetPlanning();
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
            if (level >= 3f && random.NextDouble() < (UsesJointPolicy || PlanningAgent == null ? .74 : .50))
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
                if (Input.GetKeyDown(KeyCode.F8) && CanComparePreviewModels)
                    SelectPreviewModel((PreviewModelIndex + 1) % (HasJointPreview ? 3 : 2));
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

        public int PreviewModelIndex => UsesJointPolicy ? 2 : LongStridePreview ? 1 : 0;
        public bool ToggleLongStridePreview() => CanComparePreviewModels && SelectPreviewModel(LongStridePreview ? 0 : 1);

        public bool SelectPreviewModel(int index)
        {
            if (previewBehavior == null || index < 0 || index >= PreviewOptions.Length) return false;
            NNModel model = index == 2 ? jointPreviewModel : index == 1 ? longStridePreviewModel : defaultPreviewModel;
            if (model == null) return false;
            if (index == PreviewModelIndex) return true;
            bool useJoint = index == 2;
            LongStridePreview = index == 1;
            if (useJoint != UsesJointPolicy)
            {
                // Agent rebuilds its actuators and vector sensor on re-enable.
                enabled = false;
                ConfigurePolicy(useJoint, model, BehaviorType.InferenceOnly);
                enabled = true;
            }
            else
            {
                SetModel(Behavior, model, InferenceDevice.CPU);
                ResetControl();
            }
            RequestDecision();
            return true;
        }

        internal void ConfigurePolicy(bool useJoint, NNModel model, BehaviorType type)
        {
            UsesJointPolicy = useJoint;
            var behavior = GetComponent<BehaviorParameters>();
            behavior.BehaviorName = useJoint ? JointBehavior : Behavior;
            behavior.BrainParameters.VectorObservationSize = useJoint ? JointObservationCount : ObservationCount;
            behavior.BrainParameters.ActionSpec = useJoint
                ? new ActionSpec(JointActionCount, new[] { RecoverStepPlanner.LandingChoices })
                : ActionSpec.MakeContinuous(ActionCount);
            behavior.Model = model;
            behavior.BehaviorType = type;
            behavior.InferenceDevice = InferenceDevice.CPU;
            GetComponent<DecisionRequester>().TakeActionsBetweenDecisions = !useJoint;
        }

        void OnGUI()
        {
            if (previewBehavior == null || viewCamera == null) return;
            if (hudHeading == null)
            {
                hudHeading = new GUIStyle(GUI.skin.label) { fontSize = 16, fontStyle = FontStyle.Bold };
                hudAsset = new GUIStyle(GUI.skin.label) { wordWrap = true };
                hudNote = new GUIStyle(hudAsset);
                hudNote.normal.textColor = new Color(.82f, .87f, .90f);
            }

            float width = Mathf.Min(384f, Screen.width - 32f);
            if (width <= 0f) return;
            var model = PreviewModel;
            GUILayout.BeginArea(new Rect(16f, 16f, width, Mathf.Max(0f, Screen.height - 32f)));
            GUILayout.BeginVertical(GUI.skin.box);
            GUILayout.Label(ActivePreviewVersion, hudHeading);
            if (model != null) GUILayout.Label(ActivePreviewModelName + ".onnx", hudAsset);
            if (model != null && model == longStridePreviewModel)
                GUILayout.Label("Longer steps, higher terrain clearance and stronger trunk counter-lean. Experimental U-turns.", hudNote);
            else if (model != null && model == defaultPreviewModel)
                GUILayout.Label("Default WASD controller with shorter steps and active trunk balance.", hudNote);
            else if (UsesJointPolicy)
                GUILayout.Label("Jointly trained foot placement, trunk balance and stronger recovery forces.", hudNote);
            int selection = PreviewModelIndex;
            if (HasJointPreview)
                selection = GUILayout.Toolbar(selection, PreviewOptions);
            if (CanComparePreviewModels) GUILayout.Label("F8  Switch model and reset walker", hudNote);
            if (UsesJointPolicy)
            {
                GUILayout.Label($"Recover {Planner.Risk:P0}   RFC {Forces.Rescue:P0}   Counter-lean {ActualCounterLean:F1}°", hudNote);
                GUILayout.Label($"Chest {Forces.Torque[0].magnitude:F0} N·m   Pelvis {Forces.Force[1].magnitude:F0} N", hudNote);
            }
            GUILayout.EndVertical();
            GUILayout.EndArea();
            if (selection != PreviewModelIndex) SelectPreviewModel(selection);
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
            bool allowCorrection = adjustSteps && !RecoverTrainingLayout.CorrectionDisabled;
            Locomotion.Tick(intent, measured, Planner.SupportMask != 0, dt, rig.Pelvis.rotation * Vector3.forward,
                Planner.Landings, allowCorrection && Planner.TurnWidth > 0f, Planner.UsesLongStride);
            float speed = Locomotion.Speed * (Planner.Correcting ? .62f : 1f);
            if (Planner.WaitingForFooting) speed *= .58f;
            if (UsesJointPolicy)
            {
                if (Locomotion.LargeTurn && (Planner.Risk > .35f || Planner.SupportMask == 0))
                    speed = Mathf.Min(speed, .45f * Locomotion.CruiseSpeed);
                filteredRecoverySpeed = Mathf.MoveTowards(filteredRecoverySpeed, speed,
                    dt * (speed < filteredRecoverySpeed ? 3f : 1.15f));
                speed = filteredRecoverySpeed;
            }
            Planner.Tick(Locomotion.Heading, Locomotion.MoveIntent, speed, dt,
                new Vector3(action[50], action[52], action[51]), allowCorrection, Locomotion.LargeTurn);
            Balance.Update(Planner, Locomotion.Heading, speed, dt, Locomotion.LargeTurn,
                planning != null ? planning.ReferenceOffset : Vector3.zero);
            Planner.WritePose(reference, Locomotion.Heading, speed);
            Balance.WritePose(reference, Locomotion.Heading);
            bool elevatedCourseSwing = Planner.UsesPredictiveArc && terrain.NearRaisedFooting(rig.Pelvis.position);
            bool trackSwing = elevatedCourseSwing || Planner.UsesLongStride;
            float referenceWeight = trackSwing
                ? Planner.PredictiveStrength * (Planner.UsesLongStride
                    ? Mathf.Lerp(.65f, 1f, RecoverTerrain.SwingLiftPulse(Planner.Phase))
                    : RecoverTerrain.SwingLiftPulse(Planner.Phase)) : 0f;
            joints.SetActions(jointAction, reference, trackSwing ? RecoverStepPlanner.FootIndex(Planner.SwingFoot) : -1,
                1f - .75f * referenceWeight, Mathf.Lerp(1f, UsesJointPolicy ? .60f : .42f,
                    Mathf.InverseLerp(1.1f, 5f, Balance.CounterTargetDegrees)));
            Forces.Apply(Planner, Locomotion.Heading, speed, dt, action, pelvisLimit, leftLimit, rightLimit, Balance);
            if (UsesJointPolicy)
            {
                maxRescue = Mathf.Max(maxRescue, Forces.Rescue);
                maxPelvisForce = Mathf.Max(maxPelvisForce, Forces.Force[1].magnitude);
                maxChestTorque = Mathf.Max(maxChestTorque, Forces.Torque[0].magnitude);
                if (Planner.Risk > .18f) maxCounterLean = Mathf.Max(maxCounterLean, ActualCounterLean);
            }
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
            if (reverseOnlyEvaluation)
            {
                var trialRandom = new System.Random(RecoverTrainingLayout.Seed + terrain.lane * 997);
                float change = 1f + 1.8f * (float)trialRandom.NextDouble();
                return new RecoverCommandTrial(RecoverCommandTrial.Kind.Reverse, change, 1f, 1f);
            }
            bool useTrial = evaluation ? level == 1f : level == 1f ||
                terrain.kind == RecoverTerrain.TerrainKind.Flat && random.NextDouble() < (planning != null ? .85 : .30);
            if (!useTrial) return null;

            bool rehearseBasics = !evaluation && level == 1f && commandDifficulty < .8f &&
                random.NextDouble() < .55;
            int choice = evaluation ? terrain.lane % 8 : random.Next(rehearseBasics ? 3 : 8);
            if (!evaluation && (level == 1f || planning != null) && reversePractice > 0f &&
                random.NextDouble() < reversePractice)
                choice = (int)RecoverCommandTrial.Kind.Reverse;
            float changeAt = evaluation ? 1.15f + (terrain.lane % 3) * .18f : Range(.9f, 2.1f);
            float side = evaluation ? terrain.lane % 2 == 0 ? -1f : 1f : random.Next(2) == 0 ? -1f : 1f;
            return new RecoverCommandTrial((RecoverCommandTrial.Kind)choice, changeAt, side,
                evaluation ? 1f : commandDifficulty);
        }

        void AdvanceTrainingCommand()
        {
            if (commandTrial != null) intent = commandTrial.Intent(Clock);
            else if (pushDuringIdle) intent = Vector3.zero;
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
                float impulse = RecoverTrainingLayout.Evaluation ? evaluationPushScale * Range(evaluationPushMin, evaluationPushMax) :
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
            AddTrainingReward(-1f);
            FinishTrainingEpisode();
        }

        void AddTrainingReward(float reward)
        {
            if (PlanningAgent != null) PlanningAgent.AddReward(reward);
            else AddReward(reward);
        }

        void FinishTrainingEpisode()
        {
            PlanningAgent?.EndEpisode();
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
                survivedPush = !failed;
                stats.Add(prefix + "NoFall3s", failed ? 0f : 1f);
                if (!failed && level >= 2f) AddTrainingReward(.04f);
                testedFallWindow = true;
            }
            if (!testedResumeWindow && (failed || since >= 5f))
            {
                float forward = Vector3.Dot(rig.Pelvis.position - resumedPosition, pushHeading);
                if (movingAfterPush)
                {
                    bool resumed = !failed && forward >= .55f;
                    resumedAfterPush = resumed;
                    stats.Add(prefix + "Resume5s", resumed ? 1f : 0f);
                    if (resumed && level >= 2f) AddTrainingReward(.03f);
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
            reward += RewardBalance();
            angularMomentumTotal += Vector3.ProjectOnPlane(Balance.AngularMomentum, Vector3.up).magnitude;
            balanceSamples++;
            for (int i = 0; i < Forces.Limited.Length; i++)
                if (Forces.Limited[i]) limitedSamples++;
            if (Planner.SwingFoot >= 0)
            {
                float relativeRollRate = Vector3.Dot(rig.bodies[2].rigidbody.angularVelocity - rig.Pelvis.angularVelocity,
                    Locomotion.Heading);
                swingRelativeRollSquared += relativeRollRate * relativeRollRate;
                swingErrorTotal += Balance.SwingSideError;
                int stance = 1 - Planner.SwingFoot;
                if (Planner.Supported(stance))
                    stanceSlipTotal += Vector3.ProjectOnPlane(rig.bodies[RecoverStepPlanner.FootIndex(stance)].rigidbody.velocity,
                        Vector3.up).magnitude;
                swingSamples++;
                float residualRollCost = Mathf.Abs(relativeRollRate);
                if (Balance.CounterTargetDegrees > 1.1f)
                {
                    counterSamples++;
                    var thorax = rig.bodies[2].rigidbody;
                    if (Vector3.Dot(Balance.FallDirection, thorax.rotation * Vector3.up) < -.015f)
                        actualCounterSamples++;
                    float towardsFall = Vector3.Dot(Balance.FallDirection, Vector3.Cross(thorax.angularVelocity, Vector3.up));
                    if (towardsFall < -.05f) counterMotionSamples++;
                    residualRollCost = Mathf.Max(0f, towardsFall);
                }
                reward -= balanceCost * (Mathf.Clamp01(Balance.SwingSideError / .22f) +
                    .5f * Mathf.Clamp01(residualRollCost / 1.4f));
            }
            if (commandTrial != null && Clock >= commandTrial.TargetStartsAt)
            {
                if (intent.sqrMagnitude > .01f)
                    reward += .08f * Mathf.Clamp01(Vector3.Dot(rig.Pelvis.transform.forward, Locomotion.Heading));
                else
                    reward += .08f * Mathf.Exp(-25f * planarVelocity.sqrMagnitude);
                if (commandTrial.Observe(Clock, dt, intent, rig.Pelvis.position,
                    rig.Pelvis.transform.forward, planarVelocity, Planner.SupportMask != 0))
                    AddTrainingReward(.04f + (commandTrial.Scenario == RecoverCommandTrial.Kind.Reverse ? reverseCompletionBonus : 0f));
                if (planning != null && commandTrial.Completed && commandTrial.Scenario == RecoverCommandTrial.Kind.Reverse &&
                    Clock - commandTrial.TargetStartsAt - commandTrial.CompletionTime < 3f)
                    reward += .14f * Mathf.Clamp01(Vector3.Dot(planarVelocity, intent) / Mathf.Max(.1f, Locomotion.CruiseSpeed));
            }
            for (int side = 0; side < 2; side++)
            {
                if (!Planner.Supported(side)) continue;
                var foot = rig.bodies[RecoverStepPlanner.FootIndex(side)].rigidbody;
                reward -= .13f * Mathf.Clamp01(Vector3.ProjectOnPlane(foot.velocity, Vector3.up).magnitude);
            }
            if (landingFollowThrough > 0f && lastLandingTime >= 0f && Clock - lastLandingTime < .52f &&
                Planner.SupportMask != 0 && Locomotion.Speed > .10f)
            {
                float stable = 1f - Mathf.Clamp01(Mathf.Max(0f, Planner.Margin) / .16f);
                float moving = Mathf.Clamp01(Vector3.Dot(planarVelocity, Locomotion.MoveIntent) /
                    Mathf.Max(.15f, Locomotion.CruiseSpeed));
                reward += landingFollowThrough * stable * moving;
            }
            reward -= (UsesJointPolicy ? Mathf.Lerp(rfcCost, rescueCost, Forces.Rescue) : rfcCost) *
                (Forces.Torque[0].magnitude / Mathf.Max(1f, chest.maximumTorque) +
                Usage(1, pelvisLimit) + Usage(2, leftLimit) + Usage(3, rightLimit));
            AddTrainingReward(reward * dt);
            if (Planner.Landings != lastRewardedLanding)
            {
                lastRewardedLanding = Planner.Landings;
                lastLandingTime = Clock;
                if (terrain.kind == RecoverTerrain.TerrainKind.Stairs)
                {
                    int tread = terrain.TreadAt(Planner.Actual);
                    if (tread > highestTread)
                    {
                        highestTread = tread;
                        if (level >= 3f) AddTrainingReward(.04f + .25f * landingFollowThrough);
                    }
                }
                float swapReward = positionReward * Planner.LastSwapQuality;
                float landingReward = level >= 1f && (Planner.LastLandingWasRecovery || Planner.LastSwapQuality == 0f)
                    ? .02f * Mathf.Clamp01(1f - Planner.LastLandingError / .18f) : 0f;
                if (Planner.LastLandingWasLongStride && terrain.kind == RecoverTerrain.TerrainKind.Flat)
                {
                    float travel = Planner.LastActualTravel;
                    float quality = Mathf.Clamp01(1f - Mathf.Abs(travel - Planner.TargetSwingTravel) / .20f);
                    landingReward += swingTravelReward * quality * Mathf.Lerp(.35f, 1f, Planner.LastSwapQuality);
                }
                if (landingFollowThrough > 0f)
                {
                    float footprint = terrain.kind == RecoverTerrain.TerrainKind.Flat ? 1f :
                        terrain.MeasureFooting(Planner.Actual, Locomotion.Heading).x;
                    float accuracy = 1f - Mathf.Clamp01(Planner.LastLandingError / .16f);
                    landingReward += .16f * landingFollowThrough * accuracy * footprint;
                }
                swapRewardTotal += swapReward;
                landingRewardTotal += landingReward;
                AddTrainingReward(swapReward + landingReward);
            }
            ReportPush(false);

            float progress = terrain.transform.InverseTransformPoint(rig.Pelvis.position).z;
            if (!clearedObstacle && terrain.kind == RecoverTerrain.TerrainKind.Obstacle && Planner.SupportMask == 3 &&
                terrain.BeyondObstacle(Planner.SupportCenter(0)) && terrain.BeyondObstacle(Planner.SupportCenter(1)))
            {
                clearedObstacle = true;
                if (level >= 3f) AddTrainingReward(.08f + .4f * landingFollowThrough);
            }
            if (terrain.kind != RecoverTerrain.TerrainKind.Flat && progress > episodeDistance)
            {
                AddTrainingReward(.075f * Mathf.Min(progress - episodeDistance, .1f));
                episodeDistance = progress;
            }
            if (Clock < episodeLimit && progress < 6f) return;
            // Keep the full post-impact evaluation window on short successful traversals.
            if (pushClock >= 0f && Clock - pushClock < 5f && Clock < episodeLimit) return;
            RecordEpisode(false);
            FinishTrainingEpisode();
        }

        float RewardBalance()
        {
            Rigidbody thorax = rig.bodies[2].rigidbody;
            Vector3 chestSway = Vector3.ProjectOnPlane(thorax.angularVelocity, Vector3.up);
            Vector3 pelvisSway = Vector3.ProjectOnPlane(rig.Pelvis.angularVelocity, Vector3.up);
            float tilt = Vector3.Angle(thorax.rotation * Vector3.up, Vector3.up);
            if (!Planner.Correcting && (!UsesJointPolicy || Planner.Risk < .18f))
            {
                chestTiltSquared += tilt * tilt;
                chestSwaySquared += chestSway.sqrMagnitude;
                pelvisSwaySquared += pelvisSway.sqrMagnitude;
                relativeSwaySquared += (chestSway - pelvisSway).sqrMagnitude;
                torsoSamples++;
            }

            bool turning = Planner.Turning || Locomotion.LargeTurn;
            float tiltCost = Mathf.InverseLerp(turning ? 14f : 7f, 26f, tilt);
            float motionCost = Mathf.InverseLerp(turning ? .9f : .45f, 2.5f, chestSway.magnitude);
            float torsoCost = torsoSwayWeight * (.45f * tiltCost + .55f * motionCost);
            float posture = -torsoCost;
            float armWeight = armSwingWeight;
            if (UsesJointPolicy)
            {
                float risk = Mathf.InverseLerp(.13f, .65f, Planner.Risk);
                float spineTilt = Vector3.Angle(rig.bodies[1].rigidbody.rotation * Vector3.up, Vector3.up);
                float leanAllowance = terrain.kind == RecoverTerrain.TerrainKind.Stairs &&
                    terrain.NearRaisedFooting(rig.Pelvis.position) ? 5f : 0f;
                float upright = 1f - Mathf.InverseLerp(3f + leanAllowance, 18f + leanAllowance, .7f * tilt + .3f * spineTilt);
                float alive = Locomotion.State == RecoverLocomotion.Mode.Idle ? 1f :
                    Mathf.InverseLerp(.07f, .25f, Vector3.Dot(Planner.Velocity, Locomotion.Heading));
                float following = Mathf.Max(0f, Vector3.Dot(-Planner.FallDirection,
                    Vector3.ProjectOnPlane(thorax.rotation * Vector3.up, Vector3.up)));
                posture = (1f - risk) * (torsoUprightWeight * upright * alive - torsoCost) +
                    risk * .045f * Mathf.InverseLerp(.02f, .17f, following);
                armWeight *= (1f - risk) * (turning ? .35f : 1f);
            }
            else if (Planner.Correcting) return -.2f * torsoCost;
            if (!UsesJointPolicy && turning || Planner.SwingFoot < 0 || Locomotion.Speed < .12f) return posture;

            Vector3 bodyForward = Vector3.ProjectOnPlane(rig.Pelvis.rotation * Vector3.forward, Vector3.up).normalized;
            float legLead = Vector3.Dot(rig.bodies[11].rigidbody.position - rig.bodies[14].rigidbody.position, bodyForward);
            if (Mathf.Abs(legLead) < .04f) return posture;
            Vector3 chestForward = thorax.rotation * Vector3.forward;
            Vector3 leftArm = rig.bodies[5].rigidbody.position - rig.bodies[4].rigidbody.position;
            Vector3 rightArm = rig.bodies[8].rigidbody.position - rig.bodies[7].rigidbody.position;
            float armLead = Vector3.Dot(rightArm - leftArm, chestForward);
            float amplitude = Mathf.Lerp(.08f, .15f, Mathf.InverseLerp(.12f, .55f, Locomotion.Speed));
            float desired = Mathf.Clamp(legLead / .19f, -1f, 1f);
            float error = armLead / amplitude - desired;
            float quality = Mathf.Clamp01(1f - Mathf.Abs(error) / (.8f * Mathf.Abs(desired)));
            armSwingTotal += quality;
            armSwingSamples++;
            // Reward progress towards the desired phase even before the arms reach its amplitude.
            float neutralError = desired * desired;
            float actualError = error * error;
            float coordination = (neutralError - actualError) / (.16f + neutralError + actualError);
            return armWeight * coordination + posture;
        }

        void RecordEpisode(bool fell)
        {
            var stats = Academy.Instance.StatsRecorder;
            if (fixedEvaluation && !reportedFixedEpisode)
            {
                reportedFixedEpisode = true;
                string first = "Recover/FirstEpisode/" + terrain.lane + "/";
                stats.Add(first + "Fell", fell ? 1f : 0f);
                stats.Add(first + "Terrain", (int)terrain.kind);
                if (commandTrial != null)
                {
                    stats.Add(first + "Passed", commandTrial.Completed && !fell ? 1f : 0f);
                    stats.Add(first + "PostCommandFall", commandTrial.Completed && fell ? 1f : 0f);
                }
                if (terrain.kind == RecoverTerrain.TerrainKind.Obstacle)
                    stats.Add(first + "ClearedObstacle", clearedObstacle ? 1f : 0f);
                if (terrain.kind == RecoverTerrain.TerrainKind.Stairs)
                {
                    stats.Add(first + "HighestTread", highestTread);
                    stats.Add(first + "TopTread", highestTread == terrain.steps.Length ? 1f : 0f);
                }
                if (Planner.Landings > 0)
                    stats.Add(first + "SwingTravel", Planner.ActualTravelTotal / Planner.Landings);
                if (planning != null)
                {
                    stats.Add(first + "LandingDecisions", planning.LandingDecisions);
                    stats.Add(first + "ChangedLandings", planning.ChangedLandings);
                }
                if (UsesJointPolicy)
                {
                    stats.Add(first + "PeakRescue", maxRescue);
                    stats.Add(first + "PeakPelvisForce", maxPelvisForce);
                    stats.Add(first + "PeakChestTorque", maxChestTorque);
                    stats.Add(first + "PeakCounterLean", maxCounterLean);
                    if (torsoSamples > 0) stats.Add(first + "ChestTiltRms", Mathf.Sqrt(chestTiltSquared / torsoSamples));
                    if (armSwingSamples > 0) stats.Add(first + "ArmSwingQuality", armSwingTotal / armSwingSamples);
                    stats.Add(first + "Impacts", Impacts);
                }
                if (pushClock >= 0f)
                {
                    stats.Add(first + "NoFall3s", survivedPush ? 1f : 0f);
                    if (movingAfterPush) stats.Add(first + "Resume5s", resumedAfterPush ? 1f : 0f);
                }
            }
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
            stats.Add(prefix + "EarlyRecoveryRetargets", Planner.EarlyRecoveryRetargets);
            stats.Add(prefix + "PlacementErrorSum", Planner.PlanningErrorTotal);
            stats.Add(prefix + "PositionReward", swapRewardTotal);
            stats.Add(prefix + "LandingReward", landingRewardTotal);
            if (terrain.kind != RecoverTerrain.TerrainKind.Flat)
            {
                int collisions = 0;
                for (int i = 10; i < rig.bodies.Length; i++) collisions += rig.bodies[i].contact.BlockingTerrainContacts;
                stats.Add(prefix + "BlockingTerrainContacts", collisions);
                if (terrain.kind == RecoverTerrain.TerrainKind.Stairs)
                {
                    stats.Add(prefix + "HighestTread", highestTread);
                    stats.Add(prefix + "TopTread", highestTread == terrain.steps.Length ? 1f : 0f);
                }
                else stats.Add(prefix + "ClearedObstacle", clearedObstacle ? 1f : 0f);
            }
            if (Planner.Landings > 0)
            {
                stats.Add(prefix + "PlannedSwingTravel", Planner.PlannedTravelTotal / Planner.Landings);
                stats.Add(prefix + "ActualSwingTravel", Planner.ActualTravelTotal / Planner.Landings);
                stats.Add(prefix + "ActualSwingLateral", Planner.ActualLateralTotal / Planner.Landings);
                stats.Add(prefix + "ActualSwingPeakHeight", Planner.SwingPeakHeightTotal / Planner.Landings);
                stats.Add(prefix + "MaxPlannedTravel", Planner.MaxPlannedTravel);
            }
            if (Planner.LongStrideLandings > 0)
            {
                stats.Add(prefix + "LongStrideActualTravel", Planner.LongStrideTravelTotal / Planner.LongStrideLandings);
                stats.Add(prefix + "SwingTargetBand", Planner.SwingTargetLandings / (float)Planner.LongStrideLandings);
            }
            if (counterSamples > 0)
            {
                stats.Add(prefix + "CounterLeanAgreement", actualCounterSamples / (float)counterSamples);
                stats.Add(prefix + "CounterMotionAgreement", counterMotionSamples / (float)counterSamples);
            }
            if (balanceSamples > 0)
            {
                stats.Add(prefix + "HorizontalMomentum", angularMomentumTotal / balanceSamples);
                stats.Add(prefix + "RfcSaturation", limitedSamples / (4f * balanceSamples));
            }
            if (swingSamples > 0)
            {
                stats.Add(prefix + "SwingSideError", swingErrorTotal / swingSamples);
                stats.Add(prefix + "SwingRelativeRollRms", Mathf.Sqrt(swingRelativeRollSquared / swingSamples));
                stats.Add(prefix + "StanceSlip", stanceSlipTotal / swingSamples);
            }
            if (torsoSamples > 0)
            {
                stats.Add(prefix + "ChestTiltRms", Mathf.Sqrt(chestTiltSquared / torsoSamples));
                stats.Add(prefix + "ChestSwayRms", Mathf.Sqrt(chestSwaySquared / torsoSamples));
                stats.Add(prefix + "PelvisSwayRms", Mathf.Sqrt(pelvisSwaySquared / torsoSamples));
                stats.Add(prefix + "ChestRelativeSwayRms", Mathf.Sqrt(relativeSwaySquared / torsoSamples));
            }
            if (armSwingSamples > 0) stats.Add(prefix + "ArmSwingQuality", armSwingTotal / armSwingSamples);
            if (commandTrial != null)
            {
                float complete = commandTrial.Completed && !fell ? 1f : 0f;
                stats.Add("Recover/Commands/Complete", complete);
                stats.Add("Recover/Commands/" + commandTrial.Scenario, complete);
                if (complete > 0f) stats.Add("Recover/Commands/Seconds", commandTrial.CompletionTime);
                if (commandTrial.Scenario == RecoverCommandTrial.Kind.Reverse && Locomotion.LastLargeTurnLandings >= 0)
                    stats.Add("Recover/Turns/ReverseLandingsToHeading", Locomotion.LastLargeTurnLandings);
                stats.Add("Recover/Turns/EarlyRetargets", Planner.EarlyTurnRetargets);
                stats.Add("Recover/Turns/Landings", Planner.TurnLandings);
                if (Planner.TurnLandings > 0)
                {
                    stats.Add("Recover/Turns/TargetLateral", Planner.TurnTargetLateralTotal / Planner.TurnLandings);
                    stats.Add("Recover/Turns/ActualLateral", Planner.TurnActualLateralTotal / Planner.TurnLandings);
                    stats.Add("Recover/Turns/LandingOutside", Planner.TurnLandingMarginTotal / Planner.TurnLandings);
                }
            }
            stats.Add(prefix + "ProtectiveSteps", Planner.RecoveryLandings);
            stats.Add(prefix + "Impacts", Impacts);
            float forward = terrain.transform.InverseTransformPoint(rig.Pelvis.position).z;
            float advance = terrain.training && !RecoverTrainingLayout.Evaluation && terrain.kind != RecoverTerrain.TerrainKind.Flat
                ? terrainApproachAdvance : 0f;
            stats.Add(prefix + "Distance", Mathf.Max(0f, forward + 1.4f - advance));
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
            if (UsesJointPolicy) planning.ReadActions(received, ActionCount, new Vector3(7f, 5f, 9f));
        }

        public override void WriteDiscreteActionMask(IDiscreteActionMask mask)
        {
            if (UsesJointPolicy) planning.WriteMask(mask);
        }

        public override void Heuristic(in ActionBuffers buffers)
        {
            var continuous = buffers.ContinuousActions;
            for (int i = 0; i < continuous.Length; i++) continuous[i] = 0f;
            if (UsesJointPolicy)
            {
                var discrete = buffers.DiscreteActions;
                discrete[0] = 0;
            }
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
            sensor.AddObservation(frame * (Locomotion.FirstTurnStep ? Locomotion.MoveIntent : intent));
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
            if (UsesJointPolicy)
            {
                sensor.AddObservation(Planner.Risk);
                sensor.AddObservation(Planner.SupportSpan(0) * 5f);
                sensor.AddObservation(Planner.SupportSpan(1) * 5f);
                planning.CollectObservations(sensor);
            }
        }
    }
}
