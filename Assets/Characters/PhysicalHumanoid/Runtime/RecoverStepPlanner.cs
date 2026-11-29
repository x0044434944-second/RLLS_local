using System;
using System.Collections.Generic;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class RecoverStepPlanner
    {
        public static int FootIndex(int side) => side == 0 ? 12 : 15;
        public readonly List<Vector3> Contacts = new List<Vector3>(16);
        public readonly List<Vector3> Support = new List<Vector3>(16);
        public readonly List<(Vector3 point, string reason)> Candidates = new List<(Vector3, string)>(20);
        public Vector3 Center, Velocity, Predicted, Nominal, Selected, Target, Actual, SwingPosition;
        public int PreparingFoot = -1;
        public int SupportMask, SwingFoot = -1, LastFoot = -1, Landings, RecoveryLandings;
        public float Remaining, Phase, LastLandingError, Margin;
        public string Reason = "Standing";
        public bool Correcting { get; private set; }
        public bool Turning { get; private set; }
        public float TurnAngle { get; private set; }
        public float TurnWidth { get; set; } = .07f;
        public float PredictiveStrength { get; set; }
        public float MaximumLandingRadius { get; set; } = 1.50f;
        public float TargetSwingTravel { get; set; }
        public float TerrainLift { get; set; }
        public float SearchRadius { get; private set; }
        public Vector3 LaunchSole => launchSole;
        public Vector3 CaptureAtLanding { get; private set; }
        public float PlannedTravelTotal { get; private set; }
        public float ActualTravelTotal { get; private set; }
        public float ActualLateralTotal { get; private set; }
        public float SwingPeakHeightTotal { get; private set; }
        public float LastSwingPeakHeight { get; private set; }
        public float MaxPlannedTravel { get; private set; }
        public float PredictedLandingError { get; private set; }
        public bool WaitingForFooting { get; private set; }
        public bool UsesPredictiveArc => predictiveArc && SwingFoot >= 0;
        public bool UsesLongStride => UsesPredictiveArc && longStrideArc;
        public bool LastLandingWasLongStride { get; private set; }
        public float LastActualTravel { get; private set; }
        public float LongStrideTravelTotal { get; private set; }
        public int LongStrideLandings { get; private set; }
        public int SwingTargetLandings { get; private set; }
        public int TurnLandings { get; private set; }
        public int EarlyTurnRetargets { get; private set; }
        public int EarlyRecoveryRetargets { get; private set; }
        public float TurnTargetLateralTotal { get; private set; }
        public float TurnActualLateralTotal { get; private set; }
        public float TurnLandingMarginTotal { get; private set; }
        public float PlannedLeadScale { get; set; } = 1f;
        public float SwingTimeScale { get; set; } = 1f;
        public float SupportTransferSeconds { get; set; } = .14f;
        public int PositionSwaps { get; private set; }
        public int WalkingLandings { get; private set; }
        public int LongestChain { get; private set; }
        public int ShortTargets { get; private set; }
        public int MissedTargets { get; private set; }
        public int LandingTimeouts { get; private set; }
        public float PlanningErrorTotal { get; private set; }
        public float SignedFootGap { get; private set; }
        public float LastSwapQuality { get; private set; }
        public bool LastLandingWasRecovery { get; private set; }
        public int LeadingFoot { get; private set; } = -1;
        int swapChain;
        float startGap, intendedGap;
        Vector3 stepHeading, turnStart, turnRight;
        bool turnStep, turnRetargeted, measureTurnLanding;

        readonly PhysicalHumanoidRig rig;
        readonly RecoverTerrain terrain;
        readonly List<Vector3> landingContacts = new List<Vector3>(8);
        readonly Vector3[] positions = new Vector3[16];
        readonly Quaternion[] rotations = new Quaternion[16];
        readonly Vector3[] predictionAngles = new Vector3[16];
        readonly Vector3[] footSupport = new Vector3[2];
        readonly Vector3[] footingHints = new Vector3[6];
        float restingHipHeight;
        float touchdownTime;
        static readonly float[] Lateral = { 0f, .12f, -.12f, .23f, -.23f };
        static readonly float[] Forward = { 0f, .13f, -.12f };
        static readonly float[] ExtendedForward = { 0f, .13f, -.12f, -.24f, .27f, .42f };
        static readonly float[] DurationOffsets = { 0f, -.055f, .075f };
        static readonly float[] YawChoices = { 0f, -14f, 14f };
        int nextFoot;
        float duration, elapsed, settle, apex, retargetDelay, preparation;
        Vector3 from, initialVelocity;
        bool leftSupport;
        float riskTime, planSpeed, steadyIntentTime;
        Vector3 previousIntent;
        bool largeTurnActive;
        Vector3 launchSole, predictiveAnkle, predictiveForward, predictiveNormal;
        float predictiveLift, swingPeakHeight;
        bool predictiveArc;
        bool longStrideArc, raisedArc;

        struct LandingPlan
        {
            public Vector3 point, ankle, forward, normal, capture;
            public float time, lift, error;
            public bool longStride, raised;
        }

        LandingPlan pending;
        bool pendingPredictive;

        public RecoverStepPlanner(PhysicalHumanoidRig rig, RecoverTerrain terrain)
        {
            this.rig = rig;
            this.terrain = terrain;
            restingHipHeight = rig.Pelvis.position.y - rig.groundPoint.y;
        }

        public bool Supported(int foot) => (SupportMask & (1 << foot)) != 0;
        public Vector3 SupportCenter(int foot) => footSupport[foot];

        public void Sense()
        {
            Contacts.Clear();
            rig.bodies[FootIndex(0)].contact.AppendSupportPoints(Contacts);
            SupportMask = Contacts.Count > 0 ? 1 : 0;
            int leftCount = Contacts.Count;
            rig.bodies[FootIndex(1)].contact.AppendSupportPoints(Contacts);
            if (Contacts.Count > leftCount) SupportMask |= 2;
            footSupport[0] = ContactCenter(0, 0, leftCount);
            footSupport[1] = ContactCenter(1, leftCount, Contacts.Count);

            Center = rig.CenterOfMass;
            Velocity = Vector3.zero;
            foreach (var body in rig.bodies) Velocity += body.rigidbody.mass * body.rigidbody.velocity;
            Velocity /= rig.definition.TotalMass;
            BuildSupportHull();
            if (stepHeading.sqrMagnitude > 0f)
                SignedFootGap = FootGap(stepHeading);
        }

        Vector3 ContactCenter(int foot, int begin, int end)
        {
            if (begin == end) return SoleCenter(foot);
            Vector3 point = Vector3.zero;
            for (int i = begin; i < end; i++) point += Contacts[i];
            return point / (end - begin);
        }

        public void Tick(Vector3 heading, Vector3 intent, float speed, float dt, Vector3 adjustment,
            bool allowCorrection, bool largeTurn)
        {
            planSpeed = speed;
            largeTurnActive = largeTurn;
            bool steadyIntent = intent.sqrMagnitude > .10f && !largeTurn &&
                Vector3.Angle(intent, previousIntent) < 12f && previousIntent.sqrMagnitude > .10f;
            steadyIntentTime = steadyIntent ? steadyIntentTime + dt : 0f;
            previousIntent = intent;
            Vector3 lateral = Vector3.Cross(Vector3.up, heading);
            float horizon = SwingFoot < 0 ? .27f : Mathf.Clamp(Remaining, .06f, .32f);
            Vector3 expected = Vector3.ProjectOnPlane(Center + Velocity * horizon, Vector3.up);
            float floor = Contacts.Count > 0 ? Contacts[0].y : Center.y - .8f;
            Predicted = new Vector3(expected.x, floor, expected.z);
            Margin = SupportDistance(Predicted);
            Vector3 velocityError = Vector3.ProjectOnPlane(Velocity, Vector3.up) - heading * speed;
            float forwardSpeed = Vector3.Dot(Velocity, heading);
            bool foreAftSlip = forwardSpeed > speed + .42f || forwardSpeed < -.24f;
            float lateralError = Vector3.Dot(velocityError, lateral);
            Vector3 bodyHeading = Vector3.ProjectOnPlane(rig.Pelvis.rotation * Vector3.forward, Vector3.up).normalized;
            TurnAngle = intent.sqrMagnitude > .01f ? Vector3.SignedAngle(bodyHeading, intent, Vector3.up) : 0f;
            float turnAngle = Mathf.Abs(TurnAngle);
            Turning = allowCorrection && TurnWidth > 0f && turnAngle > (Turning ? 23f : 35f);
            float turnDirection = turnAngle > 155f
                ? Mathf.Sign(Vector3.SignedAngle(bodyHeading, heading, Vector3.up)) : Mathf.Sign(TurnAngle);
            Vector3 nextHeading = Turning
                ? Quaternion.AngleAxis(turnDirection * Mathf.Min(turnAngle, 52f), Vector3.up) * bodyHeading
                : heading;
            bool threatened = allowCorrection && SupportMask != 0 &&
                (Margin > .085f && (Mathf.Abs(lateralError) > .24f || foreAftSlip) ||
                 Turning && Margin > .045f && Mathf.Abs(lateralError) > .20f);
            bool warning = PredictiveStrength > 0f && !largeTurn && allowCorrection && SupportMask != 0 &&
                Margin > Mathf.Lerp(.085f, .055f, PredictiveStrength) &&
                Mathf.Abs(lateralError) > Mathf.Lerp(.24f, .18f, PredictiveStrength);
            riskTime = warning ? riskTime + dt : 0f;
            threatened |= riskTime >= .025f;
            settle = Mathf.Max(0f, settle - dt);
            retargetDelay -= dt;

            if (SwingFoot < 0)
            {
                Phase = Remaining = 0f;
                if (SupportMask == 0 || settle > 0f || (speed < .06f && !threatened && !Turning))
                {
                    PreparingFoot = -1;
                    preparation = 0f;
                    return;
                }
                int side = Supported(0) && !Supported(1) ? 1 : Supported(1) && !Supported(0) ? 0 : nextFoot;
                if (SupportMask == 3)
                {
                    if (threatened && Mathf.Abs(lateralError) > .24f)
                        side = lateralError > 0f ? 1 : 0;
                    else if (Turning && PreparingFoot < 0 && !turnStep)
                        side = turnDirection > 0f ? 1 : 0;
                    else if (Turning && PreparingFoot >= 0)
                        side = PreparingFoot;
                }

                if (SupportMask == 3 && !threatened)
                {
                    if (PreparingFoot != side) preparation = 0f;
                    PreparingFoot = side;
                    preparation += dt;
                    Vector3 stanceError = Center + Velocity * .10f - footSupport[1 - side];
                    float away = Vector3.Dot(stanceError, lateral) * (side == 0 ? -1f : 1f);
                    bool stillTransferring = PredictiveStrength > 0f && !largeTurn && away > .19f &&
                        preparation < SupportTransferSeconds + .055f * PredictiveStrength;
                    bool transferringUphill = PredictiveStrength > 0f && terrain.kind == RecoverTerrain.TerrainKind.Stairs &&
                        footSupport[1 - side].y - footSupport[side].y > .05f &&
                        Vector3.Dot(footSupport[1 - side] - Center - Velocity * .13f, heading) > .13f &&
                        preparation < SupportTransferSeconds + .09f;
                    if (preparation < SupportTransferSeconds || stillTransferring || transferringUphill)
                    {
                        Reason = "Shifting weight to stance foot";
                        return;
                    }
                }
                PreparingFoot = -1;
                preparation = 0f;
                var ankle = rig.bodies[FootIndex(side)].rigidbody;
                Nominal = NominalLanding(side, nextHeading, speed, Turning);
                if (!Plan(side, nextHeading, velocityError, threatened, adjustment, Turning, bodyHeading, out var landing))
                {
                    WaitingForFooting = PredictiveStrength > 0f && terrain.NearRaisedFooting(rig.Pelvis.position);
                    Reason = "Waiting for reachable footing";
                    return;
                }
                WaitingForFooting = false;
                SwingFoot = side;
                Correcting = threatened;
                leftSupport = !Supported(side);
                stepHeading = nextHeading;
                startGap = FootGap(stepHeading);
                intendedGap = Mathf.Max(.055f, speed * .39f);
                turnStep = Turning;
                measureTurnLanding = turnAngle > 35f;
                turnRetargeted = false;
                turnStart = FootCenter(side);
                launchSole = SoleCenter(side);
                swingPeakHeight = 0f;
                turnRight = Vector3.Cross(Vector3.up, bodyHeading);
                BeginArc(ankle, landing, (threatened ? .28f : .39f) * SwingTimeScale, adjustment.y);
                return;
            }

            elapsed += dt;
            Remaining = Mathf.Max(0f, duration - elapsed);
            Phase = Mathf.Clamp01(elapsed / duration);
            if (!leftSupport && !Supported(SwingFoot))
            {
                startGap = FootGap(stepHeading);
                leftSupport = true;
            }
            var foot = rig.bodies[FootIndex(SwingFoot)].rigidbody;
            swingPeakHeight = Mathf.Max(swingPeakHeight, SoleCenter(SwingFoot).y - launchSole.y);
            measureTurnLanding |= turnAngle > 35f;
            bool approachingLanding = leftSupport && Supported(SwingFoot) && Phase > .58f &&
                Mathf.Abs(foot.position.y - Target.y - .10f) < .085f &&
                Vector3.ProjectOnPlane(foot.velocity, Vector3.up).magnitude < .55f;
            touchdownTime = approachingLanding ? touchdownTime + dt : 0f;
            if (touchdownTime >= .035f)
            {
                landingContacts.Clear();
                rig.bodies[FootIndex(SwingFoot)].contact.AppendSupportPoints(landingContacts);
                Actual = Vector3.zero;
                foreach (var contact in landingContacts) Actual += contact;
                Actual /= Mathf.Max(1, landingContacts.Count);
                LastLandingError = Vector3.Distance(Actual, Target);
                float plannedTravel = Vector3.ProjectOnPlane(Target - launchSole, Vector3.up).magnitude;
                PlannedTravelTotal += plannedTravel;
                Vector3 actualTravel = SoleCenter(SwingFoot) - launchSole;
                LastActualTravel = Vector3.ProjectOnPlane(actualTravel, Vector3.up).magnitude;
                ActualTravelTotal += LastActualTravel;
                LastSwingPeakHeight = swingPeakHeight;
                SwingPeakHeightTotal += swingPeakHeight;
                ActualLateralTotal += Mathf.Abs(Vector3.Dot(SoleCenter(SwingFoot) - launchSole, turnRight));
                MaxPlannedTravel = Mathf.Max(MaxPlannedTravel, plannedTravel);
                LastLandingWasLongStride = longStrideArc;
                if (LastLandingWasLongStride)
                {
                    LongStrideLandings++;
                    LongStrideTravelTotal += LastActualTravel;
                    if (LastActualTravel >= .40f && LastActualTravel <= .50f) SwingTargetLandings++;
                }
                LastFoot = SwingFoot;
                nextFoot = 1 - SwingFoot;
                Landings++;
                LastLandingWasRecovery = Correcting;
                if (Correcting) RecoveryLandings++;
                if (measureTurnLanding)
                {
                    TurnLandings++;
                    float expectedLateral = Vector3.Dot(Target - turnStart, turnRight);
                    TurnTargetLateralTotal += Mathf.Abs(expectedLateral);
                    TurnActualLateralTotal += Vector3.Dot(Actual - turnStart, turnRight) * Mathf.Sign(expectedLateral);
                    TurnLandingMarginTotal += Margin;
                }
                RecordPlacement(heading, speed);
                SwingFoot = -1;
                Correcting = false;
                Reason = "Foot contact";
                settle = .09f;
                return;
            }
            if (elapsed > duration + .24f)
            {
                Reason = "Landing timed out";
                LandingTimeouts++;
                swapChain = 0;
                nextFoot = SwingFoot;
                SwingFoot = -1;
                Correcting = false;
                settle = .06f;
                return;
            }

            bool earlySwing = elapsed >= .06f && Phase < .50f && Remaining > .11f;
            bool earlyRecovery = TurnWidth > 0f && threatened && !Turning && earlySwing &&
                LandingSupportError(FootCenter(1 - SwingFoot), Target) > .0144f;
            if (Turning && !turnRetargeted && earlySwing &&
                (!turnStep || Vector3.Angle(stepHeading, nextHeading) > 12f))
            {
                Vector3 previousNominal = Nominal;
                Vector3 previousSelected = Selected;
                string previousReason = Reason;
                Nominal = NominalLanding(SwingFoot, nextHeading, speed, true);
                if (Plan(SwingFoot, nextHeading, velocityError, threatened, adjustment, true, bodyHeading, out var early) &&
                    Vector3.Distance(early, Target) > .045f)
                {
                    Correcting |= threatened;
                    turnStep = turnRetargeted = true;
                    stepHeading = nextHeading;
                    EarlyTurnRetargets++;
                    BeginArc(foot, early, Mathf.Clamp(Remaining, .18f, .34f), 0f);
                }
                else
                {
                    Nominal = previousNominal;
                    Selected = previousSelected;
                    Reason = previousReason;
                }
            }
            else if (!Turning && threatened && (earlyRecovery || retargetDelay <= 0f) && Remaining > .085f &&
                (Vector3.ProjectOnPlane(Predicted - Target, Vector3.up).magnitude > .16f) &&
                Plan(SwingFoot, heading, velocityError, true, adjustment, false, bodyHeading, out var revised) &&
                Vector3.Distance(revised, Target) > .065f)
            {
                Correcting = true;
                if (earlyRecovery && retargetDelay > 0f) EarlyRecoveryRetargets++;
                BeginArc(foot, revised, Mathf.Clamp(Remaining * .85f, .14f, .29f), adjustment.y);
            }

            SwingPosition = SampleArc(Phase);
        }

        Vector3 FootCenter(int side)
        {
            int index = FootIndex(side);
            var body = rig.bodies[index].rigidbody;
            Vector3 center = rig.definition.bodies[index].colliderCenter;
            return body.position + body.rotation * center;
        }

        Vector3 SoleOffset(int index)
        {
            BodyDefinition definition = rig.definition.bodies[index];
            return definition.colliderCenter - Vector3.up * (definition.colliderSize.y * .5f);
        }

        Vector3 SoleCenter(int side)
        {
            int index = FootIndex(side);
            var body = rig.bodies[index].rigidbody;
            return body.position + body.rotation * SoleOffset(index);
        }

        float FootGap(Vector3 heading) => Vector3.Dot(FootCenter(0) - FootCenter(1), heading);

        void RecordPlacement(Vector3 heading, float speed)
        {
            const float tolerance = .018f;
            SignedFootGap = FootGap(stepHeading);
            LeadingFoot = Mathf.Abs(SignedFootGap) <= tolerance ? -1 : SignedFootGap > 0f ? 0 : 1;
            LastSwapQuality = 0f;
            if (Correcting || turnStep || speed < .12f || Vector3.Dot(stepHeading, heading) < .88f)
            {
                swapChain = 0;
                return;
            }

            WalkingLandings++;
            float side = SwingFoot == 0 ? 1f : -1f;
            var body = rig.bodies[FootIndex(SwingFoot)].rigidbody;
            Vector3 goalCenter = Target + FootCenter(SwingFoot) - body.position;
            Vector3 stance = FootCenter(1 - SwingFoot);
            float targetLead = Vector3.Dot(goalCenter - stance, stepHeading);
            float actualLead = SignedFootGap * side;
            PlanningErrorTotal += Vector3.ProjectOnPlane(body.position - Target, Vector3.up).magnitude;
            if (targetLead < tolerance) ShortTargets++;
            else if (actualLead < tolerance) MissedTargets++;

            if (startGap * side >= -tolerance || actualLead <= tolerance)
            {
                swapChain = 0;
                return;
            }

            PositionSwaps++;
            swapChain++;
            LongestChain = Mathf.Max(LongestChain, swapChain);
            LastSwapQuality = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(tolerance, intendedGap, actualLead));
        }

        public Vector3 SampleArc(float progress)
        {
            float t = Mathf.Clamp01(progress);
            float blend = t * t * (3f - 2f * t);
            Vector3 position = Vector3.Lerp(from, predictiveArc ? predictiveAnkle : Target + Vector3.up * .086f, blend);
            position += initialVelocity * (duration * t * (1f - t) * (1f - t));
            if (predictiveArc)
            {
                position.y += RecoverTerrain.SwingLiftPulse(t, raisedArc) * predictiveLift;
                return position;
            }
            // Reach obstacle clearance before the foot crosses its near edge.
            float lift = Mathf.SmoothStep(0f, 1f, Mathf.Min(t * 4f, (1f - t) * 4f));
            position.y += lift * Mathf.Max(.09f, apex + .10f - Mathf.Min(from.y, Target.y + .10f));
            return position;
        }

        Vector3 NominalLanding(int side, Vector3 heading, float speed, bool turn)
        {
            float lead = turn ? Mathf.Clamp(speed * .30f, .045f, .15f)
                : Mathf.Clamp(speed * .40f * PlannedLeadScale, .10f, .28f);
            Vector3 right = Vector3.Cross(Vector3.up, heading);
            Vector3 point = rig.Pelvis.position + heading * lead + (side == 0 ? -.13f : .13f) * right;
            point.y = rig.bodies[FootIndex(side)].rigidbody.position.y - .1f;
            return point;
        }

        bool Plan(int side, Vector3 heading, Vector3 disturbance, bool recover, Vector3 adjustment,
            bool turn, Vector3 bodyHeading, out Vector3 final)
        {
            Candidates.Clear();
            pendingPredictive = false;
            SearchRadius = 0f;
            bool nearFeature = terrain.NearRaisedFooting(rig.Pelvis.position);
            float warmup = TargetSwingTravel > 0f ? .70f : 1.4f;
            bool establishedStride = !turn && !recover && steadyIntentTime > warmup &&
                planSpeed > .20f && Mathf.Abs(TurnAngle) < 16f && Margin < .11f;
            bool widen = PredictiveStrength > 0f && !largeTurnActive && (nearFeature || (recover && !turn) || establishedStride ||
                (turn && Mathf.Abs(TurnAngle) < 72f && Margin > .10f &&
                 Mathf.Abs(Vector3.Dot(Velocity, Vector3.Cross(Vector3.up, bodyHeading))) > .28f));
            if (widen && PlanPredictive(side, heading, disturbance, recover, adjustment, turn, bodyHeading,
                establishedStride && !nearFeature && TargetSwingTravel > 0f))
            {
                pendingPredictive = true;
                final = Selected = pending.point;
                Reason = recover ? "Predictive recovery landing" : turn ? "Predictive turn landing" : "Predictive landing";
                return true;
            }
            if (widen && nearFeature)
            {
                final = Nominal;
                return false;
            }

            Vector3 right = Vector3.Cross(Vector3.up, heading);
            Vector3 bias = recover ? Vector3.ClampMagnitude(disturbance * .32f, .27f) : Vector3.zero;
            Vector3 stance = FootCenter(1 - side);
            Vector3 separationAxis = turn ? Vector3.Cross(Vector3.up, bodyHeading) : right;
            if (turn)
            {
                Vector3 planarVelocity = Vector3.ProjectOnPlane(Velocity, Vector3.up);
                bias = Vector3.ClampMagnitude(planarVelocity * .20f, .12f) + right * (side == 0 ? -TurnWidth : TurnWidth);
            }
            Vector3 goal = Nominal + bias;
            float best = float.PositiveInfinity;
            final = Selected = Nominal;
            foreach (float front in Forward)
            foreach (float across in Lateral)
            {
                Vector3 point = goal + front * heading + across * right;
                if (!Valid(side, point, heading, separationAxis, out var landing, out string reason))
                {
                    Candidates.Add((point, reason));
                    continue;
                }

                Candidates.Add((landing, null));
                float score = (landing - goal).sqrMagnitude + Mathf.Abs(landing.y - Nominal.y) * .09f;
                if (turn) score += 1.25f * LandingSupportError(stance, landing);
                if (score >= best) continue;
                best = score;
                Selected = landing;
            }

            final = Selected;
            if (best == float.PositiveInfinity) return false;
            if (recover)
            {
                Vector3 offset = .10f * (adjustment.x * heading + adjustment.z * right);
                if (Valid(side, Selected + offset, heading, separationAxis, out var adjusted, out _) &&
                    (!turn || LandingSupportError(stance, adjusted) <= LandingSupportError(stance, Selected) + .0036f))
                    final = adjusted;
            }
            Reason = turn ? "Turn step planned before landing" :
                recover ? "Predicted support loss, adjusted landing" : "Nominal alternating step";
            return true;
        }

        bool PlanPredictive(int side, Vector3 heading, Vector3 disturbance, bool recover, Vector3 adjustment,
            bool turn, Vector3 bodyHeading, bool longStride)
        {
            int index = FootIndex(side);
            var ankle = rig.bodies[index].rigidbody;
            Vector3 start = SoleCenter(side);
            Vector3 origin = SwingFoot == side ? launchSole : start;
            Vector3 stance = footSupport[1 - side];
            Vector3 right = Vector3.Cross(Vector3.up, heading);
            Vector3 lateralAxis = turn ? Vector3.Cross(Vector3.up, bodyHeading) : right;
            float sideSign = side == 0 ? -1f : 1f;
            Vector3 horizontal = Vector3.ProjectOnPlane(Velocity, Vector3.up);
            bool terrainAhead = terrain.kind != RecoverTerrain.TerrainKind.Flat;
            bool raised = terrainAhead && TerrainLift > 0f && terrain.NearRaisedFooting(rig.Pelvis.position);
            float urgency = Mathf.Clamp01((recover ? .75f : 0f) + (turn ? .49f : 0f) +
                (terrainAhead ? .35f : 0f) + Mathf.InverseLerp(.14f, .60f, horizontal.magnitude) * .30f);
            float radiusLimit = Mathf.Lerp(.30f, Mathf.Min(MaximumLandingRadius, .60f), urgency);
            if (MaximumLandingRadius > .60f)
                radiusLimit += (MaximumLandingRadius - .60f) * urgency * urgency;
            if (longStride) radiusLimit = Mathf.Max(radiusLimit, TargetSwingTravel + .21f);
            float radius = Mathf.Min(MaximumLandingRadius, radiusLimit);
            SearchRadius = radius;
            float baseTime = SwingFoot == side ? Remaining : (recover ? .29f : .39f) * SwingTimeScale;
            if (SwingFoot != side && longStride)
                baseTime = Mathf.Max(baseTime, .55f * SwingTimeScale);
            if (SwingFoot != side && raised) baseTime = Mathf.Max(baseTime, .47f + .09f * TerrainLift);
            Vector3 velocity = Vector3.ClampMagnitude(ankle.velocity, 2f);
            Vector3 gaitBias = recover ? Vector3.ClampMagnitude(disturbance * .27f, .20f) : Vector3.zero;
            Vector3 policyBias = recover ? .06f * (adjustment.x * heading + adjustment.z * right) : Vector3.zero;
            float best = float.PositiveInfinity;
            foreach (float timeOffset in DurationOffsets)
            {
                float time = Mathf.Clamp(baseTime + timeOffset + (recover ? .035f * adjustment.y : 0f),
                    .18f, longStride || raised ? .69f : .52f);
                Vector3 hipAdvance = Vector3.ClampMagnitude(Vector3.Lerp(horizontal, heading * planSpeed,
                    longStride ? .48f : .30f) * time * (longStride ? .94f : .58f), longStride ? .32f : .19f);
                float lift = Mathf.Clamp(rig.Pelvis.velocity.y * time * .25f, -.055f, .065f);
                Vector3 futureHip = rig.Pelvis.position + hipAdvance + Vector3.up * (lift - (longStride ? .045f : 0f));
                float yaw = Mathf.Clamp(rig.Pelvis.angularVelocity.y * time * Mathf.Rad2Deg * .55f, -26f, 26f);
                Quaternion futureRotation = Quaternion.AngleAxis(yaw, Vector3.up) * rig.Pelvis.rotation;
                float height = Mathf.Clamp(Center.y - stance.y, .45f, 1.2f);
                float frequency = Mathf.Sqrt(9.81f / height);
                Vector3 capture = Center + horizontal / frequency;
                Vector3 offset = Vector3.ProjectOnPlane(capture - stance, Vector3.up);
                capture += Vector3.ClampMagnitude(offset * (Mathf.Exp(frequency * time) - 1f) * .45f, .25f);
                if (!recover) capture -= heading * (planSpeed * .23f);
                capture.y = stance.y;
                Vector3 nominalSoleOffset = Vector3.ProjectOnPlane(Quaternion.LookRotation(heading) * SoleOffset(index), Vector3.up);
                float soleAlignment = recover || turn || terrainAhead ? 1f : .45f;
                Vector3 goal = Nominal + nominalSoleOffset * soleAlignment + gaitBias + policyBias +
                    PredictiveStrength * (hipAdvance * (turn ? .24f : .46f) +
                    right * (sideSign * ((turn ? TurnWidth : 0f) + .085f * urgency)));
                if (longStride)
                {
                    float across = Vector3.Dot(goal - origin, right);
                    Vector3 strideGoal = origin + heading * TargetSwingTravel + right * Mathf.Clamp(across, -.13f, .13f);
                    goal = Vector3.Lerp(goal, strideGoal, .86f);
                }
                float sampleScale = Mathf.Lerp(.73f, 1.36f, urgency);
                int hints = terrain.FootingHints(goal, origin, footingHints);
                float[] longitudinalChoices = longStride || raised || radius > .63f ? ExtendedForward : Forward;
                for (int longitudinal = 0; longitudinal < longitudinalChoices.Length + hints; longitudinal++)
                foreach (float across in Lateral)
                {
                    Vector3 row = longitudinal < longitudinalChoices.Length
                        ? goal + sampleScale * longitudinalChoices[longitudinal] * heading
                        : footingHints[longitudinal - longitudinalChoices.Length];
                    Vector3 point = row + sampleScale * across * right;
                    Vector3 travel = Vector3.ProjectOnPlane(point - origin, Vector3.up);
                    if (travel.sqrMagnitude > radius * radius ||
                        sideSign * Vector3.Dot(point - stance, lateralAxis) < .075f) continue;
                    foreach (float yawOffset in YawChoices)
                    {
                        if (yawOffset != 0f && !turn && !terrainAhead) continue;
                        Vector3 forward = Quaternion.AngleAxis(yawOffset, Vector3.up) * heading;
                        if (!terrain.TryFootprint(point, forward, out Vector3 landing, out Vector3 normal))
                        {
                            if (timeOffset == 0f && yawOffset == 0f) Candidates.Add((point, "No usable footprint"));
                            continue;
                        }
                        float rise = landing.y - start.y;
                        if (Mathf.Abs(rise) > .24f) continue;
                        Vector3 direction = Vector3.ProjectOnPlane(forward, normal).normalized;
                        Vector3 end = landing - Quaternion.LookRotation(direction, normal) * SoleOffset(index);
                        float balanceError = LandingSupportError(stance, landing, capture);
                        float score = Vector3.ProjectOnPlane(landing - goal, Vector3.up).sqrMagnitude +
                            Mathf.Abs(rise) * .021f + .055f * Mathf.Abs(timeOffset) + .000015f * yawOffset * yawOffset +
                            (.45f + 1.65f * urgency) * PredictiveStrength * balanceError;
                        if (terrain.kind == RecoverTerrain.TerrainKind.Stairs && rise > .05f)
                            score -= Mathf.Min(.09f, .035f + .4f * rise);
                        if (terrain.kind == RecoverTerrain.TerrainKind.Obstacle &&
                            !terrain.BeyondObstacle(start) && terrain.BeyondObstacle(landing))
                            score -= .085f;
                        if (longStride)
                            score += 1.25f * Mathf.Pow(Mathf.Max(0f, TargetSwingTravel - travel.magnitude), 2f);
                        if (score >= best) continue;
                        SolveLeg(index, end, predictionAngles, forward, futureHip, futureRotation, normal, true);
                        float solveError = Vector3.Distance(AnklePosition(index, predictionAngles, futureHip, futureRotation), end);
                        if (solveError > .075f || !LegTravelFits(index, predictionAngles, time) ||
                            (end - ankle.position).magnitude > .12f + 1.85f * time)
                        {
                            if (timeOffset == 0f && yawOffset == 0f) Candidates.Add((landing, "IK or swing time"));
                            continue;
                        }
                        float requiredLift = terrain.RequiredSwingLift(start, landing, forward, velocity, time, raised);
                        if (raised)
                            requiredLift = Mathf.Max(requiredLift, .09f + TerrainLift * (.045f + .36f * Mathf.Max(0f, rise)));
                        if (requiredLift > (raised ? Mathf.Lerp(.27f, .43f, TerrainLift) : .27f))
                        {
                            if (timeOffset == 0f && yawOffset == 0f) Candidates.Add((landing, "Swing clearance"));
                            continue;
                        }
                        if (terrainAhead && !HasFollowingFooting(side, landing, heading, time)) score += .024f;
                        score += .10f * solveError + .024f * requiredLift;
                        if (score >= best) continue;
                        best = score;
                        if (timeOffset == 0f && yawOffset == 0f) Candidates.Add((landing, null));
                        pending = new LandingPlan { point = landing, ankle = end, forward = forward, normal = normal,
                            capture = capture, time = time, lift = requiredLift, error = solveError,
                            longStride = longStride, raised = raised };
                    }
                }
            }
            return best < float.PositiveInfinity;
        }

        bool HasFollowingFooting(int side, Vector3 landing, Vector3 heading, float time)
        {
            Vector3 across = Vector3.Cross(Vector3.up, heading) * (side == 0 ? .19f : -.19f);
            return terrain.FitsFoot(landing + across + heading * Mathf.Max(.10f, planSpeed * time), heading, out var next, out _) &&
                Mathf.Abs(next.y - landing.y) < .22f;
        }

        float LandingSupportError(Vector3 stance, Vector3 landing) => LandingSupportError(stance, landing, Predicted);

        static float LandingSupportError(Vector3 stance, Vector3 landing, Vector3 prediction)
        {
            Vector3 span = Vector3.ProjectOnPlane(landing - stance, Vector3.up);
            Vector3 capture = Vector3.ProjectOnPlane(prediction - stance, Vector3.up);
            float along = Mathf.Clamp01(Vector3.Dot(capture, span) / Mathf.Max(span.sqrMagnitude, .0001f));
            float outside = Mathf.Max(0f, (capture - along * span).magnitude - .045f);
            return outside * outside;
        }

        bool Valid(int side, Vector3 point, Vector3 heading, Vector3 separationAxis, out Vector3 landing, out string reason)
        {
            if (!terrain.FitsFoot(point, heading, out landing, out reason)) return false;
            Vector3 origin = SwingFoot == side ? launchSole : SoleCenter(side);
            if (PredictiveStrength > 0f && Vector3.ProjectOnPlane(landing - origin, Vector3.up).sqrMagnitude >
                MaximumLandingRadius * MaximumLandingRadius)
            {
                reason = "Outside landing radius";
                return false;
            }
            int index = FootIndex(side);
            Vector3 start = rig.bodies[index].rigidbody.position - Vector3.up * .10f;
            var hipJoint = rig.bodies[index - 2].joint;
            Vector3 hip = rig.Pelvis.transform.TransformPoint(hipJoint.connectedAnchor);
            float length = rig.definition.bodies[index].connectedAnchor.magnitude +
                rig.definition.bodies[index - 1].connectedAnchor.magnitude;
            float stepHeight = terrain.Clearance(start, landing);
            if (Vector3.Distance(hip, landing + Vector3.up * .10f) > length + .045f ||
                Mathf.Abs(landing.y - start.y) > .23f || stepHeight - Mathf.Max(start.y, landing.y) > .27f)
            {
                reason = "Outside leg or clearance range";
                return false;
            }

            Vector3 other = rig.bodies[FootIndex(1 - side)].rigidbody.position;
            float separation = Vector3.Dot(landing - other, separationAxis) * (side == 0 ? -1f : 1f);
            if (separation >= .085f) return true;
            reason = "Crosses support leg";
            return false;
        }

        void BeginArc(Rigidbody ankle, Vector3 landing, float seconds, float timing)
        {
            from = SwingPosition = ankle.position;
            initialVelocity = Vector3.ClampMagnitude(ankle.velocity, 2f);
            Target = landing;
            predictiveArc = pendingPredictive;
            longStrideArc = predictiveArc && pending.longStride;
            raisedArc = predictiveArc && pending.raised;
            if (predictiveArc)
            {
                duration = pending.time;
                predictiveAnkle = pending.ankle;
                predictiveForward = pending.forward;
                predictiveNormal = pending.normal;
                predictiveLift = pending.lift;
                CaptureAtLanding = pending.capture;
                PredictedLandingError = pending.error;
            }
            else
            {
                duration = Mathf.Clamp(seconds + (Correcting ? .07f * timing : 0f), .14f, .48f);
                CaptureAtLanding = Predicted;
                PredictedLandingError = 0f;
            }
            Remaining = duration;
            elapsed = Phase = touchdownTime = 0f;
            retargetDelay = .12f;
            if (!predictiveArc) apex = terrain.Clearance(from - Vector3.up * .10f, Target);
        }

        public void WritePose(Vector3[] angles, Vector3 heading, float speed)
        {
            Array.Copy(rig.standingPose.jointAngles, angles, angles.Length);
            for (int side = 0; side < 2; side++)
            {
                int index = FootIndex(side);
                if (side == SwingFoot)
                {
                    if (predictiveArc)
                        SolveLeg(index, SwingPosition, angles, predictiveForward, rig.Pelvis.position,
                            rig.Pelvis.rotation, predictiveNormal, true);
                    else
                        SolveLeg(index, SwingPosition, angles, heading);
                }
                else if (Supported(side) && (SwingFoot >= 0 || speed > .04f))
                {
                    Vector3 ankle = rig.bodies[index].rigidbody.position;
                    float desiredHeight = ankle.y + restingHipHeight - .10f;
                    if (UsesLongStride)
                        desiredHeight -= .052f * Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0f, .46f, Phase));
                    if (predictiveArc && SwingFoot >= 0 && terrain.kind == RecoverTerrain.TerrainKind.Stairs)
                    {
                        float rise = Mathf.Clamp(Target.y - footSupport[side].y, 0f, .18f);
                        desiredHeight += rise * .65f * Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(.25f, .83f, Phase));
                    }
                    float extension = Mathf.Clamp(.65f * (desiredHeight - rig.Pelvis.position.y),
                        UsesLongStride ? -.07f : 0f, .115f);
                    Vector3 loadTarget = ankle - Vector3.up * extension;
                    SolveLeg(index, loadTarget, angles, heading);
                    for (int joint = index - 2; joint <= index; joint++)
                        angles[joint] = Vector3.Lerp(angles[joint], rig.standingPose.jointAngles[joint],
                            UsesLongStride ? .23f : .40f);
                }
            }
        }

        void SolveLeg(int foot, Vector3 target, Vector3[] angles, Vector3 heading) =>
            SolveLeg(foot, target, angles, heading, rig.Pelvis.position, rig.Pelvis.rotation, Vector3.up, false);

        bool LegTravelFits(int foot, Vector3[] angles, float time)
        {
            for (int i = foot - 2; i <= foot; i++)
            {
                BodyDefinition definition = rig.definition.bodies[i];
                Quaternion measured = Quaternion.Inverse(rig.bodies[definition.parent].rigidbody.rotation) *
                    rig.bodies[i].rigidbody.rotation;
                if (Quaternion.Angle(measured, definition.RelativeRotation(angles[i])) > 19f + 420f * time)
                    return false;
            }
            return true;
        }

        void SolveLeg(int foot, Vector3 target, Vector3[] angles, Vector3 heading, Vector3 pelvisPosition,
            Quaternion pelvisRotation, Vector3 groundNormal, bool predictive)
        {
            int thigh = foot - 2;
            var hip = rig.definition.bodies[thigh];
            var knee = rig.definition.bodies[thigh + 1];
            var ankleDefinition = rig.definition.bodies[foot];
            Vector3 reach = Quaternion.Inverse(pelvisRotation) * (target - pelvisPosition) - hip.connectedAnchor;
            float upperLength = knee.connectedAnchor.magnitude;
            float lowerLength = ankleDefinition.connectedAnchor.magnitude;
            float cosine = (reach.sqrMagnitude - upperLength * upperLength - lowerLength * lowerLength) /
                (2f * upperLength * lowerLength);
            angles[thigh + 1] = knee.ClampAngles(Vector3.right * (Mathf.Acos(Mathf.Clamp(cosine, -1f, 1f)) * Mathf.Rad2Deg));
            Vector3 bentLeg = knee.connectedAnchor + knee.RelativeRotation(angles[thigh + 1]) * ankleDefinition.connectedAnchor;
            Quaternion aim = Quaternion.FromToRotation(bentLeg, reach);
            Vector3 hipEuler = (Quaternion.Inverse(hip.JointFrame) * aim * hip.JointFrame).eulerAngles;
            angles[thigh] = hip.ClampAngles(new Vector3(Mathf.DeltaAngle(0f, hipEuler.x),
                Mathf.DeltaAngle(0f, hipEuler.y), Mathf.DeltaAngle(0f, hipEuler.z)));

            if (predictive) angles[foot] = Vector3.zero;
            int passes = predictive ? 3 : 2;
            for (int pass = 0; pass < passes; pass++)
            {
                for (int joint = foot - 1; joint >= thigh; joint--)
                {
                    var definition = rig.definition.bodies[joint];
                    for (int axis = 0; axis < 3; axis++)
                    {
                        if (definition.activeAxes[axis] == 0) continue;
                        Vector3 current = AnklePosition(foot, angles, pelvisPosition, pelvisRotation);
                        Vector3 currentForward = rotations[foot - 1] * Vector3.forward;
                        Vector3 original = angles[joint];
                        Vector3 probe = original;
                        probe[axis] += original[axis] >= definition.maximumAngles[axis] - .5f ? -.5f : .5f;
                        angles[joint] = probe;
                        float interval = probe[axis] - original[axis];
                        Vector3 derivative = (AnklePosition(foot, angles, pelvisPosition, pelvisRotation) - current) / interval;
                        float numerator = Vector3.Dot(derivative, target - current);
                        float denominator = derivative.sqrMagnitude;
                        if (predictive && joint == thigh)
                        {
                            const float orientationWeight = .08f * Mathf.Deg2Rad;
                            float yawDerivative = Vector3.SignedAngle(Vector3.ProjectOnPlane(currentForward, groundNormal),
                                Vector3.ProjectOnPlane(rotations[foot - 1] * Vector3.forward, groundNormal), groundNormal) *
                                orientationWeight / interval;
                            float yawError = Vector3.SignedAngle(Vector3.ProjectOnPlane(currentForward, groundNormal),
                                Vector3.ProjectOnPlane(heading, groundNormal), groundNormal) * orientationWeight;
                            numerator += yawDerivative * yawError;
                            denominator += yawDerivative * yawDerivative + .000012f;
                        }
                        float change = numerator / Mathf.Max(denominator, .000006f);
                        original[axis] += Mathf.Clamp(change, -20f, 20f);
                        angles[joint] = definition.ClampAngles(original);
                    }
                }
            }
            AnklePosition(foot, angles, pelvisPosition, pelvisRotation);
            var ankle = rig.definition.bodies[foot];
            Quaternion relative = Quaternion.Inverse(rotations[foot - 1]) * (predictive
                ? Quaternion.LookRotation(Vector3.ProjectOnPlane(heading, groundNormal), groundNormal)
                : Quaternion.LookRotation(heading));
            Vector3 rotation = (Quaternion.Inverse(ankle.JointFrame) * relative * ankle.JointFrame).eulerAngles;
            angles[foot] = ankle.ClampAngles(new Vector3(Mathf.DeltaAngle(0f, rotation.x), 0f, Mathf.DeltaAngle(0f, rotation.z)));
        }

        Vector3 AnklePosition(int foot, Vector3[] angles, Vector3 pelvisPosition, Quaternion pelvisRotation)
        {
            positions[0] = pelvisPosition;
            rotations[0] = pelvisRotation;
            for (int i = foot - 2; i <= foot; i++)
            {
                var definition = rig.definition.bodies[i];
                rotations[i] = rotations[definition.parent] * definition.RelativeRotation(angles[i]);
                positions[i] = positions[definition.parent] + rotations[definition.parent] * definition.connectedAnchor -
                    rotations[i] * definition.anchor;
            }
            return positions[foot];
        }

        void BuildSupportHull()
        {
            Support.Clear();
            Contacts.Sort(CompareContact);
            foreach (var point in Contacts) AddHullPoint(point, 0);
            int lower = Support.Count;
            for (int i = Contacts.Count - 2; i >= 0; i--) AddHullPoint(Contacts[i], lower - 1);
            if (Support.Count > 1) Support.RemoveAt(Support.Count - 1);
        }

        static int CompareContact(Vector3 a, Vector3 b) => a.x == b.x ? a.z.CompareTo(b.z) : a.x.CompareTo(b.x);
        static float Turn(Vector3 a, Vector3 b, Vector3 c) => (b.x - a.x) * (c.z - a.z) - (b.z - a.z) * (c.x - a.x);

        void AddHullPoint(Vector3 point, int floor)
        {
            while (Support.Count >= floor + 2 && Turn(Support[Support.Count - 2], Support[Support.Count - 1], point) <= 0f)
                Support.RemoveAt(Support.Count - 1);
            Support.Add(point);
        }

        public float SupportDistance(Vector3 point)
        {
            if (Support.Count == 0) return .5f;
            float distance = float.PositiveInfinity;
            bool inside = Support.Count > 2;
            point.y = 0f;
            for (int i = 0; i < Support.Count; i++)
            {
                Vector3 a = Support[i], b = Support[(i + 1) % Support.Count];
                a.y = b.y = 0f;
                inside &= Turn(a, b, point) >= 0f;
                Vector3 line = b - a;
                float fraction = Mathf.Clamp01(Vector3.Dot(point - a, line) / Mathf.Max(line.sqrMagnitude, .000001f));
                distance = Mathf.Min(distance, Vector3.Distance(point, a + fraction * line));
            }
            return inside ? -distance : distance;
        }
    }
}
