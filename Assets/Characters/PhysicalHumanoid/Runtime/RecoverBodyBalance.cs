using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class RecoverBodyBalance
    {
        readonly PhysicalHumanoidRig rig;
        Vector3 previousUp = Vector3.up;
        float roll, pitch, turn;
        int movingFoot = -1;

        public float Strength { get; set; }
        public float CounterLean { get; set; }
        public Vector3 FallDirection { get; private set; }
        public float CounterTargetDegrees { get; private set; }
        public Vector3 AngularMomentum { get; private set; }
        public Vector3 UpperMomentum { get; private set; }
        public Vector3 SwingMomentum { get; private set; }
        public Vector3 ChestUp { get; private set; } = Vector3.up;
        public Vector3 ChestRate { get; private set; }
        public Vector3 HipForce { get; private set; }
        public Vector3 Anchor { get; private set; }
        public float SwingSideError { get; private set; }

        public RecoverBodyBalance(PhysicalHumanoidRig rig) => this.rig = rig;

        public void Update(RecoverStepPlanner step, Vector3 heading, float speed, float dt, bool largeTurn,
            Vector3 referenceOffset = default)
        {
            movingFoot = step.SwingFoot >= 0 ? step.SwingFoot : step.PreparingFoot;
            AngularMomentum = UpperMomentum = SwingMomentum = Vector3.zero;
            int firstSwingLink = movingFoot >= 0 ? RecoverStepPlanner.FootIndex(movingFoot) - 2 : -4;
            for (int i = 0; i < rig.bodies.Length; i++)
            {
                Rigidbody body = rig.bodies[i].rigidbody;
                Quaternion inertiaFrame = body.rotation * body.inertiaTensorRotation;
                Vector3 spin = inertiaFrame * Vector3.Scale(body.inertiaTensor,
                    Quaternion.Inverse(inertiaFrame) * body.angularVelocity);
                Vector3 momentum = spin + Vector3.Cross(body.worldCenterOfMass - step.Center,
                    body.mass * (body.velocity - step.Velocity));
                AngularMomentum += momentum;
                if (i >= 1 && i <= 9) UpperMomentum += momentum;
                if (i >= firstSwingLink && i <= firstSwingLink + 2) SwingMomentum += momentum;
            }

            Vector3 right = Vector3.Cross(Vector3.up, heading);
            bool supported = movingFoot >= 0 && step.Supported(1 - movingFoot);
            Anchor = supported ? step.SupportCenter(1 - movingFoot) : step.Center;
            float lateral = supported ? Vector3.Dot(step.Center - Anchor, right) : 0f;
            float side = movingFoot == 0 ? -1f : 1f;
            // Fade toward the new support foot near touchdown.
            float transfer = step.SwingFoot < 0 ? 0f : Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(.45f, .88f, step.Phase));
            float inbound = supported ? Vector3.Dot(step.Velocity, right) : 0f;
            float inwardError = Mathf.Max(0f, side * (lateral + .13f * inbound) - Mathf.Lerp(.08f, .16f, transfer));
            SwingSideError = inwardError;
            float demand = Mathf.Max(0f, inwardError - .045f);
            float authority = Strength * (largeTurn && !step.JointRecovery ? .22f : 1f);
            HipForce = supported ? -right * (side * Mathf.Min(22f, 110f * demand) * authority * (1f - transfer)) : Vector3.zero;

            Vector3 stanceUp = rig.Pelvis.rotation * Vector3.up;
            float pelvisRoll = Vector3.SignedAngle(Vector3.up, Vector3.ProjectOnPlane(stanceUp, heading), heading);
            float pelvisPitch = Vector3.SignedAngle(Vector3.up, Vector3.ProjectOnPlane(stanceUp, right), right);
            float upperRoll = Vector3.Dot(UpperMomentum, heading);
            float swingRoll = Vector3.Dot(SwingMomentum, heading);
            float plannedWidth = step.SwingFoot >= 0 ? Mathf.Abs(Vector3.Dot(step.Target - step.LaunchSole, right)) : 0f;
            float effort = Mathf.Clamp01(.25f + 3.5f * demand + 3f * Mathf.Max(0f, plannedWidth - .07f));
            float rollGoal = supported ? Mathf.Clamp(side * demand * 85f -
                effort * (.20f * upperRoll + .31f * swingRoll), -7f, 7f) : 0f;
            float rise = step.SwingFoot >= 0 ? Mathf.Clamp(step.Target.y - Anchor.y, 0f, .2f) : 0f;
            float currentRise = supported && step.SupportMask == 3
                ? Mathf.Clamp(Anchor.y - step.SupportCenter(movingFoot).y, 0f, .2f) : 0f;
            if (currentRise > .05f)
            {
                float lag = Vector3.Dot(Anchor - step.Center - step.Velocity * .14f, heading);
                HipForce += heading * (authority * Mathf.Clamp(105f * (lag - .05f), 0f, 18f));
            }
            float pitchGoal = Mathf.Clamp(speed * 2f + 22f * Mathf.Max(rise, currentRise) -
                effort * .13f * Vector3.Dot(AngularMomentum, right), -5f, 7f);
            float turnGoal = supported ? Mathf.Clamp(step.TurnAngle * -.035f - .25f * Vector3.Dot(SwingMomentum, Vector3.up),
                -6f, 6f) : 0f;

            FallDirection = Vector3.zero;
            CounterTargetDegrees = 0f;
            if (CounterLean > 0f && step.SupportMask != 0)
            {
                Vector3 reference = supported ? Anchor : step.SupportMask == 3
                    ? (step.SupportCenter(0) + step.SupportCenter(1)) * .5f
                    : step.SupportCenter(step.SupportMask == 1 ? 0 : 1);
                Vector3 predicted = step.Center + .16f * step.Velocity - reference;
                float lateralOffset = Vector3.Dot(predicted, right);
                float lateralRisk = Mathf.Sign(lateralOffset) * Mathf.Max(0f,
                    Mathf.Abs(lateralOffset) - (supported ? Mathf.Lerp(.12f, .18f, transfer) : .15f));
                float speedError = Vector3.Dot(step.Velocity, heading) - speed;
                float forwardRisk = step.Correcting
                    ? .18f * Mathf.Sign(speedError) * Mathf.Max(0f, Mathf.Abs(speedError) - .24f) : 0f;
                Vector3 fall = right * lateralRisk + heading * forwardRisk;
                if (fall.sqrMagnitude > .000225f)
                {
                    Rigidbody chest = rig.bodies[2].rigidbody;
                    Vector3 tipping = Vector3.ProjectOnPlane(Vector3.Cross(chest.angularVelocity, Vector3.up), Vector3.up);
                    Vector3 direction = fall.normalized;
                    fall += direction * Mathf.Clamp(Vector3.Dot(tipping, direction) * .045f, 0f, .06f);
                    FallDirection = direction;
                    float tiltDegrees = CounterLean * Mathf.Clamp(56f * fall.magnitude, 1.5f, 12f);
                    CounterTargetDegrees = authority * tiltDegrees;
                    Vector3 opposite = (Vector3.up - direction * Mathf.Tan(tiltDegrees * Mathf.Deg2Rad)).normalized;
                    rollGoal = Vector3.SignedAngle(Vector3.up, Vector3.ProjectOnPlane(opposite, heading), heading);
                    pitchGoal = Vector3.SignedAngle(Vector3.up, Vector3.ProjectOnPlane(opposite, right), right);
                }
            }

            float filter = 1f - Mathf.Exp(-dt / .09f);
            float rollOffset = authority * Mathf.Clamp(rollGoal - effort * .42f * pelvisRoll, -8f, 8f);
            float pitchOffset = authority * Mathf.Clamp(pitchGoal - effort * .42f * pelvisPitch, -6f, 6f);
            if (CounterTargetDegrees > 1.1f)
            {
                float response = Mathf.InverseLerp(1.1f, 5f, CounterTargetDegrees);
                rollOffset -= response * .8f * pelvisRoll;
                pitchOffset -= response * .55f * pelvisPitch;
            }
            pitchOffset += referenceOffset.x;
            rollOffset += referenceOffset.z;
            if (step.JointRecovery)
            {
                float risk = step.Risk;
                float response = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(.10f, .70f, risk));
                Vector3 direction = step.FallDirection;
                Vector3 opposite = (Vector3.up - direction *
                    Mathf.Tan(Mathf.Lerp(4f, 16f, response) * Mathf.Deg2Rad)).normalized;
                float targetRoll = Vector3.SignedAngle(Vector3.up, Vector3.ProjectOnPlane(opposite, heading), heading);
                float targetPitch = Vector3.SignedAngle(Vector3.up, Vector3.ProjectOnPlane(opposite, right), right);
                rollOffset = Mathf.Clamp(Mathf.Lerp(rollOffset, targetRoll + .3f * referenceOffset.z, response), -16f, 16f);
                pitchOffset = Mathf.Clamp(Mathf.Lerp(pitchOffset, targetPitch + .3f * referenceOffset.x, response), -12f, 12f);
                float reaction = 1f - Mathf.Exp(-dt / Mathf.Lerp(.09f, .038f, response));
                roll = Mathf.Lerp(roll, rollOffset, reaction);
                pitch = Mathf.Lerp(pitch, pitchOffset, reaction);
                turn = Mathf.Lerp(turn, (largeTurn ? .3f : 1f) * (authority * turnGoal + referenceOffset.y), filter);
                FallDirection = direction;
                CounterTargetDegrees = response * Vector2.Distance(new Vector2(rollOffset, pitchOffset), Vector2.zero);
                ChestUp = Quaternion.AngleAxis(roll, heading) * Quaternion.AngleAxis(pitch, right) * Vector3.up;
                ChestRate = Vector3.ClampMagnitude(Vector3.Cross(previousUp, ChestUp) / dt, 3f);
                previousUp = ChestUp;
                return;
            }
            roll = Mathf.Lerp(roll, Mathf.Clamp(rollOffset, -12f, 12f), filter);
            pitch = Mathf.Lerp(pitch, Mathf.Clamp(pitchOffset, -10f, 10f), filter);
            turn = Mathf.Lerp(turn, authority * turnGoal + referenceOffset.y, filter);
            ChestUp = Vector3.Slerp(previousUp, Quaternion.AngleAxis(authority * rollGoal + referenceOffset.z, heading) *
                Quaternion.AngleAxis(authority * pitchGoal + referenceOffset.x, right) * Vector3.up, filter);
            ChestRate = Vector3.ClampMagnitude(Vector3.Cross(previousUp, ChestUp) / dt, 1.2f);
            previousUp = ChestUp;
        }

        public void WritePose(Vector3[] angles, Vector3 heading)
        {
            if (Strength <= 0f) return;
            Quaternion frame = Quaternion.LookRotation(heading);
            Quaternion bodyFrame = rig.Pelvis.rotation;
            Quaternion offset = Quaternion.Inverse(bodyFrame) * frame *
                Quaternion.Euler(pitch, turn, roll) * Quaternion.Inverse(frame) * bodyFrame;
            ApplyOffset(1, Quaternion.Slerp(Quaternion.identity, offset, .42f), angles);
            ApplyOffset(2, Quaternion.Slerp(Quaternion.identity, offset, .58f), angles);

            if (movingFoot < 0) return;
            Vector3 kneeDelta = rig.bodies[11].rigidbody.position - rig.bodies[14].rigidbody.position;
            float swing = Strength * Mathf.Clamp(Vector3.Dot(kneeDelta, heading) * 22f, -5f, 5f);
            ApplyOffset(4, Quaternion.Euler(swing, 0f, -roll * .26f), angles);
            ApplyOffset(7, Quaternion.Euler(-swing, 0f, -roll * .26f), angles);
        }

        void ApplyOffset(int index, Quaternion offset, Vector3[] angles)
        {
            BodyDefinition definition = rig.definition.bodies[index];
            Quaternion frame = definition.JointFrame;
            Vector3 e = (Quaternion.Inverse(frame) * offset * frame).eulerAngles;
            angles[index] = definition.ClampAngles(angles[index] + new Vector3(
                Mathf.DeltaAngle(0f, e.x), Mathf.DeltaAngle(0f, e.y), Mathf.DeltaAngle(0f, e.z)));
        }
    }
}
