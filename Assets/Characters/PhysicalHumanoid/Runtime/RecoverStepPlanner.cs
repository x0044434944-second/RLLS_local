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
        Vector3 stepHeading;

        readonly PhysicalHumanoidRig rig;
        readonly RecoverTerrain terrain;
        readonly List<Vector3> landingContacts = new List<Vector3>(8);
        readonly Vector3[] positions = new Vector3[16];
        readonly Quaternion[] rotations = new Quaternion[16];
        float restingHipHeight;
        float touchdownTime;
        static readonly float[] Lateral = { 0f, .12f, -.12f, .23f, -.23f };
        static readonly float[] Forward = { 0f, .13f, -.12f };
        int nextFoot;
        float duration, elapsed, settle, apex, retargetDelay, preparation;
        Vector3 from, initialVelocity;
        bool leftSupport;

        public RecoverStepPlanner(PhysicalHumanoidRig rig, RecoverTerrain terrain)
        {
            this.rig = rig;
            this.terrain = terrain;
            restingHipHeight = rig.Pelvis.position.y - rig.groundPoint.y;
        }

        public bool Supported(int foot) => (SupportMask & (1 << foot)) != 0;

        public void Sense()
        {
            Contacts.Clear();
            rig.bodies[FootIndex(0)].contact.AppendSupportPoints(Contacts);
            SupportMask = Contacts.Count > 0 ? 1 : 0;
            int leftCount = Contacts.Count;
            rig.bodies[FootIndex(1)].contact.AppendSupportPoints(Contacts);
            if (Contacts.Count > leftCount) SupportMask |= 2;

            Center = rig.CenterOfMass;
            Velocity = Vector3.zero;
            foreach (var body in rig.bodies) Velocity += body.rigidbody.mass * body.rigidbody.velocity;
            Velocity /= rig.definition.TotalMass;
            BuildSupportHull();
            if (stepHeading.sqrMagnitude > 0f)
                SignedFootGap = FootGap(stepHeading);
        }

        public void Tick(Vector3 heading, float speed, float dt, Vector3 adjustment, bool allowCorrection)
        {
            Vector3 lateral = Vector3.Cross(Vector3.up, heading);
            float horizon = SwingFoot < 0 ? .27f : Mathf.Clamp(Remaining, .06f, .32f);
            Vector3 expected = Vector3.ProjectOnPlane(Center + Velocity * horizon, Vector3.up);
            float floor = Contacts.Count > 0 ? Contacts[0].y : Center.y - .8f;
            Predicted = new Vector3(expected.x, floor, expected.z);
            Margin = SupportDistance(Predicted);
            Vector3 velocityError = Vector3.ProjectOnPlane(Velocity, Vector3.up) - heading * speed;
            float forwardSpeed = Vector3.Dot(Velocity, heading);
            bool foreAftSlip = forwardSpeed > speed + .42f || forwardSpeed < -.24f;
            bool threatened = allowCorrection && SupportMask != 0 && Margin > .085f &&
                (Mathf.Abs(Vector3.Dot(velocityError, lateral)) > .24f || foreAftSlip);
            settle = Mathf.Max(0f, settle - dt);
            retargetDelay -= dt;

            if (SwingFoot < 0)
            {
                Phase = Remaining = 0f;
                if (SupportMask == 0 || settle > 0f || (speed < .06f && !threatened))
                {
                    PreparingFoot = -1;
                    preparation = 0f;
                    return;
                }
                int side = Supported(0) && !Supported(1) ? 1 : Supported(1) && !Supported(0) ? 0 : nextFoot;
                if (threatened && SupportMask == 3 && Mathf.Abs(Vector3.Dot(velocityError, lateral)) > .24f)
                    side = Vector3.Dot(velocityError, lateral) > 0f ? 1 : 0;

                if (SupportMask == 3 && !threatened)
                {
                    if (PreparingFoot != side) preparation = 0f;
                    PreparingFoot = side;
                    preparation += dt;
                    if (preparation < SupportTransferSeconds)
                    {
                        Reason = "Shifting weight to stance foot";
                        return;
                    }
                }
                PreparingFoot = -1;
                preparation = 0f;
                Vector3 root = rig.Pelvis.position;
                var ankle = rig.bodies[FootIndex(side)].rigidbody;
                Nominal = root + heading * Mathf.Clamp(speed * .40f * PlannedLeadScale, .10f, .28f) + (side == 0 ? -.13f : .13f) * lateral;
                Nominal.y = ankle.position.y - .1f;
                if (!Plan(side, heading, velocityError, threatened, adjustment, out var landing))
                {
                    Reason = "Waiting for reachable footing";
                    return;
                }
                SwingFoot = side;
                Correcting = threatened;
                leftSupport = !Supported(side);
                stepHeading = heading;
                startGap = FootGap(heading);
                intendedGap = Mathf.Max(.055f, speed * .39f);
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
                LastFoot = SwingFoot;
                nextFoot = 1 - SwingFoot;
                Landings++;
                LastLandingWasRecovery = Correcting;
                if (Correcting) RecoveryLandings++;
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

            if (threatened && retargetDelay <= 0f && Remaining > .085f &&
                (Vector3.ProjectOnPlane(Predicted - Target, Vector3.up).magnitude > .16f) &&
                Plan(SwingFoot, heading, velocityError, true, adjustment, out var revised) &&
                Vector3.Distance(revised, Target) > .065f)
            {
                Correcting = true;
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

        float FootGap(Vector3 heading) => Vector3.Dot(FootCenter(0) - FootCenter(1), heading);

        void RecordPlacement(Vector3 heading, float speed)
        {
            const float tolerance = .018f;
            SignedFootGap = FootGap(stepHeading);
            LeadingFoot = Mathf.Abs(SignedFootGap) <= tolerance ? -1 : SignedFootGap > 0f ? 0 : 1;
            LastSwapQuality = 0f;
            if (Correcting || speed < .12f || Vector3.Dot(stepHeading, heading) < .88f)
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
            Vector3 position = Vector3.Lerp(from, Target + Vector3.up * .086f, blend);
            position += initialVelocity * (duration * t * (1f - t) * (1f - t));
            // Reach obstacle clearance before the foot crosses its near edge.
            float lift = Mathf.SmoothStep(0f, 1f, Mathf.Min(t * 4f, (1f - t) * 4f));
            position.y += lift * Mathf.Max(.09f, apex + .10f - Mathf.Min(from.y, Target.y + .10f));
            return position;
        }

        bool Plan(int side, Vector3 heading, Vector3 disturbance, bool recover, Vector3 adjustment, out Vector3 final)
        {
            Candidates.Clear();
            Vector3 right = Vector3.Cross(Vector3.up, heading);
            Vector3 bias = recover ? Vector3.ClampMagnitude(disturbance * .32f, .27f) : Vector3.zero;
            Vector3 goal = Nominal + bias;
            float best = float.PositiveInfinity;
            final = Selected = Nominal;
            foreach (float front in Forward)
            foreach (float across in Lateral)
            {
                Vector3 point = goal + front * heading + across * right;
                if (!Valid(side, point, heading, out var landing, out string reason))
                {
                    Candidates.Add((point, reason));
                    continue;
                }

                Candidates.Add((landing, null));
                float score = (landing - goal).sqrMagnitude + Mathf.Abs(landing.y - Nominal.y) * .09f;
                if (score >= best) continue;
                best = score;
                Selected = landing;
            }

            final = Selected;
            if (best == float.PositiveInfinity) return false;
            if (recover)
            {
                Vector3 offset = .10f * (adjustment.x * heading + adjustment.z * right);
                if (Valid(side, Selected + offset, heading, out var adjusted, out _)) final = adjusted;
            }
            Reason = recover ? "Predicted support loss, adjusted landing" : "Nominal alternating step";
            return true;
        }

        bool Valid(int side, Vector3 point, Vector3 heading, out Vector3 landing, out string reason)
        {
            if (!terrain.FitsFoot(point, heading, out landing, out reason)) return false;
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
            float separation = Vector3.Dot(landing - other, Vector3.Cross(Vector3.up, heading)) * (side == 0 ? -1f : 1f);
            if (separation >= .085f) return true;
            reason = "Crosses support leg";
            return false;
        }

        void BeginArc(Rigidbody ankle, Vector3 landing, float seconds, float timing)
        {
            from = SwingPosition = ankle.position;
            initialVelocity = Vector3.ClampMagnitude(ankle.velocity, 2f);
            Target = landing;
            duration = Mathf.Clamp(seconds + (Correcting ? .07f * timing : 0f), .14f, .48f);
            Remaining = duration;
            elapsed = Phase = touchdownTime = 0f;
            retargetDelay = .12f;
            apex = terrain.Clearance(from - Vector3.up * .10f, Target);
        }

        public void WritePose(Vector3[] angles, Vector3 heading, float speed)
        {
            Array.Copy(rig.standingPose.jointAngles, angles, angles.Length);
            for (int side = 0; side < 2; side++)
            {
                int index = FootIndex(side);
                if (side == SwingFoot)
                    SolveLeg(index, SwingPosition, angles, heading);
                else if (Supported(side) && (SwingFoot >= 0 || speed > .04f))
                {
                    Vector3 ankle = rig.bodies[index].rigidbody.position;
                    float desiredHeight = ankle.y + restingHipHeight - .10f;
                    float extension = Mathf.Clamp(.65f * (desiredHeight - rig.Pelvis.position.y), 0f, .115f);
                    Vector3 loadTarget = ankle - Vector3.up * extension;
                    SolveLeg(index, loadTarget, angles, heading);
                    for (int joint = index - 2; joint <= index; joint++)
                        angles[joint] = Vector3.Lerp(angles[joint], rig.standingPose.jointAngles[joint], .40f);
                }
            }
        }

        void SolveLeg(int foot, Vector3 target, Vector3[] angles, Vector3 heading)
        {
            int thigh = foot - 2;
            var hip = rig.definition.bodies[thigh];
            var knee = rig.definition.bodies[thigh + 1];
            var ankleDefinition = rig.definition.bodies[foot];
            Vector3 reach = Quaternion.Inverse(rig.Pelvis.rotation) * (target - rig.Pelvis.position) - hip.connectedAnchor;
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

            for (int pass = 0; pass < 2; pass++)
            {
                for (int joint = foot - 1; joint >= thigh; joint--)
                {
                    var definition = rig.definition.bodies[joint];
                    for (int axis = 0; axis < 3; axis++)
                    {
                        if (definition.activeAxes[axis] == 0) continue;
                        Vector3 current = AnklePosition(foot, angles);
                        Vector3 original = angles[joint];
                        Vector3 probe = original;
                        probe[axis] += original[axis] >= definition.maximumAngles[axis] - .5f ? -.5f : .5f;
                        angles[joint] = probe;
                        Vector3 derivative = (AnklePosition(foot, angles) - current) / (probe[axis] - original[axis]);
                        float change = Vector3.Dot(derivative, target - current) / Mathf.Max(derivative.sqrMagnitude, .000006f);
                        original[axis] += Mathf.Clamp(change, -20f, 20f);
                        angles[joint] = definition.ClampAngles(original);
                    }
                }
            }
            AnklePosition(foot, angles);
            var ankle = rig.definition.bodies[foot];
            Quaternion relative = Quaternion.Inverse(rotations[foot - 1]) * Quaternion.LookRotation(heading);
            Vector3 rotation = (Quaternion.Inverse(ankle.JointFrame) * relative * ankle.JointFrame).eulerAngles;
            angles[foot] = ankle.ClampAngles(new Vector3(Mathf.DeltaAngle(0f, rotation.x), 0f, Mathf.DeltaAngle(0f, rotation.z)));
        }

        Vector3 AnklePosition(int foot, Vector3[] angles)
        {
            positions[0] = rig.Pelvis.position;
            rotations[0] = rig.Pelvis.rotation;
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
