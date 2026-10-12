using System;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [Serializable]
    public sealed class StepFootState
    {
        public bool wasGrounded, swinging, rejected;
        public float landTime, airTime, maximumClearance, supportedTime;
        public Vector3 takeoff, rootTakeoff, direction = Vector3.forward;
        public float travel, rootTravel;
    }

    // Counts physical lift-and-land events, independently of reference animation phase.
    public sealed class AlternatingStepTracker
    {
        public readonly StepFootState[] feet = { new StepFootState(), new StepFootState() };
        public int Leader { get; private set; } = -1;
        public int ValidSteps { get; private set; }
        public int InvalidLandings { get; private set; }
        public int JumpEvents { get; private set; }
        public float ValidDistance { get; private set; }
        public float Age { get; private set; }
        public float Separation { get; private set; }
        public float BothAirTime { get; private set; }
        public float LastStepLength { get; private set; }
        public int LastEventFoot { get; private set; } = -1;
        bool jumpLatched;
        public float separationThreshold = 0.10f, minimumTravel = 0.12f, minimumRootTravel = 0.05f;
        public float minimumClearance = 0.025f, landingSeconds = 0.04f, cooldown = 0.18f;

        public void Reset(Vector3 left, Vector3 right, Vector3 forward)
        {
            Leader = -1; ValidSteps = InvalidLandings = JumpEvents = 0;
            ValidDistance = BothAirTime = LastStepLength = 0f; Age = 10f; LastEventFoot = -1; jumpLatched = false;
            Separation = Vector3.Dot(left - right, forward);
            if (Mathf.Abs(Separation) >= separationThreshold) Leader = Separation > 0f ? 0 : 1;
            for (int i = 0; i < 2; i++) feet[i] = new StepFootState();
        }

        public bool Tick(float dt, Vector3 root, Vector3 forward, Vector3 left, Vector3 right,
            bool leftGrounded, bool rightGrounded, float leftClearance, float rightClearance)
        {
            Age += dt; LastEventFoot = -1; bool eventRaised = false;
            Separation = Vector3.Dot(left - right, forward);
            if (!leftGrounded && !rightGrounded) BothAirTime += dt;
            else { BothAirTime = 0f; jumpLatched = false; }
            if (BothAirTime > 0.08f)
            {
                if (!jumpLatched) { JumpEvents++; jumpLatched = true; }
                foreach (var state in feet) if (state.swinging) state.rejected = true;
            }
            for (int i = 0; i < 2; i++)
            {
                var s = feet[i]; bool grounded = i == 0 ? leftGrounded : rightGrounded;
                bool otherGrounded = i == 0 ? rightGrounded : leftGrounded;
                Vector3 position = i == 0 ? left : right; float clearance = i == 0 ? leftClearance : rightClearance;
                if (s.wasGrounded && !grounded)
                {
                    s.swinging = true; s.rejected = false; s.takeoff = position; s.rootTakeoff = root;
                    s.direction = Vector3.ProjectOnPlane(forward, Vector3.up).normalized;
                    s.airTime = s.supportedTime = s.maximumClearance = s.landTime = 0f;
                }
                if (s.swinging)
                {
                    s.travel = Vector3.Dot(position - s.takeoff, s.direction);
                    s.rootTravel = Vector3.Dot(root - s.rootTakeoff, s.direction);
                    if (!grounded)
                    {
                        s.airTime += dt; s.landTime = 0f;
                        if (otherGrounded) s.supportedTime += dt;
                        s.maximumClearance = Mathf.Max(s.maximumClearance, clearance);
                    }
                    else
                    {
                        s.landTime += dt;
                        if (s.landTime + 0.00001f >= landingSeconds)
                        {
                            float ordered = Vector3.Dot(left - right, s.direction) * (i == 0 ? 1f : -1f);
                            bool valid = !s.rejected && s.airTime >= 0.06f && s.maximumClearance >= minimumClearance
                                && s.supportedTime >= s.airTime * 0.6f && s.travel >= minimumTravel
                                && s.rootTravel >= minimumRootTravel && ordered >= separationThreshold;
                            if (valid && Leader == -1) Leader = i; // Establish a baseline without awarding a step.
                            else if (valid && Leader != i && Age >= cooldown)
                            {
                                Leader = i; ValidSteps++; LastEventFoot = i; LastStepLength = s.travel;
                                ValidDistance += Mathf.Min(s.rootTravel, 0.7f); Age = 0f; eventRaised = true;
                            }
                            else InvalidLandings++;
                            s.swinging = false;
                        }
                    }
                }
                s.wasGrounded = grounded;
            }
            return eventRaised;
        }
    }
}
