using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class RecoverLocomotion
    {
        public enum Mode { Idle, Walk }
        public const string StartWalking = "Movement requested";
        public const string StopWalking = "Supported and slowed";
        public Mode State { get; private set; }
        public string LastTransition { get; private set; } = "Initialized";
        public Vector3 Heading { get; private set; } = Vector3.forward;
        public float CruiseSpeed { get; set; } = .65f;
        public float Speed { get; private set; }
        public bool LargeTurn { get; private set; }
        public bool FirstTurnStep { get; private set; }
        public int LastLargeTurnLandings { get; private set; } = -1;
        public Vector3 MoveIntent { get; private set; }
        Vector3 turnGoal, intermediateHeading;
        int turnStartLandings;

        public static Vector3 ResolveMove(Vector2 move, Vector3 cameraForward)
        {
            Vector3 forward = Vector3.ProjectOnPlane(cameraForward, Vector3.up).normalized;
            return Vector3.ClampMagnitude(Vector3.Cross(Vector3.up, forward) * move.x + forward * move.y, 1f);
        }

        public void Tick(Vector3 intent, float measuredSpeed, bool supported, float dt,
            Vector3 bodyForward, int landings, bool planTurns, bool longStride = false)
        {
            bool wantsWalk = intent.sqrMagnitude > .01f;
            Vector3 bodyHeading = Vector3.ProjectOnPlane(bodyForward, Vector3.up).normalized;
            UpdateTurn(intent, bodyHeading, landings, planTurns && wantsWalk);
            MoveIntent = FirstTurnStep ? intermediateHeading * intent.magnitude : intent;
            if (wantsWalk)
            {
                if (State == Mode.Idle) LastTransition = StartWalking;
                State = Mode.Walk;
                float error = Vector3.SignedAngle(Heading, MoveIntent, Vector3.up);
                float maxTurn = (LargeTurn && longStride ? 52f : 100f) * dt;
                Heading = Quaternion.AngleAxis(Mathf.Clamp(error, -maxTurn, maxTurn), Vector3.up) * Heading;
            }
            else if (State == Mode.Walk && supported && Speed < .03f && measuredSpeed < .2f)
            {
                State = Mode.Idle;
                LastTransition = StopWalking;
            }

            float alignment = wantsWalk ? Mathf.Clamp01((Vector3.Dot(Heading, MoveIntent.normalized) + .05f) / 1.05f) : 0f;
            float bodyAngle = Vector3.Angle(bodyHeading, MoveIntent);
            float pace = LargeTurn ? Mathf.Lerp(.40f, .74f, Mathf.InverseLerp(85f, 32f, bodyAngle)) : 1f;
            Speed = Mathf.MoveTowards(Speed, CruiseSpeed * alignment * pace * Mathf.Clamp01(intent.magnitude), dt * 1.5f);

        }

        void UpdateTurn(Vector3 intent, Vector3 bodyHeading, int landings, bool planTurns)
        {
            float remaining = Vector3.Angle(bodyHeading, intent);
            if (!planTurns || remaining <= 32f)
            {
                if (planTurns && LargeTurn) LastLargeTurnLandings = landings - turnStartLandings;
                LargeTurn = FirstTurnStep = false;
                return;
            }

            if (!LargeTurn || Vector3.Angle(turnGoal, intent) > 25f)
            {
                LargeTurn = FirstTurnStep = remaining > 105f;
                if (!LargeTurn) return;
                LastLargeTurnLandings = -1;
                float side = Mathf.Sign(Vector3.SignedAngle(bodyHeading, intent, Vector3.up));
                intermediateHeading = Quaternion.AngleAxis(side * Mathf.Min(85f, remaining * .5f),
                    Vector3.up) * bodyHeading;
                turnGoal = intent;
                turnStartLandings = landings;
            }

            if (FirstTurnStep && landings > turnStartLandings && Vector3.Angle(bodyHeading, intermediateHeading) < 38f)
                FirstTurnStep = false;
        }
    }
}
