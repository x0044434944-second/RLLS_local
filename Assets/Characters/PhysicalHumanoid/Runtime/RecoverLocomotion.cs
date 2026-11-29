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

        public static Vector3 ResolveMove(Vector2 move, Vector3 cameraForward)
        {
            Vector3 forward = Vector3.ProjectOnPlane(cameraForward, Vector3.up).normalized;
            return Vector3.ClampMagnitude(Vector3.Cross(Vector3.up, forward) * move.x + forward * move.y, 1f);
        }

        public void Tick(Vector3 intent, float measuredSpeed, bool supported, float dt)
        {
            bool wantsWalk = intent.sqrMagnitude > .01f;
            if (wantsWalk)
            {
                if (State == Mode.Idle) LastTransition = StartWalking;
                State = Mode.Walk;
                float error = Vector3.SignedAngle(Heading, intent, Vector3.up);
                Heading = Quaternion.AngleAxis(Mathf.Clamp(error, -100f * dt, 100f * dt), Vector3.up) * Heading;
            }
            else if (State == Mode.Walk && supported && Speed < .03f && measuredSpeed < .2f)
            {
                State = Mode.Idle;
                LastTransition = StopWalking;
            }

            float alignment = wantsWalk ? Mathf.Clamp01((Vector3.Dot(Heading, intent.normalized) + .05f) / 1.05f) : 0f;
            Speed = Mathf.MoveTowards(Speed, CruiseSpeed * alignment * Mathf.Clamp01(intent.magnitude), dt * 1.5f);
        }
    }
}
