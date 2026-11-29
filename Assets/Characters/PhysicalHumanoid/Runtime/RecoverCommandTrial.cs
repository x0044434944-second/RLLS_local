using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class RecoverCommandTrial
    {
        public enum Kind { Stop, Left, Right, Reverse, CameraTurn, Reversal, Restart, Diagonal }

        public Kind Scenario { get; }
        public bool Completed { get; private set; }
        public float CompletionTime { get; private set; }
        public float TargetStartsAt { get; }
        readonly float changeAt, side, difficulty;
        Vector3 start;
        bool measuring;
        float stableSeconds;

        public RecoverCommandTrial(Kind scenario, float changeAt, float side, float difficulty)
        {
            Scenario = scenario;
            this.changeAt = changeAt;
            this.side = side;
            this.difficulty = difficulty;
            TargetStartsAt = changeAt + (scenario == Kind.Reversal || scenario == Kind.Restart ? .35f : 0f);
        }

        public Vector3 Intent(float time)
        {
            Vector2 move = Vector2.up;
            float cameraYaw = 0f;
            if (time >= changeAt)
            {
                switch (Scenario)
                {
                    case Kind.Stop: move = Vector2.zero; break;
                    case Kind.Left: move = new Vector2(-difficulty, 1f - difficulty); break;
                    case Kind.Right: move = new Vector2(difficulty, 1f - difficulty); break;
                    case Kind.Reverse: move = Vector2.down; break;
                    case Kind.CameraTurn: cameraYaw = 90f * side * difficulty; break;
                    case Kind.Reversal:
                        move = new Vector2(time < TargetStartsAt ? side : -side, 0f);
                        break;
                    case Kind.Restart: move = time < TargetStartsAt ? Vector2.zero : Vector2.up; break;
                    case Kind.Diagonal: move = new Vector2(side, 1f); break;
                }
            }

            return RecoverLocomotion.ResolveMove(move, Quaternion.Euler(0f, cameraYaw, 0f) * Vector3.forward);
        }

        public bool Observe(float time, float dt, Vector3 desired, Vector3 position, Vector3 forward,
            Vector3 velocity, bool supported)
        {
            if (time < TargetStartsAt || Completed) return false;
            if (!measuring)
            {
                start = position;
                measuring = true;
            }

            bool onTask = Scenario == Kind.Stop
                ? velocity.magnitude < .16f && Vector3.Distance(position, start) < .6f
                : Vector3.Angle(forward, desired) < 28f &&
                    Vector3.Dot(position - start, desired.normalized) >= .32f &&
                    Vector3.Dot(velocity, desired.normalized) > .12f;
            stableSeconds = supported && onTask ? stableSeconds + dt : 0f;
            if (stableSeconds < .20f) return false;
            Completed = true;
            CompletionTime = time - TargetStartsAt;
            return true;
        }
    }
}
