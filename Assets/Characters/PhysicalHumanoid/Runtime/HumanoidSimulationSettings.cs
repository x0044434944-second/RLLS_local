using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class HumanoidSimulationSettings : MonoBehaviour
    {
        [Min(0.001f)] public float fixedTimestep = 0.01f;
        float previous;
        bool applied;
        void OnEnable()
        {
            if (!Application.isPlaying) return;
            previous = Time.fixedDeltaTime;
            Time.fixedDeltaTime = fixedTimestep;
            applied = true;
        }
        void OnDisable() { if (applied) Time.fixedDeltaTime = previous; applied = false; }
    }
}
