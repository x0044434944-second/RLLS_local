using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class HumanoidResetter : MonoBehaviour
    {
        public void ResetCharacter() => GetComponent<PhysicalHumanoidRig>().ResetToPose();
    }
}
