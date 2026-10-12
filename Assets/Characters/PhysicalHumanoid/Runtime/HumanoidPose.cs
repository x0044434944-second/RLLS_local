using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [CreateAssetMenu(menuName = "RL Humanoid/Pose")]
    public sealed class HumanoidPose : ScriptableObject
    {
        public Vector3[] jointAngles = new Vector3[HumanoidDefinition.BodyCount];
        public Vector3 pelvisOffset;
        public Quaternion pelvisRotation = Quaternion.identity;
    }
}
