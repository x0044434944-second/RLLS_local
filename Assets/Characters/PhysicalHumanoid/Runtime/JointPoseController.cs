using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class JointPoseController : MonoBehaviour
    {
        public bool allowUpperBodyActions;
        [Range(0f, 1f)] public float actionRange = 0.35f;
        public float[] actionRangeByBody = new float[0];
        public float[] LastActions { get; private set; } = new float[HumanoidDefinition.ActionCount];
        public Vector3[] TargetAngles { get; private set; } = new Vector3[HumanoidDefinition.BodyCount];
        public int RejectedNonFiniteActions { get; private set; }
        PhysicalHumanoidRig rig;

        void Awake() { rig = GetComponent<PhysicalHumanoidRig>(); ResetTargets(rig.standingPose); }

        public void ResetTargets(HumanoidPose pose)
        {
            if (rig == null) rig = GetComponent<PhysicalHumanoidRig>();
            for (int i = 0; i < TargetAngles.Length; i++) TargetAngles[i] = pose.jointAngles[i];
            System.Array.Clear(LastActions, 0, LastActions.Length);
            RejectedNonFiniteActions = 0;
        }

        public void SetActions(float[] actions, Vector3[] referenceAngles, int terrainSwingFoot = -1,
            float terrainResidualScale = 1f, float torsoResidualScale = 1f)
        {
            if (actions.Length != LastActions.Length) throw new System.ArgumentException("Expected 32 continuous actions.");
            int slot = 0;
            for (int i = 0; i < rig.bodies.Length; i++)
            {
                var d = rig.definition.bodies[i];
                Vector3 angles = referenceAngles[i];
                for (int axis = 0; axis < 3; axis++)
                {
                    if (d.activeAxes[axis] == 0) continue;
                    float action = actions[slot];
                    if (!PhysicalHumanoidRig.Finite(action)) { action = 0f; RejectedNonFiniteActions++; }
                    action = Mathf.Clamp(action, -1f, 1f);
                    bool fixedUpperBody = !allowUpperBodyActions && i >= 3 && i <= 9;
                    if (terrainSwingFoot >= 0 && i >= terrainSwingFoot - 2 && i <= terrainSwingFoot)
                        action *= terrainResidualScale;
                    if (i == 1 || i == 2) action *= torsoResidualScale;
                    LastActions[slot++] = fixedUpperBody ? 0f : action;
                    float range = actionRangeByBody != null && actionRangeByBody.Length == rig.bodies.Length ? actionRangeByBody[i] : actionRange;
                    float span = (d.maximumAngles[axis] - d.minimumAngles[axis]) * 0.5f * Mathf.Clamp01(range);
                    if (!fixedUpperBody) angles[axis] += action * span;
                }
                TargetAngles[i] = d.ClampAngles(angles);
            }
        }

        void FixedUpdate() => ApplyTargets();

        public void ApplyTargets()
        {
            if (rig == null) rig = GetComponent<PhysicalHumanoidRig>();
            for (int i = 1; i < rig.bodies.Length; i++)
            {
                var d = rig.definition.bodies[i];
                var joint = rig.bodies[i].joint;
                var frame = d.JointFrame;
                Quaternion desired = d.RelativeRotation(TargetAngles[i]);
                // Physics bodies share the identity relative orientation in the generated bind pose.
                joint.targetRotation = Quaternion.Inverse(frame) * Quaternion.Inverse(desired) * frame;
                joint.targetAngularVelocity = Vector3.zero;
            }
        }

        public float MeanPoseError(Vector3[] reference)
        {
            float error = 0f;
            for (int i = 1; i < rig.bodies.Length; i++)
            {
                var d = rig.definition.bodies[i];
                Quaternion actual = Quaternion.Inverse(rig.bodies[d.parent].rigidbody.rotation) * rig.bodies[i].rigidbody.rotation;
                error += Quaternion.Angle(actual, d.RelativeRotation(reference[i]));
            }
            return error / (rig.bodies.Length - 1);
        }
    }
}
