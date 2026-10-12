using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class ReferencePoseSampler : MonoBehaviour
    {
        public GameObject referenceModel;
        public Transform[] referenceBones = new Transform[HumanoidDefinition.BodyCount];
        public AnimationClip idleClip;
        [Tooltip("The imported Idle is not a seamless loop. Static StandingPose is the training default.")]
        public bool useIdleReference;
        public float Phase { get; private set; }
        public Vector3[] TargetAngles { get; private set; } = new Vector3[HumanoidDefinition.BodyCount];
        PhysicalHumanoidRig rig;

        void Awake() => ResetReference();

        public void ResetReference()
        {
            if (rig == null) rig = GetComponent<PhysicalHumanoidRig>();
            Phase = 0f;
            System.Array.Copy(rig.standingPose.jointAngles, TargetAngles, TargetAngles.Length);
        }

        public void SampleReference(float elapsed)
        {
            if (rig == null) rig = GetComponent<PhysicalHumanoidRig>();
            if (!useIdleReference || idleClip == null || referenceModel == null)
            {
                Phase = 0f;
                System.Array.Copy(rig.standingPose.jointAngles, TargetAngles, TargetAngles.Length);
                return;
            }
            float time = Mathf.Clamp(elapsed, 0f, idleClip.length);
            Phase = time / Mathf.Max(idleClip.length, 0.001f);
            idleClip.SampleAnimation(referenceModel, time);
            for (int i = 1; i < rig.bodies.Length; i++)
            {
                var d = rig.definition.bodies[i];
                var parent = rig.definition.bodies[d.parent];
                Quaternion childRotation = referenceBones[i].rotation * Quaternion.Inverse(d.boneBindRotation);
                Quaternion parentRotation = referenceBones[d.parent].rotation * Quaternion.Inverse(parent.boneBindRotation);
                Quaternion relative = Quaternion.Inverse(parentRotation) * childRotation;
                Quaternion frame = d.JointFrame;
                Vector3 angles = (Quaternion.Inverse(frame) * relative * frame).eulerAngles;
                for (int a = 0; a < 3; a++) angles[a] = Mathf.DeltaAngle(0f, angles[a]);
                TargetAngles[i] = d.ClampAngles(angles);
            }
        }
    }
}
