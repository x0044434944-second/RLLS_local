using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class ResidualWrenchAdapter : MonoBehaviour
    {
        public int bodyIndex;
        public float maximumForce = 100f;
        public float maximumTorque = 50f;
        public Vector3 localForce;
        public Vector3 localTorque;
        public float AppliedMagnitude { get; private set; }
        PhysicalHumanoidRig rig;

        public void ClearRequests() { localForce = Vector3.zero; localTorque = Vector3.zero; AppliedMagnitude = 0f; }

        void FixedUpdate()
        {
            if (rig == null) rig = GetComponent<PhysicalHumanoidRig>();
            if (!PhysicalHumanoidRig.Finite(localForce) || !PhysicalHumanoidRig.Finite(localTorque)) { ClearRequests(); return; }
            var rb = rig.bodies[Mathf.Clamp(bodyIndex, 0, rig.bodies.Length - 1)].rigidbody;
            Vector3 force = Vector3.ClampMagnitude(localForce, Mathf.Max(maximumForce, 0f));
            Vector3 torque = Vector3.ClampMagnitude(localTorque, Mathf.Max(maximumTorque, 0f));
            rb.AddRelativeForce(force, ForceMode.Force);
            rb.AddRelativeTorque(torque, ForceMode.Force);
            AppliedMagnitude = force.magnitude + torque.magnitude;
        }
    }
}
