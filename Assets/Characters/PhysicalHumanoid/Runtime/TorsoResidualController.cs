using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [DefaultExecutionOrder(-20)]
    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class TorsoResidualController : MonoBehaviour
    {
        public Transform assistPoint;
        public float maximumForce = 800f, maximumTorque = 160f;
        public float stiffness = 500f, damping = 55f, residualForce = 180f, strength = 1f;
        public float smoothingSeconds = 0.04f;
        public Vector2 Request { get; private set; }
        public Vector3 AppliedForce { get; private set; }
        public Vector3 AppliedTorque { get; private set; }
        public Vector3 RequestedForce { get; private set; }
        public Vector3 RequestedTorque { get; private set; }
        public Vector3 NetForce => Vector3.zero;
        public float Saturation { get; private set; }
        public bool InvalidRequest { get; private set; }
        PhysicalHumanoidRig rig;
        Vector3 filtered;

        public void SetRequest(float x, float y)
        {
            if (!PhysicalHumanoidRig.Finite(x) || !PhysicalHumanoidRig.Finite(y)) { InvalidRequest = true; Request = Vector2.zero; }
            else Request = Vector2.ClampMagnitude(new Vector2(x, y), 1f);
        }
        public void ResetAssistance() { Request = Vector2.zero; filtered = AppliedForce = AppliedTorque = RequestedForce = RequestedTorque = Vector3.zero; Saturation = 0f; InvalidRequest = false; }
        void FixedUpdate() => Apply(Time.fixedDeltaTime);

        public void Apply(float dt) => Apply(dt, Vector3.up, Vector3.zero);

        public void Apply(float dt, Vector3 targetUp, Vector3 targetRate, float rescue = 0f)
        {
            if (rig == null) rig = GetComponent<PhysicalHumanoidRig>();
            var chest = rig.bodies[2].rigidbody;
            Vector3 r = chest.rotation * assistPoint.localPosition - chest.rotation * chest.centerOfMass;
            if (!rig.IsFinite() || rescue <= 0f && r.sqrMagnitude < .0064f)
            {
                AppliedForce = AppliedTorque = RequestedForce = RequestedTorque = Vector3.zero;
                return;
            }
            if (rescue > 0f && r.sqrMagnitude < .0256f)
                r = (r.sqrMagnitude > .0001f ? r.normalized : chest.rotation * Vector3.up) * .16f;
            float forceLimit = Mathf.Lerp(maximumForce, 1950f, rescue);
            float torqueLimit = Mathf.Lerp(maximumTorque, 300f, rescue);
            Vector3 up = chest.rotation * Vector3.up;
            Vector3 axis = Vector3.Cross(up, targetUp);
            float angle = Mathf.Acos(Mathf.Clamp(Vector3.Dot(up, targetUp), -1f, 1f));
            Vector3 error = axis.sqrMagnitude > 0.000001f ? axis.normalized * angle : Vector3.zero;
            Vector3 omega = Vector3.ProjectOnPlane(chest.angularVelocity - targetRate, r.normalized);
            Vector3 torque = error * Mathf.Lerp(stiffness, 420f, rescue) - omega * Mathf.Lerp(damping, 45f, rescue);
            if (rescue <= 0f) torque = Vector3.ClampMagnitude(torque, maximumTorque);
            Vector3 basisA = Vector3.ProjectOnPlane(chest.rotation * Vector3.right, r).normalized;
            Vector3 basisB = Vector3.Cross(r.normalized, basisA).normalized;
            Vector3 desired = Vector3.Cross(torque, r) / r.sqrMagnitude + residualForce * (Request.x * basisA + Request.y * basisB);
            RequestedForce = desired;
            RequestedTorque = Vector3.Cross(r, desired);
            float limit = torqueLimit / r.magnitude;
            Saturation = desired.magnitude >= Mathf.Min(forceLimit, limit) ? 1f : 0f;
            desired = Vector3.ClampMagnitude(desired, forceLimit);
            desired = Vector3.ClampMagnitude(desired, limit) * Mathf.Clamp01(strength);
            filtered = Vector3.Lerp(filtered, desired, 1f - Mathf.Exp(-dt / Mathf.Max(Mathf.Lerp(smoothingSeconds, .027f, rescue), .001f)));
            filtered = Vector3.ClampMagnitude(filtered, Mathf.Min(forceLimit, limit));
            AppliedForce = filtered; AppliedTorque = Vector3.Cross(r, filtered);
            // Equal and opposite forces on the same body: no translational propulsion or lift.
            chest.AddForceAtPosition(filtered, chest.worldCenterOfMass + r, ForceMode.Force);
            chest.AddForce(-filtered, ForceMode.Force);
        }
    }
}
