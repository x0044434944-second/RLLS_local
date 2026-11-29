using System;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [Serializable]
    public sealed class RecoverForceLimit
    {
        [Min(0f)] public float force;
        [Min(0f)] public float torque;
        [Min(0f)] public float forceRate = 800f;
        [Min(0f)] public float torqueRate = 600f;
        public RecoverForceLimit(float force, float torque) { this.force = force; this.torque = torque; }
    }

    public sealed class RecoverForces
    {
        public readonly Vector3[] Force = new Vector3[4];
        public readonly Vector3[] Torque = new Vector3[4];
        public readonly bool[] Limited = new bool[4];
        public float Boost { get; set; }
        readonly PhysicalHumanoidRig rig;
        readonly TorsoResidualController chest;

        public RecoverForces(PhysicalHumanoidRig rig, TorsoResidualController chest)
        {
            this.rig = rig;
            this.chest = chest;
        }

        public void Apply(RecoverStepPlanner step, Vector3 heading, float speed, float dt, float[] action,
            RecoverForceLimit pelvisLimit, RecoverForceLimit leftLimit, RecoverForceLimit rightLimit, RecoverBodyBalance balance)
        {
            float chestResidual = Mathf.Lerp(1f, .28f, Mathf.InverseLerp(1.1f, 4f, balance.CounterTargetDegrees));
            chest.SetRequest(action[32] * chestResidual, action[33] * chestResidual);
            chest.Apply(dt, balance.ChestUp, balance.ChestRate);
            Force[0] = chest.AppliedForce;
            Torque[0] = chest.AppliedTorque;
            Limited[0] = chest.Saturation > 0f || Torque[0].magnitude >= chest.maximumTorque * .98f;

            var pelvis = rig.Pelvis;
            bool supported = step.SupportMask != 0;
            Vector3 speedError = heading * speed - Vector3.ProjectOnPlane(step.Velocity, Vector3.up);
            int stance = step.SwingFoot >= 0 ? 1 - step.SwingFoot : step.PreparingFoot >= 0 ? 1 - step.PreparingFoot : -1;
            if (stance >= 0 && step.Supported(stance))
            {
                Vector3 right = Vector3.Cross(Vector3.up, heading);
                Vector3 stancePoint = rig.bodies[RecoverStepPlanner.FootIndex(stance)].rigidbody.position;
                float lateralOffset = Vector3.Dot(stancePoint - step.Center, right);
                float lateralVelocity = Vector3.Dot(step.Velocity, right);
                float supportCorrection = 6f * lateralOffset - 1.4f * lateralVelocity;
                speedError += right * Mathf.Clamp(supportCorrection, -.9f, .9f);
            }
            Vector3 tilt = Vector3.Cross(pelvis.rotation * Vector3.up, (Vector3.up + heading * speed * .10f).normalized);
            float yaw = Vector3.SignedAngle(pelvis.rotation * Vector3.forward, heading, Vector3.up);
            Vector3 pelvisTorque = 150f * tilt - pelvis.angularVelocity * 17f + Vector3.up * (.9f * yaw);
            Vector3 pelvisForce = speedError * (step.Correcting ? 26f : 48f) + pelvis.rotation * Residual(action, 34) * pelvisLimit.force * .55f;
            pelvisForce += balance.HipForce;
            pelvisForce.y = Mathf.Clamp(pelvisForce.y, -pelvisLimit.force * .15f, pelvisLimit.force * .15f);
            ApplyLimit(1, supported ? pelvisForce : Vector3.zero,
                pelvisTorque + pelvis.rotation * Residual(action, 37) * pelvisLimit.torque * .6f, pelvisLimit, dt, supported,
                limitForceScale: 1f + Boost * .15f);
            pelvis.AddForce(Force[1], ForceMode.Force);
            pelvis.AddTorque(Torque[1], ForceMode.Force);

            ApplyAnkle(0, step, speedError, action, leftLimit, dt);
            ApplyAnkle(1, step, speedError, action, rightLimit, dt);
        }

        void ApplyAnkle(int side, RecoverStepPlanner step, Vector3 speedError, float[] action,
            RecoverForceLimit limit, float dt)
        {
            int index = RecoverStepPlanner.FootIndex(side);
            int slot = 2 + side;
            int offset = 40 + 5 * side;
            var foot = rig.bodies[index].rigidbody;
            var shin = rig.bodies[index - 1].rigidbody;
            var definition = rig.definition.bodies[index];
            Quaternion basis = shin.rotation * definition.JointFrame;
            Vector3 desired = Vector3.Cross(Vector3.up, speedError) * 16f +
                Vector3.Cross(foot.rotation * Vector3.up, Vector3.up) * 26f -
                (foot.angularVelocity - shin.angularVelocity) * 2.5f;
            Vector3 axes = Quaternion.Inverse(basis) * desired;
            axes.y = 0f;
            axes.x += action[offset] * limit.torque * .55f;
            axes.z += action[offset + 1] * limit.torque * .55f;
            bool supported = step.Supported(side) && step.SwingFoot != side;
            Vector3 force = foot.rotation * Residual(action, offset + 2) * limit.force * .55f;
            force.y = Mathf.Clamp(force.y, -limit.force * .25f, limit.force * .25f);
            ApplyLimit(slot, supported ? force : Vector3.zero, supported ? basis * axes : Vector3.zero, limit, dt, supported,
                limitTorqueScale: 1f + Boost * .125f);
            if (!supported) return;

            Vector3 localTorque = Quaternion.Inverse(basis) * Torque[slot];
            localTorque.y = 0f;
            Torque[slot] = basis * localTorque;
            foot.AddTorque(Torque[slot], ForceMode.Force);
            shin.AddTorque(-Torque[slot], ForceMode.Force);
            foot.AddForceAtPosition(Force[slot], foot.transform.TransformPoint(definition.anchor), ForceMode.Force);
        }

        void ApplyLimit(int slot, Vector3 force, Vector3 torque, RecoverForceLimit limit, float dt, bool supported,
            float limitForceScale = 1f, float limitTorqueScale = 1f)
        {
            float maxForce = limit.force * limitForceScale;
            float maxTorque = limit.torque * limitTorqueScale;
            Limited[slot] = force.magnitude > maxForce || torque.magnitude > maxTorque;
            Force[slot] = supported ? Vector3.MoveTowards(Force[slot],
                Vector3.ClampMagnitude(force, maxForce), limit.forceRate * dt) : Vector3.zero;
            Torque[slot] = Vector3.MoveTowards(Torque[slot], Vector3.ClampMagnitude(torque, maxTorque), limit.torqueRate * dt);
            if (!supported && slot >= 2) Torque[slot] = Vector3.zero;
        }

        static Vector3 Residual(float[] action, int start) => new Vector3(action[start], action[start + 1], action[start + 2]);

        public void Reset()
        {
            chest.ResetAssistance();
            Array.Clear(Force, 0, Force.Length);
            Array.Clear(Torque, 0, Torque.Length);
            Array.Clear(Limited, 0, Limited.Length);
        }
    }
}
