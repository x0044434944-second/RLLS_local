using System;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [Serializable]
    public sealed class BonePhysicsBinding
    {
        public Transform bone;
        public int body;
        public Vector3 localPosition;
        public Quaternion localRotation = Quaternion.identity;
        public int secondaryBody = -1;
        public Vector3 secondaryPosition;
        public Quaternion secondaryRotation = Quaternion.identity;
        public float blend;
    }

    [RequireComponent(typeof(PhysicalHumanoidRig))]
    public sealed class PhysicsToSkeleton : MonoBehaviour
    {
        public BonePhysicsBinding[] bindings;
        PhysicalHumanoidRig rig;

        void LateUpdate() => SyncSkeleton();

        public void SyncSkeleton()
        {
            if (rig == null) rig = GetComponent<PhysicalHumanoidRig>();
            if (bindings == null) return;
            foreach (var binding in bindings)
            {
                var rb = rig.bodies[binding.body].rigidbody;
                Vector3 position = rb.position + rb.rotation * binding.localPosition;
                Quaternion rotation = rb.rotation * binding.localRotation;
                if (binding.secondaryBody >= 0)
                {
                    var other = rig.bodies[binding.secondaryBody].rigidbody;
                    position = Vector3.Lerp(position, other.position + other.rotation * binding.secondaryPosition, binding.blend);
                    rotation = Quaternion.Slerp(rotation, other.rotation * binding.secondaryRotation, binding.blend);
                }
                binding.bone.SetPositionAndRotation(position, rotation);
            }
        }
    }
}
