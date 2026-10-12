using System.Collections.Generic;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [DisallowMultipleComponent]
    public sealed class BodyContactSensor : MonoBehaviour
    {
        public PhysicalHumanoidRig owner;
        public int bodyIndex;
        public int ExternalContactEvents { get; private set; }
        public float LastImpulse { get; private set; }
        public bool IsGrounded
        {
            get { foreach (var c in contacts.Values) if (c) return true; return false; }
        }
        public bool HasExternalContact => contacts.Count > 0;
        readonly Dictionary<int, bool> contacts = new Dictionary<int, bool>();

        void OnCollisionEnter(Collision collision) { UpdateContact(collision); ExternalContactEvents++; }
        void OnCollisionStay(Collision collision) => UpdateContact(collision);
        void OnCollisionExit(Collision collision) => contacts.Remove(collision.collider.GetInstanceID());

        void UpdateContact(Collision collision)
        {
            if (collision.collider.GetComponentInParent<PhysicalHumanoidRig>() == owner) return;
            bool ground = collision.collider.GetComponentInParent<GroundSurface>() != null;
            bool support = false;
            for (int i = 0; i < collision.contactCount; i++) if (collision.GetContact(i).normal.y > 0.35f) support = true;
            contacts[collision.collider.GetInstanceID()] = ground && support;
            LastImpulse = collision.impulse.magnitude;
        }

        public void ClearContacts() { contacts.Clear(); LastImpulse = 0f; ExternalContactEvents = 0; }
    }
}
