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
        public int BlockingTerrainContacts { get; private set; }
        public float LastImpulse { get; private set; }
        public bool IsGrounded
        {
            get
            {
                foreach (var contact in contacts.Values)
                    if (contact.Count > 0) return true;
                return false;
            }
        }

        public bool HasExternalContact => contacts.Count > 0;
        readonly Dictionary<int, List<Vector3>> contacts = new Dictionary<int, List<Vector3>>();
        readonly Stack<List<Vector3>> recycled = new Stack<List<Vector3>>();

        public void AppendSupportPoints(List<Vector3> points)
        {
            foreach (var contact in contacts.Values) points.AddRange(contact);
        }

        void OnCollisionEnter(Collision collision)
        {
            UpdateContact(collision);
            ExternalContactEvents++;
            if (bodyIndex < 10 || collision.collider.GetComponentInParent<RecoverTerrain>() == null) return;
            for (int i = 0; i < collision.contactCount; i++)
            {
                if (Mathf.Abs(collision.GetContact(i).normal.y) >= .35f) continue;
                BlockingTerrainContacts++;
                break;
            }
        }
        void OnCollisionStay(Collision collision) => UpdateContact(collision);

        void OnCollisionExit(Collision collision)
        {
            int id = collision.collider.GetInstanceID();
            if (!contacts.TryGetValue(id, out var points)) return;
            contacts.Remove(id);
            points.Clear();
            recycled.Push(points);
        }

        void UpdateContact(Collision collision)
        {
            if (collision.collider.GetComponentInParent<PhysicalHumanoidRig>() == owner) return;
            int id = collision.collider.GetInstanceID();
            if (!contacts.TryGetValue(id, out var points))
            {
                points = recycled.Count > 0 ? recycled.Pop() : new List<Vector3>(4);
                contacts.Add(id, points);
            }

            points.Clear();
            if (collision.collider.GetComponentInParent<GroundSurface>() != null)
            {
                for (int i = 0; i < collision.contactCount; i++)
                {
                    var contact = collision.GetContact(i);
                    if (contact.normal.y > 0.35f) points.Add(contact.point);
                }
            }
            LastImpulse = collision.impulse.magnitude;
        }

        public void ClearContacts()
        {
            foreach (var points in contacts.Values)
            {
                points.Clear();
                recycled.Push(points);
            }
            contacts.Clear();
            LastImpulse = 0f;
            ExternalContactEvents = 0;
            BlockingTerrainContacts = 0;
        }
    }
}
