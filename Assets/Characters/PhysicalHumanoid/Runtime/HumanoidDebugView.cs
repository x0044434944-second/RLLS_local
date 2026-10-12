using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class HumanoidDebugView : MonoBehaviour
    {
        public bool drawUnselected;
        void OnDrawGizmos() { if (drawUnselected) Draw(); }
        void OnDrawGizmosSelected() { if (!drawUnselected) Draw(); }
        void Draw()
        {
            var rig = GetComponent<PhysicalHumanoidRig>();
            if (rig == null || rig.definition == null) return;
            for (int i = 0; i < rig.bodies.Length; i++)
            {
                var body = rig.bodies[i];
                if (body == null || body.collider == null) continue;
                Gizmos.color = body.contact != null && body.contact.IsGrounded ? Color.green : new Color(0.2f, 0.8f, 1f);
                Gizmos.DrawWireCube(body.collider.bounds.center, body.collider.bounds.size);
                if (body.joint == null) continue;
                Vector3 anchor = body.joint.transform.TransformPoint(body.joint.anchor);
                Gizmos.color = Color.red; Gizmos.DrawRay(anchor, body.joint.transform.TransformDirection(body.joint.axis) * 0.13f);
                Gizmos.color = Color.green; Gizmos.DrawRay(anchor, body.joint.transform.TransformDirection(body.joint.secondaryAxis) * 0.13f);
                Gizmos.color = Color.yellow; Gizmos.DrawWireSphere(anchor, 0.014f);
            }
            if (Application.isPlaying) { Gizmos.color = Color.magenta; Gizmos.DrawSphere(rig.CenterOfMass, 0.025f); }
        }
    }
}
