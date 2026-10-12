using System;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [Serializable]
    public sealed class PhysicalBody
    {
        public Rigidbody rigidbody;
        public ConfigurableJoint joint;
        public Collider collider;
        public BodyContactSensor contact;
    }

    [DisallowMultipleComponent]
    public sealed class PhysicalHumanoidRig : MonoBehaviour
    {
        public HumanoidDefinition definition;
        public HumanoidPose standingPose;
        public PhysicalBody[] bodies = new PhysicalBody[HumanoidDefinition.BodyCount];
        public bool ignoreNonAdjacentSelfCollision = true;
        public Vector3 groundPoint;
        public int ResetCount { get; private set; }
        public bool Initialized { get; private set; }
        public Rigidbody Pelvis => bodies[0].rigidbody;

        void Awake() => InitializeRig();

        public void InitializeRig()
        {
            if (Initialized) return;
            if (definition == null || standingPose == null) throw new InvalidOperationException("Humanoid definition and standing pose are required.");
            definition.Validate();
            if (bodies == null || bodies.Length != definition.bodies.Length) throw new InvalidOperationException("Body bindings do not match the definition.");
            for (int i = 0; i < bodies.Length; i++)
            {
                var body = bodies[i];
                if (body.rigidbody == null || body.collider == null || body.contact == null || (i > 0 && body.joint == null))
                    throw new InvalidOperationException("Missing body binding: " + definition.bodies[i].name);
                body.contact.owner = this;
                body.rigidbody.solverIterations = definition.solverIterations;
                body.rigidbody.solverVelocityIterations = definition.solverVelocityIterations;
                body.rigidbody.maxAngularVelocity = definition.maximumAngularVelocity;
            }
            ApplyCollisionFilter();
            groundPoint = transform.position;
            Initialized = true;
        }

        public void ApplyCollisionFilter()
        {
            for (int i = 0; i < bodies.Length; i++)
                for (int j = i + 1; j < bodies.Length; j++)
                {
                    bool adjacent = definition.bodies[i].parent == j || definition.bodies[j].parent == i;
                    Physics.IgnoreCollision(bodies[i].collider, bodies[j].collider, adjacent || ignoreNonAdjacentSelfCollision);
                }
        }

        public void CalculatePose(HumanoidPose pose, Vector3 origin, Quaternion heading, Vector3[] positions, Quaternion[] rotations)
        {
            if (pose == null || pose.jointAngles.Length != bodies.Length) throw new InvalidOperationException("Pose does not match the body definition.");
            for (int i = 0; i < bodies.Length; i++)
            {
                var d = definition.bodies[i];
                if (d.parent < 0)
                {
                    positions[i] = origin + heading * (d.bindPosition + pose.pelvisOffset);
                    rotations[i] = heading * pose.pelvisRotation;
                }
                else
                {
                    rotations[i] = rotations[d.parent] * d.RelativeRotation(pose.jointAngles[i]);
                    positions[i] = positions[d.parent] + rotations[d.parent] * d.connectedAnchor - rotations[i] * d.anchor;
                }
            }
        }

        public void ResetToPose(HumanoidPose pose = null, Vector3? origin = null, Quaternion? heading = null)
        {
            InitializeRig();
            var positions = new Vector3[bodies.Length];
            var rotations = new Quaternion[bodies.Length];
            Vector3 spawn = origin ?? transform.position;
            Quaternion yaw = heading ?? Quaternion.Euler(0f, transform.eulerAngles.y, 0f);
            CalculatePose(pose == null ? standingPose : pose, spawn, yaw, positions, rotations);
            var wasKinematic = new bool[bodies.Length];
            for (int i = 0; i < bodies.Length; i++)
            {
                var rb = bodies[i].rigidbody;
                wasKinematic[i] = rb.isKinematic;
                rb.isKinematic = true;
                rb.position = positions[i];
                rb.rotation = rotations[i];
            }
            Physics.SyncTransforms();
            float bottom = float.PositiveInfinity;
            foreach (var body in bodies) bottom = Mathf.Min(bottom, body.collider.bounds.min.y);
            float lift = spawn.y + definition.spawnClearance - bottom;
            foreach (var body in bodies) body.rigidbody.position += Vector3.up * lift;
            Physics.SyncTransforms();
            for (int i = 0; i < bodies.Length; i++)
            {
                var rb = bodies[i].rigidbody;
                rb.isKinematic = wasKinematic[i];
                if (!rb.isKinematic)
                {
                    rb.velocity = Vector3.zero;
                    rb.angularVelocity = Vector3.zero;
                    rb.WakeUp();
                }
                bodies[i].contact.ClearContacts();
            }
            groundPoint = spawn;
            GetComponent<JointPoseController>()?.ResetTargets(pose == null ? standingPose : pose);
            GetComponent<ReferencePoseSampler>()?.ResetReference();
            GetComponent<ResidualWrenchAdapter>()?.ClearRequests();
            GetComponent<PhysicsToSkeleton>()?.SyncSkeleton();
            ResetCount++;
        }

        public Vector3 CenterOfMass
        {
            get
            {
                Vector3 sum = Vector3.zero;
                float mass = 0f;
                foreach (var body in bodies) { sum += body.rigidbody.worldCenterOfMass * body.rigidbody.mass; mass += body.rigidbody.mass; }
                return sum / Mathf.Max(mass, 0.001f);
            }
        }

        public float MaximumAnchorError
        {
            get
            {
                float error = 0f;
                for (int i = 1; i < bodies.Length; i++)
                {
                    var j = bodies[i].joint;
                    error = Mathf.Max(error, Vector3.Distance(j.transform.TransformPoint(j.anchor), j.connectedBody.transform.TransformPoint(j.connectedAnchor)));
                }
                return error;
            }
        }

        public bool IsFinite()
        {
            foreach (var body in bodies)
            {
                var rb = body.rigidbody;
                if (!Finite(rb.position) || !Finite(rb.velocity) || !Finite(rb.angularVelocity) || !Finite(rb.rotation)) return false;
            }
            return true;
        }

        public static bool Finite(float n) => !float.IsNaN(n) && !float.IsInfinity(n);
        public static bool Finite(Vector3 v) => Finite(v.x) && Finite(v.y) && Finite(v.z);
        public static bool Finite(Quaternion q) => Finite(q.x) && Finite(q.y) && Finite(q.z) && Finite(q.w);
    }
}
