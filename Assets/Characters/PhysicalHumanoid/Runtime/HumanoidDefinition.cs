using System;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public enum BodyShape { Capsule, Box, Sphere }

    [Serializable]
    public sealed class BodyDefinition
    {
        public string name;
        public string boneName;
        public int parent = -1;
        public Vector3 bindPosition;
        public Quaternion boneBindRotation = Quaternion.identity;
        public float mass = 1f;
        public BodyShape shape;
        public Vector3 colliderCenter;
        public Vector3 colliderSize;
        public Quaternion colliderRotation = Quaternion.identity;
        public float radius = 0.05f;
        public float height = 0.2f;
        public Vector3 anchor;
        public Vector3 connectedAnchor;
        public Vector3 axis = Vector3.right;
        public Vector3 secondaryAxis = Vector3.up;
        public Vector3Int activeAxes;
        public Vector3 minimumAngles;
        public Vector3 maximumAngles;
        public float stiffness = 500f;
        public float damping = 40f;
        public float maximumTorque = 150f;
        public bool foot;
        public bool hand;

        public int DofCount => activeAxes.x + activeAxes.y + activeAxes.z;
        public Quaternion JointFrame => Quaternion.LookRotation(Vector3.Cross(axis, secondaryAxis).normalized, secondaryAxis.normalized);
        public Vector3 ClampAngles(Vector3 angles) => new Vector3(
            activeAxes.x == 0 ? 0f : Mathf.Clamp(angles.x, minimumAngles.x, maximumAngles.x),
            activeAxes.y == 0 ? 0f : Mathf.Clamp(angles.y, minimumAngles.y, maximumAngles.y),
            activeAxes.z == 0 ? 0f : Mathf.Clamp(angles.z, minimumAngles.z, maximumAngles.z));
        public Quaternion RelativeRotation(Vector3 angles)
        {
            var frame = JointFrame;
            return frame * Quaternion.Euler(ClampAngles(angles)) * Quaternion.Inverse(frame);
        }
    }

    [CreateAssetMenu(menuName = "RL Humanoid/Body Definition")]
    public sealed class HumanoidDefinition : ScriptableObject
    {
        public const int BodyCount = 16;
        public const int ActionCount = 32;
        public const int ObservationCount = 335;
        public string schemaVersion = "physical-humanoid-v1";
        public BodyDefinition[] bodies = new BodyDefinition[BodyCount];
        // The loaded 16-body chain needs enough iterations for the ankles to support the torso.
        public int solverIterations = 64;
        public int solverVelocityIterations = 16;
        public float maximumAngularVelocity = 20f;
        public float spawnClearance = 0.015f;
        public PhysicMaterial bodyMaterial;
        public PhysicMaterial footMaterial;

        public float TotalMass
        {
            get { float sum = 0f; foreach (var body in bodies) sum += body.mass; return sum; }
        }

        public void Validate()
        {
            if (bodies == null || bodies.Length != BodyCount) throw new InvalidOperationException("Expected 16 body parts.");
            int dofs = 0;
            for (int i = 0; i < bodies.Length; i++)
            {
                var b = bodies[i];
                if (b == null || string.IsNullOrEmpty(b.boneName) || b.mass <= 0f) throw new InvalidOperationException("Invalid body definition at " + i);
                if (b.parent >= i || b.parent < -1 || (i > 0 && b.parent < 0)) throw new InvalidOperationException("Bodies must follow parent-first order.");
                if (i == 0 && (b.parent != -1 || b.DofCount != 0)) throw new InvalidOperationException("Pelvis must be a floating root.");
                if (Vector3.Cross(b.axis, b.secondaryAxis).sqrMagnitude < 0.9f) throw new InvalidOperationException("Invalid joint axes: " + b.name);
                if (b.radius <= 0f || b.height < b.radius * 2f) throw new InvalidOperationException("Invalid collider dimensions: " + b.name);
                dofs += b.DofCount;
            }
            if (dofs != ActionCount) throw new InvalidOperationException("Expected 32 controlled rotational degrees of freedom, got " + dofs);
        }
    }
}
