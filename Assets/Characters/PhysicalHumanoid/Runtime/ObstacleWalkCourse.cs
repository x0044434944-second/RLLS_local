using UnityEngine;
using Unity.MLAgents;

namespace Project.PhysicalHumanoid
{
    public sealed class ObstacleWalkCourse : MonoBehaviour
    {
        public int lane;
        public float platformTop = 0.5f;
        public WalkCourseSurface[] surfaces;
        public Vector3[] route;
        public int Stage { get; private set; }
        public float Length { get; private set; }
        public float ObstacleScale { get; private set; } = 1f;
        public Vector3 Start => transform.TransformPoint(new Vector3(0f, platformTop, -6f));
        public Vector3 WorldPoint(int index) => transform.TransformPoint(route[index]);

        public void Configure(int stage)
        {
            Stage = Mathf.Clamp(stage, 0, 3);
            var session = WalkTrainingSession.Instance;
            // Evaluation always uses the original course. Only training may reduce the three crossing obstacles.
            ObstacleScale = Application.isPlaying && session != null && !session.evaluation
                ? Mathf.Clamp(Academy.Instance.EnvironmentParameters.GetWithDefault("walk_obstacle_scale", 1f), 0.25f, 1f) : 1f;
            for (int i = 1; i < surfaces.Length; i++)
            {
                var s = surfaces[i]; bool active = Stage >= 2 && (i < 4 || Stage == 3);
                s.gameObject.SetActive(active);
                float height = s.fullHeight * (Stage == 2 ? 0.5f : 1f) * (i < 4 ? ObstacleScale : 1f);
                var scale = s.transform.localScale; scale.y = height; s.transform.localScale = scale;
                var position = s.transform.localPosition; position.y = platformTop + height * 0.5f; s.transform.localPosition = position;
            }
            if (Stage == 0) route = new[] { new Vector3(0f, platformTop, -6f), new Vector3(0f, platformTop, -5f) };
            else if (Stage == 1) route = new[] { new Vector3(0f, platformTop, -6f), new Vector3(0f, platformTop, -2f) };
            else if (Stage == 2) route = new[] { new Vector3(0f, platformTop, -6f), new Vector3(0f, platformTop, 1.5f) };
            else route = new[] { new Vector3(0f, platformTop, -6f), new Vector3(0f, platformTop, 1.8f),
                new Vector3(-0.7f, platformTop, 2.7f), new Vector3(-0.7f, platformTop, 3.7f),
                new Vector3(0.7f, platformTop, 4.3f), new Vector3(0.7f, platformTop, 5.4f), new Vector3(0f, platformTop, 6.2f) };
            Length = 0f;
            for (int i = 1; i < route.Length; i++) Length += Vector3.Distance(route[i], route[i - 1]);
            Physics.SyncTransforms();
        }

        public Vector3 CommandVelocity(Vector3 world, int next, float cruisingSpeed)
        {
            if (Stage == 0) return Vector3.zero;
            next = Mathf.Clamp(next, 1, route.Length - 1);
            if (next == route.Length - 1)
            {
                Vector3 toGoal = Vector3.ProjectOnPlane(WorldPoint(next) - world, Vector3.up);
                // Brake before entering the unchanged goal region; correct overshoot by pointing back to the goal.
                return toGoal.normalized * cruisingSpeed * Mathf.Clamp01((toGoal.magnitude - 0.2f) / 1f);
            }
            return transform.TransformDirection((route[next] - route[next - 1]).normalized) * cruisingSpeed;
        }

        public bool Sample(Vector3 world, out float height, out bool walkable)
        {
            height = float.NegativeInfinity; walkable = false;
            var origin = new Vector3(world.x, transform.position.y + platformTop + 2f, world.z);
            var ray = new Ray(origin, Vector3.down);
            foreach (var s in surfaces)
            {
                if (!s.gameObject.activeInHierarchy || !s.surface.enabled) continue;
                Bounds bounds = s.surface.bounds;
                if (world.x < bounds.min.x || world.x > bounds.max.x || world.z < bounds.min.z || world.z > bounds.max.z) continue;
                if (s.surface.Raycast(ray, out RaycastHit hit, 4f) && hit.point.y > height)
                { height = hit.point.y; walkable = s.walkable && hit.normal.y > 0.7f; }
            }
            if (float.IsNegativeInfinity(height)) { height = transform.position.y + platformTop; return false; }
            return true;
        }

        public float Progress(Vector3 world, ref int next, out Vector3 direction, out float crossTrack)
        {
            Vector3 p = transform.InverseTransformPoint(world); p.y = platformTop;
            next = Mathf.Clamp(next, 1, route.Length - 1);
            Vector3 delta = route[next] - route[next - 1]; Vector3 tangent = delta.normalized;
            float along = Vector3.Dot(p - route[next - 1], tangent);
            crossTrack = Vector3.Dot(p - route[next - 1], Vector3.Cross(Vector3.up, tangent));
            if (next < route.Length - 1 && along >= delta.magnitude - 0.25f && Mathf.Abs(crossTrack) < 0.55f)
            {
                next++; delta = route[next] - route[next - 1]; tangent = delta.normalized;
                along = Vector3.Dot(p - route[next - 1], tangent);
                crossTrack = Vector3.Dot(p - route[next - 1], Vector3.Cross(Vector3.up, tangent));
            }
            float completed = 0f; for (int i = 1; i < next; i++) completed += Vector3.Distance(route[i], route[i - 1]);
            direction = transform.TransformDirection(tangent);
            return completed + Mathf.Clamp(along, 0f, delta.magnitude);
        }

        public bool Outside(Vector3 world)
        {
            Vector3 p = transform.InverseTransformPoint(world);
            return Mathf.Abs(p.x) > 1.18f || p.z < -6.9f || p.z > 6.9f || p.y < platformTop - 0.15f;
        }
    }
}
