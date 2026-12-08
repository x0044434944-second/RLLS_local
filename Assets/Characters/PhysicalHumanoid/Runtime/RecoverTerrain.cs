using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class RecoverTerrain : MonoBehaviour
    {
        public enum TerrainKind { Flat, Obstacle, Stairs }

        public bool training;
        public TerrainKind kind;
        public Transform obstacle;
        public Transform[] steps;
        public int lane;
        readonly RaycastHit[] hits = new RaycastHit[16];

        public void Configure(TerrainKind terrain, float rise, float depth)
        {
            kind = terrain;
            if (obstacle != null)
            {
                obstacle.gameObject.SetActive(kind == TerrainKind.Obstacle);
                obstacle.localPosition = new Vector3(0f, rise * 0.5f, 1.1f);
                obstacle.localScale = new Vector3(2.8f, rise, depth);
            }

            for (int i = 0; i < steps.Length; i++)
            {
                var step = steps[i];
                step.gameObject.SetActive(kind == TerrainKind.Stairs);
                float height = rise * (i + 1);
                float width = i == steps.Length - 1 ? depth + 2f : depth;
                step.localPosition = new Vector3(0f, height * .5f, 1f + i * depth + width * .5f);
                step.localScale = new Vector3(2.8f, height, width);
            }
        }

        public bool Sample(Vector3 point, out Vector3 surface) => Sample(point, out surface, out _);

        bool Sample(Vector3 point, out Vector3 surface, out Vector3 normal)
        {
            int count = Physics.RaycastNonAlloc(point + Vector3.up * 1.2f, Vector3.down, hits, 2.6f, ~0, QueryTriggerInteraction.Ignore);
            float nearest = float.PositiveInfinity;
            surface = point;
            normal = Vector3.up;
            for (int i = 0; i < count; i++)
            {
                var hit = hits[i];
                if (hit.distance >= nearest || hit.normal.y < .65f) continue;
                if (hit.collider.GetComponentInParent<RecoverTerrain>() != this) continue;
                surface = hit.point;
                normal = hit.normal;
                nearest = hit.distance;
            }
            return nearest < float.PositiveInfinity;
        }

        public bool FitsFoot(Vector3 point, Vector3 forward, out Vector3 landing, out string reason)
        {
            if (!Sample(point, out landing))
            {
                reason = "No ground";
                return false;
            }

            Vector3 right = Vector3.Cross(Vector3.up, forward);
            for (int side = -1; side <= 1; side += 2)
            {
                for (int end = -1; end <= 1; end += 2)
                {
                    Vector3 corner = landing + .044f * side * right + .103f * end * forward;
                    if (Sample(corner, out var surface) && Mathf.Abs(surface.y - landing.y) < .035f) continue;
                    reason = "Footprint crosses tread edge";
                    return false;
                }
            }
            reason = null;
            return true;
        }

        public float Clearance(Vector3 start, Vector3 end)
        {
            float peak = Mathf.Max(start.y, end.y);
            for (int i = 1; i < 13; i++)
            {
                if (Sample(Vector3.Lerp(start, end, i / 13f), out var ground))
                    peak = Mathf.Max(peak, ground.y + .08f);
            }
            return peak;
        }

        public bool TryFootprint(Vector3 point, Vector3 heading, out Vector3 landing, out Vector3 normal)
        {
            if (!Sample(point, out landing, out normal) || normal.y < .86f) return false;
            Vector3 forward = Vector3.ProjectOnPlane(heading, normal).normalized;
            Vector3 right = Vector3.Cross(normal, forward);
            for (int side = -1; side <= 1; side += 2)
            for (int end = -1; end <= 1; end += 2)
            {
                Vector3 corner = landing + .048f * side * right + .108f * end * forward;
                if (!Sample(corner, out Vector3 surface, out Vector3 cornerNormal) ||
                    Vector3.Dot(normal, cornerNormal) < .94f || Mathf.Abs(Vector3.Dot(surface - corner, normal)) > .024f)
                    return false;
            }
            return true;
        }

        internal Vector2 MeasureFooting(Vector3 landing, Vector3 forward)
        {
            Vector3 right = Vector3.Cross(Vector3.up, forward);
            int supported = 0;
            float deviation = 0f;
            for (int z = -1; z <= 1; z++)
            for (int x = -1; x <= 1; x++)
            {
                Vector3 probe = landing + .069f * x * right + .135f * z * forward;
                if (!Sample(probe, out var point))
                {
                    deviation = Mathf.Max(deviation, .30f);
                    continue;
                }
                float difference = Mathf.Abs(point.y - landing.y);
                if (difference <= .035f) supported++;
                deviation = Mathf.Max(deviation, difference);
            }
            return new Vector2(supported / 9f, Mathf.Min(deviation, .35f));
        }

        public float RequiredSwingLift(Vector3 start, Vector3 landing, Vector3 heading, Vector3 velocity, float duration, bool raised)
        {
            if (kind == TerrainKind.Flat) return .09f;
            float lift = .09f;
            Vector3 right = Vector3.Cross(Vector3.up, heading);
            for (int sample = 1; sample < 12; sample++)
            {
                float t = sample / 12f;
                float blend = t * t * (3f - 2f * t);
                Vector3 center = Vector3.Lerp(start, landing, blend) + velocity * (duration * t * (1f - t) * (1f - t));
                float pulse = SwingLiftPulse(t, raised);
                for (int end = -1; end <= 1; end++)
                for (int side = -1; side <= 1; side += 2)
                {
                    Vector3 point = center + heading * (.103f * end) + right * (.044f * side);
                    float clearance = (raised ? .050f : .025f) * Mathf.Min(1f, pulse * 4f);
                    if (Sample(point, out Vector3 ground))
                        lift = Mathf.Max(lift, (ground.y + clearance - center.y) / pulse);
                }
            }
            return lift;
        }

        public static float SwingLiftPulse(float t, bool raised = false)
        {
            float u = Mathf.Clamp01(Mathf.Min(t * (raised ? 6f : 4f), (1f - t) * (raised ? 4f : 3.5f)));
            return u * u * (3f - 2f * u);
        }

        public int TreadAt(Vector3 contact)
        {
            for (int i = 0; i < steps.Length; i++)
            {
                Vector3 local = steps[i].InverseTransformPoint(contact);
                if (Mathf.Abs(local.x) <= .51f && Mathf.Abs(local.z) <= .51f && Mathf.Abs(local.y - .5f) <= .045f)
                    return i + 1;
            }
            return 0;
        }

        public bool BeyondObstacle(Vector3 point) =>
            Vector3.Dot(point - obstacle.position, transform.forward) > obstacle.localScale.z * .5f + .10f;

        public bool NearRaisedFooting(Vector3 point)
        {
            if (kind == TerrainKind.Flat) return false;
            Transform feature = kind == TerrainKind.Obstacle ? obstacle : steps[0];
            float approach = Vector3.Dot(point - feature.position, transform.forward) + feature.localScale.z * .5f;
            return approach > -.65f && (kind == TerrainKind.Stairs || !BeyondObstacle(point));
        }

        public int FootingHints(Vector3 goal, Vector3 start, Vector3[] results)
        {
            if (kind == TerrainKind.Flat) return 0;
            Vector3 courseForward = transform.forward;
            if (kind == TerrainKind.Obstacle)
            {
                float along = Vector3.Dot(goal - obstacle.position, courseForward);
                float halfDepth = obstacle.localScale.z * .5f;
                results[0] = goal + courseForward * (-halfDepth - .12f - along);
                results[1] = goal + courseForward * (halfDepth + .125f - along);
                results[2] = goal - courseForward * along;
                return 3;
            }

            int count = 0;
            foreach (var tread in steps)
            {
                if (count == results.Length) break;
                float along = Vector3.Dot(goal - tread.position, courseForward);
                float available = Mathf.Max(0f, tread.localScale.z * .5f - .12f);
                Vector3 point = goal + courseForward * (Mathf.Clamp(along, -available, available) - along);
                if (Vector3.ProjectOnPlane(point - start, Vector3.up).sqrMagnitude <= .65f * .65f)
                    results[count++] = point;
            }
            return count;
        }
    }
}
