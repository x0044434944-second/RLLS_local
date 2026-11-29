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

        public bool Sample(Vector3 point, out Vector3 surface)
        {
            int count = Physics.RaycastNonAlloc(point + Vector3.up * 1.2f, Vector3.down, hits, 2.6f, ~0, QueryTriggerInteraction.Ignore);
            float nearest = float.PositiveInfinity;
            surface = point;
            for (int i = 0; i < count; i++)
            {
                var hit = hits[i];
                if (hit.distance >= nearest || hit.normal.y < .65f) continue;
                if (hit.collider.GetComponentInParent<RecoverTerrain>() != this) continue;
                surface = hit.point;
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
    }
}
