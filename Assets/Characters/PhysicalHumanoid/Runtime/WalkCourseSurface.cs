using UnityEngine;

namespace Project.PhysicalHumanoid
{
    public sealed class WalkCourseSurface : MonoBehaviour
    {
        public ObstacleWalkCourse course;
        public bool walkable = true;
        public Collider surface;
        public float fullHeight;
    }
}
