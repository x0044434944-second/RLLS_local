using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

namespace Project.MLAgentsValidation
{
    public class IsolationSmokeAgent : Agent
    {
        private float position;
        private float target;
        public static int ActionCount;
        public static int EpisodeCount;
        public static bool NonFiniteAction;

        public override void OnEpisodeBegin()
        {
            position = Random.Range(-0.8f, 0.8f);
            target = Random.value < 0.5f ? -0.7f : 0.7f;
            EpisodeCount++;
        }

        public override void CollectObservations(VectorSensor sensor)
        {
            sensor.AddObservation(position);
            sensor.AddObservation(target);
        }

        public override void OnActionReceived(ActionBuffers actions)
        {
            float action = actions.ContinuousActions[0];
            ActionCount++;
            if (float.IsNaN(action) || float.IsInfinity(action)) NonFiniteAction = true;
            position = Mathf.Clamp(position + Mathf.Clamp(action, -1f, 1f) * 0.1f, -1f, 1f);
            AddReward(-Mathf.Abs(position - target) * 0.01f);
            if (Mathf.Abs(position - target) < 0.08f)
            {
                AddReward(1f);
                EndEpisode();
            }
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var continuousActions = actionsOut.ContinuousActions;
            continuousActions[0] = 0f;
        }
    }
}
