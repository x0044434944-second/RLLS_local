using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [DefaultExecutionOrder(-40)]
    public sealed class RecoverPlanningAgent : Agent
    {
        public const string Behavior = "HumanoidRecoverPlanning";
        internal const int ReferenceActions = RecoverPlanningControl.ReferenceActions;
        public const int ObservationCount = RecoverPlanningControl.ObservationCount;
        internal RecoverWalkAgent Walker { get; set; }
        RecoverPlanningControl control;
        internal RecoverPlanningControl Control => control ??= new RecoverPlanningControl(Walker, RequestDecision);

        void FixedUpdate()
        {
            if (Walker.Planner != null && Academy.Instance.StepCount % 5 == 0) RequestDecision();
        }

        public override void OnActionReceived(ActionBuffers actions) => Control.ReadActions(actions, 0, new Vector3(4f, 5f, 5f));
        public override void WriteDiscreteActionMask(IDiscreteActionMask mask) => Control.WriteMask(mask);
        public override void CollectObservations(VectorSensor sensor) => Control.CollectObservations(sensor);

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var continuous = actionsOut.ContinuousActions;
            for (int i = 0; i < ReferenceActions; i++) continuous[i] = 0f;
            var discrete = actionsOut.DiscreteActions;
            discrete[0] = 0;
        }
    }

    internal sealed class RecoverPlanningControl
    {
        internal const int ReferenceActions = 3;
        const int TerrainWidth = 7;
        const int TerrainDepth = 9;
        const int ContextSize = 39;
        const int CandidateSize = 14;
        public const int ObservationCount = ContextSize + TerrainWidth * TerrainDepth * 2 +
            RecoverStepPlanner.LandingChoices * CandidateSize;
        readonly RecoverWalkAgent Walker;
        readonly System.Action requestDecision;
        internal Vector3 ReferenceOffset { get; private set; }
        internal bool LearnLanding { get; private set; }
        internal bool LandingPending { get; private set; }
        internal int LandingDecisions { get; private set; }
        internal int ChangedLandings { get; private set; }
        float referenceScale;
        int selected = -1;

        internal RecoverPlanningControl(RecoverWalkAgent walker, System.Action requestDecision)
        {
            Walker = walker;
            this.requestDecision = requestDecision;
        }

        internal void ResetPlanning()
        {
            var parameters = Academy.Instance.EnvironmentParameters;
            LearnLanding = parameters.GetWithDefault("recover_learn_landing", 1f) > .5f;
            referenceScale = Mathf.Clamp01(parameters.GetWithDefault("recover_learn_reference", 1f));
            ReferenceOffset = Vector3.zero;
            LandingDecisions = ChangedLandings = 0;
            CancelLanding();
        }

        internal void RequestLanding()
        {
            LandingPending = true;
            selected = -1;
            requestDecision();
        }

        internal void CancelLanding()
        {
            LandingPending = false;
            selected = -1;
        }

        internal bool TryTakeLanding(out int index)
        {
            index = selected;
            if (index < 0) return false;
            LandingDecisions++;
            if (index != 0) ChangedLandings++;
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("Recover/Planning/LandingOptions", Walker.Planner.Options.Count);
            stats.Add("Recover/Planning/ChangedLanding", index == 0 ? 0f : 1f);
            CancelLanding();
            return true;
        }

        internal void ReadActions(ActionBuffers actions, int start, Vector3 degrees)
        {
            var continuous = actions.ContinuousActions;
            ReferenceOffset = referenceScale * Vector3.Scale(degrees, new Vector3(
                Mathf.Clamp(continuous[start], -1f, 1f), Mathf.Clamp(continuous[start + 1], -1f, 1f),
                Mathf.Clamp(continuous[start + 2], -1f, 1f)));
            if (LandingPending)
                selected = Mathf.Clamp(actions.DiscreteActions[0], 0, Walker.Planner.Options.Count - 1);
        }

        internal void WriteMask(IDiscreteActionMask mask)
        {
            int count = LandingPending ? Walker.Planner.Options.Count : 1;
            for (int i = count; i < RecoverStepPlanner.LandingChoices; i++) mask.SetActionEnabled(0, i, false);
        }

        internal void CollectObservations(VectorSensor sensor)
        {
            var planner = Walker.Planner;
            var balance = Walker.Balance;
            var locomotion = Walker.Locomotion;
            var rig = Walker.GetComponent<PhysicalHumanoidRig>();
            var pelvis = rig.Pelvis;
            var chest = rig.bodies[2].rigidbody;
            var forward = LandingPending ? planner.ChoiceHeading : locomotion.Heading;
            var right = Vector3.Cross(Vector3.up, forward);
            var frame = Quaternion.Inverse(Quaternion.LookRotation(forward));
            sensor.AddObservation(frame * Walker.CommandIntent);
            sensor.AddObservation(frame * planner.Velocity);
            sensor.AddObservation(frame * (pelvis.rotation * Vector3.up));
            sensor.AddObservation(frame * pelvis.angularVelocity * .2f);
            sensor.AddObservation(frame * (chest.rotation * Vector3.up));
            sensor.AddObservation(frame * chest.angularVelocity * .2f);
            sensor.AddObservation(frame * balance.AngularMomentum * .02f);
            sensor.AddObservation(frame * balance.FallDirection);
            sensor.AddObservation(locomotion.Speed);
            sensor.AddObservation(planner.Phase);
            sensor.AddObservation(planner.Remaining);
            sensor.AddObservation(planner.Margin);
            sensor.AddObservation(planner.TurnAngle / 180f);
            sensor.AddObservation(planner.Supported(0));
            sensor.AddObservation(planner.Supported(1));
            sensor.AddObservation(locomotion.LargeTurn);
            sensor.AddObservation(locomotion.FirstTurnStep);
            sensor.AddObservation(planner.Correcting);
            sensor.AddObservation(balance.CounterTargetDegrees / 8f);
            sensor.AddObservation(LandingPending ? (planner.ChoiceFoot == 0 ? -1f : 1f) : 0f);
            sensor.AddObservation(ReferenceOffset * .2f);

            float floor = LandingPending ? planner.SupportCenter(1 - planner.ChoiceFoot).y
                : planner.SupportMask == 0 ? pelvis.position.y - .75f
                : planner.SupportMask == 3 ? Mathf.Max(planner.SupportCenter(0).y, planner.SupportCenter(1).y)
                : planner.SupportCenter(planner.SupportMask == 1 ? 0 : 1).y;
            Vector3 origin = new Vector3(pelvis.position.x, floor, pelvis.position.z);
            for (int z = -2; z < TerrainDepth - 2; z++)
            for (int x = -TerrainWidth / 2; x <= TerrainWidth / 2; x++)
            {
                bool hit = Walker.terrain.Sample(origin + .23f * (forward * z + right * x), out var point);
                sensor.AddObservation(hit ? Mathf.Clamp((point.y - floor) * 2f, -1f, 1f) : 0f);
                sensor.AddObservation(hit);
            }

            for (int i = 0; i < RecoverStepPlanner.LandingChoices; i++)
            {
                if (!LandingPending || i >= planner.Options.Count)
                {
                    for (int feature = 0; feature < CandidateSize; feature++) sensor.AddObservation(0f);
                    continue;
                }
                var plan = planner.Options[i];
                Vector2 footing = Walker.terrain.MeasureFooting(plan.point, plan.forward);
                Vector3 yaw = frame * plan.forward;
                sensor.AddObservation(1f);
                sensor.AddObservation(frame * (plan.point - origin));
                sensor.AddObservation(yaw.x);
                sensor.AddObservation(yaw.z);
                sensor.AddObservation(plan.time);
                sensor.AddObservation(plan.lift * 3f);
                sensor.AddObservation(plan.error * 8f);
                sensor.AddObservation(planner.ChoiceSupportError(plan) * 3f);
                sensor.AddObservation(plan.normal.y);
                sensor.AddObservation(footing.x);
                sensor.AddObservation(footing.y * 3f);
                sensor.AddObservation(plan.nextFooting);
            }
        }
    }
}
