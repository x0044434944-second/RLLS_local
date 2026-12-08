using System;
using Unity.Barracuda;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEngine;

namespace Project.PhysicalHumanoid
{
    [DefaultExecutionOrder(-120)]
    public sealed class RecoverTrainingLayout : MonoBehaviour
    {
        public RecoverWalkAgent template;
        public NNModel frozenPlanningWalker;
        public bool jointTraining;
        public const int DefaultLanes = 16;
        public static bool Evaluation { get; private set; }
        public static bool WithoutPush { get; private set; }
        public static bool CorrectionDisabled { get; private set; }
        public static int Seed { get; private set; } = 713;

        void Awake()
        {
            string[] args = Environment.GetCommandLineArgs();
            Evaluation = Array.IndexOf(args, "--recover-evaluate") >= 0;
            WithoutPush = Array.IndexOf(args, "--recover-no-push") >= 0;
            CorrectionDisabled = Array.IndexOf(args, "--recover-no-step-adjustment") >= 0;
            Seed = ReadInt(args, "--recover-seed", 713);
            int lanes = Mathf.Clamp(ReadInt(args, "--recover-lanes", DefaultLanes), 1, 48);
            if (template == null || !template.terrain.training)
                throw new InvalidOperationException("Recover training layout needs a complete training lane.");

            // Assign all scene references before any cloned Agent initializes.
            var staging = new GameObject("Parallel Recover environments");
            staging.SetActive(false);
            for (int lane = 1; lane < lanes; lane++)
            {
                var terrain = Instantiate(template.terrain, staging.transform);
                terrain.name = "Recover lane " + lane;
                terrain.lane = lane;
                terrain.transform.position = new Vector3(lane % 6 * 19f, 0f, lane / 6 * 24f);

                var actor = Instantiate(template, staging.transform);
                actor.name = "Recover Walker " + lane;
                actor.terrain = terrain;
                actor.transform.position = terrain.transform.position + Vector3.back * 1.4f;
                ConfigurePolicies(actor);
            }
            ConfigurePolicies(template);
            staging.SetActive(true);
        }

        void ConfigurePolicies(RecoverWalkAgent walker)
        {
            if (!jointTraining)
            {
                if (frozenPlanningWalker != null) EnablePlanning(walker);
                return;
            }

            walker.ConfigurePolicy(true, null, BehaviorType.Default);
        }

        void EnablePlanning(RecoverWalkAgent walker)
        {
            var lower = walker.GetComponent<BehaviorParameters>();
            lower.Model = frozenPlanningWalker;
            lower.BehaviorType = BehaviorType.InferenceOnly;
            lower.InferenceDevice = InferenceDevice.CPU;

            var host = new GameObject("Recover planning policy");
            host.SetActive(false);
            host.transform.SetParent(walker.transform, false);
            var behavior = host.AddComponent<BehaviorParameters>();
            behavior.BehaviorName = RecoverPlanningAgent.Behavior;
            behavior.BrainParameters.VectorObservationSize = RecoverPlanningAgent.ObservationCount;
            behavior.BrainParameters.NumStackedVectorObservations = 1;
            behavior.BrainParameters.ActionSpec = new ActionSpec(RecoverPlanningAgent.ReferenceActions,
                new[] { RecoverStepPlanner.LandingChoices });
            var planner = host.AddComponent<RecoverPlanningAgent>();
            walker.PlanningAgent = planner;
            planner.Walker = walker;
            host.SetActive(true);
        }

        static int ReadInt(string[] args, string name, int fallback)
        {
            int index = Array.IndexOf(args, name);
            return index >= 0 && index + 1 < args.Length && int.TryParse(args[index + 1], out int value)
                ? value : fallback;
        }
    }
}
