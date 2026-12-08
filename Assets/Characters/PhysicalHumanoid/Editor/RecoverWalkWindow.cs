using System.Collections.Generic;
using System.Linq;
using UnityEditor;
using UnityEditor.Experimental.GraphView;
using UnityEditor.UIElements;
using UnityEngine;
using UnityEngine.UIElements;

namespace Project.PhysicalHumanoid.Editor
{
    public sealed class RecoverWalkWindow : EditorWindow
    {
        sealed class StateGraph : GraphView { }

        sealed class Frame
        {
            public float time, margin, remaining, error, gap;
            public int support, swing, landings, impacts, leading, swaps, chain;
            public bool correcting, turning, largeTurn, firstTurnStep, fallen;
            public bool canCompare;
            public bool jointRecovery, hasNextFooting;
            public float risk, rescue, counterTarget, counterActual;
            public string modelVersion;
            public float turnAngle;
            public float searchRadius, ikError, coreStrength, swingDrift, actualTravel, peakHeight;
            public int earlyTurnRetargets, earlyRecoveryRetargets;
            public RecoverLocomotion.Mode state;
            public string reason, transition;
            public Vector3 center, prediction, nominal, selected, target, actual, foot, impulse;
            public Vector3 capture, launch, chestUp, chest, upperMomentum, swingMomentum, supportAnchor, fallDirection;
            public Vector3 nextFooting;
            public Vector3[] hull, contacts, force, torque, trajectory;
            public Vector3[] requestedForce, requestedTorque;
            public bool[] limited;
            public (Vector3 point, string reason)[] candidates;

            public Frame(RecoverWalkAgent agent)
            {
                var p = agent.Planner;
                time = agent.Clock;
                support = p.SupportMask;
                swing = p.SwingFoot;
                margin = p.Margin;
                remaining = p.Remaining;
                error = p.LastLandingError;
                landings = p.Landings;
                gap = p.SignedFootGap;
                leading = p.LeadingFoot;
                swaps = p.PositionSwaps;
                chain = p.LongestChain;
                impacts = agent.Impacts;
                impulse = agent.LastImpulse;
                correcting = p.Correcting;
                turning = p.Turning;
                largeTurn = agent.Locomotion.LargeTurn;
                firstTurnStep = agent.Locomotion.FirstTurnStep;
                turnAngle = p.TurnAngle;
                earlyTurnRetargets = p.EarlyTurnRetargets;
                earlyRecoveryRetargets = p.EarlyRecoveryRetargets;
                fallen = agent.Fallen;
                state = agent.Locomotion.State;
                canCompare = agent.CanComparePreviewModels;
                modelVersion = agent.terrain.training ? null : agent.ActivePreviewVersion;
                jointRecovery = p.JointRecovery;
                risk = p.Risk;
                rescue = agent.Forces.Rescue;
                counterTarget = agent.Balance.CounterTargetDegrees;
                counterActual = agent.ActualCounterLean;
                hasNextFooting = p.HasFollowingPoint;
                nextFooting = p.FollowingPoint;
                reason = p.Reason;
                transition = agent.Locomotion.LastTransition;
                center = p.Center;
                prediction = p.Predicted;
                nominal = p.Nominal;
                selected = p.Selected;
                target = p.Target;
                actual = p.Actual;
                foot = p.SwingPosition;
                searchRadius = p.SearchRadius;
                ikError = p.PredictedLandingError;
                actualTravel = p.LastActualTravel;
                peakHeight = p.LastSwingPeakHeight;
                capture = p.CaptureAtLanding;
                launch = p.LaunchSole;
                var balance = agent.Balance;
                coreStrength = balance.Strength;
                swingDrift = balance.SwingSideError;
                chestUp = balance.ChestUp;
                chest = agent.GetComponent<PhysicalHumanoidRig>().bodies[2].rigidbody.position;
                upperMomentum = balance.UpperMomentum;
                swingMomentum = balance.SwingMomentum;
                supportAnchor = balance.Anchor;
                fallDirection = balance.FallDirection;
                hull = p.Support.ToArray();
                contacts = p.Contacts.ToArray();
                candidates = p.Candidates.ToArray();
                if (swing >= 0)
                {
                    trajectory = new Vector3[13];
                    for (int i = 0; i < trajectory.Length; i++)
                        trajectory[i] = p.SampleArc(Mathf.Lerp(p.Phase, 1f, i / 12f));
                }
                force = (Vector3[])agent.Forces.Force.Clone();
                torque = (Vector3[])agent.Forces.Torque.Clone();
                limited = (bool[])agent.Forces.Limited.Clone();
                if (jointRecovery)
                {
                    requestedForce = (Vector3[])agent.Forces.RequestedForce.Clone();
                    requestedTorque = (Vector3[])agent.Forces.RequestedTorque.Clone();
                }
            }
        }

        static readonly string[] Sites = { "Chest", "Pelvis", "Left ankle", "Right ankle" };
        readonly List<Frame> frames = new List<Frame>(650);
        RecoverWalkAgent actor;
        Label details, candidateInfo;
        Node idle, walk;
        SliderInt history;
        bool frozen, showCandidates, showScene = true;
        float lastTime;

        [MenuItem("Window/RL Humanoid/Recover FSM")]
        public static void ShowWindow() => GetWindow<RecoverWalkWindow>("Recover FSM");

        void CreateGUI()
        {
            var target = new ObjectField("Walker") { objectType = typeof(RecoverWalkAgent), allowSceneObjects = true };
            target.RegisterValueChangedCallback(e => SetActor(e.newValue as RecoverWalkAgent));
            rootVisualElement.Add(target);
            var graph = new StateGraph();
            graph.style.height = 150;
            rootVisualElement.Add(graph);
            idle = AddNode(graph, RecoverLocomotion.Mode.Idle, 25);
            walk = AddNode(graph, RecoverLocomotion.Mode.Walk, 265);
            Link(graph, idle, walk, RecoverLocomotion.StartWalking);
            Link(graph, walk, idle, RecoverLocomotion.StopWalking);
            var row = new VisualElement();
            row.style.flexDirection = FlexDirection.Row;
            rootVisualElement.Add(row);
            var freeze = new Toggle("Freeze history");
            freeze.RegisterValueChangedCallback(e => { frozen = e.newValue; Refresh(); });
            row.Add(freeze);
            var overlay = new Toggle("Scene overlay") { value = true };
            overlay.RegisterValueChangedCallback(e => { showScene = e.newValue; SceneView.RepaintAll(); });
            row.Add(overlay);
            var candidates = new Toggle("Show candidates");
            candidates.RegisterValueChangedCallback(e => { showCandidates = e.newValue; Refresh(); });
            row.Add(candidates);
            history = new SliderInt("Physics frame", 0, 0);
            history.RegisterValueChangedCallback(_ => Refresh());
            rootVisualElement.Add(history);
            details = new Label();
            details.style.whiteSpace = WhiteSpace.Normal;
            rootVisualElement.Add(details);
            var scroll = new ScrollView();
            candidateInfo = new Label();
            scroll.Add(candidateInfo);
            rootVisualElement.Add(scroll);
            target.value = FindObjectOfType<RecoverWalkAgent>();
            Refresh();
        }

        static Node AddNode(GraphView graph, RecoverLocomotion.Mode state, float x)
        {
            var node = new Node { title = state.ToString(), capabilities = 0 };
            node.SetPosition(new Rect(x, 20, 200, 105));
            graph.AddElement(node);
            return node;
        }

        static void Link(GraphView graph, Node from, Node to, string label)
        {
            var input = to.InstantiatePort(Orientation.Horizontal, Direction.Input, Port.Capacity.Single, typeof(bool));
            var output = from.InstantiatePort(Orientation.Horizontal, Direction.Output, Port.Capacity.Single, typeof(bool));
            input.portName = string.Empty;
            output.portName = label;
            input.SetEnabled(false);
            output.SetEnabled(false);
            to.inputContainer.Add(input);
            from.outputContainer.Add(output);
            var edge = output.ConnectTo(input);
            edge.capabilities = 0;
            graph.AddElement(edge);
            from.RefreshPorts();
            to.RefreshPorts();
        }

        void OnEnable() => SceneView.duringSceneGui += Draw;
        void OnDisable()
        {
            SceneView.duringSceneGui -= Draw;
            SetActor(null);
        }

        void SetActor(RecoverWalkAgent selected)
        {
            if (actor != null) actor.PhysicsSample -= OnSample;
            actor = selected;
            frames.Clear();
            lastTime = 0f;
            if (actor != null) actor.PhysicsSample += OnSample;
            Refresh();
        }

        void OnSample(RecoverWalkAgent agent)
        {
            if (frozen) return;
            if (agent.Clock < lastTime) frames.Clear();
            lastTime = agent.Clock;
            if (frames.Count == 650) frames.RemoveAt(0);
            frames.Add(new Frame(agent));
            if (history == null) return;
            history.highValue = frames.Count - 1;
            history.SetValueWithoutNotify(frames.Count - 1);
            Refresh();
        }

        Frame Visible => frames.Count == 0 ? null : frames[Mathf.Clamp(history.value, 0, frames.Count - 1)];

        void Refresh()
        {
            if (details == null) return;
            var frame = Visible;
            if (frame == null)
            {
                details.text = "Enter Play Mode and select a Recover Walker. WASD moves, P pushes, R resets.";
                candidateInfo.text = string.Empty;
                return;
            }
            idle.style.backgroundColor = frame.state == RecoverLocomotion.Mode.Idle ? new Color(.2f, .51f, .44f) : new Color(.24f, .24f, .24f);
            walk.style.backgroundColor = frame.state == RecoverLocomotion.Mode.Walk ? new Color(.2f, .51f, .44f) : new Color(.24f, .24f, .24f);
            string support = frame.support == 3 ? "Both" : frame.support == 1 ? "Left" : frame.support == 2 ? "Right" : "None";
            string swing = frame.swing < 0 ? "None" : frame.swing == 0 ? "Left" : "Right";
            string leading = frame.leading < 0 ? "Aligned" : frame.leading == 0 ? "Left" : "Right";
            string turnStage = frame.largeTurn ? (frame.firstTurnStep ? "Transfer step" : "Finish turn") : "Turn step";
            string forces = string.Join("\n", Sites.Select((site, i) =>
                $"{site}   {frame.force[i].magnitude:F1} N   {frame.torque[i].magnitude:F1} Nm" +
                (frame.jointRecovery ? $"   Requested {frame.requestedForce[i].magnitude:F1} N / {frame.requestedTorque[i].magnitude:F1} Nm" : string.Empty) +
                (frame.limited[i] ? "   Limited" : string.Empty)));
            details.text = $"{frame.time:F2} s   {frame.state}   {frame.transition}\n{frame.reason}" +
                (frame.modelVersion != null ? $"\n{frame.modelVersion}" : string.Empty) +
                (frame.canCompare ? "   F8 switches model" : string.Empty) +
                (frame.fallen ? "   Fallen" : frame.correcting ? "   Protective step" : string.Empty) +
                (frame.turning || frame.largeTurn ? $"\n{turnStage}   Step heading error {frame.turnAngle:F0}°" : string.Empty) +
                $"\nEarly turn retargets {frame.earlyTurnRetargets}   Early recovery retargets {frame.earlyRecoveryRetargets}" +
                $"\nSupport {support}   Swing {swing}   Remaining {frame.remaining:F2} s   Margin {frame.margin:F2} m" +
                (frame.jointRecovery ? $"\nRisk {frame.risk:P0}   RFC {frame.rescue:P0}   Counter-lean {frame.counterActual:F1}° / {frame.counterTarget:F1}°" : string.Empty) +
                (frame.swing >= 0 && frame.searchRadius > 0f
                    ? $"\nSearch radius {frame.searchRadius:F2} m   Predicted IK error {frame.ikError:F3} m" : string.Empty) +
                (frame.coreStrength > 0f
                    ? $"\nSwing-side drift {frame.swingDrift:F3} m   Upper / swing momentum {frame.upperMomentum.magnitude:F1} / {frame.swingMomentum.magnitude:F1} kg·m²/s" : string.Empty) +
                (frame.landings > 0 ? $"\nLast swing travel {frame.actualTravel:F2} m   Actual peak lift {frame.peakHeight:F2} m" : string.Empty) +
                $"\nLead {leading}   L−R gap {frame.gap:F2} m   Position swaps {frame.swaps}   Longest chain {frame.chain}" +
                $"\nLandings {frame.landings}   Last error {frame.error:F2} m   Impacts {frame.impacts}   Impulse {frame.impulse:F1} N·s\n" + forces;
            candidateInfo.text = showCandidates
                ? string.Join("\n", frame.candidates.Select(c => $"{c.point:F2}   {c.reason ?? "Valid"}"))
                : string.Empty;
            if (showScene) SceneView.RepaintAll();
        }

        void Draw(SceneView view)
        {
            if (!showScene || history == null) return;
            var frame = Visible;
            if (frame == null) return;
            Handles.color = Color.green;
            foreach (var contact in frame.contacts) Marker(contact, Color.green, .021f);
            for (int i = 0; i < frame.hull.Length; i++)
                Handles.DrawLine(frame.hull[i], frame.hull[(i + 1) % frame.hull.Length]);
            Marker(frame.center, new Color(1f, .4f, .3f), .08f);
            Marker(frame.prediction, new Color(1f, .4f, .3f), .057f);
            Handles.DrawDottedLine(frame.center, frame.prediction, 4f);
            if (frame.coreStrength > 0f)
            {
                Handles.color = new Color(.72f, .54f, 1f);
                Handles.DrawLine(frame.chest, frame.chest + .36f * frame.chestUp);
                Marker(frame.supportAnchor, Handles.color, .042f);
                if (frame.fallDirection.sqrMagnitude > .5f)
                {
                    Handles.color = new Color(1f, .32f, .55f);
                    Handles.ArrowHandleCap(0, frame.center, Quaternion.LookRotation(frame.fallDirection), .24f, EventType.Repaint);
                }
            }
            if (frame.landings > 0) Marker(frame.actual, Color.white, .065f);
            if (frame.swing < 0) return;
            if (frame.searchRadius > 0f)
            {
                Handles.color = new Color(.28f, .71f, 1f, .64f);
                Handles.DrawWireDisc(frame.launch, Vector3.up, frame.searchRadius);
                Marker(frame.capture, new Color(.28f, .71f, 1f), .065f);
            }
            Marker(frame.nominal, Color.gray, .075f);
            Marker(frame.selected, Color.cyan, .075f);
            Marker(frame.target, Color.yellow, .09f);
            if (frame.hasNextFooting) Marker(frame.nextFooting, new Color(.45f, .9f, 1f), .08f);
            Marker(frame.foot, Color.yellow, .045f);
            Handles.DrawAAPolyLine(2f, frame.trajectory);
            if (showCandidates)
                foreach (var candidate in frame.candidates)
                    Marker(candidate.point, candidate.reason == null ? Color.cyan : Color.red, .035f);
        }

        static void Marker(Vector3 point, Color color, float size)
        {
            Handles.color = color;
            Handles.SphereHandleCap(0, point, Quaternion.identity, size, EventType.Repaint);
        }
    }
}
