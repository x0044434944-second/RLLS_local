using System;
using System.IO;
using UnityEngine;
using Unity.MLAgents;

namespace Project.PhysicalHumanoid
{
    [Serializable]
    public sealed class WalkEpisodeResult
    {
        public int lane, stage, episode, validSteps, invalidLandings, jumps, groundBody;
        public bool success;
        public string reason;
        public float seconds, progress, length, validStepDistance, reward, rfcForceRms, rfcSaturation,
            meanTiltDegrees, footSlip, velocityError, assistanceStrength, obstacleScale, endingCrossTrack, pelvisClearance;
        public Vector3 endingPosition;
    }

    [DefaultExecutionOrder(-200)]
    public sealed class WalkTrainingSession : MonoBehaviour
    {
        public static WalkTrainingSession Instance { get; private set; }
        public bool evaluation;
        public int evaluationStage = 3, seed = 71;
        public float assistanceStrength = 1f;
        public string episodeLog;
        public int TotalEpisodes { get; private set; }
        public int Stage => evaluation ? evaluationStage : Mathf.RoundToInt(Academy.Instance.EnvironmentParameters.GetWithDefault("walk_stage", 0f));

        void Awake()
        {
            Instance = this;
            var arguments = Environment.GetCommandLineArgs();
            for (int i = 0; i < arguments.Length; i++)
            {
                if (arguments[i] == "--walk-eval") evaluation = true;
                if (i + 1 >= arguments.Length) continue;
                if (arguments[i] == "--walk-log") episodeLog = arguments[++i];
                else if (arguments[i] == "--walk-stage") evaluationStage = int.Parse(arguments[++i]);
                else if (arguments[i] == "--walk-seed") seed = int.Parse(arguments[++i]);
                else if (arguments[i] == "--walk-rfc") assistanceStrength = float.Parse(arguments[++i], System.Globalization.CultureInfo.InvariantCulture);
            }
            UnityEngine.Random.InitState(seed);
            if (!string.IsNullOrEmpty(episodeLog)) Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(episodeLog)));
            if (Application.isBatchMode)
                foreach (var camera in FindObjectsOfType<Camera>()) camera.enabled = false;
        }

        public void Record(WalkEpisodeResult report)
        {
            TotalEpisodes++;
            if (!string.IsNullOrEmpty(episodeLog)) File.AppendAllText(episodeLog, JsonUtility.ToJson(report) + Environment.NewLine);
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("Walk/Success", report.success ? 1f : 0f);
            stats.Add("Walk/Stage", report.stage);
            stats.Add("Walk/Progress", report.progress);
            stats.Add("Walk/ValidSteps", report.validSteps);
            stats.Add("Walk/StepDistance", report.validStepDistance);
            stats.Add("Walk/JumpEvents", report.jumps);
            stats.Add("Walk/RFCForceRMS", report.rfcForceRms);
            stats.Add("Walk/RFCSaturation", report.rfcSaturation);
            stats.Add("Walk/TorsoTilt", report.meanTiltDegrees);
            stats.Add("Walk/FootSlip", report.footSlip);
        }
        void OnDestroy() { if (Instance == this) Instance = null; }
    }
}
