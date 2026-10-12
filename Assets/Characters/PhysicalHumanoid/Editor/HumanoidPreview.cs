using System;
using System.IO;
using UnityEngine;
using UnityEditor;
using UnityEngine.SceneManagement;
using Unity.MLAgents;

namespace Project.PhysicalHumanoid.Editor
{
    public static class HumanoidPreview
    {
        [MenuItem("Tools/RL Humanoid/Capture Standing Preview (Play Mode)")]
        public static void CaptureMenu() { Debug.Log(Capture()); }

        public static object Capture()
        {
            if (!EditorApplication.isPlaying) throw new InvalidOperationException("Capture the isolated character preview in Play Mode.");
            const int previewLayer = 31;
            var previousScene = SceneManager.GetActiveScene();
            var scene = SceneManager.CreateScene("__HumanoidPreview", new CreateSceneParameters(LocalPhysicsMode.Physics3D));
            SceneManager.SetActiveScene(scene);
            var previousTarget = RenderTexture.active;
            RenderTexture target = null;
            Texture2D image = null;
            try
            {
                var container = new GameObject("PreviewCharacterContainer"); container.SetActive(false);
                var prefab = AssetDatabase.LoadAssetAtPath<GameObject>(HumanoidBuilder.PrefabPath);
                var character = UnityEngine.Object.Instantiate(prefab, container.transform);
                character.GetComponent<HumanoidAgent>().enabled = false;
                UnityEngine.Object.DestroyImmediate(character.GetComponent<DecisionRequester>());
                character.GetComponent<JointPoseController>().enabled = false;
                foreach (var node in character.GetComponentsInChildren<Transform>(true)) node.gameObject.layer = previewLayer;
                container.SetActive(true);
                var rig = character.GetComponent<PhysicalHumanoidRig>();
                foreach (var body in rig.bodies) body.rigidbody.interpolation = RigidbodyInterpolation.None;
                rig.ResetToPose();
                foreach (var renderer in character.GetComponentsInChildren<SkinnedMeshRenderer>()) renderer.updateWhenOffscreen = true;

                var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
                floor.name = "PreviewGround"; floor.layer = previewLayer;
                floor.transform.position = new Vector3(0f, -0.1f, 0f); floor.transform.localScale = new Vector3(20f, 0.2f, 20f);
                floor.GetComponent<Renderer>().sharedMaterial = AssetDatabase.LoadAssetAtPath<Material>(HumanoidBuilder.Root + "/Physics/DebugGround.mat");
                var key = new GameObject("PreviewLight"); key.transform.rotation = Quaternion.Euler(38f, -35f, 0f);
                var light = key.AddComponent<Light>(); light.type = LightType.Directional; light.intensity = 1.2f;
                light.shadows = LightShadows.Soft; light.cullingMask = 1 << previewLayer;
                var cameraObject = new GameObject("PreviewCamera");
                cameraObject.transform.position = new Vector3(2.4f, 1.6f, 3.2f); cameraObject.transform.LookAt(new Vector3(0f, 0.95f, 0f));
                var camera = cameraObject.AddComponent<Camera>(); camera.enabled = false;
                camera.cullingMask = 1 << previewLayer; camera.fieldOfView = 34f; camera.nearClipPlane = 0.05f;
                camera.clearFlags = CameraClearFlags.SolidColor; camera.backgroundColor = new Color(0.12f, 0.16f, 0.20f);
                target = new RenderTexture(1000, 1000, 24, RenderTextureFormat.ARGB32); target.antiAliasing = 4;
                camera.targetTexture = target; camera.Render();
                RenderTexture.active = target;
                image = new Texture2D(target.width, target.height, TextureFormat.RGB24, false);
                image.ReadPixels(new Rect(0f, 0f, target.width, target.height), 0, 0); image.Apply();
                string output = Path.GetFullPath(Path.Combine(Application.dataPath, "../.mlagents/character/character-preview.png"));
                Directory.CreateDirectory(Path.GetDirectoryName(output)); File.WriteAllBytes(output, image.EncodeToPNG());
                return new { image = output, pose = "StandingPose", bodies = rig.bodies.Length };
            }
            finally
            {
                RenderTexture.active = previousTarget;
                if (image != null) UnityEngine.Object.DestroyImmediate(image);
                if (target != null) { target.Release(); UnityEngine.Object.DestroyImmediate(target); }
                SceneManager.SetActiveScene(previousScene); SceneManager.UnloadSceneAsync(scene);
            }
        }
    }
}
