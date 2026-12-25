using System.Diagnostics;
using System.Text.Json;
using Sts2Rl.Inference;
using Sts2Rl.Inference.SpireNet;

namespace Sts2Rl.Tests;

internal static partial class Program
{
    private static int Main(string[] args)
    {
        if (args.Length >= 3 && args[0] == "--infer-snm")
        {
            return RunInferSnm(args[1], args[2]);
        }

        var tests = new (string Name, Action Test)[]
        {
            ("spirenet_cycle_guard", SpireNetCycleGuardTest),
            ("player_failure_circuit_breaker", PlayerFailureCircuitBreakerTest),
            ("character_model_resolver", CharacterModelResolverTest),
            ("hud_geometry_and_preferences", HudGeometryAndPreferencesTest),
            ("hud_localization", HudLocalizationTest),
            ("save_load_and_multiplayer_resync", SaveLoadAndMultiplayerResyncTest),
            ("coop_yield_guard", CoopYieldGuardTest),
            ("prediction_cache", PredictionCacheTest),
            ("win_rate_delta", WinRateDeltaTest)
        };

        var failed = 0;
        foreach (var (name, test) in tests)
        {
            try
            {
                test();
                Console.WriteLine($"PASS {name}");
            }
            catch (Exception ex)
            {
                failed++;
                Console.Error.WriteLine($"FAIL {name}: {ex.Message}");
                Console.Error.WriteLine(ex);
            }
        }

        if (failed > 0)
        {
            return 1;
        }

        Console.WriteLine($"CSHARP_TESTS_PASSED {tests.Length}");
        return 0;
    }

    private static int RunInferSnm(string modelPath, string framePath)
    {
        var model = SpireNetModel.LoadFromBytes(File.ReadAllBytes(modelPath));
        byte[] frameBytes = File.ReadAllBytes(framePath);
        // Warmup + timed inference
        SpireNetPrediction res = model.Predict(frameBytes);
        var sw = Stopwatch.StartNew();
        res = model.Predict(frameBytes);
        sw.Stop();

        var output = new
        {
            value = res.Value,
            win_prob = res.WinProbability,
            rem_floors = res.PredictedRemainingFloors,
            post_hp_ratio = res.PredictedPostHpRatio,
            best_action = res.BestAction,
            latency_ms = sw.Elapsed.TotalMilliseconds,
            logits = res.Logits,
            probs = res.Probabilities,
        };
        // Win probability is NaN for models without multi-seat outcome heads.
        Console.WriteLine(JsonSerializer.Serialize(output, new JsonSerializerOptions
        {
            NumberHandling = System.Text.Json.Serialization.JsonNumberHandling.AllowNamedFloatingPointLiterals,
        }));
        return 0;
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }
}
