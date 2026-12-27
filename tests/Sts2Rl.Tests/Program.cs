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
        if (args.Length >= 3 && args[0] == "--bench-snm")
        {
            int iters = args.Length >= 4 && int.TryParse(args[3], out int n) && n > 0 ? n : 15;
            return RunBenchSnm(args[1], args[2], iters);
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
            ("potion_discard_guard", PotionDiscardGuardTest),
            ("ux_guard_rules", UxGuardRulesTest),
            ("action_queue_activity_classifier", ActionQueueActivityClassifierTest),
            ("prediction_cache", PredictionCacheTest),
            ("win_rate_delta", WinRateDeltaTest),
            ("resident_int8_weight_matrix", ResidentInt8WeightMatrixTest)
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

    private static int RunBenchSnm(string modelPath, string framePath, int iters)
    {
        byte[] modelBytes = File.ReadAllBytes(modelPath);
        byte[] frameBytes = File.ReadAllBytes(framePath);

        // Warmup load + timed load
        SpireNetModel model = SpireNetModel.LoadFromBytes(modelBytes);
        var loadTimes = new double[3];
        long loadAlloc = 0;
        for (int i = 0; i < loadTimes.Length; i++)
        {
            long before = GC.GetTotalAllocatedBytes(precise: true);
            var swLoad = Stopwatch.StartNew();
            model = SpireNetModel.LoadFromBytes(modelBytes);
            swLoad.Stop();
            loadTimes[i] = swLoad.Elapsed.TotalMilliseconds;
            loadAlloc = GC.GetTotalAllocatedBytes(precise: true) - before;
        }
        Array.Sort(loadTimes);

        // Warmup inference (JIT + tiered PGO)
        SpireNetPrediction res = model.Predict(frameBytes);
        for (int i = 0; i < 3; i++) res = model.Predict(frameBytes);

        using Process proc = Process.GetCurrentProcess();
        var wallTimes = new double[iters];
        TimeSpan cpuBefore = proc.TotalProcessorTime;
        long allocBefore = GC.GetTotalAllocatedBytes(precise: true);
        for (int i = 0; i < iters; i++)
        {
            var sw = Stopwatch.StartNew();
            res = model.Predict(frameBytes);
            sw.Stop();
            wallTimes[i] = sw.Elapsed.TotalMilliseconds;
        }
        long allocAfter = GC.GetTotalAllocatedBytes(precise: true);
        TimeSpan cpuAfter = proc.TotalProcessorTime;
        Array.Sort(wallTimes);

        var output = new
        {
            model = Path.GetFileName(modelPath),
            d_model = model.DModel,
            n_layers = model.NLayers,
            load_ms = Math.Round(loadTimes[loadTimes.Length / 2], 2),
            load_alloc_mb = Math.Round(loadAlloc / (1024.0 * 1024.0), 2),
            infer_wall_ms = Math.Round(wallTimes[iters / 2], 2),
            infer_cpu_ms = Math.Round((cpuAfter - cpuBefore).TotalMilliseconds / iters, 2),
            infer_alloc_kb = Math.Round((allocAfter - allocBefore) / (1024.0 * iters), 1),
            best_action = res.BestAction,
            value = res.Value,
        };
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
