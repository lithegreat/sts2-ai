using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Seeding;
using Sts2Rl.Contracts.Vocab;
using Sts2Rl.Inference;
using Sts2Rl.Inference.SpireNet;

namespace Sts2Rl.Tests;

internal static partial class Program
{
    private static readonly string RepoRoot = FindRepoRoot();
    private static string AllowlistPath => Path.Combine(RepoRoot, "schemas", "canary_allowlist.json");
    private static string SeedSchemaPath => Path.Combine(RepoRoot, "schemas", "seed_domains_v1.json");
    private static string VocabPath => Path.Combine(RepoRoot, "schemas", "vocab_v1.json");

    private static int Main(string[] args)
    {
        if (args.Length >= 3 && args[0] == "--infer-s2m")
        {
            return RunInferS2m(args[1], args[2]);
        }
        if (args.Length >= 3 && args[0] == "--infer-snm")
        {
            return RunInferSnm(args[1], args[2]);
        }

        var emitFixtures = args.Contains("--emit-fixtures", StringComparer.Ordinal);
        var tests = new (string Name, Action Test)[]
        {
            ("frame_envelope", FrameEnvelope),
            ("hidden_state_invariance", HiddenStateInvariance),
            ("canonical_draw_pile_100_shuffles", CanonicalDrawPile100Shuffles),
            ("map_canonicalization", MapCanonicalization),
            ("unknown_intent_canonicalization", UnknownIntentCanonicalization),
            ("action_space_v2", ActionSpaceV2),
            ("vocab_v1_contract", VocabV1Contract),
            ("canary_field_audit", CanaryFieldAudit),
            ("v4_fields_invariance_and_canonicalization", V4FieldsInvarianceAndCanonicalization),
            ("seed_domains_isolated", SeedDomainsIsolated),
            ("player_ux_guard_rules", PlayerUxGuardRules),
            ("player_action_deduplicator", PlayerActionDeduplicatorTest),
            ("player_failure_circuit_breaker", PlayerFailureCircuitBreakerTest),
            ("character_model_resolver", CharacterModelResolverTest),
            ("hud_geometry_and_preferences", HudGeometryAndPreferencesTest),
            ("save_load_and_multiplayer_resync", SaveLoadAndMultiplayerResyncTest),
            ("coop_yield_guard", CoopYieldGuardTest)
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

        if (emitFixtures)
        {
            var worldA = FixtureFactory.CreateWorldA();
            EmitFixture("world_a", FixtureFactory.EncodeWorld(worldA));
            EmitFixture("world_b", FixtureFactory.EncodeWorld(FixtureFactory.CreateWorldB()));
            EmitFixture("visible_mutation",
                ObservationEncoder.Encode(FixtureFactory.CreateVisibleMutation()));
            EmitFixture("world_a_mask",
                ActionSpace.PackMask(ActionSpace.BuildActionMask(FixtureFactory.MaterializeVisible(worldA))));
        }

        Console.WriteLine($"CSHARP_TESTS_PASSED {tests.Length}");
        return 0;
    }

    private static int RunInferS2m(string modelPath, string framePath)
    {
        var model = S2AiModel.LoadFromBytes(File.ReadAllBytes(modelPath));
        var obs = FixtureFactory.CreateVisibleBase();
        // Add rich multiplayer ally, orb, map topology, and choice tokens to cover every head.
        obs.Summary.PlayerCount = 2;
        obs.Player.OrbSlots = 3;
        obs.Player.Orbs.Add(new OrbToken { OrbId = 10, PassiveValue = 3, EvokeValue = 8 });
        var ally = new AllyToken { MonsterId = 4, Hp = 55, MaxHp = 70, Block = 5, IsPlayer = 1 };
        ally.Powers.Add(new PowerToken { PowerId = 3, Amount = 1, DisplayAmount = 1 });
        obs.Combat.Allies.Add(ally);
        obs.Map.Nodes.Add(new MapNodeToken { Col = 3, Row = 0, Kind = MapNodeKind.Ancient, Visited = 1 });
        obs.Map.Nodes.Add(new MapNodeToken { Col = 2, Row = 1, Kind = MapNodeKind.Monster, Visited = 0 });
        obs.Map.Nodes.Add(new MapNodeToken { Col = 4, Row = 1, Kind = MapNodeKind.Elite, Visited = 0 });
        obs.Map.Nodes.Add(new MapNodeToken { Col = 3, Row = 2, Kind = MapNodeKind.RestSite, Visited = 0 });
        obs.Summary.BossEncounterId = 42;
        obs.Summary.SecondBossEncounterId = 43;
        obs.Summary.ShopRemovalCount = 2;
        obs.Summary.ShopRemovalPrice = 125;
        obs.Summary.ActCombatsDone = 3;
        obs.Summary.ActElitesDone = 1;
        obs.Summary.LastEliteId = 55;
        obs.Summary.HistoryRoomSteps = 4;
        obs.Summary.HistoryLastAction = 12;
        obs.Summary.HistoryDeclinedRewards = 1;
        if (obs.Player.Relics.Count > 0)
        {
            obs.Player.Relics[0].TriggerArmed = 1;
        }
        obs.Combat.Enemies[0].PassiveTurnDamage = 9;
        obs.Combat.Enemies[0].PassiveLethal = 0;
        obs.Combat.TargetPreviews.Add(new HandTargetPreview { HandSlot = 0, EnemySlot = 0, Damage = 14, Lethal = 1 });
        obs.Combat.TargetPreviews.Add(new HandTargetPreview { HandSlot = 0, EnemySlot = 1, Damage = 9, Lethal = 0 });
        obs.Choices.ParentScreenKind = ScreenKind.Shop;
        obs.Choices.ParentItemIds.Add(88);
        obs.Choices.ParentItemIds.Add(44);
        obs.Combat.Enemies[0].VisibleIntent = new VisibleIntent
        {
            Kind = VisibleIntentKind.Attack,
            Damage = 12,
            Hits = 2,
            Block = 1,
            IntentFlags = (ushort)((1 << (int)VisibleIntentKind.Attack)
                | (1 << (int)VisibleIntentKind.Defend)
                | (1 << (int)VisibleIntentKind.Debuff))
        };
        obs.Map.Nodes.Add(new MapNodeToken { Col = 3, Row = 3, Kind = MapNodeKind.Boss, Visited = 0 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 0, ToLocal = 1 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 0, ToLocal = 2 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 1, ToLocal = 3 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 2, ToLocal = 3 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 3, ToLocal = 4 });
        obs.Map.CurrentNode = 0;
        obs.Choices.Options.Add(new OptionToken { OptionKind = OptionKind.MapChoice, EntityId = 0, Enabled = 1, Amount = 1, OptionFlags = (1u << 1) | (77u << 8), PreviewCostDelta = -1, PreviewDamageDelta = 4, PreviewBlockDelta = 3 });
        obs.Choices.Options.Add(new OptionToken { OptionKind = OptionKind.MapChoice, EntityId = 0, Enabled = 1, Amount = 2 });

        File.WriteAllBytes(framePath, ObservationEncoder.Encode(obs));

        // Warmup + timed run.
        var res = model.Predict(obs, temperature: 1.0f);
        var sw = Stopwatch.StartNew();
        res = model.Predict(obs, temperature: 1.0f);
        sw.Stop();

        var output = new
        {
            value = res.Value,
            has_aux_heads = res.HasAuxHeads,
            win_prob = res.WinProbability,
            post_hp_ratio = res.PredictedPostHpRatio,
            rem_floors = res.PredictedRemainingFloors,
            best_action = res.BestAction,
            latency_ms = sw.Elapsed.TotalMilliseconds,
            logits = res.Logits.Select(v => float.IsNegativeInfinity(v) ? (float?)null : v).ToArray(),
            probs = res.Probabilities,
        };
        Console.WriteLine(JsonSerializer.Serialize(output));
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
        Console.WriteLine(JsonSerializer.Serialize(output));
        return 0;
    }


    private static void EmitFixture(string name, byte[] bytes)
    {
        Console.WriteLine($"S2RL_FIXTURE {name} {Convert.ToHexString(bytes).ToLowerInvariant()}");
    }

    private static string FindRepoRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            if (Directory.Exists(Path.Combine(directory.FullName, "schemas")))
            {
                return directory.FullName;
            }

            directory = directory.Parent;
        }

        throw new InvalidOperationException("Could not locate repository root containing schemas/.");
    }

    private static void Assert(bool condition, string message)
    {
        if (!condition)
        {
            throw new InvalidOperationException(message);
        }
    }

    private static void AssertThrows<TException>(Action action, string message) where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException(message);
    }
}
