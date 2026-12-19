using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Seeding;
using Sts2Rl.Contracts.Vocab;
using Sts2Rl.Inference;

namespace Sts2Rl.Tests;

internal static class Program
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
            ("character_model_resolver", CharacterModelResolverTest)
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
        var model = S2AiModel.LoadFromFile(modelPath);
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

    private static void FrameEnvelope()
    {
        var frame = ObservationEncoder.Encode(FixtureFactory.CreateVisibleBase());
        var second = ObservationEncoder.Encode(FixtureFactory.CreateVisibleBase());
        Assert(frame.SequenceEqual(second), "Encoding must be deterministic.");

        Assert(frame.Length > ObservationEncoder.HeaderFieldsBytes + ObservationEncoder.LengthPrefixBytes,
            "Frame must contain a payload.");
        Assert(frame[0] == (byte)'S' && frame[1] == (byte)'2' && frame[2] == (byte)'R' && frame[3] == (byte)'L',
            "Magic must be S2RL.");

        var version = BitConverter.ToUInt16(frame, 4);
        var flags = BitConverter.ToUInt16(frame, 6);
        var payloadLength = BitConverter.ToUInt32(frame, 8);
        Assert(version == ObservationEncoder.ProtocolVersion, "Unexpected protocol version.");
        Assert(flags == ObservationEncoder.HeaderFlags, "Unexpected header flags.");
        Assert(payloadLength == (uint)(frame.Length - 12), "Payload length prefix mismatch.");
    }

    private static void HiddenStateInvariance()
    {
        var worldA = FixtureFactory.CreateWorldA();
        var worldB = FixtureFactory.CreateWorldB();
        Assert(worldA.RngSeed != worldB.RngSeed, "Test worlds must differ in hidden seed.");
        Assert(!worldA.OrderedDrawEntries.SequenceEqual(worldB.OrderedDrawEntries),
            "Test worlds must differ in hidden draw order.");
        Assert(worldA.UnrevealedEventId != worldB.UnrevealedEventId, "Hidden event ids must differ.");
        Assert(worldA.FutureDropId != worldB.FutureDropId, "Hidden future drops must differ.");

        var frameA = FixtureFactory.EncodeWorld(worldA);
        var frameB = FixtureFactory.EncodeWorld(worldB);
        Assert(frameA.SequenceEqual(frameB), "Hidden state changes leaked into the C# frame.");

        var mutated = ObservationEncoder.Encode(FixtureFactory.CreateVisibleMutation());
        Assert(!mutated.SequenceEqual(frameA), "Positive control failed: visible HP change did not alter frame.");
    }

    private static void V4FieldsInvarianceAndCanonicalization()
    {
        // Verify TargetPreviews & ParentItemIds sort canonically and v4 96-dim FeatureExtractor stays invariant under draw shuffles.
        var a = FixtureFactory.CreateVisibleBase();
        a.Summary.ShopRemovalPrice = 100;
        a.Combat.TargetPreviews.Add(new HandTargetPreview { HandSlot = 1, EnemySlot = 0, Damage = 12, Lethal = 1 });
        a.Combat.TargetPreviews.Add(new HandTargetPreview { HandSlot = 0, EnemySlot = 1, Damage = 6, Lethal = 0 });
        a.Choices.ParentScreenKind = ScreenKind.Reward;
        a.Choices.ParentItemIds.Add(99);
        a.Choices.ParentItemIds.Add(12);

        var b = FixtureFactory.CreateVisibleBase();
        b.Summary.ShopRemovalPrice = 100;
        b.Combat.TargetPreviews.Add(new HandTargetPreview { HandSlot = 0, EnemySlot = 1, Damage = 6, Lethal = 0 });
        b.Combat.TargetPreviews.Add(new HandTargetPreview { HandSlot = 1, EnemySlot = 0, Damage = 12, Lethal = 1 });
        b.Choices.ParentScreenKind = ScreenKind.Reward;
        b.Choices.ParentItemIds.Add(12);
        b.Choices.ParentItemIds.Add(99);
        b.Combat.DrawPile.Reverse();

        Assert(ObservationEncoder.Encode(a).SequenceEqual(ObservationEncoder.Encode(b)),
            "v4 target previews / parent items / draw pile failed canonical invariance.");
        FeatureSequence fa = FeatureExtractor.Extract(a);
        FeatureSequence fb = FeatureExtractor.Extract(b);
        Assert(fa.TokenCount == fb.TokenCount && fa.TokenFeatures.SequenceEqual(fb.TokenFeatures),
            "v4 96-dim FeatureExtractor failed canonical invariance.");
    }

    private static void CanonicalDrawPile100Shuffles()
    {
        var reference = ObservationEncoder.Encode(FixtureFactory.CreateVisibleBase());
        var drawCards = new List<DrawPileEntry>
        {
            FixtureFactory.Entry(13, 0, 1),
            FixtureFactory.Entry(11, 1, 1),
            FixtureFactory.Entry(12, 0, 1),
            FixtureFactory.Entry(11, 0, 1),
            FixtureFactory.Entry(11, 1, 1),
            FixtureFactory.Entry(11, 0, 1)
        };

        var canonical = ObservationCanonicalizer.Normalize(FixtureFactory.CreateVisibleBase());
        Assert(canonical.Combat.DrawPile.Count == 4, "Draw pile must group into four canonical entries.");
        Assert(canonical.Combat.DrawPile.Select(e => (e.CardId, e.UpgradeLevel, e.Count)).SequenceEqual(
            new (ushort, byte, ushort)[] { (11, 0, 2), (11, 1, 2), (12, 0, 1), (13, 0, 1) }),
            "Canonical draw pile grouping/order is wrong.");

        var rng = new Random(20261218);
        for (var iteration = 0; iteration < 100; iteration++)
        {
            var shuffled = drawCards
                .Select(e => new DrawPileEntry { CardId = e.CardId, UpgradeLevel = e.UpgradeLevel, Count = e.Count })
                .ToList();
            for (var i = shuffled.Count - 1; i > 0; i--)
            {
                var j = rng.Next(i + 1);
                (shuffled[i], shuffled[j]) = (shuffled[j], shuffled[i]);
            }

            var snapshot = FixtureFactory.CreateVisibleBase();
            snapshot.Combat.DrawPile = shuffled;
            var frame = ObservationEncoder.Encode(snapshot);
            Assert(frame.SequenceEqual(reference),
                $"Draw pile order leaked on shuffle iteration {iteration}.");
        }
    }

    private static void MapCanonicalization()
    {
        var snapshot = FixtureFactory.CreateVisibleBase();
        snapshot.Summary.ScreenKind = ScreenKind.Map;
        snapshot.Map = new MapState
        {
            Nodes =
            [
                Node(2, 1, MapNodeKind.Monster, 0), // old 0 -> new 4
                Node(0, 0, MapNodeKind.Monster, 1), // old 1 -> new 0
                Node(1, 0, MapNodeKind.Monster, 1), // old 2 -> new 1
                Node(0, 1, MapNodeKind.Event, 0),   // old 3 -> new 2
                Node(1, 1, MapNodeKind.Elite, 0)    // old 4 -> new 3
            ],
            Edges =
            [
                new MapEdge { FromLocal = 0, ToLocal = 1 },
                new MapEdge { FromLocal = 1, ToLocal = 2 },
                new MapEdge { FromLocal = 1, ToLocal = 2 },
                new MapEdge { FromLocal = 3, ToLocal = 0 },
                new MapEdge { FromLocal = 2, ToLocal = 4 }
            ],
            CurrentNode = 3
        };

        var canonical = ObservationCanonicalizer.Normalize(snapshot);
        Assert(canonical.Map.CurrentNode == 2, "Current map node was not remapped.");
        Assert(canonical.Map.Nodes.Select(n => (n.Col, n.Row, n.Kind)).SequenceEqual(new[]
        {
            ((byte)0, (byte)0, MapNodeKind.Monster),
            ((byte)1, (byte)0, MapNodeKind.Monster),
            ((byte)0, (byte)1, MapNodeKind.Event),
            ((byte)1, (byte)1, MapNodeKind.Elite),
            ((byte)2, (byte)1, MapNodeKind.Monster)
        }), "Map nodes are not canonically ordered.");
        Assert(canonical.Map.Edges.Select(e => (e.FromLocal, e.ToLocal)).SequenceEqual(new[]
        {
            ((ushort)0, (ushort)1),
            ((ushort)1, (ushort)3),
            ((ushort)2, (ushort)4),
            ((ushort)4, (ushort)0)
        }), "Map edges were not remapped, sorted, and deduplicated.");

        var duplicate = FixtureFactory.CreateVisibleBase();
        duplicate.Map.Nodes =
        [
            Node(1, 1, MapNodeKind.Monster, 0),
            Node(1, 1, MapNodeKind.Event, 0)
        ];
        AssertThrows<ObservationFormatException>(() => ObservationCanonicalizer.Normalize(duplicate),
            "Duplicate map coordinates must be rejected.");

        var badEdge = FixtureFactory.CreateVisibleBase();
        badEdge.Map.Nodes = [Node(0, 0, MapNodeKind.Monster, 0)];
        badEdge.Map.Edges = [new MapEdge { FromLocal = 0, ToLocal = 4 }];
        AssertThrows<ObservationFormatException>(() => ObservationCanonicalizer.Normalize(badEdge),
            "Out-of-range map edge references must be rejected.");
    }

    private static void UnknownIntentCanonicalization()
    {
        var snapshot = FixtureFactory.CreateVisibleBase();
        snapshot.Combat.Enemies[1].VisibleIntent = new VisibleIntent
        {
            Kind = VisibleIntentKind.Unknown,
            Damage = 123,
            Hits = 4,
            Block = 88,
            IntentFlags = (ushort)0x0FFE
        };
        var canonical = ObservationCanonicalizer.Normalize(snapshot);
        var intent = canonical.Combat.Enemies[1].VisibleIntent;
        Assert(intent.Kind == VisibleIntentKind.Unknown && intent.Damage == 0 && intent.Hits == 0 && intent.Block == 0 && intent.IntentFlags == 0,
            "Unknown intent must not carry numbers or flags.");

        var attack = ObservationCanonicalizer.Normalize(FixtureFactory.CreateVisibleBase())
            .Combat.Enemies[0].VisibleIntent;
        Assert(attack.Kind == VisibleIntentKind.Attack && attack.Damage == 12 && attack.Hits == 1
            && (attack.IntentFlags & (1 << (int)VisibleIntentKind.Attack)) != 0,
            "Visible attack intent and flags must be preserved.");
    }

    private static void ActionSpaceV2()
    {
        var snapshot = FixtureFactory.CreateVisibleBase();
        var mask = ActionSpace.BuildActionMask(snapshot);
        Assert(mask.Length == ActionSpace.ActionCount && ActionSpace.ActionCount == 539,
            "Action count must be 539.");
        Assert(mask[ActionSpace.EndTurnOrConfirm], "EndTurn must be legal in combat.");
        Assert(mask[ActionSpace.PlayCard(0, 1)] && mask[ActionSpace.PlayCard(0, 2)],
            "Enemy-targeted card must target both enemies.");
        Assert(mask[ActionSpace.PlayCard(1, 0)], "Self-targeted card must use target slot 0.");
        Assert(mask[ActionSpace.UsePotion(0, 1)] && mask[ActionSpace.UsePotion(0, 2)] && !mask[ActionSpace.UsePotion(0, 0)],
            "Enemy-targeted potion must target enemies only.");
        Assert(mask[ActionSpace.DiscardPotion(0)] && !mask[ActionSpace.DiscardPotion(1)],
            "Only non-empty discardable potion slot may be discarded.");
        var packed = ActionSpace.PackMask(mask);
        Assert(packed.Length == ActionSpace.MaskBytes && ActionSpace.MaskBytes == 68,
            "Packed action mask must be 68 bytes.");

        // Multiplayer co-op ally targeting check.
        snapshot.Summary.PlayerCount = 2;
        snapshot.Combat.Allies =
        [
            new AllyToken { MonsterId = 2, IsPlayer = 1, Hp = 50, MaxHp = 70, Block = 4 }
        ];
        snapshot.Combat.Hand.Add(FixtureFactory.Card(
            16, upgrade: 0, costKind: CardCostKind.Normal, cost: 1, target: CardTargetKind.AnyPlayer,
            playable: 1, previewDamage: 0, previewBlock: 6, previewHits: 0));
        var mpMask = ActionSpace.BuildActionMask(snapshot);
        Assert(mpMask[ActionSpace.PlayCard(2, 0)] && mpMask[ActionSpace.PlayCard(2, ActionSpace.AllyTargetStart)],
            "AnyPlayer card in co-op must allow self (slot 0) and ally 0 (slot 13).");
        Assert(!mpMask[ActionSpace.PlayCard(2, ActionSpace.AllyTargetStart + 1)],
            "Non-existent ally slot must stay masked.");
    }

    private static void VocabV1Contract()
    {
        var vocab = VocabTable.LoadFromFile(VocabPath);
        Assert(vocab.VocabVersion == 1, "Expected vocab version 1.");
        Assert(vocab.VocabSize > 1500, "Expected full multi-character vocab.");
        Assert(vocab.GetId(null) == VocabTable.NoneId && vocab.GetId("NONE") == VocabTable.NoneId,
            "NONE must map to 0.");
        Assert(vocab.GetId("DOES_NOT_EXIST") == VocabTable.UnknownId,
            "Unknown keys must map to UNKNOWN=1.");
        foreach (var expected in new[]
        {
            "CHARACTER.IRONCLAD",
            "CHARACTER.SILENT",
            "CHARACTER.DEFECT",
            "CHARACTER.NECROBINDER",
            "CHARACTER.REGENT",
            "CHARACTER.FOOL",
            "CARD.BASH",
            "RELIC.BURNING_BLOOD",
            "ORB.LIGHTNING_ORB",
            "REST_SITE_OPTION.SMITH_REST_SITE_OPTION"
        })
        {
            var id = vocab.GetId(expected);
            Assert(id >= 2 && vocab.GetKey(id) == expected, $"Missing vocab entry: {expected}");
        }
    }

    private static void CanaryFieldAudit()
    {
        var assembly = typeof(ObservationEncoder).Assembly;
        var report = CanaryAuditor.AuditContracts(assembly, AllowlistPath);
        if (report.Findings.Count > 0)
        {
            var details = string.Join("; ", report.Findings.Select(f => $"{f.Path} ({f.Token})"));
            throw new InvalidOperationException($"Canary audit found forbidden DTO names: {details}");
        }

        Assert(report.Exemptions.Count == 0, "Canary audit must not require exemptions.");
        Assert(report.CheckedNames.Count >= 60, "Canary audit checked too few DTO names.");

        var planted = new (string Path, string Name)[]
        {
            ("planted:NextMoveId", "NextMoveId"),
            ("planted:RngState", "RngState"),
            ("planted:HiddenEventId", "HiddenEventId"),
            ("planted:DrawOrder", "DrawOrder"),
            ("planted:NextIntentKind", "NextIntentKind"),
            ("planted:FutureDropId", "FutureDropId"),
            ("planted:Guid", "Guid"),
            ("planted:SeedValue", "SeedValue")
        };
        var plantedReport = CanaryAuditor.AuditNames(planted, AllowlistPath);
        Assert(plantedReport.Findings.Count == planted.Length,
            "Positive canary controls must all be flagged.");

        var clean = new (string Path, string Name)[]
        {
            ("clean:PreviewDamage", "PreviewDamage"),
            ("clean:VisibleIntent", "VisibleIntent")
        };
        var cleanReport = CanaryAuditor.AuditNames(clean, AllowlistPath);
        Assert(cleanReport.Findings.Count == 0, "Clean field names were falsely flagged.");
    }

    private static void SeedDomainsIsolated()
    {
        Assert(SeedRules.Create(SeedDomain.Training, 0) == 0u, "Training seed 0 mismatch.");
        Assert(SeedRules.Create(SeedDomain.Training, SeedRules.MaxSeedIndex) == 0x7FFFFFFFu,
            "Training max seed mismatch.");
        Assert(SeedRules.Create(SeedDomain.Evaluation, 0) == 0x80000000u,
            "Evaluation seed 0 mismatch.");
        Assert(SeedRules.Create(SeedDomain.Evaluation, SeedRules.MaxSeedIndex) == 0xFFFFFFFFu,
            "Evaluation max seed mismatch.");

        var training = SeedRules.TrainingSeeds(0, 4096).ToHashSet();
        var evaluation = SeedRules.EvaluationSeeds(0, 4096).ToHashSet();
        Assert(training.Count == 4096 && evaluation.Count == 4096, "Seed manifests have wrong sizes.");
        Assert(!training.Overlaps(evaluation), "Training/evaluation seeds overlap.");
        Assert(training.All(s => SeedRules.DomainOf(s) == SeedDomain.Training), "Training domain mismatch.");
        Assert(evaluation.All(s => SeedRules.DomainOf(s) == SeedDomain.Evaluation), "Evaluation domain mismatch.");
        Assert(SeedRules.IsInDomain(0x80000000u, SeedDomain.Evaluation), "Boundary check failed.");

        AssertThrows<ArgumentOutOfRangeException>(
            () => SeedRules.Create(SeedDomain.Training, SeedRules.MaxSeedIndex + 1),
            "Overflowing seed index must be rejected.");
        AssertThrows<ArgumentOutOfRangeException>(
            () => SeedRules.Create((SeedDomain)9, 1),
            "Unknown seed domain must be rejected.");
        AssertThrows<ArgumentOutOfRangeException>(
            () => SeedRules.TrainingSeeds(SeedRules.MaxSeedIndex, 2).ToList(),
            "Cross-domain seed range must be rejected.");

        using var document = JsonDocument.Parse(File.ReadAllText(SeedSchemaPath, Encoding.UTF8));
        var domains = document.RootElement.GetProperty("domains");
        var trainRange = domains.GetProperty("Training").GetProperty("seed_range");
        var evalRange = domains.GetProperty("Evaluation").GetProperty("seed_range");
        Assert(trainRange[0].GetUInt32() == 0u && trainRange[1].GetUInt32() == SeedRules.MaxSeedIndex,
            "Training range in schema does not match code.");
        Assert(evalRange[0].GetUInt32() == SeedRules.DomainBit && evalRange[1].GetUInt32() == uint.MaxValue,
            "Evaluation range in schema does not match code.");
    }

    private static void PlayerUxGuardRules()
    {
        // 1. Pointless potion discard in combat must be blocked while keeping legal alternatives.
        var combatObs = FixtureFactory.CreateVisibleBase();
        var combatMask = ActionSpace.BuildActionMask(combatObs);
        int discardAct = ActionSpace.DiscardPotion(0);
        int endTurnAct = ActionSpace.EndTurnOrConfirm;
        Assert(combatMask[discardAct] && combatMask[endTurnAct], "Combat fixture should allow discard and end turn.");

        var rawProbs = new float[ActionSpace.ActionCount];
        rawProbs[discardAct] = 0.80f;
        rawProbs[endTurnAct] = 0.20f;
        var raw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = rawProbs,
            Value = 0.5f,
            BestAction = discardAct
        };
        var guarded = PlayerUxGuard.Apply(combatObs, raw, combatMask);
        Assert(guarded.WasOverridden && guarded.BestAction == endTurnAct && guarded.Probabilities[discardAct] == 0f,
            "UXGuard must block pointless potion discard in combat.");

        // 2. On NRewardsScreen (has Proceed/CardReward), claim free Relic/Gold before CardReward or Proceed.
        var rewardObs = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.Reward, TotalFloor = 3 },
            Player = new PlayerState { CharacterId = 2, Hp = 60, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardReward, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.RelicReward, EntityId = 42, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 }
                ]
            }
        };
        var rewardMask = ActionSpace.BuildActionMask(rewardObs);
        int cardOpt = ActionSpace.SelectOption(0);
        int relicOpt = ActionSpace.SelectOption(1);
        int proceedOpt = ActionSpace.SelectOption(2);
        var rewardProbs = new float[ActionSpace.ActionCount];
        rewardProbs[cardOpt] = 0.50f;
        rewardProbs[proceedOpt] = 0.35f;
        rewardProbs[relicOpt] = 0.15f;
        var rewardRaw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = rewardProbs,
            Value = 1.0f,
            BestAction = cardOpt
        };
        var rewardGuarded = PlayerUxGuard.Apply(rewardObs, rewardRaw, rewardMask);
        Assert(rewardGuarded.WasOverridden && rewardGuarded.BestAction == relicOpt,
            "UXGuard must prioritize free Relic/Gold over CardReward and Proceed on reward lists.");

        // 3. On standalone Boss/Relic choice screen (only RelicReward + Skip), Skip stays legal.
        var relicChoiceObs = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.Reward, TotalFloor = 17 },
            Player = new PlayerState { CharacterId = 2, Hp = 60, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.RelicReward, EntityId = 42, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.Skip, Enabled = 1 }
                ]
            }
        };
        var relicChoiceMask = ActionSpace.BuildActionMask(relicChoiceObs);
        int skipOpt = ActionSpace.SelectOption(1);
        var relicChoiceProbs = new float[ActionSpace.ActionCount];
        relicChoiceProbs[ActionSpace.SelectOption(0)] = 0.25f;
        relicChoiceProbs[skipOpt] = 0.75f;
        var relicChoiceRaw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = relicChoiceProbs,
            Value = 0.0f,
            BestAction = skipOpt
        };
        var relicChoiceGuarded = PlayerUxGuard.Apply(relicChoiceObs, relicChoiceRaw, relicChoiceMask);
        Assert(!relicChoiceGuarded.WasOverridden && relicChoiceGuarded.BestAction == skipOpt,
            "Standalone relic selection screen must keep Skip legal.");

        // 4. Full potion slots on Reward screen with PotionReward must allow DiscardPotion.
        var swapObs = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.Reward, TotalFloor = 5 },
            Player = new PlayerState
            {
                CharacterId = 2,
                Hp = 60,
                MaxHp = 80,
                PotionSlots =
                [
                    new PotionToken { PotionId = 10, Discardable = 1 },
                    new PotionToken { PotionId = 11, Discardable = 1 }
                ]
            },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.PotionReward, EntityId = 12, Enabled = 0 },
                    new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 }
                ]
            }
        };
        var swapMask = ActionSpace.BuildActionMask(swapObs);
        var swapProbs = new float[ActionSpace.ActionCount];
        swapProbs[ActionSpace.DiscardPotion(0)] = 0.90f;
        swapProbs[ActionSpace.SelectOption(1)] = 0.10f;
        var swapRaw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = swapProbs,
            Value = 0.0f,
            BestAction = ActionSpace.DiscardPotion(0)
        };
        var swapGuarded = PlayerUxGuard.Apply(swapObs, swapRaw, swapMask);
        Assert(!swapGuarded.WasOverridden && swapGuarded.BestAction == ActionSpace.DiscardPotion(0),
            "UXGuard must allow discarding a potion when slots are full and a potion is offered.");
    }

    private static void PlayerActionDeduplicatorTest()
    {
        var dedup = new ActionDeduplicator(cooldownMs: 1500, cycleWindow: 6);
        var stateA = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.CardSelect, TotalFloor = 4, SelectMin = 2, SelectMax = 2, SelectedCount = 0 },
            Player = new PlayerState { CharacterId = 2, Hp = 70, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 1 }
                ]
            }
        };

        dedup.ObserveState(stateA, out ulong hashA);
        int act0 = ActionSpace.SelectOption(0);
        Assert(!dedup.ShouldSuppressDuplicate(hashA, act0, 100), "First dispatch must not be suppressed.");
        dedup.RecordDispatched(hashA, act0, 100);
        Assert(dedup.ShouldSuppressDuplicate(hashA, act0, 500), "Duplicate dispatch on identical untransitioned frame must be suppressed.");
        Assert(!dedup.ShouldSuppressDuplicate(hashA, act0, 1700), "Suppression must expire after cooldown.");

        // Legitimate second selection of identical card advances SelectedCount -> different hash, immediately allowed.
        var stateB = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.CardSelect, TotalFloor = 4, SelectMin = 2, SelectMax = 2, SelectedCount = 1 },
            Player = new PlayerState { CharacterId = 2, Hp = 70, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 0 },
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 1 }
                ]
            }
        };
        dedup.RecordDispatched(hashA, act0, 2000);
        bool advanced = dedup.ObserveState(stateB, out ulong hashB);
        Assert(advanced && hashB != hashA, "Incrementing SelectedCount must produce a distinct state signature.");
        Assert(!dedup.ShouldSuppressDuplicate(hashB, ActionSpace.SelectOption(1), 2050),
            "Progressed state must allow immediate next selection.");

        // Simulate A -> B -> A loop and verify cycle-ban on B's returning action.
        int act1 = ActionSpace.SelectOption(1);
        dedup.RecordDispatched(hashB, act1, 2100);
        dedup.ObserveState(stateA, out ulong hashA2);
        Assert(hashA2 == hashA, "Returning to identical state must match original hash.");
        var bannedFromB = dedup.GetCycleBannedActions(hashB);
        Assert(bannedFromB != null && bannedFromB.Contains(act1),
            "Returning to a previously seen non-combat state must ban the cycling action.");
    }

    private static void PlayerFailureCircuitBreakerTest()
    {
        var breaker = new FailureCircuitBreaker(maxConsecutiveFailures: 5);
        for (int i = 1; i <= 4; i++)
        {
            Assert(!breaker.RecordFailure($"err {i}"), $"Failure {i}/5 must not trip circuit breaker yet.");
        }
        Assert(breaker.RecordFailure("err 5") && breaker.IsTripped, "5th consecutive failure must trip circuit breaker.");
        breaker.RecordSuccess();
        Assert(!breaker.IsTripped && breaker.ConsecutiveFailures == 0, "Success must reset circuit breaker.");
    }

    private static void CharacterModelResolverTest()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"sts2rl_model_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string modelsDir = Path.Combine(tempDir, "models");
            Directory.CreateDirectory(modelsDir);
            string defaultModel = Path.Combine(tempDir, "model.s2m");
            string ironcladModel = Path.Combine(modelsDir, "IRONCLAD.s2m");
            string silentModel = Path.Combine(modelsDir, "SILENT.s2m");
            File.WriteAllBytes(defaultModel, [1]);
            File.WriteAllBytes(ironcladModel, [2]);
            File.WriteAllBytes(silentModel, [3]);

            var (icPath, icTag) = CharacterModelResolver.Resolve(tempDir, "IRONCLAD");
            Assert(string.Equals(icPath, ironcladModel, StringComparison.OrdinalIgnoreCase) && icTag == "IRONCLAD.s2m",
                "Exact per-character model must be selected first.");

            var (siPath, siTag) = CharacterModelResolver.Resolve(tempDir, "CHARACTER.THE_SILENT");
            Assert(string.Equals(siPath, silentModel, StringComparison.OrdinalIgnoreCase) && siTag == "SILENT.s2m",
                "Prefixed CHARACTER.THE_SILENT key must resolve to SILENT.s2m.");

            var (fbPath, fbTag) = CharacterModelResolver.Resolve(tempDir, "DEFECT");
            Assert(string.Equals(fbPath, defaultModel, StringComparison.OrdinalIgnoreCase) && fbTag == "model.s2m",
                "Missing character-specific model must fall back to model.s2m.");
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    private static MapNodeToken Node(byte col, byte row, MapNodeKind kind, byte visited) => new()
    {
        Col = col,
        Row = row,
        Kind = kind,
        Visited = visited
    };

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
