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
            ("seed_domains_isolated", SeedDomainsIsolated)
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
        obs.Map.Nodes.Add(new MapNodeToken { Col = 3, Row = 3, Kind = MapNodeKind.Shop, Visited = 0 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 0, ToLocal = 1 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 0, ToLocal = 2 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 1, ToLocal = 3 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 2, ToLocal = 3 });
        obs.Map.Edges.Add(new MapEdge { FromLocal = 3, ToLocal = 4 });
        obs.Map.CurrentNode = 0;
        obs.Choices.Options.Add(new OptionToken { OptionKind = OptionKind.MapChoice, EntityId = 0, Enabled = 1, Amount = 1 });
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
            Block = 88
        };
        var canonical = ObservationCanonicalizer.Normalize(snapshot);
        var intent = canonical.Combat.Enemies[1].VisibleIntent;
        Assert(intent.Kind == VisibleIntentKind.Unknown && intent.Damage == 0 && intent.Hits == 0 && intent.Block == 0,
            "Unknown intent must not carry numbers.");

        var attack = ObservationCanonicalizer.Normalize(FixtureFactory.CreateVisibleBase())
            .Combat.Enemies[0].VisibleIntent;
        Assert(attack.Kind == VisibleIntentKind.Attack && attack.Damage == 12 && attack.Hits == 1,
            "Visible attack intent must be preserved.");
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
