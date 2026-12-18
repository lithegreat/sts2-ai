using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Tests;

public sealed record HiddenWorld(
    uint RngSeed,
    List<DrawPileEntry> OrderedDrawEntries,
    ushort UnrevealedEventId,
    ushort FutureDropId);

public static class FixtureFactory
{
    public const ushort NoMapNode = ushort.MaxValue;

    public static ObservationSnapshot CreateVisibleBase()
    {
        return new ObservationSnapshot
        {
            Summary = new SummaryState
            {
                ScreenKind = ScreenKind.Combat,
                ActIndex = 0,
                AscensionLevel = 10,
                RunOutcome = RunOutcome.None,
                ActFloor = 5,
                TotalFloor = 12,
                ContextId = 0,
                SelectMin = 0,
                SelectMax = 0,
                SelectedCount = 0
            },
            Player = new PlayerState
            {
                CharacterId = 1,
                Hp = 64,
                MaxHp = 80,
                Block = 0,
                Energy = 3,
                MaxEnergy = 3,
                Stars = 0,
                OrbSlots = 0,
                ArrowSlots = 0,
                AvailableArrows = 0,
                Gold = 99,
                PotionSlots =
                [
                    new PotionToken
                    {
                        PotionId = 2,
                        TargetKind = CardTargetKind.Enemy,
                        Usable = 1,
                        Discardable = 1
                    },
                    new PotionToken
                    {
                        PotionId = 0,
                        TargetKind = CardTargetKind.Self,
                        Usable = 1,
                        Discardable = 1
                    }
                ],
                Powers = [new PowerToken { PowerId = 3, Amount = 2, DisplayAmount = 2 }],
                Relics = [new RelicToken { RelicId = 5, StackCount = 1, Counter = 0, UsedUp = 0 }],
                Orbs = [],
                MasterDeck =
                [
                    Card(14, upgrade: 1, costKind: CardCostKind.Normal, cost: 2, target: CardTargetKind.Enemy,
                        playable: 0, previewDamage: 14, previewBlock: 0, previewHits: 1),
                    Card(11, upgrade: 0, costKind: CardCostKind.Normal, cost: 1, target: CardTargetKind.Enemy,
                        playable: 0, previewDamage: 6, previewBlock: 0, previewHits: 1)
                ]
            },
            Combat = new CombatView
            {
                TurnNumber = 2,
                RoundNumber = 2,
                Hand =
                [
                    Card(11, upgrade: 0, costKind: CardCostKind.Normal, cost: 1, target: CardTargetKind.Enemy,
                        playable: 1, previewDamage: 9, previewBlock: 0, previewHits: 1),
                    Card(12, upgrade: 0, costKind: CardCostKind.Normal, cost: 1, target: CardTargetKind.Self,
                        playable: 1, previewDamage: 0, previewBlock: 8, previewHits: 0)
                ],
                DrawPile =
                [
                    new DrawPileEntry { CardId = 11, UpgradeLevel = 0, Count = 2 },
                    new DrawPileEntry { CardId = 11, UpgradeLevel = 1, Count = 2 },
                    new DrawPileEntry { CardId = 12, UpgradeLevel = 0, Count = 1 },
                    new DrawPileEntry { CardId = 13, UpgradeLevel = 0, Count = 1 }
                ],
                DiscardPile =
                [
                    Card(14, upgrade: 1, costKind: CardCostKind.Normal, cost: 2, target: CardTargetKind.Enemy,
                        playable: 0, previewDamage: 14, previewBlock: 0, previewHits: 1),
                    Card(11, upgrade: 0, costKind: CardCostKind.Normal, cost: 1, target: CardTargetKind.Enemy,
                        playable: 0, previewDamage: 6, previewBlock: 0, previewHits: 1)
                ],
                ExhaustPile =
                [
                    Card(15, upgrade: 0, costKind: CardCostKind.Unplayable, cost: 0, target: CardTargetKind.None,
                        playable: 0, previewDamage: 0, previewBlock: 0, previewHits: 0)
                ],
                Allies = [],
                Enemies =
                [
                    new EnemyToken
                    {
                        MonsterId = 21,
                        Hp = 34,
                        MaxHp = 42,
                        Block = 5,
                        Powers =
                        [
                            new PowerToken { PowerId = 2, Amount = 1, DisplayAmount = 1 },
                            new PowerToken { PowerId = 1, Amount = 3, DisplayAmount = 3 }
                        ],
                        VisibleIntent = new VisibleIntent
                        {
                            Kind = VisibleIntentKind.Attack,
                            Damage = 12,
                            Hits = 1,
                            Block = 0
                        }
                    },
                    new EnemyToken
                    {
                        MonsterId = 22,
                        Hp = 18,
                        MaxHp = 50,
                        Block = 0,
                        Powers = [],
                        // Deliberately populated placeholder values: Unknown must canonicalize to all zero.
                        VisibleIntent = new VisibleIntent
                        {
                            Kind = VisibleIntentKind.Unknown,
                            Damage = 99,
                            Hits = 3,
                            Block = 7
                        }
                    }
                ]
            },
            Map = new MapState
            {
                Nodes = [],
                Edges = [],
                CurrentNode = NoMapNode
            },
            Choices = new ChoiceState
            {
                Options = []
            }
        };
    }

    public static HiddenWorld CreateWorldA()
    {
        return new HiddenWorld(
            RngSeed: 111u,
            OrderedDrawEntries:
            [
                Entry(13, 0, 1),
                Entry(11, 1, 1),
                Entry(12, 0, 1),
                Entry(11, 0, 1),
                Entry(11, 1, 1),
                Entry(11, 0, 1)
            ],
            UnrevealedEventId: 501,
            FutureDropId: 701);
    }

    public static HiddenWorld CreateWorldB()
    {
        return new HiddenWorld(
            RngSeed: 987654321u,
            OrderedDrawEntries:
            [
                Entry(11, 0, 1),
                Entry(11, 1, 1),
                Entry(11, 0, 1),
                Entry(12, 0, 1),
                Entry(11, 1, 1),
                Entry(13, 0, 1)
            ],
            UnrevealedEventId: 999,
            FutureDropId: 888);
    }

    /// <summary>
    /// Simulates the Phase 2 exporter: only visible fields are copied. The hidden world
    /// properties (RngSeed, OrderedDrawEntries order, UnrevealedEventId, FutureDropId)
    /// intentionally never touch the returned observation.
    /// </summary>
    public static ObservationSnapshot MaterializeVisible(HiddenWorld world)
    {
        var snapshot = CreateVisibleBase();
        snapshot.Combat.DrawPile = world.OrderedDrawEntries
            .Select(e => new DrawPileEntry { CardId = e.CardId, UpgradeLevel = e.UpgradeLevel, Count = e.Count })
            .ToList();
        return snapshot;
    }

    public static byte[] EncodeWorld(HiddenWorld world)
    {
        return ObservationEncoder.Encode(MaterializeVisible(world));
    }

    public static ObservationSnapshot CreateVisibleMutation()
    {
        var snapshot = CreateVisibleBase();
        snapshot.Player.Hp = 63;
        return snapshot;
    }

    public static CardToken Card(
        ushort cardId,
        byte upgrade,
        CardCostKind costKind,
        short cost,
        CardTargetKind target,
        byte playable,
        int previewDamage,
        int previewBlock,
        byte previewHits,
        uint flags = 0,
        ushort enchantmentId = 0,
        ushort afflictionId = 0)
    {
        return new CardToken
        {
            CardId = cardId,
            UpgradeLevel = upgrade,
            CostKind = costKind,
            Cost = cost,
            TargetKind = target,
            Playable = playable,
            PreviewDamage = previewDamage,
            PreviewBlock = previewBlock,
            PreviewHits = previewHits,
            Flags = flags,
            EnchantmentId = enchantmentId,
            AfflictionId = afflictionId
        };
    }

    public static DrawPileEntry Entry(ushort cardId, byte upgrade, ushort count)
    {
        return new DrawPileEntry { CardId = cardId, UpgradeLevel = upgrade, Count = count };
    }
}
