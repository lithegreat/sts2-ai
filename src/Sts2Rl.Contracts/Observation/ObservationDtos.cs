namespace Sts2Rl.Contracts.Observation;

public enum ScreenKind : byte
{
    Combat = 0,
    Map = 1,
    Event = 2,
    Shop = 3,
    Reward = 4,
    RestSite = 5,
    CardSelect = 6,
    GameOver = 7
}

public enum RunOutcome : byte
{
    None = 0,
    Victory = 1,
    Defeat = 2,
    Abandoned = 3
}

public enum CardCostKind : byte
{
    Normal = 0,
    X = 1,
    Unplayable = 2
}

public enum CardTargetKind : byte
{
    None = 0,
    Enemy = 1,
    Ally = 2,
    Self = 3,
    AllEnemies = 4,
    AllAllies = 5,
    Other = 6,
    AnyPlayer = 7
}

public enum VisibleIntentKind : byte
{
    Unknown = 0,
    Attack = 1,
    Defend = 2,
    Buff = 3,
    Debuff = 4,
    Escape = 5,
    Heal = 6,
    Summon = 7,
    Sleep = 8,
    Stun = 9,
    StatusCard = 10,
    DeathBlow = 11
}

public enum MapNodeKind : byte
{
    Unknown = 0,
    Monster = 1,
    Elite = 2,
    Boss = 3,
    RestSite = 4,
    Shop = 5,
    Treasure = 6,
    Event = 7,
    Ancient = 8
}

public enum OptionKind : byte
{
    Proceed = 0,
    Skip = 1,
    Leave = 2,
    EventOption = 3,
    CardReward = 4,
    RelicReward = 5,
    PotionReward = 6,
    GoldReward = 7,
    ShopCard = 8,
    ShopRelic = 9,
    ShopPotion = 10,
    ShopCardRemoval = 11,
    RestOption = 12,
    CardSelectChoice = 13,
    Confirm = 14,
    MapChoice = 15
}

public static class ObservationLimits
{
    public const int MaxHandCards = 10;
    public const int MaxDrawEntries = 256;
    public const int MaxDrawCards = 1024;
    public const int MaxPileCards = 256;
    public const int MaxAllies = 8;
    public const int MaxEnemies = 12;
    public const int MaxPowers = 64;
    public const int MaxPotions = 12;
    public const int MaxOrbs = 10;
    public const int MaxRelics = 64;
    public const int MaxMapNodes = 128;
    public const int MaxMapEdges = 512;
    public const int MaxChoices = 64;
    public const int MaxTargetPreviews = 120;
    public const int MaxParentItems = 16;
    public const ushort NoMapNode = ushort.MaxValue;
}

public sealed class ObservationSnapshot
{
    public SummaryState Summary { get; set; } = new();
    public PlayerState Player { get; set; } = new();
    public CombatView Combat { get; set; } = new();
    public MapState Map { get; set; } = new();
    public ChoiceState Choices { get; set; } = new();
}

public sealed class SummaryState
{
    public ScreenKind ScreenKind { get; set; }
    public byte ActIndex { get; set; }
    public byte AscensionLevel { get; set; }
    public RunOutcome RunOutcome { get; set; }
    public ushort ActFloor { get; set; }
    public ushort TotalFloor { get; set; }
    public ushort ContextId { get; set; }
    public byte SelectMin { get; set; }
    public byte SelectMax { get; set; }
    public byte SelectedCount { get; set; }
    public byte PlayerCount { get; set; } = 1;
    public ushort BossEncounterId { get; set; }
    public ushort SecondBossEncounterId { get; set; }
    public byte ShopRemovalCount { get; set; }
    public ushort ShopRemovalPrice { get; set; }
    public byte ActCombatsDone { get; set; }
    public byte ActElitesDone { get; set; }
    public ushort LastEliteId { get; set; }
    public ushort HistoryRoomSteps { get; set; }
    public ushort HistoryLastAction { get; set; }
    public byte HistoryDeclinedRewards { get; set; }
}

public sealed class PlayerState
{
    public ushort CharacterId { get; set; }
    public int Hp { get; set; }
    public int MaxHp { get; set; }
    public int Block { get; set; }
    public int Energy { get; set; }
    public int MaxEnergy { get; set; }
    public int Stars { get; set; }
    public byte OrbSlots { get; set; }
    public byte ArrowSlots { get; set; }
    public byte AvailableArrows { get; set; }
    public int Gold { get; set; }
    public List<PotionToken> PotionSlots { get; set; } = new();
    public List<PowerToken> Powers { get; set; } = new();
    public List<RelicToken> Relics { get; set; } = new();
    public List<OrbToken> Orbs { get; set; } = new();
    public List<CardToken> MasterDeck { get; set; } = new();
}

public sealed class CombatView
{
    public int TurnNumber { get; set; }
    public int RoundNumber { get; set; }
    public List<CardToken> Hand { get; set; } = new();
    public List<DrawPileEntry> DrawPile { get; set; } = new();
    public List<CardToken> DiscardPile { get; set; } = new();
    public List<CardToken> ExhaustPile { get; set; } = new();
    public List<AllyToken> Allies { get; set; } = new();
    public List<EnemyToken> Enemies { get; set; } = new();
    public List<HandTargetPreview> TargetPreviews { get; set; } = new();
}

public sealed class MapState
{
    public List<MapNodeToken> Nodes { get; set; } = new();
    public List<MapEdge> Edges { get; set; } = new();
    public ushort CurrentNode { get; set; } = ObservationLimits.NoMapNode;
}

public sealed class ChoiceState
{
    public List<OptionToken> Options { get; set; } = new();
    public ScreenKind ParentScreenKind { get; set; }
    public List<ushort> ParentItemIds { get; set; } = new();
}

public sealed class PotionToken
{
    public ushort PotionId { get; set; }
    public CardTargetKind TargetKind { get; set; }
    public byte Usable { get; set; }
    public byte Discardable { get; set; }
}

public sealed class OrbToken
{
    public ushort OrbId { get; set; }
    public int PassiveValue { get; set; }
    public int EvokeValue { get; set; }
}

public sealed class PowerToken
{
    public ushort PowerId { get; set; }
    public int Amount { get; set; }
    public int DisplayAmount { get; set; }
}

public sealed class RelicToken
{
    public ushort RelicId { get; set; }
    public int StackCount { get; set; }
    public int Counter { get; set; }
    public byte UsedUp { get; set; }
    public byte TriggerArmed { get; set; }
}

public sealed class CardToken
{
    public ushort CardId { get; set; }
    public byte UpgradeLevel { get; set; }
    public CardCostKind CostKind { get; set; }
    public short Cost { get; set; }
    public CardTargetKind TargetKind { get; set; }
    public byte Playable { get; set; }
    public int PreviewDamage { get; set; }
    public int PreviewBlock { get; set; }
    public byte PreviewHits { get; set; }
    public uint Flags { get; set; }
    public ushort EnchantmentId { get; set; }
    public ushort AfflictionId { get; set; }
}

public sealed class DrawPileEntry
{
    public ushort CardId { get; set; }
    public byte UpgradeLevel { get; set; }
    public ushort Count { get; set; }
}

public sealed class VisibleIntent
{
    public VisibleIntentKind Kind { get; set; }
    public int Damage { get; set; }
    public byte Hits { get; set; }
    public int Block { get; set; }
    public ushort IntentFlags { get; set; }
}

public sealed class AllyToken
{
    public ushort MonsterId { get; set; }
    public byte IsPlayer { get; set; }
    public int Hp { get; set; }
    public int MaxHp { get; set; }
    public int Block { get; set; }
    public List<PowerToken> Powers { get; set; } = new();
}

public sealed class EnemyToken
{
    public ushort MonsterId { get; set; }
    public int Hp { get; set; }
    public int MaxHp { get; set; }
    public int Block { get; set; }
    public List<PowerToken> Powers { get; set; } = new();
    public VisibleIntent VisibleIntent { get; set; } = new();
    public int PassiveTurnDamage { get; set; }
    public byte PassiveLethal { get; set; }
    public int ForecastDamage { get; set; }
    public byte ForecastAttackPct { get; set; }
    public byte ForecastBuffPct { get; set; }
    public byte ForecastDebuffPct { get; set; }
}

public sealed class HandTargetPreview
{
    public byte HandSlot { get; set; }
    public byte EnemySlot { get; set; }
    public int Damage { get; set; }
    public byte Lethal { get; set; }
}

public sealed class MapNodeToken
{
    public byte Col { get; set; }
    public byte Row { get; set; }
    public MapNodeKind Kind { get; set; }
    public byte Visited { get; set; }
}

public sealed class MapEdge
{
    public ushort FromLocal { get; set; }
    public ushort ToLocal { get; set; }
}

public sealed class OptionToken
{
    public OptionKind OptionKind { get; set; }
    public ushort EntityId { get; set; }
    public byte UpgradeLevel { get; set; }
    public int Price { get; set; }
    public byte Enabled { get; set; }
    public int Amount { get; set; }
    public byte Selected { get; set; }
    public ushort EnchantmentId { get; set; }
    public uint OptionFlags { get; set; }
    public sbyte PreviewCostDelta { get; set; }
    public short PreviewDamageDelta { get; set; }
    public short PreviewBlockDelta { get; set; }
}

public sealed class ObservationFormatException : Exception
{
    public ObservationFormatException(string message) : base(message)
    {
    }
}
