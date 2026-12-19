using System;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

/// <summary>
/// Deterministic entity-token feature sequence — 1:1 parity with python/sts2_rl/features/.
/// </summary>
public sealed class FeatureSequence
{
    public const int FeatureDim = 100;
    public const int MaxTokens = 640;
    public const int VocabCapacity = 2048;
    public const int UnknownId = 1;

    public const int NTokenTypes = 14;
    public const int TokenPlayer = 0;
    public const int TokenHandCard = 1;
    public const int TokenDrawEntry = 2;
    public const int TokenDiscardCard = 3;
    public const int TokenExhaustCard = 4;
    public const int TokenMasterDeckCard = 5;
    public const int TokenEnemy = 6;
    public const int TokenAlly = 7;
    public const int TokenPower = 8;
    public const int TokenRelic = 9;
    public const int TokenPotion = 10;
    public const int TokenOrb = 11;
    public const int TokenOption = 12;
    public const int TokenMapNode = 13;

    public const int OwnerGlobal = 0;
    public const int OwnerPlayer = 1;
    public const int OwnerEnemyBase = 2;
    public const int OwnerAllyBase = 14;
    public const int NOwnerSlots = 22;
    public const int NSlotIds = 129;
    public const int NSubtypeIds = 32;

    public int TokenCount { get; init; }
    public float[] TokenFeatures { get; init; } = Array.Empty<float>();
    public int[] TokenTypes { get; init; } = Array.Empty<int>();
    public int[] PrimaryIds { get; init; } = Array.Empty<int>();
    public int[] SecondaryIds { get; init; } = Array.Empty<int>();
    public int[] TertiaryIds { get; init; } = Array.Empty<int>();
    public int[] OwnerIds { get; init; } = Array.Empty<int>();
    public int[] SlotIds { get; init; } = Array.Empty<int>();
    public int[] SubtypeIds { get; init; } = Array.Empty<int>();

    public int[] HandTokenIndices { get; init; } = new int[ActionSpace.HandSlots];
    public int[] PotionTokenIndices { get; init; } = new int[ActionSpace.PotionSlots];
    public int[] EnemyTokenIndices { get; init; } = new int[ObservationLimits.MaxEnemies];
    public int[] AllyTokenIndices { get; init; } = new int[ObservationLimits.MaxAllies];
    public int[] OptionTokenIndices { get; init; } = new int[ActionSpace.SelectOptionSlots];
}

internal static class FeatureColumns
{
    public const int HpRatio = 0, HpScaled = 1, MaxHpScaled = 2, BlockScaled = 3;
    public const int EnergyScaled = 4, MaxEnergyScaled = 5, StarsScaled = 6;
    public const int OrbSlotsScaled = 7, ArrowSlotsScaled = 8, AvailableArrowsScaled = 9, GoldScaled = 10;
    public const int ActIndexScaled = 11, AscensionScaled = 12, ActFloorScaled = 13, TotalFloorScaled = 14;
    public const int RunOutcomeScaled = 15, TurnNumberScaled = 16, RoundNumberScaled = 17;
    public const int SelectMinScaled = 18, SelectMaxScaled = 19, SelectedCountScaled = 20, PlayerCountScaled = 21;
    public const int IsPlayerFlag = 22, UpgradeOrCountScaled = 23, CostKindScaled = 24, CostScaled = 25;
    public const int PlayableOrEnabled = 26, PreviewDamageScaled = 27, PreviewBlockScaled = 28, PreviewHitsScaled = 29;
    public const int FlagsScaled = 30, AmountScaled = 31, DisplayAmountScaled = 32, StackOrCountScaled = 33;
    public const int CounterScaled = 34, UsedUpOrVisited = 35, SelectedOrDiscardable = 36, PriceScaled = 37;
    public const int IntentDamageScaled = 38, IntentHitsScaled = 39, IntentBlockScaled = 40;
    public const int MapColScaled = 41, MapRowScaled = 42, MapIsCurrent = 43, MapIsAdjacentStep = 44;
    public const int MapIsReachable = 45, MapInDegreeScaled = 46, MapOutDegreeScaled = 47;
    public const int MapDownstreamElitesScaled = 48, MapDownstreamRestsScaled = 49, MapDownstreamShopsScaled = 50;
    public const int IntentHasAttack = 51, IntentHasDefend = 52, IntentHasBuff = 53, IntentHasDebuff = 54;
    public const int OptionRiskFlag = 55, OptionRewardFlag = 56, OptionKeyScaled = 57;
    public const int HpSymlog = 58, BlockSymlog = 59, AmountSymlog = 60, GoldSymlog = 61, DamageSymlog = 62;
    public const int SmallIntIsZero = 63, SmallIntIsOne = 64, SmallIntIsTwo = 65, SmallIntIsNeg = 66;
    public const int CalcIncomingDamageSymlog = 67, CalcNetHpLossSymlog = 68, CalcIsLethalIncoming = 69;
    public const int CalcPlayableDamageSymlog = 70, CalcPlayableBlockSymlog = 71;
    public const int CalcKillableFlag = 72, CalcClearableFlag = 73;
    public const int ShopGoldSurplusSymlog = 74, ShopPriceToGoldRatio = 75;
    public const int MapMaxPathElitesScaled = 76, MapMinPathElitesScaled = 77;
    public const int MapDistRestScaled = 78, MapRestBeforeElite = 79;
    public const int ShopRemovalCountScaled = 80, ShopRemovalPriceSymlog = 81;
    public const int ActCombatsDoneScaled = 82, ActElitesDoneScaled = 83, ParentScreenScaled = 84;
    public const int RelicTriggerArmed = 85, EnemyPassiveDamageSymlog = 86, EnemyPassiveLethal = 87;
    public const int OptionCostDeltaScaled = 88, OptionDamageDeltaSymlog = 89, OptionBlockDeltaSymlog = 90;
    public const int TargetPreviewDamageSymlog = 91, TargetPreviewLethal = 92;
    public const int HistoryRoomStepsScaled = 93, HistoryLastActionScaled = 94, HistoryDeclinedRewardsScaled = 95;
    public const int EnemyForecastDamageSymlog = 96, EnemyForecastAttackProb = 97;
    public const int EnemyForecastBuffProb = 98, EnemyForecastDebuffProb = 99;

    private const float SymlogClip = 8f;

    public static float SymlogNorm(float x)
    {
        if (x == 0f) return 0f;
        double v = Math.CopySign(Math.Log(1.0 + Math.Abs((double)x)), x);
        return (float)(Math.Clamp(v, -SymlogClip, SymlogClip) / SymlogClip);
    }

    public static void FillSmallIntBuckets(Span<float> f, int val)
    {
        if (val == 0) f[SmallIntIsZero] = 1f;
        else if (val == 1) f[SmallIntIsOne] = 1f;
        else if (val == 2) f[SmallIntIsTwo] = 1f;
        else if (val < 0) f[SmallIntIsNeg] = 1f;
    }
}
