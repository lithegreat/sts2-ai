namespace Sts2Rl.Contracts.Observation;

public static class ActionSpace
{
    public const int ActionCount = 539;
    public const int MaskBytes = 68;
    public const int HandSlots = 10;
    public const int PotionSlots = 12;
    public const int EnemyTargetStart = 1;
    public const int AllyTargetStart = 13;
    public const int TargetSlots = 21; // 0=none/self, 1..12=enemies, 13..20=allies
    public const int SelectOptionSlots = 64;

    public const int EndTurnOrConfirm = 0;
    public const int PlayCardStart = 1;
    public const int PlayCardSpan = HandSlots * TargetSlots; // 210
    public const int UsePotionStart = PlayCardStart + PlayCardSpan; // 211
    public const int UsePotionSpan = PotionSlots * TargetSlots; // 252
    public const int DiscardPotionStart = UsePotionStart + UsePotionSpan; // 463
    public const int DiscardPotionSpan = PotionSlots; // 12
    public const int SelectOptionStart = DiscardPotionStart + DiscardPotionSpan; // 475
    public const int SelectOptionSpan = SelectOptionSlots; // 64

    public static int PlayCard(int handIndex, int targetSlot)
    {
        CheckSlot(handIndex, HandSlots, nameof(handIndex));
        CheckSlot(targetSlot, TargetSlots, nameof(targetSlot));
        return PlayCardStart + handIndex * TargetSlots + targetSlot;
    }

    public static int UsePotion(int potionSlot, int targetSlot)
    {
        CheckSlot(potionSlot, PotionSlots, nameof(potionSlot));
        CheckSlot(targetSlot, TargetSlots, nameof(targetSlot));
        return UsePotionStart + potionSlot * TargetSlots + targetSlot;
    }

    public static int DiscardPotion(int potionSlot)
    {
        CheckSlot(potionSlot, PotionSlots, nameof(potionSlot));
        return DiscardPotionStart + potionSlot;
    }

    public static int SelectOption(int optionIndex)
    {
        CheckSlot(optionIndex, SelectOptionSlots, nameof(optionIndex));
        return SelectOptionStart + optionIndex;
    }

    public static bool[] BuildActionMask(ObservationSnapshot source)
    {
        var c = ObservationCanonicalizer.Normalize(source);
        var mask = new bool[ActionCount];

        if (c.Summary.ScreenKind == ScreenKind.Combat)
        {
            mask[EndTurnOrConfirm] = true;
        }
        else if (c.Summary.ScreenKind == ScreenKind.CardSelect &&
                 c.Summary.SelectedCount >= c.Summary.SelectMin)
        {
            mask[EndTurnOrConfirm] = true;
        }

        var enemyCount = Math.Min(c.Combat.Enemies.Count, ObservationLimits.MaxEnemies);
        var allyCount = Math.Min(c.Combat.Allies.Count, ObservationLimits.MaxAllies);
        var handCount = Math.Min(c.Combat.Hand.Count, HandSlots);
        for (var handIndex = 0; handIndex < handCount; handIndex++)
        {
            var card = c.Combat.Hand[handIndex];
            if (card.Playable != 1)
            {
                continue;
            }

            MarkTargetSlots(mask, card.TargetKind, enemyCount, allyCount,
                targetSlot => PlayCard(handIndex, targetSlot));
        }

        var potionCount = Math.Min(c.Player.PotionSlots.Count, PotionSlots);
        for (var potionIndex = 0; potionIndex < potionCount; potionIndex++)
        {
            var potion = c.Player.PotionSlots[potionIndex];
            if (potion.PotionId == 0)
            {
                continue;
            }

            if (potion.Usable == 1)
            {
                MarkTargetSlots(mask, potion.TargetKind, enemyCount, allyCount,
                    targetSlot => UsePotion(potionIndex, targetSlot));
            }

            if (potion.Discardable == 1)
            {
                mask[DiscardPotion(potionIndex)] = true;
            }
        }

        var optionCount = Math.Min(c.Choices.Options.Count, SelectOptionSlots);
        for (var optionIndex = 0; optionIndex < optionCount; optionIndex++)
        {
            if (c.Choices.Options[optionIndex].Enabled == 1)
            {
                mask[SelectOption(optionIndex)] = true;
            }
        }

        return mask;
    }

    private static void MarkTargetSlots(
        bool[] mask,
        CardTargetKind targetKind,
        int enemyCount,
        int allyCount,
        Func<int, int> actionForTarget)
    {
        switch (targetKind)
        {
            case CardTargetKind.Enemy:
                for (var enemyIndex = 0; enemyIndex < enemyCount; enemyIndex++)
                {
                    mask[actionForTarget(EnemyTargetStart + enemyIndex)] = true;
                }
                break;
            case CardTargetKind.Ally:
                for (var allyIndex = 0; allyIndex < allyCount; allyIndex++)
                {
                    mask[actionForTarget(AllyTargetStart + allyIndex)] = true;
                }
                break;
            case CardTargetKind.AnyPlayer:
                mask[actionForTarget(0)] = true;
                for (var allyIndex = 0; allyIndex < allyCount; allyIndex++)
                {
                    mask[actionForTarget(AllyTargetStart + allyIndex)] = true;
                }
                break;
            default:
                mask[actionForTarget(0)] = true;
                break;
        }
    }

    public static byte[] PackMask(bool[] mask)
    {
        ArgumentNullException.ThrowIfNull(mask);
        if (mask.Length != ActionCount)
        {
            throw new ObservationFormatException($"Action mask length must be {ActionCount}.");
        }

        var packed = new byte[MaskBytes];
        for (var i = 0; i < ActionCount; i++)
        {
            if (mask[i])
            {
                packed[i / 8] |= (byte)(1 << (i % 8));
            }
        }

        return packed;
    }

    private static void CheckSlot(int value, int limit, string name)
    {
        if (value < 0 || value >= limit)
        {
            throw new ArgumentOutOfRangeException(name, value, $"{name} must be in [0, {limit - 1}].");
        }
    }
}
