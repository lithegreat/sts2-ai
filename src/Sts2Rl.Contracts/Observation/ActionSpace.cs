namespace Sts2Rl.Contracts.Observation;

public static class ActionSpace
{
    public const int ActionCount = 363;
    public const int MaskBytes = 46;
    public const int HandSlots = 10;
    public const int PotionSlots = 12;
    public const int TargetSlots = 13;
    public const int SelectOptionSlots = 64;

    public const int EndTurnOrConfirm = 0;
    public const int PlayCardStart = 1;
    public const int PlayCardSpan = HandSlots * TargetSlots; // 130
    public const int UsePotionStart = PlayCardStart + PlayCardSpan; // 131
    public const int UsePotionSpan = PotionSlots * TargetSlots; // 156
    public const int DiscardPotionStart = UsePotionStart + UsePotionSpan; // 287
    public const int DiscardPotionSpan = PotionSlots; // 12
    public const int SelectOptionStart = DiscardPotionStart + DiscardPotionSpan; // 299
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

        var enemyCount = Math.Min(c.Combat.Enemies.Count, TargetSlots - 1);
        var handCount = Math.Min(c.Combat.Hand.Count, HandSlots);
        for (var handIndex = 0; handIndex < handCount; handIndex++)
        {
            var card = c.Combat.Hand[handIndex];
            if (card.Playable != 1)
            {
                continue;
            }

            if (card.TargetKind == CardTargetKind.Enemy)
            {
                for (var enemyIndex = 0; enemyIndex < enemyCount; enemyIndex++)
                {
                    mask[PlayCard(handIndex, 1 + enemyIndex)] = true;
                }
            }
            else
            {
                mask[PlayCard(handIndex, 0)] = true;
            }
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
                if (potion.TargetKind == CardTargetKind.Enemy)
                {
                    for (var enemyIndex = 0; enemyIndex < enemyCount; enemyIndex++)
                    {
                        mask[UsePotion(potionIndex, 1 + enemyIndex)] = true;
                    }
                }
                else
                {
                    mask[UsePotion(potionIndex, 0)] = true;
                }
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
