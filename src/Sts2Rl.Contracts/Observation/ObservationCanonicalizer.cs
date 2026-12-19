namespace Sts2Rl.Contracts.Observation;

public static partial class ObservationCanonicalizer
{
    public static ObservationSnapshot Normalize(ObservationSnapshot source)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (source.Summary is null || source.Player is null || source.Combat is null ||
            source.Map is null || source.Choices is null)
        {
            throw new ObservationFormatException("Observation sections are required.");
        }

        var (map, oldToNew) = CloneMap(source.Map);
        return new ObservationSnapshot
        {
            Summary = CloneSummary(source.Summary),
            Player = ClonePlayer(source.Player),
            Combat = CloneCombat(source.Combat),
            Map = map,
            Choices = CloneChoices(source.Choices, oldToNew)
        };
    }

    private static SummaryState CloneSummary(SummaryState source) => new()
    {
        ScreenKind = RequireEnum(source.ScreenKind, "summary.screen_kind"),
        ActIndex = source.ActIndex,
        AscensionLevel = source.AscensionLevel,
        RunOutcome = RequireEnum(source.RunOutcome, "summary.run_outcome"),
        ActFloor = source.ActFloor,
        TotalFloor = source.TotalFloor,
        ContextId = source.ContextId,
        SelectMin = source.SelectMin,
        SelectMax = source.SelectMax,
        SelectedCount = source.SelectedCount,
        PlayerCount = source.PlayerCount,
        BossEncounterId = source.BossEncounterId,
        SecondBossEncounterId = source.SecondBossEncounterId,
        ShopRemovalCount = source.ShopRemovalCount,
        ShopRemovalPrice = source.ShopRemovalPrice,
        ActCombatsDone = source.ActCombatsDone,
        ActElitesDone = source.ActElitesDone,
        LastEliteId = source.LastEliteId,
        HistoryRoomSteps = source.HistoryRoomSteps,
        HistoryLastAction = source.HistoryLastAction,
        HistoryDeclinedRewards = source.HistoryDeclinedRewards
    };

    private static PlayerState ClonePlayer(PlayerState source)
    {
        if (source.PotionSlots is null || source.Powers is null || source.Relics is null ||
            source.Orbs is null || source.MasterDeck is null)
        {
            throw new ObservationFormatException("Player lists are required.");
        }

        RequireLimit(source.PotionSlots.Count, ObservationLimits.MaxPotions, "Too many potion slots.");
        RequireLimit(source.Powers.Count, ObservationLimits.MaxPowers, "Too many player powers.");
        RequireLimit(source.Relics.Count, ObservationLimits.MaxRelics, "Too many relics.");
        RequireLimit(source.Orbs.Count, ObservationLimits.MaxOrbs, "Too many orbs.");
        RequireLimit(source.MasterDeck.Count, ObservationLimits.MaxPileCards, "Master deck exceeds card limit.");

        var powers = source.Powers.Select(p => ClonePower(p, "player.power")).ToList();
        powers.Sort(ComparePowers);
        var relics = source.Relics.Select(CloneRelic).ToList();
        relics.Sort(CompareRelics);
        var masterDeck = source.MasterDeck.Select(c => CloneCard(c, "player.master_deck")).ToList();
        masterDeck.Sort(CompareCards);

        return new PlayerState
        {
            CharacterId = source.CharacterId,
            Hp = source.Hp,
            MaxHp = source.MaxHp,
            Block = source.Block,
            Energy = source.Energy,
            MaxEnergy = source.MaxEnergy,
            Stars = source.Stars,
            OrbSlots = source.OrbSlots,
            ArrowSlots = source.ArrowSlots,
            AvailableArrows = source.AvailableArrows,
            Gold = source.Gold,
            PotionSlots = source.PotionSlots.Select(ClonePotion).ToList(),
            Powers = powers,
            Relics = relics,
            Orbs = source.Orbs.Select(CloneOrb).ToList(),
            MasterDeck = masterDeck
        };
    }

    private static CombatView CloneCombat(CombatView source)
    {
        if (source.Hand is null || source.DrawPile is null || source.DiscardPile is null ||
            source.ExhaustPile is null || source.Allies is null || source.Enemies is null)
        {
            throw new ObservationFormatException("Combat lists are required.");
        }

        RequireLimit(source.Hand.Count, ObservationLimits.MaxHandCards, "Too many hand cards.");
        if (source.DiscardPile.Count > ObservationLimits.MaxPileCards ||
            source.ExhaustPile.Count > ObservationLimits.MaxPileCards)
        {
            throw new ObservationFormatException("Pile exceeds card limit.");
        }
        RequireLimit(source.Allies.Count, ObservationLimits.MaxAllies, "Too many allies.");
        RequireLimit(source.Enemies.Count, ObservationLimits.MaxEnemies, "Too many enemies.");

        var discard = source.DiscardPile.Select(c => CloneCard(c, "combat.discard")).ToList();
        discard.Sort(CompareCards);
        var exhaust = source.ExhaustPile.Select(c => CloneCard(c, "combat.exhaust")).ToList();
        exhaust.Sort(CompareCards);

        return new CombatView
        {
            TurnNumber = source.TurnNumber,
            RoundNumber = source.RoundNumber,
            Hand = source.Hand.Select(c => CloneCard(c, "combat.hand")).ToList(),
            DrawPile = CanonicalizeDrawPile(source.DrawPile),
            DiscardPile = discard,
            ExhaustPile = exhaust,
            Allies = source.Allies.Select(CloneAlly).ToList(),
            Enemies = source.Enemies.Select(CloneEnemy).ToList(),
            TargetPreviews = CloneTargetPreviews(source.TargetPreviews)
        };
    }

    private static List<HandTargetPreview> CloneTargetPreviews(List<HandTargetPreview>? source)
    {
        if (source is null || source.Count == 0) return new List<HandTargetPreview>();
        RequireLimit(source.Count, ObservationLimits.MaxTargetPreviews, "Too many target previews.");

        var list = source.Select(tp =>
        {
            if (tp is null) throw new ObservationFormatException("Target preview is null.");
            if (tp.HandSlot >= ObservationLimits.MaxHandCards || tp.EnemySlot >= ObservationLimits.MaxEnemies)
                throw new ObservationFormatException("Target preview slot out of range.");
            return new HandTargetPreview
            {
                HandSlot = tp.HandSlot,
                EnemySlot = tp.EnemySlot,
                Damage = tp.Damage,
                Lethal = RequireBool(tp.Lethal, "combat.target_preview.lethal")
            };
        }).ToList();
        list.Sort((a, b) => (a.HandSlot, a.EnemySlot, a.Damage, a.Lethal).CompareTo((b.HandSlot, b.EnemySlot, b.Damage, b.Lethal)));
        return list;
    }

    private static List<DrawPileEntry> CanonicalizeDrawPile(List<DrawPileEntry> source)
    {
        RequireLimit(source.Count, ObservationLimits.MaxDrawEntries, "Too many draw pile entries.");
        var counts = new Dictionary<(ushort CardId, byte UpgradeLevel), int>();
        long total = 0;
        foreach (var entry in source)
        {
            if (entry is null) throw new ObservationFormatException("Draw pile entry is null.");
            if (entry.Count == 0) throw new ObservationFormatException("Draw pile entry count must be positive.");
            total += entry.Count;
            if (total > ObservationLimits.MaxDrawCards) throw new ObservationFormatException("Draw pile card count exceeds limit.");
            var key = (entry.CardId, entry.UpgradeLevel);
            counts.TryGetValue(key, out var current);
            var next = current + entry.Count;
            if (next > ushort.MaxValue) throw new ObservationFormatException("Draw pile entry count overflows u16.");
            counts[key] = next;
        }
        RequireLimit(counts.Count, ObservationLimits.MaxDrawEntries, "Canonical draw pile entries exceed limit.");

        return counts
            .OrderBy(kv => kv.Key.CardId)
            .ThenBy(kv => kv.Key.UpgradeLevel)
            .Select(kv => new DrawPileEntry { CardId = kv.Key.CardId, UpgradeLevel = kv.Key.UpgradeLevel, Count = (ushort)kv.Value })
            .ToList();
    }

    private static AllyToken CloneAlly(AllyToken source)
    {
        if (source is null) throw new ObservationFormatException("Ally is null.");
        if (source.Powers is null) throw new ObservationFormatException("Ally powers are required.");
        RequireLimit(source.Powers.Count, ObservationLimits.MaxPowers, "Too many ally powers.");
        var powers = source.Powers.Select(p => ClonePower(p, "ally.power")).ToList();
        powers.Sort(ComparePowers);
        return new AllyToken
        {
            MonsterId = source.MonsterId,
            IsPlayer = RequireBool(source.IsPlayer, "ally.is_player"),
            Hp = source.Hp,
            MaxHp = source.MaxHp,
            Block = source.Block,
            Powers = powers
        };
    }

    private static EnemyToken CloneEnemy(EnemyToken source)
    {
        if (source is null) throw new ObservationFormatException("Enemy is null.");
        if (source.Powers is null || source.VisibleIntent is null)
            throw new ObservationFormatException("Enemy powers and visible intent are required.");
        RequireLimit(source.Powers.Count, ObservationLimits.MaxPowers, "Too many enemy powers.");
        var powers = source.Powers.Select(p => ClonePower(p, "enemy.power")).ToList();
        powers.Sort(ComparePowers);

        var intent = source.VisibleIntent;
        var kind = RequireEnum(intent.Kind, "enemy.visible_intent.kind");
        return new EnemyToken
        {
            MonsterId = source.MonsterId,
            Hp = source.Hp,
            MaxHp = source.MaxHp,
            Block = source.Block,
            Powers = powers,
            VisibleIntent = kind == VisibleIntentKind.Unknown
                ? new VisibleIntent { Kind = kind, Damage = 0, Hits = 0, Block = 0, IntentFlags = 0 }
                : new VisibleIntent
                {
                    Kind = kind,
                    Damage = intent.Damage,
                    Hits = intent.Hits,
                    Block = intent.Block,
                    IntentFlags = (ushort)((intent.IntentFlags & 0x0FFEu) | (1u << (int)kind))
                },
            PassiveTurnDamage = source.PassiveTurnDamage,
            PassiveLethal = RequireBool(source.PassiveLethal, "enemy.passive_lethal"),
            ForecastDamage = kind == VisibleIntentKind.Unknown ? 0 : Math.Max(0, source.ForecastDamage),
            ForecastAttackPct = kind == VisibleIntentKind.Unknown ? (byte)0 : Math.Min((byte)100, source.ForecastAttackPct),
            ForecastBuffPct = kind == VisibleIntentKind.Unknown ? (byte)0 : Math.Min((byte)100, source.ForecastBuffPct),
            ForecastDebuffPct = kind == VisibleIntentKind.Unknown ? (byte)0 : Math.Min((byte)100, source.ForecastDebuffPct)
        };
    }
}
