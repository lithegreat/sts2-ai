using System;
using Sts2Rl.Contracts.Observation;
using static Sts2Rl.Inference.FeatureColumns;

namespace Sts2Rl.Inference;

public static class FeatureExtractor
{
    private sealed class Builder
    {
        public readonly float[] FlatRows = new float[FeatureSequence.MaxTokens * FeatureSequence.FeatureDim];
        public readonly int[] Types = new int[FeatureSequence.MaxTokens];
        public readonly int[] Primaries = new int[FeatureSequence.MaxTokens];
        public readonly int[] Secondaries = new int[FeatureSequence.MaxTokens];
        public readonly int[] Tertiaries = new int[FeatureSequence.MaxTokens];
        public readonly int[] Owners = new int[FeatureSequence.MaxTokens];
        public readonly int[] Slots = new int[FeatureSequence.MaxTokens];
        public readonly int[] Subtypes = new int[FeatureSequence.MaxTokens];
        public readonly int[] HandIdx = new int[ActionSpace.HandSlots];
        public readonly int[] PotionIdx = new int[ActionSpace.PotionSlots];
        public readonly int[] EnemyIdx = new int[ObservationLimits.MaxEnemies];
        public readonly int[] AllyIdx = new int[ObservationLimits.MaxAllies];
        public readonly int[] OptionIdx = new int[ActionSpace.SelectOptionSlots];
        public int Count;
        private int _lastCount;

        public void Reset()
        {
            if (_lastCount > 0) Array.Clear(FlatRows, 0, _lastCount * FeatureSequence.FeatureDim);
            Count = 0;
            Array.Fill(HandIdx, -1); Array.Fill(PotionIdx, -1); Array.Fill(EnemyIdx, -1);
            Array.Fill(AllyIdx, -1); Array.Fill(OptionIdx, -1);
        }

        public void CommitCount() => _lastCount = Count;

        public Span<float> Reserve(
            out int idx, int tokenType,
            int primaryId = 0, int secondaryId = 0, int tertiaryId = 0,
            int ownerId = FeatureSequence.OwnerGlobal, int slotId = 0, int subtypeId = 0)
        {
            idx = Count++;
            if (idx >= FeatureSequence.MaxTokens)
                throw new InvalidOperationException($"Visible state produced more than {FeatureSequence.MaxTokens} entity tokens.");
            Types[idx] = tokenType;
            Primaries[idx] = (primaryId >= 0 && primaryId < FeatureSequence.VocabCapacity) ? primaryId : FeatureSequence.UnknownId;
            Secondaries[idx] = (secondaryId >= 0 && secondaryId < FeatureSequence.VocabCapacity) ? secondaryId : FeatureSequence.UnknownId;
            Tertiaries[idx] = (tertiaryId >= 0 && tertiaryId < FeatureSequence.VocabCapacity) ? tertiaryId : FeatureSequence.UnknownId;
            Owners[idx] = Math.Clamp(ownerId, 0, FeatureSequence.NOwnerSlots - 1);
            Slots[idx] = Math.Clamp(slotId, 0, FeatureSequence.NSlotIds - 1);
            Subtypes[idx] = Math.Clamp(subtypeId, 0, FeatureSequence.NSubtypeIds - 1);
            return FlatRows.AsSpan(idx * FeatureSequence.FeatureDim, FeatureSequence.FeatureDim);
        }
    }

    [ThreadStatic] private static Builder? _cachedBuilder;

    /// <summary>Zero-allocation (zero-LOH) feature extraction backed by thread-local scratch buffers.</summary>
    public static FeatureSequence ExtractReusable(ObservationSnapshot obs)
    {
        Builder b = PopulateBuilder(obs);
        return new FeatureSequence
        {
            TokenCount = b.Count, TokenFeatures = b.FlatRows, TokenTypes = b.Types,
            PrimaryIds = b.Primaries, SecondaryIds = b.Secondaries, TertiaryIds = b.Tertiaries,
            OwnerIds = b.Owners, SlotIds = b.Slots, SubtypeIds = b.Subtypes,
            HandTokenIndices = b.HandIdx, PotionTokenIndices = b.PotionIdx,
            EnemyTokenIndices = b.EnemyIdx, AllyTokenIndices = b.AllyIdx, OptionTokenIndices = b.OptionIdx,
        };
    }

    public static FeatureSequence Extract(ObservationSnapshot obs)
    {
        Builder b = PopulateBuilder(obs);
        int count = b.Count;
        float[] flat = new float[count * FeatureSequence.FeatureDim];
        Buffer.BlockCopy(b.FlatRows, 0, flat, 0, flat.Length * sizeof(float));

        static int[] Slice(int[] src, int n) { int[] d = new int[n]; Buffer.BlockCopy(src, 0, d, 0, n * sizeof(int)); return d; }

        return new FeatureSequence
        {
            TokenCount = count, TokenFeatures = flat,
            TokenTypes = Slice(b.Types, count), PrimaryIds = Slice(b.Primaries, count),
            SecondaryIds = Slice(b.Secondaries, count), TertiaryIds = Slice(b.Tertiaries, count),
            OwnerIds = Slice(b.Owners, count), SlotIds = Slice(b.Slots, count), SubtypeIds = Slice(b.Subtypes, count),
            HandTokenIndices = Slice(b.HandIdx, b.HandIdx.Length),
            PotionTokenIndices = Slice(b.PotionIdx, b.PotionIdx.Length),
            EnemyTokenIndices = Slice(b.EnemyIdx, b.EnemyIdx.Length),
            AllyTokenIndices = Slice(b.AllyIdx, b.AllyIdx.Length),
            OptionTokenIndices = Slice(b.OptionIdx, b.OptionIdx.Length),
        };
    }

    private static Builder PopulateBuilder(ObservationSnapshot obs)
    {
        ObservationSnapshot c = ObservationCanonicalizer.Normalize(obs);
        Builder b = _cachedBuilder ??= new Builder();
        b.Reset();
        MapTopology topo = MapTopologyAnalyzer.ComputeMapTopology(c.Map);
        CombatCalc calc = MapTopologyAnalyzer.ComputeCombatCalc(c.Player, c.Combat);

        Span<int> handTpDmg = stackalloc int[ActionSpace.HandSlots];
        Span<float> handTpLethal = stackalloc float[ActionSpace.HandSlots];
        Span<int> enemyTpDmg = stackalloc int[ObservationLimits.MaxEnemies];
        Span<float> enemyTpLethal = stackalloc float[ObservationLimits.MaxEnemies];
        foreach (HandTargetPreview tp in c.Combat.TargetPreviews)
        {
            if (tp.HandSlot < ActionSpace.HandSlots)
            {
                if (tp.Damage > handTpDmg[tp.HandSlot]) handTpDmg[tp.HandSlot] = tp.Damage;
                if (tp.Lethal != 0) handTpLethal[tp.HandSlot] = 1f;
            }
            if (tp.EnemySlot < ObservationLimits.MaxEnemies)
            {
                if (tp.Damage > enemyTpDmg[tp.EnemySlot]) enemyTpDmg[tp.EnemySlot] = tp.Damage;
                if (tp.Lethal != 0) enemyTpLethal[tp.EnemySlot] = 1f;
            }
        }

        AddPlayer(b, c.Summary, c.Player, c.Combat.TurnNumber, c.Combat.RoundNumber, calc, (int)c.Choices.ParentScreenKind);
        foreach (PowerToken power in c.Player.Powers) AddPower(b, power, FeatureSequence.OwnerPlayer);
        foreach (RelicToken relic in c.Player.Relics) AddRelic(b, relic);
        for (int i = 0; i < Math.Min(c.Player.PotionSlots.Count, ActionSpace.PotionSlots); i++)
            b.PotionIdx[i] = AddPotion(b, c.Player.PotionSlots[i], i);
        for (int i = 0; i < c.Player.Orbs.Count; i++) AddOrb(b, c.Player.Orbs[i], i);

        for (int i = 0; i < Math.Min(c.Combat.Allies.Count, ObservationLimits.MaxAllies); i++)
            b.AllyIdx[i] = AddAlly(b, c.Combat.Allies[i], i);
        for (int i = 0; i < Math.Min(c.Combat.Enemies.Count, ObservationLimits.MaxEnemies); i++)
            b.EnemyIdx[i] = AddEnemy(b, c.Combat.Enemies[i], i, calc.PlayableDamage, enemyTpDmg[i], enemyTpLethal[i]);

        bool isCombatScreen = c.Summary.ScreenKind == ScreenKind.Combat;
        for (int i = 0; i < Math.Min(c.Combat.Hand.Count, ActionSpace.HandSlots); i++)
            b.HandIdx[i] = AddCard(b, c.Combat.Hand[i], FeatureSequence.TokenHandCard, 1 + i, handTpDmg[i], handTpLethal[i]);
        foreach (DrawPileEntry entry in c.Combat.DrawPile) AddDrawEntry(b, entry);
        foreach (CardToken card in c.Combat.DiscardPile) AddCard(b, card, FeatureSequence.TokenDiscardCard);
        foreach (CardToken card in c.Combat.ExhaustPile) AddCard(b, card, FeatureSequence.TokenExhaustCard);
        if (!isCombatScreen)
        {
            foreach (CardToken card in c.Player.MasterDeck) AddCard(b, card, FeatureSequence.TokenMasterDeckCard);
        }

        for (int i = 0; i < Math.Min(c.Choices.Options.Count, ActionSpace.SelectOptionSlots); i++)
            b.OptionIdx[i] = AddOption(b, c.Choices.Options[i], i, c.Map, topo, c.Player.Gold);
        if (isCombatScreen)
        {
            int curIdx = c.Map.CurrentNode;
            if (curIdx != ObservationLimits.NoMapNode && curIdx >= 0 && curIdx < c.Map.Nodes.Count)
            {
                AddMapNode(b, c.Map.Nodes[curIdx], curIdx, topo, c.Summary);
            }
        }
        else
        {
            for (int i = 0; i < c.Map.Nodes.Count; i++) AddMapNode(b, c.Map.Nodes[i], i, topo, c.Summary);
        }

        b.CommitCount();
        return b;
    }

    private static void AddPlayer(
        Builder b, SummaryState s, PlayerState p, int turnNumber, int roundNumber, CombatCalc calc, int parentScreenKind)
    {
        Span<float> f = b.Reserve(
            out _, FeatureSequence.TokenPlayer,
            primaryId: p.CharacterId, secondaryId: s.ContextId, tertiaryId: s.BossEncounterId,
            ownerId: FeatureSequence.OwnerPlayer, subtypeId: (int)s.ScreenKind);
        f[HpRatio] = p.MaxHp > 0 ? (float)p.Hp / p.MaxHp : 0f;
        f[HpScaled] = p.Hp / 100f; f[MaxHpScaled] = p.MaxHp / 100f; f[BlockScaled] = p.Block / 100f;
        f[EnergyScaled] = p.Energy / 10f; f[MaxEnergyScaled] = p.MaxEnergy / 10f; f[StarsScaled] = p.Stars / 10f;
        f[OrbSlotsScaled] = p.OrbSlots / 10f; f[ArrowSlotsScaled] = p.ArrowSlots / 10f;
        f[AvailableArrowsScaled] = p.AvailableArrows / 10f; f[GoldScaled] = p.Gold / 1000f;
        f[ActIndexScaled] = s.ActIndex / 10f; f[AscensionScaled] = s.AscensionLevel / 20f;
        f[ActFloorScaled] = s.ActFloor / 100f; f[TotalFloorScaled] = s.TotalFloor / 200f;
        f[RunOutcomeScaled] = (int)s.RunOutcome / 3f;
        f[TurnNumberScaled] = turnNumber / 50f; f[RoundNumberScaled] = roundNumber / 50f;
        f[SelectMinScaled] = s.SelectMin / 10f; f[SelectMaxScaled] = s.SelectMax / 10f;
        f[SelectedCountScaled] = s.SelectedCount / 10f; f[PlayerCountScaled] = s.PlayerCount / 4f;
        f[IsPlayerFlag] = 1f;
        f[HpSymlog] = SymlogNorm(p.Hp); f[BlockSymlog] = SymlogNorm(p.Block); f[GoldSymlog] = SymlogNorm(p.Gold);
        f[CalcIncomingDamageSymlog] = SymlogNorm(calc.IncomingTotal); f[CalcNetHpLossSymlog] = SymlogNorm(calc.NetHpLoss);
        f[CalcIsLethalIncoming] = calc.IsLethalIncoming;
        f[CalcPlayableDamageSymlog] = SymlogNorm(calc.PlayableDamage); f[CalcPlayableBlockSymlog] = SymlogNorm(calc.PlayableBlock);
        f[CalcKillableFlag] = calc.AnyKillable; f[CalcClearableFlag] = calc.Clearable;
        f[ShopRemovalCountScaled] = s.ShopRemovalCount / 10f; f[ShopRemovalPriceSymlog] = SymlogNorm(s.ShopRemovalPrice);
        f[ActCombatsDoneScaled] = s.ActCombatsDone / 10f; f[ActElitesDoneScaled] = s.ActElitesDone / 6f;
        f[ParentScreenScaled] = parentScreenKind / 7f;
        f[HistoryRoomStepsScaled] = s.HistoryRoomSteps / 20f;
        f[HistoryLastActionScaled] = s.HistoryLastAction / 539f;
        f[HistoryDeclinedRewardsScaled] = s.HistoryDeclinedRewards / 4f;
    }

    private static void AddPower(Builder b, PowerToken power, int ownerId)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenPower, primaryId: power.PowerId, ownerId: ownerId);
        f[AmountScaled] = power.Amount / 100f;
        f[DisplayAmountScaled] = power.DisplayAmount / 100f;
        f[AmountSymlog] = SymlogNorm(power.Amount);
        FillSmallIntBuckets(f, power.Amount);
    }

    private static void AddRelic(Builder b, RelicToken relic)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenRelic, primaryId: relic.RelicId, ownerId: FeatureSequence.OwnerPlayer);
        f[StackOrCountScaled] = relic.StackCount / 100f;
        f[CounterScaled] = relic.Counter / 100f;
        f[UsedUpOrVisited] = relic.UsedUp;
        f[AmountSymlog] = SymlogNorm(relic.Counter);
        f[RelicTriggerArmed] = relic.TriggerArmed;
        FillSmallIntBuckets(f, relic.Counter);
    }

    private static int AddPotion(Builder b, PotionToken potion, int slotIndex)
    {
        Span<float> f = b.Reserve(out int idx, FeatureSequence.TokenPotion, primaryId: potion.PotionId, ownerId: FeatureSequence.OwnerPlayer, slotId: 1 + slotIndex, subtypeId: (int)potion.TargetKind);
        f[PlayableOrEnabled] = potion.Usable;
        f[SelectedOrDiscardable] = potion.Discardable;
        return idx;
    }

    private static void AddOrb(Builder b, OrbToken orb, int slotIndex)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenOrb, primaryId: orb.OrbId, ownerId: FeatureSequence.OwnerPlayer, slotId: 1 + slotIndex);
        f[AmountScaled] = orb.PassiveValue / 100f;
        f[DisplayAmountScaled] = orb.EvokeValue / 100f;
        f[AmountSymlog] = SymlogNorm(orb.PassiveValue);
    }

    private static int AddAlly(Builder b, AllyToken ally, int allyIndex)
    {
        int owner = FeatureSequence.OwnerAllyBase + allyIndex;
        Span<float> f = b.Reserve(out int idx, FeatureSequence.TokenAlly, primaryId: ally.MonsterId, ownerId: owner, slotId: 1 + allyIndex);
        f[HpRatio] = ally.MaxHp > 0 ? (float)ally.Hp / ally.MaxHp : 0f;
        f[HpScaled] = ally.Hp / 100f; f[MaxHpScaled] = ally.MaxHp / 100f; f[BlockScaled] = ally.Block / 100f;
        f[IsPlayerFlag] = ally.IsPlayer;
        f[HpSymlog] = SymlogNorm(ally.Hp); f[BlockSymlog] = SymlogNorm(ally.Block);
        foreach (PowerToken power in ally.Powers) AddPower(b, power, owner);
        return idx;
    }

    private static int AddEnemy(Builder b, EnemyToken enemy, int enemyIndex, int playableDamage, int tpMaxDmg, float tpLethal)
    {
        int owner = FeatureSequence.OwnerEnemyBase + enemyIndex;
        VisibleIntent intent = enemy.VisibleIntent;
        Span<float> f = b.Reserve(out int idx, FeatureSequence.TokenEnemy, primaryId: enemy.MonsterId, ownerId: owner, slotId: 1 + enemyIndex, subtypeId: 8 + (int)intent.Kind);
        f[HpRatio] = enemy.MaxHp > 0 ? (float)enemy.Hp / enemy.MaxHp : 0f;
        f[HpScaled] = enemy.Hp / 100f; f[MaxHpScaled] = enemy.MaxHp / 100f; f[BlockScaled] = enemy.Block / 100f;
        f[HpSymlog] = SymlogNorm(enemy.Hp); f[BlockSymlog] = SymlogNorm(enemy.Block);
        f[EnemyPassiveDamageSymlog] = SymlogNorm(enemy.PassiveTurnDamage); f[EnemyPassiveLethal] = enemy.PassiveLethal;
        f[EnemyForecastDamageSymlog] = SymlogNorm(enemy.ForecastDamage);
        f[EnemyForecastAttackProb] = enemy.ForecastAttackPct / 100f;
        f[EnemyForecastBuffProb] = enemy.ForecastBuffPct / 100f;
        f[EnemyForecastDebuffProb] = enemy.ForecastDebuffPct / 100f;
        f[TargetPreviewDamageSymlog] = SymlogNorm(tpMaxDmg); f[TargetPreviewLethal] = tpLethal;
        f[IntentDamageScaled] = intent.Damage / 100f; f[IntentHitsScaled] = intent.Hits / 10f; f[IntentBlockScaled] = intent.Block / 100f;
        if (intent.Damage > 0) f[DamageSymlog] = SymlogNorm(intent.Damage * (intent.Hits > 0 ? intent.Hits : 1));
        if (enemy.Hp > 0 && enemy.Hp + Math.Max(enemy.Block, 0) <= playableDamage) f[CalcKillableFlag] = 1f;
        ushort iflags = intent.IntentFlags;
        f[IntentHasAttack] = (iflags & ((1 << (int)VisibleIntentKind.Attack) | (1 << (int)VisibleIntentKind.DeathBlow))) != 0 ? 1f : 0f;
        f[IntentHasDefend] = (iflags & (1 << (int)VisibleIntentKind.Defend)) != 0 ? 1f : 0f;
        f[IntentHasBuff] = (iflags & ((1 << (int)VisibleIntentKind.Buff) | (1 << (int)VisibleIntentKind.Heal) | (1 << (int)VisibleIntentKind.Summon))) != 0 ? 1f : 0f;
        f[IntentHasDebuff] = (iflags & ((1 << (int)VisibleIntentKind.Debuff) | (1 << (int)VisibleIntentKind.StatusCard))) != 0 ? 1f : 0f;
        foreach (PowerToken power in enemy.Powers) AddPower(b, power, owner);
        return idx;
    }

    private static int AddCard(Builder b, CardToken card, int tokenType, int slotId = 0, int tpMaxDmg = 0, float tpLethal = 0f)
    {
        Span<float> f = b.Reserve(out int idx, tokenType, primaryId: card.CardId, secondaryId: card.EnchantmentId, tertiaryId: card.AfflictionId, ownerId: FeatureSequence.OwnerPlayer, slotId: slotId, subtypeId: (int)card.TargetKind);
        f[UpgradeOrCountScaled] = card.UpgradeLevel / 10f; f[CostKindScaled] = (int)card.CostKind / 2f;
        f[CostScaled] = card.Cost / 10f; f[PlayableOrEnabled] = card.Playable;
        f[PreviewDamageScaled] = card.PreviewDamage / 100f; f[PreviewBlockScaled] = card.PreviewBlock / 100f;
        f[PreviewHitsScaled] = card.PreviewHits / 10f; f[FlagsScaled] = card.Flags / 1000f;
        if (card.PreviewDamage > 0) f[DamageSymlog] = SymlogNorm(card.PreviewDamage * (card.PreviewHits > 0 ? card.PreviewHits : 1));
        if (card.PreviewBlock > 0) f[BlockSymlog] = SymlogNorm(card.PreviewBlock);
        if (tpMaxDmg > 0) f[TargetPreviewDamageSymlog] = SymlogNorm(tpMaxDmg);
        f[TargetPreviewLethal] = tpLethal;
        FillSmallIntBuckets(f, card.Cost);
        return idx;
    }

    private static void AddDrawEntry(Builder b, DrawPileEntry entry)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenDrawEntry, primaryId: entry.CardId, ownerId: FeatureSequence.OwnerPlayer);
        f[UpgradeOrCountScaled] = entry.UpgradeLevel / 10f;
        f[StackOrCountScaled] = entry.Count / 1024f;
    }

    private static void FillMapNodeFeatures(Span<float> f, MapNodeToken node, int nodeIdx, MapTopology topo)
    {
        f[MapColScaled] = node.Col / 7f; f[MapRowScaled] = node.Row / 16f; f[UsedUpOrVisited] = node.Visited;
        f[MapIsCurrent] = topo.IsCurrent[nodeIdx]; f[MapIsAdjacentStep] = topo.IsAdjacentStep[nodeIdx]; f[MapIsReachable] = topo.IsReachable[nodeIdx];
        f[MapInDegreeScaled] = topo.InDegree[nodeIdx] / 8f; f[MapOutDegreeScaled] = topo.OutDegree[nodeIdx] / 8f;
        f[MapDownstreamElitesScaled] = topo.DownstreamElites[nodeIdx] / 10f; f[MapDownstreamRestsScaled] = topo.DownstreamRests[nodeIdx] / 10f;
        f[MapDownstreamShopsScaled] = topo.DownstreamShops[nodeIdx] / 10f;
        f[MapMaxPathElitesScaled] = Math.Min(topo.MaxPathElites[nodeIdx], 6) / 6f; f[MapMinPathElitesScaled] = Math.Min(topo.MinPathElites[nodeIdx], 6) / 6f;
        f[MapDistRestScaled] = topo.DistRest[nodeIdx] / 16f; f[MapRestBeforeElite] = topo.RestBeforeElite[nodeIdx];
    }

    private static int AddOption(Builder b, OptionToken option, int optionIndex, MapState map, MapTopology topo, int playerGold)
    {
        Span<float> f = b.Reserve(out int idx, FeatureSequence.TokenOption, primaryId: option.EntityId, secondaryId: option.EnchantmentId, ownerId: FeatureSequence.OwnerGlobal, slotId: 1 + optionIndex, subtypeId: (int)option.OptionKind);
        f[UpgradeOrCountScaled] = option.UpgradeLevel / 10f; f[PlayableOrEnabled] = option.Enabled;
        f[PriceScaled] = option.Price / 1000f; f[AmountScaled] = option.Amount / 100f;
        f[SelectedOrDiscardable] = option.Selected; f[AmountSymlog] = SymlogNorm(option.Amount);
        if (option.Price > 0)
        {
            f[GoldSymlog] = SymlogNorm(option.Price);
            f[ShopGoldSurplusSymlog] = SymlogNorm(Math.Max(playerGold - option.Price, 0));
            f[ShopPriceToGoldRatio] = MathF.Min((float)option.Price / Math.Max(playerGold, 1), 2f) / 2f;
        }
        uint oflags = option.OptionFlags;
        f[OptionRiskFlag] = (oflags & ((1u << 0) | (1u << 2) | (1u << 4) | (1u << 6))) != 0 ? 1f : 0f;
        f[OptionRewardFlag] = (oflags & ((1u << 1) | (1u << 3) | (1u << 5) | (1u << 7))) != 0 ? 1f : 0f;
        f[OptionKeyScaled] = ((oflags >> 8) & 0xFFu) / 255f;
        f[OptionCostDeltaScaled] = option.PreviewCostDelta / 5f;
        f[OptionDamageDeltaSymlog] = SymlogNorm(option.PreviewDamageDelta);
        f[OptionBlockDeltaSymlog] = SymlogNorm(option.PreviewBlockDelta);
        if (option.OptionKind == OptionKind.MapChoice && option.Amount >= 0 && option.Amount < map.Nodes.Count)
            FillMapNodeFeatures(f, map.Nodes[option.Amount], option.Amount, topo);
        return idx;
    }

    private static void AddMapNode(Builder b, MapNodeToken node, int nodeIdx, MapTopology topo, SummaryState summary)
    {
        Span<float> f = b.Reserve(
            out _, FeatureSequence.TokenMapNode,
            primaryId: node.Kind == MapNodeKind.Boss ? summary.BossEncounterId : 0,
            secondaryId: node.Kind == MapNodeKind.Boss ? summary.SecondBossEncounterId : 0,
            ownerId: FeatureSequence.OwnerGlobal, slotId: 1 + nodeIdx, subtypeId: 20 + (int)node.Kind);
        FillMapNodeFeatures(f, node, nodeIdx, topo);
    }
}
