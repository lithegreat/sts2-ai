using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Runs;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;

namespace Sts2Rl.SharedProjection;

/// <summary>
/// Pure, strict-POMDP game-state projection shared identically by GameCore (live/Godot)
/// and HeadlessHost (pure-.NET). Reads only UI-visible local-player state.
/// </summary>
internal static class SharedGameProjection
{
    public static ushort VocabId(VocabTable vocab, ModelId id) => vocab.GetModelId(id.Category, id.Entry);

    public static PlayerState ProjectPlayer(
        VocabTable vocab,
        Player player,
        PlayerCombatState? pcs,
        List<PotionToken> potionTokens)
    {
        var relics = new List<RelicToken>(Math.Min(player.Relics.Count, ObservationLimits.MaxRelics));
        foreach (RelicModel relic in player.Relics)
        {
            if (relics.Count >= ObservationLimits.MaxRelics) break;
            relics.Add(new RelicToken
            {
                RelicId = VocabId(vocab, relic.Id),
                StackCount = relic.StackCount,
                Counter = relic.ShowCounter ? relic.DisplayAmount : 0,
                UsedUp = relic.IsUsedUp ? (byte)1 : (byte)0,
                TriggerArmed = relic.Status == RelicStatus.Active ? (byte)1 : (byte)0
            });
        }

        var orbs = new List<OrbToken>();
        byte orbSlots = 0, arrowSlots = 0, availableArrows = 0;
        if (pcs != null)
        {
            orbSlots = (byte)Math.Clamp(pcs.OrbQueue.Capacity, 0, byte.MaxValue);
            foreach (OrbModel orb in pcs.OrbQueue.Orbs)
            {
                if (orbs.Count >= ObservationLimits.MaxOrbs) break;
                orbs.Add(new OrbToken
                {
                    OrbId = VocabId(vocab, orb.Id),
                    PassiveValue = (int)orb.PassiveVal,
                    EvokeValue = (int)orb.EvokeVal
                });
            }
            arrowSlots = (byte)Math.Clamp(pcs.Arrows.Count, 0, byte.MaxValue);
            availableArrows = (byte)Math.Clamp(pcs.AvailableArrowCount, 0, byte.MaxValue);
        }

        var masterDeck = new List<CardToken>(Math.Min(player.Deck.Cards.Count, ObservationLimits.MaxPileCards));
        foreach (CardModel card in player.Deck.Cards)
        {
            if (masterDeck.Count >= ObservationLimits.MaxPileCards) break;
            masterDeck.Add(ProjectCard(vocab, card, playable: false));
        }

        return new PlayerState
        {
            CharacterId = VocabId(vocab, player.Character.Id),
            Hp = player.Creature.CurrentHp,
            MaxHp = player.Creature.MaxHp,
            Block = player.Creature.Block,
            Energy = pcs?.Energy ?? 0,
            MaxEnergy = pcs?.MaxEnergy ?? player.MaxEnergy,
            Stars = pcs?.Stars ?? 0,
            OrbSlots = orbSlots,
            ArrowSlots = arrowSlots,
            AvailableArrows = availableArrows,
            Gold = player.Gold,
            PotionSlots = potionTokens,
            Powers = ProjectPowers(vocab, player.Creature),
            Relics = relics,
            Orbs = orbs,
            MasterDeck = masterDeck
        };
    }

    public static CombatView ProjectCombat(
        VocabTable vocab,
        CombatState? combatState,
        PlayerCombatState? pcs,
        List<CardToken> handTokens,
        List<Creature> allies,
        List<Creature> enemies,
        Func<Creature, (int PassiveDamage, byte PassiveLethal)>? enemyPassive = null,
        List<HandTargetPreview>? targetPreviews = null,
        Func<Creature, CombatState, (int ForecastDamage, byte ForecastAttackPct, byte ForecastBuffPct, byte ForecastDebuffPct)>? enemyForecast = null)
    {
        if (combatState == null || pcs == null)
            return new CombatView();

        // Draw pile: strict unordered multiset only (never read or encode order).
        var drawCounts = new Dictionary<(ushort CardId, byte UpgradeLevel), int>();
        foreach (CardModel card in pcs.DrawPile.Cards)
        {
            var key = (VocabId(vocab, card.Id), (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue));
            drawCounts.TryGetValue(key, out int count);
            drawCounts[key] = count + 1;
        }
        var drawPile = drawCounts
            .OrderBy(kv => kv.Key.CardId)
            .ThenBy(kv => kv.Key.UpgradeLevel)
            .Take(ObservationLimits.MaxDrawEntries)
            .Select(kv => new DrawPileEntry
            {
                CardId = kv.Key.CardId,
                UpgradeLevel = kv.Key.UpgradeLevel,
                Count = (ushort)Math.Clamp(kv.Value, 1, ushort.MaxValue)
            })
            .ToList();

        var allyTokens = new List<AllyToken>(allies.Count);
        foreach (Creature ally in allies)
        {
            ushort id = ally.IsPlayer && ally.Player != null
                ? VocabId(vocab, ally.Player.Character.Id)
                : (ally.Monster != null ? VocabId(vocab, ally.Monster.Id) : VocabTable.UnknownId);
            allyTokens.Add(new AllyToken
            {
                MonsterId = id,
                IsPlayer = ally.IsPlayer ? (byte)1 : (byte)0,
                Hp = ally.CurrentHp,
                MaxHp = ally.MaxHp,
                Block = ally.Block,
                Powers = ProjectPowers(vocab, ally)
            });
        }

        var enemyTokens = new List<EnemyToken>(enemies.Count);
        foreach (Creature enemy in enemies)
        {
            (int passiveDmg, byte passiveLethal) = enemyPassive != null ? enemyPassive(enemy) : (0, (byte)0);
            VisibleIntent visIntent = ProjectVisibleIntent(enemy, combatState);
            (int fcDmg, byte fcAtk, byte fcBuff, byte fcDebuff) =
                visIntent.Kind != VisibleIntentKind.Unknown && enemyForecast != null
                    ? enemyForecast(enemy, combatState)
                    : (0, (byte)0, (byte)0, (byte)0);
            enemyTokens.Add(new EnemyToken
            {
                MonsterId = enemy.Monster != null ? VocabId(vocab, enemy.Monster.Id) : VocabTable.UnknownId,
                Hp = enemy.CurrentHp,
                MaxHp = enemy.MaxHp,
                Block = enemy.Block,
                Powers = ProjectPowers(vocab, enemy),
                VisibleIntent = visIntent,
                PassiveTurnDamage = passiveDmg,
                PassiveLethal = passiveLethal,
                ForecastDamage = fcDmg,
                ForecastAttackPct = fcAtk,
                ForecastBuffPct = fcBuff,
                ForecastDebuffPct = fcDebuff
            });
        }

        return new CombatView
        {
            TurnNumber = pcs.TurnNumber,
            RoundNumber = combatState.RoundNumber,
            Hand = handTokens,
            DrawPile = drawPile,
            DiscardPile = pcs.DiscardPile.Cards.Take(ObservationLimits.MaxPileCards).Select(c => ProjectCard(vocab, c, playable: false)).ToList(),
            ExhaustPile = pcs.ExhaustPile.Cards.Take(ObservationLimits.MaxPileCards).Select(c => ProjectCard(vocab, c, playable: false)).ToList(),
            Allies = allyTokens,
            Enemies = enemyTokens,
            TargetPreviews = targetPreviews ?? new List<HandTargetPreview>()
        };
    }

    public static List<PowerToken> ProjectPowers(VocabTable vocab, Creature creature)
    {
        var powers = new List<PowerToken>();
        foreach (PowerModel power in creature.Powers)
        {
            if (power.IsVisible && powers.Count < ObservationLimits.MaxPowers)
            {
                powers.Add(new PowerToken
                {
                    PowerId = VocabId(vocab, power.Id),
                    Amount = power.Amount,
                    DisplayAmount = power.DisplayAmount
                });
            }
        }
        return powers;
    }

    public static VisibleIntentKind MapIntentType(IntentType intentType) => intentType switch
    {
        IntentType.Attack => VisibleIntentKind.Attack,
        IntentType.Defend => VisibleIntentKind.Defend,
        IntentType.Buff => VisibleIntentKind.Buff,
        IntentType.Debuff or IntentType.CardDebuff => VisibleIntentKind.Debuff,
        IntentType.Escape => VisibleIntentKind.Escape,
        IntentType.Heal => VisibleIntentKind.Heal,
        IntentType.Summon => VisibleIntentKind.Summon,
        IntentType.Sleep => VisibleIntentKind.Sleep,
        IntentType.Stun => VisibleIntentKind.Stun,
        IntentType.StatusCard => VisibleIntentKind.StatusCard,
        IntentType.DeathBlow => VisibleIntentKind.DeathBlow,
        _ => VisibleIntentKind.Unknown
    };

    public static VisibleIntent ProjectVisibleIntent(Creature enemy, CombatState combatState)
    {
        IReadOnlyList<AbstractIntent>? intents = enemy.Monster?.NextMove?.Intents;
        if (intents == null || intents.Count == 0)
            return new VisibleIntent { Kind = VisibleIntentKind.Unknown };

        AbstractIntent primary = intents.FirstOrDefault(i => i.IntentType is IntentType.Attack or IntentType.DeathBlow) ?? intents[0];
        if (primary is HiddenIntent || primary.IntentType is IntentType.Hidden or IntentType.Unknown)
            return new VisibleIntent { Kind = VisibleIntentKind.Unknown };

        ushort intentFlags = 0;
        foreach (AbstractIntent intent in intents)
        {
            if (intent is HiddenIntent || intent.IntentType is IntentType.Hidden or IntentType.Unknown)
                return new VisibleIntent { Kind = VisibleIntentKind.Unknown };
            VisibleIntentKind mapped = MapIntentType(intent.IntentType);
            if (mapped != VisibleIntentKind.Unknown) intentFlags |= (ushort)(1 << (int)mapped);
        }

        int damage = 0;
        byte hits = 0;
        if (primary is AttackIntent attackIntent)
        {
            damage = attackIntent.GetSingleDamage(combatState.Allies, enemy);
            hits = (byte)Math.Clamp(Math.Max(1, attackIntent.Repeats), 1, byte.MaxValue);
        }

        return new VisibleIntent
        {
            Kind = MapIntentType(primary.IntentType),
            Damage = damage,
            Hits = hits,
            Block = intents.Any(i => i.IntentType == IntentType.Defend) ? 1 : 0,
            IntentFlags = intentFlags
        };
    }

    public static CardToken ProjectCard(VocabTable vocab, CardModel card, bool playable)
    {
        CardCostKind costKind;
        short cost;
        if (card.EnergyCost.CostsX) { costKind = CardCostKind.X; cost = 0; }
        else if (card.Keywords.Contains(CardKeyword.Unplayable)) { costKind = CardCostKind.Unplayable; cost = -1; }
        else { costKind = CardCostKind.Normal; cost = (short)Math.Clamp(card.EnergyCost.GetAmountToSpend(), short.MinValue, short.MaxValue); }

        int previewDamage = 0, previewBlock = 0;
        byte previewHits = 0;
        if (card.DynamicVars.TryGetValue("Damage", out DynamicVar? dmgVar)) { previewDamage = (int)dmgVar.PreviewValue; previewHits = 1; }
        if (card.DynamicVars.TryGetValue("Repeat", out DynamicVar? repVar) && previewHits > 0)
            previewHits = (byte)Math.Clamp((int)repVar.PreviewValue, 1, byte.MaxValue);
        if (card.DynamicVars.TryGetValue("Block", out DynamicVar? blkVar)) previewBlock = (int)blkVar.PreviewValue;

        uint flags = 0;
        foreach (CardKeyword kw in card.Keywords)
        {
            int bit = (int)kw;
            if (bit >= 0 && bit < 32) flags |= 1u << bit;
        }

        return new CardToken
        {
            CardId = VocabId(vocab, card.Id),
            UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
            CostKind = costKind,
            Cost = cost,
            TargetKind = MapTargetType(card.TargetType),
            Playable = playable ? (byte)1 : (byte)0,
            PreviewDamage = previewDamage,
            PreviewBlock = previewBlock,
            PreviewHits = previewHits,
            Flags = flags,
            EnchantmentId = card.Enchantment != null ? VocabId(vocab, card.Enchantment.Id) : (ushort)0,
            AfflictionId = card.Affliction != null ? VocabId(vocab, card.Affliction.Id) : (ushort)0
        };
    }

    public static uint ComputeEventOptionFlags(MegaCrit.Sts2.Core.Events.EventOption option, Player localPlayer)
    {
        uint flags = 0;
        try { if (option.WillKillPlayer != null && option.WillKillPlayer(localPlayer)) flags |= 1u << 0; } catch { }
        if (option.Relic != null) flags |= 1u << 1;

        if (option.Description?.Variables != null)
        {
            foreach (string rawVarKey in option.Description.Variables.Keys)
            {
                string key = rawVarKey.ToUpperInvariant();
                if (key.Contains("RELIC", StringComparison.Ordinal)) flags |= 1u << 1;
                if (key.Contains("HPLOSS", StringComparison.Ordinal) || key.Contains("LOSEHP", StringComparison.Ordinal) || key.Contains("DAMAGE", StringComparison.Ordinal)) flags |= 1u << 2;
                if (key.Contains("HEAL", StringComparison.Ordinal) || key.Contains("MAXHP", StringComparison.Ordinal)) flags |= 1u << 3;
                if (key.Contains("GOLDCOST", StringComparison.Ordinal) || key.Contains("GOLDLOSS", StringComparison.Ordinal) || key.Contains("COST", StringComparison.Ordinal)) flags |= 1u << 4;
                else if (key.Contains("GOLD", StringComparison.Ordinal)) flags |= 1u << 5;
                if (key.Contains("CURSE", StringComparison.Ordinal)) flags |= 1u << 6;
                if (key.Contains("CARD", StringComparison.Ordinal) || key.Contains("UPGRADE", StringComparison.Ordinal) || key.Contains("TRANSFORM", StringComparison.Ordinal) || key.Contains("REMOVE", StringComparison.Ordinal)) flags |= 1u << 7;
            }
        }

        string textKey = option.TextKey ?? string.Empty;
        if (textKey.Length > 0)
        {
            string upperKey = textKey.ToUpperInvariant();
            if (upperKey.Contains("CURSE", StringComparison.Ordinal)) flags |= 1u << 6;
            if (upperKey.Contains("UPGRADE", StringComparison.Ordinal) || upperKey.Contains("REMOVE", StringComparison.Ordinal) || upperKey.Contains("TRANSFORM", StringComparison.Ordinal)) flags |= 1u << 7;

            uint acc = 2166136261u;
            for (int i = 0; i < textKey.Length; i++) acc = (acc ^ textKey[i]) * 16777619u;
            flags |= (((acc % 255u) + 1u) & 0xFFu) << 8;
        }
        return flags;
    }

    public static (MapState Map, Dictionary<MapCoord, int> CoordToCanonicalIndex) ProjectMap(RunState runState)
    {
        var coordToIndex = new Dictionary<MapCoord, int>();
        ActMap? actMap = runState.Map;
        if (actMap == null) return (new MapState(), coordToIndex);

        var visitedSet = new HashSet<MapCoord>(runState.VisitedMapCoords);
        var pointList = new List<MapPoint>();
        var seenCoords = new HashSet<MapCoord>();
        void TryAdd(MapPoint? pt) { if (pt != null && seenCoords.Add(pt.coord)) pointList.Add(pt); }

        TryAdd(actMap.StartingMapPoint);
        foreach (MapPoint pt in actMap.GetAllMapPoints()) TryAdd(pt);
        TryAdd(actMap.BossMapPoint);
        TryAdd(actMap.SecondBossMapPoint);

        pointList.Sort((a, b) =>
            (a.coord.row, a.coord.col, (byte)MapPointKind(a.PointType), visitedSet.Contains(a.coord) ? 1 : 0)
            .CompareTo((b.coord.row, b.coord.col, (byte)MapPointKind(b.PointType), visitedSet.Contains(b.coord) ? 1 : 0)));

        if (pointList.Count > ObservationLimits.MaxMapNodes)
            pointList = pointList.Take(ObservationLimits.MaxMapNodes).ToList();

        var nodes = new List<MapNodeToken>(pointList.Count);
        for (int i = 0; i < pointList.Count; i++)
        {
            MapPoint pt = pointList[i];
            coordToIndex[pt.coord] = i;
            nodes.Add(new MapNodeToken
            {
                Col = (byte)Math.Clamp(pt.coord.col, 0, byte.MaxValue),
                Row = (byte)Math.Clamp(pt.coord.row, 0, byte.MaxValue),
                Kind = MapPointKind(pt.PointType),
                Visited = visitedSet.Contains(pt.coord) ? (byte)1 : (byte)0
            });
        }

        var edges = new List<MapEdge>();
        foreach (MapPoint pt in pointList)
        {
            if (!coordToIndex.TryGetValue(pt.coord, out int fromIdx)) continue;
            foreach (MapPoint child in pt.Children)
            {
                if (edges.Count >= ObservationLimits.MaxMapEdges) break;
                if (coordToIndex.TryGetValue(child.coord, out int toIdx))
                    edges.Add(new MapEdge { FromLocal = (ushort)fromIdx, ToLocal = (ushort)toIdx });
            }
        }

        ushort currentNode = runState.CurrentMapCoord.HasValue && coordToIndex.TryGetValue(runState.CurrentMapCoord.Value, out int curIdx)
            ? (ushort)curIdx
            : ObservationLimits.NoMapNode;

        return (new MapState { Nodes = nodes, Edges = edges, CurrentNode = currentNode }, coordToIndex);
    }

    public static CardTargetKind MapTargetType(TargetType targetType) => targetType switch
    {
        TargetType.None => CardTargetKind.None,
        TargetType.Self => CardTargetKind.Self,
        TargetType.AnyEnemy => CardTargetKind.Enemy,
        TargetType.AllEnemies or TargetType.RandomEnemy => CardTargetKind.AllEnemies,
        TargetType.AnyPlayer => CardTargetKind.AnyPlayer,
        TargetType.AnyAlly => CardTargetKind.Ally,
        TargetType.AllAllies => CardTargetKind.AllAllies,
        _ => CardTargetKind.Other
    };

    public static MapNodeKind MapPointKind(MapPointType pointType) => pointType switch
    {
        MapPointType.Monster => MapNodeKind.Monster,
        MapPointType.Elite => MapNodeKind.Elite,
        MapPointType.Boss => MapNodeKind.Boss,
        MapPointType.RestSite => MapNodeKind.RestSite,
        MapPointType.Shop => MapNodeKind.Shop,
        MapPointType.Treasure => MapNodeKind.Treasure,
        MapPointType.Unknown => MapNodeKind.Event,
        MapPointType.Ancient => MapNodeKind.Ancient,
        _ => MapNodeKind.Unknown
    };
}
