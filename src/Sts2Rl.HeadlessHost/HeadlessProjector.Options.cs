using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Runs.History;
using SpireHost.Driver;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;

using Sts2Rl.SharedProjection;

namespace Sts2Rl.HeadlessHost;

internal sealed partial class HeadlessProjector
{
    private HeadlessProjection FinalizeProjection(
        RunState runState,
        Player player,
        CombatState? combatState,
        PlayerCombatState? pcs,
        List<Creature> enemies,
        List<Creature> allies,
        MapState mapState,
        List<CardToken> handTokens,
        List<PotionToken> potionTokens,
        List<OptionToken> options,
        ScreenKind screenKind,
        ushort contextId,
        byte selectMin,
        byte selectMax,
        byte selectedCount,
        bool[] mask,
        int[] actionMap,
        bool isDecisionReady,
        bool isRunOver,
        RunOutcome outcome)
    {
        ushort bossEncounterId = runState.Act?.BossEncounter != null
            ? VocabId(runState.Act.BossEncounter.Id)
            : (ushort)0;
        ushort secondBossEncounterId = runState.Act?.SecondBossEncounter != null
            ? VocabId(runState.Act.SecondBossEncounter.Id)
            : (ushort)0;

        if (runState.CurrentActIndex != _histAct || runState.TotalFloor != _histFloor)
        {
            _histAct = runState.CurrentActIndex;
            _histFloor = runState.TotalFloor;
            _histRoomSteps = 0;
            _histLastAction = 0;
            _parentScreenKind = ScreenKind.Combat;
            _parentItemIds.Clear();
        }
        if (screenKind is ScreenKind.Shop or ScreenKind.Reward)
        {
            _parentScreenKind = screenKind;
            _parentItemIds.Clear();
            foreach (OptionToken o in options)
            {
                if (o.Enabled == 1 && o.EntityId > 1 && _parentItemIds.Count < ObservationLimits.MaxParentItems)
                {
                    _parentItemIds.Add(o.EntityId);
                }
            }
        }

        int removalsUsed = Math.Max(0, player.ExtraFields.CardShopRemovalsUsed);
        int removalPrice = 75 + 25 * removalsUsed;
        byte actCombatsDone = 0;
        byte actElitesDone = 0;
        ushort lastEliteId = 0;
        IReadOnlyList<IReadOnlyList<MapPointHistoryEntry>> history = runState.MapPointHistory;
        if (runState.CurrentActIndex >= 0 && runState.CurrentActIndex < history.Count)
        {
            IReadOnlyList<MapPointHistoryEntry> actHist = history[runState.CurrentActIndex];
            for (int hi = 0; hi < actHist.Count; hi++)
            {
                MapPointHistoryEntry entry = actHist[hi];
                if (entry.MapPointType == MapPointType.Monster)
                {
                    if (actCombatsDone < byte.MaxValue) actCombatsDone++;
                }
                else if (entry.MapPointType == MapPointType.Elite)
                {
                    if (actElitesDone < byte.MaxValue) actElitesDone++;
                    if (entry.Rooms.Count > 0 && entry.Rooms[0].ModelId is { } eliteModelId)
                    {
                        lastEliteId = VocabId(eliteModelId);
                    }
                }
            }
        }

        var snapshot = new ObservationSnapshot
        {
            Summary = new SummaryState
            {
                ScreenKind = screenKind,
                ActIndex = (byte)Math.Clamp(runState.CurrentActIndex, 0, byte.MaxValue),
                AscensionLevel = (byte)Math.Clamp(runState.AscensionLevel, 0, byte.MaxValue),
                RunOutcome = outcome,
                ActFloor = (ushort)Math.Clamp(runState.ActFloor, 0, ushort.MaxValue),
                TotalFloor = (ushort)Math.Clamp(runState.TotalFloor, 0, ushort.MaxValue),
                ContextId = contextId,
                SelectMin = selectMin,
                SelectMax = selectMax,
                SelectedCount = selectedCount,
                PlayerCount = (byte)Math.Clamp(runState.Players.Count, 1, byte.MaxValue),
                BossEncounterId = bossEncounterId,
                SecondBossEncounterId = secondBossEncounterId,
                ShopRemovalCount = (byte)Math.Clamp(removalsUsed, 0, byte.MaxValue),
                ShopRemovalPrice = (ushort)Math.Clamp(removalPrice, 0, ushort.MaxValue),
                ActCombatsDone = actCombatsDone,
                ActElitesDone = actElitesDone,
                LastEliteId = lastEliteId,
                HistoryRoomSteps = _histRoomSteps,
                HistoryLastAction = _histLastAction,
                HistoryDeclinedRewards = (byte)Math.Clamp(_skippedCardRewards.Count, 0, byte.MaxValue)
            },
            Player = ProjectPlayer(player, pcs, potionTokens),
            Combat = ProjectCombat(combatState, pcs, handTokens, allies, enemies),
            Map = mapState,
            Choices = new ChoiceState
            {
                Options = options,
                ParentScreenKind = screenKind == ScreenKind.CardSelect ? _parentScreenKind : ScreenKind.Combat,
                ParentItemIds = screenKind == ScreenKind.CardSelect ? new List<ushort>(_parentItemIds) : new List<ushort>()
            }
        };

        ObservationSnapshot canonical = ObservationCanonicalizer.Normalize(snapshot);

        int totalEnemyHp = 0;
        foreach (Creature enemy in enemies)
        {
            totalEnemyHp += Math.Max(0, enemy.CurrentHp);
        }

        int deckSize = 0;
        int upgradedCardCount = 0;
        foreach (CardModel deckCard in player.Deck.Cards)
        {
            if (deckCard.Type is not (CardType.Curse or CardType.Status or CardType.Quest))
            {
                deckSize++;
            }
            if (deckCard.CurrentUpgradeLevel > 0)
            {
                upgradedCardCount += deckCard.CurrentUpgradeLevel;
            }
        }

        int potionCount = 0;
        foreach (PotionModel? pot in player.PotionSlots)
        {
            if (pot != null)
            {
                potionCount++;
            }
        }

        bool hasUnclaimedFreeReward = screenKind == ScreenKind.Reward && options.Any(o =>
            o.Enabled == 1 && o.OptionKind is OptionKind.GoldReward or OptionKind.RelicReward);

        return new HeadlessProjection
        {
            Snapshot = canonical,
            AuthoritativeActionMask = mask,
            ActionIdToChoiceIndex = actionMap,
            IsDecisionReady = isDecisionReady,
            IsRunOver = isRunOver,
            InCombat = combatState != null,
            Outcome = outcome,
            LocalPlayerHp = player.Creature.CurrentHp,
            LocalPlayerMaxHp = player.Creature.MaxHp,
            LocalPlayerGold = player.Gold,
            TotalFloor = runState.TotalFloor,
            AliveEnemies = enemies.Count,
            TotalEnemyHp = totalEnemyHp,
            DeckSize = deckSize,
            UpgradedCardCount = upgradedCardCount,
            RelicCount = player.Relics.Count,
            PotionCount = potionCount,
            HasUnclaimedFreeReward = hasUnclaimedFreeReward
        };
    }

    private OptionToken BuildOptionToken(
        Decision decision,
        LegalAction act,
        Player player,
        Dictionary<MapCoord, int> coordToCanonicalIndex)
    {
        switch (act.Verb)
        {
            case Verb.Travel when act.Source.Kind == RefKind.MapPoint:
            {
                int canonicalIdx = coordToCanonicalIndex.TryGetValue(act.Source.MapPoint.coord, out int idx) ? idx : 0;
                return new OptionToken
                {
                    OptionKind = OptionKind.MapChoice,
                    Enabled = 1,
                    Amount = canonicalIdx
                };
            }
            case Verb.SelectCard when act.Source.Kind == RefKind.Card:
            {
                CardModel card = act.Source.Card;
                (sbyte costDelta, short dmgDelta, short blkDelta) = decision.Kind == DecisionKind.CardSelect
                    && (CardSelectKind)decision.SubKind is CardSelectKind.DeckUpgrade or CardSelectKind.HandUpgrade
                    ? ComputeUpgradePreviewDeltas(card)
                    : ((sbyte)0, (short)0, (short)0);
                return new OptionToken
                {
                    OptionKind = OptionKind.CardSelectChoice,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = 1,
                    EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0,
                    PreviewCostDelta = costDelta,
                    PreviewDamageDelta = dmgDelta,
                    PreviewBlockDelta = blkDelta
                };
            }
            case Verb.PickOfferCard when act.Source.Kind == RefKind.Card:
            {
                CardModel card = act.Source.Card;
                return new OptionToken
                {
                    OptionKind = OptionKind.CardReward,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = 1,
                    EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                };
            }
            case Verb.ConfirmSelection:
                return new OptionToken { OptionKind = OptionKind.Confirm, Enabled = 1 };
            case Verb.Skip:
            case Verb.Cancel:
                return new OptionToken { OptionKind = OptionKind.Skip, Enabled = 1 };
            case Verb.Proceed:
                return new OptionToken
                {
                    OptionKind = decision.Kind == DecisionKind.Shop ? OptionKind.Leave : OptionKind.Proceed,
                    Enabled = 1
                };
            case Verb.OpenChest:
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
            case Verb.CrystalClick:
                return new OptionToken
                {
                    OptionKind = OptionKind.EventOption,
                    EntityId = _vocab.GetId("EVENT.CRYSTAL_SPHERE"),
                    Enabled = 1,
                    Amount = act.Source.Index
                };
            case Verb.ChooseOption:
                return BuildChooseOptionToken(decision, act, player);
            default:
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
        }
    }

    private OptionToken BuildChooseOptionToken(Decision decision, LegalAction act, Player player)
    {
        switch (act.Source.Kind)
        {
            case RefKind.Reward:
            {
                Reward reward = act.Source.Reward;
                if (reward is CardReward)
                {
                    return new OptionToken { OptionKind = OptionKind.CardReward, Enabled = 1 };
                }
                if (reward is RelicReward relicReward)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.RelicReward,
                        EntityId = relicReward.Relic != null ? VocabId(relicReward.Relic.Id) : (ushort)0,
                        Enabled = 1
                    };
                }
                if (reward is PotionReward potionReward)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.PotionReward,
                        EntityId = potionReward.Potion != null ? VocabId(potionReward.Potion.Id) : (ushort)0,
                        Enabled = 1
                    };
                }
                if (reward is GoldReward goldReward)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.GoldReward,
                        Enabled = 1,
                        Amount = goldReward.Amount
                    };
                }
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
            }
            case RefKind.ShopEntry:
            {
                MerchantEntry entry = act.Source.ShopEntry;
                if (entry is MerchantCardEntry cardEntry && cardEntry.CreationResult != null)
                {
                    CardModel card = cardEntry.CreationResult.Card;
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopCard,
                        EntityId = VocabId(card.Id),
                        UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                        Price = entry.Cost,
                        Enabled = 1,
                        EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                    };
                }
                if (entry is MerchantRelicEntry relicEntry && relicEntry.Model != null)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopRelic,
                        EntityId = VocabId(relicEntry.Model.Id),
                        Price = entry.Cost,
                        Enabled = 1
                    };
                }
                if (entry is MerchantPotionEntry potionEntry && potionEntry.Model != null)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopPotion,
                        EntityId = VocabId(potionEntry.Model.Id),
                        Price = entry.Cost,
                        Enabled = 1
                    };
                }
                if (entry is MerchantCardRemovalEntry)
                {
                    return new OptionToken
                    {
                        OptionKind = OptionKind.ShopCardRemoval,
                        Price = entry.Cost,
                        Enabled = 1
                    };
                }
                return new OptionToken { OptionKind = OptionKind.Proceed, Price = entry.Cost, Enabled = 1 };
            }
            case RefKind.RestOption:
            {
                string slug = StringHelper.Slugify(act.Source.RestOption.GetType().Name);
                return new OptionToken
                {
                    OptionKind = OptionKind.RestOption,
                    EntityId = _vocab.GetId($"REST_SITE_OPTION.{slug}"),
                    Enabled = 1
                };
            }
            case RefKind.EventOption:
            {
                var opt = act.Source.EventOption;
                ushort eventId = decision.Context is EventContext evCtx && evCtx.Event != null
                    ? VocabId(evCtx.Event.Id)
                    : (ushort)0;
                ushort relicId = opt.Relic != null ? VocabId(opt.Relic.Id) : (ushort)0;
                uint flags = ComputeEventOptionFlags(opt, player);
                return new OptionToken
                {
                    OptionKind = opt.IsProceed ? OptionKind.Proceed : OptionKind.EventOption,
                    EntityId = eventId,
                    Enabled = 1,
                    Amount = Math.Max(0, act.Source.Index),
                    EnchantmentId = relicId,
                    OptionFlags = flags
                };
            }
            case RefKind.TreasureRelic:
            {
                RelicModel relic = act.Source.Relic;
                return new OptionToken
                {
                    OptionKind = OptionKind.RelicReward,
                    EntityId = VocabId(relic.Id),
                    Enabled = 1
                };
            }
            case RefKind.CardRewardAlt:
                return new OptionToken { OptionKind = OptionKind.Skip, Enabled = 1, Amount = act.Source.Index };
            case RefKind.Bundle:
                return new OptionToken { OptionKind = OptionKind.CardSelectChoice, Enabled = 1, Amount = act.Source.Index };
            case RefKind.ConfirmChoice:
                return new OptionToken
                {
                    OptionKind = act.Source.Index == 1 ? OptionKind.Confirm : OptionKind.Skip,
                    Enabled = 1
                };
            default:
                return new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 };
        }
    }

    private static int MapTargetSlot(
        GameRef target,
        Player localPlayer,
        List<Creature> enemies,
        List<Creature> allies)
    {
        if (target.IsNone || target.Kind != RefKind.Creature)
        {
            return 0;
        }
        Creature creature = target.Creature;
        if (creature == localPlayer.Creature || creature == localPlayer.Osty)
        {
            return 0;
        }
        for (int i = 0; i < enemies.Count; i++)
        {
            if (enemies[i] == creature)
            {
                return ActionSpace.EnemyTargetStart + i;
            }
        }
        for (int i = 0; i < allies.Count; i++)
        {
            if (allies[i] == creature)
            {
                return ActionSpace.AllyTargetStart + i;
            }
        }
        return -1;
    }

    private static ScreenKind MapScreenKind(DecisionKind kind) => kind switch
    {
        DecisionKind.Combat => ScreenKind.Combat,
        DecisionKind.Map => ScreenKind.Map,
        DecisionKind.Event or DecisionKind.Crystal => ScreenKind.Event,
        DecisionKind.Shop => ScreenKind.Shop,
        DecisionKind.Reward or DecisionKind.CardReward or DecisionKind.Treasure => ScreenKind.Reward,
        DecisionKind.Rest => ScreenKind.RestSite,
        DecisionKind.CardSelect or DecisionKind.Bundle or DecisionKind.Confirm => ScreenKind.CardSelect,
        DecisionKind.Terminal => ScreenKind.GameOver,
        _ => ScreenKind.Map
    };

    private ushort ResolveContextId(Decision decision, RunState runState, CombatState? combatState)
    {
        return decision.Kind switch
        {
            DecisionKind.Combat => combatState?.Encounter != null
                ? VocabId(combatState.Encounter.Id)
                : _vocab.GetId("SCREEN_CONTEXT.COMBAT"),
            DecisionKind.Map => _vocab.GetId("SCREEN_CONTEXT.MAP"),
            DecisionKind.Reward or DecisionKind.CardReward => _vocab.GetId("SCREEN_CONTEXT.REWARD"),
            DecisionKind.Treasure => _vocab.GetId("SCREEN_CONTEXT.TREASURE"),
            DecisionKind.Shop => _vocab.GetId("SCREEN_CONTEXT.SHOP"),
            DecisionKind.Rest => _vocab.GetId("SCREEN_CONTEXT.REST_SITE"),
            DecisionKind.Crystal => _vocab.GetId("EVENT.CRYSTAL_SPHERE"),
            DecisionKind.Event => decision.Context is EventContext evCtx && evCtx.Event != null
                ? VocabId(evCtx.Event.Id)
                : (ushort)0,
            DecisionKind.CardSelect => (CardSelectKind)decision.SubKind switch
            {
                CardSelectKind.DeckUpgrade or CardSelectKind.HandUpgrade => _vocab.GetId("CARD_SELECT_CONTEXT.TO_UPGRADE"),
                CardSelectKind.DeckTransform => _vocab.GetId("CARD_SELECT_CONTEXT.TO_TRANSFORM"),
                CardSelectKind.DeckEnchant => _vocab.GetId("CARD_SELECT_CONTEXT.TO_ENCHANT"),
                CardSelectKind.Hand or CardSelectKind.HandDiscard => _vocab.GetId("CARD_SELECT_CONTEXT.FROM_HAND"),
                CardSelectKind.DeckRemoval or CardSelectKind.DeckGeneric => _vocab.GetId("CARD_SELECT_CONTEXT.FROM_DECK"),
                _ => _vocab.GetId("CARD_SELECT_CONTEXT.GENERIC")
            },
            _ => (ushort)0
        };
    }

}
