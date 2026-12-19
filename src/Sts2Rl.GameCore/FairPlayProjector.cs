using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;


/// <summary>
using Sts2Rl.SharedProjection;

namespace Sts2Rl.GameCore;

/// Strict POMDP fair-play projector: reads only UI-visible local-player state from
/// RunState, CombatState, and active Godot screens/overlays. Supports singleplayer
/// and multiplayer co-op seamlessly via LocalContext.
/// </summary>
public sealed partial class FairPlayProjector
{
    private const BindingFlags NonPublicInstance = BindingFlags.Instance | BindingFlags.NonPublic;
    private static readonly ConcurrentDictionary<Type, FieldInfo?> SelectedCardsFields = new();
    private static readonly ConcurrentDictionary<Type, FieldInfo?> PrefsFields = new();
    private static readonly FieldInfo? ChooseACardOpenedTicksField =
        typeof(NChooseACardSelectionScreen).GetField("_openedTicks", NonPublicInstance);
    private static readonly FieldInfo? HandSelectedCardsField =
        typeof(NPlayerHand).GetField("_selectedCards", NonPublicInstance);
    private static readonly FieldInfo? HandPrefsField =
        typeof(NPlayerHand).GetField("_prefs", NonPublicInstance);
    private static readonly FieldInfo? RewardsSkippedButtonsField =
        typeof(NRewardsScreen).GetField("_skippedRewardButtons", NonPublicInstance);
    private static readonly FieldInfo? CrystalSphereEntityField =
        typeof(NCrystalSphereScreen).GetField("_entity", NonPublicInstance);
    private static readonly MethodInfo? GridScreenOnCardClickedMethod =
        typeof(NCardGridSelectionScreen).GetMethod("OnCardClicked", NonPublicInstance);
    private static readonly PropertyInfo? GridColumnsProperty =
        typeof(NCardGrid).GetProperty("Columns", NonPublicInstance);
    private static readonly FieldInfo? GridCardSizeField =
        typeof(NCardGrid).GetField("_cardSize", NonPublicInstance);
    private static readonly PropertyInfo? GridScrollLimitTopProperty =
        typeof(NCardGrid).GetProperty("ScrollLimitTop", NonPublicInstance);
    private static readonly PropertyInfo? GridScrollLimitBottomProperty =
        typeof(NCardGrid).GetProperty("ScrollLimitBottom", NonPublicInstance);
    private static readonly MethodInfo? GridAllocateHoldersMethod =
        typeof(NCardGrid).GetMethod("AllocateCardHolders", NonPublicInstance);

    private readonly VocabTable _vocab;

    public FairPlayProjector(VocabTable vocab)
    {
        _vocab = vocab ?? throw new ArgumentNullException(nameof(vocab));
    }

    public ProjectedDecisionState? TryProjectCurrentState()
    {
        RunState? runState = RunManager.Instance.DebugOnlyGetState();
        if (runState == null)
        {
            return null;
        }

        Player? localPlayer = ResolveLocalPlayer(runState);
        if (localPlayer == null)
        {
            return null;
        }

        CombatState? combatState = CombatManager.Instance.IsInProgress
            ? CombatManager.Instance.DebugOnlyGetState()
            : null;
        PlayerCombatState? pcs = combatState != null ? localPlayer.PlayerCombatState : null;

        // Visible alive enemies & allies (teammates + pets, excluding local player).
        var enemies = new List<Creature>();
        var allies = new List<Creature>();
        if (combatState != null)
        {
            foreach (Creature enemy in combatState.Enemies)
            {
                if (enemy.IsAlive && enemies.Count < ObservationLimits.MaxEnemies)
                {
                    enemies.Add(enemy);
                }
            }

            foreach (Creature ally in combatState.Allies)
            {
                if (ally != localPlayer.Creature && ally.IsAlive && allies.Count < ObservationLimits.MaxAllies)
                {
                    allies.Add(ally);
                }
            }
        }

        // Map projection (always visible on the map screen; also projected so topology is available).
        var (mapState, coordToCanonicalIndex) = ProjectMap(runState);

        // Screen detection + choice/option projection.
        var options = new List<OptionBinding>();
        ushort contextId = 0;
        byte selectMin = 0;
        byte selectMax = 0;
        byte selectedCount = 0;
        Func<Task>? confirmActionAsync = null;
        bool isDecisionReady;
        bool isRunOver = false;
        RunOutcome outcome = RunOutcome.None;

        ScreenKind screenKind = DetectAndProjectScreen(
            runState,
            localPlayer,
            combatState,
            pcs,
            coordToCanonicalIndex,
            options,
            ref contextId,
            ref selectMin,
            ref selectMax,
            ref selectedCount,
            ref confirmActionAsync,
            out isDecisionReady,
            out isRunOver,
            out outcome);

        bool canActInCombat = screenKind == ScreenKind.Combat
            && CombatManager.Instance.IsInProgress
            && pcs != null
            && pcs.Phase == PlayerTurnPhase.Play
            && localPlayer.Creature.IsAlive
            && !RunManager.Instance.ActionExecutor.IsRunning
            && RunManager.Instance.ActionQueueSet.IsEmpty;

        // Hand cards (only playable during local player's Play phase on Combat screen).
        var handCards = new List<CardModel>();
        var handTokens = new List<CardToken>();
        if (pcs != null)
        {
            foreach (CardModel card in pcs.Hand.Cards)
            {
                if (handCards.Count >= ObservationLimits.MaxHandCards)
                {
                    break;
                }
                handCards.Add(card);
                bool playable = canActInCombat && IsCardPlayableWithAnyTarget(card, localPlayer, enemies, allies);
                handTokens.Add(ProjectCard(card, playable));
            }
        }

        // Potion slots (preserved in UI order).
        var potionModels = new List<PotionModel?>();
        var potionTokens = new List<PotionToken>();
        bool canUseOrDiscardPotions = !isRunOver
            && localPlayer.CanUseOrRemovePotions
            && localPlayer.Creature.IsAlive
            && (canActInCombat || (!CombatManager.Instance.IsInProgress && isDecisionReady));

        for (int i = 0; i < localPlayer.PotionSlots.Count && i < ObservationLimits.MaxPotions; i++)
        {
            PotionModel? potion = localPlayer.PotionSlots[i];
            potionModels.Add(potion);
            if (potion == null)
            {
                potionTokens.Add(new PotionToken
                {
                    PotionId = 0,
                    TargetKind = CardTargetKind.None,
                    Usable = 0,
                    Discardable = 0
                });
            }
            else
            {
                bool usable = canUseOrDiscardPotions && IsPotionUsableWithAnyTarget(
                    potion, localPlayer, CombatManager.Instance.IsInProgress, enemies, allies);
                bool discardable = canUseOrDiscardPotions;
                potionTokens.Add(new PotionToken
                {
                    PotionId = VocabId(potion.Id),
                    TargetKind = MapTargetType(potion.TargetType),
                    Usable = usable ? (byte)1 : (byte)0,
                    Discardable = discardable ? (byte)1 : (byte)0
                });
            }
        }

        ushort bossEncounterId = runState.Act?.BossEncounter != null
            ? VocabId(runState.Act.BossEncounter.Id)
            : (ushort)0;
        ushort secondBossEncounterId = runState.Act?.SecondBossEncounter != null
            ? VocabId(runState.Act.SecondBossEncounter.Id)
            : (ushort)0;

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
                SecondBossEncounterId = secondBossEncounterId
            },
            Player = ProjectPlayer(localPlayer, pcs, potionTokens),
            Combat = ProjectCombat(combatState, pcs, handTokens, allies, enemies),
            Map = mapState,
            Choices = new ChoiceState
            {
                Options = options.Select(o => o.Token).ToList()
            }
        };

        ObservationSnapshot canonical = ObservationCanonicalizer.Normalize(snapshot);
        bool[] mask = ActionSpace.BuildActionMask(canonical);

        // Enforce authoritative target-level validity (e.g. untargetable/escaped edge cases).
        if (!canActInCombat && screenKind == ScreenKind.Combat)
        {
            mask[ActionSpace.EndTurnOrConfirm] = false;
        }
        if (screenKind == ScreenKind.CardSelect && confirmActionAsync == null)
        {
            mask[ActionSpace.EndTurnOrConfirm] = false;
        }

        int totalEnemyHp = 0;
        foreach (Creature enemy in enemies)
        {
            totalEnemyHp += Math.Max(0, enemy.CurrentHp);
        }

        bool anyLegal = false;
        for (int i = 0; i < mask.Length; i++)
        {
            if (mask[i])
            {
                anyLegal = true;
                break;
            }
        }

        int deckSize = 0;
        int upgradedCardCount = 0;
        foreach (CardModel deckCard in localPlayer.Deck.Cards)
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
        foreach (PotionModel? pot in localPlayer.PotionSlots)
        {
            if (pot != null)
            {
                potionCount++;
            }
        }

        bool hasUnclaimedFreeReward = screenKind == ScreenKind.Reward && options.Any(o =>
            o.Token.Enabled == 1 && o.Token.OptionKind is OptionKind.GoldReward or OptionKind.RelicReward);

        return new ProjectedDecisionState
        {
            Snapshot = canonical,
            AuthoritativeActionMask = mask,
            LocalPlayer = localPlayer,
            HandCards = handCards,
            PotionSlots = potionModels,
            Enemies = enemies,
            Allies = allies,
            Options = options,
            ConfirmActionAsync = confirmActionAsync,
            IsDecisionReady = !isRunOver && (isDecisionReady || canActInCombat) && anyLegal,
            IsRunOver = isRunOver,
            Outcome = outcome,
            LocalPlayerHp = localPlayer.Creature.CurrentHp,
            LocalPlayerMaxHp = localPlayer.Creature.MaxHp,
            LocalPlayerGold = localPlayer.Gold,
            TotalFloor = runState.TotalFloor,
            AliveEnemies = enemies.Count,
            TotalEnemyHp = totalEnemyHp,
            DeckSize = deckSize,
            UpgradedCardCount = upgradedCardCount,
            RelicCount = localPlayer.Relics.Count,
            PotionCount = potionCount,
            HasUnclaimedFreeReward = hasUnclaimedFreeReward
        };
    }

    public static Player? ResolveLocalPlayer(RunState runState)
    {
        if (LocalContext.NetId.HasValue)
        {
            Player? me = runState.GetPlayer(LocalContext.NetId.Value);
            if (me != null)
            {
                return me;
            }
        }
        return runState.Players.FirstOrDefault();
    }

    private ScreenKind DetectAndProjectScreen(
        RunState runState,
        Player localPlayer,
        CombatState? combatState,
        PlayerCombatState? pcs,
        Dictionary<MapCoord, int> coordToCanonicalIndex,
        List<OptionBinding> options,
        ref ushort contextId,
        ref byte selectMin,
        ref byte selectMax,
        ref byte selectedCount,
        ref Func<Task>? confirmActionAsync,
        out bool isDecisionReady,
        out bool isRunOver,
        out RunOutcome outcome)
    {
        isDecisionReady = false;
        isRunOver = false;
        outcome = RunOutcome.None;

        IOverlayScreen? topOverlay = NOverlayStack.Instance?.Peek();

        // 1. Game over check.
        if (topOverlay is NGameOverScreen || runState.IsGameOver)
        {
            isRunOver = true;
            outcome = localPlayer.Creature.IsAlive ? RunOutcome.Victory : RunOutcome.Defeat;
            return ScreenKind.GameOver;
        }

        // 2. Overlay stack screens (highest interactive priority, except when MapScreen is already open over NRewardsScreen).
        NMapScreen? mapScreen = NMapScreen.Instance;
        bool mapScreenReady = mapScreen != null
            && GodotObject.IsInstanceValid(mapScreen)
            && mapScreen.IsOpen
            && mapScreen.IsVisibleInTree()
            && mapScreen.IsTravelEnabled;

        if (topOverlay != null)
        {
            if (topOverlay is NRewardsScreen rewardsScreen && !mapScreenReady)
            {
                contextId = _vocab.GetId("SCREEN_CONTEXT.REWARD");
                ProjectRewardsScreen(rewardsScreen, localPlayer, options);
                isDecisionReady = options.Any(o => o.Token.Enabled == 1);
                return ScreenKind.Reward;
            }

            if (topOverlay is NCardRewardSelectionScreen cardRewardScreen)
            {
                contextId = _vocab.GetId("SCREEN_CONTEXT.REWARD");
                ProjectCardRewardScreen(cardRewardScreen, options);
                isDecisionReady = options.Any(o => o.Token.Enabled == 1);
                return ScreenKind.Reward;
            }

            if (topOverlay is NChooseARelicSelection relicSelectScreen)
            {
                contextId = _vocab.GetId("SCREEN_CONTEXT.REWARD");
                ProjectRelicSelectionScreen(relicSelectScreen, options);
                isDecisionReady = options.Any(o => o.Token.Enabled == 1);
                return ScreenKind.Reward;
            }

            if (topOverlay is NCrystalSphereScreen crystalScreen && !mapScreenReady)
            {
                contextId = _vocab.GetId("EVENT.CRYSTAL_SPHERE");
                ProjectCrystalSphereScreen(crystalScreen, options);
                isDecisionReady = options.Any(o => o.Token.Enabled == 1);
                return ScreenKind.Event;
            }

            if (topOverlay is ICardSelectionScreen)
            {
                contextId = ResolveCardSelectOverlayContext(topOverlay);
                // NChooseACardSelectionScreen ignores card clicks for 350ms wall-clock after opening.
                if (topOverlay is NChooseACardSelectionScreen chooseScreen && ChooseACardOpenedTicksField != null)
                {
                    ulong openedTicks = (ulong)(ChooseACardOpenedTicksField.GetValue(chooseScreen) ?? 0UL);
                    if (openedTicks > 0 && Time.GetTicksMsec() - openedTicks <= 360UL)
                    {
                        isDecisionReady = false;
                        return ScreenKind.CardSelect;
                    }
                }
                ProjectCardSelectOverlay(
                    (Node)topOverlay,
                    options,
                    ref selectMin,
                    ref selectMax,
                    ref selectedCount,
                    ref confirmActionAsync);
                isDecisionReady = options.Any(o => o.Token.Enabled == 1) || confirmActionAsync != null;
                return ScreenKind.CardSelect;
            }
        }

        // 3. In-combat hand card selection (e.g. Armaments, True Grit, Burning Pact).
        NPlayerHand? handNode = NPlayerHand.Instance;
        if (handNode != null && GodotObject.IsInstanceValid(handNode) && handNode.IsInCardSelection)
        {
            contextId = handNode.CurrentMode == NPlayerHand.Mode.UpgradeSelect
                ? _vocab.GetId("CARD_SELECT_CONTEXT.TO_UPGRADE")
                : _vocab.GetId("CARD_SELECT_CONTEXT.FROM_HAND");
            ProjectHandSelection(handNode, options, ref selectMin, ref selectMax, ref selectedCount, ref confirmActionAsync);
            isDecisionReady = options.Any(o => o.Token.Enabled == 1) || confirmActionAsync != null;
            return ScreenKind.CardSelect;
        }

        // 4. Open and travelable map screen.
        if (mapScreenReady && mapScreen != null)
        {
            contextId = _vocab.GetId("SCREEN_CONTEXT.MAP");
            ProjectMapScreen(mapScreen, runState, localPlayer, coordToCanonicalIndex, options);
            isDecisionReady = options.Any(o => o.Token.Enabled == 1);
            return ScreenKind.Map;
        }

        // 5. Active combat.
        if (CombatManager.Instance.IsInProgress && combatState != null && pcs != null)
        {
            contextId = combatState.Encounter != null
                ? VocabId(combatState.Encounter.Id)
                : _vocab.GetId("SCREEN_CONTEXT.COMBAT");
            isDecisionReady = pcs.Phase == PlayerTurnPhase.Play
                && localPlayer.Creature.IsAlive
                && !RunManager.Instance.ActionExecutor.IsRunning
                && RunManager.Instance.ActionQueueSet.IsEmpty;
            return ScreenKind.Combat;
        }

        // 6. Active non-combat room.
        AbstractRoom? room = runState.CurrentRoom;
        if (room is MerchantRoom)
        {
            contextId = _vocab.GetId("SCREEN_CONTEXT.SHOP");
            ProjectMerchantRoom(localPlayer, options);
            isDecisionReady = options.Any(o => o.Token.Enabled == 1);
            return ScreenKind.Shop;
        }

        if (room is RestSiteRoom)
        {
            contextId = _vocab.GetId("SCREEN_CONTEXT.REST_SITE");
            ProjectRestSiteRoom(options);
            isDecisionReady = options.Any(o => o.Token.Enabled == 1);
            return ScreenKind.RestSite;
        }

        if (room is EventRoom eventRoom)
        {
            contextId = eventRoom.LocalMutableEvent != null
                ? VocabId(eventRoom.LocalMutableEvent.Id)
                : (ushort)0;
            ProjectEventRoom(localPlayer, options);
            isDecisionReady = options.Any(o => o.Token.Enabled == 1);
            return ScreenKind.Event;
        }

        if (room is TreasureRoom)
        {
            contextId = _vocab.GetId("SCREEN_CONTEXT.TREASURE");
            ProjectTreasureRoom(options);
            isDecisionReady = options.Any(o => o.Token.Enabled == 1);
            return ScreenKind.Reward;
        }

        return ScreenKind.Map;
    }



    private static bool IsCardPlayableWithAnyTarget(
        CardModel card,
        Player localPlayer,
        List<Creature> enemies,
        List<Creature> allies)
    {
        if (!card.CanPlay(out _, out _))
        {
            return false;
        }

        return card.TargetType switch
        {
            TargetType.AnyEnemy => enemies.Any(e => card.IsValidTarget(e)),
            TargetType.AnyAlly => allies.Any(a => card.IsValidTarget(a)),
            TargetType.AnyPlayer => card.IsValidTarget(localPlayer.Creature) || allies.Any(a => card.IsValidTarget(a)),
            TargetType.Osty => localPlayer.Osty != null && card.IsValidTarget(localPlayer.Osty),
            _ => card.IsValidTarget(null) || card.IsValidTarget(localPlayer.Creature)
        };
    }

    private static bool IsPotionUsableWithAnyTarget(
        PotionModel potion,
        Player localPlayer,
        bool inCombat,
        List<Creature> enemies,
        List<Creature> allies)
    {
        if (potion.Usage == PotionUsage.None || potion.Usage == PotionUsage.Automatic)
        {
            return false;
        }
        if (potion.Usage == PotionUsage.CombatOnly && !inCombat)
        {
            return false;
        }
        if (potion.IsQueued)
        {
            return false;
        }

        return potion.TargetType switch
        {
            TargetType.AnyEnemy => inCombat && enemies.Any(e => potion.IsValidTarget(e)),
            TargetType.AnyAlly => allies.Any(a => potion.IsValidTarget(a)),
            TargetType.AnyPlayer => potion.IsValidTarget(localPlayer.Creature) || allies.Any(a => potion.IsValidTarget(a)),
            TargetType.Osty => localPlayer.Osty != null && potion.IsValidTarget(localPlayer.Osty),
            _ => potion.IsValidTarget(null) || potion.IsValidTarget(localPlayer.Creature)
        };
    }


    private PlayerState ProjectPlayer(Player player, PlayerCombatState? pcs, List<PotionToken> potionTokens)
        => SharedGameProjection.ProjectPlayer(_vocab, player, pcs, potionTokens);

    private CombatView ProjectCombat(CombatState? combatState, PlayerCombatState? pcs, List<CardToken> handTokens, List<Creature> allies, List<Creature> enemies)
        => SharedGameProjection.ProjectCombat(_vocab, combatState, pcs, handTokens, allies, enemies);

    private CardToken ProjectCard(CardModel card, bool playable)
        => SharedGameProjection.ProjectCard(_vocab, card, playable);

    private static uint ComputeEventOptionFlags(MegaCrit.Sts2.Core.Events.EventOption option, Player localPlayer)
        => SharedGameProjection.ComputeEventOptionFlags(option, localPlayer);

    private (MapState Map, Dictionary<MapCoord, int> CoordToCanonicalIndex) ProjectMap(RunState runState)
        => SharedGameProjection.ProjectMap(runState);

    public static CardTargetKind MapTargetType(TargetType targetType)
        => SharedGameProjection.MapTargetType(targetType);

    private ushort VocabId(ModelId id) => SharedGameProjection.VocabId(_vocab, id);
}
