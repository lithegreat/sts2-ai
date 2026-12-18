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

namespace Sts2Rl.GameCore;

/// <summary>
/// Strict POMDP fair-play projector: reads only UI-visible local-player state from
/// RunState, CombatState, and active Godot screens/overlays. Supports singleplayer
/// and multiplayer co-op seamlessly via LocalContext.
/// </summary>
public sealed class FairPlayProjector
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

    private void ProjectRewardsScreen(NRewardsScreen screen, Player localPlayer, List<OptionBinding> options)
    {
        bool hasPotionSlot = localPlayer.HasOpenPotionSlots;
        List<Control>? skippedButtons = RewardsSkippedButtonsField?.GetValue(screen) as List<Control>;
        foreach (NRewardButton button in UiTreeHelper.FindAll<NRewardButton>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!button.IsVisibleInTree())
            {
                continue;
            }

            Reward? reward = button.Reward;
            OptionKind kind = OptionKind.Proceed;
            ushort entityId = 0;
            int amount = 0;
            // Once the agent opens a CardReward and explicitly skips it, disable reopening that same
            // skipped button so stochastic exploration never bounces CardReward <-> Skip into a stall.
            bool alreadySkipped = skippedButtons != null && skippedButtons.Contains(button);
            bool enabled = button.IsEnabled && !alreadySkipped;
            string label = reward?.GetType().Name ?? "Reward";

            if (reward is CardReward)
            {
                kind = OptionKind.CardReward;
                label = "CardReward";
            }
            else if (reward is RelicReward relicReward)
            {
                kind = OptionKind.RelicReward;
                entityId = relicReward.Relic != null ? VocabId(relicReward.Relic.Id) : (ushort)0;
                label = LocalizedTextHelper.FormatRelic(relicReward.Relic, "RelicReward");
            }
            else if (reward is PotionReward potionReward)
            {
                kind = OptionKind.PotionReward;
                entityId = potionReward.Potion != null ? VocabId(potionReward.Potion.Id) : (ushort)0;
                enabled = enabled && hasPotionSlot;
                label = LocalizedTextHelper.FormatPotion(potionReward.Potion, "PotionReward");
            }
            else if (reward is GoldReward goldReward)
            {
                kind = OptionKind.GoldReward;
                amount = goldReward.Amount;
                label = $"Gold({amount})";
            }

            NRewardButton captured = button;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = kind,
                    EntityId = entityId,
                    Enabled = enabled ? (byte)1 : (byte)0,
                    Amount = amount
                },
                Label = label,
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        NProceedButton? proceed = UiTreeHelper.FindFirst<NProceedButton>(screen);
        if (proceed != null && options.Count < ObservationLimits.MaxChoices && proceed.IsVisibleInTree())
        {
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = proceed.IsEnabled ? (byte)1 : (byte)0
                },
                Label = "Proceed",
                UiAnchor = proceed,
                ExecuteAsync = () =>
                {
                    proceed.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectCardRewardScreen(NCardRewardSelectionScreen screen, List<OptionBinding> options)
    {
        foreach (NCardHolder holder in UiTreeHelper.FindAll<NCardHolder>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!holder.IsVisibleInTree() || holder.CardModel == null)
            {
                continue;
            }

            CardModel card = holder.CardModel;
            NCardHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.CardReward,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = 1,
                    EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                },
                Label = LocalizedTextHelper.FormatCard(card, card.Id.Entry),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.EmitSignal(NCardHolder.SignalName.Pressed, captured);
                    return Task.CompletedTask;
                }
            });
        }

        foreach (NClickableControl alt in UiTreeHelper.FindAll<NClickableControl>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!alt.IsVisibleInTree() || !alt.IsEnabled)
            {
                continue;
            }
            string typeName = alt.GetType().Name;
            if (!typeName.Contains("Skip", StringComparison.OrdinalIgnoreCase) &&
                !typeName.Contains("Alternative", StringComparison.OrdinalIgnoreCase) &&
                !typeName.Contains("Back", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            NClickableControl captured = alt;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Skip,
                    Enabled = 1
                },
                Label = typeName,
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectCrystalSphereScreen(NCrystalSphereScreen screen, List<OptionBinding> options)
    {
        NProceedButton? proceed = screen.GetNodeOrNull<NProceedButton>("%ProceedButton")
            ?? UiTreeHelper.FindFirst<NProceedButton>(screen);
        if (proceed != null && proceed.IsVisibleInTree() && proceed.IsEnabled)
        {
            NProceedButton capturedProceed = proceed;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = 1
                },
                Label = "CrystalSphereProceed",
                UiAnchor = capturedProceed,
                ExecuteAsync = () =>
                {
                    capturedProceed.ForceClick();
                    return Task.CompletedTask;
                }
            });
            return;
        }

        // Do not expose hidden cells once DivinationCount reaches 0 while finishing animation runs.
        if (CrystalSphereEntityField?.GetValue(screen) is CrystalSphereMinigame minigame && minigame.DivinationCount <= 0)
        {
            return;
        }

        int idx = 0;
        foreach (NCrystalSphereCell cell in UiTreeHelper.FindAll<NCrystalSphereCell>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!cell.IsVisibleInTree() || !cell.IsEnabled || !cell.Entity.IsHidden)
            {
                continue;
            }
            NCrystalSphereCell captured = cell;
            int cellIdx = idx++;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.EventOption,
                    EntityId = _vocab.GetId("EVENT.CRYSTAL_SPHERE"),
                    Enabled = 1,
                    Amount = cellIdx
                },
                Label = $"CrystalCell[{cellIdx}]",
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectRelicSelectionScreen(NChooseARelicSelection screen, List<OptionBinding> options)
    {
        var seenControls = new HashSet<NClickableControl>();

        foreach (NRelicBasicHolder holder in UiTreeHelper.FindAll<NRelicBasicHolder>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!holder.IsVisibleInTree() || !holder.IsEnabled)
            {
                continue;
            }

            seenControls.Add(holder);
            RelicModel? relic = holder.Relic?.Model;
            ushort entityId = relic != null ? VocabId(relic.Id) : (ushort)0;
            NRelicBasicHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.RelicReward,
                    EntityId = entityId,
                    Enabled = 1
                },
                Label = LocalizedTextHelper.FormatRelic(relic, captured.Name.ToString()),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        foreach (NChoiceSelectionSkipButton skipBtn in UiTreeHelper.FindAll<NChoiceSelectionSkipButton>(screen))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!skipBtn.IsVisibleInTree() || !skipBtn.IsEnabled || !seenControls.Add(skipBtn))
            {
                continue;
            }

            NChoiceSelectionSkipButton capturedSkip = skipBtn;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Skip,
                    Enabled = 1
                },
                Label = "SkipRelic",
                UiAnchor = capturedSkip,
                ExecuteAsync = () =>
                {
                    capturedSkip.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        // Defensive fallback if a future or custom relic selection screen uses other clickable controls.
        if (options.Count == 0)
        {
            foreach (NClickableControl button in UiTreeHelper.FindAll<NClickableControl>(screen))
            {
                if (options.Count >= ObservationLimits.MaxChoices)
                {
                    break;
                }
                if (!button.IsVisibleInTree() || !button.IsEnabled || !seenControls.Add(button))
                {
                    continue;
                }

                string name = button.Name.ToString();
                bool isSkip = name.Contains("Skip", StringComparison.OrdinalIgnoreCase)
                    || button.GetType().Name.Contains("Skip", StringComparison.OrdinalIgnoreCase);
                NClickableControl captured = button;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = isSkip ? OptionKind.Skip : OptionKind.RelicReward,
                        Enabled = 1
                    },
                    Label = isSkip ? "SkipRelic" : name,
                    UiAnchor = captured,
                    ExecuteAsync = () =>
                    {
                        captured.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }
    }

    private ushort ResolveCardSelectOverlayContext(IOverlayScreen overlay)
    {
        return overlay switch
        {
            NDeckUpgradeSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.TO_UPGRADE"),
            NDeckTransformSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.TO_TRANSFORM"),
            NDeckEnchantSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.TO_ENCHANT"),
            NDeckCardSelectScreen => _vocab.GetId("CARD_SELECT_CONTEXT.FROM_DECK"),
            _ => _vocab.GetId("CARD_SELECT_CONTEXT.GENERIC")
        };
    }

    private void ProjectCardSelectOverlay(
        Node screen,
        List<OptionBinding> options,
        ref byte selectMin,
        ref byte selectMax,
        ref byte selectedCount,
        ref Func<Task>? confirmActionAsync)
    {
        // Detect any visible preview container across upgrade / transform / enchant / deck-select overlays.
        Control? visiblePreview = null;
        foreach (string previewPath in new[]
        {
            "%PreviewContainer",
            "%UpgradeSinglePreviewContainer",
            "%UpgradeMultiPreviewContainer",
            "%EnchantSinglePreviewContainer",
            "%EnchantMultiPreviewContainer",
        })
        {
            Control? candidate = screen.GetNodeOrNull<Control>(previewPath);
            if (candidate != null && GodotObject.IsInstanceValid(candidate) && candidate.Visible)
            {
                visiblePreview = candidate;
                break;
            }
        }

        NConfirmButton? activeConfirm = null;
        if (visiblePreview != null)
        {
            NConfirmButton? previewConfirm =
                visiblePreview.GetNodeOrNull<NConfirmButton>("%PreviewConfirm")
                ?? visiblePreview.GetNodeOrNull<NConfirmButton>("Confirm")
                ?? UiTreeHelper.FindAll<NConfirmButton>(visiblePreview)
                    .FirstOrDefault(b => b.IsVisibleInTree() && b.IsEnabled);
            if (previewConfirm != null && previewConfirm.IsEnabled)
            {
                activeConfirm = previewConfirm;
            }
        }
        else
        {
            NConfirmButton? mainConfirm =
                screen.GetNodeOrNull<NConfirmButton>("%Confirm")
                ?? screen.GetNodeOrNull<NConfirmButton>("Confirm")
                ?? UiTreeHelper.FindAll<NConfirmButton>(screen)
                    .FirstOrDefault(b => b.IsVisibleInTree() && b.IsEnabled);
            if (mainConfirm != null && mainConfirm.IsEnabled)
            {
                activeConfirm = mainConfirm;
            }
        }

        HashSet<CardModel>? selectedCards = null;
        int prefsMinSelect = 0;
        int prefsMaxSelect = 0;
        if (screen is NCardGridSelectionScreen)
        {
            Type screenType = screen.GetType();
            FieldInfo? selField = SelectedCardsFields.GetOrAdd(
                screenType,
                t => t.GetField("_selectedCards", NonPublicInstance));
            if (selField?.GetValue(screen) is HashSet<CardModel> set)
            {
                selectedCards = set;
            }
            FieldInfo? prefsField = PrefsFields.GetOrAdd(
                screenType,
                t => t.GetField("_prefs", NonPublicInstance));
            if (prefsField?.GetValue(screen) is CardSelectorPrefs prefs)
            {
                prefsMinSelect = prefs.MinSelect;
                prefsMaxSelect = prefs.MaxSelect;
            }
        }

        selectedCount = (byte)Math.Clamp(selectedCards?.Count ?? 0, 0, byte.MaxValue);
        selectMax = (byte)Math.Clamp(prefsMaxSelect, 0, byte.MaxValue);

        // Keep SelectMin / SelectedCount strictly aligned with ActionSpace.BuildActionMask:
        // mask[0] (Confirm) is enabled iff SelectedCount >= SelectMin.
        if (activeConfirm != null)
        {
            selectMin = (byte)Math.Clamp(Math.Min(prefsMinSelect, selectedCount), 0, byte.MaxValue);
            NConfirmButton capturedConfirm = activeConfirm;
            confirmActionAsync = () =>
            {
                capturedConfirm.ForceClick();
                return Task.CompletedTask;
            };
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Confirm,
                    Enabled = 1
                },
                Label = "Confirm",
                UiAnchor = capturedConfirm,
                ExecuteAsync = confirmActionAsync
            });
        }
        else
        {
            selectMin = (byte)Math.Clamp(Math.Max(selectedCount + 1, prefsMinSelect), 1, byte.MaxValue);
        }

        // If preview container is open, user must confirm (do not click grid cards behind preview).
        if (visiblePreview != null)
        {
            selectMax = 0;
            return;
        }

        // Bundle selection screen exposes NCardBundle hitboxes instead of individual grid holders.
        if (screen is NChooseABundleSelectionScreen)
        {
            foreach (NCardBundle bundle in UiTreeHelper.FindAll<NCardBundle>(screen))
            {
                if (options.Count >= ObservationLimits.MaxChoices)
                {
                    break;
                }
                if (!bundle.IsVisibleInTree() || bundle.Hitbox == null)
                {
                    continue;
                }

                NCardBundle capturedBundle = bundle;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.CardSelectChoice,
                        Enabled = 1
                    },
                    Label = "CardBundle",
                    UiAnchor = capturedBundle.Hitbox,
                    ExecuteAsync = () =>
                    {
                        capturedBundle.Hitbox.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
            return;
        }

        bool selectionCapReached = activeConfirm != null && prefsMaxSelect > 0 && selectedCount >= prefsMaxSelect;
        NCardGrid? grid = UiTreeHelper.FindFirst<NCardGrid>(screen);
        if (screen is NCardGridSelectionScreen gridScreen && grid != null && grid.SortedCards.Count > 0)
        {
            IReadOnlyList<CardModel> sortedCards = grid.SortedCards;
            for (int cardIndex = 0; cardIndex < sortedCards.Count; cardIndex++)
            {
                if (options.Count >= ObservationLimits.MaxChoices)
                {
                    break;
                }

                CardModel card = sortedCards[cardIndex];
                if (card == null)
                {
                    continue;
                }

                // Disable cards already in _selectedCards so the agent cannot toggle-loop A<->B
                // on multi-card grid selections (e.g. NSimpleCardSelectScreen / NDeckCardSelectScreen).
                bool alreadySelected = selectedCards != null && selectedCards.Contains(card);
                bool cardEnabled = !alreadySelected && !selectionCapReached;
                NGridCardHolder? visibleHolder = grid.GetCardHolder(card);
                Control? uiAnchor = visibleHolder != null
                    && GodotObject.IsInstanceValid(visibleHolder)
                    && visibleHolder.IsVisibleInTree()
                    ? visibleHolder
                    : null;

                CardModel capturedCard = card;
                int capturedIndex = cardIndex;
                NCardGrid capturedGrid = grid;
                NCardGridSelectionScreen capturedScreen = gridScreen;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.CardSelectChoice,
                        EntityId = VocabId(card.Id),
                        UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                        Enabled = cardEnabled ? (byte)1 : (byte)0,
                        EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                    },
                    Label = LocalizedTextHelper.FormatCard(card, card.Id.Entry),
                    UiAnchor = uiAnchor,
                    ExecuteAsync = () => SelectCardFromGridAsync(capturedScreen, capturedGrid, capturedCard, capturedIndex)
                });
            }
        }
        else
        {
            List<NCardHolder> holders = UiTreeHelper.FindAll<NCardHolder>(screen);
            foreach (NCardHolder holder in holders)
            {
                if (options.Count >= ObservationLimits.MaxChoices)
                {
                    break;
                }
                if (!holder.IsVisibleInTree() || holder.CardModel == null)
                {
                    continue;
                }

                CardModel card = holder.CardModel;
                bool alreadySelected = selectedCards != null && selectedCards.Contains(card);
                bool cardEnabled = !alreadySelected && !selectionCapReached;
                NCardHolder captured = holder;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.CardSelectChoice,
                        EntityId = VocabId(card.Id),
                        UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                        Enabled = cardEnabled ? (byte)1 : (byte)0,
                        EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                    },
                    Label = LocalizedTextHelper.FormatCard(card, card.Id.Entry),
                    UiAnchor = captured,
                    ExecuteAsync = () =>
                    {
                        captured.EmitSignal(NCardHolder.SignalName.Pressed, captured);
                        return Task.CompletedTask;
                    }
                });
            }
        }

        // Expose optional SkipButton on NChooseACardSelectionScreen when skippable.
        if (screen is NChooseACardSelectionScreen && options.Count < ObservationLimits.MaxChoices)
        {
            NClickableControl? skipBtn = screen.GetNodeOrNull<NClickableControl>("SkipButton");
            if (skipBtn != null && skipBtn.IsVisibleInTree() && skipBtn.IsEnabled)
            {
                NClickableControl capturedSkip = skipBtn;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.Skip,
                        Enabled = 1
                    },
                    Label = "SkipCardSelect",
                    UiAnchor = capturedSkip,
                    ExecuteAsync = () =>
                    {
                        capturedSkip.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }
    }

    private void ProjectHandSelection(
        NPlayerHand hand,
        List<OptionBinding> options,
        ref byte selectMin,
        ref byte selectMax,
        ref byte selectedCount,
        ref Func<Task>? confirmActionAsync)
    {
        int currentSelected = 0;
        if (HandSelectedCardsField?.GetValue(hand) is List<CardModel> handSelected)
        {
            currentSelected = handSelected.Count;
        }
        int prefsMinSelect = 0;
        int prefsMaxSelect = 0;
        if (HandPrefsField?.GetValue(hand) is CardSelectorPrefs handPrefs)
        {
            prefsMinSelect = handPrefs.MinSelect;
            prefsMaxSelect = handPrefs.MaxSelect;
        }

        selectedCount = (byte)Math.Clamp(currentSelected, 0, byte.MaxValue);
        selectMax = (byte)Math.Clamp(prefsMaxSelect, 0, byte.MaxValue);

        NConfirmButton? confirm = UiTreeHelper.FindAll<NConfirmButton>(hand)
            .FirstOrDefault(b => b.IsVisibleInTree() && b.IsEnabled);

        // When MaxSelect cards are already selected and Confirm is enabled (e.g. Armaments, True Grit),
        // clicking another hand card swaps the selected card back into hand causing an A<->B loop;
        // disable further card clicks so the agent confirms cleanly.
        bool selectionCapReached = confirm != null && prefsMaxSelect > 0 && currentSelected >= prefsMaxSelect;

        foreach (NHandCardHolder holder in hand.ActiveHolders)
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            if (holder.CardModel == null)
            {
                continue;
            }

            CardModel card = holder.CardModel;
            NHandCardHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.CardSelectChoice,
                    EntityId = VocabId(card.Id),
                    UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
                    Enabled = selectionCapReached ? (byte)0 : (byte)1,
                    EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0
                },
                Label = LocalizedTextHelper.FormatCard(card, card.Id.Entry),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.EmitSignal(NCardHolder.SignalName.Pressed, captured);
                    return Task.CompletedTask;
                }
            });
        }

        if (confirm != null)
        {
            selectMin = (byte)Math.Clamp(Math.Min(prefsMinSelect, selectedCount), 0, byte.MaxValue);
            NConfirmButton capturedConfirm = confirm;
            confirmActionAsync = () =>
            {
                capturedConfirm.ForceClick();
                return Task.CompletedTask;
            };
            if (options.Count < ObservationLimits.MaxChoices)
            {
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.Confirm,
                        Enabled = 1
                    },
                    Label = "ConfirmHandSelect",
                    UiAnchor = capturedConfirm,
                    ExecuteAsync = confirmActionAsync
                });
            }
        }
        else
        {
            selectMin = (byte)Math.Clamp(Math.Max(selectedCount + 1, prefsMinSelect), 1, byte.MaxValue);
        }
    }

    private void ProjectMapScreen(
        NMapScreen mapScreen,
        RunState runState,
        Player localPlayer,
        Dictionary<MapCoord, int> coordToCanonicalIndex,
        List<OptionBinding> options)
    {
        if (!mapScreen.IsTravelEnabled)
        {
            return;
        }

        List<NMapPoint> allPoints = UiTreeHelper.FindAll<NMapPoint>(mapScreen);
        var enabledPoints = allPoints
            .Where(mp => mp.IsVisibleInTree() && (mp.State == MapPointState.Travelable || mp.IsEnabled))
            .OrderBy(mp => mp.Point.coord.row)
            .ThenBy(mp => mp.Point.coord.col)
            .ToList();

        foreach (NMapPoint mapPoint in enabledPoints)
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!coordToCanonicalIndex.TryGetValue(mapPoint.Point.coord, out int canonicalIdx))
            {
                continue;
            }

            NMapPoint captured = mapPoint;
            NMapScreen capturedScreen = mapScreen;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.MapChoice,
                    EntityId = 0,
                    Enabled = 1,
                    Amount = canonicalIdx
                },
                Label = $"Map({captured.Point.coord.col},{captured.Point.coord.row}:{captured.Point.PointType})",
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    // Routes through VoteForMapCoordAction for both singleplayer & multiplayer co-op.
                    capturedScreen.OnMapPointSelectedLocally(captured);
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectMerchantRoom(Player localPlayer, List<OptionBinding> options)
    {
        NMerchantRoom? room = NMerchantRoom.Instance;
        if (room == null || !GodotObject.IsInstanceValid(room))
        {
            return;
        }

        if (!room.Inventory.IsOpen)
        {
            room.OpenInventory();
        }

        bool hasPotionSlot = localPlayer.HasOpenPotionSlots;
        foreach (NMerchantSlot slot in room.Inventory.GetAllSlots())
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            MerchantEntry entry = slot.Entry;
            if (!entry.IsStocked)
            {
                continue;
            }

            OptionKind kind;
            ushort entityId = 0;
            byte upgradeLevel = 0;
            ushort enchantmentId = 0;
            string label = entry.GetType().Name;
            bool extraAllowed = true;

            if (entry is MerchantCardEntry cardEntry && cardEntry.CreationResult != null)
            {
                CardModel card = cardEntry.CreationResult.Card;
                kind = OptionKind.ShopCard;
                entityId = VocabId(card.Id);
                upgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue);
                enchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0;
                label = $"Buy {LocalizedTextHelper.FormatCard(card, card.Id.Entry)} ({entry.Cost}g)";
            }
            else if (entry is MerchantRelicEntry relicEntry && relicEntry.Model != null)
            {
                kind = OptionKind.ShopRelic;
                entityId = VocabId(relicEntry.Model.Id);
                label = $"Buy {LocalizedTextHelper.FormatRelic(relicEntry.Model, relicEntry.Model.Id.Entry)} ({entry.Cost}g)";
            }
            else if (entry is MerchantPotionEntry potionEntry && potionEntry.Model != null)
            {
                kind = OptionKind.ShopPotion;
                entityId = VocabId(potionEntry.Model.Id);
                label = $"Buy {LocalizedTextHelper.FormatPotion(potionEntry.Model, potionEntry.Model.Id.Entry)} ({entry.Cost}g)";
                extraAllowed = hasPotionSlot;
            }
            else if (entry is MerchantCardRemovalEntry)
            {
                kind = OptionKind.ShopCardRemoval;
                label = $"Remove Card ({entry.Cost}g)";
            }
            else
            {
                continue;
            }

            bool enabled = extraAllowed && entry.EnoughGold && entry.Id.HasValue;
            MerchantEntry capturedEntry = entry;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = kind,
                    EntityId = entityId,
                    UpgradeLevel = upgradeLevel,
                    Price = entry.Cost,
                    Enabled = enabled ? (byte)1 : (byte)0,
                    EnchantmentId = enchantmentId
                },
                Label = label,
                UiAnchor = slot,
                ExecuteAsync = async () =>
                {
                    // Synchronized purchase works identically in singleplayer and multiplayer co-op.
                    // Note: MerchantCardRemovalEntry (and relics like Astrolabe/Pandora-like effects)
                    // may open an overlay card-selection screen and await its completion, so do not
                    // deadlock waiting for purchaseTask once an overlay screen appears on NOverlayStack.
                    IOverlayScreen? overlayBefore = NOverlayStack.Instance?.Peek();
                    Task<bool> purchaseTask = RunManager.Instance.MerchantSynchronizer.PurchaseLocalEntry(capturedEntry);
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    while (!purchaseTask.IsCompleted && sw.Elapsed.TotalSeconds < 10.0)
                    {
                        IOverlayScreen? overlayNow = NOverlayStack.Instance?.Peek();
                        if (overlayNow != null && !ReferenceEquals(overlayNow, overlayBefore))
                        {
                            break;
                        }
                        await FullRunActionExecutor.NextProcessFramesAsync(1);
                    }
                    if (purchaseTask.IsCompleted)
                    {
                        await purchaseTask;
                    }
                }
            });
        }

        // Leave shop option.
        NMerchantRoom capturedRoom = room;
        options.Add(new OptionBinding
        {
            Token = new OptionToken
            {
                OptionKind = OptionKind.Leave,
                Enabled = 1
            },
            Label = "LeaveShop",
            UiAnchor = capturedRoom.ProceedButton,
            ExecuteAsync = async () =>
            {
                NBackButton? back = UiTreeHelper.FindFirst<NBackButton>(capturedRoom);
                if (back != null && back.IsVisibleInTree() && back.IsEnabled)
                {
                    back.ForceClick();
                    await FullRunActionExecutor.NextProcessFramesAsync(2);
                }
                if (capturedRoom.ProceedButton != null && capturedRoom.ProceedButton.IsEnabled)
                {
                    capturedRoom.ProceedButton.ForceClick();
                }
            }
        });
    }

    private void ProjectRestSiteRoom(List<OptionBinding> options)
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        NRestSiteRoom? room = root?.GetNodeOrNull<NRestSiteRoom>("/root/Game/RootSceneContainer/Run/RoomContainer/RestSiteRoom");
        if (room == null || !GodotObject.IsInstanceValid(room))
        {
            return;
        }

        // Once ProceedButton is visible & enabled, the rest-site action is already complete;
        // expose only Proceed so stale/animating rest buttons cannot be clicked twice.
        NProceedButton? proceed = room.ProceedButton;
        if (proceed != null && proceed.IsVisibleInTree() && proceed.IsEnabled)
        {
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = 1
                },
                Label = "ProceedRestSite",
                UiAnchor = proceed,
                ExecuteAsync = () =>
                {
                    proceed.ForceClick();
                    return Task.CompletedTask;
                }
            });
            return;
        }

        foreach (NRestSiteButton button in UiTreeHelper.FindAll<NRestSiteButton>(room))
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            if (!button.IsVisibleInTree())
            {
                continue;
            }

            string slug = StringHelper.Slugify(button.Option.GetType().Name);
            NRestSiteButton captured = button;
            bool enabled = captured.IsEnabled && captured.Option.IsEnabled;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.RestOption,
                    EntityId = _vocab.GetId($"REST_SITE_OPTION.{slug}"),
                    Enabled = enabled ? (byte)1 : (byte)0
                },
                Label = LocalizedTextHelper.FormatRestOption(captured.Option, captured.Option.GetType().Name),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private void ProjectEventRoom(Player localPlayer, List<OptionBinding> options)
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        Node? eventRoom = root?.GetNodeOrNull("/root/Game/RootSceneContainer/Run/RoomContainer/EventRoom");
        if (eventRoom == null || !GodotObject.IsInstanceValid(eventRoom))
        {
            return;
        }

        foreach (NEventOptionButton button in UiTreeHelper.FindAll<NEventOptionButton>(eventRoom))
        {
            if (options.Count >= ObservationLimits.MaxChoices)
            {
                break;
            }
            if (!button.IsVisibleInTree())
            {
                continue;
            }

            bool enabled = button.IsEnabled && !button.Option.IsLocked;
            OptionKind kind = button.Option.IsProceed ? OptionKind.Proceed : OptionKind.EventOption;
            ushort eventId = button.Event != null ? VocabId(button.Event.Id) : (ushort)0;
            ushort optionRelicId = button.Option.Relic != null ? VocabId(button.Option.Relic.Id) : (ushort)0;
            uint optionFlags = ComputeEventOptionFlags(button.Option, localPlayer);
            NEventOptionButton captured = button;

            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = kind,
                    EntityId = eventId,
                    Enabled = enabled ? (byte)1 : (byte)0,
                    Amount = options.Count,
                    EnchantmentId = optionRelicId,
                    OptionFlags = optionFlags
                },
                Label = LocalizedTextHelper.FormatEventOption(button.Option, $"EventOption[{options.Count}]"),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        // Custom events such as FakeMerchant expose NProceedButton instead of NEventOptionButton.
        if (options.Count == 0)
        {
            NProceedButton? proceed = UiTreeHelper.FindFirst<NProceedButton>(eventRoom);
            if (proceed != null && proceed.IsVisibleInTree() && proceed.IsEnabled)
            {
                NProceedButton capturedProceed = proceed;
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.Proceed,
                        Enabled = 1
                    },
                    Label = "EventProceed",
                    UiAnchor = capturedProceed,
                    ExecuteAsync = () =>
                    {
                        capturedProceed.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }
    }

    private void ProjectTreasureRoom(List<OptionBinding> options)
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        NTreasureRoom? room = root?.GetNodeOrNull<NTreasureRoom>("/root/Game/RootSceneContainer/Run/RoomContainer/TreasureRoom");
        if (room == null || !GodotObject.IsInstanceValid(room))
        {
            return;
        }

        var relicHolders = UiTreeHelper.FindAll<NTreasureRoomRelicHolder>(room)
            .Where(h => h.IsVisibleInTree() && h.IsEnabled)
            .ToList();

        foreach (NTreasureRoomRelicHolder holder in relicHolders)
        {
            if (options.Count >= ObservationLimits.MaxChoices - 1)
            {
                break;
            }
            RelicModel? relic = holder.Relic?.Model;
            ushort entityId = relic != null ? VocabId(relic.Id) : (ushort)0;
            NTreasureRoomRelicHolder captured = holder;
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.RelicReward,
                    EntityId = entityId,
                    Enabled = 1
                },
                Label = LocalizedTextHelper.FormatRelic(relic, "TreasureRelic"),
                UiAnchor = captured,
                ExecuteAsync = () =>
                {
                    captured.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }

        if (relicHolders.Count == 0)
        {
            NClickableControl? chest = room.GetNodeOrNull<NClickableControl>("Chest");
            if (chest != null && chest.IsVisibleInTree() && chest.IsEnabled)
            {
                options.Add(new OptionBinding
                {
                    Token = new OptionToken
                    {
                        OptionKind = OptionKind.Proceed,
                        Enabled = 1
                    },
                    Label = "OpenChest",
                    UiAnchor = chest,
                    ExecuteAsync = () =>
                    {
                        chest.ForceClick();
                        return Task.CompletedTask;
                    }
                });
            }
        }

        if (room.ProceedButton != null && room.ProceedButton.IsVisibleInTree() && room.ProceedButton.IsEnabled)
        {
            options.Add(new OptionBinding
            {
                Token = new OptionToken
                {
                    OptionKind = OptionKind.Proceed,
                    Enabled = 1
                },
                Label = "ProceedTreasure",
                UiAnchor = room.ProceedButton,
                ExecuteAsync = () =>
                {
                    room.ProceedButton.ForceClick();
                    return Task.CompletedTask;
                }
            });
        }
    }

    private PlayerState ProjectPlayer(
        Player player,
        PlayerCombatState? pcs,
        List<PotionToken> potionTokens)
    {
        var powers = new List<PowerToken>();
        foreach (PowerModel power in player.Creature.Powers)
        {
            if (power.IsVisible && powers.Count < ObservationLimits.MaxPowers)
            {
                powers.Add(new PowerToken
                {
                    PowerId = VocabId(power.Id),
                    Amount = power.Amount,
                    DisplayAmount = power.DisplayAmount
                });
            }
        }

        var relics = new List<RelicToken>();
        foreach (RelicModel relic in player.Relics)
        {
            if (relics.Count >= ObservationLimits.MaxRelics)
            {
                break;
            }
            relics.Add(new RelicToken
            {
                RelicId = VocabId(relic.Id),
                StackCount = relic.StackCount,
                Counter = relic.ShowCounter ? relic.DisplayAmount : 0,
                UsedUp = relic.IsUsedUp ? (byte)1 : (byte)0
            });
        }

        var orbs = new List<OrbToken>();
        byte orbSlots = 0;
        byte arrowSlots = 0;
        byte availableArrows = 0;
        if (pcs != null)
        {
            orbSlots = (byte)Math.Clamp(pcs.OrbQueue.Capacity, 0, byte.MaxValue);
            foreach (OrbModel orb in pcs.OrbQueue.Orbs)
            {
                if (orbs.Count >= ObservationLimits.MaxOrbs)
                {
                    break;
                }
                orbs.Add(new OrbToken
                {
                    OrbId = VocabId(orb.Id),
                    PassiveValue = (int)orb.PassiveVal,
                    EvokeValue = (int)orb.EvokeVal
                });
            }

            arrowSlots = (byte)Math.Clamp(pcs.Arrows.Count, 0, byte.MaxValue);
            availableArrows = (byte)Math.Clamp(pcs.AvailableArrowCount, 0, byte.MaxValue);
        }

        var masterDeck = new List<CardToken>();
        foreach (CardModel card in player.Deck.Cards)
        {
            if (masterDeck.Count >= ObservationLimits.MaxPileCards)
            {
                break;
            }
            masterDeck.Add(ProjectCard(card, playable: false));
        }

        return new PlayerState
        {
            CharacterId = VocabId(player.Character.Id),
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
            Powers = powers,
            Relics = relics,
            Orbs = orbs,
            MasterDeck = masterDeck
        };
    }

    private CombatView ProjectCombat(
        CombatState? combatState,
        PlayerCombatState? pcs,
        List<CardToken> handTokens,
        List<Creature> allies,
        List<Creature> enemies)
    {
        if (combatState == null || pcs == null)
        {
            return new CombatView();
        }

        // Draw pile: strict unordered multiset only (never read or encode order).
        var drawCounts = new Dictionary<(ushort CardId, byte UpgradeLevel), int>();
        foreach (CardModel card in pcs.DrawPile.Cards)
        {
            var key = (VocabId(card.Id), (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue));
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

        var discard = pcs.DiscardPile.Cards
            .Take(ObservationLimits.MaxPileCards)
            .Select(c => ProjectCard(c, playable: false))
            .ToList();

        var exhaust = pcs.ExhaustPile.Cards
            .Take(ObservationLimits.MaxPileCards)
            .Select(c => ProjectCard(c, playable: false))
            .ToList();

        var allyTokens = new List<AllyToken>(allies.Count);
        foreach (Creature ally in allies)
        {
            ushort id = ally.IsPlayer && ally.Player != null
                ? VocabId(ally.Player.Character.Id)
                : (ally.Monster != null ? VocabId(ally.Monster.Id) : VocabTable.UnknownId);
            allyTokens.Add(new AllyToken
            {
                MonsterId = id,
                IsPlayer = ally.IsPlayer ? (byte)1 : (byte)0,
                Hp = ally.CurrentHp,
                MaxHp = ally.MaxHp,
                Block = ally.Block,
                Powers = ProjectPowers(ally)
            });
        }

        var enemyTokens = new List<EnemyToken>(enemies.Count);
        foreach (Creature enemy in enemies)
        {
            enemyTokens.Add(new EnemyToken
            {
                MonsterId = enemy.Monster != null ? VocabId(enemy.Monster.Id) : VocabTable.UnknownId,
                Hp = enemy.CurrentHp,
                MaxHp = enemy.MaxHp,
                Block = enemy.Block,
                Powers = ProjectPowers(enemy),
                VisibleIntent = ProjectVisibleIntent(enemy, combatState)
            });
        }

        return new CombatView
        {
            TurnNumber = pcs.TurnNumber,
            RoundNumber = combatState.RoundNumber,
            Hand = handTokens,
            DrawPile = drawPile,
            DiscardPile = discard,
            ExhaustPile = exhaust,
            Allies = allyTokens,
            Enemies = enemyTokens
        };
    }

    private List<PowerToken> ProjectPowers(Creature creature)
    {
        var powers = new List<PowerToken>();
        foreach (PowerModel power in creature.Powers)
        {
            if (power.IsVisible && powers.Count < ObservationLimits.MaxPowers)
            {
                powers.Add(new PowerToken
                {
                    PowerId = VocabId(power.Id),
                    Amount = power.Amount,
                    DisplayAmount = power.DisplayAmount
                });
            }
        }
        return powers;
    }

    private static VisibleIntentKind MapIntentType(IntentType intentType) => intentType switch
    {
        IntentType.Attack => VisibleIntentKind.Attack,
        IntentType.Defend => VisibleIntentKind.Defend,
        IntentType.Buff => VisibleIntentKind.Buff,
        IntentType.Debuff => VisibleIntentKind.Debuff,
        IntentType.CardDebuff => VisibleIntentKind.Debuff,
        IntentType.Escape => VisibleIntentKind.Escape,
        IntentType.Heal => VisibleIntentKind.Heal,
        IntentType.Summon => VisibleIntentKind.Summon,
        IntentType.Sleep => VisibleIntentKind.Sleep,
        IntentType.Stun => VisibleIntentKind.Stun,
        IntentType.StatusCard => VisibleIntentKind.StatusCard,
        IntentType.DeathBlow => VisibleIntentKind.DeathBlow,
        _ => VisibleIntentKind.Unknown
    };

    private static VisibleIntent ProjectVisibleIntent(Creature enemy, CombatState combatState)
    {
        MonsterModel? monster = enemy.Monster;
        IReadOnlyList<AbstractIntent>? intents = monster?.NextMove?.Intents;
        if (intents == null || intents.Count == 0)
        {
            return new VisibleIntent { Kind = VisibleIntentKind.Unknown };
        }

        // Prioritize attack/deathblow intent when a move has multiple intent icons (e.g. attack + block).
        AbstractIntent primary = intents.FirstOrDefault(i =>
            i.IntentType is IntentType.Attack or IntentType.DeathBlow) ?? intents[0];

        if (primary is HiddenIntent || primary.IntentType is IntentType.Hidden or IntentType.Unknown)
        {
            return new VisibleIntent { Kind = VisibleIntentKind.Unknown };
        }

        VisibleIntentKind kind = MapIntentType(primary.IntentType);
        ushort intentFlags = 0;
        foreach (AbstractIntent intent in intents)
        {
            if (intent is HiddenIntent || intent.IntentType is IntentType.Hidden or IntentType.Unknown)
            {
                return new VisibleIntent { Kind = VisibleIntentKind.Unknown };
            }
            VisibleIntentKind mapped = MapIntentType(intent.IntentType);
            if (mapped != VisibleIntentKind.Unknown)
            {
                intentFlags |= (ushort)(1 << (int)mapped);
            }
        }

        int damage = 0;
        byte hits = 0;
        if (primary is AttackIntent attackIntent)
        {
            damage = attackIntent.GetSingleDamage(combatState.Allies, enemy);
            hits = (byte)Math.Clamp(Math.Max(1, attackIntent.Repeats), 1, byte.MaxValue);
        }

        int block = intents.Any(i => i.IntentType == IntentType.Defend) ? 1 : 0;

        return new VisibleIntent
        {
            Kind = kind,
            Damage = damage,
            Hits = hits,
            Block = block,
            IntentFlags = intentFlags
        };
    }

    private static uint ComputeEventOptionFlags(MegaCrit.Sts2.Core.Events.EventOption option, Player localPlayer)
    {
        uint flags = 0;
        try
        {
            if (option.WillKillPlayer != null && option.WillKillPlayer(localPlayer))
            {
                flags |= 1u << 0;
            }
        }
        catch
        {
            // Ignore defensive callback failures on custom event options.
        }

        if (option.Relic != null)
        {
            flags |= 1u << 1;
        }

        if (option.Description?.Variables != null)
        {
            foreach (string rawVarKey in option.Description.Variables.Keys)
            {
                string key = rawVarKey.ToUpperInvariant();
                if (key.Contains("RELIC", StringComparison.Ordinal))
                {
                    flags |= 1u << 1;
                }
                if (key.Contains("HPLOSS", StringComparison.Ordinal) ||
                    key.Contains("LOSEHP", StringComparison.Ordinal) ||
                    key.Contains("DAMAGE", StringComparison.Ordinal))
                {
                    flags |= 1u << 2;
                }
                if (key.Contains("HEAL", StringComparison.Ordinal) ||
                    key.Contains("MAXHP", StringComparison.Ordinal))
                {
                    flags |= 1u << 3;
                }
                if (key.Contains("GOLDCOST", StringComparison.Ordinal) ||
                    key.Contains("GOLDLOSS", StringComparison.Ordinal) ||
                    key.Contains("COST", StringComparison.Ordinal))
                {
                    flags |= 1u << 4;
                }
                else if (key.Contains("GOLD", StringComparison.Ordinal))
                {
                    flags |= 1u << 5;
                }
                if (key.Contains("CURSE", StringComparison.Ordinal))
                {
                    flags |= 1u << 6;
                }
                if (key.Contains("CARD", StringComparison.Ordinal) ||
                    key.Contains("UPGRADE", StringComparison.Ordinal) ||
                    key.Contains("TRANSFORM", StringComparison.Ordinal) ||
                    key.Contains("REMOVE", StringComparison.Ordinal))
                {
                    flags |= 1u << 7;
                }
            }
        }

        string textKey = option.TextKey ?? string.Empty;
        if (textKey.Length > 0)
        {
            string upperKey = textKey.ToUpperInvariant();
            if (upperKey.Contains("CURSE", StringComparison.Ordinal))
            {
                flags |= 1u << 6;
            }
            if (upperKey.Contains("UPGRADE", StringComparison.Ordinal) ||
                upperKey.Contains("REMOVE", StringComparison.Ordinal) ||
                upperKey.Contains("TRANSFORM", StringComparison.Ordinal))
            {
                flags |= 1u << 7;
            }

            // Deterministic FNV-1a bucket (1..255) over the static localization key.
            uint acc = 2166136261u;
            for (int i = 0; i < textKey.Length; i++)
            {
                acc ^= textKey[i];
                acc *= 16777619u;
            }
            uint bucket = (acc % 255u) + 1u;
            flags |= (bucket & 0xFFu) << 8;
        }

        return flags;
    }

    private CardToken ProjectCard(CardModel card, bool playable)
    {
        CardCostKind costKind;
        short cost;
        if (card.EnergyCost.CostsX)
        {
            costKind = CardCostKind.X;
            cost = 0;
        }
        else if (card.Keywords.Contains(CardKeyword.Unplayable))
        {
            costKind = CardCostKind.Unplayable;
            cost = -1;
        }
        else
        {
            costKind = CardCostKind.Normal;
            cost = (short)Math.Clamp(card.EnergyCost.GetAmountToSpend(), short.MinValue, short.MaxValue);
        }

        int previewDamage = 0;
        int previewBlock = 0;
        byte previewHits = 0;
        if (card.DynamicVars.TryGetValue("Damage", out DynamicVar? dmgVar))
        {
            previewDamage = (int)dmgVar.PreviewValue;
            previewHits = 1;
        }
        if (card.DynamicVars.TryGetValue("Repeat", out DynamicVar? repVar) && previewHits > 0)
        {
            previewHits = (byte)Math.Clamp((int)repVar.PreviewValue, 1, byte.MaxValue);
        }
        if (card.DynamicVars.TryGetValue("Block", out DynamicVar? blkVar))
        {
            previewBlock = (int)blkVar.PreviewValue;
        }

        uint flags = 0;
        foreach (CardKeyword kw in card.Keywords)
        {
            int bit = (int)kw;
            if (bit >= 0 && bit < 32)
            {
                flags |= 1u << bit;
            }
        }

        return new CardToken
        {
            CardId = VocabId(card.Id),
            UpgradeLevel = (byte)Math.Clamp(card.CurrentUpgradeLevel, 0, byte.MaxValue),
            CostKind = costKind,
            Cost = cost,
            TargetKind = MapTargetType(card.TargetType),
            Playable = playable ? (byte)1 : (byte)0,
            PreviewDamage = previewDamage,
            PreviewBlock = previewBlock,
            PreviewHits = previewHits,
            Flags = flags,
            EnchantmentId = card.Enchantment != null ? VocabId(card.Enchantment.Id) : (ushort)0,
            AfflictionId = card.Affliction != null ? VocabId(card.Affliction.Id) : (ushort)0
        };
    }

    private (MapState Map, Dictionary<MapCoord, int> CoordToCanonicalIndex) ProjectMap(RunState runState)
    {
        var coordToIndex = new Dictionary<MapCoord, int>();
        ActMap? actMap = runState.Map;
        if (actMap == null)
        {
            return (new MapState(), coordToIndex);
        }

        var visitedSet = new HashSet<MapCoord>(runState.VisitedMapCoords);
        var pointList = new List<MapPoint>();
        var seenCoords = new HashSet<MapCoord>();

        if (actMap.StartingMapPoint != null && seenCoords.Add(actMap.StartingMapPoint.coord))
        {
            pointList.Add(actMap.StartingMapPoint);
        }
        foreach (MapPoint pt in actMap.GetAllMapPoints())
        {
            if (seenCoords.Add(pt.coord))
            {
                pointList.Add(pt);
            }
        }
        if (actMap.BossMapPoint != null && seenCoords.Add(actMap.BossMapPoint.coord))
        {
            pointList.Add(actMap.BossMapPoint);
        }
        if (actMap.SecondBossMapPoint != null && seenCoords.Add(actMap.SecondBossMapPoint.coord))
        {
            pointList.Add(actMap.SecondBossMapPoint);
        }

        // Canonical sort directly here so MapChoice options get exact canonical indices.
        pointList.Sort((a, b) =>
        {
            int c = a.coord.row.CompareTo(b.coord.row);
            if (c != 0) return c;
            c = a.coord.col.CompareTo(b.coord.col);
            if (c != 0) return c;
            c = ((byte)MapPointKind(a.PointType)).CompareTo((byte)MapPointKind(b.PointType));
            if (c != 0) return c;
            return (visitedSet.Contains(a.coord) ? 1 : 0).CompareTo(visitedSet.Contains(b.coord) ? 1 : 0);
        });

        if (pointList.Count > ObservationLimits.MaxMapNodes)
        {
            pointList = pointList.Take(ObservationLimits.MaxMapNodes).ToList();
        }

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
            if (!coordToIndex.TryGetValue(pt.coord, out int fromIdx))
            {
                continue;
            }
            foreach (MapPoint child in pt.Children)
            {
                if (edges.Count >= ObservationLimits.MaxMapEdges)
                {
                    break;
                }
                if (coordToIndex.TryGetValue(child.coord, out int toIdx))
                {
                    edges.Add(new MapEdge { FromLocal = (ushort)fromIdx, ToLocal = (ushort)toIdx });
                }
            }
        }

        ushort currentNode = ObservationLimits.NoMapNode;
        if (runState.CurrentMapCoord.HasValue &&
            coordToIndex.TryGetValue(runState.CurrentMapCoord.Value, out int curIdx))
        {
            currentNode = (ushort)curIdx;
        }

        return (new MapState
        {
            Nodes = nodes,
            Edges = edges,
            CurrentNode = currentNode
        }, coordToIndex);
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

    public static CardTargetKind MapTargetType(TargetType targetType) => targetType switch
    {
        TargetType.None => CardTargetKind.None,
        TargetType.Self => CardTargetKind.Self,
        TargetType.AnyEnemy => CardTargetKind.Enemy,
        TargetType.AllEnemies => CardTargetKind.AllEnemies,
        TargetType.RandomEnemy => CardTargetKind.AllEnemies,
        TargetType.AnyPlayer => CardTargetKind.AnyPlayer,
        TargetType.AnyAlly => CardTargetKind.Ally,
        TargetType.AllAllies => CardTargetKind.AllAllies,
        _ => CardTargetKind.Other
    };

    private static MapNodeKind MapPointKind(MapPointType pointType) => pointType switch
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

    private static async Task SelectCardFromGridAsync(
        NCardGridSelectionScreen gridScreen,
        NCardGrid grid,
        CardModel card,
        int cardIndex)
    {
        if (!GodotObject.IsInstanceValid(gridScreen) || !GodotObject.IsInstanceValid(grid))
        {
            throw new InvalidOperationException("Card grid selection screen is no longer valid.");
        }

        // 1. Fast path: holder is already materialized in the visible viewport.
        NGridCardHolder? holder = grid.GetCardHolder(card);
        if (holder != null && GodotObject.IsInstanceValid(holder))
        {
            grid.EmitSignal(NCardGrid.SignalName.HolderPressed, holder);
            return;
        }

        // 2. Virtualized offscreen card: scroll grid toward the card's row and reallocate holders
        // so player-mode visuals scroll smoothly to the selected card.
        try
        {
            int columns = GridColumnsProperty?.GetValue(grid) is int c && c > 0 ? c : 5;
            Vector2 cardSize = GridCardSizeField?.GetValue(grid) is Vector2 sz && sz.Y > 1f
                ? sz
                : new Vector2(240f, 336f);
            float scrollTop = GridScrollLimitTopProperty?.GetValue(grid) is float top ? top : 0f;
            float scrollBottom = GridScrollLimitBottomProperty?.GetValue(grid) is float bot ? bot : scrollTop;

            int row = Math.Max(0, cardIndex / columns);
            float rowHeight = cardSize.Y + 40f;
            float desiredY = -(row * rowHeight);
            float minScroll = MathF.Min(scrollTop, scrollBottom);
            float maxScroll = MathF.Max(scrollTop, scrollBottom);
            float clampedY = Math.Clamp(desiredY, minScroll, maxScroll);

            grid.SetScrollPosition(clampedY);
            GridAllocateHoldersMethod?.Invoke(grid, null);
            await FullRunActionExecutor.NextProcessFramesAsync(1);
            GridAllocateHoldersMethod?.Invoke(grid, null);

            holder = grid.GetCardHolder(card);
            if (holder != null && GodotObject.IsInstanceValid(holder))
            {
                grid.EmitSignal(NCardGrid.SignalName.HolderPressed, holder);
                return;
            }
        }
        catch
        {
            // Fall through to direct OnCardClicked dispatch below.
        }

        // 3. Guaranteed offscreen fallback: invoke the exact NCardGridSelectionScreen.OnCardClicked(CardModel)
        // handler that NCardGrid.HolderPressed is wired to (all 6 subclasses operate directly on CardModel).
        if (GridScreenOnCardClickedMethod != null)
        {
            GridScreenOnCardClickedMethod.Invoke(gridScreen, new object[] { card });
            return;
        }

        throw new InvalidOperationException(
            $"Card '{card.Id.Entry}' at grid index {cardIndex} is offscreen and OnCardClicked is unavailable.");
    }

    private ushort VocabId(ModelId id) => _vocab.GetModelId(id.Category, id.Entry);
}
