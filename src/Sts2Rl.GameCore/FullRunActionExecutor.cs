using System;
using System.Diagnostics;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Runs;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.GameCore;

/// <summary>
/// Authoritative full-run action executor for both singleplayer and multiplayer co-op.
/// All combat and potion actions are routed through ActionQueueSynchronizer so they
/// synchronize cleanly across multiplayer peers.
/// </summary>
public static class FullRunActionExecutor
{
    /// <summary>
    /// Advances non-decision dialogue UI (such as Ancient Event intro dialogue) so the
    /// agent does not waste decision steps clicking flavor text.
    /// </summary>
    public static bool TryAdvanceNonDecisionUi()
    {
        Node? root = (Engine.GetMainLoop() as SceneTree)?.Root;
        Node? eventRoom = root?.GetNodeOrNull("/root/Game/RootSceneContainer/Run/RoomContainer/EventRoom");
        if (eventRoom == null || !GodotObject.IsInstanceValid(eventRoom))
        {
            return false;
        }

        NAncientEventLayout? ancientLayout = UiTreeHelper.FindFirst<NAncientEventLayout>(eventRoom);
        if (ancientLayout == null || !GodotObject.IsInstanceValid(ancientLayout))
        {
            return false;
        }

        bool hasEnabledOption = false;
        foreach (NEventOptionButton btn in UiTreeHelper.FindAll<NEventOptionButton>(ancientLayout))
        {
            if (btn.IsVisibleInTree() && btn.IsEnabled && !btn.Option.IsLocked)
            {
                hasEnabledOption = true;
                break;
            }
        }
        if (hasEnabledOption)
        {
            return false;
        }

        NButton? dialogueHitbox = ancientLayout.GetNodeOrNull<NButton>("%DialogueHitbox");
        if (dialogueHitbox != null && dialogueHitbox.Visible && dialogueHitbox.IsEnabled)
        {
            dialogueHitbox.EmitSignal(NClickableControl.SignalName.Released, dialogueHitbox);
            return true;
        }

        return false;
    }
    public static async Task ExecuteActionAsync(
        ProjectedDecisionState state,
        int actionId,
        double timeoutSec = 30.0)
    {
        ArgumentNullException.ThrowIfNull(state);
        if (actionId < 0 || actionId >= ActionSpace.ActionCount)
        {
            throw new ArgumentOutOfRangeException(nameof(actionId), actionId, "Action ID out of range.");
        }
        if (!state.AuthoritativeActionMask[actionId])
        {
            throw new InvalidOperationException(
                $"Action {actionId} is illegal in current screen {state.Snapshot.Summary.ScreenKind}.");
        }

        // 0: EndTurn (Combat) or Confirm (CardSelect).
        if (actionId == ActionSpace.EndTurnOrConfirm)
        {
            if (state.Snapshot.Summary.ScreenKind == ScreenKind.Combat)
            {
                PlayerCombatState pcs = state.LocalPlayer.PlayerCombatState
                    ?? throw new InvalidOperationException("No PlayerCombatState for EndPlayerTurnAction.");
                int turnBefore = pcs.TurnNumber;
                var endTurn = new EndPlayerTurnAction(state.LocalPlayer, turnBefore);
                await EnqueueAndWaitAsync(endTurn, state.LocalPlayer.NetId, timeoutSec);
                await WaitForNextDecisionOrTurnAsync(state.LocalPlayer, turnBefore, timeoutSec);
                return;
            }

            if (state.ConfirmActionAsync != null)
            {
                await state.ConfirmActionAsync();
                await NextProcessFramesAsync(1);
                await WaitForQueueDrainAsync(timeoutSec);
                return;
            }

            throw new InvalidOperationException("Confirm action has no bound UI callback.");
        }

        // 1..210: PlayCard(handSlot, targetSlot).
        if (actionId >= ActionSpace.PlayCardStart &&
            actionId < ActionSpace.PlayCardStart + ActionSpace.PlayCardSpan)
        {
            int offset = actionId - ActionSpace.PlayCardStart;
            int handSlot = offset / ActionSpace.TargetSlots;
            int targetSlot = offset % ActionSpace.TargetSlots;
            CardModel card = state.HandCards[handSlot];
            Creature? target = ResolveTargetCreature(card.TargetType, targetSlot, state);
            var playAction = new PlayCardAction(card, target);
            await EnqueueAndWaitAsync(playAction, state.LocalPlayer.NetId, timeoutSec);
            return;
        }

        // 211..462: UsePotion(potionSlot, targetSlot).
        if (actionId >= ActionSpace.UsePotionStart &&
            actionId < ActionSpace.UsePotionStart + ActionSpace.UsePotionSpan)
        {
            int offset = actionId - ActionSpace.UsePotionStart;
            int potionSlot = offset / ActionSpace.TargetSlots;
            int targetSlot = offset % ActionSpace.TargetSlots;
            PotionModel potion = state.PotionSlots[potionSlot]
                ?? throw new InvalidOperationException($"Potion slot {potionSlot} is empty.");
            Creature? target = ResolveTargetCreature(potion.TargetType, targetSlot, state);
            var useAction = new UsePotionAction(potion, target, CombatManager.Instance.IsInProgress);
            await EnqueueAndWaitAsync(useAction, state.LocalPlayer.NetId, timeoutSec);
            return;
        }

        // 463..474: DiscardPotion(potionSlot).
        if (actionId >= ActionSpace.DiscardPotionStart &&
            actionId < ActionSpace.DiscardPotionStart + ActionSpace.DiscardPotionSpan)
        {
            int potionSlot = actionId - ActionSpace.DiscardPotionStart;
            var discardAction = new DiscardPotionGameAction(
                state.LocalPlayer, (uint)potionSlot, CombatManager.Instance.IsInProgress);
            await EnqueueAndWaitAsync(discardAction, state.LocalPlayer.NetId, timeoutSec);
            return;
        }

        // 475..538: SelectOption(optionSlot).
        if (actionId >= ActionSpace.SelectOptionStart &&
            actionId < ActionSpace.SelectOptionStart + ActionSpace.SelectOptionSpan)
        {
            int optionSlot = actionId - ActionSpace.SelectOptionStart;
            OptionBinding binding = state.Options[optionSlot];
            if (binding.ExecuteAsync == null)
            {
                throw new InvalidOperationException($"Option slot {optionSlot} ({binding.Label}) is not executable.");
            }
            await binding.ExecuteAsync();
            await NextProcessFramesAsync(1);
            await WaitForQueueDrainAsync(timeoutSec);
            return;
        }

        throw new InvalidOperationException($"Unhandled action ID {actionId}.");
    }

    private static Creature? ResolveTargetCreature(
        TargetType targetType,
        int targetSlot,
        ProjectedDecisionState state)
    {
        if (targetSlot >= ActionSpace.AllyTargetStart)
        {
            int allyIdx = targetSlot - ActionSpace.AllyTargetStart;
            if (allyIdx >= state.Allies.Count)
            {
                throw new InvalidOperationException($"Ally target slot {allyIdx} out of bounds.");
            }
            return state.Allies[allyIdx];
        }

        if (targetSlot >= ActionSpace.EnemyTargetStart)
        {
            int enemyIdx = targetSlot - ActionSpace.EnemyTargetStart;
            if (enemyIdx >= state.Enemies.Count)
            {
                throw new InvalidOperationException($"Enemy target slot {enemyIdx} out of bounds.");
            }
            return state.Enemies[enemyIdx];
        }

        // targetSlot == 0: no explicit enemy/ally target.
        return targetType switch
        {
            TargetType.AnyPlayer => state.LocalPlayer.Creature,
            TargetType.Osty => state.LocalPlayer.Osty,
            _ => null
        };
    }

    private static bool IsWaitingForPlayerChoice()
    {
        NPlayerHand? hand = NPlayerHand.Instance;
        if (hand != null && GodotObject.IsInstanceValid(hand) && hand.IsInCardSelection)
        {
            return true;
        }
        IOverlayScreen? top = NOverlayStack.Instance?.Peek();
        return top is ICardSelectionScreen
            or NCardRewardSelectionScreen
            or NChooseARelicSelection;
    }

    public static async Task EnqueueAndWaitAsync(GameAction action, ulong localOwnerId, double timeoutSec)
    {
        if (RunManager.Instance.NetService.Type != NetGameType.Client)
        {
            RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(action);
            await WaitForActionFinishedAsync(action, timeoutSec);
            return;
        }

        // On multiplayer clients, RequestEnqueue sends a network request to the Host and
        // the Host broadcasts back a fresh deserialized action instance to ActionExecutor;
        // the local `action` object's State stays None, so observe ActionExecutor instead.
        Type expectedType = action.GetType();
        var executor = RunManager.Instance.ActionExecutor;
        bool observedFinished = false;
        void OnAfterExecuted(GameAction executed)
        {
            if (executed.OwnerId == localOwnerId && executed.GetType() == expectedType)
            {
                observedFinished = true;
            }
        }

        executor.AfterActionExecuted += OnAfterExecuted;
        try
        {
            RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(action);
            await WaitUntilAsync(
                () => observedFinished
                    || IsWaitingForPlayerChoice()
                    || (executor.CurrentlyRunningAction is { } running
                        && running.OwnerId == localOwnerId
                        && running.State == GameActionState.GatheringPlayerChoice)
                    || !CombatManager.Instance.IsInProgress
                    || (RunManager.Instance.DebugOnlyGetState()?.IsGameOver ?? false),
                timeoutSec,
                $"client action {expectedType.Name} synchronized");
        }
        finally
        {
            executor.AfterActionExecuted -= OnAfterExecuted;
        }

        if (!IsWaitingForPlayerChoice())
        {
            await WaitForQueueDrainAsync(timeoutSec);
        }
    }

    public static async Task WaitForActionFinishedAsync(GameAction action, double timeoutSec)
    {
        await WaitUntilAsync(
            () => action.State is GameActionState.Finished
                or GameActionState.Canceled
                or GameActionState.GatheringPlayerChoice
                || IsWaitingForPlayerChoice(),
            timeoutSec,
            $"action {action.GetType().Name} finished (state={action.State})");
        if (action.State != GameActionState.GatheringPlayerChoice && !IsWaitingForPlayerChoice())
        {
            await WaitForQueueDrainAsync(timeoutSec);
        }
    }

    public static async Task WaitForQueueDrainAsync(double timeoutSec)
    {
        SceneTree tree = (SceneTree)Engine.GetMainLoop();
        var sw = Stopwatch.StartNew();
        while (RunManager.Instance.ActionExecutor.IsRunning || !RunManager.Instance.ActionQueueSet.IsEmpty)
        {
            if (IsWaitingForPlayerChoice())
            {
                return;
            }
            if (sw.Elapsed.TotalSeconds > timeoutSec)
            {
                throw new TimeoutException($"Action queue did not drain within {timeoutSec:F1}s.");
            }
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }
    }

    private static async Task WaitForNextDecisionOrTurnAsync(
        Player localPlayer,
        int turnBefore,
        double timeoutSec)
    {
        // In singleplayer, wait for next player Play phase, combat end, or mid-turn player choice.
        // In multiplayer, also return promptly if combat ends or game is over;
        // teammates may still be finishing their turn before round advances.
        await WaitUntilAsync(
            () => !CombatManager.Instance.IsInProgress
                || !localPlayer.Creature.IsAlive
                || IsWaitingForPlayerChoice()
                || (localPlayer.PlayerCombatState != null
                    && localPlayer.PlayerCombatState.Phase == PlayerTurnPhase.Play
                    && localPlayer.PlayerCombatState.TurnNumber > turnBefore),
            timeoutSec,
            "next player play phase or combat end");
        if (!IsWaitingForPlayerChoice())
        {
            await WaitForQueueDrainAsync(timeoutSec);
        }
    }

    public static async Task NextProcessFramesAsync(int count)
    {
        SceneTree tree = (SceneTree)Engine.GetMainLoop();
        for (int i = 0; i < count; i++)
        {
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }
    }

    public static async Task WaitUntilAsync(Func<bool> condition, double timeoutSec, string what)
    {
        if (condition())
        {
            return;
        }
        SceneTree tree = (SceneTree)Engine.GetMainLoop();
        var sw = Stopwatch.StartNew();
        while (!condition())
        {
            if (sw.Elapsed.TotalSeconds > timeoutSec)
            {
                throw new TimeoutException($"Timed out waiting for {what} after {sw.Elapsed.TotalSeconds:F2}s.");
            }
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }
    }
}
