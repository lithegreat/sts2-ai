using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Models.Encounters;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Settings;
using MegaCrit.Sts2.Core.Unlocks;

namespace Sts2Rl.Bridge;

/// <summary>
/// Phase 2A feasibility harness: starts a real Ironclad A10 run, enters a real
/// combat encounter, and drives real queued game actions from the main thread.
/// </summary>
internal static class CombatHarness
{
    private static volatile bool _nonInteractive;
    private static bool _hooked;
    private static uint _stepsExecuted;

    public static void EnsureHook()
    {
        if (_hooked)
        {
            return;
        }
        _hooked = true;
        NonInteractiveMode.AutoSlayerCheck = () => _nonInteractive;
    }

    public static void SetOptions(bool nonInteractive, int prefFastMode)
    {
        EnsureHook();
        _nonInteractive = nonInteractive;
        SaveManager.Instance.PrefsSave.FastMode = prefFastMode switch
        {
            1 => FastModeType.Fast,
            2 => FastModeType.Instant,
            _ => FastModeType.Normal,
        };
    }

    public static async Task<byte[]> StartCombatAsync(string seed)
    {
        EnsureHook();
        if (NGame.Instance == null)
        {
            throw new InvalidOperationException("NGame.Instance is null");
        }
        if (CombatManager.Instance.IsInProgress)
        {
            throw new InvalidOperationException("combat is already in progress");
        }

        var player = Player.CreateForNewRun<Ironclad>(new UnlockState(SaveManager.Instance.Progress), 1UL);
        await NGame.Instance.StartNewSingleplayerRun(
            player,
            shouldSave: false,
            ActModel.GetDefaultList(),
            Array.Empty<ModifierModel>(),
            seed,
            GameMode.Standard,
            isCustomGame: false,
            ascensionLevel: 10);
        await RunManager.Instance.EnterRoomDebug(
            RoomType.Monster,
            MapPointType.Monster,
            ModelDb.Encounter<CultistsNormal>().ToMutable(),
            showTransition: false);
        await WaitUntilAsync(
            () => CombatManager.Instance.IsInProgress && player.PlayerCombatState != null
                && (player.PlayerCombatState.Phase == PlayerTurnPhase.Play || !CombatManager.Instance.IsInProgress),
            45.0,
            "combat set up and player play phase");

        // Benchmark sustain: real PowerCmd applications keep both sides alive so
        // that the action stream does not end the combat after a few turns.
        if (CombatManager.Instance.IsInProgress)
        {
            var ctx = new ThrowingPlayerChoiceContext();
            Creature playerCreature = player.Creature;
            await PowerCmd.Apply<PlatingPower>(ctx, playerCreature, 999m, playerCreature, null);
            await PowerCmd.Apply<RegenPower>(ctx, playerCreature, 999m, playerCreature, null);
            CombatState? combatState = CombatManager.Instance.DebugOnlyGetState();
            if (combatState != null)
            {
                foreach (Creature enemy in combatState.Enemies)
                {
                    if (!enemy.IsAlive)
                    {
                        continue;
                    }
                    await PowerCmd.Apply<PlatingPower>(ctx, enemy, 999m, enemy, null);
                    await PowerCmd.Apply<RegenPower>(ctx, enemy, 999m, enemy, null);
                }
            }
            await WaitForQueueDrainAsync(15.0);
        }
        return OkStatus(2);
    }

    public static async Task<byte[]> StepActionAsync(byte kind)
    {
        EnsureHook();
        if (!CombatManager.Instance.IsInProgress)
        {
            return OkStatus(2);
        }
        Player? player = RunManager.Instance.DebugOnlyGetState()?.Players.FirstOrDefault();
        if (player?.PlayerCombatState == null)
        {
            throw new InvalidOperationException("no player combat state");
        }

        if (player.PlayerCombatState.Phase != PlayerTurnPhase.Play)
        {
            await WaitUntilAsync(
                () => !CombatManager.Instance.IsInProgress
                    || (player.PlayerCombatState != null && player.PlayerCombatState.Phase == PlayerTurnPhase.Play),
                45.0,
                "player play phase");
        }
        if (!CombatManager.Instance.IsInProgress)
        {
            return OkStatus(2);
        }

        bool tryPlay = kind == 0 || kind == 1;
        bool tryEnd = kind == 0 || kind == 2;
        if (tryPlay)
        {
            CardModel? chosen = PickPlayableCard(player, out Creature? target);
            if (chosen != null)
            {
                var action = new PlayCardAction(chosen, target);
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(action);
                await WaitForActionFinishedAsync(action, 20.0);
                _stepsExecuted++;
                return OkStatus(0);
            }
            if (kind == 1)
            {
                throw new InvalidOperationException("no playable card in hand");
            }
        }
        if (tryEnd)
        {
            int turnBefore = player.PlayerCombatState.TurnNumber;
            var action = new EndPlayerTurnAction(player, turnBefore);
            RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(action);
            await WaitForActionFinishedAsync(action, 20.0);
            await WaitUntilAsync(
                () => !CombatManager.Instance.IsInProgress
                    || (player.PlayerCombatState != null
                        && player.PlayerCombatState.Phase == PlayerTurnPhase.Play
                        && player.PlayerCombatState.TurnNumber > turnBefore),
                60.0,
                "next player play phase");
            await WaitForQueueDrainAsync(20.0);
            _stepsExecuted++;
            return OkStatus(1);
        }
        return OkStatus(2);
    }

    public static byte[] OkStatus(byte executedKind)
    {
        RunState? state = RunManager.Instance.DebugOnlyGetState();
        Player? player = state?.Players.FirstOrDefault();
        CombatManager cm = CombatManager.Instance;
        bool inProgress = cm.IsInProgress;
        PlayerCombatState? pcs = player?.PlayerCombatState;
        int turn = pcs?.TurnNumber ?? 0;
        byte phase = (byte)(pcs?.Phase ?? PlayerTurnPhase.None);
        int energy = pcs?.Energy ?? 0;
        int hand = pcs?.Hand.Cards.Count ?? 0;
        int draw = pcs?.DrawPile.Cards.Count ?? 0;
        int discard = pcs?.DiscardPile.Cards.Count ?? 0;
        int hp = player?.Creature.CurrentHp ?? 0;
        int maxHp = player?.Creature.MaxHp ?? 0;
        int block = player?.Creature.Block ?? 0;
        CombatState? combatState = cm.DebugOnlyGetState();
        int aliveEnemies = 0;
        int totalEnemyHp = 0;
        if (combatState != null)
        {
            foreach (Creature enemy in combatState.Enemies)
            {
                if (enemy.IsAlive)
                {
                    aliveEnemies++;
                    totalEnemyHp += enemy.CurrentHp;
                }
            }
        }
        byte flags = 0;
        if (inProgress)
        {
            flags |= 1;
        }
        if (pcs?.Phase == PlayerTurnPhase.Play)
        {
            flags |= 2;
        }
        if (_nonInteractive)
        {
            flags |= 4;
        }

        using var ms = new MemoryStream(38);
        using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            bw.Write((byte)0);
            bw.Write(executedKind);
            bw.Write(flags);
            bw.Write((ushort)Math.Clamp(turn, 0, ushort.MaxValue));
            bw.Write(phase);
            bw.Write(energy);
            bw.Write((ushort)Math.Clamp(hand, 0, ushort.MaxValue));
            bw.Write((ushort)Math.Clamp(draw, 0, ushort.MaxValue));
            bw.Write((ushort)Math.Clamp(discard, 0, ushort.MaxValue));
            bw.Write(hp);
            bw.Write(maxHp);
            bw.Write(block);
            bw.Write((ushort)Math.Clamp(aliveEnemies, 0, ushort.MaxValue));
            bw.Write(totalEnemyHp);
            bw.Write(_stepsExecuted);
        }
        return ms.ToArray();
    }

    private static CardModel? PickPlayableCard(Player player, out Creature? target)
    {
        target = null;
        PlayerCombatState? pcs = player.PlayerCombatState;
        CombatState? combatState = CombatManager.Instance.DebugOnlyGetState();
        if (pcs == null || combatState == null)
        {
            return null;
        }
        foreach (CardModel card in pcs.Hand.Cards)
        {
            if (!card.CanPlay(out _, out _))
            {
                continue;
            }
            Creature? candidate = ChooseTarget(card, player, combatState);
            if (!card.IsValidTarget(candidate))
            {
                continue;
            }
            target = candidate;
            return card;
        }
        return null;
    }

    private static Creature? ChooseTarget(CardModel card, Player player, CombatState combatState)
    {
        switch (card.TargetType)
        {
            case TargetType.AnyEnemy:
                return combatState.Enemies.FirstOrDefault(c => c.IsAlive);
            case TargetType.AnyAlly:
                return combatState.PlayerCreatures.FirstOrDefault(c => c.IsAlive && c != player.Creature);
            case TargetType.AnyPlayer:
                return player.Creature;
            default:
                return null;
        }
    }

    private static async Task WaitForActionFinishedAsync(GameAction action, double timeoutSec)
    {
        await WaitUntilAsync(
            () => action.State == GameActionState.Finished || action.State == GameActionState.Canceled,
            timeoutSec,
            $"action finished (state={action.State})");
        await WaitForQueueDrainAsync(timeoutSec);
    }

    private static async Task WaitForQueueDrainAsync(double timeoutSec)
    {
        SceneTree tree = (SceneTree)Engine.GetMainLoop();
        var sw = Stopwatch.StartNew();
        while (RunManager.Instance.ActionExecutor.IsRunning || !RunManager.Instance.ActionQueueSet.IsEmpty)
        {
            if (sw.Elapsed.TotalSeconds > timeoutSec)
            {
                throw new TimeoutException($"action queue did not drain within {timeoutSec:F1}s");
            }
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }
    }

    private static async Task WaitUntilAsync(Func<bool> condition, double timeoutSec, string what)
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
                throw new TimeoutException($"timed out waiting for {what} after {sw.Elapsed.TotalSeconds:F2}s");
            }
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }
    }
}
