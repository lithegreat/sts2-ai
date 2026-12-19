using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Characters;
using MegaCrit.Sts2.Core.Models.Encounters;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Connection;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Game.Lobby;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Settings;
using MegaCrit.Sts2.Core.Unlocks;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;
using Sts2Rl.GameCore;
using Sts2Rl.Inference;

namespace Sts2Rl.Bridge;

/// <summary>
/// Full-run and debug-combat RL harness backed by shared Sts2Rl.GameCore.
/// Supports all 6 STS2 characters, Ascension levels, full episode resets, and
/// emits binary v2 ObservationFrames + authoritative 539-bit action masks.
/// </summary>
internal static partial class FullRunHarness
{
    private const double TrainingTimeScale = 32.0;
    private const int MaxAutoForcedSteps = 8;

    private static volatile bool _nonInteractive;
    private static volatile bool _compactObsHash;
    private static volatile bool _autoSkipForced = true;
    private static bool _hooked;
    private static uint _stepsExecuted;
    private static FairPlayProjector? _projector;
    private static ProjectedDecisionState? _lastState;
    private static StartRunLobby? _activeLobby;
    private static LobbyBridgeListener? _lobbyListener;
    private static byte _hostTargetAscension;
    private static string _hostTargetSeed = string.Empty;


    public static bool IsNonInteractive => _nonInteractive;
    public static VocabTable? Vocab { get; private set; }

    public static void Initialize(VocabTable vocab)
    {
        Vocab = vocab;
        _projector = new FairPlayProjector(vocab);
        EnsureHook();
    }

    public static void EnsureHook()
    {
        if (_hooked)
        {
            return;
        }
        _hooked = true;
        NonInteractiveMode.AutoSlayerCheck = () => _nonInteractive;
    }

    public static void SetOptions(bool nonInteractive, int prefFastMode, byte optionsFlags = 0)
    {
        EnsureHook();
        _nonInteractive = nonInteractive;
        _compactObsHash = (optionsFlags & 1) != 0;
        _autoSkipForced = nonInteractive && ((optionsFlags & 2) == 0);
        TrainingSpeedPatches.SetEnabled(nonInteractive);
        SaveManager.Instance.SetFtuesEnabled(enabled: false);
        SaveManager.Instance.PrefsSave.FastMode = prefFastMode switch
        {
            1 => FastModeType.Fast,
            2 => FastModeType.Instant,
            _ => FastModeType.Normal,
        };
        if (nonInteractive)
        {
            // Accelerate Godot scene transitions, UI tweens, and timers in headless RL training.
            Engine.MaxFps = 0;
            Engine.TimeScale = TrainingTimeScale;
        }
    }


    public static async Task<byte[]> GetObservationAsync()
    {
        ProjectedDecisionState state = await WaitForDecisionStateAsync(30.0);
        _lastState = state;
        return BuildTransitionReply(state);
    }

    public static async Task<byte[]> StepActionAsync(int actionId)
    {
        ProjectedDecisionState state = _lastState ?? await WaitForDecisionStateAsync(30.0);
        if (state.IsRunOver)
        {
            return BuildTransitionReply(state);
        }

        // Re-project if cached state is stale before executing.
        bool wasLegalInCached = actionId >= 0 && actionId < state.AuthoritativeActionMask.Length
            && state.AuthoritativeActionMask[actionId];
        ProjectedDecisionState? fresh = _projector?.TryProjectCurrentState();
        if (fresh != null && (fresh.IsDecisionReady || fresh.IsRunOver))
        {
            state = fresh;
        }
        if (state.IsRunOver)
        {
            _lastState = state;
            return BuildTransitionReply(state);
        }

        // If an asynchronous UI animation transitioned the screen between observation and step,
        // return the fresh state cleanly instead of faulting the worker on a legitimately chosen action.
        if (wasLegalInCached && !state.AuthoritativeActionMask[actionId])
        {
            _lastState = state;
            return BuildTransitionReply(state);
        }

        double actionTimeout = (state.Snapshot.Summary.PlayerCount > 1) ? 90.0 : 45.0;
        bool startedInCombat = state.Snapshot.Summary.ScreenKind == ScreenKind.Combat;
        await FullRunActionExecutor.ExecuteActionAsync(state, actionId, timeoutSec: actionTimeout);
        _stepsExecuted++;

        ProjectedDecisionState nextState = await WaitForDecisionStateAsync(actionTimeout);
        if (_autoSkipForced)
        {
            nextState = await AutoAdvanceForcedChoicesAsync(nextState, startedInCombat, actionTimeout);
        }
        _lastState = nextState;
        return BuildTransitionReply(nextState);
    }

    private static bool TryGetSingleForcedAction(ProjectedDecisionState state, out int actionId)
    {
        actionId = -1;
        bool[] mask = state.AuthoritativeActionMask;

        // Strictly free GoldReward on REWARD screen is 100% dominating with zero downside/overlay;
        // auto-claiming it inside C# saves 1 TCP roundtrip + GPU inference per combat.
        if (state.Snapshot.Summary.ScreenKind == ScreenKind.Reward)
        {
            for (int i = 0; i < state.Options.Count; i++)
            {
                int slotAction = ActionSpace.SelectOptionStart + i;
                if (state.Options[i].Token.OptionKind == OptionKind.GoldReward
                    && state.Options[i].Token.Enabled == 1
                    && slotAction < mask.Length
                    && mask[slotAction])
                {
                    actionId = slotAction;
                    return true;
                }
            }
        }

        int first = -1;
        int second = -1;
        int count = 0;
        for (int i = 0; i < mask.Length; i++)
        {
            if (!mask[i])
            {
                continue;
            }
            count++;
            if (count == 1)
            {
                first = i;
            }
            else if (count == 2)
            {
                second = i;
            }
            else
            {
                return false;
            }
        }

        if (count == 1)
        {
            actionId = first;
            return true;
        }

        // On CardSelect screens where Confirm is the only remaining legal choice, both mask[0]
        // and the Confirm option slot (475 + idx) are enabled and execute the exact same callback.
        if (count == 2
            && state.Snapshot.Summary.ScreenKind == ScreenKind.CardSelect
            && first == ActionSpace.EndTurnOrConfirm
            && second >= ActionSpace.SelectOptionStart)
        {
            int optIdx = second - ActionSpace.SelectOptionStart;
            if (optIdx >= 0
                && optIdx < state.Options.Count
                && state.Options[optIdx].Token.OptionKind == OptionKind.Confirm)
            {
                actionId = ActionSpace.EndTurnOrConfirm;
                return true;
            }
        }

        return false;
    }

    private static async Task<ProjectedDecisionState> AutoAdvanceForcedChoicesAsync(
        ProjectedDecisionState current,
        bool startedInCombat,
        double actionTimeout)
    {
        bool leftCombat = startedInCombat && !CombatManager.Instance.IsInProgress;
        for (int i = 0; i < MaxAutoForcedSteps; i++)
        {
            if (current.IsRunOver || !current.IsDecisionReady)
            {
                break;
            }
            if (startedInCombat && !CombatManager.Instance.IsInProgress)
            {
                leftCombat = true;
            }
            // Never auto-click a Map node right after clearing a combat, so EpisodeTracker always
            // observes the Combat -> non-Combat transition and awards combat_clear_reward.
            if (startedInCombat && leftCombat && current.Snapshot.Summary.ScreenKind == ScreenKind.Map)
            {
                break;
            }
            if (!TryGetSingleForcedAction(current, out int forcedAction))
            {
                break;
            }
            await FullRunActionExecutor.ExecuteActionAsync(current, forcedAction, timeoutSec: actionTimeout);
            _stepsExecuted++;
            current = await WaitForDecisionStateAsync(actionTimeout);
        }
        return current;
    }

    private static async Task<ProjectedDecisionState> WaitForDecisionStateAsync(double timeoutSec)
    {
        FairPlayProjector projector = _projector
            ?? throw new InvalidOperationException("FullRunHarness not initialized with VocabTable.");
        SceneTree tree = (SceneTree)Engine.GetMainLoop();
        var sw = Stopwatch.StartNew();

        ProjectedDecisionState? lastProjected = null;
        int frameCounter = 0;
        while (true)
        {
            ProjectedDecisionState? projected = projector.TryProjectCurrentState();
            if (projected != null)
            {
                lastProjected = projected;
                if (projected.IsRunOver || projected.IsDecisionReady)
                {
                    return projected;
                }
            }

            if (frameCounter % 4 == 0)
            {
                FullRunActionExecutor.TryAdvanceNonDecisionUi();
            }
            frameCounter++;

            if (sw.Elapsed.TotalSeconds > timeoutSec)
            {
                RunState? rs = RunManager.Instance.DebugOnlyGetState();
                string roomName = rs?.CurrentRoom?.GetType().Name ?? "null";
                string overlayName = MegaCrit.Sts2.Core.Nodes.Screens.Overlays.NOverlayStack.Instance?.Peek()?.GetType().Name ?? "none";
                bool mapOpen = MegaCrit.Sts2.Core.Nodes.Screens.Map.NMapScreen.Instance?.IsOpen ?? false;
                bool mapTravel = MegaCrit.Sts2.Core.Nodes.Screens.Map.NMapScreen.Instance?.IsTravelEnabled ?? false;
                string diag = lastProjected != null
                    ? $"screen={lastProjected.Snapshot.Summary.ScreenKind} room={roomName} overlay={overlayName} mapOpen={mapOpen} mapTravel={mapTravel} options={lastProjected.Options.Count} combat={CombatManager.Instance.IsInProgress} ready={lastProjected.IsDecisionReady}"
                    : $"no RunState (room={roomName} overlay={overlayName})";
                throw new TimeoutException($"Timed out waiting for decision-ready state after {timeoutSec:F1}s ({diag}).");
            }

            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }
    }

    private static byte[] BuildTransitionReply(ProjectedDecisionState state)
    {
        byte[] maskBytes = ActionSpace.PackMask(state.AuthoritativeActionMask);
        FeatureSequence seq = FeatureExtractor.ExtractReusable(state.Snapshot);
        byte[] featBytes = NativeFeaturePayload.PackFastFeatures(seq, state.Snapshot.Summary.ActIndex);
        byte[] obsFrame;
        if (_compactObsHash)
        {
            obsFrame = new byte[8];
            NativeFeaturePayload.ComputeCompactObsHashInto(state.Snapshot.Summary.ScreenKind, state.Outcome, state.LocalPlayerHp, state.LocalPlayerGold, state.TotalFloor, state.AliveEnemies, state.TotalEnemyHp, maskBytes, featBytes, obsFrame);
        }
        else
        {
            obsFrame = ObservationEncoder.Encode(state.Snapshot);
        }

        byte flags = 16 | 32; // bit 4 = HAS_PRECOMPUTED_FEATURES, bit 5 = HAS_TELEMETRY_EXT
        if (state.IsDecisionReady) flags |= 1;
        if (state.IsRunOver) flags |= 2;
        if (CombatManager.Instance.IsInProgress) flags |= 4;
        if (_nonInteractive) flags |= 8;

        // Compact binary Transition Reply:
        // [status:u8=0][flags:u8][outcome:u8][screen_kind:u8]
        // [hp:i32][max_hp:i32][gold:i32][total_floor:u16][alive_enemies:u16][total_enemy_hp:i32][steps:u32]
        // [mask_len:u16][mask_bytes][obs_frame_len:u32][obs_frame_bytes]
        // (when flags & 16): [feat_len:u32][feat_bytes]
        // (when flags & 32): [deck_size:u16][upgraded_count:u16][relic_count:u8][potion_count:u8][reward_flags:u8][0]
        using var ms = new MemoryStream(46 + maskBytes.Length + obsFrame.Length + featBytes.Length);
        using (var bw = new BinaryWriter(ms, Encoding.UTF8, leaveOpen: true))
        {
            bw.Write((byte)0);
            bw.Write(flags);
            bw.Write((byte)state.Outcome);
            bw.Write((byte)state.Snapshot.Summary.ScreenKind);
            bw.Write(state.LocalPlayerHp);
            bw.Write(state.LocalPlayerMaxHp);
            bw.Write(state.LocalPlayerGold);
            bw.Write((ushort)Math.Clamp(state.TotalFloor, 0, ushort.MaxValue));
            bw.Write((ushort)Math.Clamp(state.AliveEnemies, 0, ushort.MaxValue));
            bw.Write(state.TotalEnemyHp);
            bw.Write(_stepsExecuted);
            bw.Write((ushort)maskBytes.Length);
            bw.Write(maskBytes);
            bw.Write((uint)obsFrame.Length);
            bw.Write(obsFrame);
            bw.Write((uint)featBytes.Length);
            bw.Write(featBytes);
            bw.Write((ushort)Math.Clamp(state.DeckSize, 0, ushort.MaxValue));
            bw.Write((ushort)Math.Clamp(state.UpgradedCardCount, 0, ushort.MaxValue));
            bw.Write((byte)Math.Clamp(state.RelicCount, 0, byte.MaxValue));
            bw.Write((byte)Math.Clamp(state.PotionCount, 0, byte.MaxValue));
            bw.Write((byte)(state.HasUnclaimedFreeReward ? 1 : 0));
            bw.Write((byte)0);
        }
        return ms.ToArray();
    }

}
