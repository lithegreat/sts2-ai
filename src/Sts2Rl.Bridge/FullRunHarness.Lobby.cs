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

internal static partial class FullRunHarness
{
    private sealed class LobbyBridgeListener : IStartRunLobbyListener
    {
        public TaskCompletionSource<(string Seed, List<ActModel> Acts, IReadOnlyList<ModifierModel> Modifiers)> BeginRunTcs { get; } =
            new(TaskCreationOptions.RunContinuationsAsynchronously);

        public void PlayerConnected(StartRunLobbyPlayer player) { }
        public void PlayerChanged(StartRunLobbyPlayer player) { }
        public void AscensionChanged() { }
        public void SeedChanged() { }
        public void ModifiersChanged() { }
        public void GameModeChanged() { }
        public void MaxAscensionChanged() { }
        public void RemotePlayerDisconnected(StartRunLobbyPlayer player) { }

        public void BeginRun(string seed, List<ActModel> acts, IReadOnlyList<ModifierModel> modifiers)
        {
            BeginRunTcs.TrySetResult((seed, acts, modifiers));
        }

        public void LocalPlayerDisconnected(NetErrorInfo info)
        {
            BeginRunTcs.TrySetException(new InvalidOperationException($"Disconnected from lobby: {info}"));
        }
    }

    public static void PumpLobby()
    {
        _activeLobby?.NetService.Update();
    }

    private static void CleanUpLobby(bool disconnectSession)
    {
        if (_activeLobby != null)
        {
            try
            {
                _activeLobby.CleanUp(disconnectSession);
            }
            catch
            {
                // Ignore teardown errors during reset.
            }
            _activeLobby = null;
        }
        _lobbyListener = null;
    }

    private static void EnsureMultiplayerAscensionUnlocked(int ascension)
    {
        if (SaveManager.Instance.Progress.MaxMultiplayerAscension < ascension)
        {
            SaveManager.Instance.Progress.MaxMultiplayerAscension = ascension;
        }
    }


    public static async Task<byte[]> ResetRunAsync(
        string characterKey,
        byte ascensionLevel,
        byte mode,
        string seed)
    {
        EnsureHook();
        if (NGame.Instance == null)
        {
            throw new InvalidOperationException("NGame.Instance is null.");
        }
        if (_nonInteractive && Engine.TimeScale < TrainingTimeScale)
        {
            Engine.TimeScale = TrainingTimeScale;
        }

        _lastState = null;
        _stepsExecuted = 0;
        CleanUpLobby(disconnectSession: true);

        // Fast in-place run cleanup: avoids unloading run assets + instantiating MainMenu
        // on every episode reset while keeping Act 1 / character assets hot in PreloadManager.
        if (RunManager.Instance.IsInProgress || NRun.Instance != null)
        {
            RunManager.Instance.CleanUp();
            await FullRunActionExecutor.NextProcessFramesAsync(1);
        }

        CharacterModel character = ResolveCharacter(characterKey);
        var unlockState = new UnlockState(SaveManager.Instance.Progress);
        var player = Player.CreateForNewRun(character, unlockState, 1UL);

        try
        {
            await NGame.Instance.StartNewSingleplayerRun(
                player,
                shouldSave: false,
                ActModel.GetDefaultList(),
                Array.Empty<ModifierModel>(),
                seed,
                GameMode.Standard,
                isCustomGame: false,
                ascensionLevel: ascensionLevel);
        }
        catch
        {
            // Defensive fallback to full MainMenu roundtrip if fast cleanup ever hits an edge state.
            await NGame.Instance.ReturnToMainMenu();
            await FullRunActionExecutor.NextProcessFramesAsync(2);
            player = Player.CreateForNewRun(character, unlockState, 1UL);
            await NGame.Instance.StartNewSingleplayerRun(
                player,
                shouldSave: false,
                ActModel.GetDefaultList(),
                Array.Empty<ModifierModel>(),
                seed,
                GameMode.Standard,
                isCustomGame: false,
                ascensionLevel: ascensionLevel);
        }

        if (mode == 1)
        {
            // Debug combat mode: jump directly into an Act 1 monster encounter.
            await RunManager.Instance.EnterRoomDebug(
                RoomType.Monster,
                MapPointType.Monster,
                ModelDb.Encounter<CultistsNormal>().ToMutable(),
                showTransition: false);
        }

        ProjectedDecisionState state = await WaitForDecisionStateAsync(45.0);
        _lastState = state;
        return BuildTransitionReply(state);
    }

    public static async Task<string> HostMultiplayerLobbyAsync(
        ushort port,
        byte maxPlayers,
        string characterKey,
        byte ascensionLevel,
        string seed)
    {
        EnsureHook();
        if (NGame.Instance == null)
        {
            throw new InvalidOperationException("NGame.Instance is null.");
        }

        _lastState = null;
        _stepsExecuted = 0;
        CleanUpLobby(disconnectSession: true);
        if (RunManager.Instance.IsInProgress || NRun.Instance != null)
        {
            RunManager.Instance.CleanUp();
            await FullRunActionExecutor.NextProcessFramesAsync(1);
        }

        EnsureMultiplayerAscensionUnlocked(Math.Max((int)ascensionLevel, 20));
        _hostTargetAscension = ascensionLevel;
        _hostTargetSeed = seed;

        var netService = new NetHostGameService(PeerVersionInfo.LocalDefault());
        NetErrorInfo? err = netService.StartENetHost(port, maxPlayers);
        if (err.HasValue)
        {
            throw new InvalidOperationException($"StartENetHost({port}, {maxPlayers}) failed: {err.Value}");
        }

        _lobbyListener = new LobbyBridgeListener();
        _activeLobby = new StartRunLobby(GameMode.Standard, isCustom: false, netService, _lobbyListener, maxPlayers);
        var unlockState = new UnlockState(SaveManager.Instance.Progress);
        _activeLobby.AddLocalHostPlayer(
            unlockState,
            Math.Max(SaveManager.Instance.Progress.MaxMultiplayerAscension, 20),
            Math.Max(SaveManager.Instance.Progress.MaxBlitzAscension, 20));
        _activeLobby.SetLocalCharacter(ResolveCharacter(characterKey));
        _activeLobby.SyncAscensionChange(ascensionLevel);
        _activeLobby.SetSeed(seed);

        return $"host_ready port={port} net_id={netService.NetId}";
    }

    public static async Task<string> JoinMultiplayerLobbyAsync(
        ushort port,
        ulong netId,
        string characterKey)
    {
        EnsureHook();
        if (NGame.Instance == null)
        {
            throw new InvalidOperationException("NGame.Instance is null.");
        }

        _lastState = null;
        _stepsExecuted = 0;
        CleanUpLobby(disconnectSession: true);
        if (RunManager.Instance.IsInProgress || NRun.Instance != null)
        {
            RunManager.Instance.CleanUp();
            await FullRunActionExecutor.NextProcessFramesAsync(1);
        }

        EnsureMultiplayerAscensionUnlocked(20);
        SceneTree tree = (SceneTree)Engine.GetMainLoop();
        var initializer = new ENetClientConnectionInitializer(netId, "127.0.0.1", port);
        var joinFlow = new JoinFlow(new NetClientGameService(PeerVersionInfo.LocalDefault()), initializer);
        JoinResult joinResult = await joinFlow.Begin(tree);
        if (joinResult.sessionState != RunSessionState.InLobby || !joinResult.joinResponse.HasValue)
        {
            joinFlow.NetService.Disconnect(NetError.Quit);
            throw new InvalidOperationException($"Unexpected join state: {joinResult.sessionState}");
        }

        _lobbyListener = new LobbyBridgeListener();
        _activeLobby = new StartRunLobby(joinResult.gameMode, isCustom: false, joinFlow.NetService, _lobbyListener, -1);
        _activeLobby.InitializeFromMessage(joinResult.joinResponse.Value);
        _activeLobby.SetLocalCharacter(ResolveCharacter(characterKey));
        return $"joined port={port} net_id={joinFlow.NetService.NetId}";
    }

    public static async Task<byte[]> ReadyAndStartMultiplayerAsync(byte expectedPlayers)
    {
        if (_activeLobby == null || _lobbyListener == null || NGame.Instance == null)
        {
            throw new InvalidOperationException("No active multiplayer lobby.");
        }

        SceneTree tree = (SceneTree)Engine.GetMainLoop();
        var sw = Stopwatch.StartNew();
        while (_activeLobby.Players.Count < expectedPlayers)
        {
            _activeLobby.NetService.Update();
            if (sw.Elapsed.TotalSeconds > 30.0)
            {
                throw new TimeoutException(
                    $"Timed out waiting for {expectedPlayers} players in lobby (have {_activeLobby.Players.Count}).");
            }
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }

        if (_activeLobby.NetService.Type == NetGameType.Host)
        {
            _activeLobby.SyncAscensionChange(_hostTargetAscension);
            _activeLobby.SetSeed(_hostTargetSeed);
        }

        _activeLobby.SetReady(ready: true);

        // Pump lobby networking until BeginRun fires across Host and all Clients.
        sw.Restart();
        while (!_lobbyListener.BeginRunTcs.Task.IsCompleted)
        {
            _activeLobby.NetService.Update();
            if (sw.Elapsed.TotalSeconds > 30.0)
            {
                throw new TimeoutException("Timed out waiting for StartRunLobby.BeginRun.");
            }
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }

        (string seed, List<ActModel> acts, IReadOnlyList<ModifierModel> modifiers) = await _lobbyListener.BeginRunTcs.Task;
        StartRunLobby lobby = _activeLobby;
        List<Player> players = lobby.GeneratePlayers(seed);
        await NGame.Instance.StartNewMultiplayerRun(
            players,
            lobby,
            shouldSave: false,
            acts,
            modifiers,
            seed,
            lobby.Ascension);
        CleanUpLobby(disconnectSession: false);

        ProjectedDecisionState state = await WaitForDecisionStateAsync(60.0);
        _lastState = state;
        return BuildTransitionReply(state);
    }



    private static CharacterModel ResolveCharacter(string key) => key.Trim().ToUpperInvariant() switch
    {
        "IRONCLAD" or "CHARACTER.IRONCLAD" => ModelDb.Character<Ironclad>(),
        "SILENT" or "CHARACTER.SILENT" => ModelDb.Character<Silent>(),
        "DEFECT" or "CHARACTER.DEFECT" => ModelDb.Character<Defect>(),
        "NECROBINDER" or "CHARACTER.NECROBINDER" => ModelDb.Character<Necrobinder>(),
        "REGENT" or "CHARACTER.REGENT" => ModelDb.Character<Regent>(),
        "FOOL" or "CHARACTER.FOOL" => ModelDb.Character<Fool>(),
        _ => throw new ArgumentException($"Unsupported character '{key}'.", nameof(key))
    };
}
