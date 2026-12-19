using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;
using Environment = System.Environment;
using FileAccess = System.IO.FileAccess;
using FileMode = System.IO.FileMode;
using FileShare = System.IO.FileShare;
using FileStream = System.IO.FileStream;
using Directory = System.IO.Directory;
using Path = System.IO.Path;

namespace Sts2Rl.Bridge;

/// <summary>
/// Phase 2B full-run RL bridge mod (protocol v2).
/// Serves S2RL v2 ObservationFrames and authoritative 539-bit action masks over loopback TCP.
/// </summary>
[ModInitializer(nameof(Init))]
public static partial class BridgeMod
{
    private const uint FrameMagic = 0x4C523253; // "S2RL" little endian
    private const ushort ProtocolVersion = ObservationEncoder.ProtocolVersion; // 2

    private static readonly object LogLock = new();
    private static string _logPath = "";
    private static readonly ConcurrentQueue<PendingCommand> Queue = new();
    private static TcpListener? _listener;
    private static int _port;
    private static string _portFile = "";

    private sealed class PendingCommand
    {
        public byte[] Payload = Array.Empty<byte>();
        public TaskCompletionSource<byte[]> Reply = new(TaskCreationOptions.RunContinuationsAsynchronously);
    }

    public static void Init()
    {
        try
        {
            _logPath = Environment.GetEnvironmentVariable("STS2RL_BRIDGE_LOG")
                ?? Path.Combine(AppContext.BaseDirectory, "sts2rl_bridge.log");
            string modDir = Path.GetDirectoryName(typeof(BridgeMod).Assembly.Location) ?? AppContext.BaseDirectory;
            string vocabPath = Environment.GetEnvironmentVariable("STS2RL_VOCAB_PATH")
                ?? Path.Combine(modDir, "data", "vocab_v1.json");
            if (!File.Exists(vocabPath))
            {
                vocabPath = Path.Combine(modDir, "vocab_v1.json");
            }
            VocabTable vocab = VocabTable.LoadFromJson(File.ReadAllText(vocabPath, System.Text.Encoding.UTF8));
            FullRunHarness.Initialize(vocab);

            Log($"INIT v{ProtocolVersion} pid={Environment.ProcessId} vocab={vocab.VocabSize} exe={OS.GetExecutablePath()} user_data={ProjectSettings.GlobalizePath("user://")}");
            StartWatchdog();
            Callable.From(() => { _ = MainThreadPump(); }).CallDeferred();
            StartListener();
        }
        catch (Exception ex)
        {
            Log($"INIT_ERROR {ex}");
            throw;
        }
    }

    private static void Log(string message)
    {
        string line = $"{DateTime.UtcNow:O} [pid={Environment.ProcessId}] {message}";
        try
        {
            lock (LogLock)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(_logPath)!);
                using var fs = new FileStream(_logPath, FileMode.Append, FileAccess.Write, FileShare.ReadWrite);
                byte[] bytes = Encoding.UTF8.GetBytes(line + "\n");
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(true);
            }
        }
        catch
        {
            // Logging must never kill the bridge.
        }
        GD.Print("[Sts2Rl.Bridge] " + message);
    }

    private static async Task MainThreadPump()
    {
        var tree = (SceneTree)Engine.GetMainLoop();
        Log($"PUMP_START main_thread={Environment.CurrentManagedThreadId}");
        int idleFrames = 0;
        while (true)
        {
            FullRunHarness.PumpLobby();
            bool handledAny = false;
            while (Queue.TryDequeue(out PendingCommand? item))
            {
                handledAny = true;
                idleFrames = 0;
                if (FullRunHarness.IsNonInteractive && Engine.MaxFps != 0)
                {
                    Engine.MaxFps = 0;
                }
                byte[] reply;
                try
                {
                    reply = await ExecuteCommandAsync(item.Payload);
                }
                catch (Exception ex)
                {
                    Log($"COMMAND_ERROR {ex}");
                    reply = ErrorReply($"{ex.GetType().Name}: {ex.Message}");
                }
                item.Reply.TrySetResult(reply);
            }

            // Two-stage idle FPS throttle: zero wake latency during rapid stepping,
            // then drops idle headless processes to 20 FPS during GPU updates / evals to save CPU.
            if (!handledAny && FullRunHarness.IsNonInteractive)
            {
                idleFrames++;
                if (idleFrames == 4 && Engine.MaxFps != 120)
                {
                    Engine.MaxFps = 120;
                }
                else if (idleFrames == 16 && Engine.MaxFps != 20)
                {
                    Engine.MaxFps = 20;
                }
            }
            await tree.ToSignal(tree, SceneTree.SignalName.ProcessFrame);
        }
    }

    private static async Task<byte[]> ExecuteCommandAsync(byte[] payload)
    {
        byte opcode = payload[0];
        switch (opcode)
        {
            case 1: // PING
            {
                bool startupDone = NGame.Instance != null && NGame.Instance.GameStartupComplete.IsCompleted;
                bool mainMenu = NGame.Instance?.MainMenu != null;
                int vocabSize = FullRunHarness.Vocab?.VocabSize ?? 0;
                string status = $"pid={Environment.ProcessId} protocol={ProtocolVersion} vocab={vocabSize} startup_done={(startupDone ? 1 : 0)} main_menu={(mainMenu ? 1 : 0)} port={_port}";
                await Task.CompletedTask;
                return TextReply(status, 0);
            }
            case 2: // SHUTDOWN_GRACEFUL
            {
                Log("CMD_SHUTDOWN_GRACEFUL");
                Callable.From(() =>
                {
                    try
                    {
                        NGame.Instance?.Quit();
                    }
                    catch
                    {
                        (Engine.GetMainLoop() as SceneTree)?.Quit();
                    }
                }).CallDeferred();
                await Task.CompletedTask;
                return TextReply("shutting_down", 0);
            }
            case 5: // SET_OPTIONS [nonInteractive u8][prefFastMode u8][optional optionsFlags u8]
            {
                if (payload.Length < 3)
                {
                    return ErrorReply("SET_OPTIONS payload too short");
                }
                byte optionsFlags = payload.Length >= 4 ? payload[3] : (byte)0;
                FullRunHarness.SetOptions(payload[1] != 0, payload[2], optionsFlags);
                Log($"CMD_SET_OPTIONS non_interactive={payload[1]} fast_mode_pref={payload[2]} flags={optionsFlags}");
                return TextReply("options_set", 0);
            }
            case 10: // RESET_RUN [char_len u16][char utf8][ascension u8][mode u8][seed_len u16][seed utf8]
            {
                if (payload.Length < 7)
                {
                    return ErrorReply("RESET_RUN payload too short");
                }
                int pos = 1;
                int charLen = BitConverter.ToUInt16(payload, pos);
                pos += 2;
                if (charLen <= 0 || pos + charLen + 4 > payload.Length)
                {
                    return ErrorReply("RESET_RUN invalid character length");
                }
                string charKey = Encoding.UTF8.GetString(payload, pos, charLen);
                pos += charLen;
                byte ascension = payload[pos++];
                byte mode = payload[pos++];
                int seedLen = BitConverter.ToUInt16(payload, pos);
                pos += 2;
                if (seedLen <= 0 || pos + seedLen > payload.Length)
                {
                    return ErrorReply("RESET_RUN invalid seed length");
                }
                string seed = Encoding.UTF8.GetString(payload, pos, seedLen);
                Log($"CMD_RESET_RUN char={charKey} asc={ascension} mode={mode} seed={seed}");
                return await FullRunHarness.ResetRunAsync(charKey, ascension, mode, seed);
            }
            case 11: // GET_OBSERVATION
            {
                return await FullRunHarness.GetObservationAsync();
            }
            case 12: // STEP_ACTION [action_id u16]
            {
                if (payload.Length < 3)
                {
                    return ErrorReply("STEP_ACTION payload too short");
                }
                ushort actionId = BitConverter.ToUInt16(payload, 1);
                return await FullRunHarness.StepActionAsync(actionId);
            }
            case 13: // HOST_MULTIPLAYER_LOBBY [port u16][max_players u8][asc u8][char_len u16][char utf8][seed_len u16][seed utf8]
            {
                if (payload.Length < 9)
                {
                    return ErrorReply("HOST_MULTIPLAYER_LOBBY payload too short");
                }
                int pos = 1;
                ushort port = BitConverter.ToUInt16(payload, pos);
                pos += 2;
                byte maxPlayers = payload[pos++];
                byte asc = payload[pos++];
                int charLen = BitConverter.ToUInt16(payload, pos);
                pos += 2;
                if (charLen <= 0 || pos + charLen + 2 > payload.Length)
                {
                    return ErrorReply("HOST_MULTIPLAYER_LOBBY invalid character length");
                }
                string charKey = Encoding.UTF8.GetString(payload, pos, charLen);
                pos += charLen;
                int seedLen = BitConverter.ToUInt16(payload, pos);
                pos += 2;
                if (seedLen <= 0 || pos + seedLen > payload.Length)
                {
                    return ErrorReply("HOST_MULTIPLAYER_LOBBY invalid seed length");
                }
                string seed = Encoding.UTF8.GetString(payload, pos, seedLen);
                Log($"CMD_HOST_MP port={port} max_players={maxPlayers} char={charKey} asc={asc} seed={seed}");
                string info = await FullRunHarness.HostMultiplayerLobbyAsync(port, maxPlayers, charKey, asc, seed);
                return TextReply(info, 0);
            }
            case 14: // JOIN_MULTIPLAYER_LOBBY [port u16][net_id u64][char_len u16][char utf8]
            {
                if (payload.Length < 13)
                {
                    return ErrorReply("JOIN_MULTIPLAYER_LOBBY payload too short");
                }
                int pos = 1;
                ushort port = BitConverter.ToUInt16(payload, pos);
                pos += 2;
                ulong netId = BitConverter.ToUInt64(payload, pos);
                pos += 8;
                int charLen = BitConverter.ToUInt16(payload, pos);
                pos += 2;
                if (charLen <= 0 || pos + charLen > payload.Length)
                {
                    return ErrorReply("JOIN_MULTIPLAYER_LOBBY invalid character length");
                }
                string charKey = Encoding.UTF8.GetString(payload, pos, charLen);
                Log($"CMD_JOIN_MP port={port} net_id={netId} char={charKey}");
                string info = await FullRunHarness.JoinMultiplayerLobbyAsync(port, netId, charKey);
                return TextReply(info, 0);
            }
            case 15: // READY_AND_START_MULTIPLAYER [expected_players u8]
            {
                if (payload.Length < 2)
                {
                    return ErrorReply("READY_AND_START_MULTIPLAYER payload too short");
                }
                byte expectedPlayers = payload[1];
                Log($"CMD_READY_MP expected_players={expectedPlayers}");
                return await FullRunHarness.ReadyAndStartMultiplayerAsync(expectedPlayers);
            }
            default:
                return ErrorReply($"unknown opcode {opcode}");
        }
    }

    private static byte[] TextReply(string text, byte status)
    {
        byte[] body = Encoding.UTF8.GetBytes(text);
        byte[] reply = new byte[1 + body.Length];
        reply[0] = status;
        body.CopyTo(reply, 1);
        return reply;
    }

    private static byte[] ErrorReply(string text) => TextReply(text, 1);

}
