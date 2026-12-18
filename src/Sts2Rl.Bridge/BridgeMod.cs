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
using Environment = System.Environment;
using FileAccess = System.IO.FileAccess;
using FileMode = System.IO.FileMode;
using FileShare = System.IO.FileShare;
using FileStream = System.IO.FileStream;
using Directory = System.IO.Directory;
using Path = System.IO.Path;

namespace Sts2Rl.Bridge;

/// <summary>
/// Phase 2A feasibility bridge. Not the final RL bridge: it only proves isolated startup,
/// watchdog shutdown and loopback binary IPC + real-combat action throughput.
/// </summary>
[ModInitializer(nameof(Init))]
public static class BridgeMod
{
    private const uint FrameMagic = 0x4C523253; // "S2RL" little endian bytes (53 32 52 4C)
    private const ushort ProtocolVersion = 1;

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
            Log($"INIT pid={Environment.ProcessId} exe={OS.GetExecutablePath()} user_data={ProjectSettings.GlobalizePath("user://")} args={string.Join(' ', OS.GetCmdlineArgs())}");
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

    private static void StartWatchdog()
    {
        int parentPid = 0;
        _ = int.TryParse(Environment.GetEnvironmentVariable("STS2RL_PARENT_PID"), out parentPid);
        bool watchStdin = Environment.GetEnvironmentVariable("STS2RL_WATCH_STDIN") == "1";
        if (parentPid <= 0 && !watchStdin)
        {
            Log("WATCHDOG disabled (no STS2RL_PARENT_PID and STS2RL_WATCH_STDIN != 1)");
            return;
        }

        var exit = new ManualResetEventSlim(false);
        Log($"WATCHDOG start parent_pid={parentPid} watch_stdin={watchStdin}");

        if (parentPid > 0)
        {
            var parentThread = new Thread(() => WatchParentProcess(parentPid, exit))
            {
                IsBackground = true,
                Name = "Sts2Rl.ParentWatch"
            };
            parentThread.Start();
        }

        if (watchStdin)
        {
            var stdinThread = new Thread(() =>
            {
                try
                {
                    using Stream stdin = Console.OpenStandardInput();
                    int value = stdin.ReadByte();
                    Log($"STDIN_EOF_OR_BYTE value={value}");
                }
                catch (Exception ex)
                {
                    Log($"STDIN_READ_END {ex.GetType().Name}: {ex.Message}");
                }
                exit.Set();
            })
            {
                IsBackground = true,
                Name = "Sts2Rl.StdinWatch"
            };
            stdinThread.Start();
        }

        var monitorThread = new Thread(() =>
        {
            exit.Wait();
            Log("WATCHDOG_TRIGGERED requesting quit");
            try
            {
                Callable.From(() =>
                {
                    try
                    {
                        Log("WATCHDOG_QUIT_ON_MAIN_THREAD");
                        var tree = Engine.GetMainLoop() as SceneTree;
                        tree?.Quit();
                    }
                    catch (Exception ex)
                    {
                        Log($"WATCHDOG_QUIT_ERROR {ex.GetType().Name}: {ex.Message}");
                    }
                }).CallDeferred();
            }
            catch (Exception ex)
            {
                Log($"WATCHDOG_DEFER_ERROR {ex.GetType().Name}: {ex.Message}");
            }

            Thread.Sleep(750);
            Log("WATCHDOG_FORCE_EXIT");
            Environment.Exit(0);
        })
        {
            IsBackground = true,
            Name = "Sts2Rl.Watchdog"
        };
        monitorThread.Start();
    }

    private static void WatchParentProcess(int parentPid, ManualResetEventSlim exit)
    {
        IntPtr handle = OpenProcess(0x00100000 /* SYNCHRONIZE */, false, parentPid);
        if (handle == IntPtr.Zero)
        {
            Log($"PARENT_GONE_IMMEDIATELY pid={parentPid} win32err={Marshal.GetLastWin32Error()}");
            exit.Set();
            return;
        }
        try
        {
            while (true)
            {
                uint wait = WaitForSingleObject(handle, 200);
                if (wait == 0 /* WAIT_OBJECT_0 */)
                {
                    Log($"PARENT_GONE pid={parentPid}");
                    exit.Set();
                    return;
                }
                if (wait != 0x00000102 /* WAIT_TIMEOUT */)
                {
                    Log($"PARENT_WAIT_FAILED pid={parentPid} wait={wait}");
                    exit.Set();
                    return;
                }
                if (exit.IsSet)
                {
                    return;
                }
            }
        }
        finally
        {
            CloseHandle(handle);
        }
    }

    private static void StartListener()
    {
        _listener = new TcpListener(IPAddress.Loopback, 0);
        _listener.Start(1);
        _port = ((IPEndPoint)_listener.LocalEndpoint).Port;
        _portFile = Environment.GetEnvironmentVariable("STS2RL_BRIDGE_PORT_FILE")
            ?? Path.Combine(AppContext.BaseDirectory, "sts2rl_bridge.port");
        Directory.CreateDirectory(Path.GetDirectoryName(_portFile)!);
        File.WriteAllText(_portFile, _port.ToString(System.Globalization.CultureInfo.InvariantCulture), new UTF8Encoding(false));
        Log($"IPC_LISTEN 127.0.0.1:{_port} port_file={_portFile}");
        var acceptThread = new Thread(AcceptLoop)
        {
            IsBackground = true,
            Name = "Sts2Rl.IpcAccept"
        };
        acceptThread.Start();
    }

    private static void AcceptLoop()
    {
        while (true)
        {
            TcpClient client;
            try
            {
                client = _listener!.AcceptTcpClient();
            }
            catch (Exception ex)
            {
                Log($"IPC_ACCEPT_END {ex.GetType().Name}: {ex.Message}");
                return;
            }

            var clientThread = new Thread(() => ClientLoop(client))
            {
                IsBackground = true,
                Name = "Sts2Rl.IpcClient"
            };
            clientThread.Start();
        }
    }

    private static void ClientLoop(TcpClient client)
    {
        using (client)
        {
            try
            {
                client.NoDelay = true;
                NetworkStream stream = client.GetStream();
                Log("IPC_CLIENT_CONNECTED");
                byte[] header = new byte[12];
                while (true)
                {
                    if (!ReadExact(stream, header, 12, 5000))
                    {
                        Log("IPC_CLIENT_EOF_OR_TIMEOUT");
                        return;
                    }
                    uint magic = BitConverter.ToUInt32(header, 0);
                    ushort version = BitConverter.ToUInt16(header, 4);
                    ushort flags = BitConverter.ToUInt16(header, 6);
                    uint payloadLen = BitConverter.ToUInt32(header, 8);
                    if (magic != FrameMagic || version != ProtocolVersion || flags != 0 || payloadLen == 0 || payloadLen > 1_048_576)
                    {
                        Log($"IPC_BAD_HEADER magic=0x{magic:X8} version={version} flags={flags} len={payloadLen}");
                        return;
                    }
                    byte[] payload = new byte[payloadLen];
                    if (!ReadExact(stream, payload, payload.Length, 5000))
                    {
                        Log("IPC_CLIENT_EOF_IN_PAYLOAD");
                        return;
                    }
                    var pending = new PendingCommand { Payload = payload };
                    Queue.Enqueue(pending);
                    if (!pending.Reply.Task.Wait(120_000))
                    {
                        Log("IPC_COMMAND_TIMEOUT");
                        return;
                    }
                    byte[] reply = pending.Reply.Task.Result;
                    byte[] replyHeader = new byte[12];
                    BitConverter.GetBytes(FrameMagic).CopyTo(replyHeader, 0);
                    BitConverter.GetBytes(ProtocolVersion).CopyTo(replyHeader, 4);
                    BitConverter.GetBytes((ushort)0).CopyTo(replyHeader, 6);
                    BitConverter.GetBytes((uint)reply.Length).CopyTo(replyHeader, 8);
                    stream.Write(replyHeader, 0, replyHeader.Length);
                    stream.Write(reply, 0, reply.Length);
                    stream.Flush();
                }
            }
            catch (Exception ex)
            {
                Log($"IPC_CLIENT_ERROR {ex.GetType().Name}: {ex.Message}");
            }
        }
    }

    private static bool ReadExact(NetworkStream stream, byte[] buffer, int count, int timeoutMs)
    {
        int offset = 0;
        while (offset < count)
        {
            if (stream.Socket is { } socket && !socket.Poll(timeoutMs * 1000, SelectMode.SelectRead))
            {
                return false;
            }
            int read = stream.Read(buffer, offset, count - offset);
            if (read <= 0)
            {
                return false;
            }
            offset += read;
        }
        return true;
    }

    private static async Task MainThreadPump()
    {
        var tree = (SceneTree)Engine.GetMainLoop();
        Log($"PUMP_START main_thread={Environment.CurrentManagedThreadId}");
        while (true)
        {
            while (Queue.TryDequeue(out PendingCommand? item))
            {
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
                string status = $"pid={Environment.ProcessId} startup_done={(startupDone ? 1 : 0)} main_menu={(mainMenu ? 1 : 0)} port={_port} user_data={ProjectSettings.GlobalizePath("user://")}";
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
            case 3: // START_COMBAT [seed_len u16][seed utf8]
            {
                if (payload.Length < 4)
                {
                    return ErrorReply("START_COMBAT payload too short");
                }
                int seedLen = BitConverter.ToUInt16(payload, 1);
                if (seedLen <= 0 || payload.Length < 3 + seedLen)
                {
                    return ErrorReply($"START_COMBAT bad seed length {seedLen}");
                }
                string seed = Encoding.UTF8.GetString(payload, 3, seedLen);
                Log($"CMD_START_COMBAT seed={seed}");
                byte[] status = await CombatHarness.StartCombatAsync(seed);
                Log("CMD_START_COMBAT_DONE");
                return status;
            }
            case 4: // STEP_ACTION [kind u8]
            {
                if (payload.Length < 2)
                {
                    return ErrorReply("STEP_ACTION missing kind");
                }
                return await CombatHarness.StepActionAsync(payload[1]);
            }
            case 5: // SET_OPTIONS [nonInteractive u8][prefFastMode u8]
            {
                if (payload.Length < 3)
                {
                    return ErrorReply("SET_OPTIONS payload too short");
                }
                CombatHarness.SetOptions(payload[1] != 0, payload[2]);
                Log($"CMD_SET_OPTIONS non_interactive={payload[1]} fast_mode_pref={payload[2]}");
                return TextReply("options_set", 0);
            }
            case 6: // GET_STATUS
            {
                return CombatHarness.OkStatus(2);
            }
            case 7: // SET_TEST_MODE [enabled u8]
            {
                if (payload.Length < 2)
                {
                    return ErrorReply("SET_TEST_MODE payload too short");
                }
                MegaCrit.Sts2.Core.TestSupport.TestMode.IsOn = payload[1] != 0;
                Log($"CMD_SET_TEST_MODE enabled={MegaCrit.Sts2.Core.TestSupport.TestMode.IsOn}");
                return TextReply($"test_mode={MegaCrit.Sts2.Core.TestSupport.TestMode.IsOn}", 0);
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

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr OpenProcess(uint dwDesiredAccess, bool bInheritHandle, int dwProcessId);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);
}
