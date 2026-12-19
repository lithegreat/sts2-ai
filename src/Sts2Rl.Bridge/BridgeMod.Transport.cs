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
public static partial class BridgeMod
{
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
                    // Wait indefinitely between commands (PPO GPU updates, evals, or other
                    // workers resetting can legitimately pause a worker for > 5 seconds).
                    if (!ReadExact(stream, header, 12, -1))
                    {
                        Log("IPC_CLIENT_EOF");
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
                    if (!ReadExact(stream, payload, payload.Length, 10_000))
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
            if (timeoutMs >= 0 && stream.Socket is { } socket && !socket.Poll(timeoutMs * 1000, SelectMode.SelectRead))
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


    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern IntPtr OpenProcess(uint dwDesiredAccess, bool bInheritHandle, int dwProcessId);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint WaitForSingleObject(IntPtr hHandle, uint dwMilliseconds);

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool CloseHandle(IntPtr hObject);
}
