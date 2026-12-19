using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using SpireHost.Driver.Events;
using SpireHost.Driver.Rooms;
using SpireHost.Fidelity;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;
using Sts2Rl.Inference;

namespace Sts2Rl.HeadlessHost;

/// <summary>
/// S2RL v3 TCP bridge server & benchmark runner backed by pure-.NET SpireHost (zero Godot).
/// Speaks the exact same wire protocol and binary TransitionReply format as Sts2Rl.Bridge.
/// </summary>
internal static partial class BridgeServer
{
    private interface IFrameTransport : IDisposable
    {
        bool TryReadCommand(out byte[] payload, out int length);
        void WriteReply(byte[] reply, int length);
    }

    private sealed class StdioFrameTransport : IFrameTransport
    {
        private readonly Stream _stdin;
        private readonly Stream _stdout;
        private readonly CancellationToken _ct;
        private readonly byte[] _hdr = new byte[12];
        private readonly byte[] _replyHdr = new byte[12];
        private byte[] _payloadBuf = new byte[1024];

        public StdioFrameTransport(Stream stdin, Stream stdout, CancellationToken ct)
        {
            _stdin = stdin;
            _stdout = stdout;
            _ct = ct;
        }

        public bool TryReadCommand(out byte[] payload, out int length)
        {
            payload = _payloadBuf;
            length = 0;
            if (_ct.IsCancellationRequested) return false;
            try
            {
                if (!ReadExactStream(_stdin, _hdr, 12)) return false;
                uint magic = BitConverter.ToUInt32(_hdr, 0);
                ushort version = BitConverter.ToUInt16(_hdr, 4);
                ushort flags = BitConverter.ToUInt16(_hdr, 6);
                uint payloadLen = BitConverter.ToUInt32(_hdr, 8);
                if (magic != FrameMagic || version != ProtocolVersion || flags != 0 || payloadLen == 0 || payloadLen > 1_048_576)
                {
                    return false;
                }
                if (_payloadBuf.Length < payloadLen)
                {
                    _payloadBuf = new byte[payloadLen];
                }
                if (!ReadExactStream(_stdin, _payloadBuf, (int)payloadLen)) return false;
                payload = _payloadBuf;
                length = (int)payloadLen;
                return true;
            }
            catch
            {
                return false;
            }
        }

        public void WriteReply(byte[] reply, int length)
        {
            BitConverter.TryWriteBytes(_replyHdr.AsSpan(0, 4), FrameMagic);
            BitConverter.TryWriteBytes(_replyHdr.AsSpan(4, 2), ProtocolVersion);
            BitConverter.TryWriteBytes(_replyHdr.AsSpan(6, 2), (ushort)0);
            BitConverter.TryWriteBytes(_replyHdr.AsSpan(8, 4), (uint)length);
            _stdout.Write(_replyHdr, 0, 12);
            _stdout.Write(reply, 0, length);
            _stdout.Flush();
        }

        public void Dispose() { }
    }

    private sealed class TcpFrameTransport : IFrameTransport
    {
        private readonly TcpListener _listener;
        private readonly CancellationToken _ct;
        private readonly byte[] _hdr = new byte[12];
        private readonly byte[] _replyHdr = new byte[12];
        private byte[] _payloadBuf = new byte[1024];
        private TcpClient? _client;
        private NetworkStream? _stream;

        public TcpFrameTransport(TcpListener listener, CancellationToken ct)
        {
            _listener = listener;
            _ct = ct;
        }

        private void CloseClient()
        {
            try { _stream?.Dispose(); } catch { }
            try { _client?.Close(); } catch { }
            _stream = null;
            _client = null;
        }

        public bool TryReadCommand(out byte[] payload, out int length)
        {
            payload = _payloadBuf;
            length = 0;
            while (!_ct.IsCancellationRequested)
            {
                if (_stream == null)
                {
                    try
                    {
                        _client = _listener.AcceptTcpClient();
                        _client.NoDelay = true;
                        _stream = _client.GetStream();
                    }
                    catch
                    {
                        return false;
                    }
                }

                try
                {
                    if (!ReadExact(_stream, _hdr, 12, -1))
                    {
                        CloseClient();
                        continue;
                    }
                    uint magic = BitConverter.ToUInt32(_hdr, 0);
                    ushort version = BitConverter.ToUInt16(_hdr, 4);
                    ushort flags = BitConverter.ToUInt16(_hdr, 6);
                    uint payloadLen = BitConverter.ToUInt32(_hdr, 8);
                    if (magic != FrameMagic || version != ProtocolVersion || flags != 0 || payloadLen == 0 || payloadLen > 1_048_576)
                    {
                        CloseClient();
                        continue;
                    }
                    if (_payloadBuf.Length < payloadLen)
                    {
                        _payloadBuf = new byte[payloadLen];
                    }
                    if (!ReadExact(_stream, _payloadBuf, (int)payloadLen, 10_000))
                    {
                        CloseClient();
                        continue;
                    }
                    payload = _payloadBuf;
                    length = (int)payloadLen;
                    return true;
                }
                catch
                {
                    CloseClient();
                }
            }
            return false;
        }

        public void WriteReply(byte[] reply, int length)
        {
            NetworkStream? s = _stream;
            if (s == null) return;
            try
            {
                BitConverter.TryWriteBytes(_replyHdr.AsSpan(0, 4), FrameMagic);
                BitConverter.TryWriteBytes(_replyHdr.AsSpan(4, 2), ProtocolVersion);
                BitConverter.TryWriteBytes(_replyHdr.AsSpan(6, 2), (ushort)0);
                BitConverter.TryWriteBytes(_replyHdr.AsSpan(8, 4), (uint)length);
                s.Write(_replyHdr, 0, 12);
                s.Write(reply, 0, length);
                s.Flush();
            }
            catch
            {
                CloseClient();
            }
        }

        public void Dispose()
        {
            CloseClient();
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
            if (read <= 0) return false;
            offset += read;
        }
        return true;
    }

    private static bool ReadExactStream(Stream stream, byte[] buffer, int count)
    {
        int offset = 0;
        while (offset < count)
        {
            int read = stream.Read(buffer, offset, count - offset);
            if (read <= 0) return false;
            offset += read;
        }
        return true;
    }

    private static void StartWatchdog(
        CancellationTokenSource shutdownCts,
        bool allowStdinWatch = true)
    {
        int parentPid = 0;
        _ = int.TryParse(Environment.GetEnvironmentVariable("STS2RL_PARENT_PID"), out parentPid);
        bool watchStdin = allowStdinWatch && Environment.GetEnvironmentVariable("STS2RL_WATCH_STDIN") == "1";
        if (parentPid <= 0 && !watchStdin) return;

        var exit = new ManualResetEventSlim(false);
        if (parentPid > 0)
        {
            new Thread(() =>
            {
                IntPtr handle = OpenProcess(0x00100000, false, parentPid);
                if (handle == IntPtr.Zero) { exit.Set(); return; }
                try
                {
                    while (!exit.IsSet)
                    {
                        uint w = WaitForSingleObject(handle, 200);
                        if (w == 0 || w != 0x00000102) { exit.Set(); return; }
                    }
                }
                finally { CloseHandle(handle); }
            }) { IsBackground = true, Name = "Sts2Rl.ParentWatch" }.Start();
        }
        if (watchStdin)
        {
            new Thread(() =>
            {
                try { using Stream stdin = Console.OpenStandardInput(); _ = stdin.ReadByte(); }
                catch { }
                exit.Set();
            }) { IsBackground = true, Name = "Sts2Rl.StdinWatch" }.Start();
        }
        new Thread(() =>
        {
            exit.Wait();
            shutdownCts.Cancel();
            Thread.Sleep(500);
            Environment.Exit(0);
        }) { IsBackground = true, Name = "Sts2Rl.Watchdog" }.Start();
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
