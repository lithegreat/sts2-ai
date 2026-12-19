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
internal static class BridgeServer
{
    private const uint FrameMagic = 0x4C523253; // "S2RL" little endian
    private const ushort ProtocolVersion = ObservationEncoder.ProtocolVersion; // 3

    private static HostOptions CreateHostOptions(bool strict)
    {
        var opts = new HostOptions
        {
            Strict = strict
        };
        opts.Boot.GameLog = "off";
        opts.Modules.Add(new FidelityModule());
        opts.Modules.Add(new CombatModule());
        opts.Modules.Add(new RoomsModule());
        opts.Modules.Add(new EventsModule());
        return opts;
    }

    public static int RunBenchmark(
        string vocabPath,
        int episodes,
        string character,
        int ascension,
        int seedStart,
        bool strict)
    {
        VocabTable vocab = VocabTable.LoadFromFile(vocabPath);
        var projector = new HeadlessProjector(vocab);

        return HostSession.Run(CreateHostOptions(strict), session =>
        {
            session.Registry.SetCanonicalCardClasses(projector.CanonicalCardClasses, "sts2rl:v3-card-token");

            long totalDecisions = 0;
            int wins = 0;
            int losses = 0;
            int aborts = 0;
            int truncated = 0;
            int maxFloor = 0;
            double floorSum = 0;
            var sw = Stopwatch.StartNew();

            for (int ep = 0; ep < episodes; ep++)
            {
                string seed = (seedStart + ep).ToString(CultureInfo.InvariantCulture);
                var spec = new EpisodeSpec
                {
                    Seed = seed,
                    Characters = new[] { character.Trim().ToUpperInvariant() },
                    Ascension = Math.Clamp(ascension, 0, 10),
                };
                var epOpts = new EpisodeOptions
                {
                    AutoSingle = true,
                    AutoGold = true,
                    AllowAbandon = false,
                    MaxPolicyDecisions = 2000,
                };
                var rng = new Random(seedStart + ep * 1337 + 7);
                var policy = new BenchPolicy(projector, rng, () => { totalDecisions++; });
                EpisodeResult res = session.RunEpisode(spec, policy, epOpts);
                switch (res.Outcome)
                {
                    case EpisodeOutcome.Win: wins++; break;
                    case EpisodeOutcome.Loss: losses++; break;
                    case EpisodeOutcome.Truncated: truncated++; break;
                    default:
                        aborts++;
                        Console.Error.WriteLine($"[BENCH ABORT] ep={ep} seed={seed} reason={res.Abort?.Reason} detail={res.Abort?.Detail} msg={res.Abort?.Message}");
                        break;
                }
                int floor = res.TotalFloor;
                floorSum += floor;
                if (floor > maxFloor) maxFloor = floor;
            }

            sw.Stop();
            double sec = Math.Max(sw.Elapsed.TotalSeconds, 1e-6);
            double sps = totalDecisions / sec;
            double ramMb = Process.GetCurrentProcess().WorkingSet64 / (1024.0 * 1024.0);
            Console.WriteLine(
                $"BENCH_DONE episodes={episodes} wins={wins} losses={losses} trunc={truncated} aborts={aborts} " +
                $"decisions={totalDecisions} elapsed={sec:F2}s sps={sps:F1} " +
                $"mean_floor={floorSum / episodes:F2} max_floor={maxFloor} ram_mb={ramMb:F1} strict={strict}");
            return aborts > 0 ? 1 : 0;
        });
    }

    private sealed class BenchPolicy : IPolicy
    {
        private readonly HeadlessProjector _projector;
        private readonly Random _rng;
        private readonly Action _onStep;

        public BenchPolicy(HeadlessProjector projector, Random rng, Action onStep)
        {
            _projector = projector;
            _rng = rng;
            _onStep = onStep;
        }

        public int Decide(Decision decision)
        {
            HeadlessProjection proj = _projector.ProjectDecision(decision.Episode, decision);
            FeatureSequence seq = FeatureExtractor.ExtractReusable(proj.Snapshot);
            _ = seq.TokenCount;
            _onStep();

            var legalActions = new System.Collections.Generic.List<int>(16);
            for (int i = 0; i < proj.AuthoritativeActionMask.Length; i++)
            {
                if (proj.AuthoritativeActionMask[i])
                {
                    legalActions.Add(i);
                }
            }
            int chosenActionId = legalActions[_rng.Next(legalActions.Count)];
            return proj.ActionIdToChoiceIndex[chosenActionId];
        }
    }

    // -------------------------------------------------------------------------
    // S2RL v3 Zero-Hop Synchronous Server Mode (TCP or Stdio, zero LOH per step)
    // -------------------------------------------------------------------------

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

    public static int RunServe(string vocabPath, bool strict, bool useStdio = false)
    {
        Stream? rawStdin = null;
        Stream? rawStdout = null;
        if (useStdio)
        {
            rawStdin = Console.OpenStandardInput();
            rawStdout = Console.OpenStandardOutput();
            Console.SetOut(Console.Error);
        }

        VocabTable vocab = VocabTable.LoadFromFile(vocabPath);
        var projector = new HeadlessProjector(vocab);
        var shutdownCts = new CancellationTokenSource();

        StartWatchdog(shutdownCts, allowStdinWatch: !useStdio);

        return HostSession.Run(CreateHostOptions(strict), session =>
        {
            session.Registry.SetCanonicalCardClasses(projector.CanonicalCardClasses, "sts2rl:v3-card-token");

            if (useStdio)
            {
                using var transport = new StdioFrameTransport(rawStdin!, rawStdout!, shutdownCts.Token);
                var stdioController = new ServeController(session, vocab, projector, transport, 0, shutdownCts);
                stdioController.RunEngineLoop();
                return 0;
            }

            var listener = new TcpListener(IPAddress.Loopback, 0);
            listener.Start(1);
            int port = ((IPEndPoint)listener.LocalEndpoint).Port;
            string portFile = Environment.GetEnvironmentVariable("STS2RL_BRIDGE_PORT_FILE")
                ?? Path.Combine(AppContext.BaseDirectory, "sts2rl_bridge.port");
            Directory.CreateDirectory(Path.GetDirectoryName(portFile)!);
            File.WriteAllText(portFile, port.ToString(CultureInfo.InvariantCulture), new UTF8Encoding(false));

            using var reg = shutdownCts.Token.Register(() => { try { listener.Stop(); } catch { } });
            using var tcpTransport = new TcpFrameTransport(listener, shutdownCts.Token);
            var controller = new ServeController(session, vocab, projector, tcpTransport, port, shutdownCts);
            try
            {
                controller.RunEngineLoop();
            }
            finally
            {
                try { listener.Stop(); } catch { }
            }
            return 0;
        });
    }

    private sealed class ServeController : IPolicy, IEpisodeObserver
    {
        private readonly HostSession _session;
        private readonly VocabTable _vocab;
        private readonly HeadlessProjector _projector;
        private readonly IFrameTransport _transport;
        private readonly int _port;
        private readonly CancellationTokenSource _shutdownCts;

        private bool _compactObsHash;
        private bool _autoSkipForced = true;
        private bool _nonInteractive = true;
        private uint _stepsExecuted;
        private HeadlessProjection? _lastProjection;
        private bool _hasPendingTransitionReply;
        private byte[]? _queuedResetPayload;
        private bool _shutdownRequested;

        // Reusable per-worker scratch buffers (eliminates per-step MemoryStream & LOH byte[] churn).
        private byte[] _featBuf = new byte[65536];
        private byte[] _replyBuf = new byte[65536];
        private readonly byte[] _compactHashBuf = new byte[8];

        public ServeController(
            HostSession session,
            VocabTable vocab,
            HeadlessProjector projector,
            IFrameTransport transport,
            int port,
            CancellationTokenSource shutdownCts)
        {
            _session = session;
            _vocab = vocab;
            _projector = projector;
            _transport = transport;
            _port = port;
            _shutdownCts = shutdownCts;
        }

        private void SendText(string text, byte status = 0)
        {
            byte[] reply = TextReply(text, status);
            _transport.WriteReply(reply, reply.Length);
        }

        private void SendError(string text) => SendText(text, 1);

        private void SendTransition(HeadlessProjection state)
        {
            int len = BuildTransitionReplyInto(state);
            _transport.WriteReply(_replyBuf, len);
        }

        public void RunEngineLoop()
        {
            while (!_shutdownRequested && !_shutdownCts.IsCancellationRequested)
            {
                byte[] payload;
                int payloadLen;
                if (_queuedResetPayload != null)
                {
                    payload = _queuedResetPayload;
                    payloadLen = payload.Length;
                    _queuedResetPayload = null;
                }
                else
                {
                    if (!_transport.TryReadCommand(out payload, out payloadLen))
                    {
                        break;
                    }
                }

                if (payloadLen == 0)
                {
                    SendError("empty payload");
                    continue;
                }

                byte opcode = payload[0];
                switch (opcode)
                {
                    case 1: // PING
                        SendText(
                            $"pid={Environment.ProcessId} protocol={ProtocolVersion} vocab={_vocab.VocabSize} startup_done=1 main_menu=1 port={_port} backend=headless_host",
                            0);
                        break;
                    case 2: // SHUTDOWN_GRACEFUL
                        _shutdownRequested = true;
                        SendText("shutting_down", 0);
                        _shutdownCts.Cancel();
                        break;
                    case 5: // SET_OPTIONS
                        HandleSetOptions(payload, payloadLen);
                        break;
                    case 10: // RESET_RUN
                        RunSingleEpisodeForReset(payload, payloadLen);
                        break;
                    case 11: // GET_OBSERVATION
                        if (_lastProjection != null)
                        {
                            SendTransition(_lastProjection);
                        }
                        else
                        {
                            SendError("no active episode");
                        }
                        break;
                    case 12: // STEP_ACTION outside active episode
                        if (_lastProjection != null && _lastProjection.IsRunOver)
                        {
                            SendTransition(_lastProjection);
                        }
                        else
                        {
                            SendError("no active episode to step");
                        }
                        break;
                    default:
                        SendError($"unsupported opcode {opcode} in headless_host");
                        break;
                }
            }
        }

        private void HandleSetOptions(byte[] payload, int payloadLen)
        {
            if (payloadLen < 3)
            {
                SendError("SET_OPTIONS payload too short");
                return;
            }
            _nonInteractive = payload[1] != 0;
            byte flags = payloadLen >= 4 ? payload[3] : (byte)0;
            _compactObsHash = (flags & 1) != 0;
            _autoSkipForced = _nonInteractive && ((flags & 2) == 0);
            SendText("options_set", 0);
        }

        private void RunSingleEpisodeForReset(byte[] payload, int payloadLen)
        {
            if (payloadLen < 7)
            {
                SendError("RESET_RUN payload too short");
                return;
            }
            int pos = 1;
            int charLen = BitConverter.ToUInt16(payload, pos);
            pos += 2;
            if (charLen <= 0 || pos + charLen + 4 > payloadLen)
            {
                SendError("RESET_RUN invalid character length");
                return;
            }
            string charKey = Encoding.UTF8.GetString(payload, pos, charLen).Trim().ToUpperInvariant();
            pos += charLen;
            byte ascension = payload[pos++];
            pos++; // mode (unused in full-run headless host)
            int seedLen = BitConverter.ToUInt16(payload, pos);
            pos += 2;
            if (seedLen <= 0 || pos + seedLen > payloadLen)
            {
                SendError("RESET_RUN invalid seed length");
                return;
            }
            string seed = Encoding.UTF8.GetString(payload, pos, seedLen);

            _stepsExecuted = 0;
            _lastProjection = null;
            _projector.ResetEpisodeTracking();
            _hasPendingTransitionReply = true;

            var spec = new EpisodeSpec
            {
                Seed = seed,
                Characters = new[] { charKey },
                Ascension = Math.Clamp((int)ascension, 0, 10),
            };
            var epOpts = new EpisodeOptions
            {
                AutoSingle = _autoSkipForced,
                AutoGold = _autoSkipForced,
                AllowAbandon = false,
                MaxPolicyDecisions = 0,
            };

            EpisodeResult res = _session.RunEpisode(spec, this, epOpts, this);

            // If episode aborted before reaching any Decide or OnTerminalState, fail cleanly
            // with an Abandoned terminal reply or error so the client never hangs.
            if (_hasPendingTransitionReply)
            {
                _hasPendingTransitionReply = false;
                if (_lastProjection != null)
                {
                    SendTransition(_lastProjection);
                }
                else
                {
                    string reason = res.Abort != null
                        ? $"episode aborted ({res.Abort.Reason}: {res.Abort.Detail} {res.Abort.Message})"
                        : $"episode ended ({res.Outcome}) without observation";
                    SendError(reason);
                }
            }
        }

        public void OnEpisodeStart(RunContext ctx) { }
        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) { }
        public void OnEpisodeEnd(EpisodeResult result) { }

        public void OnTerminalState(RunContext ctx, EpisodeResult provisional)
        {
            HeadlessProjection terminal = _projector.ProjectTerminal(ctx, provisional);
            _lastProjection = terminal;
            if (_hasPendingTransitionReply)
            {
                _hasPendingTransitionReply = false;
                SendTransition(terminal);
            }
        }

        public int Decide(Decision decision)
        {
            HeadlessProjection proj = _projector.ProjectDecision(decision.Episode, decision);
            _lastProjection = proj;

            if (_hasPendingTransitionReply)
            {
                _hasPendingTransitionReply = false;
                SendTransition(proj);
            }

            while (true)
            {
                if (!_transport.TryReadCommand(out byte[] payload, out int payloadLen))
                {
                    _shutdownRequested = true;
                    throw new PolicyStopException("shutdown");
                }

                if (payloadLen == 0)
                {
                    SendError("empty payload");
                    continue;
                }

                byte opcode = payload[0];
                switch (opcode)
                {
                    case 1: // PING
                        SendText(
                            $"pid={Environment.ProcessId} protocol={ProtocolVersion} vocab={_vocab.VocabSize} startup_done=1 main_menu=0 port={_port} backend=headless_host",
                            0);
                        break;
                    case 2: // SHUTDOWN_GRACEFUL
                        _shutdownRequested = true;
                        SendText("shutting_down", 0);
                        _shutdownCts.Cancel();
                        throw new PolicyStopException("shutdown");
                    case 5: // SET_OPTIONS
                        HandleSetOptions(payload, payloadLen);
                        break;
                    case 10: // RESET_RUN while mid-episode -> abort current episode and immediately run new one
                    {
                        byte[] copy = new byte[payloadLen];
                        Buffer.BlockCopy(payload, 0, copy, 0, payloadLen);
                        _queuedResetPayload = copy;
                        throw new PolicyStopException("reset_requested");
                    }
                    case 11: // GET_OBSERVATION
                        SendTransition(proj);
                        break;
                    case 12: // STEP_ACTION [action_id:u16]
                    {
                        if (payloadLen < 3)
                        {
                            SendError("STEP_ACTION payload too short");
                            continue;
                        }
                        int actionId = BitConverter.ToUInt16(payload, 1);
                        if (actionId < 0 || actionId >= ActionSpace.ActionCount || !proj.AuthoritativeActionMask[actionId])
                        {
                            SendError($"illegal action {actionId} on {proj.Snapshot.Summary.ScreenKind}");
                            continue;
                        }
                        int choiceIdx = proj.ActionIdToChoiceIndex[actionId];
                        _projector.NotifyChoiceExecuted(decision, choiceIdx, actionId);
                        _stepsExecuted++;
                        _hasPendingTransitionReply = true;
                        return choiceIdx;
                    }
                    default:
                        SendError($"unsupported opcode {opcode}");
                        break;
                }
            }
        }

        private int BuildTransitionReplyInto(HeadlessProjection state)
        {
            byte[] maskBytes = ActionSpace.PackMask(state.AuthoritativeActionMask);
            FeatureSequence seq = FeatureExtractor.ExtractReusable(state.Snapshot);
            int featLen = PackFastFeaturesInto(seq, state.Snapshot.Summary.ActIndex, ref _featBuf);
            byte[] obsFrame;
            if (_compactObsHash)
            {
                ComputeCompactObsHashInto(state, maskBytes, _featBuf, featLen, _compactHashBuf);
                obsFrame = _compactHashBuf;
            }
            else
            {
                obsFrame = ObservationEncoder.Encode(state.Snapshot);
            }

            byte flags = 16 | 32; // HAS_PRECOMPUTED_FEATURES | HAS_TELEMETRY_EXT
            if (state.IsDecisionReady) flags |= 1;
            if (state.IsRunOver) flags |= 2;
            if (state.InCombat) flags |= 4;
            if (_nonInteractive) flags |= 8;

            int totalLen = 30 + maskBytes.Length + 4 + obsFrame.Length + 4 + featLen + 8;
            if (_replyBuf.Length < totalLen)
            {
                _replyBuf = new byte[Math.Max(totalLen, _replyBuf.Length * 2)];
            }

            byte[] buf = _replyBuf;
            int off = 0;
            buf[off++] = 0;
            buf[off++] = flags;
            buf[off++] = (byte)state.Outcome;
            buf[off++] = (byte)state.Snapshot.Summary.ScreenKind;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 4), state.LocalPlayerHp); off += 4;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 4), state.LocalPlayerMaxHp); off += 4;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 4), state.LocalPlayerGold); off += 4;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)Math.Clamp(state.TotalFloor, 0, ushort.MaxValue)); off += 2;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)Math.Clamp(state.AliveEnemies, 0, ushort.MaxValue)); off += 2;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 4), state.TotalEnemyHp); off += 4;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 4), _stepsExecuted); off += 4;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)maskBytes.Length); off += 2;
            Buffer.BlockCopy(maskBytes, 0, buf, off, maskBytes.Length); off += maskBytes.Length;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 4), (uint)obsFrame.Length); off += 4;
            Buffer.BlockCopy(obsFrame, 0, buf, off, obsFrame.Length); off += obsFrame.Length;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 4), (uint)featLen); off += 4;
            Buffer.BlockCopy(_featBuf, 0, buf, off, featLen); off += featLen;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)Math.Clamp(state.DeckSize, 0, ushort.MaxValue)); off += 2;
            BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)Math.Clamp(state.UpgradedCardCount, 0, ushort.MaxValue)); off += 2;
            buf[off++] = (byte)Math.Clamp(state.RelicCount, 0, byte.MaxValue);
            buf[off++] = (byte)Math.Clamp(state.PotionCount, 0, byte.MaxValue);
            buf[off++] = (byte)(state.HasUnclaimedFreeReward ? 1 : 0);
            buf[off++] = 0;
            return off;
        }
    }

    private static void ComputeCompactObsHashInto(
        HeadlessProjection state,
        byte[] maskBytes,
        byte[] featBuf,
        int featLen,
        byte[] dest8)
    {
        ulong h = 14695981039346656037UL;
        const ulong prime = 1099511628211UL;
        static ulong MixU64(ulong acc, ulong v) => (acc ^ v) * 1099511628211UL;

        h = MixU64(h, (ulong)(uint)state.Snapshot.Summary.ScreenKind);
        h = MixU64(h, (ulong)(uint)state.Outcome);
        h = MixU64(h, (ulong)(uint)state.LocalPlayerHp);
        h = MixU64(h, (ulong)(uint)state.LocalPlayerGold);
        h = MixU64(h, (ulong)(uint)state.TotalFloor);
        h = MixU64(h, (ulong)(uint)state.AliveEnemies);
        h = MixU64(h, (ulong)(uint)state.TotalEnemyHp);
        for (int i = 0; i < maskBytes.Length; i++) { h ^= maskBytes[i]; h *= prime; }
        for (int i = 0; i < featLen; i++) { h ^= featBuf[i]; h *= prime; }
        BitConverter.TryWriteBytes(dest8, h);
    }

    private static int PackFastFeaturesInto(FeatureSequence seq, byte actIndex, ref byte[] buf)
    {
        int n = seq.TokenCount;
        int totalBytes = 4 + n * FeatureSequence.FeatureDim * 4 + n * 4 + n * 6 + 212;
        if (buf.Length < totalBytes)
        {
            buf = new byte[Math.Max(totalBytes, buf.Length * 2)];
        }
        int offset = 0;

        buf[offset++] = (byte)(n & 0xFF);
        buf[offset++] = (byte)((n >> 8) & 0xFF);
        buf[offset++] = actIndex;
        buf[offset++] = 0;

        int featByteLen = n * FeatureSequence.FeatureDim * 4;
        Buffer.BlockCopy(seq.TokenFeatures, 0, buf, offset, featByteLen);
        offset += featByteLen;

        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.TokenTypes[i];
        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.OwnerIds[i];
        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.SlotIds[i];
        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.SubtypeIds[i];

        WriteU16Array(buf, ref offset, seq.PrimaryIds, n);
        WriteU16Array(buf, ref offset, seq.SecondaryIds, n);
        WriteU16Array(buf, ref offset, seq.TertiaryIds, n);
        WriteI16Array(buf, ref offset, seq.HandTokenIndices);
        WriteI16Array(buf, ref offset, seq.PotionTokenIndices);
        WriteI16Array(buf, ref offset, seq.EnemyTokenIndices);
        WriteI16Array(buf, ref offset, seq.AllyTokenIndices);
        WriteI16Array(buf, ref offset, seq.OptionTokenIndices);
        return offset;
    }

    private static void WriteU16Array(byte[] buf, ref int offset, int[] src, int n)
    {
        for (int i = 0; i < n; i++)
        {
            ushort v = (ushort)src[i];
            buf[offset++] = (byte)(v & 0xFF);
            buf[offset++] = (byte)((v >> 8) & 0xFF);
        }
    }

    private static void WriteI16Array(byte[] buf, ref int offset, int[] src)
    {
        for (int i = 0; i < src.Length; i++)
        {
            short v = (short)src[i];
            buf[offset++] = (byte)(v & 0xFF);
            buf[offset++] = (byte)((v >> 8) & 0xFF);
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
