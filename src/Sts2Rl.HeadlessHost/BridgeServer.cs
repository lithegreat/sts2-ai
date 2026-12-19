using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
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
            FeatureSequence seq = FeatureExtractor.Extract(proj.Snapshot);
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
    // S2RL v3 TCP Server Mode (drop-in replacement for Godot BridgeMod)
    // -------------------------------------------------------------------------

    private sealed class PendingCommand
    {
        public byte[] Payload = Array.Empty<byte>();
        public TaskCompletionSource<byte[]> Reply = new(TaskCreationOptions.RunContinuationsAsynchronously);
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
        var queue = new BlockingCollection<PendingCommand>();
        var shutdownCts = new CancellationTokenSource();

        StartWatchdog(shutdownCts, queue, allowStdinWatch: !useStdio);

        return HostSession.Run(CreateHostOptions(strict), session =>
        {
            session.Registry.SetCanonicalCardClasses(projector.CanonicalCardClasses, "sts2rl:v3-card-token");

            if (useStdio)
            {
                var ioThread = new Thread(() => StdioLoop(rawStdin!, rawStdout!, queue, shutdownCts))
                {
                    IsBackground = true,
                    Name = "Sts2Rl.HeadlessStdio"
                };
                ioThread.Start();

                var stdioController = new ServeController(session, vocab, projector, queue, 0, shutdownCts);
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

            var acceptThread = new Thread(() => AcceptLoop(listener, queue, shutdownCts.Token))
            {
                IsBackground = true,
                Name = "Sts2Rl.HeadlessIpc"
            };
            acceptThread.Start();

            var controller = new ServeController(session, vocab, projector, queue, port, shutdownCts);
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
        private readonly BlockingCollection<PendingCommand> _queue;
        private readonly int _port;
        private readonly CancellationTokenSource _shutdownCts;

        private bool _compactObsHash;
        private bool _autoSkipForced = true;
        private bool _nonInteractive = true;
        private uint _stepsExecuted;
        private HeadlessProjection? _lastProjection;
        private PendingCommand? _pendingTransitionReply;
        private PendingCommand? _queuedResetDuringEpisode;
        private bool _shutdownRequested;

        public ServeController(
            HostSession session,
            VocabTable vocab,
            HeadlessProjector projector,
            BlockingCollection<PendingCommand> queue,
            int port,
            CancellationTokenSource shutdownCts)
        {
            _session = session;
            _vocab = vocab;
            _projector = projector;
            _queue = queue;
            _port = port;
            _shutdownCts = shutdownCts;
        }

        public void RunEngineLoop()
        {
            while (!_shutdownRequested && !_shutdownCts.IsCancellationRequested)
            {
                PendingCommand cmd;
                if (_queuedResetDuringEpisode != null)
                {
                    cmd = _queuedResetDuringEpisode;
                    _queuedResetDuringEpisode = null;
                }
                else
                {
                    try
                    {
                        cmd = _queue.Take(_shutdownCts.Token);
                    }
                    catch (OperationCanceledException)
                    {
                        break;
                    }
                }

                if (cmd.Payload.Length == 0)
                {
                    cmd.Reply.TrySetResult(ErrorReply("empty payload"));
                    continue;
                }

                byte opcode = cmd.Payload[0];
                switch (opcode)
                {
                    case 1: // PING
                        cmd.Reply.TrySetResult(TextReply(
                            $"pid={Environment.ProcessId} protocol={ProtocolVersion} vocab={_vocab.VocabSize} startup_done=1 main_menu=1 port={_port} backend=headless_host",
                            0));
                        break;
                    case 2: // SHUTDOWN_GRACEFUL
                        _shutdownRequested = true;
                        cmd.Reply.TrySetResult(TextReply("shutting_down", 0));
                        _shutdownCts.Cancel();
                        break;
                    case 5: // SET_OPTIONS
                        HandleSetOptions(cmd);
                        break;
                    case 10: // RESET_RUN
                        RunSingleEpisodeForReset(cmd);
                        break;
                    case 11: // GET_OBSERVATION
                        if (_lastProjection != null)
                        {
                            cmd.Reply.TrySetResult(BuildTransitionReply(_lastProjection));
                        }
                        else
                        {
                            cmd.Reply.TrySetResult(ErrorReply("no active episode"));
                        }
                        break;
                    case 12: // STEP_ACTION outside active episode
                        if (_lastProjection != null && _lastProjection.IsRunOver)
                        {
                            cmd.Reply.TrySetResult(BuildTransitionReply(_lastProjection));
                        }
                        else
                        {
                            cmd.Reply.TrySetResult(ErrorReply("no active episode to step"));
                        }
                        break;
                    default:
                        cmd.Reply.TrySetResult(ErrorReply($"unsupported opcode {opcode} in headless_host"));
                        break;
                }
            }
        }

        private void HandleSetOptions(PendingCommand cmd)
        {
            if (cmd.Payload.Length < 3)
            {
                cmd.Reply.TrySetResult(ErrorReply("SET_OPTIONS payload too short"));
                return;
            }
            _nonInteractive = cmd.Payload[1] != 0;
            byte flags = cmd.Payload.Length >= 4 ? cmd.Payload[3] : (byte)0;
            _compactObsHash = (flags & 1) != 0;
            _autoSkipForced = _nonInteractive && ((flags & 2) == 0);
            cmd.Reply.TrySetResult(TextReply("options_set", 0));
        }

        private void RunSingleEpisodeForReset(PendingCommand resetCmd)
        {
            byte[] payload = resetCmd.Payload;
            if (payload.Length < 7)
            {
                resetCmd.Reply.TrySetResult(ErrorReply("RESET_RUN payload too short"));
                return;
            }
            int pos = 1;
            int charLen = BitConverter.ToUInt16(payload, pos);
            pos += 2;
            if (charLen <= 0 || pos + charLen + 4 > payload.Length)
            {
                resetCmd.Reply.TrySetResult(ErrorReply("RESET_RUN invalid character length"));
                return;
            }
            string charKey = Encoding.UTF8.GetString(payload, pos, charLen).Trim().ToUpperInvariant();
            pos += charLen;
            byte ascension = payload[pos++];
            pos++; // mode (unused in full-run headless host)
            int seedLen = BitConverter.ToUInt16(payload, pos);
            pos += 2;
            if (seedLen <= 0 || pos + seedLen > payload.Length)
            {
                resetCmd.Reply.TrySetResult(ErrorReply("RESET_RUN invalid seed length"));
                return;
            }
            string seed = Encoding.UTF8.GetString(payload, pos, seedLen);

            _stepsExecuted = 0;
            _lastProjection = null;
            _projector.ResetEpisodeTracking();
            _pendingTransitionReply = resetCmd;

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
            if (_pendingTransitionReply != null)
            {
                PendingCommand orphan = _pendingTransitionReply;
                _pendingTransitionReply = null;
                if (_lastProjection != null)
                {
                    orphan.Reply.TrySetResult(BuildTransitionReply(_lastProjection));
                }
                else
                {
                    string reason = res.Abort != null
                        ? $"episode aborted ({res.Abort.Reason}: {res.Abort.Detail} {res.Abort.Message})"
                        : $"episode ended ({res.Outcome}) without observation";
                    orphan.Reply.TrySetResult(ErrorReply(reason));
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
            if (_pendingTransitionReply != null)
            {
                PendingCommand pending = _pendingTransitionReply;
                _pendingTransitionReply = null;
                pending.Reply.TrySetResult(BuildTransitionReply(terminal));
            }
        }

        public int Decide(Decision decision)
        {
            HeadlessProjection proj = _projector.ProjectDecision(decision.Episode, decision);
            _lastProjection = proj;

            if (_pendingTransitionReply != null)
            {
                PendingCommand pending = _pendingTransitionReply;
                _pendingTransitionReply = null;
                pending.Reply.TrySetResult(BuildTransitionReply(proj));
            }

            while (true)
            {
                PendingCommand cmd;
                try
                {
                    cmd = _queue.Take(_shutdownCts.Token);
                }
                catch (OperationCanceledException)
                {
                    _shutdownRequested = true;
                    throw new PolicyStopException("shutdown");
                }

                if (cmd.Payload.Length == 0)
                {
                    cmd.Reply.TrySetResult(ErrorReply("empty payload"));
                    continue;
                }

                byte opcode = cmd.Payload[0];
                switch (opcode)
                {
                    case 1: // PING
                        cmd.Reply.TrySetResult(TextReply(
                            $"pid={Environment.ProcessId} protocol={ProtocolVersion} vocab={_vocab.VocabSize} startup_done=1 main_menu=0 port={_port} backend=headless_host",
                            0));
                        break;
                    case 2: // SHUTDOWN_GRACEFUL
                        _shutdownRequested = true;
                        cmd.Reply.TrySetResult(TextReply("shutting_down", 0));
                        _shutdownCts.Cancel();
                        throw new PolicyStopException("shutdown");
                    case 5: // SET_OPTIONS
                        HandleSetOptions(cmd);
                        break;
                    case 10: // RESET_RUN while mid-episode -> abort current episode and immediately run new one
                        _queuedResetDuringEpisode = cmd;
                        throw new PolicyStopException("reset_requested");
                    case 11: // GET_OBSERVATION
                        cmd.Reply.TrySetResult(BuildTransitionReply(proj));
                        break;
                    case 12: // STEP_ACTION [action_id:u16]
                    {
                        if (cmd.Payload.Length < 3)
                        {
                            cmd.Reply.TrySetResult(ErrorReply("STEP_ACTION payload too short"));
                            continue;
                        }
                        int actionId = BitConverter.ToUInt16(cmd.Payload, 1);
                        if (actionId < 0 || actionId >= ActionSpace.ActionCount || !proj.AuthoritativeActionMask[actionId])
                        {
                            cmd.Reply.TrySetResult(ErrorReply($"illegal action {actionId} on {proj.Snapshot.Summary.ScreenKind}"));
                            continue;
                        }
                        int choiceIdx = proj.ActionIdToChoiceIndex[actionId];
                        _projector.NotifyChoiceExecuted(decision, choiceIdx);
                        _stepsExecuted++;
                        _pendingTransitionReply = cmd;
                        return choiceIdx;
                    }
                    default:
                        cmd.Reply.TrySetResult(ErrorReply($"unsupported opcode {opcode}"));
                        break;
                }
            }
        }

        private byte[] BuildTransitionReply(HeadlessProjection state)
        {
            byte[] maskBytes = ActionSpace.PackMask(state.AuthoritativeActionMask);
            FeatureSequence seq = FeatureExtractor.Extract(state.Snapshot);
            byte[] featBytes = PackFastFeatures(seq, state.Snapshot.Summary.ActIndex);
            byte[] obsFrame = _compactObsHash
                ? ComputeCompactObsHash(state, maskBytes, featBytes)
                : ObservationEncoder.Encode(state.Snapshot);

            byte flags = 16 | 32; // HAS_PRECOMPUTED_FEATURES | HAS_TELEMETRY_EXT
            if (state.IsDecisionReady) flags |= 1;
            if (state.IsRunOver) flags |= 2;
            if (state.InCombat) flags |= 4;
            if (_nonInteractive) flags |= 8;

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

    private static byte[] ComputeCompactObsHash(HeadlessProjection state, byte[] maskBytes, byte[] featBytes)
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
        for (int i = 0; i < featBytes.Length; i++) { h ^= featBytes[i]; h *= prime; }
        byte[] digest = new byte[8];
        BitConverter.TryWriteBytes(digest, h);
        return digest;
    }

    private static byte[] PackFastFeatures(FeatureSequence seq, byte actIndex)
    {
        int n = seq.TokenCount;
        int totalBytes = 4 + n * FeatureSequence.FeatureDim * 4 + n * 4 + n * 6 + 212;
        byte[] buf = new byte[totalBytes];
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
        return buf;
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

    private static void AcceptLoop(TcpListener listener, BlockingCollection<PendingCommand> queue, CancellationToken ct)
    {
        while (!ct.IsCancellationRequested)
        {
            TcpClient client;
            try
            {
                client = listener.AcceptTcpClient();
            }
            catch
            {
                return;
            }
            var t = new Thread(() => ClientLoop(client, queue, ct)) { IsBackground = true, Name = "Sts2Rl.HeadlessClient" };
            t.Start();
        }
    }

    private static void ClientLoop(TcpClient client, BlockingCollection<PendingCommand> queue, CancellationToken ct)
    {
        using (client)
        {
            try
            {
                client.NoDelay = true;
                NetworkStream stream = client.GetStream();
                byte[] header = new byte[12];
                while (!ct.IsCancellationRequested)
                {
                    if (!ReadExact(stream, header, 12, -1)) return;
                    uint magic = BitConverter.ToUInt32(header, 0);
                    ushort version = BitConverter.ToUInt16(header, 4);
                    ushort flags = BitConverter.ToUInt16(header, 6);
                    uint payloadLen = BitConverter.ToUInt32(header, 8);
                    if (magic != FrameMagic || version != ProtocolVersion || flags != 0 || payloadLen == 0 || payloadLen > 1_048_576)
                    {
                        return;
                    }
                    byte[] payload = new byte[payloadLen];
                    if (!ReadExact(stream, payload, payload.Length, 10_000)) return;
                    var pending = new PendingCommand { Payload = payload };
                    queue.Add(pending, ct);
                    if (!pending.Reply.Task.Wait(120_000, ct)) return;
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
            catch
            {
                // Client disconnected or server shutting down.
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
            if (read <= 0) return false;
            offset += read;
        }
        return true;
    }

    private static void StdioLoop(
        Stream stdin,
        Stream stdout,
        BlockingCollection<PendingCommand> queue,
        CancellationTokenSource shutdownCts)
    {
        CancellationToken ct = shutdownCts.Token;
        byte[] header = new byte[12];
        byte[] replyHeader = new byte[12];
        try
        {
            while (!ct.IsCancellationRequested)
            {
                if (!ReadExactStream(stdin, header, 12)) break;
                uint magic = BitConverter.ToUInt32(header, 0);
                ushort version = BitConverter.ToUInt16(header, 4);
                ushort flags = BitConverter.ToUInt16(header, 6);
                uint payloadLen = BitConverter.ToUInt32(header, 8);
                if (magic != FrameMagic || version != ProtocolVersion || flags != 0 || payloadLen == 0 || payloadLen > 1_048_576)
                {
                    break;
                }
                byte[] payload = new byte[payloadLen];
                if (!ReadExactStream(stdin, payload, payload.Length)) break;
                var pending = new PendingCommand { Payload = payload };
                queue.Add(pending, ct);
                if (!pending.Reply.Task.Wait(120_000, ct)) break;
                byte[] reply = pending.Reply.Task.Result;
                BitConverter.GetBytes(FrameMagic).CopyTo(replyHeader, 0);
                BitConverter.GetBytes(ProtocolVersion).CopyTo(replyHeader, 4);
                BitConverter.GetBytes((ushort)0).CopyTo(replyHeader, 6);
                BitConverter.GetBytes((uint)reply.Length).CopyTo(replyHeader, 8);
                stdout.Write(replyHeader, 0, replyHeader.Length);
                stdout.Write(reply, 0, reply.Length);
                stdout.Flush();
            }
        }
        catch
        {
            // Pipe closed or shutting down.
        }
        finally
        {
            shutdownCts.Cancel();
        }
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
        BlockingCollection<PendingCommand> queue,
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
