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
using SpireHost.Obs;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;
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

        VocabTable vocab = VocabTable.LoadFromJson(File.ReadAllText(vocabPath, System.Text.Encoding.UTF8));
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
        private int _episodeId;
        private HeadlessProjection? _lastProjection;
        private bool _hasPendingTransitionReply;
        private byte[]? _queuedResetPayload;
        private bool _shutdownRequested;

        // Optional SpireHost.Obs dual-view encoder for SpireNet teacher distillation (active iff STS2RL_SPIRE_OBS_FLAGS > 0).
        private readonly ObsEncoder? _spireEncoder;
        private bool _hasSpireFrameForLastDecision;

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

            string? rawFlags = Environment.GetEnvironmentVariable("STS2RL_SPIRE_OBS_FLAGS");
            if (!string.IsNullOrWhiteSpace(rawFlags)
                && int.TryParse(rawFlags, NumberStyles.Integer, CultureInfo.InvariantCulture, out int parsedFlags)
                && parsedFlags > 0)
            {
                // Hard POMDP guarantee: never allow ResetFlag bit 10 (HIDDEN) even if requested via env var.
                int safeFlags = parsedFlags & ~(1 << 10);
                string? vocabDir = ResolveSpireVocabDir(Environment.GetEnvironmentVariable("STS2RL_SPIRE_VOCAB_DIR"));
                ObsRuntime.Loaded loaded = ObsRuntime.Load(vocabDir, allowMissingNames: false);
                _spireEncoder = ObsRuntime.NewEncoder(loaded);
                _spireEncoder.Options = EncoderOptions.FromResetFlags(safeFlags, viewMode: 0, viewSeat: -1);
            }
        }

        private static string ResolveSpireVocabDir(string? explicitDir)
        {
            if (!string.IsNullOrWhiteSpace(explicitDir) && Directory.Exists(explicitDir))
            {
                return Path.GetFullPath(explicitDir);
            }
            DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
            for (int depth = 0; depth < 8 && dir != null; depth++, dir = dir.Parent)
            {
                string cand = Path.Combine(dir.FullName, "third_party", "spirenet", "host", "vocab");
                if (File.Exists(Path.Combine(cand, "vocab.json")) && File.Exists(Path.Combine(cand, "catalog.json")))
                {
                    return cand;
                }
            }
            return ObsRuntime.DefaultDir(explicitDir);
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

        public void OnEpisodeStart(RunContext ctx)
        {
            _episodeId++;
            _hasSpireFrameForLastDecision = false;
        }
        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) { }
        public void OnEpisodeEnd(EpisodeResult result) { }

        public void OnTerminalState(RunContext ctx, EpisodeResult provisional)
        {
            _hasSpireFrameForLastDecision = false;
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
            if (_spireEncoder != null)
            {
                _spireEncoder.EncodeDecision(decision, _episodeId, (int)_stepsExecuted, 0);
                _hasSpireFrameForLastDecision = true;
            }
            else
            {
                _hasSpireFrameForLastDecision = false;
            }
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
            int featLen = NativeFeaturePayload.PackFastFeaturesInto(seq, state.Snapshot.Summary.ActIndex, ref _featBuf);
            byte[] obsFrame;
            if (_compactObsHash)
            {
                NativeFeaturePayload.ComputeCompactObsHashInto(state.Snapshot.Summary.ScreenKind, state.Outcome, state.LocalPlayerHp, state.LocalPlayerGold, state.TotalFloor, state.AliveEnemies, state.TotalEnemyHp, maskBytes, _featBuf.AsSpan(0, featLen), _compactHashBuf);
                obsFrame = _compactHashBuf;
            }
            else
            {
                obsFrame = ObservationEncoder.Encode(state.Snapshot);
            }

            bool emitSpire = _spireEncoder != null && _hasSpireFrameForLastDecision && state.IsDecisionReady && !state.IsRunOver;
            ReadOnlySpan<byte> spirePayload = emitSpire ? _spireEncoder!.Payload : ReadOnlySpan<byte>.Empty;
            int pairCount = 0;
            if (emitSpire)
            {
                for (int aid = 0; aid < state.AuthoritativeActionMask.Length; aid++)
                {
                    if (state.AuthoritativeActionMask[aid] && state.ActionIdToChoiceIndex[aid] >= 0)
                    {
                        pairCount++;
                    }
                }
            }

            byte flags = 16 | 32; // HAS_PRECOMPUTED_FEATURES | HAS_TELEMETRY_EXT
            if (state.IsDecisionReady) flags |= 1;
            if (state.IsRunOver) flags |= 2;
            if (state.InCombat) flags |= 4;
            if (_nonInteractive) flags |= 8;
            if (emitSpire) flags |= 64; // HAS_SPIRE_TEACHER_EXT

            int spireExtBytes = emitSpire ? (4 + spirePayload.Length + 2 + pairCount * 4) : 0;
            int totalLen = 30 + maskBytes.Length + 4 + obsFrame.Length + 4 + featLen + 8 + spireExtBytes;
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
            if (emitSpire)
            {
                BitConverter.TryWriteBytes(buf.AsSpan(off, 4), (uint)spirePayload.Length); off += 4;
                spirePayload.CopyTo(buf.AsSpan(off, spirePayload.Length)); off += spirePayload.Length;
                BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)pairCount); off += 2;
                for (int aid = 0; aid < state.AuthoritativeActionMask.Length; aid++)
                {
                    if (state.AuthoritativeActionMask[aid] && state.ActionIdToChoiceIndex[aid] >= 0)
                    {
                        BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)aid); off += 2;
                        BitConverter.TryWriteBytes(buf.AsSpan(off, 2), (ushort)state.ActionIdToChoiceIndex[aid]); off += 2;
                    }
                }
            }
            return off;
        }
    }

}
