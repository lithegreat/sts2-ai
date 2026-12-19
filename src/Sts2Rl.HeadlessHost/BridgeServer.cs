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

}
