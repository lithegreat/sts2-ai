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
    public static int RunBenchmark(
        string vocabPath,
        int episodes,
        string character,
        int ascension,
        int seedStart,
        bool strict)
    {
        VocabTable vocab = VocabTable.LoadFromJson(File.ReadAllText(vocabPath, System.Text.Encoding.UTF8));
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

}
