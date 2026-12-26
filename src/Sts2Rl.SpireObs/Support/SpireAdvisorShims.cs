using System;
using System.Collections.Generic;
using System.Reflection;
using Godot;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireHost.Driver;

namespace SpireAdvisor
{
    /// <summary>
    /// Thin bridge connecting PlayerAiMod to upstream SpireAdvisor hooks compiled directly from third_party/spire-advisor.
    /// </summary>
    public static class SpireObsBridge
    {
        public static Func<RunContext?>? RunContextProvider { get; set; }

        private static readonly FieldInfo? IntentActedField =
            typeof(IntentTracker).GetField("_acted", BindingFlags.NonPublic | BindingFlags.Static);
        private static readonly FieldInfo? IntentStateField =
            typeof(IntentTracker).GetField("_state", BindingFlags.NonPublic | BindingFlags.Static);
        private static readonly FieldInfo? IntentRoundField =
            typeof(IntentTracker).GetField("_round", BindingFlags.NonPublic | BindingFlags.Static);

        public static void ClearIntentTracker()
        {
            if (IntentActedField?.GetValue(null) is List<Creature> acted)
            {
                acted.Clear();
            }
            IntentStateField?.SetValue(null, null);
            IntentRoundField?.SetValue(null, -1);
        }

        public static bool CardHasSly(CardModel card) =>
            card.Keywords.Contains(CardKeyword.Sly) || card.HasSingleTurnSly;

        public static Decision BuildCardRewardPreInferDecision(
            CardReward reward,
            IReadOnlyList<CardCreationResult> seenOptions,
            IReadOnlyList<CardRewardAlternative> seenAlternatives,
            RunContext episode,
            int localSeat)
        {
            var preDecision = new Decision();
            var preCtx = new CardRewardContext();
            var exposed = new List<CardRewardAlternative>(seenAlternatives.Count);
            RoomDecisions.CardReward(reward, seenOptions, seenAlternatives, preCtx, exposed, preDecision, localSeat);
            preDecision.Episode = episode;
            preDecision.Seal(allowAbandon: false);
            return preDecision;
        }
    }

    internal static class Entry
    {
        internal sealed class LoopBridge
        {
            public RunContext? CurrentRunContext => SpireObsBridge.RunContextProvider?.Invoke();
            public RunContext? CurrentRunContextFromHook => SpireObsBridge.RunContextProvider?.Invoke();
        }

        public static LoopBridge Loop { get; } = new();
    }

    internal static class Log
    {
        public static void Info(string msg) => GD.Print($"[Sts2AiAutoPlay/SpireObs] {msg}");
        public static void Warn(string msg) => GD.Print($"[Sts2AiAutoPlay/SpireObs][WARN] {msg}");
        public static void Error(string msg) => GD.PrintErr($"[Sts2AiAutoPlay/SpireObs][ERR] {msg}");
    }
}

namespace SpireHost.Engine
{
    /// <summary>
    /// Zero-overhead no-op profiler stub (replaces native clock_gettime / Process / File profiler).
    /// </summary>
    internal static class HostProfile
    {
        public static bool On => false;
        public static string[]? EncNames;
        public static void EncLapStart() { }
        public static void EncLap(int section) { }
    }
}

namespace SpireHost.Boot
{
    internal static class GameAssemblies
    {
        public const string PinnedVersion = "v0.114.0";
    }
}
