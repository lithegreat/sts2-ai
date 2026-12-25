using System;
using SpireAdvisor.Game;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Vocab;

namespace SpireAdvisor.Advisor;

/// <summary>
/// Pure in-memory observation encoder (MIT HostSrc) with zero direct filesystem access.
/// Vocab and optional English localization JSON are supplied from ModStorage by the host mod.
/// </summary>
public sealed class FrameSource
{
    public const int ResetFlags = 795;

    public const int SupportedResetFlagsMask =
        0x3F
        | ResetFlag.Forecast
        | ResetFlag.Calc
        | ResetFlag.KnownDrawPositions
        | ResetFlag.StructuredRefs
        | ResetFlag.PublicInputsV2
        | ResetFlag.CalcTainted
        | ResetFlag.CalcWitheringPresence
        | ResetFlag.CalcSteamEruption
        | ResetFlag.CalcFoolDoubleBlock
        | ResetFlag.CalcFoolStretchOnce
        | ResetFlag.CalcReplayPowers
        | ResetFlag.CalcOnceModifiers
        | ResetFlag.CalcBlockAndLethalGuards
        | ResetFlag.CalcNecroRegentTruth
        | ResetFlag.CalcClassTruthMisc
        | ResetFlag.Calc4Truth
        | ResetFlag.Calc5Truth
        | ResetFlag.Calc6Truth
        | ResetFlag.Calc6r6Truth;

    public readonly VocabSet Vocab;
    public readonly int CatalogHash;
    public readonly ObsEncoder Encoder;
    public readonly ObsEncoder ClassProvider;
    public int CurrentResetFlags { get; private set; } = ResetFlags;
    public int EffectiveResetFlags { get; private set; } = ResetFlags;

    public FrameSource(string vocabJson, int catalogHash, string? engLocJson = null, int resetFlags = ResetFlags)
    {
        Vocab = VocabSet.FromJson(CanonicalJson.Parse(vocabJson));
        CatalogHash = catalogHash;

        if (!string.IsNullOrWhiteSpace(engLocJson))
        {
            int entries = LocText.LoadEnglishBaselineJson(engLocJson);
            Log.Info($"LocText loaded {entries} English baseline entries from ModStorage");
        }

        Templates tpl = new Templates();
        CurrentResetFlags = resetFlags;
        EffectiveResetFlags = SanitizeResetFlags(resetFlags);
        Encoder = new ObsEncoder(Vocab, tpl)
        {
            CatalogHash = CatalogHash,
            Options = EncoderOptions.FromResetFlags(EffectiveResetFlags, 0, -1)
        };
        ClassProvider = new ObsEncoder(Vocab, tpl) { CatalogHash = CatalogHash };
    }

    public static int SanitizeResetFlags(int flags)
    {
        flags &= SupportedResetFlagsMask;
        if (!DrawKnowledgeTracker.IsFullyInstalled)
        {
            flags &= ~ResetFlag.KnownDrawPositions;
        }
        return flags;
    }

    public bool SetResetFlags(int flags)
    {
        if (flags <= 0 || flags == CurrentResetFlags)
        {
            return false;
        }
        CurrentResetFlags = flags;
        EffectiveResetFlags = SanitizeResetFlags(flags);
        Encoder.Options = EncoderOptions.FromResetFlags(EffectiveResetFlags, 0, -1);
        return true;
    }

    public byte[] Encode(Decision d, int episodeId, int stepId, int autoSteps)
    {
        if (!DrawKnowledgeTracker.IsFullyInstalled)
        {
            Encoder.Options.KnownDrawPositions = false;
            d.Episode?.DrawKnowledge.Clear();
        }
        // Teammates' hands, unordered draw piles, and discard piles are UI-visible in STS2 co-op,
        // so TEAM view (ViewMode = 0, ViewSeat = -1) is strictly fair-play in both solo and multiplayer.
        Encoder.Options.ViewMode = 0;
        Encoder.Options.ViewSeat = -1;
        Vocab.UnknownCards.Clear();
        using (PreviewCloneGuard.Enter(d))
        {
            Encoder.EncodeDecision(d, episodeId, stepId, autoSteps);
        }
        return Encoder.Payload.ToArray();
    }

    public static ulong ContentHash(byte[] frame)
    {
        ulong h = 14695981039346656037UL;
        for (int i = 0; i < frame.Length; i++)
        {
            int word = i >> 2;
            if (word == Hd.EpisodeId || word == Hd.StepId || word == Hd.AutoSteps || word == Hd.HostUs)
            {
                continue;
            }
            h ^= frame[i];
            h *= 1099511628211UL;
        }
        return h;
    }
}
