using System;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Text;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

public sealed class InferenceResult
{
    public required float[] Logits { get; init; }
    public required float[] Probabilities { get; init; }
    public required float Value { get; init; }
    public required int BestAction { get; init; }
    public bool HasAuxHeads { get; init; }
    public float WinProbability { get; init; } = float.NaN;
    public float PredictedPostHpRatio { get; init; } = float.NaN;
    public float PredictedRemainingFloors { get; init; } = float.NaN;

    public List<(int ActionId, float Probability)> TopActions(int k = 5)
    {
        var list = new List<(int ActionId, float Probability)>(16);
        for (int i = 0; i < Probabilities.Length; i++)
        {
            if (Probabilities[i] > 0f)
            {
                list.Add((i, Probabilities[i]));
            }
        }
        list.Sort((a, b) => b.Probability.CompareTo(a.Probability));
        if (list.Count > k)
        {
            list.RemoveRange(k, list.Count - k);
        }
        return list;
    }
}

/// <summary>
/// Pure-C# .NET 9 SIMD runtime for EntityTokenTransformer (.s2m format).
/// Zero native DLL, Python, PyTorch, or CUDA dependencies.
/// </summary>
public sealed class S2AiModel
{
    private const uint Magic = 0x49413253; // "S2AI" little-endian
    private const uint MinFormatVersion = 1;
    private const uint MaxFormatVersion = 2;

    public int DModel { get; }
    public int NLayers { get; }
    public int NHeads { get; }
    public int HeadDim { get; }
    public int FfnDim { get; }
    public int PointerDim { get; }
    public int FeatureDim { get; }
    public int VocabSize { get; }
    public int NTokenTypes { get; }
    public int NOwnerSlots { get; }
    public int NSlotIds { get; }
    public int NSubtypeIds { get; }
    public bool HasAuxHeads { get; }

    private readonly float[] _featureProjW, _featureProjB;
    private readonly float[] _entityEmbW;
    private readonly float[] _secondaryProjW;
    private readonly float[] _tertiaryProjW;
    private readonly float[] _typeEmbW;
    private readonly float[] _ownerEmbW;
    private readonly float[] _slotEmbW;
    private readonly float[] _subtypeEmbW;

    private readonly BlockWeights[] _blocks;

    private readonly float[] _finalNormW, _finalNormB;
    private readonly float[] _ctxLinearW, _ctxLinearB;
    private readonly float[] _ctxNormW, _ctxNormB;
    private readonly float[] _valueW, _valueB;
    private readonly float[]? _valueBinCenters;
    private readonly float[]? _winProbW, _winProbB;
    private readonly float[]? _postHpW, _postHpB;
    private readonly float[]? _remFloorsW, _remFloorsB;
    private readonly float[] _endTurnW, _endTurnB;
    private readonly float[] _noTargetKeyW, _noTargetKeyB;
    private readonly float[] _enemyTargetKeyW, _enemyTargetKeyB;
    private readonly float[] _allyTargetKeyW, _allyTargetKeyB;
    private readonly float[] _cardQueryW, _cardQueryB;
    private readonly float[] _cardBiasW, _cardBiasB;
    private readonly float[] _potionQueryW, _potionQueryB;
    private readonly float[] _potionBiasW, _potionBiasB;
    private readonly float[] _discardPotionW, _discardPotionB;
    private readonly float[] _optionHeadW, _optionHeadB;

    private readonly float _pointerScale;
    private readonly float _attnScale;

    private sealed class BlockWeights
    {
        public required float[] Norm1W, Norm1B;
        public required float[] QkvW, QkvB;
        public required float[] OutProjW, OutProjB;
        public required float[] Norm2W, Norm2B;
        public required float[] FfnUpW, FfnUpB;
        public required float[] FfnDownW, FfnDownB;
    }

    private S2AiModel(int[] cfg, Dictionary<string, float[]> tensors)
    {
        DModel = cfg[0];
        NLayers = cfg[1];
        NHeads = cfg[2];
        HeadDim = DModel / NHeads;
        FfnDim = cfg[3];
        PointerDim = cfg[4];
        FeatureDim = cfg[5];
        VocabSize = cfg[6];
        NTokenTypes = cfg[7];
        NOwnerSlots = cfg[8];
        NSlotIds = cfg[9];
        NSubtypeIds = cfg[10];

        _pointerScale = 1f / MathF.Sqrt(PointerDim);
        _attnScale = 1f / MathF.Sqrt(HeadDim);

        float[] Get(string name) => tensors.TryGetValue(name, out float[]? arr)
            ? arr
            : throw new InvalidDataException($"Missing tensor '{name}' in .s2m file.");

        _featureProjW = Get("feature_proj.weight");
        _featureProjB = Get("feature_proj.bias");
        _entityEmbW = Get("entity_embedding.weight");
        _secondaryProjW = Get("secondary_proj.weight");
        _tertiaryProjW = Get("tertiary_proj.weight");
        _typeEmbW = Get("type_embedding.weight");
        _ownerEmbW = Get("owner_embedding.weight");
        _slotEmbW = Get("slot_embedding.weight");
        _subtypeEmbW = Get("subtype_embedding.weight");

        _blocks = new BlockWeights[NLayers];
        for (int i = 0; i < NLayers; i++)
        {
            string p = $"blocks.{i}";
            _blocks[i] = new BlockWeights
            {
                Norm1W = Get($"{p}.norm1.weight"),
                Norm1B = Get($"{p}.norm1.bias"),
                QkvW = Get($"{p}.qkv.weight"),
                QkvB = Get($"{p}.qkv.bias"),
                OutProjW = Get($"{p}.out_proj.weight"),
                OutProjB = Get($"{p}.out_proj.bias"),
                Norm2W = Get($"{p}.norm2.weight"),
                Norm2B = Get($"{p}.norm2.bias"),
                FfnUpW = Get($"{p}.ffn.up.weight"),
                FfnUpB = Get($"{p}.ffn.up.bias"),
                FfnDownW = Get($"{p}.ffn.down.weight"),
                FfnDownB = Get($"{p}.ffn.down.bias"),
            };
        }

        _finalNormW = Get("final_norm.weight");
        _finalNormB = Get("final_norm.bias");
        _ctxLinearW = Get("context_proj.0.weight");
        _ctxLinearB = Get("context_proj.0.bias");
        _ctxNormW = Get("context_proj.2.weight");
        _ctxNormB = Get("context_proj.2.bias");
        _valueW = Get("value_head.weight");
        _valueB = Get("value_head.bias");
        if (tensors.TryGetValue("value_bin_centers", out float[]? vCenters))
        {
            _valueBinCenters = vCenters;
        }
        if (tensors.TryGetValue("win_prob_head.weight", out float[]? wpW) &&
            tensors.TryGetValue("win_prob_head.bias", out float[]? wpB) &&
            tensors.TryGetValue("post_hp_head.weight", out float[]? hpW) &&
            tensors.TryGetValue("post_hp_head.bias", out float[]? hpB) &&
            tensors.TryGetValue("rem_floors_head.weight", out float[]? rfW) &&
            tensors.TryGetValue("rem_floors_head.bias", out float[]? rfB))
        {
            _winProbW = wpW;
            _winProbB = wpB;
            _postHpW = hpW;
            _postHpB = hpB;
            _remFloorsW = rfW;
            _remFloorsB = rfB;
            HasAuxHeads = true;
        }
        _endTurnW = Get("end_turn_head.weight");
        _endTurnB = Get("end_turn_head.bias");
        _noTargetKeyW = Get("no_target_key.weight");
        _noTargetKeyB = Get("no_target_key.bias");
        _enemyTargetKeyW = Get("enemy_target_key.weight");
        _enemyTargetKeyB = Get("enemy_target_key.bias");
        _allyTargetKeyW = Get("ally_target_key.weight");
        _allyTargetKeyB = Get("ally_target_key.bias");
        _cardQueryW = Get("card_query.weight");
        _cardQueryB = Get("card_query.bias");
        _cardBiasW = Get("card_bias.weight");
        _cardBiasB = Get("card_bias.bias");
        _potionQueryW = Get("potion_query.weight");
        _potionQueryB = Get("potion_query.bias");
        _potionBiasW = Get("potion_bias.weight");
        _potionBiasB = Get("potion_bias.bias");
        _discardPotionW = Get("discard_potion_head.weight");
        _discardPotionB = Get("discard_potion_head.bias");
        _optionHeadW = Get("option_head.weight");
        _optionHeadB = Get("option_head.bias");
    }

    public static S2AiModel LoadFromFile(string path)
    {
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.UTF8, leaveOpen: false);

        uint magic = br.ReadUInt32();
        if (magic != Magic)
        {
            throw new InvalidDataException($"Invalid .s2m magic: 0x{magic:X8}");
        }
        uint version = br.ReadUInt32();
        if (version < MinFormatVersion || version > MaxFormatVersion)
        {
            throw new InvalidDataException($"Unsupported .s2m version: {version}");
        }

        int[] cfg = new int[11];
        for (int i = 0; i < 11; i++)
        {
            cfg[i] = (int)br.ReadUInt32();
        }
        uint dtypeCode = br.ReadUInt32(); // 0=fp32, 1=fp16
        uint tensorCount = br.ReadUInt32();

        var tensors = new Dictionary<string, float[]>((int)tensorCount, StringComparer.Ordinal);
        for (uint t = 0; t < tensorCount; t++)
        {
            ushort nameLen = br.ReadUInt16();
            byte ndim = br.ReadByte();
            string name = Encoding.UTF8.GetString(br.ReadBytes(nameLen));
            long numel = 1;
            for (int d = 0; d < ndim; d++)
            {
                numel *= br.ReadUInt32();
            }

            float[] data = new float[numel];
            if (dtypeCode == 1)
            {
                byte[] raw = br.ReadBytes((int)(numel * 2));
                for (int i = 0; i < numel; i++)
                {
                    Half h = BitConverter.ToHalf(raw, i * 2);
                    data[i] = (float)h;
                }
            }
            else if (dtypeCode == 0)
            {
                byte[] raw = br.ReadBytes((int)(numel * 4));
                Buffer.BlockCopy(raw, 0, data, 0, raw.Length);
            }
            else
            {
                throw new InvalidDataException($"Unknown dtype code: {dtypeCode}");
            }
            tensors[name] = data;
        }

        return new S2AiModel(cfg, tensors);
    }

    public InferenceResult Predict(
        ObservationSnapshot snapshot,
        bool[]? actionMask = null,
        float temperature = 1.0f)
    {
        FeatureSequence seq = FeatureExtractor.Extract(snapshot);
        bool[] mask = actionMask ?? ActionSpace.BuildActionMask(snapshot);
        return Predict(seq, mask, temperature);
    }

    public InferenceResult Predict(
        FeatureSequence seq,
        bool[] actionMask,
        float temperature = 1.0f)
    {
        if (temperature <= 0f)
        {
            throw new ArgumentOutOfRangeException(nameof(temperature), "Temperature must be positive.");
        }
        if (actionMask.Length != ActionSpace.ActionCount)
        {
            throw new ArgumentException($"Action mask length must be {ActionSpace.ActionCount}.", nameof(actionMask));
        }

        int L = seq.TokenCount;
        int D = DModel;
        float[] h = new float[L * D];
        float[] tmpEmb = new float[D];

        // 1. Token embeddings + feature projection.
        for (int i = 0; i < L; i++)
        {
            EmbedToken(seq, i, h, tmpEmb, D);
        }

        // 2. Transformer blocks (single-thread L1/L2 cache-resident SIMD; invoked off main thread via Task.Run).
        float[] normed = new float[L * D];
        float[] qkv = new float[L * 3 * D];
        float[] attnOut = new float[L * D];
        float[] ffnHidden = new float[FfnDim];
        float[] projTmp = new float[D];

        for (int layer = 0; layer < NLayers; layer++)
        {
            BlockWeights blk = _blocks[layer];

            for (int i = 0; i < L; i++)
            {
                LayerNorm(
                    h.AsSpan(i * D, D),
                    blk.Norm1W,
                    blk.Norm1B,
                    normed.AsSpan(i * D, D));
                LinearInto(
                    normed.AsSpan(i * D, D),
                    blk.QkvW,
                    blk.QkvB,
                    qkv.AsSpan(i * 3 * D, 3 * D),
                    D,
                    3 * D);
            }

            Array.Clear(attnOut);
            for (int head = 0; head < NHeads; head++)
            {
                RunAttentionHead(qkv, attnOut, L, D, head);
            }

            for (int i = 0; i < L; i++)
            {
                RunOutAndFfnToken(h, attnOut, normed, blk, i, D, ffnHidden, projTmp);
            }
        }

        // 3. Final norm.
        for (int i = 0; i < L; i++)
        {
            LayerNorm(h.AsSpan(i * D, D), _finalNormW, _finalNormB, h.AsSpan(i * D, D));
        }

        // 4. Context vector: Linear(cat(h[0], mean(h))) -> GELU -> LayerNorm.
        float[] catCtx = new float[2 * D];
        Array.Copy(h, 0, catCtx, 0, D);
        float invL = 1f / L;
        for (int i = 0; i < L; i++)
        {
            ReadOnlySpan<float> row = h.AsSpan(i * D, D);
            for (int j = 0; j < D; j++)
            {
                catCtx[D + j] += row[j];
            }
        }
        for (int j = 0; j < D; j++)
        {
            catCtx[D + j] *= invL;
        }

        float[] ctxPre = new float[D];
        LinearInto(catCtx, _ctxLinearW, _ctxLinearB, ctxPre, 2 * D, D);
        GeluInPlace(ctxPre);
        float[] ctx = new float[D];
        LayerNorm(ctxPre, _ctxNormW, _ctxNormB, ctx);

        // 5. Value (scalar or HL-Gauss distributional), auxiliary heads (v2), & EndTurn/Confirm heads.
        float value;
        if (_valueB.Length > 1)
        {
            int bins = _valueB.Length;
            float[] vLogits = new float[bins];
            LinearInto(ctx, _valueW, _valueB, vLogits, D, bins);
            float maxVl = float.NegativeInfinity;
            for (int k = 0; k < bins; k++)
            {
                if (vLogits[k] > maxVl) maxVl = vLogits[k];
            }
            float sumExp = 0f;
            for (int k = 0; k < bins; k++)
            {
                float e = MathF.Exp(vLogits[k] - maxVl);
                vLogits[k] = e;
                sumExp += e;
            }
            float invSum = sumExp > 0f ? 1f / sumExp : 0f;
            value = 0f;
            for (int k = 0; k < bins; k++)
            {
                float center = _valueBinCenters != null && k < _valueBinCenters.Length
                    ? _valueBinCenters[k]
                    : -4f + 8f * k / (bins - 1);
                value += vLogits[k] * invSum * center;
            }
        }
        else
        {
            value = Dot(ctx, _valueW) + _valueB[0];
        }
        float winProb = float.NaN;
        float postHpRatio = float.NaN;
        float remFloors = float.NaN;
        if (HasAuxHeads && _winProbW != null && _winProbB != null &&
            _postHpW != null && _postHpB != null &&
            _remFloorsW != null && _remFloorsB != null)
        {
            winProb = Sigmoid(Dot(ctx, _winProbW) + _winProbB[0]);
            postHpRatio = Sigmoid(Dot(ctx, _postHpW) + _postHpB[0]);
            remFloors = Sigmoid(Dot(ctx, _remFloorsW) + _remFloorsB[0]) * 60f;
        }
        float[] logits = new float[ActionSpace.ActionCount];
        logits[ActionSpace.EndTurnOrConfirm] = Dot(ctx, _endTurnW) + _endTurnB[0];

        // 6. Build 21 target keys: [0]=no_target, [1..12]=enemies, [13..20]=allies.
        float[] targetKeys = new float[ActionSpace.TargetSlots * PointerDim];
        LinearInto(ctx, _noTargetKeyW, _noTargetKeyB, targetKeys.AsSpan(0, PointerDim), D, PointerDim);

        float[] zeroD = new float[D];
        for (int e = 0; e < ObservationLimits.MaxEnemies; e++)
        {
            int idx = seq.EnemyTokenIndices[e];
            ReadOnlySpan<float> eh = (idx >= 0 && idx < L) ? h.AsSpan(idx * D, D) : zeroD;
            LinearInto(
                eh,
                _enemyTargetKeyW,
                _enemyTargetKeyB,
                targetKeys.AsSpan((ActionSpace.EnemyTargetStart + e) * PointerDim, PointerDim),
                D,
                PointerDim);
        }
        for (int a = 0; a < ObservationLimits.MaxAllies; a++)
        {
            int idx = seq.AllyTokenIndices[a];
            ReadOnlySpan<float> ah = (idx >= 0 && idx < L) ? h.AsSpan(idx * D, D) : zeroD;
            LinearInto(
                ah,
                _allyTargetKeyW,
                _allyTargetKeyB,
                targetKeys.AsSpan((ActionSpace.AllyTargetStart + a) * PointerDim, PointerDim),
                D,
                PointerDim);
        }

        // 7. PlayCard logits (10 x 21).
        float[] queryBuf = new float[PointerDim];
        for (int hi = 0; hi < ActionSpace.HandSlots; hi++)
        {
            int idx = seq.HandTokenIndices[hi];
            ReadOnlySpan<float> hh = (idx >= 0 && idx < L) ? h.AsSpan(idx * D, D) : zeroD;
            LinearInto(hh, _cardQueryW, _cardQueryB, queryBuf, D, PointerDim);
            float bias = Dot(hh, _cardBiasW) + _cardBiasB[0];
            int baseAction = ActionSpace.PlayCardStart + hi * ActionSpace.TargetSlots;
            for (int t = 0; t < ActionSpace.TargetSlots; t++)
            {
                ReadOnlySpan<float> tk = targetKeys.AsSpan(t * PointerDim, PointerDim);
                logits[baseAction + t] = Dot(queryBuf, tk) * _pointerScale + bias;
            }
        }

        // 8. UsePotion logits (12 x 21) & DiscardPotion logits (12).
        for (int pi = 0; pi < ActionSpace.PotionSlots; pi++)
        {
            int idx = seq.PotionTokenIndices[pi];
            ReadOnlySpan<float> ph = (idx >= 0 && idx < L) ? h.AsSpan(idx * D, D) : zeroD;
            LinearInto(ph, _potionQueryW, _potionQueryB, queryBuf, D, PointerDim);
            float bias = Dot(ph, _potionBiasW) + _potionBiasB[0];
            int baseAction = ActionSpace.UsePotionStart + pi * ActionSpace.TargetSlots;
            for (int t = 0; t < ActionSpace.TargetSlots; t++)
            {
                ReadOnlySpan<float> tk = targetKeys.AsSpan(t * PointerDim, PointerDim);
                logits[baseAction + t] = Dot(queryBuf, tk) * _pointerScale + bias;
            }
            logits[ActionSpace.DiscardPotionStart + pi] = Dot(ph, _discardPotionW) + _discardPotionB[0];
        }

        // 9. SelectOption logits (64).
        for (int oi = 0; oi < ActionSpace.SelectOptionSlots; oi++)
        {
            int idx = seq.OptionTokenIndices[oi];
            ReadOnlySpan<float> oh = (idx >= 0 && idx < L) ? h.AsSpan(idx * D, D) : zeroD;
            logits[ActionSpace.SelectOptionStart + oi] = Dot(oh, _optionHeadW) + _optionHeadB[0];
        }

        // 10. Apply action mask + compute calibrated probabilities + argmax.
        float maxLogit = float.NegativeInfinity;
        int bestAction = -1;
        for (int i = 0; i < ActionSpace.ActionCount; i++)
        {
            if (!actionMask[i])
            {
                logits[i] = float.NegativeInfinity;
            }
            else if (logits[i] > maxLogit)
            {
                maxLogit = logits[i];
                bestAction = i;
            }
        }

        float[] probs = new float[ActionSpace.ActionCount];
        if (bestAction >= 0)
        {
            float invTemp = 1f / temperature;
            float sum = 0f;
            for (int i = 0; i < ActionSpace.ActionCount; i++)
            {
                if (actionMask[i])
                {
                    float p = MathF.Exp((logits[i] - maxLogit) * invTemp);
                    probs[i] = p;
                    sum += p;
                }
            }
            float invSum = 1f / sum;
            for (int i = 0; i < ActionSpace.ActionCount; i++)
            {
                if (actionMask[i])
                {
                    probs[i] *= invSum;
                }
            }
        }

        return new InferenceResult
        {
            Logits = logits,
            Probabilities = probs,
            Value = value,
            BestAction = bestAction,
            HasAuxHeads = HasAuxHeads,
            WinProbability = winProb,
            PredictedPostHpRatio = postHpRatio,
            PredictedRemainingFloors = remFloors,
        };
    }

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-Math.Clamp(x, -40f, 40f)));

    private void EmbedToken(FeatureSequence seq, int i, float[] h, float[] tmpEmb, int D)
    {
        Span<float> dst = h.AsSpan(i * D, D);
        ReadOnlySpan<float> feat = seq.TokenFeatures.AsSpan(i * FeatureDim, FeatureDim);
        LinearInto(feat, _featureProjW, _featureProjB, dst, FeatureDim, D);

        AddRow(_entityEmbW, seq.PrimaryIds[i], dst, D);

        int secId = seq.SecondaryIds[i];
        if (secId != 0)
        {
            LinearNoBiasInto(_entityEmbW.AsSpan(secId * D, D), _secondaryProjW, tmpEmb, D, D);
            AddInPlace(dst, tmpEmb, D);
        }

        int terId = seq.TertiaryIds[i];
        if (terId != 0)
        {
            LinearNoBiasInto(_entityEmbW.AsSpan(terId * D, D), _tertiaryProjW, tmpEmb, D, D);
            AddInPlace(dst, tmpEmb, D);
        }

        AddRow(_typeEmbW, seq.TokenTypes[i], dst, D);
        AddRow(_ownerEmbW, seq.OwnerIds[i], dst, D);
        AddRow(_slotEmbW, seq.SlotIds[i], dst, D);
        AddRow(_subtypeEmbW, seq.SubtypeIds[i], dst, D);
    }

    private void RunAttentionHead(float[] qkv, float[] attnOut, int L, int D, int head)
    {
        int headOff = head * HeadDim;
        float[] scores = new float[L];
        for (int qi = 0; qi < L; qi++)
        {
            ReadOnlySpan<float> qVec = qkv.AsSpan(qi * 3 * D + headOff, HeadDim);
            float maxScore = float.NegativeInfinity;
            for (int ki = 0; ki < L; ki++)
            {
                ReadOnlySpan<float> kVec = qkv.AsSpan(ki * 3 * D + D + headOff, HeadDim);
                float s = Dot(qVec, kVec) * _attnScale;
                scores[ki] = s;
                if (s > maxScore) maxScore = s;
            }
            float sumExp = 0f;
            for (int ki = 0; ki < L; ki++)
            {
                float e = MathF.Exp(scores[ki] - maxScore);
                scores[ki] = e;
                sumExp += e;
            }
            float invSum = 1f / sumExp;
            Span<float> outHead = attnOut.AsSpan(qi * D + headOff, HeadDim);
            for (int ki = 0; ki < L; ki++)
            {
                float w = scores[ki] * invSum;
                ReadOnlySpan<float> vVec = qkv.AsSpan(ki * 3 * D + 2 * D + headOff, HeadDim);
                Axpy(outHead, vVec, w);
            }
        }
    }

    private void RunOutAndFfnToken(
        float[] h, float[] attnOut, float[] normed, BlockWeights blk,
        int i, int D, float[] ffnHidden, float[] projTmp)
    {
        Span<float> hRow = h.AsSpan(i * D, D);
        LinearInto(attnOut.AsSpan(i * D, D), blk.OutProjW, blk.OutProjB, projTmp, D, D);
        AddInPlace(hRow, projTmp, D);

        Span<float> normRow = normed.AsSpan(i * D, D);
        LayerNorm(hRow, blk.Norm2W, blk.Norm2B, normRow);
        LinearInto(normRow, blk.FfnUpW, blk.FfnUpB, ffnHidden, D, FfnDim);
        GeluInPlace(ffnHidden);
        LinearInto(ffnHidden, blk.FfnDownW, blk.FfnDownB, projTmp, FfnDim, D);
        AddInPlace(hRow, projTmp, D);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    private static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length;
        int i = 0;
        float sum = 0f;
        int vecLen = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            Vector<float> acc = Vector<float>.Zero;
            int limit = len - vecLen;
            for (; i <= limit; i += vecLen)
            {
                acc += new Vector<float>(a.Slice(i, vecLen)) * new Vector<float>(b.Slice(i, vecLen));
            }
            sum = Vector.Sum(acc);
        }
        for (; i < len; i++)
        {
            sum += a[i] * b[i];
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Axpy(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int len = dst.Length;
        int i = 0;
        int vecLen = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var vScale = new Vector<float>(scale);
            int limit = len - vecLen;
            for (; i <= limit; i += vecLen)
            {
                var d = new Vector<float>(dst.Slice(i, vecLen));
                var s = new Vector<float>(src.Slice(i, vecLen));
                (d + s * vScale).CopyTo(dst.Slice(i, vecLen));
            }
        }
        for (; i < len; i++)
        {
            dst[i] += src[i] * scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddInPlace(Span<float> dst, ReadOnlySpan<float> src, int len)
    {
        int i = 0;
        int vecLen = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            int limit = len - vecLen;
            for (; i <= limit; i += vecLen)
            {
                var d = new Vector<float>(dst.Slice(i, vecLen));
                var s = new Vector<float>(src.Slice(i, vecLen));
                (d + s).CopyTo(dst.Slice(i, vecLen));
            }
        }
        for (; i < len; i++)
        {
            dst[i] += src[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddRow(float[] table, int rowIdx, Span<float> dst, int width)
    {
        AddInPlace(dst, table.AsSpan(rowIdx * width, width), width);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void LinearInto(
        ReadOnlySpan<float> x, float[] weight, float[] bias, Span<float> dst, int inDim, int outDim)
    {
        ReadOnlySpan<float> wSpan = weight;
        for (int o = 0; o < outDim; o++)
        {
            dst[o] = Dot(x, wSpan.Slice(o * inDim, inDim)) + bias[o];
        }
    }

    private static void LinearNoBiasInto(
        ReadOnlySpan<float> x, float[] weight, Span<float> dst, int inDim, int outDim)
    {
        ReadOnlySpan<float> wSpan = weight;
        for (int o = 0; o < outDim; o++)
        {
            dst[o] = Dot(x, wSpan.Slice(o * inDim, inDim));
        }
    }

    private static void LayerNorm(
        ReadOnlySpan<float> src, float[] weight, float[] bias, Span<float> dst)
    {
        int n = src.Length;
        float mean = 0f;
        for (int i = 0; i < n; i++) mean += src[i];
        mean /= n;

        float varSum = 0f;
        for (int i = 0; i < n; i++)
        {
            float d = src[i] - mean;
            varSum += d * d;
        }
        float invStd = 1f / MathF.Sqrt(varSum / n + 1e-5f);
        for (int i = 0; i < n; i++)
        {
            dst[i] = (src[i] - mean) * invStd * weight[i] + bias[i];
        }
    }

    private static void GeluInPlace(Span<float> x)
    {
        const float InvSqrt2 = 0.70710678118654752440f;
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1f + ErfApprox(v * InvSqrt2));
        }
    }

    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7, matches PyTorch exact GELU).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ErfApprox(float x)
    {
        float sign = x < 0f ? -1f : 1f;
        float ax = MathF.Abs(x);
        float t = 1f / (1f + 0.3275911f * ax);
        float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        return sign * (1f - poly * MathF.Exp(-ax * ax));
    }
}
