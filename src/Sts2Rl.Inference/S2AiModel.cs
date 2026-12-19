using System;
using System.Collections.Generic;
using Sts2Rl.Contracts.Observation;
using static Sts2Rl.Inference.TensorOps;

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
            if (Probabilities[i] > 0f) list.Add((i, Probabilities[i]));
        list.Sort((a, b) => b.Probability.CompareTo(a.Probability));
        if (list.Count > k) list.RemoveRange(k, list.Count - k);
        return list;
    }
}

/// <summary>
/// Pure-C# .NET 9 SIMD runtime for EntityTokenTransformer (.s2m format).
/// </summary>
public sealed partial class S2AiModel
{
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
    public bool HasOwnerPooling { get; }
    public bool HasFilm { get; }
    public bool HasAdditivePointer { get; }
    public bool HasDeckRelicMech { get; }
    public int DCond { get; }

    private readonly float[] _featureProjW, _featureProjB;
    private readonly float[] _entityEmbW, _secondaryProjW, _tertiaryProjW;
    private readonly float[] _typeEmbW, _ownerEmbW, _slotEmbW, _subtypeEmbW;
    private readonly float[]? _deckMechTable, _deckMechProjW, _relicCounterEmbW, _relicGlobalProjW, _powerAmtEmbW;
    private readonly int _deckMechDim;
    private readonly float[]? _childNormW, _childNormB, _childFc1W, _childFc1B, _childFc2W, _childFc2B;
    private readonly float[]? _condCharW, _condCharB, _condScalarW, _condScalarB, _condMlpW, _condMlpB;
    private readonly BlockWeights[] _blocks;
    private readonly float[] _finalNormW, _finalNormB, _ctxLinearW, _ctxLinearB, _ctxNormW, _ctxNormB;
    private readonly float[] _valueW, _valueB;
    private readonly float[]? _valueBinCenters, _winProbW, _winProbB, _postHpW, _postHpB, _remFloorsW, _remFloorsB;
    private readonly float[] _endTurnW, _endTurnB;
    private readonly float[] _noTargetKeyW, _noTargetKeyB, _enemyTargetKeyW, _enemyTargetKeyB, _allyTargetKeyW, _allyTargetKeyB;
    private readonly float[] _cardQueryW, _cardQueryB, _cardBiasW, _cardBiasB;
    private readonly float[] _potionQueryW, _potionQueryB, _potionBiasW, _potionBiasB;
    private readonly float[] _discardPotionW, _discardPotionB, _optionHeadW, _optionHeadB;
    private readonly float[]? _ctxPointerKeyW, _ctxPointerKeyB, _optionAddQW, _optionAddQB, _pointerAddScoreW;
    private readonly float _pointerScale, _attnScale;

    public InferenceResult Predict(ObservationSnapshot snapshot, bool[]? actionMask = null, float temperature = 1.0f)
        => Predict(FeatureExtractor.Extract(snapshot), actionMask ?? ActionSpace.BuildActionMask(snapshot), temperature);

    public InferenceResult Predict(FeatureSequence seq, bool[] actionMask, float temperature = 1.0f)
    {
        if (temperature <= 0f) throw new ArgumentOutOfRangeException(nameof(temperature), "Temperature must be positive.");
        if (actionMask.Length != ActionSpace.ActionCount)
            throw new ArgumentException($"Action mask length must be {ActionSpace.ActionCount}.", nameof(actionMask));

        int L = seq.TokenCount, D = DModel;
        float[] hFull = new float[L * D];
        float[] tmpEmb = new float[D];
        for (int i = 0; i < L; i++) EmbedToken(seq, i, hFull, tmpEmb, D);

        ApplyDeckRelicMech(seq, hFull, tmpEmb, L, D);
        (float[] h, int LAct, int[] origToAct) = PoolPowerTokens(seq, hFull, L, D);
        (float[]? cond, float[]? filmBuf) = ComputeFilmConditioning(seq, D);

        float[] normed = new float[LAct * D], qkv = new float[LAct * 3 * D], attnOut = new float[LAct * D];
        float[] ffnHidden = new float[FfnDim], projTmp = new float[D];

        for (int layer = 0; layer < NLayers; layer++)
        {
            BlockWeights blk = _blocks[layer];
            bool layerFilm = cond != null && filmBuf != null && blk.FilmW != null && blk.FilmB != null;
            if (layerFilm) LinearInto(cond!, blk.FilmW!, blk.FilmB!, filmBuf!, DCond, 4 * D);

            for (int i = 0; i < LAct; i++)
            {
                Span<float> normRow = normed.AsSpan(i * D, D);
                LayerNorm(h.AsSpan(i * D, D), blk.Norm1W, blk.Norm1B, normRow);
                if (layerFilm) ApplyFilm(normRow, filmBuf!.AsSpan(0, D), filmBuf!.AsSpan(D, D), D);
                LinearInto(normRow, blk.QkvW, blk.QkvB, qkv.AsSpan(i * 3 * D, 3 * D), D, 3 * D);
            }

            Array.Clear(attnOut);
            for (int head = 0; head < NHeads; head++) RunAttentionHead(qkv, attnOut, LAct, D, head);
            for (int i = 0; i < LAct; i++)
                RunOutAndFfnToken(h, attnOut, normed, blk, i, D, ffnHidden, projTmp, layerFilm ? filmBuf : null);
        }

        for (int i = 0; i < LAct; i++) LayerNorm(h.AsSpan(i * D, D), _finalNormW, _finalNormB, h.AsSpan(i * D, D));

        float[] catCtx = new float[2 * D];
        Array.Copy(h, 0, catCtx, 0, D);
        float invL = 1f / LAct;
        for (int i = 0; i < LAct; i++)
        {
            ReadOnlySpan<float> row = h.AsSpan(i * D, D);
            for (int j = 0; j < D; j++) catCtx[D + j] += row[j];
        }
        for (int j = 0; j < D; j++) catCtx[D + j] *= invL;

        float[] ctxPre = new float[D], ctx = new float[D];
        LinearInto(catCtx, _ctxLinearW, _ctxLinearB, ctxPre, 2 * D, D);
        GeluInPlace(ctxPre);
        LayerNorm(ctxPre, _ctxNormW, _ctxNormB, ctx);

        float value = ComputeValue(ctx, D);
        float winProb = float.NaN, postHpRatio = float.NaN, remFloors = float.NaN;
        if (HasAuxHeads && _winProbW != null && _winProbB != null &&
            _postHpW != null && _postHpB != null && _remFloorsW != null && _remFloorsB != null)
        {
            winProb = Sigmoid(Dot(ctx, _winProbW) + _winProbB[0]);
            postHpRatio = Sigmoid(Dot(ctx, _postHpW) + _postHpB[0]);
            remFloors = Sigmoid(Dot(ctx, _remFloorsW) + _remFloorsB[0]) * 60f;
        }

        float[] logits = ScoreAllActions(seq, h, ctx, origToAct, L, LAct, D);
        (float[] probs, int bestAction) = MaskAndSoftmax(logits, actionMask, temperature);

        return new InferenceResult
        {
            Logits = logits, Probabilities = probs, Value = value, BestAction = bestAction,
            HasAuxHeads = HasAuxHeads, WinProbability = winProb,
            PredictedPostHpRatio = postHpRatio, PredictedRemainingFloors = remFloors,
        };
    }

    private void ApplyDeckRelicMech(FeatureSequence seq, float[] hFull, float[] tmpEmb, int L, int D)
    {
        if (!HasDeckRelicMech || _deckMechTable == null || _deckMechProjW == null ||
            _relicCounterEmbW == null || _relicGlobalProjW == null || _powerAmtEmbW == null) return;

        int dmDim = _deckMechDim;
        float[] deckVec = new float[dmDim + 1], relicSum = new float[D];
        float totalCards = 0f;
        bool isCombat = seq.SubtypeIds[0] == (int)ScreenKind.Combat;

        for (int i = 0; i < L; i++)
        {
            int tType = seq.TokenTypes[i], fBase = i * FeatureDim;
            if (tType == FeatureSequence.TokenRelic)
            {
                int bucket = Math.Clamp((int)MathF.Round(seq.TokenFeatures[fBase + 34] * 100f), -1, 14) + 1;
                ReadOnlySpan<float> rRow = _relicCounterEmbW.AsSpan(bucket * D, D);
                AddInPlace(hFull.AsSpan(i * D, D), rRow, D);
                AddInPlace(relicSum, rRow, D);
            }
            else if (tType == FeatureSequence.TokenPower)
            {
                int bucket = Math.Clamp((int)MathF.Round(seq.TokenFeatures[fBase + 31] * 100f), -1, 14) + 1;
                AddRow(_powerAmtEmbW, bucket, hFull.AsSpan(i * D, D), D);
            }

            bool inDeck = isCombat
                ? tType is FeatureSequence.TokenHandCard or FeatureSequence.TokenDrawEntry or FeatureSequence.TokenDiscardCard or FeatureSequence.TokenExhaustCard
                : tType == FeatureSequence.TokenMasterDeckCard;
            if (inDeck)
            {
                float wCard = tType == FeatureSequence.TokenDrawEntry ? MathF.Max(1f, MathF.Round(seq.TokenFeatures[fBase + 33] * 1024f)) : 1f;
                totalCards += wCard;
                Axpy(deckVec.AsSpan(0, dmDim), _deckMechTable.AsSpan(seq.PrimaryIds[i] * dmDim, dmDim), wCard);
            }
        }

        float invCards = totalCards > 1f ? (1f / totalCards) : 1f;
        for (int j = 0; j < dmDim; j++) deckVec[j] *= invCards;
        deckVec[dmDim] = MathF.Log(1f + totalCards) * 0.25f;

        LinearNoBiasInto(deckVec, _deckMechProjW, tmpEmb, dmDim + 1, D);
        AddInPlace(hFull.AsSpan(0, D), tmpEmb, D);
        LinearNoBiasInto(relicSum, _relicGlobalProjW, tmpEmb, D, D);
        AddInPlace(hFull.AsSpan(0, D), tmpEmb, D);
    }

    private (float[] H, int LAct, int[] OrigToAct) PoolPowerTokens(FeatureSequence seq, float[] hFull, int L, int D)
    {
        int[] origToAct = new int[L];
        if (!HasOwnerPooling || _childNormW == null || _childNormB == null ||
            _childFc1W == null || _childFc1B == null || _childFc2W == null || _childFc2B == null)
        {
            for (int i = 0; i < L; i++) origToAct[i] = i;
            return (hFull, L, origToAct);
        }

        float[] cNorm = new float[D], cHid = new float[D], cOut = new float[D];
        for (int i = 1; i < L; i++)
        {
            if (seq.TokenTypes[i] != FeatureSequence.TokenPower) continue;
            int owner = seq.OwnerIds[i], ownerTok = 0;
            if (owner >= FeatureSequence.OwnerEnemyBase && owner < FeatureSequence.OwnerEnemyBase + ObservationLimits.MaxEnemies)
            {
                int cand = seq.EnemyTokenIndices[owner - FeatureSequence.OwnerEnemyBase];
                if (cand >= 0 && cand < L) ownerTok = cand;
            }
            else if (owner >= FeatureSequence.OwnerAllyBase && owner < FeatureSequence.OwnerAllyBase + ObservationLimits.MaxAllies)
            {
                int cand = seq.AllyTokenIndices[owner - FeatureSequence.OwnerAllyBase];
                if (cand >= 0 && cand < L) ownerTok = cand;
            }
            LayerNorm(hFull.AsSpan(i * D, D), _childNormW, _childNormB, cNorm);
            LinearInto(cNorm, _childFc1W, _childFc1B, cHid, D, D);
            GeluInPlace(cHid);
            LinearInto(cHid, _childFc2W, _childFc2B, cOut, D, D);
            AddInPlace(hFull.AsSpan(ownerTok * D, D), cOut, D);
        }

        int LAct = 0;
        for (int i = 0; i < L; i++) origToAct[i] = (i == 0 || seq.TokenTypes[i] != FeatureSequence.TokenPower) ? LAct++ : -1;
        float[] h = new float[LAct * D];
        for (int i = 0; i < L; i++)
            if (origToAct[i] >= 0) Array.Copy(hFull, i * D, h, origToAct[i] * D, D);
        return (h, LAct, origToAct);
    }

    private (float[]? Cond, float[]? FilmBuf) ComputeFilmConditioning(FeatureSequence seq, int D)
    {
        if (!HasFilm || _condCharW == null || _condCharB == null ||
            _condScalarW == null || _condScalarB == null || _condMlpW == null || _condMlpB == null)
            return (null, null);

        float[] condPre = new float[DCond], condSc = new float[DCond], cond = new float[DCond];
        LinearInto(_entityEmbW.AsSpan(seq.PrimaryIds[0] * D, D), _condCharW, _condCharB, condPre, D, DCond);
        Span<float> scalars = stackalloc float[3];
        scalars[0] = seq.TokenFeatures[11];
        scalars[1] = seq.TokenFeatures[12];
        scalars[2] = seq.TokenFeatures[21];
        LinearInto(scalars, _condScalarW, _condScalarB, condSc, 3, DCond);
        AddInPlace(condPre, condSc, DCond);
        GeluInPlace(condPre);
        LinearInto(condPre, _condMlpW, _condMlpB, cond, DCond, DCond);
        GeluInPlace(cond);
        return (cond, new float[4 * D]);
    }

    private float ComputeValue(float[] ctx, int D)
    {
        if (_valueB.Length <= 1) return Dot(ctx, _valueW) + _valueB[0];
        int bins = _valueB.Length;
        float[] vLogits = new float[bins];
        LinearInto(ctx, _valueW, _valueB, vLogits, D, bins);
        float maxVl = float.NegativeInfinity;
        for (int k = 0; k < bins; k++) if (vLogits[k] > maxVl) maxVl = vLogits[k];
        float sumExp = 0f;
        for (int k = 0; k < bins; k++) { vLogits[k] = MathF.Exp(vLogits[k] - maxVl); sumExp += vLogits[k]; }
        float invSum = sumExp > 0f ? 1f / sumExp : 0f, value = 0f;
        for (int k = 0; k < bins; k++)
        {
            float center = _valueBinCenters != null && k < _valueBinCenters.Length ? _valueBinCenters[k] : -4f + 8f * k / (bins - 1);
            value += vLogits[k] * invSum * center;
        }
        return value;
    }

    private float[] ScoreAllActions(FeatureSequence seq, float[] h, float[] ctx, int[] origToAct, int L, int LAct, int D)
    {
        float[] logits = new float[ActionSpace.ActionCount];
        logits[ActionSpace.EndTurnOrConfirm] = Dot(ctx, _endTurnW) + _endTurnB[0];

        float[] targetKeys = new float[ActionSpace.TargetSlots * PointerDim];
        LinearInto(ctx, _noTargetKeyW, _noTargetKeyB, targetKeys.AsSpan(0, PointerDim), D, PointerDim);

        bool useAddPtr = HasAdditivePointer && _ctxPointerKeyW != null && _ctxPointerKeyB != null &&
                         _optionAddQW != null && _optionAddQB != null && _pointerAddScoreW != null;
        float[]? ctxKey = null, addBuf = null;
        if (useAddPtr)
        {
            ctxKey = new float[PointerDim]; addBuf = new float[PointerDim];
            LinearInto(ctx, _ctxPointerKeyW!, _ctxPointerKeyB!, ctxKey, D, PointerDim);
        }

        float[] zeroD = new float[D], queryBuf = new float[PointerDim];
        ReadOnlySpan<float> TokenRow(int rawIdx)
        {
            int mapped = (rawIdx >= 0 && rawIdx < L) ? origToAct[rawIdx] : -1;
            return (mapped >= 0 && mapped < LAct) ? h.AsSpan(mapped * D, D) : zeroD;
        }

        for (int e = 0; e < ObservationLimits.MaxEnemies; e++)
            LinearInto(TokenRow(seq.EnemyTokenIndices[e]), _enemyTargetKeyW, _enemyTargetKeyB, targetKeys.AsSpan((ActionSpace.EnemyTargetStart + e) * PointerDim, PointerDim), D, PointerDim);
        for (int a = 0; a < ObservationLimits.MaxAllies; a++)
            LinearInto(TokenRow(seq.AllyTokenIndices[a]), _allyTargetKeyW, _allyTargetKeyB, targetKeys.AsSpan((ActionSpace.AllyTargetStart + a) * PointerDim, PointerDim), D, PointerDim);

        void ScoreTargetGrid(int slotCount, int[] slotIndices, int actionBase, float[] qW, float[] qB, float[] bW, float[] bB)
        {
            for (int si = 0; si < slotCount; si++)
            {
                ReadOnlySpan<float> sh = TokenRow(slotIndices[si]);
                LinearInto(sh, qW, qB, queryBuf, D, PointerDim);
                float bias = Dot(sh, bW) + bB[0];
                int rowBase = actionBase + si * ActionSpace.TargetSlots;
                for (int t = 0; t < ActionSpace.TargetSlots; t++)
                {
                    ReadOnlySpan<float> tk = targetKeys.AsSpan(t * PointerDim, PointerDim);
                    float score = Dot(queryBuf, tk) * _pointerScale + bias;
                    if (useAddPtr) score += AdditivePointerTerm(queryBuf, tk, ctxKey!, _pointerAddScoreW!, addBuf!);
                    logits[rowBase + t] = score;
                }
            }
        }

        ScoreTargetGrid(ActionSpace.HandSlots, seq.HandTokenIndices, ActionSpace.PlayCardStart, _cardQueryW, _cardQueryB, _cardBiasW, _cardBiasB);
        ScoreTargetGrid(ActionSpace.PotionSlots, seq.PotionTokenIndices, ActionSpace.UsePotionStart, _potionQueryW, _potionQueryB, _potionBiasW, _potionBiasB);
        for (int pi = 0; pi < ActionSpace.PotionSlots; pi++)
            logits[ActionSpace.DiscardPotionStart + pi] = Dot(TokenRow(seq.PotionTokenIndices[pi]), _discardPotionW) + _discardPotionB[0];

        for (int oi = 0; oi < ActionSpace.SelectOptionSlots; oi++)
        {
            ReadOnlySpan<float> oh = TokenRow(seq.OptionTokenIndices[oi]);
            float score = Dot(oh, _optionHeadW) + _optionHeadB[0];
            if (useAddPtr)
            {
                LinearInto(oh, _optionAddQW!, _optionAddQB!, queryBuf, D, PointerDim);
                for (int k = 0; k < PointerDim; k++) addBuf![k] = queryBuf[k] + ctxKey![k];
                GeluInPlace(addBuf!);
                score += Dot(addBuf!, _pointerAddScoreW!);
            }
            logits[ActionSpace.SelectOptionStart + oi] = score;
        }
        return logits;
    }

    private static (float[] Probs, int BestAction) MaskAndSoftmax(float[] logits, bool[] actionMask, float temperature)
    {
        float maxLogit = float.NegativeInfinity;
        int bestAction = -1;
        for (int i = 0; i < ActionSpace.ActionCount; i++)
        {
            if (!actionMask[i]) logits[i] = float.NegativeInfinity;
            else if (logits[i] > maxLogit) { maxLogit = logits[i]; bestAction = i; }
        }
        float[] probs = new float[ActionSpace.ActionCount];
        if (bestAction >= 0)
        {
            float invTemp = 1f / temperature, sum = 0f;
            for (int i = 0; i < ActionSpace.ActionCount; i++)
                if (actionMask[i]) { probs[i] = MathF.Exp((logits[i] - maxLogit) * invTemp); sum += probs[i]; }
            float invSum = 1f / sum;
            for (int i = 0; i < ActionSpace.ActionCount; i++)
                if (actionMask[i]) probs[i] *= invSum;
        }
        return (probs, bestAction);
    }

    private void EmbedToken(FeatureSequence seq, int i, float[] h, float[] tmpEmb, int D)
    {
        Span<float> dst = h.AsSpan(i * D, D);
        LinearInto(seq.TokenFeatures.AsSpan(i * FeatureDim, FeatureDim), _featureProjW, _featureProjB, dst, FeatureDim, D);
        AddRow(_entityEmbW, seq.PrimaryIds[i], dst, D);
        if (seq.SecondaryIds[i] != 0)
        {
            LinearNoBiasInto(_entityEmbW.AsSpan(seq.SecondaryIds[i] * D, D), _secondaryProjW, tmpEmb, D, D);
            AddInPlace(dst, tmpEmb, D);
        }
        if (seq.TertiaryIds[i] != 0)
        {
            LinearNoBiasInto(_entityEmbW.AsSpan(seq.TertiaryIds[i] * D, D), _tertiaryProjW, tmpEmb, D, D);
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
                float s = Dot(qVec, qkv.AsSpan(ki * 3 * D + D + headOff, HeadDim)) * _attnScale;
                scores[ki] = s;
                if (s > maxScore) maxScore = s;
            }
            float sumExp = 0f;
            for (int ki = 0; ki < L; ki++) { scores[ki] = MathF.Exp(scores[ki] - maxScore); sumExp += scores[ki]; }
            float invSum = 1f / sumExp;
            Span<float> outHead = attnOut.AsSpan(qi * D + headOff, HeadDim);
            for (int ki = 0; ki < L; ki++) Axpy(outHead, qkv.AsSpan(ki * 3 * D + 2 * D + headOff, HeadDim), scores[ki] * invSum);
        }
    }

    private void RunOutAndFfnToken(
        float[] h, float[] attnOut, float[] normed, BlockWeights blk,
        int i, int D, float[] ffnHidden, float[] projTmp, float[]? filmBuf)
    {
        Span<float> hRow = h.AsSpan(i * D, D);
        LinearInto(attnOut.AsSpan(i * D, D), blk.OutProjW, blk.OutProjB, projTmp, D, D);
        AddInPlace(hRow, projTmp, D);

        Span<float> normRow = normed.AsSpan(i * D, D);
        LayerNorm(hRow, blk.Norm2W, blk.Norm2B, normRow);
        if (filmBuf != null) ApplyFilm(normRow, filmBuf.AsSpan(2 * D, D), filmBuf.AsSpan(3 * D, D), D);
        LinearInto(normRow, blk.FfnUpW, blk.FfnUpB, ffnHidden, D, FfnDim);
        GeluInPlace(ffnHidden);
        LinearInto(ffnHidden, blk.FfnDownW, blk.FfnDownB, projTmp, FfnDim, D);
        AddInPlace(hRow, projTmp, D);
    }
}
