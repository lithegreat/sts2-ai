using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

public sealed partial class SpireNetModel
{
    // Fixed because the Workshop PE audit forbids reading Environment.ProcessorCount.
    private const int MaxWorkers = 4;
    private static readonly ParallelOptions ParallelOpts = new() { MaxDegreeOfParallelism = MaxWorkers };

    public SpireNetPrediction Predict(ReadOnlySpan<byte> frameBytes, ReadOnlySpan<int> bannedActions = default)
        => Predict(SpireNetFrame.Parse(frameBytes), bannedActions);

    public SpireNetPrediction Predict(SpireNetFrame frame, ReadOnlySpan<int> bannedActions = default)
    {
        SpireNetSample sample = SpireNetTokenizer.Encode(frame, this);
        int N = sample.NRows;
        int T = sample.NTokens;
        int Nk = sample.NKids;
        int Nv = sample.NVars;
        int A = sample.NActions;
        int Ne = sample.NEdges;
        int k0 = T;
        int v0 = T + Nk;
        int a0 = T + Nk + Nv;
        int d = DModel;
        int dId = DId;
        int fcLo = Layout.FcLo;
        int fcDim = Layout.FcHi - fcLo;
        int ccLo = Layout.CcLo;
        int ccDim = Layout.CcHi - ccLo;
        int ahLo = Layout.AhLo;
        int ahDim = Layout.AhHi - ahLo;
        int nWide = Layout.NWide;
        int K = Layout.NIdSlots;
        int F = Layout.NNum;
        int nSeats = sample.Cond[1];
        bool isMultiSeat = nSeats > 1;

        // 1. Entity embedding (FeatureDecoder + merged_id_table sum + batched in_proj + type_emb + trailer inputs)
        var pool = ArrayPool<float>.Shared;
        float[] H = pool.Rent(N * d);
        float[] allFeats = pool.Rent(N * _inProjInDim);
        float[] P_v0 = pool.Rent(v0 * d);
        float[] P_act = pool.Rent(Math.Max(1, A * d));
        float[] h = pool.Rent(T * d);
        float[] lnBuf = pool.Rent(T * d);
        float[] qkv = pool.Rent(T * 3 * d);
        float[] attnOut = pool.Rent(T * d);
        float[] ffnBuf = pool.Rent(T * DFf);
        float[] kPack = pool.Rent(MaxWorkers * T * HeadDim);
        float[] vPack = pool.Rent(MaxWorkers * T * HeadDim);
        float[] scorePack = pool.Rent(MaxWorkers * T);
        try
        {
        float[] wideBuf = new float[nWide + 1];
        float[] tmpD = new float[d];

        SpireNetDecoderTables dec = Decoder;
        int[] missCols = Layout.IntentMissingColumns;
        bool hasExt = _structuredObs != null || _pubV2 != null || _calc5 != null || _calc6 != null;
        bool hasTrailers = (_forecastInW != null && fcDim > 0)
            || (_calcInW != null && ccDim > 0)
            || (_aheadInW != null && ahDim > 0);
        float[]? allWide = hasTrailers ? pool.Rent(N * nWide) : null;
        try
        {
        for (int r = 0; r < N; r++)
        {
            int t = sample.Types[r];
            int decT = (hasExt && t >= EntStructRef) ? 0 : t;
            int rawOff = r * sample.Width;
            Span<float> featBuf = allFeats.AsSpan(r * _inProjInDim, _inProjInDim);

            // 1a. EmbeddingBag sum over K id slots into featBuf[0..dId)
            featBuf.Slice(0, dId).Clear();
            int idBase = decT * K;
            for (int k = 0; k < K; k++)
            {
                int slot = dec.IdSlot[idBase + k];
                int idx = sample.Raw[rawOff + slot] + dec.IdAdd[idBase + k];
                if (idx < 0) idx = 0;
                int idMax = dec.IdMax[idBase + k];
                if (idx > idMax) idx = idMax;
                int gId = idx + dec.IdOff[idBase + k];
                if (gId > 0 && gId < _mergedIdRows)
                {
                    AddRow(_mergedIdTable, gId, featBuf.Slice(0, dId), dId);
                }
            }

            // 1b. Table-driven FeatureDecoder numeric normalization into wideBuf[0..nWide)
            Array.Clear(wideBuf, 0, nWide);
            int numBase = decT * F;
            for (int j = 0; j < F; j++)
            {
                int wcol = dec.NumWCol[numBase + j];
                if ((uint)wcol >= (uint)nWide) continue;

                int xi = sample.Raw[rawOff + dec.NumSrc[numBase + j]];
                int yi = sample.Raw[rawOff + dec.NumSrc2[numBase + j]];
                float x = xi;
                float y = yi;
                int mode = dec.NumMode[numBase + j];
                float scale = dec.NumScale[numBase + j];
                bool missing = xi == -1;
                float val;
                switch (mode)
                {
                    case ModeLin:
                        val = x * scale;
                        break;
                    case ModeSym:
                        val = Symlog(x * scale);
                        break;
                    case ModeBit:
                        val = ((xi >> dec.NumArg[numBase + j]) & 1) != 0 ? 1f : 0f;
                        break;
                    case ModeEq:
                        val = xi == dec.NumArg[numBase + j] ? 1f : 0f;
                        break;
                    case ModeMiss:
                        val = missing ? 1f : 0f;
                        break;
                    case ModeRatio:
                        val = Math.Clamp(x / MathF.Max(y, 1f), -2f, 2f);
                        break;
                    case ModeSymDiff:
                        val = Symlog((x - y) * scale);
                        break;
                    case ModeSymProd:
                        val = Symlog((x * scale) * y);
                        break;
                    default:
                        val = Symlog(x * scale);
                        break;
                }
                if (dec.NumNull[numBase + j] != 0 && missing)
                {
                    val = 0f;
                }
                wideBuf[wcol] = val;
            }

            wideBuf.AsSpan(0, fcLo).CopyTo(featBuf.Slice(dId, fcLo));
            if (allWide != null)
            {
                wideBuf.AsSpan(0, nWide).CopyTo(allWide.AsSpan(r * nWide, nWide));
            }
        }

        if (N >= 16 && d >= 256)
        {
            Parallel.For(0, MaxWorkers, ParallelOpts, w =>
            {
                PartitionRange(d, MaxWorkers, w, out int oStart, out int oEnd);
                if (oStart < oEnd)
                {
                    LinearBatchRange(allFeats, _inProjInDim, _inProjW, _inProjB, H, d, N, _inProjInDim, oStart, oEnd, addToOutput: false);
                }
            });
        }
        else
        {
            LinearBatchRange(allFeats, _inProjInDim, _inProjW, _inProjB, H, d, N, _inProjInDim, 0, d, addToOutput: false);
        }

        for (int r = 0; r < N; r++)
        {
            int t = sample.Types[r];
            int decT = (hasExt && t >= EntStructRef) ? 0 : t;
            int rawOff = r * sample.Width;
            Span<float> dst = H.AsSpan(r * d, d);

            // Multiseat intent_missing override (exact parity with _project_entities)
            if (isMultiSeat && _multiseatIntentMissing != null &&
                (decT == EntIntent || (ForecastEnabled && decT == EntForecast)))
            {
                ReadOnlySpan<float> featBuf = allFeats.AsSpan(r * _inProjInDim, _inProjInDim);
                for (int o = 0; o < d; o++)
                {
                    float delta = 0f;
                    int wRow = o * _inProjInDim;
                    int msRow = o * 4;
                    for (int m = 0; m < 4; m++)
                    {
                        int col = missCols[m];
                        delta += featBuf[col] * (_multiseatIntentMissing[msRow + m] - _inProjW[wRow + col]);
                    }
                    dst[o] += delta;
                }
            }

            // + type_emb[decT]
            AddRow(_typeEmbW, decT, dst, d);

            // + coop_screen (SEATS only)
            if (_coopScreenW != null && t == EntSeat)
            {
                int screenIdx = (sample.Raw[rawOff + Layout.SeatScreenSlot] >> 1) & 15;
                if (screenIdx > 0)
                {
                    AddRow(_coopScreenW, screenIdx, dst, d);
                }
            }

            // + forecast_in / calc_in / ahead_in
            if (allWide != null)
            {
                if (_forecastInW != null && t == EntForecast && fcDim > 0)
                {
                    LinearNoBiasInto(allWide.AsSpan(r * nWide + fcLo, fcDim), _forecastInW, tmpD, fcDim, d);
                    AddInPlace(dst, tmpD, d);
                }
                else if (_calcInW != null && t >= EntTurn && t <= EntRoute && ccDim > 0)
                {
                    LinearNoBiasInto(allWide.AsSpan(r * nWide + ccLo, ccDim), _calcInW, tmpD, ccDim, d);
                    AddInPlace(dst, tmpD, d);
                }
                else if (_aheadInW != null && t == EntAhead && ahDim > 0)
                {
                    LinearNoBiasInto(allWide.AsSpan(r * nWide + ahLo, ahDim), _aheadInW, tmpD, ahDim, d);
                    AddInPlace(dst, tmpD, d);
                }
            }
        }
        }
        finally
        {
            if (allWide != null) pool.Return(allWide);
        }

        // 1.5. Mechanism modules (RelicMech, ClassMech, TacticalMech, FoolMech, CrystalMech v1/v2)
        float[]? mechGlobalPre = null;
        float[]? mechGlobalPost = null;
        float[]? cmActDelta = null;
        if (_mechShared != null && (_relicMech != null || _classMech != null || _tacticalMech != null || _foolMech != null || _classDeckMech != null || _combatTacticalV2 != null || _pileForecastV1 != null || _macroObsV1 != null))
        {
            mechGlobalPre = new float[d];
            mechGlobalPost = new float[d];
            MechSharedState sh = BuildMechShared(sample);
            if (_relicMech != null) ApplyRelicMech(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
            if (_classMech != null) ApplyClassMech(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
            if (_tacticalMech != null) ApplyTacticalMech(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
            if (_foolMech != null) ApplyFoolMech(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
            if (_classDeckMech != null) ApplyClassDeckMech(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
            if (_combatTacticalV2 != null) ApplyCombatTacticalV2(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
            if (_pileForecastV1 != null) ApplyPileForecastV1(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
            if (_macroObsV1 != null) ApplyMacroObsV1(sample, sh, H, mechGlobalPre, mechGlobalPost, tmpD);
        }
        if (_crystalMech != null) ApplyCrystalMech(sample, H, ref cmActDelta, ref mechGlobalPost, tmpD);
        if (_crystalMechV2 != null) ApplyCrystalMechV2(sample, H, ref cmActDelta, ref mechGlobalPost, tmpD);

        // 2. Relations: tok + link_own + link_rel, kid + link_rel, edge = type_emb + link_rel
        Array.Copy(H, 0, P_v0, 0, v0 * d);
        if (A > 0) Array.Copy(H, a0 * d, P_act, 0, A * d);

        for (int i = 0; i < T; i++)
        {
            Span<float> tokDst = P_v0.AsSpan(i * d, d);
            int r0 = sample.Rel[i * 3 + 0];
            if (r0 >= 0 && r0 < N)
            {
                LinearNoBiasInto(H.AsSpan(r0 * d, d), _linkOwnW, tmpD, d, d);
                AddInPlace(tokDst, tmpD, d);
            }
            int r1 = sample.Rel[i * 3 + 1];
            if (r1 >= 0 && r1 < N)
            {
                LinearNoBiasInto(H.AsSpan(r1 * d, d), _linkRelW, tmpD, d, d);
                AddInPlace(tokDst, tmpD, d);
            }
        }
        for (int ki = 0; ki < Nk; ki++)
        {
            int row = k0 + ki;
            int r1 = sample.Rel[row * 3 + 1];
            if (r1 >= 0 && r1 < N)
            {
                LinearNoBiasInto(H.AsSpan(r1 * d, d), _linkRelW, tmpD, d, d);
                AddInPlace(P_v0.AsSpan(row * d, d), tmpD, d);
            }
        }

        // 3a. Pool VARS -> tokens / kids / actions via phi_var
        float[] normBuf = new float[d];
        float[] mlpBuf = new float[d];
        for (int vi = 0; vi < Nv; vi++)
        {
            int row = v0 + vi;
            int dstIdx = sample.Rel[row * 3 + 0];
            if (dstIdx < 0 || dstIdx >= N) continue;

            NormMlp(H.AsSpan(row * d, d), _phiVar0W, _phiVar0B, _phiVar2W, _phiVar2B, normBuf, mlpBuf, tmpD, d, d);
            if (dstIdx < v0)
            {
                AddInPlace(P_v0.AsSpan(dstIdx * d, d), tmpD, d);
            }
            else if (dstIdx >= a0)
            {
                AddInPlace(P_act.AsSpan((dstIdx - a0) * d, d), tmpD, d);
            }
        }

        // 3a.5 Pre-phi_kid structured / pub_v2 hooks (STRUCT_REF Table 20 & PUB_CARD_META Table 22)
        if (_structuredObs != null) ApplyStructuredObsPreKid(sample, P_v0, k0, v0, tmpD);
        if (_pubV2 != null) ApplyPublicInputsV2PreKid(sample, P_v0, k0, v0, tmpD);

        // 3b. Pool KIDS + EDGES -> tokens via batched phi_kid (with forecast / calc / ahead gates)
        int maxKidEdge = Nk + Ne;
        if (maxKidEdge > 0)
        {
            float[] keNorm = pool.Rent(maxKidEdge * d);
            float[] keHid = pool.Rent(maxKidEdge * d);
            int[] keDst = ArrayPool<int>.Shared.Rent(maxKidEdge);
            float[] keGate = pool.Rent(maxKidEdge);
            try
            {
                int keCount = 0;
                for (int ki = 0; ki < Nk; ki++)
                {
                    int row = k0 + ki;
                    int kt = sample.Types[row];
                    if (hasExt && kt >= EntStructRef) continue; // handled solely by StructuredObs / PublicInputsV2
                    int dstTok = sample.Rel[row * 3 + 0];
                    if (dstTok < 0 || dstTok >= T) continue;

                    float gate = 1f;
                    if (kt == EntForecast && _forecastInW != null) gate = _forecastGate;
                    else if (kt >= EntTurn && kt <= EntRoute && _calcGate != null) gate = _calcGate[kt - EntTurn];
                    else if (kt == EntAhead && _aheadInW != null) gate = _aheadGate;

                    if (gate == 0f) continue;

                    LayerNormNoAffine(P_v0.AsSpan(row * d, d), keNorm.AsSpan(keCount * d, d));
                    keDst[keCount] = dstTok;
                    keGate[keCount] = gate;
                    keCount++;
                }

                if (Ne > 0)
                {
                    // Collect unique valid edge targets to batch _linkRelW across all map edges at once.
                    int[] edgeOther = ArrayPool<int>.Shared.Rent(Ne);
                    float[] edgeRelIn = pool.Rent(Ne * d);
                    float[] edgeRelOut = pool.Rent(Ne * d);
                    try
                    {
                        int nRel = 0;
                        for (int ei = 0; ei < Ne; ei++)
                        {
                            int owner = sample.Edges[ei * 3 + 0];
                            int other = sample.Edges[ei * 3 + 1];
                            if (owner < 0 || owner >= T)
                            {
                                edgeOther[ei] = -1;
                                continue;
                            }
                            if (other >= 0 && other < N)
                            {
                                H.AsSpan(other * d, d).CopyTo(edgeRelIn.AsSpan(nRel * d, d));
                                edgeOther[ei] = nRel++;
                            }
                            else
                            {
                                edgeOther[ei] = -1;
                            }
                        }

                        if (nRel >= 16 && d >= 256)
                        {
                            Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                            {
                                PartitionRange(d, MaxWorkers, w, out int oStart, out int oEnd);
                                if (oStart < oEnd)
                                {
                                    LinearBatchRange(edgeRelIn, d, _linkRelW, default, edgeRelOut, d, nRel, d, oStart, oEnd, addToOutput: false);
                                }
                            });
                        }
                        else if (nRel > 0)
                        {
                            LinearBatchRange(edgeRelIn, d, _linkRelW, default, edgeRelOut, d, nRel, d, 0, d, addToOutput: false);
                        }

                        float[] edgeBuf = new float[d];
                        for (int ei = 0; ei < Ne; ei++)
                        {
                            int owner = sample.Edges[ei * 3 + 0];
                            if (owner < 0 || owner >= T) continue;
                            int dir = sample.Edges[ei * 3 + 2];
                            int edgeType = EntEdgeOut + dir;
                            _typeEmbW.AsSpan(edgeType * d, d).CopyTo(edgeBuf);
                            int relIdx = edgeOther[ei];
                            if (relIdx >= 0)
                            {
                                AddInPlace(edgeBuf, edgeRelOut.AsSpan(relIdx * d, d), d);
                            }
                            LayerNormNoAffine(edgeBuf, keNorm.AsSpan(keCount * d, d));
                            keDst[keCount] = owner;
                            keGate[keCount] = 1f;
                            keCount++;
                        }
                    }
                    finally
                    {
                        pool.Return(edgeRelOut);
                        pool.Return(edgeRelIn);
                        ArrayPool<int>.Shared.Return(edgeOther);
                    }
                }

                if (keCount > 0)
                {
                    if (keCount >= 16 && d >= 256)
                    {
                        Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                        {
                            PartitionRange(d, MaxWorkers, w, out int oStart, out int oEnd);
                            if (oStart < oEnd)
                            {
                                LinearBatchRange(keNorm, d, _phiKid0W, _phiKid0B, keHid, d, keCount, d, oStart, oEnd, addToOutput: false);
                                int len = oEnd - oStart;
                                for (int idx = 0; idx < keCount; idx++)
                                {
                                    GeluTanhInPlace(keHid.AsSpan(idx * d + oStart, len));
                                }
                            }
                        });
                        Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                        {
                            PartitionRange(d, MaxWorkers, w, out int oStart, out int oEnd);
                            if (oStart < oEnd)
                            {
                                LinearBatchRange(keHid, d, _phiKid2W, _phiKid2B, keNorm, d, keCount, d, oStart, oEnd, addToOutput: false);
                            }
                        });
                    }
                    else
                    {
                        LinearBatchRange(keNorm, d, _phiKid0W, _phiKid0B, keHid, d, keCount, d, 0, d, addToOutput: false);
                        GeluTanhInPlace(keHid.AsSpan(0, keCount * d));
                        LinearBatchRange(keHid, d, _phiKid2W, _phiKid2B, keNorm, d, keCount, d, 0, d, addToOutput: false);
                    }

                    for (int idx = 0; idx < keCount; idx++)
                    {
                        float gate = keGate[idx];
                        Span<float> dstSlice = P_v0.AsSpan(keDst[idx] * d, d);
                        ReadOnlySpan<float> srcSlice = keNorm.AsSpan(idx * d, d);
                        if (gate == 1f) AddInPlace(dstSlice, srcSlice, d);
                        else Axpy(dstSlice, srcSlice, gate);
                    }
                }
            }
            finally
            {
                pool.Return(keGate);
                ArrayPool<int>.Shared.Return(keDst);
                pool.Return(keHid);
                pool.Return(keNorm);
            }
        }

        // 3c. Post-phi_kid structured / pub_v2 / calc5 / calc6 / specialist control hooks
        if (_structuredObs != null) ApplyStructuredObsPostKid(sample, P_v0, H, k0, v0, a0, tmpD);
        if (_pubV2 != null) ApplyPublicInputsV2PostKid(sample, P_v0, k0, v0, tmpD);
        if (_calc5 != null) ApplyCalc5InputsPostKid(sample, P_v0, k0, v0, tmpD);
        if (_calc6 != null) ApplyCalc6InputsPostKid(sample, P_v0, k0, v0, tmpD);
        if (_orbControlV1 != null) ApplyOrbControlV1PostKid(sample, P_v0, k0, v0, tmpD);
        float[]? fc1PostGlobal = null;
        if (_foolControlV1 != null) ApplyFoolControlV1PostKid(sample, P_v0, ref fc1PostGlobal, tmpD);
        if (_defectDetailV1 != null) ApplyDefectDetailV1PostKid(sample, P_v0, tmpD);
        if (_ironcladControlV1 != null) ApplyIroncladControlV1PostKid(sample, P_v0, k0, v0, a0, tmpD);
        if (_ironcladControlV2 != null) ApplyIroncladControlV2PostKid(sample, P_v0, k0, v0, a0, tmpD);
        if (_silentControlV1 != null) ApplySilentControlV1PostKid(sample, P_v0, k0, v0, tmpD);
        if (_silentControlV2 != null) ApplySilentControlV2PostKid(sample, P_v0, k0, v0, tmpD);
        if (_coopControlV1 != null) ApplyCoopControlV1PostKid(sample, P_v0, k0, v0, tmpD);
        if (_coopControlV2 != null) ApplyCoopControlV2PostKid(sample, P_v0, k0, v0, a0, tmpD);
        if (_regentControlV1 != null) ApplyRegentControlV1PostKid(sample, P_v0, tmpD);
        if (_necroControlV1 != null) ApplyNecroControlV1PostKid(sample, P_v0, k0, v0, a0, tmpD);
        if (_necroControlV2 != null) ApplyNecroControlV2PostKid(sample, P_v0, k0, v0, a0, tmpD);
        float[]? dts1PostGlobal = null;
        float[]? dts1CardLogitTok = null;
        if (_drawTopSelectV1 != null) ApplyDrawTopSelectV1PostKid(sample, P_v0, k0, v0, a0, ref dts1PostGlobal, ref dts1CardLogitTok, tmpD);

        // 4. Conditioning vector c (d_cond)
        int cDim = DCond;
        float[] cRaw = new float[cDim];
        int ascIdx = Math.Clamp(sample.Cond[0] & 0xFF, 0, 15);
        int seatsIdx = Math.Clamp(sample.Cond[1], 0, 4);
        AddRow(_condAscW, ascIdx, cRaw, cDim);
        AddRow(_condSeatsW, seatsIdx, cRaw, cDim);

        float[] charMean = new float[cDim];
        int charPresent = 0;
        for (int s = 0; s < 4; s++)
        {
            int ch = Math.Clamp(sample.Cond[2 + s], 0, _condCharRows - 1);
            if (ch > 0)
            {
                AddRow(_condCharW, ch, charMean, cDim);
                charPresent++;
            }
        }
        if (charPresent > 0)
        {
            Axpy(cRaw, charMean, 1f / charPresent);
        }

        float[] condHid = new float[cDim];
        float[] condVec = new float[cDim];
        LinearInto(cRaw, _condMlp0W, _condMlp0B, condHid, cDim, cDim);
        GeluTanhInPlace(condHid);
        LinearInto(condHid, _condMlp2W, _condMlp2B, condVec, cDim, cDim);
        if (_planCondEmbW != null)
        {
            AddRow(_planCondEmbW, 0, condVec, cDim); // free plan_idx = 0
        }

        // 5. FiLM Pre-LN Transformer over T tokens (outDim-partitioned tiled GEMM + packed-head Attention)
        for (int i = 0; i < T; i++)
        {
            LayerNorm(P_v0.AsSpan(i * d, d), _inNormW, _inNormB, h.AsSpan(i * d, d));
        }
        if (mechGlobalPre != null)
        {
            AddInPlace(h.AsSpan(0, d), mechGlobalPre, d);
        }
        if (_planGlobalEmbW != null)
        {
            AddRow(_planGlobalEmbW, 0, h.AsSpan(0, d), d);
        }

        float[] film4 = new float[4 * d];
        float attnScale = 1f / MathF.Sqrt(HeadDim);
        bool useParallel = T >= 16 && d >= 256;
        int stride3 = 3 * d;
        int kOffBase = d;
        int vOffBase = 2 * d;

        for (int layer = 0; layer < NLayers; layer++)
        {
            BlockWeights blk = _blocks[layer];
            LinearInto(condVec, blk.FilmW, blk.FilmB, film4, cDim, 4 * d);

            // 5a. Attention sublayer: Pre-LN + FiLM, then outDim-partitioned tiled QKV GEMM
            for (int i = 0; i < T; i++)
            {
                Span<float> lnSlice = lnBuf.AsSpan(i * d, d);
                LayerNormNoAffine(h.AsSpan(i * d, d), lnSlice);
                ApplyFilm(lnSlice, film4.AsSpan(0, d), film4.AsSpan(d, d), d);
            }

            if (useParallel)
            {
                Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                {
                    PartitionRange(stride3, MaxWorkers, w, out int oStart, out int oEnd);
                    if (oStart < oEnd)
                    {
                        LinearBatchRange(lnBuf, d, blk.QkvW, blk.QkvB, qkv, stride3, T, d, oStart, oEnd, addToOutput: false);
                    }
                });
            }
            else
            {
                LinearBatchRange(lnBuf, d, blk.QkvW, blk.QkvB, qkv, stride3, T, d, 0, stride3, addToOutput: false);
            }

            // 5b. Multi-head self-attention with per-head contiguous K/V packing for L1 locality
            if (useParallel)
            {
                Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                {
                    Span<float> kLocal = kPack.AsSpan(w * T * HeadDim, T * HeadDim);
                    Span<float> vLocal = vPack.AsSpan(w * T * HeadDim, T * HeadDim);
                    Span<float> scLocal = scorePack.AsSpan(w * T, T);
                    for (int hd = w; hd < NHeads; hd += MaxWorkers)
                    {
                        ComputeHeadAttention(qkv, attnOut, kLocal, vLocal, scLocal, T, d, stride3, kOffBase, vOffBase, hd * HeadDim, HeadDim, attnScale);
                    }
                });
            }
            else
            {
                Span<float> kLocal = kPack.AsSpan(0, T * HeadDim);
                Span<float> vLocal = vPack.AsSpan(0, T * HeadDim);
                Span<float> scLocal = scorePack.AsSpan(0, T);
                for (int hd = 0; hd < NHeads; hd++)
                {
                    ComputeHeadAttention(qkv, attnOut, kLocal, vLocal, scLocal, T, d, stride3, kOffBase, vOffBase, hd * HeadDim, HeadDim, attnScale);
                }
            }

            // 5c. Output projection (fused residual add into h)
            if (useParallel)
            {
                Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                {
                    PartitionRange(d, MaxWorkers, w, out int oStart, out int oEnd);
                    if (oStart < oEnd)
                    {
                        LinearBatchRange(attnOut, d, blk.ProjW, blk.ProjB, h, d, T, d, oStart, oEnd, addToOutput: true);
                    }
                });
            }
            else
            {
                LinearBatchRange(attnOut, d, blk.ProjW, blk.ProjB, h, d, T, d, 0, d, addToOutput: true);
            }

            // 5d. FFN sublayer: Pre-LN + FiLM, FF1 + fused SIMD GELU, then FF2 + residual add into h
            for (int i = 0; i < T; i++)
            {
                Span<float> lnSlice = lnBuf.AsSpan(i * d, d);
                LayerNormNoAffine(h.AsSpan(i * d, d), lnSlice);
                ApplyFilm(lnSlice, film4.AsSpan(2 * d, d), film4.AsSpan(3 * d, d), d);
            }

            if (useParallel)
            {
                Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                {
                    PartitionRange(DFf, MaxWorkers, w, out int oStart, out int oEnd);
                    if (oStart < oEnd)
                    {
                        LinearBatchRange(lnBuf, d, blk.Ff1W, blk.Ff1B, ffnBuf, DFf, T, d, oStart, oEnd, addToOutput: false);
                        int len = oEnd - oStart;
                        for (int i = 0; i < T; i++)
                        {
                            GeluTanhInPlace(ffnBuf.AsSpan(i * DFf + oStart, len));
                        }
                    }
                });
                Parallel.For(0, MaxWorkers, ParallelOpts, w =>
                {
                    PartitionRange(d, MaxWorkers, w, out int oStart, out int oEnd);
                    if (oStart < oEnd)
                    {
                        LinearBatchRange(ffnBuf, DFf, blk.Ff2W, blk.Ff2B, h, d, T, DFf, oStart, oEnd, addToOutput: true);
                    }
                });
            }
            else
            {
                LinearBatchRange(lnBuf, d, blk.Ff1W, blk.Ff1B, ffnBuf, DFf, T, d, 0, DFf, addToOutput: false);
                GeluTanhInPlace(ffnBuf.AsSpan(0, T * DFf));
                LinearBatchRange(ffnBuf, DFf, blk.Ff2W, blk.Ff2B, h, d, T, DFf, 0, d, addToOutput: true);
            }
        }

        // Final out_norm + post-norm global residuals
        for (int i = 0; i < T; i++)
        {
            LayerNorm(h.AsSpan(i * d, d), _outNormW, _outNormB, normBuf);
            normBuf.CopyTo(h.AsSpan(i * d, d));
        }
        if (mechGlobalPost != null)
        {
            AddInPlace(h.AsSpan(0, d), mechGlobalPost, d);
        }
        if (_planPostEmbW != null)
        {
            AddRow(_planPostEmbW, 0, h.AsSpan(0, d), d);
        }
        if (fc1PostGlobal != null)
        {
            AddInPlace(h.AsSpan(0, d), fc1PostGlobal, d);
        }
        if (dts1PostGlobal != null)
        {
            AddInPlace(h.AsSpan(0, d), dts1PostGlobal, d);
        }

        // 6. Action scoring head
        ReadOnlySpan<float> g = h.AsSpan(0, d);
        float[] ctxTerm = new float[d];
        LinearNoBiasInto(g, _actCtxW, ctxTerm, d, d);

        float[] refConcat = new float[3 * d];
        float[] actVec = new float[d];
        float[] logits = new float[A];
        float[] probs = new float[A];

        for (int i = 0; i < A; i++)
        {
            int row = a0 + i;
            int r0 = sample.Rel[row * 3 + 0];
            int r1 = sample.Rel[row * 3 + 1];
            int r2 = sample.Rel[row * 3 + 2];

            if (r0 >= 0 && r0 < T) h.AsSpan(r0 * d, d).CopyTo(refConcat.AsSpan(0, d));
            else refConcat.AsSpan(0, d).Clear();

            if (r1 >= 0 && r1 < T)
            {
                h.AsSpan(r1 * d, d).CopyTo(refConcat.AsSpan(d, d));
                if (_hasMendTargetGate && r1 >= 2 && r1 < 2 + nSeats)
                {
                    Span<float> tgtSpan = refConcat.AsSpan(d, d);
                    for (int k = 0; k < d; k++) tgtSpan[k] *= _mendTargetGate;
                }
            }
            else refConcat.AsSpan(d, d).Clear();

            if (r2 >= 0 && r2 < T) h.AsSpan(r2 * d, d).CopyTo(refConcat.AsSpan(2 * d, d));
            else refConcat.AsSpan(2 * d, d).Clear();

            P_act.AsSpan(i * d, d).CopyTo(actVec);
            LinearNoBiasInto(refConcat, _actRefsW, tmpD, 3 * d, d);
            AddInPlace(actVec, tmpD, d);
            AddInPlace(actVec, ctxTerm, d);
            if (cmActDelta != null)
            {
                AddInPlace(actVec, cmActDelta.AsSpan(i * d, d), d);
            }

            LayerNormNoAffine(actVec, normBuf);
            LinearInto(normBuf, _actScore1W, _actScore1B, mlpBuf, d, d);
            GeluTanhInPlace(mlpBuf);
            float logit = Dot(mlpBuf, _actScore3W);
            if (dts1CardLogitTok != null && r0 >= 0 && r0 < T)
            {
                logit += dts1CardLogitTok[r0];
            }
            logits[i] = logit;
        }

        // Apply optional banned action indices (e.g. CycleBan)
        if (!bannedActions.IsEmpty && A > 1)
        {
            for (int i = 0; i < bannedActions.Length; i++)
            {
                int bIdx = bannedActions[i];
                if (bIdx >= 0 && bIdx < A) logits[bIdx] = float.NegativeInfinity;
            }
        }

        float maxLogit = float.NegativeInfinity;
        int bestAct = -1;
        for (int i = 0; i < A; i++)
        {
            if (logits[i] > maxLogit)
            {
                maxLogit = logits[i];
                bestAct = i;
            }
        }

        if (bestAct >= 0 && float.IsFinite(maxLogit))
        {
            float sumP = 0f;
            for (int i = 0; i < A; i++)
            {
                if (float.IsFinite(logits[i]))
                {
                    float p = MathF.Exp(logits[i] - maxLogit);
                    probs[i] = p;
                    sumP += p;
                }
            }
            if (sumP > 0f)
            {
                float inv = 1f / sumP;
                for (int i = 0; i < A; i++) probs[i] *= inv;
            }
        }

        // 7. Value & Auxiliary heads on global token g = h[0]
        float value;
        if (ValueBins > 0 && _valDist0W != null && _valCenters != null)
        {
            float[] vLogits = new float[ValueBins];
            NormMlp(g, _valDist0W, _valDist0B!, _valDist2W!, _valDist2B!, normBuf, mlpBuf, vLogits, d, ValueBins);
            float vmax = float.NegativeInfinity;
            for (int b = 0; b < ValueBins; b++) if (vLogits[b] > vmax) vmax = vLogits[b];
            float vsum = 0f;
            for (int b = 0; b < ValueBins; b++) { vLogits[b] = MathF.Exp(vLogits[b] - vmax); vsum += vLogits[b]; }
            value = 0f;
            for (int b = 0; b < ValueBins; b++) value += (vLogits[b] / vsum) * _valCenters[b];
        }
        else
        {
            float[] vOut = new float[1];
            NormMlp(g, _value0W!, _value0B!, _value2W!, _value2B!, normBuf, mlpBuf, vOut, d, 1);
            value = vOut[0];
        }

        float[] auxOut = new float[3];
        NormMlp(g, _aux0W, _aux0B, _aux2W, _aux2B, normBuf, mlpBuf, auxOut, d, 3);
        float pwin = Sigmoid(auxOut[0]);
        float remFloors = auxOut[1] * FloorsScale;
        float postHp = auxOut[2];
        if (isMultiSeat && !MultiSeatOutcomeHeads)
        {
            pwin = float.NaN;
            remFloors = float.NaN;
        }

        return new SpireNetPrediction
        {
            Logits = logits,
            Probabilities = probs,
            BestAction = bestAct,
            Value = value,
            WinProbability = pwin,
            PredictedRemainingFloors = remFloors,
            PredictedPostHpRatio = postHp,
        };
        }
        finally
        {
            pool.Return(scorePack);
            pool.Return(vPack);
            pool.Return(kPack);
            pool.Return(ffnBuf);
            pool.Return(attnOut);
            pool.Return(qkv);
            pool.Return(lnBuf);
            pool.Return(h);
            pool.Return(P_act);
            pool.Return(P_v0);
            pool.Return(allFeats);
            pool.Return(H);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ComputeHeadAttention(
        float[] qkv,
        float[] attnOut,
        Span<float> kLocal,
        Span<float> vLocal,
        Span<float> scLocal,
        int T,
        int d,
        int stride3,
        int kOffBase,
        int vOffBase,
        int hdOff,
        int headDim,
        float attnScale)
    {
        for (int j = 0; j < T; j++)
        {
            qkv.AsSpan(j * stride3 + kOffBase + hdOff, headDim).CopyTo(kLocal.Slice(j * headDim, headDim));
            qkv.AsSpan(j * stride3 + vOffBase + hdOff, headDim).CopyTo(vLocal.Slice(j * headDim, headDim));
        }

        if (headDim == 64 && Fma.IsSupported && Vector256.IsHardwareAccelerated)
        {
            ref float vBase = ref MemoryMarshal.GetReference(vLocal);
            for (int i = 0; i < T; i++)
            {
                ReadOnlySpan<float> qi = qkv.AsSpan(i * stride3 + hdOff, 64);
                for (int j = 0; j < T; j++)
                {
                    scLocal[j] = Dot(qi, kLocal.Slice(j * 64, 64)) * attnScale;
                }
                SoftmaxInPlace(scLocal);

                // Keep all 64 output lanes in 8 AVX2 accumulators across j to eliminate T-1 redundant stores.
                Vector256<float> o0 = Vector256<float>.Zero, o1 = Vector256<float>.Zero;
                Vector256<float> o2 = Vector256<float>.Zero, o3 = Vector256<float>.Zero;
                Vector256<float> o4 = Vector256<float>.Zero, o5 = Vector256<float>.Zero;
                Vector256<float> o6 = Vector256<float>.Zero, o7 = Vector256<float>.Zero;
                for (int j = 0; j < T; j++)
                {
                    var wv = Vector256.Create(scLocal[j]);
                    ref float vj = ref Unsafe.Add(ref vBase, (nuint)(j * 64));
                    o0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 0), wv, o0);
                    o1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 8), wv, o1);
                    o2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 16), wv, o2);
                    o3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 24), wv, o3);
                    o4 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 32), wv, o4);
                    o5 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 40), wv, o5);
                    o6 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 48), wv, o6);
                    o7 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref vj, 56), wv, o7);
                }
                ref float dst = ref attnOut[i * d + hdOff];
                o0.StoreUnsafe(ref dst, 0);
                o1.StoreUnsafe(ref dst, 8);
                o2.StoreUnsafe(ref dst, 16);
                o3.StoreUnsafe(ref dst, 24);
                o4.StoreUnsafe(ref dst, 32);
                o5.StoreUnsafe(ref dst, 40);
                o6.StoreUnsafe(ref dst, 48);
                o7.StoreUnsafe(ref dst, 56);
            }
            return;
        }

        for (int i = 0; i < T; i++)
        {
            ReadOnlySpan<float> qi = qkv.AsSpan(i * stride3 + hdOff, headDim);
            for (int j = 0; j < T; j++)
            {
                scLocal[j] = Dot(qi, kLocal.Slice(j * headDim, headDim)) * attnScale;
            }
            SoftmaxInPlace(scLocal);
            Span<float> outSlice = attnOut.AsSpan(i * d + hdOff, headDim);
            outSlice.Clear();
            for (int j = 0; j < T; j++)
            {
                Axpy(outSlice, vLocal.Slice(j * headDim, headDim), scLocal[j]);
            }
        }
    }

    // Aligns output partitions to 16 floats (64-byte cache line) so parallel writers avoid false sharing.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PartitionRange(int total, int workers, int w, out int start, out int end)
    {
        int chunks = (total + 15) >> 4;
        start = Math.Min(total, ((chunks * w) / workers) << 4);
        end = Math.Min(total, ((chunks * (w + 1)) / workers) << 4);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Symlog(float x)
    {
        if (x == 0f) return 0f;
        float mag = MathF.Log(1f + MathF.Abs(x));
        float res = x < 0f ? -mag : mag;
        return Math.Clamp(res, -SymlogClip, SymlogClip);
    }

    private static void NormMlp(
        ReadOnlySpan<float> src,
        float[] w0, float[] b0,
        float[] w2, float[] b2,
        Span<float> normBuf, Span<float> hidBuf, Span<float> dst,
        int d, int outDim)
    {
        LayerNormNoAffine(src, normBuf);
        LinearInto(normBuf, w0, b0, hidBuf, d, d);
        GeluTanhInPlace(hidBuf);
        LinearInto(hidBuf, w2, b2, dst, d, outDim);
    }
}
