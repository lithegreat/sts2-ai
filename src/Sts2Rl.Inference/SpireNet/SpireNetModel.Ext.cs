using System;
using System.Collections.Generic;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

public sealed partial class SpireNetModel
{
    private void CopyIdRowOrZero(int idx, bool valid, Span<float> dst)
    {
        int dId = DId;
        if (valid && idx >= 0 && idx < _mergedIdRows)
        {
            _mergedIdTable.AsSpan(idx * dId, dId).CopyTo(dst);
        }
        else if (_mergedIdRows > 0)
        {
            _mergedIdTable.AsSpan(0, dId).CopyTo(dst);
        }
        else
        {
            dst.Clear();
        }
    }

    // ------------------------------------------------------------------ StructuredObs: Pre-phi_kid (Table 20 STRUCT_REF)
    private void ApplyStructuredObsPreKid(SpireNetSample sample, float[] P_v0, int k0, int v0, float[] tmpD)
    {
        StructuredObsData so = _structuredObs!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        int dId = DId;
        int dSr = so.DSr;
        int inDim = 3 * dId + 16 + 6;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        float[] srIn = new float[inDim];
        float[] srLn = new float[inDim];
        float[] srHid = new float[dSr];

        for (int row = k0; row < v0; row++)
        {
            if (types[row] != EntStructRef) continue;
            int owner = rel[row * 3];
            if (owner < 0 || owner >= v0) continue;

            int ro = row * W;
            int role = raw[ro + so.SrRole];
            int vid = raw[ro + so.SrVid];
            int up = raw[ro + so.SrUp];
            int ench = raw[ro + so.SrEnch];
            int cnt = raw[ro + so.SrCnt];

            bool isCt = role == 1;
            bool isCh = role is 2 or 3;
            bool isCd = role is 4 or 5;
            bool isRl = role is 6 or 7;

            if (isCt)
            {
                int ctIdx = Math.Clamp(vid, 0, 31);
                so.SrCardTypeEmbW.AsSpan(ctIdx * dId, dId).CopyTo(srIn.AsSpan(0, dId));
            }
            else
            {
                bool chOk = isCh && vid > 0 && vid < so.CharRows;
                bool cdOk = isCd && vid > 0 && vid < so.CardRows;
                bool rlOk = isRl && vid > 0 && vid < so.RelicRows;
                int tblIdx = chOk ? (so.CharOff + vid) : (rlOk ? (so.RelicOff + vid) : (so.CardOff + vid));
                CopyIdRowOrZero(tblIdx, chOk || cdOk || rlOk, srIn.AsSpan(0, dId));
            }

            int upCl = Math.Clamp(up, 0, so.CardLevels - 1);
            bool stCdOk = isCd && vid > 0 && vid < so.CardStRows;
            bool stRlOk = isRl && vid > 0 && vid < so.RelicStRows;
            int stIdx = stRlOk ? (so.RelicStOff + vid) : (so.CardStOff + vid * so.CardLevels + upCl);
            CopyIdRowOrZero(stIdx, stCdOk || stRlOk, srIn.AsSpan(dId, dId));

            bool enOk = isCd && ench > 0 && ench < so.EnchRows;
            CopyIdRowOrZero(so.EnchOff + ench, enOk, srIn.AsSpan(2 * dId, dId));

            int rIdx = Math.Clamp(role, 0, 7);
            so.SrRoleEmbW.AsSpan(rIdx * 16, 16).CopyTo(srIn.AsSpan(3 * dId, 16));

            int nBase = 3 * dId + 16;
            srIn[nBase + 0] = Symlog(cnt);
            srIn[nBase + 1] = cnt == 1 ? 1f : 0f;
            srIn[nBase + 2] = cnt >= 2 ? 1f : 0f;
            srIn[nBase + 3] = up * 0.5f;
            srIn[nBase + 4] = up > 0 ? 1f : 0f;
            srIn[nBase + 5] = enOk ? 1f : 0f;

            LayerNormNoAffine(srIn, srLn);
            LinearInto(srLn, so.SrInW, so.SrInB, srHid, inDim, dSr);
            GeluTanhInPlace(srHid);

            LinearNoBiasInto(srHid, so.SrOwnerOutW, tmpD, dSr, d);
            AddInPlace(P_v0.AsSpan(owner * d, d), tmpD, d);

            int srTok = owner < T ? owner : rel[owner * 3];
            if (srTok >= 0 && srTok < T)
            {
                LinearNoBiasInto(srHid, so.SrGlobalOutW, tmpD, dSr, d);
                AddInPlace(P_v0.AsSpan(0, d), tmpD, d); // GLOBAL token (row 0)
            }
        }
    }

    // ------------------------------------------------------------------ StructuredObs: Post-phi_kid (FORECAST grouping + AoE)
    private void ApplyStructuredObsPostKid(SpireNetSample sample, float[] P_tok, float[] H, int k0, int v0, int a0, float[] tmpD)
    {
        StructuredObsData so = _structuredObs!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        int dId = DId;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        // Feature B: FORECAST hierarchical (owner, ahead, cand) grouping
        if (so.HasForecast && so.FcIntentInW != null && so.FcCandInW != null && so.FcCandOutW != null)
        {
            int dFc = so.DFc;
            var groups = new Dictionary<int, (float[] SumH, int Cnt, float TotDmg0, float SumProb, float SumNcand, int Owner, int Ahead, int Cls, int Mord, int Sord)>();
            float[] itIn = new float[dId + 17];
            float[] itHid = new float[dFc];

            for (int row = k0; row < v0; row++)
            {
                if (types[row] != EntForecast) continue;
                int owner = rel[row * 3];
                if (owner < 0 || owner >= T) continue;

                int ro = row * W;
                int itRaw = raw[ro + so.FcItype];
                bool itOk = itRaw > 0 && itRaw < so.ItRows;
                CopyIdRowOrZero(so.ItOff + itRaw, itOk, itIn.AsSpan(0, dId));

                float hits = raw[ro + so.FcHits];
                float hitsCl = MathF.Max(1f, hits);
                float ccnt = raw[ro + so.FcCcnt];
                int fl = raw[ro + so.FcFlags];

                int[] dmgCols = { so.FcDmg0, so.FcDmg1, so.FcDmg2, so.FcDmg3 };
                float totDmg0 = 0f;
                itIn[dId + 0] = hits * 0.2f;
                itIn[dId + 1] = ccnt * 0.2f;
                for (int k = 0; k < 4; k++)
                {
                    float dm = raw[ro + dmgCols[k]];
                    bool miss = dm == -1f;
                    itIn[dId + 2 + k] = miss ? 0f : Symlog(dm);
                    itIn[dId + 6 + k] = miss ? 1f : 0f;
                    float td = miss ? 0f : MathF.Max(0f, dm) * hitsCl;
                    if (k == 0) totDmg0 = td;
                    itIn[dId + 10 + k] = miss ? 0f : Symlog(td);
                }
                itIn[dId + 14] = ((fl >> 0) & 1);
                itIn[dId + 15] = ((fl >> 1) & 1);
                itIn[dId + 16] = ((fl >> 2) & 1);

                LinearInto(itIn, so.FcIntentInW, so.FcIntentInB!, itHid, dId + 17, dFc);
                GeluTanhInPlace(itHid);

                int aheadRaw = raw[ro + so.FcAhead];
                int candRaw = raw[ro + so.FcCand];
                int clsRaw = raw[ro + so.FcCls];
                int mordRaw = raw[ro + so.FcMord];
                int sordRaw = raw[ro + so.FcSord];
                float prob = Math.Clamp((float)raw[ro + so.FcProb], 0f, 10000f) * 1e-4f;
                float ncand = raw[ro + so.FcNcand] * 0.25f;

                int aheadIdx = Math.Clamp(aheadRaw - 1, 0, 1);
                int candIdx = candRaw >= 0 ? Math.Clamp(candRaw, 0, 5) : 6;
                int key = owner * 14 + aheadIdx * 7 + candIdx;

                if (!groups.TryGetValue(key, out var g))
                {
                    float[] sumArr = new float[dFc];
                    Array.Copy(itHid, sumArr, dFc);
                    groups[key] = (sumArr, 1, totDmg0, prob, ncand, owner, aheadRaw, clsRaw, mordRaw, sordRaw);
                }
                else
                {
                    AddInPlace(g.SumH, itHid, dFc);
                    groups[key] = (
                        g.SumH,
                        g.Cnt + 1,
                        g.TotDmg0 + totDmg0,
                        g.SumProb + prob,
                        g.SumNcand + ncand,
                        Math.Max(g.Owner, owner),
                        Math.Max(g.Ahead, aheadRaw),
                        Math.Max(g.Cls, clsRaw),
                        Math.Max(g.Mord, mordRaw),
                        Math.Max(g.Sord, sordRaw));
                }
            }

            if (groups.Count > 0)
            {
                int candInDim = dFc + 32 + 14;
                float[] candIn = new float[candInDim];
                float[] candLn = new float[candInDim];
                float[] candH = new float[dFc];
                float[] candRepr = new float[2 * dFc];

                foreach (var g in groups.Values)
                {
                    float invCnt = 1f / g.Cnt;
                    float cProb = g.SumProb * invCnt;
                    float cNcand = g.SumNcand * invCnt;
                    int mordIdx = g.Mord >= 0 ? Math.Clamp(g.Mord + 1, 1, 32) : 0;
                    int sordIdx = g.Sord >= 0 ? Math.Clamp(g.Sord + 1, 1, 32) : 0;

                    Array.Copy(g.SumH, 0, candIn, 0, dFc);
                    so.FcMoveOrdEmbW!.AsSpan(mordIdx * 16, 16).CopyTo(candIn.AsSpan(dFc, 16));
                    so.FcShownOrdEmbW!.AsSpan(sordIdx * 16, 16).CopyTo(candIn.AsSpan(dFc + 16, 16));
                    int sc = dFc + 32;
                    candIn[sc + 0] = g.Ahead == 1 ? 1f : 0f;
                    candIn[sc + 1] = g.Ahead == 2 ? 1f : 0f;
                    candIn[sc + 2] = g.Cls == 0 ? 1f : 0f;
                    candIn[sc + 3] = g.Cls == 1 ? 1f : 0f;
                    candIn[sc + 4] = g.Cls == 2 ? 1f : 0f;
                    candIn[sc + 5] = g.Cls == 3 ? 1f : 0f;
                    candIn[sc + 6] = cProb;
                    candIn[sc + 7] = cNcand;
                    candIn[sc + 8] = g.Cnt * 0.25f;
                    candIn[sc + 9] = g.Cnt >= 2 ? 1f : 0f;
                    candIn[sc + 10] = Symlog(g.TotDmg0);
                    candIn[sc + 11] = (g.Mord >= 0 && g.Mord == g.Sord) ? 1f : 0f;
                    candIn[sc + 12] = g.Mord < 0 ? 1f : 0f;
                    candIn[sc + 13] = g.Sord < 0 ? 1f : 0f;

                    LayerNormNoAffine(candIn, candLn);
                    LinearInto(candLn, so.FcCandInW, so.FcCandInB!, candH, candInDim, dFc);
                    GeluTanhInPlace(candH);
                    for (int k = 0; k < dFc; k++)
                    {
                        candRepr[k] = candH[k] * cProb;
                        candRepr[dFc + k] = candH[k];
                    }
                    LinearNoBiasInto(candRepr, so.FcCandOutW, tmpD, 2 * dFc, d);
                    AddInPlace(P_tok.AsSpan(g.Owner * d, d), tmpD, d);
                }
            }
        }

        // Feature A: AoE per-target var <-> card/creature bidirectional residual
        int dAoe = so.DAoe;
        float[] aoeCat = new float[2 * d];
        float[] aoeHid = new float[dAoe];
        // Note: Python reads src_h and tgt_h from P_tok before adding all AoE deltas.
        List<(int Dst, float[] Delta)>? aoeDeltas = null;
        for (int row = v0; row < a0; row++)
        {
            int srcTok = rel[row * 3 + 0];
            int tgtTok = rel[row * 3 + 1];
            if (srcTok < 0 || srcTok >= T || tgtTok < 0 || tgtTok >= T) continue;

            aoeDeltas ??= new List<(int, float[])>(8);
            // to_tgt: [src_h, vh]
            P_tok.AsSpan(srcTok * d, d).CopyTo(aoeCat.AsSpan(0, d));
            H.AsSpan(row * d, d).CopyTo(aoeCat.AsSpan(d, d));
            LinearInto(aoeCat, so.AoeToTgtInW, so.AoeToTgtInB, aoeHid, 2 * d, dAoe);
            GeluTanhInPlace(aoeHid);
            float[] dTgt = new float[d];
            LinearNoBiasInto(aoeHid, so.AoeToTgtOutW, dTgt, dAoe, d);
            aoeDeltas.Add((tgtTok, dTgt));

            // to_src: [tgt_h, vh]
            P_tok.AsSpan(tgtTok * d, d).CopyTo(aoeCat.AsSpan(0, d));
            LinearInto(aoeCat, so.AoeToSrcInW, so.AoeToSrcInB, aoeHid, 2 * d, dAoe);
            GeluTanhInPlace(aoeHid);
            float[] dSrc = new float[d];
            LinearNoBiasInto(aoeHid, so.AoeToSrcOutW, dSrc, dAoe, d);
            aoeDeltas.Add((srcTok, dSrc));
        }
        if (aoeDeltas != null)
        {
            for (int i = 0; i < aoeDeltas.Count; i++)
            {
                AddInPlace(P_tok.AsSpan(aoeDeltas[i].Dst * d, d), aoeDeltas[i].Delta, d);
            }
        }
    }

    // ------------------------------------------------------------------ PublicInputsV2: Pre-phi_kid (Table 22 PUB_CARD_META)
    private void ApplyPublicInputsV2PreKid(SpireNetSample sample, float[] P_v0, int k0, int v0, float[] tmpD)
    {
        PublicInputsV2Data pv = _pubV2!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        int dId = DId;
        int dPcm = pv.DPcm;
        int inDim = 3 * dId + 16 + 25;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        float[] pcmIn = new float[inDim];
        float[] pcmLn = new float[inDim];
        float[] pcmHid = new float[dPcm];

        for (int row = k0; row < v0; row++)
        {
            if (types[row] != EntPubCardMeta) continue;
            int owner = rel[row * 3];
            if (owner < 0 || owner >= v0) continue;

            int ro = row * W;
            int role = raw[ro + pv.PcmRole];
            int cid = raw[ro + pv.PcmCid];
            int up = raw[ro + pv.PcmUp];
            int ench = raw[ro + pv.PcmEnch];
            int eamt = raw[ro + pv.PcmEamt];
            int ecost = raw[ro + pv.PcmEcost];
            int bdmg = raw[ro + pv.PcmBdmg];
            int bblk = raw[ro + pv.PcmBblk];
            int rep = raw[ro + pv.PcmRep];
            int fl = raw[ro + pv.PcmFlags];
            int cnt = raw[ro + pv.PcmCnt];

            bool cdOk = cid > 0 && cid < pv.CardRows;
            CopyIdRowOrZero(pv.CardOff + cid, cdOk, pcmIn.AsSpan(0, dId));

            int upCl = Math.Clamp(up, 0, pv.CardLevels - 1);
            bool stOk = cid > 0 && cid < pv.CardStRows;
            CopyIdRowOrZero(pv.CardStOff + cid * pv.CardLevels + upCl, stOk, pcmIn.AsSpan(dId, dId));

            bool enOk = ench > 0 && ench < pv.EnchRows;
            CopyIdRowOrZero(pv.EnchOff + ench, enOk, pcmIn.AsSpan(2 * dId, dId));

            int rIdx = Math.Clamp(role, 0, 7);
            pv.PcmRoleEmbW.AsSpan(rIdx * 16, 16).CopyTo(pcmIn.AsSpan(3 * dId, 16));

            int nBase = 3 * dId + 16;
            bool eamtMiss = eamt < 0, ecostMiss = ecost < 0, bdmgMiss = bdmg < 0, bblkMiss = bblk < 0;
            pcmIn[nBase + 0] = Symlog(cnt);
            pcmIn[nBase + 1] = cnt == 1 ? 1f : 0f;
            pcmIn[nBase + 2] = cnt >= 2 ? 1f : 0f;
            pcmIn[nBase + 3] = up * 0.5f;
            pcmIn[nBase + 4] = up > 0 ? 1f : 0f;
            pcmIn[nBase + 5] = enOk ? 1f : 0f;
            pcmIn[nBase + 6] = eamtMiss ? 1f : 0f;
            pcmIn[nBase + 7] = eamtMiss ? 0f : Symlog(MathF.Max(0f, eamt));
            pcmIn[nBase + 8] = ecostMiss ? 1f : 0f;
            pcmIn[nBase + 9] = ecostMiss ? 0f : MathF.Max(0f, ecost) * 0.2f;
            pcmIn[nBase + 10] = (!ecostMiss && ecost == 0) ? 1f : 0f;
            pcmIn[nBase + 11] = (!ecostMiss && ecost == 1) ? 1f : 0f;
            pcmIn[nBase + 12] = (!ecostMiss && ecost == 2) ? 1f : 0f;
            pcmIn[nBase + 13] = (!ecostMiss && ecost >= 3) ? 1f : 0f;
            pcmIn[nBase + 14] = bdmgMiss ? 1f : 0f;
            pcmIn[nBase + 15] = bdmgMiss ? 0f : Symlog(MathF.Max(0f, bdmg));
            pcmIn[nBase + 16] = bblkMiss ? 1f : 0f;
            pcmIn[nBase + 17] = bblkMiss ? 0f : Symlog(MathF.Max(0f, bblk));
            pcmIn[nBase + 18] = MathF.Max(0f, rep) / 3f;
            pcmIn[nBase + 19] = rep > 0 ? 1f : 0f;
            pcmIn[nBase + 20] = ((fl >> 0) & 1);
            pcmIn[nBase + 21] = ((fl >> 1) & 1);
            pcmIn[nBase + 22] = ((fl >> 2) & 1);
            pcmIn[nBase + 23] = ((fl >> 3) & 1);
            pcmIn[nBase + 24] = ((fl >> 4) & 1);

            LayerNormNoAffine(pcmIn, pcmLn);
            LinearInto(pcmLn, pv.PcmInW, pv.PcmInB, pcmHid, inDim, dPcm);
            GeluTanhInPlace(pcmHid);

            LinearNoBiasInto(pcmHid, pv.PcmOwnerOutW, tmpD, dPcm, d);
            AddInPlace(P_v0.AsSpan(owner * d, d), tmpD, d);

            int pcmTok = owner < T ? owner : rel[owner * 3];
            if (pcmTok >= 0 && pcmTok < T)
            {
                LinearNoBiasInto(pcmHid, pv.PcmGlobalOutW, tmpD, dPcm, d);
                AddInPlace(P_v0.AsSpan(0, d), tmpD, d);
            }
        }
    }

    // ------------------------------------------------------------------ PublicInputsV2: Post-phi_kid (Relic Armed + Tables 21, 23..26)
    private void ApplyPublicInputsV2PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, float[] tmpD)
    {
        PublicInputsV2Data pv = _pubV2!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        int dId = DId;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        // 1. Item #3: RelicFlag.TRIGGER_ARMED -> owning RELIC token
        int relInDim = dId + 1;
        float[] relIn = new float[relInDim];
        float[] relLn = new float[relInDim];
        float[] relHid = new float[pv.DRel];
        int actSeat = 0;
        for (int r = 0; r < T; r++)
        {
            int ty = types[r];
            int ro = r * W;
            if (ty == EntDecision) actSeat = Math.Clamp((int)raw[ro + pv.DecActSeat], 0, 3);
            if (ty == EntRelic && ((raw[ro + pv.RFlags] >> 3) & 1) != 0)
            {
                int rid = raw[ro + pv.RId];
                bool ok = rid > 0 && rid < pv.RelicRows;
                CopyIdRowOrZero(pv.RelicOff + rid, ok, relIn.AsSpan(0, dId));
                relIn[dId] = 1f;
                LayerNormNoAffine(relIn, relLn);
                LinearInto(relLn, pv.RelicArmedInW, pv.RelicArmedInB, relHid, relInDim, pv.DRel);
                GeluTanhInPlace(relHid);
                LinearNoBiasInto(relHid, pv.RelicArmedOutW, tmpD, pv.DRel, d);
                AddInPlace(P_tok.AsSpan(r * d, d), tmpD, d);
            }
        }

        if (k0 >= v0) return;

        // Acting-seat gold for PUB_RUN & PUB_PARENT_MENU
        float goldB = 0f;
        for (int r = 0; r < T; r++)
        {
            if (types[r] == EntSeat && raw[r * W + pv.SeatId] == actSeat)
            {
                goldB += MathF.Max(0f, raw[r * W + pv.SeatGold]);
            }
        }

        for (int row = k0; row < v0; row++)
        {
            int ty = types[row];
            int owner = rel[row * 3];
            if (owner < 0 || owner >= T) continue;
            int ro = row * W;

            if (ty == EntPubRun)
            {
                int inDim = 2 * dId + 19;
                float[] prIn = new float[inDim];
                float[] prLn = new float[inDim];
                float[] prHid = new float[pv.DPrun];

                float remUsed = MathF.Max(0f, raw[ro + pv.PrRemUsed]);
                float remPrice = MathF.Max(0f, raw[ro + pv.PrRemPrice]);
                float normVis = MathF.Max(0f, raw[ro + pv.PrNormVis]);
                float eliteVis = MathF.Max(0f, raw[ro + pv.PrEliteVis]);
                float weakLen = MathF.Max(0f, raw[ro + pv.PrWeakLen]);
                int lastNorm = raw[ro + pv.PrLastNorm];
                int lastElite = raw[ro + pv.PrLastElite];
                bool lnOk = lastNorm > 0 && lastNorm < pv.EncRows;
                bool leOk = lastElite > 0 && lastElite < pv.EncRows;

                CopyIdRowOrZero(pv.EncOff + lastNorm, lnOk, prIn.AsSpan(0, dId));
                CopyIdRowOrZero(pv.EncOff + lastElite, leOk, prIn.AsSpan(dId, dId));

                int nb = 2 * dId;
                prIn[nb + 0] = remUsed * 0.2f;
                prIn[nb + 1] = Symlog(remUsed);
                prIn[nb + 2] = remPrice * 0.005f;
                prIn[nb + 3] = Symlog(remPrice);
                prIn[nb + 4] = goldB >= remPrice ? 1f : 0f;
                prIn[nb + 5] = Symlog(goldB - remPrice);
                prIn[nb + 6] = Math.Clamp(remPrice / MathF.Max(1f, goldB), 0f, 4f) * 0.25f;
                prIn[nb + 7] = normVis * 0.1f;
                prIn[nb + 8] = eliteVis * 0.25f;
                prIn[nb + 9] = weakLen * 0.25f;
                prIn[nb + 10] = MathF.Max(0f, weakLen - normVis) * 0.25f;
                prIn[nb + 11] = normVis < weakLen ? 1f : 0f;
                prIn[nb + 12] = lnOk ? 1f : 0f;
                prIn[nb + 13] = leOk ? 1f : 0f;
                prIn[nb + 14] = Math.Clamp((float)raw[ro + pv.PrPMon], 0f, 10000f) * 1e-4f;
                prIn[nb + 15] = Math.Clamp((float)raw[ro + pv.PrPEl], 0f, 10000f) * 1e-4f;
                prIn[nb + 16] = Math.Clamp((float)raw[ro + pv.PrPTr], 0f, 10000f) * 1e-4f;
                prIn[nb + 17] = Math.Clamp((float)raw[ro + pv.PrPSh], 0f, 10000f) * 1e-4f;
                prIn[nb + 18] = Math.Clamp((float)raw[ro + pv.PrPEv], 0f, 10000f) * 1e-4f;

                LayerNormNoAffine(prIn, prLn);
                LinearInto(prLn, pv.PrunInW, pv.PrunInB, prHid, inDim, pv.DPrun);
                GeluTanhInPlace(prHid);
                LinearNoBiasInto(prHid, pv.PrunOutW, tmpD, pv.DPrun, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
            }
            else if (ty == EntPubFoePassive)
            {
                float endDmg = MathF.Max(0f, raw[ro + pv.PfEnd]);
                float nextDmg = MathF.Max(0f, raw[ro + pv.PfNext]);
                int stuckI = Math.Max(0, (int)raw[ro + pv.PfStuck]);
                int pfFl = raw[ro + pv.PfFlags];
                if (endDmg <= 0f && nextDmg <= 0f && stuckI <= 0 && pfFl == 0) continue;

                int inDim = 16 + 18;
                float[] pfIn = new float[inDim];
                float[] pfLn = new float[inDim];
                float[] pfHid = new float[pv.DPfoe];

                pv.PfoeStuckEmbW.AsSpan(Math.Clamp(stuckI, 0, 15) * 16, 16).CopyTo(pfIn.AsSpan(0, 16));
                float ehp = types[owner] == EntCreature
                    ? (MathF.Max(0f, raw[owner * W + pv.CreHp]) + MathF.Max(0f, raw[owner * W + pv.CreBlock]))
                    : 0f;
                float ehpSafe = MathF.Max(1f, ehp);

                pfIn[16 + 0] = Symlog(endDmg);
                pfIn[16 + 1] = endDmg > 0f ? 1f : 0f;
                pfIn[16 + 2] = Math.Clamp(endDmg / ehpSafe, 0f, 2f);
                pfIn[16 + 3] = Symlog(ehp - endDmg);
                pfIn[16 + 4] = Symlog(nextDmg);
                pfIn[16 + 5] = nextDmg > 0f ? 1f : 0f;
                pfIn[16 + 6] = Math.Clamp(nextDmg / ehpSafe, 0f, 2f);
                pfIn[16 + 7] = Symlog(ehp - nextDmg);
                pfIn[16 + 8] = stuckI * 0.25f;
                pfIn[16 + 9] = Symlog(stuckI);
                pfIn[16 + 10] = stuckI > 0 ? 1f : 0f;
                for (int b = 0; b < 7; b++) pfIn[16 + 11 + b] = ((pfFl >> b) & 1);

                LayerNormNoAffine(pfIn, pfLn);
                LinearInto(pfLn, pv.PfoeInW, pv.PfoeInB, pfHid, inDim, pv.DPfoe);
                GeluTanhInPlace(pfHid);
                LinearNoBiasInto(pfHid, pv.PfoeOutW, tmpD, pv.DPfoe, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
            }
            else if (ty == EntPubCardRowExtra)
            {
                int inDim = 48 + 14;
                float[] pcIn = new float[inDim];
                float[] pcLn = new float[inDim];
                float[] pcHid = new float[pv.DPcrex];

                float retCnt = MathF.Max(0f, raw[ro + pv.PceRet]);
                int msType = Math.Clamp((int)raw[ro + pv.PceMsType], 0, 7);
                int msRider = Math.Clamp((int)raw[ro + pv.PceMsRider], 0, 15);
                float varCnt = MathF.Max(0f, raw[ro + pv.PceVCnt]);
                int pceFl = raw[ro + pv.PceFlags];
                bool isMs = (pceFl & 1) != 0 || msType > 0 || msRider > 0;
                int msCombo = isMs ? Math.Clamp(msType * 10 + msRider, 0, 63) : 0;

                pv.MsTypeEmbW.AsSpan(msType * 16, 16).CopyTo(pcIn.AsSpan(0, 16));
                pv.MsRiderEmbW.AsSpan(msRider * 16, 16).CopyTo(pcIn.AsSpan(16, 16));
                pv.MsComboEmbW.AsSpan(msCombo * 16, 16).CopyTo(pcIn.AsSpan(32, 16));

                bool isCard = types[owner] == EntCard;
                float cCnt = isCard ? MathF.Max(1f, raw[owner * W + pv.CCnt]) : 1f;
                int cZone = isCard ? Math.Max(0, (int)raw[owner * W + pv.CZone]) : 0;

                pcIn[48 + 0] = Symlog(retCnt);
                pcIn[48 + 1] = retCnt > 0f ? 1f : 0f;
                pcIn[48 + 2] = Math.Clamp(retCnt / cCnt, 0f, 1f);
                pcIn[48 + 3] = (retCnt >= cCnt && retCnt > 0f) ? 1f : 0f;
                pcIn[48 + 4] = Symlog(varCnt);
                pcIn[48 + 5] = varCnt > 0f ? 1f : 0f;
                pcIn[48 + 6] = Math.Clamp(varCnt / cCnt, 0f, 1f);
                pcIn[48 + 7] = (varCnt >= cCnt && varCnt > 0f) ? 1f : 0f;
                pcIn[48 + 8] = ((pceFl >> 0) & 1);
                pcIn[48 + 9] = ((pceFl >> 1) & 1);
                pcIn[48 + 10] = cZone == ZoneHand ? 1f : 0f;
                pcIn[48 + 11] = cZone == ZoneDraw ? 1f : 0f;
                pcIn[48 + 12] = cZone == ZoneDiscard ? 1f : 0f;
                pcIn[48 + 13] = cZone == ZoneDeck ? 1f : 0f;

                LayerNormNoAffine(pcIn, pcLn);
                LinearInto(pcLn, pv.PcrexInW, pv.PcrexInB, pcHid, inDim, pv.DPcrex);
                GeluTanhInPlace(pcHid);
                LinearNoBiasInto(pcHid, pv.PcrexOutW, tmpD, pv.DPcrex, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
            }
            else if (ty == EntPubMapNodeOdds)
            {
                float[] pmIn = new float[14];
                float[] pmLn = new float[14];
                float[] pmHid = new float[pv.DPmno];

                float mMon = Math.Clamp((float)raw[ro + pv.PmnoMon], 0f, 10000f) * 1e-4f;
                float mEl = Math.Clamp((float)raw[ro + pv.PmnoEl], 0f, 10000f) * 1e-4f;
                float mTr = Math.Clamp((float)raw[ro + pv.PmnoTr], 0f, 10000f) * 1e-4f;
                float mSh = Math.Clamp((float)raw[ro + pv.PmnoSh], 0f, 10000f) * 1e-4f;
                float mEv = Math.Clamp((float)raw[ro + pv.PmnoEv], 0f, 10000f) * 1e-4f;
                int mFl = raw[ro + pv.PmnoFl];

                pmIn[0] = mMon; pmIn[1] = mEl; pmIn[2] = mTr; pmIn[3] = mSh; pmIn[4] = mEv;
                pmIn[5] = mMon > 0f ? 1f : 0f;
                pmIn[6] = mEl > 0f ? 1f : 0f;
                pmIn[7] = mTr > 0f ? 1f : 0f;
                pmIn[8] = mSh > 0f ? 1f : 0f;
                for (int b = 0; b < 5; b++) pmIn[9 + b] = ((mFl >> b) & 1);

                LayerNormNoAffine(pmIn, pmLn);
                LinearInto(pmLn, pv.PmnoInW, pv.PmnoInB, pmHid, 14, pv.DPmno);
                GeluTanhInPlace(pmHid);
                LinearNoBiasInto(pmHid, pv.PmnoOutW, tmpD, pv.DPmno, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
            }
            else if (ty == EntPubParentMenu)
            {
                int inDim = dId + 24 + 14;
                float[] ppmIn = new float[inDim];
                float[] ppmLn = new float[inDim];
                float[] ppmHid = new float[pv.DPpm];

                int pkind = Math.Clamp((int)raw[ro + pv.PpmPKind], 0, 15);
                int ikind = Math.Clamp((int)raw[ro + pv.PpmIKind], 0, 15);
                int vcat = Math.Clamp((int)raw[ro + pv.PpmVCat], 0, 7);
                int vid = raw[ro + pv.PpmVid];
                float price = raw[ro + pv.PpmPrice];
                float amt = raw[ro + pv.PpmAmt];
                int ppmFl = raw[ro + pv.PpmFl];
                float slotPos = Math.Clamp((float)raw[ro + pv.PpmSlot], 0f, 32f);

                int vcatIdx = Math.Clamp(vcat, 0, 4);
                bool vidOk = vcatIdx > 0 && vid > 0 && vid < pv.PpmCatLim[vcatIdx];
                if (vidOk)
                {
                    int idx = pv.PpmCatOff[vcatIdx] + vid;
                    _mergedIdTable.AsSpan(idx * dId, dId).CopyTo(ppmIn.AsSpan(0, dId));
                }
                else
                {
                    ppmIn.AsSpan(0, dId).Clear();
                }

                pv.PpmPKindEmbW.AsSpan(pkind * 8, 8).CopyTo(ppmIn.AsSpan(dId, 8));
                pv.PpmIKindEmbW.AsSpan(ikind * 8, 8).CopyTo(ppmIn.AsSpan(dId + 8, 8));
                pv.PpmVCatEmbW.AsSpan(vcat * 8, 8).CopyTo(ppmIn.AsSpan(dId + 16, 8));

                int nb = dId + 24;
                bool hasPrice = price >= 0f;
                float pricePos = MathF.Max(0f, price);
                bool hasAmt = amt >= 0f;
                float amtPos = MathF.Max(0f, amt);

                ppmIn[nb + 0] = vidOk ? 1f : 0f;
                ppmIn[nb + 1] = hasPrice ? 1f : 0f;
                ppmIn[nb + 2] = hasPrice ? Symlog(pricePos) : 0f;
                ppmIn[nb + 3] = hasPrice ? pricePos * 0.005f : 0f;
                ppmIn[nb + 4] = (hasPrice && goldB >= pricePos) ? 1f : 0f;
                ppmIn[nb + 5] = hasPrice ? Symlog(goldB - pricePos) : 0f;
                ppmIn[nb + 6] = hasPrice ? Math.Clamp(pricePos / MathF.Max(1f, goldB), 0f, 4f) * 0.25f : 0f;
                ppmIn[nb + 7] = hasAmt ? 1f : 0f;
                ppmIn[nb + 8] = hasAmt ? Symlog(amtPos) : 0f;
                for (int b = 0; b < 4; b++) ppmIn[nb + 9 + b] = ((ppmFl >> b) & 1);
                ppmIn[nb + 13] = slotPos * 0.0625f;

                LayerNormNoAffine(ppmIn, ppmLn);
                LinearInto(ppmLn, pv.PpmInW, pv.PpmInB, ppmHid, inDim, pv.DPpm);
                GeluTanhInPlace(ppmHid);
                LinearNoBiasInto(ppmHid, pv.PpmOutW, tmpD, pv.DPpm, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
            }
        }
    }
}
