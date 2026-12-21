using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class CoopControlV1Data
{
    public int NCardRows;
    public int IdPwFlanking, IdPwKnockdown, IdPwTagTeam, IdPwUnderworld;
    public int IdPwBeacon, IdPwTank, IdPwSneaky, IdPwImitation;
    public int OptKeyMend, OptKeyHeal, OptKeySmith;
    public int GInCombat, GNSeats, GRound, GFloor;
    public int DecActSeat, DecKind;
    public int SSeat, SHp, SMaxHp, SBlock, SEnergy, SAlive, SReady, SExhaust;
    public int CZone, CSeat, CId, CUpg, CHflags;
    public int CrKind, CrSeat, CrHp, CrAlive;
    public int PwPid, PwAmt;
    public int InHits, InDmg0, InDmg1, InDmg2, InDmg3;
    public int OptKind, OptKey;
    public int HandHid, SeatHid, CreHid, RestHid;

    public required float[] CardTbl; // [NCardRows * 18]
    public required float[] HandInW, HandInB, HandOutW;
    public required float[] SeatInW, SeatInB, SeatOutW;
    public required float[] CreInW, CreInB, CreOutW;
    public required float[] RestInW, RestInB, RestOutW;
}

internal sealed class CoopControlV2Data
{
    public int NCardRows;
    public int IdVarDmg, IdVarCalcDmg, IdVarOstyDmg, IdVarBlk, IdVarCalcBlk, IdVarHits, IdVarRepeat;
    public int IdPwFlanking, IdPwKnockdown, IdPwTagTeam, IdPwUnderworld;
    public int GInCombat, GNSeats, DecActSeat;
    public int SSeat, SHp, SBlock, SEnergy, SAlive, SReady;
    public int CZone, CSeat, CId, CUpg, CCost, CCflags, CHflags;
    public int CrKind, CrHp, CrBlk, CrAlive;
    public int PwPid;
    public int InHits, InDmg0, InDmg1, InDmg2, InDmg3;
    public int VVid, VShown, VFlags, VTgt;
    public int HandHid, CreHid;

    public required float[] CardTbl; // [NCardRows * 14]
    public required float[] HandInW, HandInB, HandOutW;
    public required float[] CreInW, CreInB, CreOutW;
}

public sealed partial class SpireNetModel
{
    private const int CC1_CARD_COLS = 18;

    private static CoopControlV1Data LoadCoopControlV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;

        return new CoopControlV1Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            IdPwFlanking = Gi(j, "id_pw_flanking"),
            IdPwKnockdown = Gi(j, "id_pw_knockdown"),
            IdPwTagTeam = Gi(j, "id_pw_tag_team"),
            IdPwUnderworld = Gi(j, "id_pw_underworld"),
            IdPwBeacon = Gi(j, "id_pw_beacon"),
            IdPwTank = Gi(j, "id_pw_tank"),
            IdPwSneaky = Gi(j, "id_pw_sneaky"),
            IdPwImitation = Gi(j, "id_pw_imitation"),
            OptKeyMend = Gi(j, "opt_key_mend"),
            OptKeyHeal = Gi(j, "opt_key_heal"),
            OptKeySmith = Gi(j, "opt_key_smith"),
            GInCombat = Gi(j, "g_in_combat"),
            GNSeats = Gi(j, "g_n_seats"),
            GRound = Gi(j, "g_round"),
            GFloor = Gi(j, "g_floor"),
            DecActSeat = Gi(j, "dec_act_seat"),
            DecKind = Gi(j, "dec_kind"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SMaxHp = Gi(j, "s_max_hp"),
            SBlock = Gi(j, "s_block"),
            SEnergy = Gi(j, "s_energy"),
            SAlive = Gi(j, "s_alive"),
            SReady = Gi(j, "s_ready"),
            SExhaust = Gi(j, "s_exhaust"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CHflags = Gi(j, "c_hflags"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrHp = Gi(j, "cr_hp"),
            CrAlive = Gi(j, "cr_alive"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            InHits = Gi(j, "in_hits"),
            InDmg0 = Gi(j, "in_dmg0"),
            InDmg1 = Gi(j, "in_dmg1"),
            InDmg2 = Gi(j, "in_dmg2"),
            InDmg3 = Gi(j, "in_dmg3"),
            OptKind = Gi(j, "opt_kind"),
            OptKey = Gi(j, "opt_key"),
            HandHid = tensors["coop_control_v1.hand_in.weight"].Shape[0],
            SeatHid = tensors["coop_control_v1.seat_in.weight"].Shape[0],
            CreHid = tensors["coop_control_v1.cre_in.weight"].Shape[0],
            RestHid = tensors["coop_control_v1.rest_in.weight"].Shape[0],
            CardTbl = decF32["cc1.card_tbl"],
            HandInW = T("coop_control_v1.hand_in.weight"),
            HandInB = T("coop_control_v1.hand_in.bias"),
            HandOutW = T("coop_control_v1.hand_out.weight"),
            SeatInW = T("coop_control_v1.seat_in.weight"),
            SeatInB = T("coop_control_v1.seat_in.bias"),
            SeatOutW = T("coop_control_v1.seat_out.weight"),
            CreInW = T("coop_control_v1.cre_in.weight"),
            CreInB = T("coop_control_v1.cre_in.bias"),
            CreOutW = T("coop_control_v1.cre_out.weight"),
            RestInW = T("coop_control_v1.rest_in.weight"),
            RestInB = T("coop_control_v1.rest_in.bias"),
            RestOutW = T("coop_control_v1.rest_out.weight"),
        };
    }

    private void ApplyCoopControlV1PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, float[] tmpD)
    {
        CoopControlV1Data w = _coopControlV1!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        // 1. GLOBAL / DECISION context
        int nSeats = 0, inCombatSum = 0, actSeat = 0, decKind = 0;
        float combatRound = 0f, totalFloor = 0f;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                nSeats += raw[ro + w.GNSeats];
                inCombatSum += raw[ro + w.GInCombat];
                combatRound += MathF.Max(1f, raw[ro + w.GRound]);
                totalFloor += MathF.Max(0f, raw[ro + w.GFloor]);
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
                decKind += raw[ro + w.DecKind];
            }
        }
        if (nSeats <= 1) return; // exact 0.0 no-op on 1-seat solo frames

        bool inCombat = inCombatSum > 0;
        bool isRest = decKind == KindRest;
        combatRound = MathF.Max(1f, combatRound);

        // 2. Per-seat public state (4 seats)
        Span<float> seatHp = stackalloc float[4];
        Span<float> seatMhp = stackalloc float[4];
        Span<float> seatHpFrac = stackalloc float[4];
        Span<float> seatBlk = stackalloc float[4];
        Span<float> seatEn = stackalloc float[4];
        Span<float> seatAliveSum = stackalloc float[4];
        Span<float> seatReadySum = stackalloc float[4];
        Span<float> seatAlive = stackalloc float[4];
        Span<float> seatReady = stackalloc float[4];
        Span<float> seatExh = stackalloc float[4];

        bool[] isPlayerCre = new bool[T];
        int[] playerCreSeat = new int[T];
        bool[] isFoeAlive = new bool[T];
        float[] foeHp = new float[T];

        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat)
            {
                int s = Math.Clamp((int)raw[ro + w.SSeat], 0, 3);
                seatHp[s] += MathF.Max(0f, raw[ro + w.SHp]);
                seatMhp[s] += MathF.Max(0f, raw[ro + w.SMaxHp]);
                seatBlk[s] += MathF.Max(0f, raw[ro + w.SBlock]);
                seatEn[s] += MathF.Max(0f, raw[ro + w.SEnergy]);
                if (raw[ro + w.SAlive] == 1) seatAliveSum[s] += 1f;
                if (raw[ro + w.SReady] == 1) seatReadySum[s] += 1f;
                seatExh[s] += MathF.Max(0f, raw[ro + w.SExhaust]);
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + w.CrKind];
                if (ck == CreatureKindPlayer)
                {
                    isPlayerCre[t] = true;
                    playerCreSeat[t] = Math.Clamp((int)raw[ro + w.CrSeat], 0, 3);
                }
                else if (ck == CreatureKindEnemy && inCombat && raw[ro + w.CrAlive] == 1 && raw[ro + w.CrHp] > 0)
                {
                    isFoeAlive[t] = true;
                    foeHp[t] = raw[ro + w.CrHp];
                }
            }
        }

        float teamExh = 0f;
        for (int s = 0; s < 4; s++)
        {
            float mhp = MathF.Max(1f, seatMhp[s]);
            seatHpFrac[s] = Math.Clamp(seatHp[s] / mhp, 0f, 1f);
            seatAlive[s] = seatAliveSum[s] > 0.5f ? 1f : 0f;
            seatReady[s] = seatReadySum[s] > 0.5f ? 1f : 0f;
            teamExh += seatExh[s];
        }

        // 3. Powers & Intents over kids [k0, v0) and tokens [0, T)
        Span<float> pwBeacon = stackalloc float[4];
        Span<float> pwTank = stackalloc float[4];
        Span<float> pwSneaky = stackalloc float[4];
        Span<float> pwImit = stackalloc float[4];
        Span<float> inc = stackalloc float[4];

        float[] foeFlankAmt = new float[T];
        float[] foeKnockAmt = new float[T];
        float[] foeTagAmt = new float[T];
        float[] foeUnderAmt = new float[T];
        float[] foeInc = new float[T * 4];

        void Accum(int rStart, int rEnd, Span<float> pB, Span<float> pT, Span<float> pS, Span<float> pI, Span<float> sInc)
        {
            for (int r = rStart; r < rEnd; r++)
            {
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T) continue;
                int et = types[r], ro = r * W;
                if (et == EntPower)
                {
                    int pid = raw[ro + w.PwPid];
                    if (pid <= 0) continue;
                    float amt = MathF.Max(0f, raw[ro + w.PwAmt]);
                    float amt1 = MathF.Max(1f, amt);
                    if (isPlayerCre[own])
                    {
                        int ps = playerCreSeat[own];
                        if (pid == w.IdPwBeacon) pB[ps] += amt1;
                        if (pid == w.IdPwTank) pT[ps] += amt1;
                        if (pid == w.IdPwSneaky) pS[ps] += amt1;
                        if (pid == w.IdPwImitation) pI[ps] += amt1;
                    }
                    if (isFoeAlive[own])
                    {
                        if (pid == w.IdPwFlanking) foeFlankAmt[own] += amt1;
                        if (pid == w.IdPwKnockdown) foeKnockAmt[own] += amt1;
                        if (pid == w.IdPwTagTeam) foeTagAmt[own] += amt1;
                        if (pid == w.IdPwUnderworld) foeUnderAmt[own] += amt1;
                    }
                }
                else if (et == EntIntent && isFoeAlive[own])
                {
                    float hits = MathF.Max(1f, raw[ro + w.InHits]);
                    float d0 = MathF.Max(0f, raw[ro + w.InDmg0]) * hits;
                    float d1 = MathF.Max(0f, raw[ro + w.InDmg1]) * hits;
                    float d2 = MathF.Max(0f, raw[ro + w.InDmg2]) * hits;
                    float d3 = MathF.Max(0f, raw[ro + w.InDmg3]) * hits;
                    sInc[0] += d0; sInc[1] += d1; sInc[2] += d2; sInc[3] += d3;
                    int fo = own * 4;
                    foeInc[fo + 0] += d0; foeInc[fo + 1] += d1; foeInc[fo + 2] += d2; foeInc[fo + 3] += d3;
                }
            }
        }
        if (v0 > k0) Accum(k0, v0, pwBeacon, pwTank, pwSneaky, pwImit, inc);
        Accum(0, T, pwBeacon, pwTank, pwSneaky, pwImit, inc);

        float anyFoeAmp = 0f;
        float[] foeAnyAmp = new float[T];
        for (int t = 0; t < T; t++)
        {
            if (!isFoeAlive[t]) continue;
            if (foeFlankAmt[t] > 0.5f || foeKnockAmt[t] > 0.5f || foeTagAmt[t] > 0.5f || foeUnderAmt[t] > 0.5f)
            {
                foeAnyAmp[t] = 1f;
                anyFoeAmp = 1f;
            }
        }

        Span<float> seatBeacon = stackalloc float[4];
        Span<float> seatImit = stackalloc float[4];
        Span<float> seatSupportPw = stackalloc float[4];
        Span<float> seatUnblk = stackalloc float[4];
        Span<float> seatLethal = stackalloc float[4];
        for (int s = 0; s < 4; s++)
        {
            seatBeacon[s] = pwBeacon[s] > 0.5f ? 1f : 0f;
            float st = pwTank[s] > 0.5f ? 1f : 0f;
            float ss = pwSneaky[s] > 0.5f ? 1f : 0f;
            seatImit[s] = pwImit[s] > 0.5f ? 1f : 0f;
            seatSupportPw[s] = (seatBeacon[s] + st + ss) > 0.5f ? 1f : 0f;
            seatUnblk[s] = MathF.Max(0f, inc[s] - seatBlk[s]) * seatAlive[s];
            seatLethal[s] = (seatAlive[s] > 0.5f && seatUnblk[s] >= seatHp[s] && seatUnblk[s] > 0f) ? 1f : 0f;
        }

        // 4. Per-seat playable hand counts
        Span<float> playAtk = stackalloc float[4];
        Span<float> playSetup = stackalloc float[4];
        bool[] isHand = new bool[T];
        bool[] canPlayArr = new bool[T];
        if (inCombat)
        {
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard) continue;
                int ro = t * W;
                if (raw[ro + w.CZone] != ZoneHand) continue;
                isHand[t] = true;
                bool cp = (raw[ro + w.CHflags] & HandFlagCanPlay) != 0;
                canPlayArr[t] = cp;
                if (!cp) continue;
                int cs = Math.Clamp((int)raw[ro + w.CSeat], 0, 3);
                int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
                int co = cid * CC1_CARD_COLS;
                playAtk[cs] += w.CardTbl[co + 3];
                bool isSetup = w.CardTbl[co + 11] > 0.5f || w.CardTbl[co + 10] > 0.5f
                    || w.CardTbl[co + 9] > 0.5f || w.CardTbl[co + 5] > 0.5f || w.CardTbl[co + 6] > 0.5f;
                if (isSetup) playSetup[cs] += 1f;
            }
        }

        // 5. Teammate aggregates for every seat s in 0..3
        Span<float> anyAllyUnready = stackalloc float[4];
        Span<float> unreadyAllyEn = stackalloc float[4];
        Span<float> unreadyAllyAtk = stackalloc float[4];
        Span<float> unreadyAllySetup = stackalloc float[4];
        Span<float> maxAllyUnblk = stackalloc float[4];
        Span<float> maxAllyInc = stackalloc float[4];
        Span<float> sumAllyUnblk = stackalloc float[4];
        Span<float> anyAllyLethal = stackalloc float[4];
        Span<float> maxAllyBlk = stackalloc float[4];
        Span<float> allyHasImit = stackalloc float[4];
        Span<float> allyMinHpFrac = stackalloc float[4];

        for (int s = 0; s < 4; s++)
        {
            float minHp = 2f;
            bool hasAlly = false;
            for (int j = 0; j < 4; j++)
            {
                if (j == s || seatAlive[j] <= 0.5f) continue;
                hasAlly = true;
                if (seatHpFrac[j] < minHp) minHp = seatHpFrac[j];
                if (seatUnblk[j] > maxAllyUnblk[s]) maxAllyUnblk[s] = seatUnblk[j];
                if (inc[j] > maxAllyInc[s]) maxAllyInc[s] = inc[j];
                sumAllyUnblk[s] += seatUnblk[j];
                if (seatLethal[j] > anyAllyLethal[s]) anyAllyLethal[s] = seatLethal[j];
                if (seatBlk[j] > maxAllyBlk[s]) maxAllyBlk[s] = seatBlk[j];
                if (seatImit[j] > allyHasImit[s]) allyHasImit[s] = seatImit[j];
                if (seatReady[j] <= 0.5f)
                {
                    anyAllyUnready[s] = 1f;
                    unreadyAllyEn[s] += seatEn[j];
                    unreadyAllyAtk[s] += playAtk[j];
                    unreadyAllySetup[s] += playSetup[j];
                }
            }
            allyMinHpFrac[s] = hasAlly ? Math.Clamp(minHp, 0f, 1f) : 1f;
        }

        // 6. Branch 1: Combat Zone.HAND Ent.CARD (24 dims)
        if (inCombat)
        {
            float invRound = Math.Clamp(1f / combatRound, 0f, 1f);
            float teamExhSym = Symlog(teamExh);
            Span<float> hIn = stackalloc float[24];
            Span<float> hLn = stackalloc float[24];
            float[] hHid = new float[w.HandHid];
            for (int t = 0; t < T; t++)
            {
                if (!isHand[t]) continue;
                int ro = t * W;
                int cs = Math.Clamp((int)raw[ro + w.CSeat], 0, 3);
                int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
                int co = cid * CC1_CARD_COLS;
                bool upg = raw[ro + w.CUpg] > 0;
                float cardBlk = upg ? w.CardTbl[co + 15] : w.CardTbl[co + 14];
                float interceptMargin = Math.Clamp((seatHp[cs] + seatBlk[cs] + cardBlk - inc[cs] - maxAllyInc[cs]) / 30f, -2f, 2f);
                float aUnr = anyAllyUnready[cs];

                hIn[0] = w.CardTbl[co + 0];
                hIn[1] = w.CardTbl[co + 1];
                hIn[2] = w.CardTbl[co + 2];
                hIn[3] = canPlayArr[t] ? 1f : 0f;
                hIn[4] = cs == actSeat ? 1f : 0f;
                hIn[5] = aUnr;
                hIn[6] = w.CardTbl[co + 16] * (1f - aUnr);
                hIn[7] = w.CardTbl[co + 16] * aUnr * Symlog(unreadyAllyEn[cs]);
                hIn[8] = Math.Clamp(w.CardTbl[co + 11] + w.CardTbl[co + 10], 0f, 1f) * aUnr * Math.Clamp(unreadyAllyAtk[cs] / 4f, 0f, 2f);
                hIn[9] = w.CardTbl[co + 5] * Symlog(maxAllyUnblk[cs]);
                hIn[10] = w.CardTbl[co + 5] * anyAllyLethal[cs];
                hIn[11] = w.CardTbl[co + 2] * w.CardTbl[co + 5] * Symlog(sumAllyUnblk[cs]);
                hIn[12] = w.CardTbl[co + 6] * anyAllyLethal[cs];
                hIn[13] = w.CardTbl[co + 6] * interceptMargin;
                hIn[14] = w.CardTbl[co + 7] * Symlog(MathF.Min(maxAllyBlk[cs], seatUnblk[cs]));
                hIn[15] = w.CardTbl[co + 8] * Symlog(MathF.Min(seatBlk[cs], maxAllyUnblk[cs]));
                hIn[16] = w.CardTbl[co + 3] * anyFoeAmp;
                hIn[17] = w.CardTbl[co + 3] * (unreadyAllySetup[cs] > 0.5f ? 1f : 0f);
                hIn[18] = w.CardTbl[co + 12] * teamExhSym;
                hIn[19] = w.CardTbl[co + 4] * allyHasImit[cs];
                hIn[20] = w.CardTbl[co + 17] * seatBeacon[cs];
                hIn[21] = w.CardTbl[co + 13] * invRound;
                hIn[22] = Symlog(seatUnblk[cs]);
                hIn[23] = Symlog(maxAllyUnblk[cs]);

                float absSum = 0f;
                for (int k = 0; k < 24; k++) absSum += MathF.Abs(hIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(hIn, hLn);
                    LinearInto(hLn, w.HandInW, w.HandInB, hHid, 24, w.HandHid);
                    GeluTanhInPlace(hHid);
                    LinearNoBiasInto(hHid, w.HandOutW, tmpD, w.HandHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }

            // 7. Branch 2: Combat Ent.SEAT (14 dims)
            Span<float> sIn = stackalloc float[14];
            Span<float> sLn = stackalloc float[14];
            float[] sHid = new float[w.SeatHid];
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntSeat) continue;
                int s = Math.Clamp((int)raw[t * W + w.SSeat], 0, 3);
                float shp = MathF.Max(1f, seatHp[s]);
                sIn[0] = s == actSeat ? 1f : 0f;
                sIn[1] = seatAlive[s];
                sIn[2] = seatReady[s];
                sIn[3] = seatHpFrac[s];
                sIn[4] = Symlog(inc[s]);
                sIn[5] = Symlog(seatUnblk[s]);
                sIn[6] = seatLethal[s];
                sIn[7] = Math.Clamp(seatUnblk[s] / shp, 0f, 2f);
                sIn[8] = Symlog(seatBlk[s]);
                sIn[9] = Symlog(seatEn[s]);
                sIn[10] = Math.Clamp(playAtk[s] / 4f, 0f, 2f);
                sIn[11] = Math.Clamp(playSetup[s] / 3f, 0f, 2f);
                sIn[12] = seatSupportPw[s];
                sIn[13] = anyAllyLethal[s];

                float absSum = 0f;
                for (int k = 0; k < 14; k++) absSum += MathF.Abs(sIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(sIn, sLn);
                    LinearInto(sLn, w.SeatInW, w.SeatInB, sHid, 14, w.SeatHid);
                    GeluTanhInPlace(sHid);
                    LinearNoBiasInto(sHid, w.SeatOutW, tmpD, w.SeatHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }

            // 8. Branch 3: Combat Living Enemy Ent.CREATURE (10 dims)
            float totalUnreadyAtk = 0f, nLiving = 0f;
            for (int s = 0; s < 4; s++)
            {
                if (seatAlive[s] > 0.5f)
                {
                    nLiving += 1f;
                    if (seatReady[s] <= 0.5f) totalUnreadyAtk += playAtk[s];
                }
            }
            float totAtkNorm = Math.Clamp(totalUnreadyAtk / 4f, 0f, 2f);
            float partyNorm = Math.Clamp(MathF.Max(0f, nLiving - 1f) / 3f, 0f, 1f);

            Span<float> cIn = stackalloc float[10];
            Span<float> cLn = stackalloc float[10];
            float[] cHid = new float[w.CreHid];
            for (int t = 0; t < T; t++)
            {
                if (!isFoeAlive[t]) continue;
                int fo = t * 4;
                float teamInc = 0f, threatLethal = 0f;
                for (int s = 0; s < 4; s++)
                {
                    float fi = foeInc[fo + s];
                    teamInc += fi * seatAlive[s];
                    if (fi > 0f && seatLethal[s] > 0.5f) threatLethal = 1f;
                }
                cIn[0] = foeFlankAmt[t] > 0.5f ? 1f : 0f;
                cIn[1] = Symlog(foeKnockAmt[t]);
                cIn[2] = Symlog(foeTagAmt[t]);
                cIn[3] = Symlog(foeUnderAmt[t]);
                cIn[4] = foeAnyAmp[t];
                cIn[5] = Symlog(teamInc);
                cIn[6] = threatLethal;
                cIn[7] = Symlog(MathF.Max(0f, foeHp[t]));
                cIn[8] = foeAnyAmp[t] * totAtkNorm;
                cIn[9] = partyNorm;

                float absSum = 0f;
                for (int k = 0; k < 10; k++) absSum += MathF.Abs(cIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(cIn, cLn);
                    LinearInto(cLn, w.CreInW, w.CreInB, cHid, 10, w.CreHid);
                    GeluTanhInPlace(cHid);
                    LinearNoBiasInto(cHid, w.CreOutW, tmpD, w.CreHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }

        // 9. Branch 4: Campfire Kind.REST Ent.OPTION (10 dims)
        if (isRest)
        {
            float actHpFrac = seatHpFrac[actSeat];
            float allyMinHp = allyMinHpFrac[actSeat];
            float bossProx = Math.Clamp((totalFloor % 16f) / 16f, 0f, 1f);
            float asym = Math.Clamp(actHpFrac - allyMinHp, -1f, 1f);
            float rescue = (actHpFrac > 0.72f && allyMinHp < 0.55f) ? 1f : 0f;

            Span<float> rIn = stackalloc float[10];
            Span<float> rLn = stackalloc float[10];
            float[] rHid = new float[w.RestHid];
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntOption) continue;
                int ro = t * W;
                if (raw[ro + w.OptKind] != OptionKindRestOption) continue;
                int okey = raw[ro + w.OptKey];
                float isMend = (w.OptKeyMend > 0 && okey == w.OptKeyMend) ? 1f : 0f;
                float isHeal = (w.OptKeyHeal > 0 && okey == w.OptKeyHeal) ? 1f : 0f;
                float isSmith = (w.OptKeySmith > 0 && okey == w.OptKeySmith) ? 1f : 0f;

                rIn[0] = isMend;
                rIn[1] = isHeal;
                rIn[2] = isSmith;
                rIn[3] = actHpFrac;
                rIn[4] = 1f - actHpFrac;
                rIn[5] = allyMinHp;
                rIn[6] = 1f - allyMinHp;
                rIn[7] = isMend * asym;
                rIn[8] = isMend * rescue;
                rIn[9] = bossProx;

                float absSum = 0f;
                for (int k = 0; k < 10; k++) absSum += MathF.Abs(rIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(rIn, rLn);
                    LinearInto(rLn, w.RestInW, w.RestInB, rHid, 10, w.RestHid);
                    GeluTanhInPlace(rHid);
                    LinearNoBiasInto(rHid, w.RestOutW, tmpD, w.RestHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }
    }

    private const int CC2_CARD_COLS = 14;

    private static CoopControlV2Data LoadCoopControlV2(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;

        return new CoopControlV2Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            IdVarDmg = Gi(j, "id_var_dmg"),
            IdVarCalcDmg = Gi(j, "id_var_calc_dmg"),
            IdVarOstyDmg = Gi(j, "id_var_osty_dmg"),
            IdVarBlk = Gi(j, "id_var_blk"),
            IdVarCalcBlk = Gi(j, "id_var_calc_blk"),
            IdVarHits = Gi(j, "id_var_hits"),
            IdVarRepeat = Gi(j, "id_var_repeat"),
            IdPwFlanking = Gi(j, "id_pw_flanking"),
            IdPwKnockdown = Gi(j, "id_pw_knockdown"),
            IdPwTagTeam = Gi(j, "id_pw_tag_team"),
            IdPwUnderworld = Gi(j, "id_pw_underworld"),
            GInCombat = Gi(j, "g_in_combat"),
            GNSeats = Gi(j, "g_n_seats"),
            DecActSeat = Gi(j, "dec_act_seat"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SBlock = Gi(j, "s_block"),
            SEnergy = Gi(j, "s_energy"),
            SAlive = Gi(j, "s_alive"),
            SReady = Gi(j, "s_ready"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CCost = Gi(j, "c_cost"),
            CCflags = Gi(j, "c_cflags"),
            CHflags = Gi(j, "c_hflags"),
            CrKind = Gi(j, "cr_kind"),
            CrHp = Gi(j, "cr_hp"),
            CrBlk = Gi(j, "cr_blk"),
            CrAlive = Gi(j, "cr_alive"),
            PwPid = Gi(j, "pw_pid"),
            InHits = Gi(j, "in_hits"),
            InDmg0 = Gi(j, "in_dmg0"),
            InDmg1 = Gi(j, "in_dmg1"),
            InDmg2 = Gi(j, "in_dmg2"),
            InDmg3 = Gi(j, "in_dmg3"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            HandHid = tensors["coop_control_v2.hand_in.weight"].Shape[0],
            CreHid = tensors["coop_control_v2.cre_in.weight"].Shape[0],
            CardTbl = decF32["cc2.card_tbl"],
            HandInW = T("coop_control_v2.hand_in.weight"),
            HandInB = T("coop_control_v2.hand_in.bias"),
            HandOutW = T("coop_control_v2.hand_out.weight"),
            CreInW = T("coop_control_v2.cre_in.weight"),
            CreInB = T("coop_control_v2.cre_in.bias"),
            CreOutW = T("coop_control_v2.cre_out.weight"),
        };
    }

    private void ApplyCoopControlV2PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, int a0, float[] tmpD)
    {
        CoopControlV2Data w = _coopControlV2!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        // 1. GLOBAL / DECISION context
        int nSeats = 0, inCombatSum = 0, actSeat = 0;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                nSeats += raw[ro + w.GNSeats];
                inCombatSum += raw[ro + w.GInCombat];
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
            }
        }
        if (nSeats <= 1 || inCombatSum <= 0) return; // exact 0.0 no-op on solo or non-combat frames
        actSeat = Math.Clamp(actSeat, 0, 3);

        // 2. Per-seat public state & living enemy creatures
        Span<float> seatHp = stackalloc float[4];
        Span<float> seatBlk = stackalloc float[4];
        Span<float> seatEn = stackalloc float[4];
        Span<float> seatAliveSum = stackalloc float[4];
        Span<float> seatReadySum = stackalloc float[4];
        Span<float> seatAlive = stackalloc float[4];
        Span<float> seatReady = stackalloc float[4];
        Span<float> seatUnready = stackalloc float[4];

        bool[] isFoeAlive = new bool[T];
        float[] foeHp = new float[T];
        float[] foeBlk = new float[T];
        float[] foeEhp = new float[T];
        bool[] isHand = new bool[T];

        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat)
            {
                int s = Math.Clamp((int)raw[ro + w.SSeat], 0, 3);
                seatHp[s] += MathF.Max(0f, raw[ro + w.SHp]);
                seatBlk[s] += MathF.Max(0f, raw[ro + w.SBlock]);
                seatEn[s] += MathF.Max(0f, raw[ro + w.SEnergy]);
                if (raw[ro + w.SAlive] == 1) seatAliveSum[s] += 1f;
                if (raw[ro + w.SReady] == 1) seatReadySum[s] += 1f;
            }
            else if (tp == EntCreature)
            {
                if (raw[ro + w.CrKind] == CreatureKindEnemy && raw[ro + w.CrAlive] == 1 && raw[ro + w.CrHp] > 0)
                {
                    isFoeAlive[t] = true;
                    foeHp[t] = MathF.Max(0f, raw[ro + w.CrHp]);
                    foeBlk[t] = MathF.Max(0f, raw[ro + w.CrBlk]);
                    foeEhp[t] = foeHp[t] + foeBlk[t];
                }
            }
            else if (tp == EntCard && raw[ro + w.CZone] == ZoneHand)
            {
                isHand[t] = true;
            }
        }
        for (int s = 0; s < 4; s++)
        {
            seatAlive[s] = seatAliveSum[s] > 0.5f ? 1f : 0f;
            seatReady[s] = seatReadySum[s] > 0.5f ? 1f : 0f;
            seatUnready[s] = seatAlive[s] * (1f - seatReady[s]);
        }

        // 3. Accumulate intents, enemy amp powers (kids + tokens), and live Table.VARS ([0, a0))
        Span<float> inc = stackalloc float[4];
        float[] foeInc = new float[T * 4];
        float[] foeAmp = new float[T];
        float[] varDmg = new float[T];
        float[] varBlk = new float[T];
        float[] varHits = new float[T];

        void AccumPwInt(int rStart, int rEnd, Span<float> sInc)
        {
            for (int r = rStart; r < rEnd; r++)
            {
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T || !isFoeAlive[own]) continue;
                int et = types[r], ro = r * W;
                if (et == EntIntent)
                {
                    float hits = MathF.Max(1f, raw[ro + w.InHits]);
                    float d0 = MathF.Max(0f, raw[ro + w.InDmg0]) * hits;
                    float d1 = MathF.Max(0f, raw[ro + w.InDmg1]) * hits;
                    float d2 = MathF.Max(0f, raw[ro + w.InDmg2]) * hits;
                    float d3 = MathF.Max(0f, raw[ro + w.InDmg3]) * hits;
                    sInc[0] += d0; sInc[1] += d1; sInc[2] += d2; sInc[3] += d3;
                    int fo = own * 4;
                    foeInc[fo + 0] += d0; foeInc[fo + 1] += d1; foeInc[fo + 2] += d2; foeInc[fo + 3] += d3;
                }
                else if (et == EntPower)
                {
                    int pid = raw[ro + w.PwPid];
                    if (pid > 0 && (pid == w.IdPwFlanking || pid == w.IdPwKnockdown || pid == w.IdPwTagTeam || pid == w.IdPwUnderworld))
                    {
                        foeAmp[own] += 1f;
                    }
                }
            }
        }
        if (v0 > k0) AccumPwInt(k0, v0, inc);
        AccumPwInt(0, T, inc);

        for (int r = 0; r < a0; r++)
        {
            if (types[r] != EntVar) continue;
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;
            if ((raw[ro + w.VFlags] & VarFlagEnchantment) != 0) continue;
            if (raw[ro + w.VTgt] >= 0) continue;
            int vid = raw[ro + w.VVid];
            if (vid <= 0) continue;
            float val = MathF.Max(0f, raw[ro + w.VShown]);
            if (vid == w.IdVarDmg || vid == w.IdVarCalcDmg || vid == w.IdVarOstyDmg)
            {
                if (val > varDmg[own]) varDmg[own] = val;
            }
            if (vid == w.IdVarBlk || vid == w.IdVarCalcBlk)
            {
                if (val > varBlk[own]) varBlk[own] = val;
            }
            if (vid == w.IdVarHits || vid == w.IdVarRepeat)
            {
                if (val > varHits[own]) varHits[own] = val;
            }
        }

        // Seat survival
        Span<float> seatUnblk = stackalloc float[4];
        Span<float> seatLethal = stackalloc float[4];
        for (int s = 0; s < 4; s++)
        {
            seatUnblk[s] = MathF.Max(0f, inc[s] - seatBlk[s]) * seatAlive[s];
            seatLethal[s] = (seatAlive[s] > 0.5f && seatUnblk[s] >= seatHp[s] && seatUnblk[s] > 0f) ? 1f : 0f;
        }

        // 4. Per-card live values & energy-constrained per-seat team damage
        float[] liveDmgArr = new float[T];
        float[] liveBlkArr = new float[T];
        float[] effAllyBlkArr = new float[T];
        float[] canPlayArr = new float[T];
        Span<float> zeroDmgS = stackalloc float[4];
        Span<float> paidDmgS = stackalloc float[4];
        Span<float> paidCostS = stackalloc float[4];
        Span<float> maxPlayDmgS = stackalloc float[4];
        Span<float> unlockDmgS = stackalloc float[4];

        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cs = Math.Clamp((int)raw[ro + w.CSeat], 0, 3);
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int co = cid * CC2_CARD_COLS;
            bool upg = raw[ro + w.CUpg] > 0;
            bool isX = (raw[ro + w.CCflags] & CostFlagCostsX) != 0;
            bool cp = (raw[ro + w.CHflags] & HandFlagCanPlay) != 0;
            canPlayArr[t] = cp ? 1f : 0f;

            float isAtk = w.CardTbl[co + 0];
            float isDemSh = w.CardTbl[co + 4];
            float catDmg = upg ? w.CardTbl[co + 10] : w.CardTbl[co + 9];
            float catBlk = upg ? w.CardTbl[co + 12] : w.CardTbl[co + 11];
            float catHits = MathF.Max(1f, w.CardTbl[co + 13]);

            float lHits = Math.Clamp(varHits[t] > 0.5f ? varHits[t] : catHits, 1f, 20f);
            float xMult = isX ? MathF.Max(1f, seatEn[cs]) : 1f;
            float baseDmg = varDmg[t] > 0f ? varDmg[t] : catDmg;
            float lDmg = baseDmg * lHits * xMult * isAtk;
            float lBlk = varBlk[t] > 0f ? varBlk[t] : catBlk;
            float eAllyBlk = isDemSh > 0.5f ? seatBlk[cs] : lBlk;
            float effCost = isX ? seatEn[cs] : MathF.Max(0f, raw[ro + w.CCost]);

            liveDmgArr[t] = lDmg;
            liveBlkArr[t] = lBlk;
            effAllyBlkArr[t] = eAllyBlk;

            if (seatUnready[cs] > 0.5f && isAtk > 0.5f)
            {
                if (cp)
                {
                    if (effCost <= 0.5f) zeroDmgS[cs] += lDmg;
                    else
                    {
                        paidDmgS[cs] += lDmg;
                        paidCostS[cs] += effCost;
                    }
                    if (lDmg > maxPlayDmgS[cs]) maxPlayDmgS[cs] = lDmg;
                }
                else if (!isX && effCost > seatEn[cs] + 0.5f && effCost <= seatEn[cs] + 2.5f)
                {
                    if (lDmg > unlockDmgS[cs]) unlockDmgS[cs] = lDmg;
                }
            }
        }

        Span<float> seatDmgNow = stackalloc float[4];
        float teamDmgNow = 0f;
        for (int s = 0; s < 4; s++)
        {
            float scale = Math.Clamp(seatEn[s] / MathF.Max(1f, paidCostS[s]), 0f, 1f);
            seatDmgNow[s] = MathF.Max(maxPlayDmgS[s], zeroDmgS[s] + paidDmgS[s] * scale) * seatUnready[s];
            teamDmgNow += seatDmgNow[s];
        }

        Span<float> allyDmgNow = stackalloc float[4];
        Span<float> allyMaxAtk = stackalloc float[4];
        Span<float> allyUnlockDmg = stackalloc float[4];
        Span<float> anyAllyLethal = stackalloc float[4];
        Span<float> worstLethalAllyInc = stackalloc float[4];
        float bestAllyDmg = 0f, bestAllyTag = 0f, bestAllyUnlock = 0f;

        for (int s = 0; s < 4; s++)
        {
            allyDmgNow[s] = MathF.Max(0f, teamDmgNow - seatDmgNow[s]);
            for (int j = 0; j < 4; j++)
            {
                if (j == s) continue;
                if (maxPlayDmgS[j] > allyMaxAtk[s]) allyMaxAtk[s] = maxPlayDmgS[j];
                if (unlockDmgS[j] > allyUnlockDmg[s]) allyUnlockDmg[s] = unlockDmgS[j];
                if (seatLethal[j] > 0.5f)
                {
                    anyAllyLethal[s] = 1f;
                    if (inc[j] > worstLethalAllyInc[s]) worstLethalAllyInc[s] = inc[j];
                }
            }
            if (seatUnready[s] > 0.5f)
            {
                if (allyDmgNow[s] > bestAllyDmg) bestAllyDmg = allyDmgNow[s];
                if (allyMaxAtk[s] > bestAllyTag) bestAllyTag = allyMaxAtk[s];
                if (allyUnlockDmg[s] > bestAllyUnlock) bestAllyUnlock = allyUnlockDmg[s];
            }
        }

        // 5. Per-enemy team focus-fire lethal & flip flags
        float[] foeTeamLethal = new float[T];
        float[] foeKillSaves = new float[T];
        float[] foeAnyAmpFlips = new float[T];
        float[] foeAnyTagFlips = new float[T];
        float[] foeAnyEngFlips = new float[T];

        float minFoeEhp = 1e6f, minNlEhp = 1e6f;
        bool hasLiveFoe = false, hasNlFoe = false;
        float anyFoeTeamLethal = 0f, anyFoeKillSaves = 0f;

        for (int t = 0; t < T; t++)
        {
            if (!isFoeAlive[t]) continue;
            hasLiveFoe = true;
            float ehp = foeEhp[t];
            if (ehp < minFoeEhp) minFoeEhp = ehp;

            bool lethalNow = teamDmgNow >= ehp;
            foeTeamLethal[t] = lethalNow ? 1f : 0f;

            int fo = t * 4;
            bool kSaves = false;
            for (int s = 0; s < 4; s++)
            {
                float fi = foeInc[fo + s];
                if (seatLethal[s] > 0.5f && fi > 0f && (seatUnblk[s] - fi) < seatHp[s])
                {
                    kSaves = true;
                    break;
                }
            }
            foeKillSaves[t] = kSaves ? 1f : 0f;
            if (lethalNow)
            {
                anyFoeTeamLethal = 1f;
                if (kSaves) anyFoeKillSaves = 1f;
            }
            else
            {
                hasNlFoe = true;
                if (ehp < minNlEhp) minNlEhp = ehp;
                if (teamDmgNow + bestAllyDmg >= ehp) foeAnyAmpFlips[t] = 1f;
                if (teamDmgNow + bestAllyTag >= ehp) foeAnyTagFlips[t] = 1f;
                if (teamDmgNow + bestAllyUnlock >= ehp) foeAnyEngFlips[t] = 1f;
            }
        }
        float minFoeEhpSafe = hasLiveFoe ? MathF.Max(1f, minFoeEhp) : 1f;
        float hasLiveFoeF = hasLiveFoe ? 1f : 0f;

        // 6. Branch 1: Combat Zone.HAND Ent.CARD (22 dims)
        Span<float> hIn = stackalloc float[22];
        Span<float> hLn = stackalloc float[22];
        float[] hHid = new float[w.HandHid];
        float teamDmgSym = Symlog(teamDmgNow);
        float minEhpSym = Symlog(minFoeEhpSafe) * hasLiveFoeF;
        float teamCov = Math.Clamp(teamDmgNow / minFoeEhpSafe, 0f, 2f) * hasLiveFoeF;

        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cs = Math.Clamp((int)raw[ro + w.CSeat], 0, 3);
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int co = cid * CC2_CARD_COLS;
            bool upg = raw[ro + w.CUpg] > 0;

            float cIsAtk = w.CardTbl[co + 0];
            float cIsAllyBlk = w.CardTbl[co + 1];
            float cIsAllAllies = w.CardTbl[co + 2];
            float cIsIntercept = w.CardTbl[co + 3];
            float cIsFlank = w.CardTbl[co + 5];
            float cIsKnock = w.CardTbl[co + 6];
            float cIsTag = w.CardTbl[co + 7];
            float cIsEgift = w.CardTbl[co + 8];
            float isAnyAmp = Math.Clamp(cIsFlank + cIsKnock + cIsTag, 0f, 1f);

            float eAllyBlk = effAllyBlkArr[t];
            float lDmg = liveDmgArr[t];
            float lBlk = liveBlkArr[t];

            bool anySaved = false, anyStillDies = false;
            float saveCnt = 0f;
            for (int j = 0; j < 4; j++)
            {
                if (j == cs || seatLethal[j] <= 0.5f) continue;
                if (seatUnblk[j] - eAllyBlk < seatHp[j])
                {
                    anySaved = true;
                    saveCnt += 1f;
                }
                else
                {
                    anyStillDies = true;
                }
            }
            float exactAllySave = anySaved ? 1f : 0f;
            float allyStillDies = (anyStillDies && !anySaved) ? 1f : 0f;

            float iMargin = seatHp[cs] + seatBlk[cs] + lBlk - inc[cs] - worstLethalAllyInc[cs];
            float iDualSurv = (anyAllyLethal[cs] > 0.5f && iMargin > 0f) ? 1f : 0f;
            float iSuicide = (anyAllyLethal[cs] > 0.5f && iMargin <= 0f) ? 1f : 0f;

            float flankFlips = (hasNlFoe && (teamDmgNow + allyDmgNow[cs] >= minNlEhp)) ? 1f : 0f;
            float knockMult = upg ? 2f : 1f;
            float knockFlips = (hasNlFoe && (teamDmgNow + knockMult * allyDmgNow[cs] >= minNlEhp)) ? 1f : 0f;
            float tagFlips = (hasNlFoe && (teamDmgNow + allyMaxAtk[cs] >= minNlEhp)) ? 1f : 0f;
            float engFlips = (hasNlFoe && (teamDmgNow + allyUnlockDmg[cs] >= minNlEhp)) ? 1f : 0f;

            hIn[0] = canPlayArr[t];
            hIn[1] = cs == actSeat ? 1f : 0f;
            hIn[2] = cIsAllyBlk * exactAllySave;
            hIn[3] = cIsAllyBlk * allyStillDies;
            hIn[4] = cIsAllyBlk * cIsAllAllies * Math.Clamp(saveCnt / 3f, 0f, 1f);
            hIn[5] = cIsAllyBlk * Symlog(eAllyBlk);
            hIn[6] = cIsIntercept * iDualSurv;
            hIn[7] = cIsIntercept * iSuicide;
            hIn[8] = cIsAtk * Symlog(lDmg);
            hIn[9] = cIsAtk * anyFoeTeamLethal;
            hIn[10] = cIsAtk * anyFoeKillSaves;
            hIn[11] = cIsAtk * Math.Clamp(lDmg / minFoeEhpSafe, 0f, 2f) * hasLiveFoeF;
            hIn[12] = cIsAtk * (lDmg >= minFoeEhpSafe ? 1f : 0f) * hasLiveFoeF;
            hIn[13] = cIsFlank * flankFlips;
            hIn[14] = cIsKnock * knockFlips;
            hIn[15] = cIsTag * tagFlips;
            hIn[16] = isAnyAmp * Symlog(allyDmgNow[cs]);
            hIn[17] = cIsEgift * engFlips;
            hIn[18] = cIsEgift * Symlog(allyUnlockDmg[cs]);
            hIn[19] = teamDmgSym;
            hIn[20] = minEhpSym;
            hIn[21] = teamCov;

            float absSum = 0f;
            for (int k = 0; k < 22; k++) absSum += MathF.Abs(hIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, w.HandInW, w.HandInB, hHid, 22, w.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, w.HandOutW, tmpD, w.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // 7. Branch 2: Combat Living Enemy Ent.CREATURE (12 dims)
        Span<float> cIn = stackalloc float[12];
        Span<float> cLn = stackalloc float[12];
        float[] cHid = new float[w.CreHid];
        for (int t = 0; t < T; t++)
        {
            if (!isFoeAlive[t]) continue;
            float ehp = foeEhp[t];
            int fo = t * 4;
            float foeTotInc = 0f;
            for (int s = 0; s < 4; s++) foeTotInc += foeInc[fo + s] * seatAlive[s];
            float alreadyAmped = foeAmp[t] > 0.5f ? 1f : 0f;

            cIn[0] = Symlog(ehp);
            cIn[1] = Math.Clamp(teamDmgNow / MathF.Max(1f, ehp), 0f, 2f);
            cIn[2] = foeTeamLethal[t];
            cIn[3] = foeKillSaves[t];
            cIn[4] = foeAnyAmpFlips[t];
            cIn[5] = foeAnyTagFlips[t];
            cIn[6] = foeAnyEngFlips[t];
            cIn[7] = Symlog(MathF.Max(0f, ehp - teamDmgNow));
            cIn[8] = Symlog(foeBlk[t]);
            cIn[9] = Math.Clamp(foeTotInc / 30f, 0f, 3f);
            cIn[10] = alreadyAmped * foeTeamLethal[t];
            cIn[11] = (ehp <= minFoeEhp + 0.5f) ? 1f : 0f;

            float absSum = 0f;
            for (int k = 0; k < 12; k++) absSum += MathF.Abs(cIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(cIn, cLn);
                LinearInto(cLn, w.CreInW, w.CreInB, cHid, 12, w.CreHid);
                GeluTanhInPlace(cHid);
                LinearNoBiasInto(cHid, w.CreOutW, tmpD, w.CreHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }
    }
}
