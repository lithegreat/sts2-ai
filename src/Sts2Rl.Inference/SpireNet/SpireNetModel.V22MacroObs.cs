using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class MacroObsV1Data
{
    public bool HasPubRun;
    public int NCardRows, NRelicRows, NPowerRows, NEncRows, NEvOptRows, NVarRows, NMpRows;
    public int IdRestHeal, IdRestSmith, IdShopRem, IdShopPot, IdEvOrobas;
    public int IdRelArchaicTooth, IdRelTouchOrobas, IdCharRegent, IdCharIronclad, IdMonKd;
    public int IdCDisint, IdCMindRot, IdCSloth, IdCWasteAway, IdCWither, IdCFnp, IdCDe, IdCRupture, IdCPrepared;
    public int IdPwDisint, IdPwMindRot, IdPwSloth, IdPwWasteAway, IdPwFnp, IdPwDe, IdPwRupture, IdPwCorruption;
    public int GKind, GAct, GTotalFloor, GInCombat, GRound, GBoss1, GBoss2, DEventId, SCharId;
    public int CZone, CSeat, CCnt, CId, CUpg, CEcost, CScost, CKw, CEnch, CHflags;
    public int RRid, RZone, RCnt, CrModel, CrEnemyOff, PwPid, PwAmt;
    public int MnType, MnState, MnFlags, OptKind, OptKey, OptFlags, OptPrice;
    public int RestOptOff, ShopOptOff, EventOptOff, VVid, VShown, RfCat, RfVid, RefRelicOff;
    public int PrRemPrice, PrNormVis, PrWeakLen;

    public required float[] CardUpgDeltaTbl;   // [NCardRows * 12]
    public required float[] CardMacroTbl;      // [NCardRows * 17]
    public required float[] EventOptV2Tbl;     // [NEvOptRows * 28]
    public required float[] BossMechTbl;       // [NEncRows * 12]
    public required float[] RelicTraitTbl;     // [NRelicRows * 6]
    public required float[] VarRoleTbl;        // [NVarRows * 8]
    public required float[] MpTypeTbl;         // [NMpRows * 7]
    public required float[] RelMacroTbl;       // [NRelicRows * 20]
    public required float[] OrobasPool12Tbl;   // [NRelicRows]

    public required float[] CardOutW;          // [d * 56]
    public required float[] OptionOutW;        // [d * 86]
    public required float[] MapNodeOutW;       // [d * 24]
    public required float[] GlobalInW;         // [d * 76]
    public required float[] GlobalPostW;       // [d * 76]
}

public sealed partial class SpireNetModel
{
    private const int KindCardSelect = 3;
    private const int ZonePreview = 9;
    private const int InnateKeywordBit = 1 << 2;
    private const int OptionFlagLethal = 2;

    private static MacroObsV1Data LoadMacroObsV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.GetBoolean();
        float[] T(string k) => tensors[k].Data;
        return new MacroObsV1Data
        {
            HasPubRun = Gb(j, "has_pub_run"),
            NCardRows = Gi(j, "n_card_rows"),
            NRelicRows = Gi(j, "n_relic_rows"),
            NPowerRows = Gi(j, "n_power_rows"),
            NEncRows = Gi(j, "n_enc_rows"),
            NEvOptRows = Gi(j, "n_ev_opt_rows"),
            NVarRows = Gi(j, "n_var_rows"),
            NMpRows = Gi(j, "n_mp_rows"),
            IdRestHeal = Gi(j, "id_rest_heal"),
            IdRestSmith = Gi(j, "id_rest_smith"),
            IdShopRem = Gi(j, "id_shop_rem"),
            IdShopPot = Gi(j, "id_shop_pot"),
            IdEvOrobas = Gi(j, "id_ev_orobas"),
            IdRelArchaicTooth = Gi(j, "id_rel_archaic_tooth"),
            IdRelTouchOrobas = Gi(j, "id_rel_touch_orobas"),
            IdCharRegent = Gi(j, "id_char_regent"),
            IdCharIronclad = Gi(j, "id_char_ironclad"),
            IdMonKd = Gi(j, "id_mon_kd"),
            IdCDisint = Gi(j, "id_c_disint"),
            IdCMindRot = Gi(j, "id_c_mind_rot"),
            IdCSloth = Gi(j, "id_c_sloth"),
            IdCWasteAway = Gi(j, "id_c_waste_away"),
            IdCWither = Gi(j, "id_c_wither"),
            IdCFnp = Gi(j, "id_c_fnp"),
            IdCDe = Gi(j, "id_c_de"),
            IdCRupture = Gi(j, "id_c_rupture"),
            IdCPrepared = Gi(j, "id_c_prepared"),
            IdPwDisint = Gi(j, "id_pw_disint"),
            IdPwMindRot = Gi(j, "id_pw_mind_rot"),
            IdPwSloth = Gi(j, "id_pw_sloth"),
            IdPwWasteAway = Gi(j, "id_pw_waste_away"),
            IdPwFnp = Gi(j, "id_pw_fnp"),
            IdPwDe = Gi(j, "id_pw_de"),
            IdPwRupture = Gi(j, "id_pw_rupture"),
            IdPwCorruption = Gi(j, "id_pw_corruption"),
            GKind = Gi(j, "g_kind"),
            GAct = Gi(j, "g_act"),
            GTotalFloor = Gi(j, "g_total_floor"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            GBoss1 = Gi(j, "g_boss1"),
            GBoss2 = Gi(j, "g_boss2"),
            DEventId = Gi(j, "d_event_id"),
            SCharId = Gi(j, "s_char_id"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CCnt = Gi(j, "c_cnt"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CScost = Gi(j, "c_scost"),
            CKw = Gi(j, "c_kw"),
            CEnch = Gi(j, "c_ench"),
            CHflags = Gi(j, "c_hflags"),
            RRid = Gi(j, "r_rid"),
            RZone = Gi(j, "r_zone"),
            RCnt = Gi(j, "r_cnt"),
            CrModel = Gi(j, "cr_model"),
            CrEnemyOff = Gi(j, "cr_enemy_off"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            MnType = Gi(j, "mn_type"),
            MnState = Gi(j, "mn_state"),
            MnFlags = Gi(j, "mn_flags"),
            OptKind = Gi(j, "opt_kind"),
            OptKey = Gi(j, "opt_key"),
            OptFlags = Gi(j, "opt_flags"),
            OptPrice = Gi(j, "opt_price"),
            RestOptOff = Gi(j, "rest_opt_off"),
            ShopOptOff = Gi(j, "shop_opt_off"),
            EventOptOff = Gi(j, "event_opt_off"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            RfCat = Gi(j, "rf_cat"),
            RfVid = Gi(j, "rf_vid"),
            RefRelicOff = Gi(j, "ref_relic_off"),
            PrRemPrice = Gi(j, "pr_rem_price"),
            PrNormVis = Gi(j, "pr_norm_vis"),
            PrWeakLen = Gi(j, "pr_weak_len"),
            CardUpgDeltaTbl = decF32["mo1.card_upg_delta_tbl"],
            CardMacroTbl = decF32["mo1.card_macro_tbl"],
            EventOptV2Tbl = decF32["mo1.event_opt_v2_tbl"],
            BossMechTbl = decF32["mo1.boss_mech_tbl"],
            RelicTraitTbl = decF32["mo1.relic_trait_tbl"],
            VarRoleTbl = decF32["mo1.var_role_tbl"],
            MpTypeTbl = decF32["mo1.mp_type_tbl"],
            RelMacroTbl = decF32["mo1.rel_macro_tbl"],
            OrobasPool12Tbl = decF32["mo1.orobas_pool12_tbl"],
            CardOutW = T("macro_obs_v1.card_out.weight"),
            OptionOutW = T("macro_obs_v1.option_out.weight"),
            MapNodeOutW = T("macro_obs_v1.map_node_out.weight"),
            GlobalInW = T("macro_obs_v1.global_in.weight"),
            GlobalPostW = T("macro_obs_v1.global_post.weight"),
        };
    }

    private void ApplyMacroObsV1(
        SpireNetSample sample,
        MechSharedState sh,
        float[] H,
        float[] mechGlobalPre,
        float[] mechGlobalPost,
        float[] tmpD)
    {
        MacroObsV1Data mo = _macroObsV1!;
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0 || types[0] != EntGlobal) return;

        // 1. Frame-level GLOBAL / DECISION / acting seat / owned potions / PUB_RUN
        int kind = raw[mo.GKind];
        int act = raw[mo.GAct];
        float floor = raw[mo.GTotalFloor];
        bool inCombat = raw[mo.GInCombat] > 0;
        int round = raw[mo.GRound];
        int boss1 = Math.Clamp((int)raw[mo.GBoss1], 0, mo.NEncRows - 1);
        int boss2 = Math.Clamp((int)raw[mo.GBoss2], 0, mo.NEncRows - 1);
        bool hasBoss2 = boss2 > 1;
        bool isRest = kind == KindRest;
        bool isShop = kind == KindShop;
        bool isEvent = kind == KindEvent;
        bool isCardSel = kind == KindCardSelect;

        int evId = 0, charId = 0;
        int nOwnedPots = 0;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision) evId += raw[t * W + mo.DEventId];
            else if (types[t] == EntSeat && (raw[t * W + ms.SActs] & 1) != 0 && raw[t * W + ms.SSeat] == sh.ActSeatNum)
                charId += raw[t * W + mo.SCharId];
            if (sh.POwned[t]) nOwnedPots++;
        }

        float seatHp = MathF.Max(0f, sh.Seat[SHp]);
        float seatMaxHp = MathF.Max(1f, sh.Seat[SMaxHp]);
        float hpFrac = Math.Clamp(seatHp / seatMaxHp, 0f, 1f);
        float missingHp = MathF.Max(0f, seatMaxHp - seatHp);
        float missingHpFrac = Math.Clamp(missingHp / seatMaxHp, 0f, 1f);
        float seatBlk = MathF.Max(0f, sh.Seat[SBlock]);
        float seatGold = MathF.Max(0f, sh.Seat[SGold]);
        float seatPotSlots = MathF.Max(0f, sh.Seat[SPotSlots]);
        bool hasEmptyPot = (seatPotSlots - nOwnedPots) > 0.5f;
        bool hasNoPots = nOwnedPots == 0;

        float prunRemPrice = 75f, weakPoolRem = 0f;
        if (mo.HasPubRun)
        {
            bool hasPr = false;
            float p0 = 0f, p1 = 0f, p2 = 0f;
            for (int r = 0; r < N; r++)
            {
                if (types[r] != EntPubRun) continue;
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T) continue;
                hasPr = true;
                int ro = r * W;
                p0 += raw[ro + mo.PrRemPrice];
                p1 += raw[ro + mo.PrNormVis];
                p2 += raw[ro + mo.PrWeakLen];
            }
            if (hasPr)
            {
                prunRemPrice = p0 > 0f ? p0 : 75f;
                weakPoolRem = MathF.Max(0f, p2 - p1);
            }
        }

        // 2. Live Ent.VAR pooling onto owner tokens [T, 9]
        float[,] tokVars = new float[T, 9];
        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntVar) continue;
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;
            int vid = Math.Clamp((int)raw[ro + mo.VVid], 0, mo.NVarRows - 1);
            float vAbs = Math.Clamp(MathF.Abs(raw[ro + mo.VShown]), 0f, 999f);
            int vrOff = vid * 8;
            for (int c = 0; c < 8; c++) tokVars[own, c] += mo.VarRoleTbl[vrOff + c] * vAbs;
            tokVars[own, 8] += vAbs;
        }

        // 3. Owned Relics -> Macro Flags (20) + Wuppy damaged check
        float[] relB = new float[20];
        bool wuppyDamaged = false;
        for (int t = 0; t < T; t++)
        {
            if (!sh.IsRelOwn[t]) continue;
            int ro = t * W;
            int rid = Math.Clamp((int)raw[ro + mo.RRid], 0, mo.NRelicRows - 1);
            float rcnt = raw[ro + mo.RCnt];
            int rmOff = rid * 20;
            for (int c = 0; c < 20; c++)
            {
                float v = mo.RelMacroTbl[rmOff + c];
                if (c == 3 && rcnt >= 2.5f) v = 0f;
                else if (c == 15 && rcnt < 3.5f) v = 0f;
                else if (c == 16 && rcnt <= 0.5f) v = 0f;
                relB[c] += v;
            }
            if (mo.RelMacroTbl[rmOff + 4] > 0.5f)
            {
                float wMaxHp = tokVars[t, 3];
                if ((wMaxHp > 0.5f && rcnt < wMaxHp - 0.5f) || (wMaxHp <= 0.5f && rcnt >= 0f && rcnt < 29.5f))
                {
                    wuppyDamaged = true;
                }
            }
        }
        for (int c = 0; c < 20; c++) relB[c] = Math.Clamp(relB[c], 0f, 1f);
        float hasPanto = relB[0], hasMeat = relB[1], hasFeather = relB[2], hasGiryaAvail = relB[3];
        float hasPillow = relB[5], hasHumid = relB[6], hasDream = relB[7], hasMailbox = relB[8];
        float hasCmbHeal = relB[9], hasMiniTent = relB[10];
        float hasMoltenEgg = relB[11], hasToxicEgg = relB[12], hasFrozenEgg = relB[13];
        float hasFresnel = relB[14], has5Rings = relB[15], hasCrucible = relB[16];
        float hasDiscRel = relB[17], hasSozu = relB[18];

        // 4. 16-Step Single-Path Map DAG DP (MapBossMacroV1)
        const float BIG = 32f;
        bool hasMap = false, hasCurrMn = false;
        bool[] isMn = new bool[T], tReach = new bool[T], tCurr = new bool[T], hasOutEdge = new bool[T];
        float[] tElite = new float[T], tRest = new float[T], tShop = new float[T], tFight = new float[T], tMon = new float[T];
        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntMapNode) continue;
            hasMap = true;
            isMn[t] = true;
            int ro = t * W;
            int pt = Math.Clamp((int)raw[ro + mo.MnType], 0, mo.NMpRows - 1);
            int mpOff = pt * 7;
            tElite[t] = mo.MpTypeTbl[mpOff + 0];
            tRest[t] = mo.MpTypeTbl[mpOff + 1];
            tShop[t] = mo.MpTypeTbl[mpOff + 2];
            tFight[t] = mo.MpTypeTbl[mpOff + 4];
            tMon[t] = mo.MpTypeTbl[mpOff + 5];
            int st = raw[ro + mo.MnState];
            tReach[t] = st == MapNodeStateReachable;
            tCurr[t] = st == MapNodeStateCurrent;
            if (tCurr[t]) hasCurrMn = true;
        }

        float gMinRests = 0f, gMaxRests = 0f, gMaxShopsAhead = 0f, gMaxElites = 0f, gMinElites = 0f, gElB4Rest = 0f;
        bool fallbackPreBoss = MathF.Abs(floor - 16f) < 0.5f || MathF.Abs(floor - 32f) < 0.5f || MathF.Abs(floor - 47f) < 0.5f;
        float gRowsToBoss = fallbackPreBoss ? 1f : 8f;
        float gDistRest = 4f;

        if (hasMap)
        {
            int nEdges = sample.NEdges;
            int[] outU = new int[nEdges], outV = new int[nEdges];
            int nOut = 0;
            for (int e = 0; e < nEdges; e++)
            {
                if (sample.Edges[e * 3 + 2] != 0) continue;
                int u = sample.Edges[e * 3 + 0], v = sample.Edges[e * 3 + 1];
                if (u >= 0 && u < T && v >= 0 && v < T)
                {
                    outU[nOut] = u;
                    outV[nOut] = v;
                    hasOutEdge[u] = true;
                    nOut++;
                }
            }

            float[,] dp = new float[T, 11];
            float[,] nxt = new float[T, 11];
            for (int t = 0; t < T; t++)
            {
                if (!isMn[t]) continue;
                bool rb = tRest[t] > 0.5f, sb = tShop[t] > 0.5f;
                dp[t, 0] = tElite[t];
                dp[t, 1] = tRest[t];
                dp[t, 2] = tShop[t];
                dp[t, 3] = BIG - tElite[t];
                dp[t, 4] = BIG - tRest[t];
                dp[t, 5] = rb ? BIG : (BIG - tFight[t]);
                dp[t, 6] = rb ? 0f : tElite[t];
                dp[t, 7] = tRest[t];
                dp[t, 8] = 0f;
                dp[t, 9] = rb ? BIG : 0f;
                dp[t, 10] = sb ? BIG : 0f;
            }

            for (int step = 0; step < MapDpSteps; step++)
            {
                Array.Clear(nxt, 0, nxt.Length);
                for (int e = 0; e < nOut; e++)
                {
                    int u = outU[e], v = outV[e];
                    for (int c = 0; c < 11; c++)
                    {
                        if (dp[v, c] > nxt[u, c]) nxt[u, c] = dp[v, c];
                    }
                }
                for (int t = 0; t < T; t++)
                {
                    float isM = isMn[t] ? 1f : 0f;
                    bool rb = tRest[t] > 0.5f, sb = tShop[t] > 0.5f;
                    float notRb = rb ? 0f : 1f;
                    float m0 = nxt[t, 0], m1 = nxt[t, 1], m2 = nxt[t, 2], m3 = nxt[t, 3], m4 = nxt[t, 4];
                    float mx5 = nxt[t, 5], m6 = nxt[t, 6], m7 = nxt[t, 7], m8 = nxt[t, 8], m9 = nxt[t, 9], m10 = nxt[t, 10];
                    dp[t, 0] = Math.Clamp(tElite[t] + m0 * isM, 0f, BIG);
                    dp[t, 1] = Math.Clamp(tRest[t] + m1 * isM, 0f, BIG);
                    dp[t, 2] = Math.Clamp((sb ? 1f : 0f) + m2 * isM, 0f, BIG);
                    dp[t, 3] = Math.Clamp(isMn[t] ? (hasOutEdge[t] ? m3 - tElite[t] : BIG - tElite[t]) : 0f, -BIG, BIG);
                    dp[t, 4] = Math.Clamp(isMn[t] ? (hasOutEdge[t] ? m4 - tRest[t] : BIG - tRest[t]) : 0f, -BIG, BIG);
                    dp[t, 5] = Math.Clamp(rb ? BIG : (isMn[t] ? (hasOutEdge[t] ? mx5 - tFight[t] : BIG - tFight[t]) : 0f), -BIG, BIG);
                    dp[t, 6] = Math.Clamp((rb ? 0f : tElite[t]) + m6 * notRb, 0f, BIG);
                    dp[t, 7] = Math.Clamp(rb ? (1f + m0) : (m7 > 0.5f ? m7 + tElite[t] : 0f), 0f, BIG);
                    dp[t, 8] = Math.Clamp((isMn[t] && hasOutEdge[t]) ? m8 + 1f : 0f, 0f, BIG);
                    dp[t, 9] = Math.Clamp(rb ? BIG : Math.Clamp(m9 - 1f, 0f, BIG), 0f, BIG);
                    dp[t, 10] = Math.Clamp(sb ? BIG : Math.Clamp(m10 - 1f, 0f, BIG), 0f, BIG);
                }
            }

            float[] anchor = new float[8];
            float[] mnFeat = new float[24];
            float remPSafe = MathF.Max(1f, prunRemPrice);
            float act3F = act == 2 ? 1f : 0f;
            for (int t = 0; t < T; t++)
            {
                if (!isMn[t]) continue;
                float mnMaxEl = dp[t, 0], mnMaxRe = dp[t, 1], mnMaxSh = dp[t, 2];
                float mnMinEl = MathF.Max(0f, BIG - dp[t, 3]);
                float mnMinRe = MathF.Max(0f, BIG - dp[t, 4]);
                float mnMinFiB4Re = MathF.Max(0f, BIG - dp[t, 5]);
                float mnElNoRe = dp[t, 6];
                float mnSafeEl = MathF.Max(0f, dp[t, 7] - 1f);
                float mnRowsBoss = dp[t, 8];
                float mnDistRe = Math.Clamp(BIG - dp[t, 9], 0f, BIG);
                float mnDistSh = Math.Clamp(BIG - dp[t, 10], 0f, BIG);
                float mnDistReEff = mnDistRe < BIG - 0.5f ? mnDistRe : 16f;
                float mnDistShEff = mnDistSh < BIG - 0.5f ? mnDistSh : 16f;

                bool isAnchor = hasCurrMn ? tCurr[t] : tReach[t];
                if (isAnchor)
                {
                    float shAhead = MathF.Max(0f, mnMaxSh - (tCurr[t] ? tShop[t] : 0f));
                    if (mnMinRe > anchor[0]) anchor[0] = mnMinRe;
                    if (mnMaxRe > anchor[1]) anchor[1] = mnMaxRe;
                    if (shAhead > anchor[2]) anchor[2] = shAhead;
                    if (mnMaxEl > anchor[3]) anchor[3] = mnMaxEl;
                    if (mnMinEl > anchor[4]) anchor[4] = mnMinEl;
                    if (mnRowsBoss > anchor[5]) anchor[5] = mnRowsBoss;
                    if (mnDistReEff > anchor[6]) anchor[6] = mnDistReEff;
                    if (mnElNoRe > anchor[7]) anchor[7] = mnElNoRe;
                }

                float isEl = tElite[t], isRe = tRest[t], isSh = tShop[t], isMo = tMon[t];
                float isRc = tReach[t] ? 1f : 0f;
                mnFeat[0] = Math.Clamp(mnMinRe * 0.25f, 0f, 2f);
                mnFeat[1] = Math.Clamp(mnMinFiB4Re / 6f, 0f, 2f);
                mnFeat[2] = Math.Clamp(mnElNoRe * 0.25f, 0f, 2f);
                mnFeat[3] = Math.Clamp(mnSafeEl * 0.25f, 0f, 2f);
                mnFeat[4] = Math.Clamp(mnMaxSh / 3f, 0f, 2f);
                mnFeat[5] = Math.Clamp(mnRowsBoss / 16f, 0f, 1.5f);
                mnFeat[6] = isEl * missingHpFrac;
                mnFeat[7] = isEl * (hpFrac < 0.65f ? 1f : 0f);
                mnFeat[8] = Math.Clamp(mnMinEl * 0.25f, 0f, 2f) * missingHpFrac;
                mnFeat[9] = Math.Clamp(mnElNoRe * 0.25f, 0f, 2f) * missingHpFrac;
                mnFeat[10] = isEl * (hasNoPots ? 1f : 0f);
                mnFeat[11] = isEl * (hpFrac >= 0.75f ? 1f : 0f) * (mnSafeEl > 0.5f ? 1f : 0f);
                mnFeat[12] = Math.Clamp(mnSafeEl * 0.25f, 0f, 2f) * hpFrac;
                mnFeat[13] = isEl * (mnMinFiB4Re < 0.5f ? 1f : 0f);
                mnFeat[14] = isSh * Math.Clamp(seatGold / remPSafe, 0f, 4f) * 0.25f;
                mnFeat[15] = isSh * (seatGold >= prunRemPrice + 150f ? 1f : 0f);
                mnFeat[16] = (1f / (1f + mnDistShEff)) * Math.Clamp(seatGold / 250f, 0f, 2f);
                mnFeat[17] = isMo * (weakPoolRem > 0.5f ? 1f : 0f);
                mnFeat[18] = isMo * Math.Clamp(weakPoolRem / 3f, 0f, 1f);
                mnFeat[19] = isRe * missingHpFrac;
                mnFeat[20] = isSh * (hasEmptyPot ? 1f : 0f) * (mnRowsBoss <= 4.5f ? 1f : 0f);
                mnFeat[21] = isRe * (mnRowsBoss <= 2.5f ? 1f : 0f) * missingHpFrac;
                mnFeat[22] = isRc * (mnMinRe < 0.5f ? 1f : 0f) * (hpFrac < 0.70f ? 1f : 0f);
                mnFeat[23] = isRc * (mnMaxSh < 0.5f ? 1f : 0f) * act3F;
                LinearNoBiasInto(mnFeat, mo.MapNodeOutW, tmpD, 24, d);
                AddInPlace(H.AsSpan(t * d, d), tmpD, d);
            }

            gMinRests = anchor[0];
            gMaxRests = anchor[1];
            gMaxShopsAhead = anchor[2];
            gMaxElites = anchor[3];
            gMinElites = anchor[4];
            gRowsToBoss = anchor[5];
            gDistRest = anchor[6];
            gElB4Rest = anchor[7];
        }

        float isPreBossRest = ((hasMap && gRowsToBoss <= 1.5f && gRowsToBoss >= 0.5f) || (!hasMap && fallbackPreBoss)) ? 1f : 0f;
        float isAct3DblBoss = (act == 2 && hasBoss2) ? 1f : 0f;
        float isLastShopRun = (act == 2 && hasMap && gMaxShopsAhead < 0.5f) ? 1f : 0f;

        // 5. Deck Macro Curve, Hypergeom, Rest Upgrade-Delta, Combat KD/Wither/IC/Silent prep
        int V = mo.NCardRows;
        float[] deckCopiesTot = new float[V], deckCopiesUpg = new float[V];
        float[] dk = new float[17];
        float[] duSum = new float[6], duMax = new float[3];

        // Combat powers & KD alive
        bool kdAlive = false;
        if (inCombat && mo.IdMonKd > 0)
        {
            int kdModel = mo.CrEnemyOff + mo.IdMonKd;
            for (int t = 0; t < T; t++)
            {
                if (sh.IsEnemyAlive[t] && raw[t * W + mo.CrModel] == kdModel) { kdAlive = true; break; }
            }
        }
        float pwDisint = 0f, pwMrot = 0f, pwSloth = 0f, pwWaste = 0f, pwFnp = 0f;
        bool pwCorr = false;
        if (inCombat)
        {
            for (int r = 0; r < N; r++)
            {
                if (!sh.PwOnP[r]) continue;
                int ro = r * W;
                int pid = raw[ro + mo.PwPid];
                if (pid <= 0) continue;
                float amt = raw[ro + mo.PwAmt];
                if (pid == mo.IdPwDisint) pwDisint += amt;
                if (pid == mo.IdPwMindRot) pwMrot += amt;
                if (pid == mo.IdPwSloth) pwSloth += amt;
                if (pid == mo.IdPwWasteAway) pwWaste += amt;
                if (pid == mo.IdPwFnp) pwFnp += amt;
                if (pid == mo.IdPwCorruption && amt > 0.5f) pwCorr = true;
            }
            pwDisint = MathF.Max(0f, pwDisint);
            pwMrot = MathF.Max(0f, pwMrot);
            pwSloth = MathF.Max(0f, pwSloth);
            pwWaste = MathF.Max(0f, pwWaste);
            pwFnp = MathF.Max(0f, pwFnp);
        }

        // First card pass: deck copies, deck stats, choice map, preview->choice, combat pile & hand summaries
        float cmbPileTot = 0f, cmbPileLow = 0f, handBlkSum = 0f;
        float witherLiveSum = 0f, witherExtraSum = 0f;
        bool hasFnpDe = false, hasExhPlay = false, hasRupPlay = false, hasSelfHp = false, hasSilDisc = false, hasSlyHand = false, hasFreePrep = false;
        int nExhPlay = 0, nSlyHand = 0;
        bool[] tokIsChoice = new bool[T];
        float[,] tokPrevOnChoice = new float[T, 12];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            int cSeat = raw[ro + mo.CSeat];
            if (cSeat != sh.ActSeatNum && cSeat >= 0) continue;
            int zone = raw[ro + mo.CZone];
            float cnt = MathF.Max(1f, raw[ro + mo.CCnt]);
            int cid = Math.Clamp((int)raw[ro + mo.CId], 0, V - 1);
            int upg = raw[ro + mo.CUpg];
            float ecost = raw[ro + mo.CEcost];
            int kw = raw[ro + mo.CKw];
            bool canPlay = (raw[ro + mo.CHflags] & HandFlagCanPlay) != 0;
            int cmOff = cid * 17, udOff = cid * 12;

            if (zone == ZoneChoice) tokIsChoice[t] = true;

            if (zone == ZoneDeck)
            {
                deckCopiesTot[cid] += cnt;
                if (upg > 0) deckCopiesUpg[cid] += cnt;
                float effCost = ecost >= 0f ? ecost : mo.CardMacroTbl[cmOff + 13];
                bool isX = mo.CardMacroTbl[cmOff + 11] > 0.5f;
                bool isCurse = mo.CardMacroTbl[cmOff + 2] > 0.5f;
                dk[0] += cnt;
                dk[1] += cnt * mo.CardMacroTbl[cmOff + 0];
                dk[2] += cnt * mo.CardMacroTbl[cmOff + 1];
                dk[3] += cnt * mo.CardMacroTbl[cmOff + 2];
                dk[4] += cnt * mo.CardMacroTbl[cmOff + 3];
                dk[5] += cnt * mo.CardMacroTbl[cmOff + 4];
                dk[6] += cnt * mo.CardMacroTbl[cmOff + 5];
                dk[7] += cnt * mo.CardMacroTbl[cmOff + 6];
                dk[8] += cnt * mo.CardMacroTbl[cmOff + 7];
                dk[9] += cnt * mo.CardMacroTbl[cmOff + 8];
                if (mo.CardMacroTbl[cmOff + 9] > 0.5f || (kw & ExhaustKeywordBit) != 0) dk[10] += cnt;
                if (!isX && !isCurse && ecost >= 0f && effCost <= 0.5f) dk[11] += cnt;
                if (!isX && effCost > 0.5f && effCost <= 1.5f) dk[12] += cnt;
                if (!isX && effCost > 1.5f) dk[13] += cnt;
                dk[14] += cnt * mo.CardMacroTbl[cmOff + 11];
                dk[15] += cnt * Math.Clamp(effCost, 0f, 6f);
                if (upg > 0) dk[16] += cnt;

                if (upg == 0 && mo.CardUpgDeltaTbl[udOff + 0] > 0.5f)
                {
                    duSum[0] += cnt;
                    duSum[1] += cnt * mo.CardUpgDeltaTbl[udOff + 1];
                    duSum[2] += cnt * MathF.Min(1f, mo.CardUpgDeltaTbl[udOff + 4] + mo.CardUpgDeltaTbl[udOff + 3]);
                    duSum[3] += cnt * MathF.Min(1f, mo.CardUpgDeltaTbl[udOff + 5] + mo.CardUpgDeltaTbl[udOff + 6]);
                    duSum[4] += cnt * mo.CardMacroTbl[cmOff + 5];
                    duSum[5] += cnt * mo.CardMacroTbl[cmOff + 12];
                    if (mo.CardUpgDeltaTbl[udOff + 8] > duMax[0]) duMax[0] = mo.CardUpgDeltaTbl[udOff + 8];
                    if (mo.CardUpgDeltaTbl[udOff + 9] > duMax[1]) duMax[1] = mo.CardUpgDeltaTbl[udOff + 9];
                    if (mo.CardUpgDeltaTbl[udOff + 10] > duMax[2]) duMax[2] = mo.CardUpgDeltaTbl[udOff + 10];
                }
            }

            if (inCombat && (zone == ZoneHand || zone == ZoneDraw || zone == ZoneDiscard))
            {
                cmbPileTot += cnt;
                if (ecost >= 0f && ecost <= 1f) cmbPileLow += cnt;
            }
            if (inCombat && zone == ZoneHand)
            {
                handBlkSum += MathF.Max(0f, tokVars[t, 6]);
                if (mo.IdCWither > 0 && cid == mo.IdCWither)
                {
                    float wl = tokVars[t, 5] > 0.5f ? tokVars[t, 5] : 3f;
                    witherLiveSum += wl;
                    witherExtraSum += MathF.Max(0f, wl - 3f);
                }
                if ((kw & SlyKeywordBit) != 0) { hasSlyHand = true; nSlyHand++; }
                if (canPlay)
                {
                    bool isFnpDe = (mo.IdCFnp > 0 && cid == mo.IdCFnp) || (mo.IdCDe > 0 && cid == mo.IdCDe);
                    bool isExh = !isFnpDe && (mo.CardMacroTbl[cmOff + 14] > 0.5f || (kw & ExhaustKeywordBit) != 0 || (pwCorr && mo.CardMacroTbl[cmOff + 4] > 0.5f));
                    bool isRup = mo.IdCRupture > 0 && cid == mo.IdCRupture;
                    bool isSelfHp = !isRup && mo.CardMacroTbl[cmOff + 15] > 0.5f;
                    if (isFnpDe) hasFnpDe = true;
                    if (isExh) { hasExhPlay = true; nExhPlay++; }
                    if (isRup) hasRupPlay = true;
                    if (isSelfHp) hasSelfHp = true;
                    if (mo.CardMacroTbl[cmOff + 16] > 0.5f) hasSilDisc = true;
                    if (mo.IdCPrepared > 0 && cid == mo.IdCPrepared && ecost <= 0.5f) hasFreePrep = true;
                }
            }
        }

        // Preview -> Choice scatter (when Kind.CARD_SELECT)
        if (isCardSel)
        {
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard) continue;
                int ro = t * W;
                int cSeat = raw[ro + mo.CSeat];
                if ((cSeat != sh.ActSeatNum && cSeat >= 0) || raw[ro + mo.CZone] != ZonePreview) continue;
                int tgt = rel[t * 3 + 1];
                if (tgt < 0 || tgt >= T || !tokIsChoice[tgt]) continue;
                int cho = tgt * W;
                float pe = raw[ro + mo.CEcost], ps = raw[ro + mo.CScost];
                float ce = raw[cho + mo.CEcost], cs = raw[cho + mo.CScost];
                int pkw = raw[ro + mo.CKw], ckw = raw[cho + mo.CKw];
                float drop = (pe >= 0f && ce >= 0f ? ce - pe : 0f) + (ps >= 0f && cs >= 0f ? cs - ps : 0f);
                tokPrevOnChoice[tgt, 0] += 1f;
                tokPrevOnChoice[tgt, 1] += Math.Clamp(drop / 2f, -1.5f, 1.5f);
                tokPrevOnChoice[tgt, 2] += drop > 0.5f ? 1f : 0f;
                tokPrevOnChoice[tgt, 3] += Math.Clamp((tokVars[t, 5] - tokVars[tgt, 5]) / 10f, -2f, 2f);
                tokPrevOnChoice[tgt, 4] += Math.Clamp((tokVars[t, 6] - tokVars[tgt, 6]) / 10f, -2f, 2f);
                tokPrevOnChoice[tgt, 5] += Math.Clamp((tokVars[t, 8] - tokVars[tgt, 8]) / 5f, -2f, 2f);
                tokPrevOnChoice[tgt, 6] += ((ckw & ExhaustKeywordBit) != 0 && (pkw & ExhaustKeywordBit) == 0) ? 1f : 0f;
                tokPrevOnChoice[tgt, 7] += ((ckw & EtherealKeywordBit) != 0 && (pkw & EtherealKeywordBit) == 0) ? 1f : 0f;
                tokPrevOnChoice[tgt, 8] += ((ckw & InnateKeywordBit) == 0 && (pkw & InnateKeywordBit) != 0) ? 1f : 0f;
                tokPrevOnChoice[tgt, 9] += ((ckw & RetainKeywordBit) == 0 && (pkw & RetainKeywordBit) != 0) ? 1f : 0f;
                tokPrevOnChoice[tgt, 10] += ((ckw & SlyKeywordBit) == 0 && (pkw & SlyKeywordBit) != 0) ? 1f : 0f;
                tokPrevOnChoice[tgt, 11] += (raw[ro + mo.CEnch] != raw[cho + mo.CEnch] || raw[ro + mo.CId] != raw[cho + mo.CId]) ? 1f : 0f;
            }
        }

        // Deck summary scalars
        float dkN = dk[0], dkDen = MathF.Max(1f, dkN);
        float dkStrikes = dk[1], dkDefends = dk[2], dkBasics = dkStrikes + dkDefends, dkCurses = dk[3];
        float dkBasicFrac = dkBasics / dkDen;
        float dkAtkFrac = dk[4] / dkDen, dkSklFrac = dk[5] / dkDen, dkPwrCnt = dk[6], dkPwrFrac = dkPwrCnt / dkDen;
        float dkBlkCnt = dk[7], dkBlkFrac = dkBlkCnt / dkDen, dkAoeCnt = dk[8], dkDrawCnt = dk[9], dkExhCnt = dk[10];
        float dkC0Frac = dk[11] / dkDen, dkC1Frac = dk[12] / dkDen, dkC2pFrac = dk[13] / dkDen, dkCxFrac = dk[14] / dkDen;
        float dkAvgCost = dk[15] / dkDen, dkUpgFrac = dk[16] / dkDen;
        float dkNonBasicCnt = MathF.Max(0f, dkN - dkBasics - dkCurses);

        float dupNonBasic = 0f, dupPwrCnt = 0f;
        for (int v = 0; v < V; v++)
        {
            if (deckCopiesTot[v] < 1.5f) continue;
            int off = v * 17;
            if (mo.CardMacroTbl[off + 0] < 0.5f && mo.CardMacroTbl[off + 1] < 0.5f && mo.CardMacroTbl[off + 2] < 0.5f)
                dupNonBasic += deckCopiesTot[v];
            if (mo.CardMacroTbl[off + 5] > 0.5f) dupPwrCnt += 1f;
        }

        float m5 = MathF.Min(5f, dkN);
        float p5ZeroBlk = dkN > 0.5f ? HypergeomP0M10(dkN, dkBlkCnt, m5) : 0f;
        float p5ZeroAtk = dkN > 0.5f ? HypergeomP0M10(dkN, dk[4], m5) : 0f;
        float dkBc = MathF.Min(dkN, dkBasics + dkCurses);
        float p5ZeroBc = HypergeomP0M10(dkN, dkBc, m5);
        float p5OneBc = (dkN > 0.5f && dkBc >= 0.5f && m5 >= 0.5f)
            ? m5 * (dkBc / dkDen) * HypergeomP0M10(MathF.Max(0f, dkN - 1f), MathF.Max(0f, dkBc - 1f), MathF.Max(0f, m5 - 1f))
            : 0f;
        float p5Ge2Bc = dkN > 0.5f ? Math.Clamp(1f - p5ZeroBc - p5OneBc, 0f, 1f) : 0f;

        float[] restUpgSummary =
        {
            Math.Clamp(duSum[0] / 15f, 0f, 2f),
            Math.Clamp(duSum[1] / 5f, 0f, 2f),
            Math.Clamp(duSum[2] / 3f, 0f, 2f),
            Math.Clamp(duSum[3] / 3f, 0f, 2f),
            Math.Clamp(duSum[4] / 5f, 0f, 2f),
            Math.Clamp(duSum[5] / 5f, 0f, 2f),
            duMax[0],
            duMax[1],
            duMax[2],
            dkUpgFrac,
        };

        // 6. Second card pass -> CardOutW (56 dims = 26 offer + 12 choice_prev + 8 kd_choice + 10 hand_cmb)
        float cmbLowCostFrac = cmbPileLow / MathF.Max(1f, cmbPileTot);
        float turnsToPonder = round > 0 ? (4f - (round % 4)) % 4f : 3f;
        float ponderNow = (round > 0 && (round % 4) == 0 && kdAlive) ? 1f : 0f;
        float[] cf = new float[56];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            int cSeat = raw[ro + mo.CSeat];
            if (cSeat != sh.ActSeatNum && cSeat >= 0) continue;
            int zone = raw[ro + mo.CZone];
            bool isOffer = zone == ZoneOffer && !inCombat;
            bool isChoice = zone == ZoneChoice;
            bool isHand = zone == ZoneHand && inCombat;
            if (!isOffer && !isChoice && !isHand) continue;

            int cid = Math.Clamp((int)raw[ro + mo.CId], 0, V - 1);
            int upg = raw[ro + mo.CUpg];
            float ecost = raw[ro + mo.CEcost];
            int kw = raw[ro + mo.CKw];
            bool canPlay = (raw[ro + mo.CHflags] & HandFlagCanPlay) != 0;
            int cmOff = cid * 17, udOff = cid * 12;

            Array.Clear(cf, 0, 56);
            bool anyNz = false;

            if (isOffer)
            {
                anyNz = true;
                float ct = deckCopiesTot[cid], cu = deckCopiesUpg[cid];
                float alreadyUpg = upg > 0 ? 1f : 0f;
                float notUpg = 1f - alreadyUpg;
                cf[0] = 1f;
                cf[1] = Math.Clamp(ct / 3f, 0f, 2f);
                cf[2] = ct >= 0.5f ? 1f : 0f;
                cf[3] = ct >= 1.5f ? 1f : 0f;
                cf[4] = Math.Clamp(cu / 3f, 0f, 2f);
                cf[5] = (ct >= 0.5f && mo.CardMacroTbl[cmOff + 5] > 0.5f) ? 1f : 0f;
                cf[6] = (ct >= 0.5f && (mo.CardMacroTbl[cmOff + 9] > 0.5f || mo.CardMacroTbl[cmOff + 10] > 0.5f)) ? 1f : 0f;
                for (int k = 0; k < 12; k++) cf[7 + k] = mo.CardUpgDeltaTbl[udOff + k] * notUpg;
                cf[19] = Math.Clamp(
                    mo.CardMacroTbl[cmOff + 3] * hasMoltenEgg + mo.CardMacroTbl[cmOff + 4] * hasToxicEgg
                    + mo.CardMacroTbl[cmOff + 5] * hasFrozenEgg + hasCrucible, 0f, 1f);
                cf[20] = Math.Clamp(mo.CardMacroTbl[cmOff + 6] * hasFresnel + has5Rings, 0f, 1f);
                cf[21] = alreadyUpg;
                cf[22] = mo.CardMacroTbl[cmOff + 6] * MathF.Max(0f, 0.35f - dkBlkFrac) * 3f;
                cf[23] = mo.CardMacroTbl[cmOff + 5] * (1f - Math.Clamp(dkPwrCnt / 4f, 0f, 1f));
                cf[24] = mo.CardMacroTbl[cmOff + 8] * (1f - Math.Clamp(dkDrawCnt / 4f, 0f, 1f));
                cf[25] = mo.CardMacroTbl[cmOff + 7] * (1f - Math.Clamp(dkAoeCnt / 2f, 0f, 1f));
            }
            if (isChoice && isCardSel && tokPrevOnChoice[t, 0] > 0.5f)
            {
                anyNz = true;
                float inv = 1f / tokPrevOnChoice[t, 0];
                cf[26] = 1f;
                for (int k = 1; k < 12; k++) cf[26 + k] = tokPrevOnChoice[t, k] * inv;
            }
            if (isChoice && inCombat)
            {
                bool isDis = mo.IdCDisint > 0 && cid == mo.IdCDisint;
                bool isMr = mo.IdCMindRot > 0 && cid == mo.IdCMindRot;
                bool isSl = mo.IdCSloth > 0 && cid == mo.IdCSloth;
                bool isWa = mo.IdCWasteAway > 0 && cid == mo.IdCWasteAway;
                if (isDis || isMr || isSl || isWa)
                {
                    anyNz = true;
                    float disVal = tokVars[t, 7] > 0.5f ? tokVars[t, 7] : 6f;
                    float kdEx = Math.Clamp(
                        (isDis ? pwDisint / 12f : 0f) + (isMr ? pwMrot / 2f : 0f)
                        + (isSl ? pwSloth / 3f : 0f) + (isWa ? pwWaste / 2f : 0f), 0f, 2f);
                    cf[38] = isDis ? 1f : 0f;
                    cf[39] = isMr ? 1f : 0f;
                    cf[40] = isSl ? 1f : 0f;
                    cf[41] = isWa ? 1f : 0f;
                    cf[42] = isDis ? Math.Clamp(disVal / (10f + seatBlk + handBlkSum), 0f, 2f) : 0f;
                    cf[43] = isSl ? cmbLowCostFrac : 0f;
                    cf[44] = kdEx;
                    cf[45] = kdAlive ? turnsToPonder * 0.25f : 0f;
                }
            }
            if (isHand)
            {
                bool isWither = mo.IdCWither > 0 && cid == mo.IdCWither;
                float wl = isWither ? (tokVars[t, 5] > 0.5f ? tokVars[t, 5] : 3f) : 0f;
                float we = isWither ? MathF.Max(0f, wl - 3f) : 0f;
                bool isFnpDe = canPlay && ((mo.IdCFnp > 0 && cid == mo.IdCFnp) || (mo.IdCDe > 0 && cid == mo.IdCDe));
                bool isExh = canPlay && !isFnpDe && (mo.CardMacroTbl[cmOff + 14] > 0.5f || (kw & ExhaustKeywordBit) != 0 || (pwCorr && mo.CardMacroTbl[cmOff + 4] > 0.5f));
                bool isRup = canPlay && mo.IdCRupture > 0 && cid == mo.IdCRupture;
                bool isSelfHp = canPlay && !isRup && mo.CardMacroTbl[cmOff + 15] > 0.5f;
                bool isSilDisc = canPlay && mo.CardMacroTbl[cmOff + 16] > 0.5f;
                bool isSly = (kw & SlyKeywordBit) != 0;
                bool isFreePrep = canPlay && mo.IdCPrepared > 0 && cid == mo.IdCPrepared && ecost <= 0.5f;

                cf[46] = isWither ? 1f : 0f;
                cf[47] = Math.Clamp(wl / 15f, 0f, 2f);
                cf[48] = Math.Clamp(we / 15f, 0f, 2f);
                cf[49] = (isFnpDe && hasExhPlay) ? 1f : 0f;
                cf[50] = (isExh && hasFnpDe) ? 1f : 0f;
                cf[51] = (isRup && hasSelfHp) ? 1f : 0f;
                cf[52] = (isSelfHp && hasRupPlay) ? 1f : 0f;
                cf[53] = (isSilDisc && hasSlyHand) ? 1f : 0f;
                cf[54] = (isSly && hasSilDisc) ? 1f : 0f;
                cf[55] = isFreePrep ? 1f : 0f;
                for (int k = 46; k < 56; k++) if (cf[k] != 0f) { anyNz = true; break; }
            }

            if (anyNz)
            {
                LinearNoBiasInto(cf, mo.CardOutW, tmpD, 56, d);
                AddInPlace(H.AsSpan(t * d, d), tmpD, d);
            }
        }

        // 7. Ent.OPTION Features (86 dims: 24 Rest + 14 Shop + 48 Event)
        if (isRest || isShop || isEvent)
        {
            float shRemPrice = 0f, minShPrice = 9999f;
            if (isShop)
            {
                for (int t = 0; t < T; t++)
                {
                    if (types[t] != EntOption) continue;
                    int ro = t * W;
                    if (raw[ro + mo.OptKind] != OptionKindShopEntry) continue;
                    float pr = raw[ro + mo.OptPrice];
                    if (pr < 0f || (raw[ro + mo.OptFlags] & OptionFlagStocked) == 0) continue;
                    if (pr < minShPrice) minShPrice = pr;
                    if (mo.IdShopRem > 0 && (raw[ro + mo.OptKey] - mo.ShopOptOff) == mo.IdShopRem && pr > shRemPrice) shRemPrice = pr;
                }
            }
            float trueRemPrice = shRemPrice > 0.5f ? shRemPrice : prunRemPrice;

            int[] refRidByTok = isEvent ? new int[T] : Array.Empty<int>();
            if (isEvent)
            {
                for (int r = 0; r < N; r++)
                {
                    if (types[r] != EntRef) continue;
                    int own = rel[r * 3 + 0];
                    if (own < 0 || own >= T) continue;
                    int ro = r * W;
                    if (raw[ro + mo.RfCat] != RefCategoryRelic) continue;
                    int rid = Math.Clamp(raw[ro + mo.RfVid] - mo.RefRelicOff, 0, mo.NRelicRows - 1);
                    if (rid > refRidByTok[own]) refRidByTok[own] = rid;
                }
            }

            float[] optF = new float[86];
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntOption) continue;
                int ro = t * W;
                int ok = raw[ro + mo.OptKind];
                int okey = raw[ro + mo.OptKey];
                int ofl = raw[ro + mo.OptFlags];
                float oprice = raw[ro + mo.OptPrice];

                bool doRest = isRest && ok == OptionKindRestOption;
                bool doShop = isShop && ok == OptionKindShopEntry && oprice >= 0f;
                bool doEvent = isEvent && ok == OptionKindEventOption;
                if (!doRest && !doShop && !doEvent) continue;

                Array.Clear(optF, 0, 86);
                if (doRest)
                {
                    int rkid = okey - mo.RestOptOff;
                    bool isSmith = mo.IdRestSmith > 0 && rkid == mo.IdRestSmith;
                    bool isHeal = mo.IdRestHeal > 0 && rkid == mo.IdRestHeal;
                    float rawHeal = tokVars[t, 2] > 0.5f ? tokVars[t, 2] : MathF.Floor(0.30f * seatMaxHp + 15f * hasPillow);
                    float effHeal = MathF.Min(rawHeal, missingHp);
                    float overHeal = MathF.Max(0f, rawHeal - missingHp);
                    float postHealFrac = Math.Clamp((seatHp + rawHeal) / seatMaxHp, 0f, 1f);
                    float postHealPanto = Math.Clamp((seatHp + rawHeal + 25f * hasPanto * isPreBossRest) / seatMaxHp, 0f, 1f);
                    float isF47Dbl = isPreBossRest * isAct3DblBoss;
                    float healRelScore = Math.Clamp(
                        0.25f * hasPanto + 0.25f * hasMeat + 0.20f * hasFeather + 0.20f * hasCmbHeal
                        + 0.20f * hasPillow + 0.20f * hasHumid + 0.15f * hasDream + 0.15f * hasMailbox, 0f, 2f);
                    float giryaWuppyTent = Math.Clamp(0.4f * hasGiryaAvail + 0.4f * (wuppyDamaged ? 1f : 0f) + 0.5f * hasMiniTent, 0f, 1.5f);

                    optF[0] = isSmith ? 1f : 0f;
                    optF[1] = isHeal ? 1f : 0f;
                    optF[2] = (!isSmith && !isHeal) ? 1f : 0f;
                    optF[3] = restUpgSummary[0];
                    optF[4] = restUpgSummary[1];
                    optF[5] = restUpgSummary[2];
                    optF[6] = restUpgSummary[3];
                    optF[7] = Math.Clamp(restUpgSummary[4] + restUpgSummary[5], 0f, 2f);
                    optF[8] = MathF.Max(restUpgSummary[6], restUpgSummary[7]);
                    optF[9] = restUpgSummary[8];
                    optF[10] = restUpgSummary[9];
                    optF[11] = hpFrac;
                    optF[12] = missingHpFrac;
                    optF[13] = Math.Clamp(effHeal / seatMaxHp, 0f, 1f);
                    optF[14] = Math.Clamp(overHeal / seatMaxHp, 0f, 1f);
                    optF[15] = postHealFrac;
                    optF[16] = postHealPanto;
                    optF[17] = isPreBossRest;
                    optF[18] = isF47Dbl;
                    optF[19] = isF47Dbl * (hpFrac < 0.85f ? 1f : 0f);
                    optF[20] = isPreBossRest * (hpFrac < 0.70f ? 1f : 0f);
                    optF[21] = Math.Clamp(gElB4Rest * 0.25f, 0f, 2f);
                    optF[22] = healRelScore;
                    optF[23] = giryaWuppyTent;
                }
                if (doShop)
                {
                    int shSec = okey - mo.ShopOptOff;
                    bool isShRem = mo.IdShopRem > 0 && shSec == mo.IdShopRem;
                    bool isShPot = mo.IdShopPot > 0 && shSec == mo.IdShopPot;
                    bool isStocked = (ofl & OptionFlagStocked) != 0;
                    bool canAff = isStocked && seatGold >= oprice;
                    float remGold = MathF.Max(0f, seatGold - oprice);
                    float affTrueRem = (canAff && remGold >= trueRemPrice) ? 1f : 0f;
                    float aff75 = (canAff && remGold >= 75f) ? 1f : 0f;
                    bool potCanHold = hasEmptyPot && hasSozu < 0.5f;

                    optF[24] = affTrueRem;
                    optF[25] = Math.Clamp((trueRemPrice - 75f) / 75f, -1f, 2f);
                    optF[26] = affTrueRem - aff75;
                    optF[27] = isLastShopRun;
                    optF[28] = (canAff && remGold >= minShPrice) ? 1f : 0f;
                    optF[29] = (isShRem && dkCurses > 0.5f) ? 1f : 0f;
                    optF[30] = isShRem ? dkBasicFrac : 0f;
                    optF[31] = (isShRem && trueRemPrice < 74.5f) ? 1f : 0f;
                    optF[32] = isShRem ? Math.Clamp(dkBasics / 10f, 0f, 2f) : 0f;
                    optF[33] = (isShPot && potCanHold) ? 1f : 0f;
                    optF[34] = (isShPot && !potCanHold) ? 1f : 0f;
                    optF[35] = (isShPot && potCanHold && gRowsToBoss <= 3.5f) ? 1f : 0f;
                    optF[36] = (isShPot && potCanHold) ? isAct3DblBoss : 0f;
                    optF[37] = hasDiscRel;
                }
                if (doEvent)
                {
                    int ekid = Math.Clamp(okey - mo.EventOptOff, 0, mo.NEvOptRows - 1);
                    Array.Copy(mo.EventOptV2Tbl, ekid * 28, optF, 38, 28);
                    int r1 = rel[t * 3 + 1];
                    int directRid = (r1 >= 0 && r1 < T && types[r1] == EntRelic) ? raw[r1 * W + mo.RRid] : 0;
                    int linkedRid = Math.Clamp(directRid > 1 ? directRid : refRidByTok[t], 0, mo.NRelicRows - 1);
                    if (linkedRid > 1)
                    {
                        Array.Copy(mo.RelicTraitTbl, linkedRid * 6, optF, 66, 6);
                    }
                    bool isOrobas = mo.IdEvOrobas > 0 && evId == mo.IdEvOrobas;
                    bool isTooth = isOrobas && mo.IdRelArchaicTooth > 0 && linkedRid == mo.IdRelArchaicTooth;
                    bool isTouch = isOrobas && mo.IdRelTouchOrobas > 0 && linkedRid == mo.IdRelTouchOrobas;
                    bool isRegent = mo.IdCharRegent > 0 && charId == mo.IdCharRegent;
                    bool isIc = mo.IdCharIronclad > 0 && charId == mo.IdCharIronclad;
                    optF[72] = isTooth ? 1f : 0f;
                    optF[73] = isTouch ? 1f : 0f;
                    optF[74] = (isTooth && isRegent) ? 1f : 0f;
                    optF[75] = (isTouch && isRegent) ? 1f : 0f;
                    optF[76] = (isTooth && isIc) ? 1f : 0f;
                    optF[77] = isOrobas ? mo.OrobasPool12Tbl[linkedRid] : 0f;

                    float evHpLoss = tokVars[t, 0];
                    float evGoldCost = tokVars[t, 1] * (optF[38 + 5] > 0.5f ? 1f : 0f);
                    float evHealAmt = tokVars[t, 2];
                    float loseMaxHpFlag = optF[38 + 3] > 0.5f ? 1f : 0f;
                    float evMaxHpDelta = tokVars[t, 3] * (1f - loseMaxHpFlag) - tokVars[t, 4] - tokVars[t, 3] * loseMaxHpFlag;
                    float evHpCostFrac = Math.Clamp(evHpLoss / MathF.Max(1f, seatHp), 0f, 2f);
                    float evPostHpFrac = Math.Clamp((seatHp - evHpLoss) / seatMaxHp, -0.5f, 1f);
                    bool evLethal = (ofl & OptionFlagLethal) != 0 || (evHpLoss > 0.5f && evHpLoss >= seatHp);
                    optF[78] = evHpCostFrac;
                    optF[79] = evPostHpFrac;
                    optF[80] = (evHpLoss > 0.5f && evPostHpFrac < 0.50f && gRowsToBoss <= 4.5f) ? 1f : 0f;
                    optF[81] = evLethal ? 1f : 0f;
                    optF[82] = Math.Clamp(evGoldCost / MathF.Max(1f, seatGold), 0f, 2f);
                    optF[83] = Math.Clamp(MathF.Min(evHealAmt, missingHp) / seatMaxHp, 0f, 1f);
                    optF[84] = Math.Clamp(evMaxHpDelta / seatMaxHp, -0.5f, 0.5f);
                    optF[85] = evHpCostFrac * Math.Clamp(gDistRest, 0f, 5f) * 0.2f;
                }

                LinearNoBiasInto(optF, mo.OptionOutW, tmpD, 86, d);
                AddInPlace(H.AsSpan(t * d, d), tmpD, d);
            }
        }

        // 8. Ent.GLOBAL Features (76 dims)
        float[] gf = new float[76];
        if (isRest)
        {
            Array.Copy(restUpgSummary, 0, gf, 0, 10);
        }
        if (!inCombat)
        {
            gf[10] = Math.Clamp(dkN / 40f, 0f, 2f);
            gf[11] = Math.Clamp(dkStrikes / 5f, 0f, 2f);
            gf[12] = Math.Clamp(dkDefends / 5f, 0f, 2f);
            gf[13] = dkBasicFrac;
            gf[14] = Math.Clamp(dkCurses / 3f, 0f, 2f);
            gf[15] = dkAtkFrac;
            gf[16] = dkSklFrac;
            gf[17] = dkPwrFrac;
            gf[18] = dkBlkFrac;
            gf[19] = Math.Clamp(dkAoeCnt / 4f, 0f, 2f);
            gf[20] = Math.Clamp(dkDrawCnt / 6f, 0f, 2f);
            gf[21] = Math.Clamp(dkExhCnt / 6f, 0f, 2f);
            gf[22] = dkC0Frac;
            gf[23] = dkC1Frac;
            gf[24] = dkC2pFrac;
            gf[25] = dkCxFrac;
            gf[26] = Math.Clamp(dkAvgCost / 3f, 0f, 2f);
            gf[27] = dkUpgFrac;
            gf[28] = Math.Clamp(dupNonBasic / MathF.Max(1f, dkNonBasicCnt), 0f, 1f);
            gf[29] = Math.Clamp(dupPwrCnt / 3f, 0f, 2f);
            gf[30] = p5ZeroBlk;
            gf[31] = p5Ge2Bc;
            gf[32] = p5ZeroAtk;
            gf[33] = Math.Clamp(dkNonBasicCnt / 30f, 0f, 2f);
        }

        gf[34] = Math.Clamp(gMinRests * 0.25f, 0f, 2f);
        gf[35] = Math.Clamp(gMaxRests * 0.25f, 0f, 2f);
        gf[36] = Math.Clamp(gMaxShopsAhead / 3f, 0f, 2f);
        gf[37] = Math.Clamp(gMaxElites * 0.25f, 0f, 2f);
        gf[38] = Math.Clamp(gMinElites * 0.25f, 0f, 2f);
        gf[39] = isPreBossRest;
        gf[40] = isLastShopRun;
        gf[41] = isAct3DblBoss;

        int bm1Off = boss1 * 12, bm2Off = boss2 * 12;
        for (int c = 0; c < 11; c++)
        {
            float v1 = mo.BossMechTbl[bm1Off + c];
            float v2 = hasBoss2 ? mo.BossMechTbl[bm2Off + c] : 0f;
            gf[42 + c] = MathF.Max(v1, v2);
        }
        gf[53] = Math.Clamp(mo.BossMechTbl[bm1Off + 11] + (hasBoss2 ? mo.BossMechTbl[bm2Off + 11] : 0f), 0f, 2f);
        float hasAnyBoss = gf[53] > 0.05f ? 1f : 0f;

        gf[54] = gf[42 + 0] * Math.Clamp(dkAvgCost / 3f, 0f, 2f);
        gf[55] = gf[42 + 0] * dkC0Frac;
        gf[56] = gf[42 + 2] * Math.Clamp(dkAoeCnt / 4f, 0f, 2f);
        gf[57] = gf[42 + 1] * dkPwrFrac;
        gf[58] = gf[42 + 8] * dkBlkFrac;
        gf[59] = isAct3DblBoss * hpFrac;
        gf[60] = isAct3DblBoss * Math.Clamp(nOwnedPots / 3f, 0f, 2f);
        gf[61] = hasAnyBoss * missingHpFrac * (gRowsToBoss <= 3.5f ? 1f : 0f);

        if (inCombat)
        {
            float witherUnblk = MathF.Max(0f, witherLiveSum - seatBlk);
            gf[62] = kdAlive ? 1f : 0f;
            gf[63] = kdAlive ? turnsToPonder * 0.25f : 0f;
            gf[64] = ponderNow;
            gf[65] = Math.Clamp(pwDisint / 15f, 0f, 2f);
            gf[66] = (pwMrot > 0.5f || pwSloth > 0.5f || pwWaste > 0.5f) ? 1f : 0f;
            gf[67] = Math.Clamp(witherLiveSum / 30f, 0f, 2f);
            gf[68] = Math.Clamp(witherExtraSum / 30f, 0f, 2f);
            gf[69] = Math.Clamp(witherUnblk / 30f, 0f, 2f);
            gf[70] = (hasFnpDe && hasExhPlay) ? 1f : 0f;
            gf[71] = (hasRupPlay && hasSelfHp) ? 1f : 0f;
            gf[72] = Math.Clamp((pwFnp * nExhPlay) / 20f, 0f, 2f);
            gf[73] = (hasSilDisc && hasSlyHand) ? 1f : 0f;
            gf[74] = hasFreePrep ? 1f : 0f;
            gf[75] = Math.Clamp(nSlyHand / 4f, 0f, 2f);
        }

        LinearNoBiasInto(gf, mo.GlobalInW, tmpD, 76, d);
        AddInPlace(mechGlobalPre, tmpD, d);
        LinearNoBiasInto(gf, mo.GlobalPostW, tmpD, 76, d);
        AddInPlace(mechGlobalPost, tmpD, d);
    }
}
