using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class PileForecastV1Data
{
    public int NCardRows, NRelicRows, NPowerRows;
    public int IdVarDmg, IdVarBlk, IdVarPsn;
    public int GKind, GInCombat, SMaxEnergy, STurnNum;
    public int CZone, CSeat, CCnt, CId, CUpg, CEcost, CCflags, CStar, CKw;
    public int RId, PwPid, PwAmt, VVid, VShown, VFlags, VTgt;

    public required float[] CardTable;     // [NCardRows * 14]
    public required float[] RelicTable;    // [NRelicRows * 15]
    public required float[] PwAmtTable;    // [NPowerRows * 17]
    public required float[] PwHasTable;    // [NPowerRows * 17]
    public required float[] SeatInW, GlobalInW, GlobalPostW; // [d * 64]
}

internal sealed class CombatTacticalV2Data
{
    public bool Bugfix1204, HasTurn, HasFoe;
    public int NCardRows, NPotionRows, NRelicRows, NPowerRows;
    public int IdRoomBoss, IdRelicActive;
    public int IdCHeavenlyDrill, IdCTurbo, IdCHelixDrill, IdCRegret;
    public int IdVarDmg, IdVarBlk, IdVarCards, IdVarCalcCards, IdVarHpLoss;
    public int IdRChemX, IdRKunai, IdRShuriken, IdRFan, IdRLetterOpener, IdRNunchaku;
    public int IdRUnceasingTop, IdRPenNib, IdRVelvetChoker, IdRVambrace, IdRPaelsLegion;
    public int IdRDelicateFrond, IdRPetrifiedToad, IdRWhiteBeast, IdRTinyMailbox, IdRBeltBuckle, IdRReptileTrinket;
    public int IdPAttackPot;
    public int IdPwAfterimage, IdPwThousandCuts, IdPwPanache, IdPwSerpentForm;
    public int IdPwFeelNoPain, IdPwDarkEmbrace, IdPwVigor, IdPwSloth, IdPwEchoForm;
    public int IdPwBurst, IdPwDuplication, IdPwOneTwoPunch, IdPwWithering, IdPwEnrage;
    public int IdPwThorns, IdPwVitalSpark, IdPwPersonalHive, IdPwSlippery, IdPwExplosive;
    public int IdPwAsleep, IdPwSlumber, IdPwWeak, IdPwVuln, IdPwArtifact, IdPwIntangible;
    public int IdPwHardenedShell, IdPwLagavulinDom, IdPwYouAreMine;
    public int GInCombat, GRoomType, GActIndex, GBossesWon, GSecondBoss, SEnergySpent;
    public int CId, CUpg, CEcost, CCflags, CKw, CHflags, CCnt;
    public int RId, RStatus, RCnt, PtId, CrPoisonNext, PwPid, PwAmt;
    public int VVid, VShown, VFlags, VTgt, TIncoming, THpLossMin, TFlags, FToKill, FIncoming, FFlags;

    public required float[] CardTable;     // [NCardRows * 26]
    public required float[] PotionTable;   // [NPotionRows * 11]
    public required float[] CardInW, PotionInW, CreatureInW, GlobalInW, GlobalPostW;
}

public sealed partial class SpireNetModel
{
    private const int KindCombat = 2;
    private const int ZoneExhaust = 4;
    private const int CostFlagCostsX = 1;
    private const int CostFlagStarX = 4;
    private const int TurnFlagLethalUnavoidable = 2;
    private const int FoeFlagGuarded = 2;
    private const int FoeFlagUnhittable = 16;
    private const int ExhaustKeywordBit = 1 << 0;
    private const int UnplayableKeywordBit = 1 << 3;
    private const int RetainKeywordBit = 1 << 4;

    private static PileForecastV1Data LoadPileForecastV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;
        return new PileForecastV1Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            NRelicRows = Gi(j, "n_relic_rows"),
            NPowerRows = Gi(j, "n_power_rows"),
            IdVarDmg = Gi(j, "id_var_dmg"),
            IdVarBlk = Gi(j, "id_var_blk"),
            IdVarPsn = Gi(j, "id_var_psn"),
            GKind = Gi(j, "g_kind"),
            GInCombat = Gi(j, "g_in_combat"),
            SMaxEnergy = Gi(j, "s_max_energy"),
            STurnNum = Gi(j, "s_turn_num"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CCnt = Gi(j, "c_cnt"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CStar = Gi(j, "c_star"),
            CKw = Gi(j, "c_kw"),
            RId = Gi(j, "r_id"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            CardTable = decF32["pf1.card_table"],
            RelicTable = decF32["pf1.relic_table"],
            PwAmtTable = decF32["pf1.pw_amt_table"],
            PwHasTable = decF32["pf1.pw_has_table"],
            SeatInW = T("pile_forecast_v1.seat_in.weight"),
            GlobalInW = T("pile_forecast_v1.global_in.weight"),
            GlobalPostW = T("pile_forecast_v1.global_post.weight"),
        };
    }

    private static CombatTacticalV2Data LoadCombatTacticalV2(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.GetBoolean();
        float[] T(string k) => tensors[k].Data;
        return new CombatTacticalV2Data
        {
            Bugfix1204 = Gb(j, "bugfix_1204"),
            HasTurn = Gb(j, "has_turn"),
            HasFoe = Gb(j, "has_foe"),
            NCardRows = Gi(j, "n_card_rows"),
            NPotionRows = Gi(j, "n_potion_rows"),
            NRelicRows = Gi(j, "n_relic_rows"),
            NPowerRows = Gi(j, "n_power_rows"),
            IdRoomBoss = Gi(j, "id_room_boss"),
            IdRelicActive = Gi(j, "id_relic_active"),
            IdCHeavenlyDrill = Gi(j, "id_c_heavenly_drill"),
            IdCTurbo = Gi(j, "id_c_turbo"),
            IdCHelixDrill = Gi(j, "id_c_helix_drill"),
            IdCRegret = Gi(j, "id_c_regret"),
            IdVarDmg = Gi(j, "id_var_dmg"),
            IdVarBlk = Gi(j, "id_var_blk"),
            IdVarCards = Gi(j, "id_var_cards"),
            IdVarCalcCards = Gi(j, "id_var_calc_cards"),
            IdVarHpLoss = Gi(j, "id_var_hploss"),
            IdRChemX = Gi(j, "id_r_chem_x"),
            IdRKunai = Gi(j, "id_r_kunai"),
            IdRShuriken = Gi(j, "id_r_shuriken"),
            IdRFan = Gi(j, "id_r_fan"),
            IdRLetterOpener = Gi(j, "id_r_letter_opener"),
            IdRNunchaku = Gi(j, "id_r_nunchaku"),
            IdRUnceasingTop = Gi(j, "id_r_unceasing_top"),
            IdRPenNib = Gi(j, "id_r_pen_nib"),
            IdRVelvetChoker = Gi(j, "id_r_velvet_choker"),
            IdRVambrace = Gi(j, "id_r_vambrace"),
            IdRPaelsLegion = Gi(j, "id_r_paels_legion"),
            IdRDelicateFrond = Gi(j, "id_r_delicate_frond"),
            IdRPetrifiedToad = Gi(j, "id_r_petrified_toad"),
            IdRWhiteBeast = Gi(j, "id_r_white_beast_statue"),
            IdRTinyMailbox = Gi(j, "id_r_tiny_mailbox"),
            IdRBeltBuckle = Gi(j, "id_r_belt_buckle"),
            IdRReptileTrinket = Gi(j, "id_r_reptile_trinket"),
            IdPAttackPot = Gi(j, "id_p_attack_pot"),
            IdPwAfterimage = Gi(j, "id_pw_afterimage"),
            IdPwThousandCuts = Gi(j, "id_pw_thousand_cuts"),
            IdPwPanache = Gi(j, "id_pw_panache"),
            IdPwSerpentForm = Gi(j, "id_pw_serpent_form"),
            IdPwFeelNoPain = Gi(j, "id_pw_feel_no_pain"),
            IdPwDarkEmbrace = Gi(j, "id_pw_dark_embrace"),
            IdPwVigor = Gi(j, "id_pw_vigor"),
            IdPwSloth = Gi(j, "id_pw_sloth"),
            IdPwEchoForm = Gi(j, "id_pw_echo_form"),
            IdPwBurst = Gi(j, "id_pw_burst"),
            IdPwDuplication = Gi(j, "id_pw_duplication"),
            IdPwOneTwoPunch = Gi(j, "id_pw_one_two_punch"),
            IdPwWithering = Gi(j, "id_pw_withering"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdPwThorns = Gi(j, "id_pw_thorns"),
            IdPwVitalSpark = Gi(j, "id_pw_vital_spark"),
            IdPwPersonalHive = Gi(j, "id_pw_personal_hive"),
            IdPwSlippery = Gi(j, "id_pw_slippery"),
            IdPwExplosive = Gi(j, "id_pw_explosive"),
            IdPwAsleep = Gi(j, "id_pw_asleep"),
            IdPwSlumber = Gi(j, "id_pw_slumber"),
            IdPwWeak = Gi(j, "id_pw_weak"),
            IdPwVuln = Gi(j, "id_pw_vuln"),
            IdPwArtifact = Gi(j, "id_pw_artifact"),
            IdPwIntangible = Gi(j, "id_pw_intangible"),
            IdPwHardenedShell = Gi(j, "id_pw_hardened_shell"),
            IdPwLagavulinDom = Gi(j, "id_pw_lagavulin_dom"),
            IdPwYouAreMine = Gi(j, "id_pw_you_are_mine"),
            GInCombat = Gi(j, "g_in_combat"),
            GRoomType = Gi(j, "g_room_type"),
            GActIndex = Gi(j, "g_act_index"),
            GBossesWon = Gi(j, "g_bosses_won"),
            GSecondBoss = Gi(j, "g_second_boss"),
            SEnergySpent = Gi(j, "s_energy_spent"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CKw = Gi(j, "c_kw"),
            CHflags = Gi(j, "c_hflags"),
            CCnt = Gi(j, "c_cnt"),
            RId = Gi(j, "r_id"),
            RStatus = Gi(j, "r_status"),
            RCnt = Gi(j, "r_cnt"),
            PtId = Gi(j, "pt_id"),
            CrPoisonNext = Gi(j, "cr_poison_next"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            TIncoming = Gi(j, "t_incoming"),
            THpLossMin = Gi(j, "t_hp_loss_min"),
            TFlags = Gi(j, "t_flags"),
            FToKill = Gi(j, "f_to_kill"),
            FIncoming = Gi(j, "f_incoming"),
            FFlags = Gi(j, "f_flags"),
            CardTable = decF32["ct2.card_table"],
            PotionTable = decF32["ct2.potion_table"],
            CardInW = T("combat_tactical_v2.card_in.weight"),
            PotionInW = T("combat_tactical_v2.potion_in.weight"),
            CreatureInW = T("combat_tactical_v2.creature_in.weight"),
            GlobalInW = T("combat_tactical_v2.global_in.weight"),
            GlobalPostW = T("combat_tactical_v2.global_post.weight"),
        };
    }

    private static float HypergeomP0M10(float nTotal, float kMatch, float mDraws)
    {
        float n = MathF.Max(0f, nTotal);
        float k = MathF.Min(n, MathF.Max(0f, kMatch));
        float m = MathF.Min(n, MathF.Max(0f, mDraws));
        float nMinusK = MathF.Max(0f, n - k);
        if (m <= 0.5f || k <= 0.5f) return 1f;
        if (nMinusK < m - 0.5f) return 0f;
        float prod = 1f;
        for (int j = 0; j < 10; j++)
        {
            if (j < m - 0.5f)
            {
                float num = MathF.Max(0f, nMinusK - j);
                float den = MathF.Max(1f, n - j);
                prod *= num / den;
            }
        }
        return Math.Clamp(prod, 0f, 1f);
    }

    // ------------------------------------------------------------------ PileForecastV1 (64 dims)
    private void ApplyPileForecastV1(
        SpireNetSample sample,
        MechSharedState sh,
        float[] H,
        float[] mechGlobalPre,
        float[] mechGlobalPost,
        float[] tmpD)
    {
        PileForecastV1Data pf = _pileForecastV1!;
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0 || types[0] != EntGlobal || raw[pf.GKind] != KindCombat || raw[pf.GInCombat] <= 0) return;

        float seatMaxEn = 0f, seatTurn = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntSeat && (raw[t * W + ms.SActs] & 1) != 0 && raw[t * W + ms.SSeat] == sh.ActSeatNum)
            {
                seatMaxEn += MathF.Max(0f, raw[t * W + pf.SMaxEnergy]);
                seatTurn += MathF.Max(0f, raw[t * W + pf.STurnNum]);
            }
        }
        float seatBlk = MathF.Max(0f, sh.Seat[SBlock]);
        float seatEn = MathF.Max(0f, sh.Seat[SEnergy]);
        float seatCardsP = MathF.Max(0f, sh.Seat[SCardsP]);
        float seatAtkP = MathF.Max(0f, sh.Seat[SAtkP]);
        float seatHandHdr = MathF.Max(0f, sh.Seat[SHand]);

        // Owned relics (15 cols)
        float[] relB = new float[15];
        for (int t = 0; t < T; t++)
        {
            if (!sh.IsRelOwn[t]) continue;
            int rid = Math.Clamp((int)raw[t * W + pf.RId], 0, pf.NRelicRows - 1);
            int rOff = rid * 15;
            for (int c = 0; c < 15; c++) relB[c] += pf.RelicTable[rOff + c];
        }
        bool hasSnecko = relB[0] > 0.5f, hasFiddle = relB[1] > 0.5f, hasPaelsBlood = relB[2] > 0.5f;
        bool hasRingDrake = relB[3] > 0.5f, hasPocketwatch = relB[4] > 0.5f, hasIceCream = relB[5] > 0.5f;
        bool hasArtOfWar = relB[6] > 0.5f, hasPaelsTears = relB[7] > 0.5f, hasSturdyClamp = relB[8] > 0.5f;
        bool hasDiamondDiadem = relB[9] > 0.5f, hasRunicPyramid = relB[10] > 0.5f, hasRingingTri = relB[11] > 0.5f;
        bool hasAbacus = relB[12] > 0.5f, hasWhittling = relB[13] > 0.5f, hasBiiigHug = relB[14] > 0.5f;

        // Acting-player powers (17 cols)
        float[] pwB = new float[17];
        for (int r = 0; r < N; r++)
        {
            if (!sh.PwOnP[r]) continue;
            int pid = Math.Clamp((int)raw[r * W + pf.PwPid], 0, pf.NPowerRows - 1);
            float amt = MathF.Max(0f, raw[r * W + pf.PwAmt]);
            int pOff = pid * 17;
            for (int c = 0; c < 17; c++)
            {
                pwB[c] += pf.PwAmtTable[pOff + c] * amt + pf.PwHasTable[pOff + c];
            }
        }

        float drawMod = pwB[0] + pwB[1] + pwB[2] + (pwB[3] > 0.5f ? 1f : 0f)
            + pwB[4] + pwB[5] + pwB[6] - pwB[7]
            + (hasSnecko ? 2f : 0f) + (hasFiddle ? 2f : 0f) + (hasPaelsBlood ? 1f : 0f)
            + (hasRingDrake && seatTurn < 2.5f ? 2f : 0f)
            + (hasPocketwatch && seatCardsP <= 3.5f ? 3f : 0f);
        float kNext = Math.Clamp(MathF.Round(5f + drawMod), 0f, 10f);

        float extraEnNext = pwB[8] + (pwB[9] > 0.5f ? 1f : 0f)
            + (hasIceCream ? seatEn : 0f)
            + (hasArtOfWar && seatAtkP < 0.5f ? 1f : 0f)
            + (hasPaelsTears && seatEn > 0.5f ? 2f : 0f);
        float nextEn = MathF.Max(0f, seatMaxEn + extraEnNext);

        bool keepFullBlk = pwB[10] > 0.5f || pwB[11] > 0.5f || (hasDiamondDiadem && seatTurn >= 0.5f && seatTurn <= 1.5f);
        bool blkKeptFlag = keepFullBlk || hasSturdyClamp;
        float blkKeptAmt = keepFullBlk ? seatBlk : (hasSturdyClamp ? MathF.Min(seatBlk, 10f) : 0f);
        float blkNextGain = pwB[12] + pwB[13];

        bool hasWellLaid = pwB[15] > 0.5f;
        bool handRetainFull = hasRunicPyramid || pwB[14] > 0.5f || hasWellLaid || (hasRingingTri && seatTurn >= 0.5f && seatTurn <= 1.5f);
        bool hasStratagem = pwB[16] > 0.5f;

        // VAR live shown Damage/Block/Poison on card tokens [T, 3]
        float[] varBlk = new float[T], varDmg = new float[T], varPsn = new float[T];
        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntVar) continue;
            int ro = r * W;
            if ((raw[ro + pf.VFlags] & VarFlagEnchantment) != 0 || raw[ro + pf.VTgt] >= 0) continue;
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int vid = raw[ro + pf.VVid];
            float shv = MathF.Max(0f, raw[ro + pf.VShown]);
            if (vid > 0 && vid == pf.IdVarBlk && shv > varBlk[own]) varBlk[own] = shv;
            if (vid > 0 && vid == pf.IdVarDmg && shv > varDmg[own]) varDmg[own] = shv;
            if (vid > 0 && vid == pf.IdVarPsn && shv > varPsn[own]) varPsn[own] = shv;
        }

        // Order-free multiset pile aggregation
        float[] drawB = new float[12], discB = new float[12];
        float handTot = 0f, handRetKw = 0f, exhTot = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            if (raw[ro + pf.CSeat] != sh.ActSeatNum) continue;
            int zone = raw[ro + pf.CZone];
            if (zone != ZoneDraw && zone != ZoneDiscard && zone != ZoneHand && zone != ZoneExhaust) continue;

            float cnt = MathF.Max(1f, raw[ro + pf.CCnt]);
            int cid = Math.Clamp((int)raw[ro + pf.CId], 0, pf.NCardRows - 1);
            int csOff = cid * 14;
            bool isUpg = raw[ro + pf.CUpg] > 0;
            int ecost = raw[ro + pf.CEcost];
            int cflags = raw[ro + pf.CCflags];
            int star = raw[ro + pf.CStar];
            int kw = raw[ro + pf.CKw];

            float blkVal = varBlk[t] > 0f ? varBlk[t] : pf.CardTable[csOff + (isUpg ? 9 : 8)];
            float dmgVal = varDmg[t] > 0f ? varDmg[t] : pf.CardTable[csOff + (isUpg ? 11 : 10)];
            float psnVal = varPsn[t] > 0f ? varPsn[t] : pf.CardTable[csOff + (isUpg ? 13 : 12)];

            bool isX = ((cflags & (CostFlagCostsX | CostFlagStarX)) != 0) || pf.CardTable[csOff + 5] > 0.5f;
            bool isDead = pf.CardTable[csOff + 2] > 0.5f || pf.CardTable[csOff + 3] > 0.5f
                || (kw & UnplayableKeywordBit) != 0 || (!isX && ecost < 0 && star < 0);
            bool catBlk = !isDead && (pf.CardTable[csOff + 4] > 0.5f || blkVal > 0f);
            bool catAtk = !isDead && pf.CardTable[csOff + 0] > 0.5f;
            bool catPow = !isDead && pf.CardTable[csOff + 1] > 0.5f;
            bool catCost0 = !isDead && !isX && ecost == 0;
            bool catCost2 = !isDead && !isX && ecost >= 2;
            bool catCantrip = !isDead && pf.CardTable[csOff + 6] > 0.5f;
            bool catRetain = (kw & RetainKeywordBit) != 0 || pf.CardTable[csOff + 7] > 0.5f;

            if (zone == ZoneDraw || zone == ZoneDiscard)
            {
                float[] dstP = zone == ZoneDraw ? drawB : discB;
                dstP[0] += cnt;
                if (catBlk) dstP[1] += cnt;
                if (catAtk) dstP[2] += cnt;
                if (catPow) dstP[3] += cnt;
                if (isDead) dstP[4] += cnt;
                if (catCost0) dstP[5] += cnt;
                if (catCost2) dstP[6] += cnt;
                if (catCantrip) dstP[7] += cnt;
                if (catRetain) dstP[8] += cnt;
                if (!isDead)
                {
                    dstP[9] += blkVal * cnt;
                    dstP[10] += dmgVal * cnt;
                    dstP[11] += psnVal * cnt;
                }
            }
            else if (zone == ZoneHand)
            {
                handTot += cnt;
                if (catRetain) handRetKw += cnt;
            }
            else
            {
                exhTot += cnt;
            }
        }

        float nDraw = drawB[0], nDisc = discB[0];
        float nHand = MathF.Max(handTot, seatHandHdr);
        bool reshuffleImm = nDraw < kNext - 0.5f;
        float mDraw = MathF.Min(kNext, nDraw);
        float mDisc = MathF.Min(MathF.Max(0f, kNext - mDraw), nDisc);
        float cycleTurns = Math.Clamp(nDraw / MathF.Max(1f, kNext), 0f, 10f);
        float drawInv = nDraw > 0.5f ? 1f / MathF.Max(1f, nDraw) : 0f;
        float discInv = nDisc > 0.5f ? 1f / MathF.Max(1f, nDisc) : 0f;

        float[] feat = new float[64];
        feat[0] = Math.Clamp(nDraw / 10f, 0f, 5f);
        feat[1] = Math.Clamp(nDisc / 10f, 0f, 5f);
        feat[2] = Math.Clamp(nHand / 10f, 0f, 2f);
        feat[3] = Math.Clamp(exhTot / 10f, 0f, 5f);
        feat[4] = reshuffleImm ? 1f : 0f;
        feat[5] = Math.Clamp(mDraw / 10f, 0f, 1f);
        feat[6] = Math.Clamp(mDisc / 10f, 0f, 1f);
        feat[7] = Math.Clamp(cycleTurns / 5f, 0f, 2f);
        for (int c = 0; c < 8; c++)
        {
            feat[8 + c] = Math.Clamp(drawB[1 + c] / 10f, 0f, 5f);
            feat[16 + c] = Math.Clamp(drawB[1 + c] * drawInv, 0f, 1f);
            feat[24 + c] = Math.Clamp(discB[1 + c] / 10f, 0f, 5f);
            feat[32 + c] = Math.Clamp(discB[1 + c] * discInv, 0f, 1f);
        }

        int[] pge1Cols = { 1, 2, 4, 7, 3 };
        for (int i = 0; i < 5; i++)
        {
            int col = pge1Cols[i];
            float p01 = HypergeomP0M10(nDraw, drawB[col], mDraw);
            float p02 = HypergeomP0M10(nDisc, discB[col], mDisc);
            feat[40 + i] = Math.Clamp(1f - p01 * p02, 0f, 1f);
        }

        float fDraw = mDraw * drawInv, fDisc = mDisc * discInv;
        int[] expCardCols = { 1, 2, 4, 5, 6 };
        for (int i = 0; i < 5; i++)
        {
            int col = expCardCols[i];
            float ev = fDraw * drawB[col] + fDisc * discB[col];
            feat[45 + i] = Math.Clamp(ev / 5f, 0f, 2f);
        }
        for (int i = 0; i < 3; i++)
        {
            int col = 9 + i;
            float ev = fDraw * drawB[col] + fDisc * discB[col];
            feat[50 + i] = Symlog(ev);
        }

        float retHandCnt = handRetainFull ? nHand : MathF.Min(nHand, handRetKw);
        float shufSyn = (reshuffleImm && (hasAbacus || hasWhittling || hasStratagem) ? 1f : 0f)
            - (reshuffleImm && hasBiiigHug ? 1f : 0f);

        feat[53] = Math.Clamp(kNext / 10f, 0f, 1f);
        feat[54] = Math.Clamp(drawMod / 5f, -1f, 1f);
        feat[55] = Math.Clamp(nextEn / 5f, 0f, 3f);
        feat[56] = Math.Clamp(extraEnNext / 5f, -1f, 2f);
        feat[57] = blkKeptFlag ? 1f : 0f;
        feat[58] = Symlog(blkKeptAmt);
        feat[59] = Symlog(blkNextGain);
        feat[60] = Math.Clamp(retHandCnt / 10f, 0f, 1f);
        feat[61] = handRetainFull ? 1f : 0f;
        feat[62] = hasWellLaid ? 1f : 0f;
        feat[63] = shufSyn;

        LinearNoBiasInto(feat, pf.SeatInW, tmpD, 64, d);
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntSeat && (raw[t * W + ms.SActs] & 1) != 0 && raw[t * W + ms.SSeat] == sh.ActSeatNum)
            {
                AddInPlace(H.AsSpan(t * d, d), tmpD, d);
            }
        }
        LinearNoBiasInto(feat, pf.GlobalInW, tmpD, 64, d);
        AddInPlace(mechGlobalPre, tmpD, d);
        LinearNoBiasInto(feat, pf.GlobalPostW, tmpD, 64, d);
        AddInPlace(mechGlobalPost, tmpD, d);
    }

    // ------------------------------------------------------------------ CombatTacticalV2
    private void ApplyCombatTacticalV2(
        SpireNetSample sample,
        MechSharedState sh,
        float[] H,
        float[] mechGlobalPre,
        float[] mechGlobalPost,
        float[] tmpD)
    {
        CombatTacticalV2Data ct = _combatTacticalV2!;
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0 || types[0] != EntGlobal || raw[ct.GInCombat] <= 0) return;

        bool isBossCombat = ct.IdRoomBoss > 0 && raw[ct.GRoomType] == ct.IdRoomBoss;
        bool isAct2 = raw[ct.GActIndex] == 2;
        float bossesWon = MathF.Max(0f, raw[ct.GBossesWon]);
        bool hasSecondBoss = raw[ct.GSecondBoss] > 0;
        bool isAct3Boss1 = isBossCombat && isAct2 && hasSecondBoss && bossesWon <= 2.5f;
        bool isFinalBoss = isBossCombat && (bossesWon >= 2.5f || (isAct2 && !hasSecondBoss));

        float energySpent = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntSeat && (raw[t * W + ms.SActs] & 1) != 0 && raw[t * W + ms.SSeat] == sh.ActSeatNum)
            {
                energySpent += MathF.Max(0f, raw[t * W + ct.SEnergySpent]);
            }
        }

        float seatHp = MathF.Max(0f, sh.Seat[SHp]);
        float seatMaxHp = MathF.Max(1f, sh.Seat[SMaxHp]);
        float seatHpFrac = Math.Clamp(seatHp / seatMaxHp, 0f, 1f);
        float seatBlk = MathF.Max(0f, sh.Seat[SBlock]);
        float seatEn = MathF.Max(0f, sh.Seat[SEnergy]);
        float seatStars = MathF.Max(0f, sh.Seat[SStars]);
        float seatHand = MathF.Max(0f, sh.Seat[SHand]);
        float seatCardsP = MathF.Max(0f, sh.Seat[SCardsP]);

        // TURN & FOE calc summaries
        float turnIncoming = 0f, turnHpLossMin = 0f;
        bool turnLethalMin = false;
        if (ct.HasTurn)
        {
            for (int r = 0; r < N; r++)
            {
                if (types[r] != EntTurn) continue;
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T) continue;
                int ro = r * W;
                turnIncoming += MathF.Max(0f, raw[ro + ct.TIncoming]);
                turnHpLossMin += MathF.Max(0f, raw[ro + ct.THpLossMin]);
                if ((raw[ro + ct.TFlags] & TurnFlagLethalUnavoidable) != 0) turnLethalMin = true;
            }
        }

        float minAtkToKill = 1e9f;
        float[] crIncTok = new float[T];
        if (ct.HasFoe)
        {
            for (int r = 0; r < N; r++)
            {
                if (types[r] != EntFoe) continue;
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T) continue;
                int ro = r * W;
                float fInc = MathF.Max(0f, raw[ro + ct.FIncoming]);
                crIncTok[own] += fInc;
                float fTk = raw[ro + ct.FToKill];
                int fFl = raw[ro + ct.FFlags];
                if (fInc > 0f && (fFl & (FoeFlagGuarded | FoeFlagUnhittable)) == 0 && fTk > 0f && fTk < minAtkToKill)
                {
                    minAtkToKill = fTk;
                }
            }
        }

        // Owned relics
        bool ownsChemX = false, hasAtkTrigRel = false, hasSklTrigRel = false, hasTopRel = false;
        bool penNibArmed = false, ownsChoker = false, blkDoublerArmed = false;
        bool potFreeRefill = false, ownsBeltBuckle = false, ownsReptileTrinket = false;
        for (int t = 0; t < T; t++)
        {
            if (!sh.IsRelOwn[t]) continue;
            int ro = t * W;
            int rid = raw[ro + ct.RId];
            if (rid <= 0) continue;
            bool isActive = ct.IdRelicActive > 0 && raw[ro + ct.RStatus] == ct.IdRelicActive;
            int rcnt = raw[ro + ct.RCnt];
            if (rid == ct.IdRChemX) ownsChemX = true;
            if (rid == ct.IdRKunai || rid == ct.IdRShuriken || rid == ct.IdRFan || rid == ct.IdRNunchaku) hasAtkTrigRel = true;
            if (rid == ct.IdRLetterOpener) hasSklTrigRel = true;
            if (rid == ct.IdRUnceasingTop) hasTopRel = true;
            if (rid == ct.IdRPenNib && rcnt == 9) penNibArmed = true;
            if (rid == ct.IdRVelvetChoker) ownsChoker = true;
            if ((rid == ct.IdRVambrace || rid == ct.IdRPaelsLegion) && isActive) blkDoublerArmed = true;
            if (rid == ct.IdRDelicateFrond || rid == ct.IdRPetrifiedToad
                || (ct.Bugfix1204 && (rid == ct.IdRWhiteBeast || rid == ct.IdRTinyMailbox))) potFreeRefill = true;
            if (rid == ct.IdRBeltBuckle) ownsBeltBuckle = true;
            if (rid == ct.IdRReptileTrinket) ownsReptileTrinket = true;
        }

        // Powers: player triggers/doublers + per-creature enemy powers
        bool hasAnyTrigPw = false, hasExhTrigPw = false, hasVigor = false, hasSloth = false, dreadT1Cliff = false;
        float echoAmt = 0f, burstAmt = 0f, dupAmt = 0f, otpAmt = 0f;
        float wpMin = 999f;
        float[,] crPw = new float[T, 12]; // slip, expl, enrage, asleep, weak, art, vuln, intang, hshell, thorns, vspark, phive

        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntPower) continue;
            bool onP = sh.PwOnP[r];
            bool onE = sh.PwOnE[r];
            if (!onP && !onE) continue;
            int ro = r * W;
            int pid = raw[ro + ct.PwPid];
            if (pid <= 0) continue;
            float amt = raw[ro + ct.PwAmt];
            float amtPos = MathF.Max(0f, amt);

            if (pid == ct.IdPwLagavulinDom || pid == ct.IdPwYouAreMine) dreadT1Cliff = true;
            if (onP)
            {
                if (pid == ct.IdPwAfterimage || pid == ct.IdPwThousandCuts || pid == ct.IdPwPanache || pid == ct.IdPwSerpentForm) hasAnyTrigPw = true;
                if (pid == ct.IdPwFeelNoPain || pid == ct.IdPwDarkEmbrace) hasExhTrigPw = true;
                if (pid == ct.IdPwVigor && amtPos > 0.5f) hasVigor = true;
                if (pid == ct.IdPwSloth) hasSloth = true;
                if (pid == ct.IdPwEchoForm) echoAmt += amtPos;
                if (pid == ct.IdPwBurst) burstAmt += amtPos;
                if (pid == ct.IdPwDuplication) dupAmt += amtPos;
                if (pid == ct.IdPwOneTwoPunch) otpAmt += amtPos;
            }
            if (onE)
            {
                if (pid == ct.IdPwWithering && amt > 0f && amt < wpMin) wpMin = amt;
                int own = rel[r * 3 + 0];
                if (own >= 0 && own < T)
                {
                    if (pid == ct.IdPwSlippery) crPw[own, 0] += amtPos;
                    if (pid == ct.IdPwExplosive) crPw[own, 1] += amtPos;
                    if (pid == ct.IdPwEnrage) crPw[own, 2] += amtPos;
                    if (pid == ct.IdPwAsleep || pid == ct.IdPwSlumber) crPw[own, 3] += MathF.Max(1f, amtPos);
                    if (pid == ct.IdPwWeak) crPw[own, 4] += amtPos;
                    if (pid == ct.IdPwArtifact) crPw[own, 5] += amtPos;
                    if (pid == ct.IdPwVuln) crPw[own, 6] += amtPos;
                    if (pid == ct.IdPwIntangible) crPw[own, 7] += amtPos;
                    if (pid == ct.IdPwHardenedShell) crPw[own, 8] += amtPos;
                    if (pid == ct.IdPwThorns) crPw[own, 9] += amtPos;
                    if (pid == ct.IdPwVitalSpark) crPw[own, 10] += amtPos;
                    if (pid == ct.IdPwPersonalHive) crPw[own, 11] += amtPos;
                }
            }
        }
        bool echoArmed = echoAmt > seatCardsP;
        bool burstArmed = burstAmt > 0.5f;
        bool dupArmed = dupAmt > 0.5f;
        bool otpArmed = otpAmt > 0.5f;
        bool hasWp = wpMin < 900f;
        float aeonglassWpLeftNorm = hasWp ? Math.Clamp(wpMin / 6f, 0f, 2f) : 1f;
        bool aeonglassWpIsOne = hasWp && wpMin <= 1.5f;

        // Enemy creature features [M, 10] + frame aggregates
        int nFoes = 0, nPoisonLethal = 0, nArtFoes = 0, nIntangFoes = 0, nSlipFoes = 0, nExplWarn = 0;
        float foeEnrageStacks = 0f;
        bool anyAsleep = false, anyThorns = false, anyVspark = false, anyPhive = false, anyUnvuln = false, anyAtkUnweak = false;
        float[] crFeat = new float[10];

        for (int t = 0; t < T; t++)
        {
            if (!sh.IsEnemyAlive[t]) continue;
            nFoes++;
            int ro = t * W;
            float eHp = MathF.Max(0f, raw[ro + ms.CrHp]);
            float eSlip = crPw[t, 0], eExpl = crPw[t, 1], eEnr = crPw[t, 2], eAsl = crPw[t, 3];
            float eWk = crPw[t, 4], eArt = crPw[t, 5], eVu = crPw[t, 6], eInt = crPw[t, 7], eHsh = crPw[t, 8];
            float ePNext = MathF.Max(0f, raw[ro + ct.CrPoisonNext]);
            float ePEff = eInt > 0.5f ? MathF.Min(ePNext, 1f) : ePNext;
            bool pLethal = eHp > 0f && ePEff >= eHp;
            bool explWarn = eExpl > 0f && eExpl > seatBlk;

            if (pLethal) nPoisonLethal++;
            if (eArt > 0.5f) nArtFoes++;
            if (eInt > 0.5f) nIntangFoes++;
            if (eSlip > 0.5f) nSlipFoes++;
            if (explWarn) nExplWarn++;
            foeEnrageStacks += eEnr;
            if (eAsl > 0.5f) anyAsleep = true;
            if (crPw[t, 9] > 0.5f) anyThorns = true;
            if (crPw[t, 10] > 0.5f) anyVspark = true;
            if (crPw[t, 11] > 0.5f) anyPhive = true;
            if (eVu < 0.5f && eArt < 0.5f) anyUnvuln = true;
            if (crIncTok[t] > 0f && eWk < 0.5f && eArt < 0.5f) anyAtkUnweak = true;

            crFeat[0] = Math.Clamp(eSlip / 9f, 0f, 2f);
            crFeat[1] = explWarn ? 1f : 0f;
            crFeat[2] = eEnr > 0.5f ? 1f : 0f;
            crFeat[3] = eAsl > 0.5f ? 1f : 0f;
            crFeat[4] = eWk > 0.5f ? 1f : 0f;
            crFeat[5] = eArt > 0.5f ? 1f : 0f;
            crFeat[6] = eVu > 0.5f ? 1f : 0f;
            crFeat[7] = eInt > 0.5f ? 1f : 0f;
            crFeat[8] = Math.Clamp(eHsh / 30f, 0f, 2f);
            crFeat[9] = pLethal ? 1f : 0f;
            LinearNoBiasInto(crFeat, ct.CreatureInW, tmpD, 10, d);
            AddInPlace(H.AsSpan(t * d, d), tmpD, d);
        }

        bool allFoesPoisonLethal = nFoes > 0 && nPoisonLethal >= nFoes;
        bool allFoesArtifact = nFoes > 0 && nArtFoes >= nFoes;
        bool anyFoeArtifact = nArtFoes > 0;
        bool allFoesIntang = nFoes > 0 && nIntangFoes >= nFoes;
        bool anyFoeSlippery = nSlipFoes > 0;
        bool anyFoeExplWarn = nExplWarn > 0;
        bool anyFoeEnrage = foeEnrageStacks > 0.5f;

        // VARS on cards & potions [T, 4]: dmg, blk, drw, hpl
        float[] vDmg = new float[T], vBlk = new float[T], vDrw = new float[T], vHpl = new float[T];
        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntVar) continue;
            int ro = r * W;
            if ((raw[ro + ct.VFlags] & VarFlagEnchantment) != 0 || raw[ro + ct.VTgt] >= 0) continue;
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int vid = raw[ro + ct.VVid];
            float shv = MathF.Max(0f, raw[ro + ct.VShown]);
            if (vid > 0 && vid == ct.IdVarDmg && shv > vDmg[own]) vDmg[own] = shv;
            if (vid > 0 && vid == ct.IdVarBlk && shv > vBlk[own]) vBlk[own] = shv;
            if (vid > 0 && (vid == ct.IdVarCards || vid == ct.IdVarCalcCards) && shv > vDrw[own]) vDrw[own] = shv;
            if (vid > 0 && vid == ct.IdVarHpLoss && shv > vHpl[own]) vHpl[own] = shv;
        }

        // First pass over hand cards to collect hand maxes & sums
        float maxBlk = -1f, maxAtkDmg = -1f, maxCostAny = -1f, maxCostSkl = -1f, maxCostAtk = -1f;
        int nPlayAtk = 0, nPlayBlk = 0, nPlayDraw = 0, nPlayOrbPayoff = 0, nPlayHighDebuff = 0, nPlayShiv = 0, nPlayZeroAtk = 0;
        float sumPlayCosts = 0f, handEotStatusDmg = 0f;
        bool anyZeroEffX = false;

        for (int t = 0; t < T; t++)
        {
            if (!sh.CInHand[t]) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + ct.CId], 0, ct.NCardRows - 1);
            int cs = cid * 26;
            bool isUpg = raw[ro + ct.CUpg] > 0;
            float ecostRaw = raw[ro + ct.CEcost];
            int cflags = raw[ro + ct.CCflags];
            float cnt = MathF.Max(1f, raw[ro + ct.CCnt]);
            bool playable = (raw[ro + ct.CHflags] & HandFlagCanPlay) != 0;

            float dmgShown = vDmg[t] > 0f ? vDmg[t] : ct.CardTable[cs + 24];
            float blkShown = vBlk[t] > 0f ? vBlk[t] : ct.CardTable[cs + 25];
            float drawStatic = ct.CardTable[cs + (isUpg ? 10 : 9)];
            float drawVar = vDrw[t] > 0f ? vDrw[t] : drawStatic;

            bool isAtk = ct.CardTable[cs + 0] > 0.5f;
            bool isSkl = ct.CardTable[cs + 1] > 0.5f;
            bool isBasic = ct.CardTable[cs + 3] > 0.5f;
            bool gainsBlk = ct.CardTable[cs + 4] > 0.5f || blkShown > 0f;
            bool isStarX = (cflags & CostFlagStarX) != 0 || ct.CardTable[cs + 6] > 0.5f;
            bool isEnX = (cflags & CostFlagCostsX) != 0 || ct.CardTable[cs + 5] > 0.5f;
            bool isX = isEnX || isStarX;
            float resAvail = isStarX ? seatStars : seatEn;
            float effX = isX ? MathF.Max(0f, resAvail + (ownsChemX ? 2f : 0f) + (isUpg && ct.CardTable[cs + 7] > 0.5f ? 1f : 0f)) : 0f;
            bool isZeroEffX = isX && effX <= 0f;
            float effCost = isX ? resAvail : MathF.Max(0f, ecostRaw);

            float eotStatic = ct.CardTable[cs + (isUpg ? 12 : 11)];
            bool isRegret = ct.IdCRegret > 0 && cid == ct.IdCRegret;
            if (eotStatic > 0f || isRegret)
            {
                float eotLive = vDmg[t] > 0f ? vDmg[t] : vHpl[t];
                float eotEach = isRegret ? seatHand : (eotLive > 0f ? eotLive : eotStatic);
                handEotStatusDmg += eotEach * cnt;
            }

            if (playable)
            {
                if (effCost > maxCostAny) maxCostAny = effCost;
                if (gainsBlk) { nPlayBlk++; if (blkShown > maxBlk) maxBlk = blkShown; }
                if (isAtk) { nPlayAtk++; if (dmgShown > maxAtkDmg) maxAtkDmg = dmgShown; if (effCost > maxCostAtk) maxCostAtk = effCost; if (ecostRaw <= 0f && !isZeroEffX) nPlayZeroAtk++; }
                if (isSkl && effCost > maxCostSkl) maxCostSkl = effCost;
                if (drawVar > 0f && !isBasic) nPlayDraw++;
                if (ct.CardTable[cs + 18] > 0.5f) nPlayOrbPayoff++;
                if (ct.CardTable[cs + 20] > 0.5f) nPlayHighDebuff++;
                if (ct.CardTable[cs + 22] > 0.5f) nPlayShiv++;
                if (isZeroEffX) anyZeroEffX = true;
                sumPlayCosts += effCost;
            }
        }

        // Second pass over hand cards -> CardInW (24 dims)
        float[] cf = new float[24];
        for (int t = 0; t < T; t++)
        {
            if (!sh.CInHand[t]) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + ct.CId], 0, ct.NCardRows - 1);
            int cs = cid * 26;
            bool isUpg = raw[ro + ct.CUpg] > 0;
            float ecostRaw = raw[ro + ct.CEcost];
            int cflags = raw[ro + ct.CCflags];
            int kw = raw[ro + ct.CKw];
            bool playable = (raw[ro + ct.CHflags] & HandFlagCanPlay) != 0;

            float dmgShown = vDmg[t] > 0f ? vDmg[t] : ct.CardTable[cs + 24];
            float blkShown = vBlk[t] > 0f ? vBlk[t] : ct.CardTable[cs + 25];
            float drawVar = vDrw[t] > 0f ? vDrw[t] : ct.CardTable[cs + (isUpg ? 10 : 9)];

            bool isAtk = ct.CardTable[cs + 0] > 0.5f;
            bool isSkl = ct.CardTable[cs + 1] > 0.5f;
            bool isBasic = ct.CardTable[cs + 3] > 0.5f;
            bool gainsBlk = ct.CardTable[cs + 4] > 0.5f || blkShown > 0f;
            bool hasExh = (kw & ExhaustKeywordBit) != 0 || ct.CardTable[cs + 23] > 0.5f;
            bool hasRetOrExh = (kw & (ExhaustKeywordBit | RetainKeywordBit)) != 0 || ct.CardTable[cs + 8] > 0.5f;
            bool isStarX = (cflags & CostFlagStarX) != 0 || ct.CardTable[cs + 6] > 0.5f;
            bool isEnX = (cflags & CostFlagCostsX) != 0 || ct.CardTable[cs + 5] > 0.5f;
            bool isX = isEnX || isStarX;
            float resAvail = isStarX ? seatStars : seatEn;
            float effX = isX ? MathF.Max(0f, resAvail + (ownsChemX ? 2f : 0f) + (isUpg && ct.CardTable[cs + 7] > 0.5f ? 1f : 0f)) : 0f;
            bool isZeroEffX = isX && effX <= 0f;
            float effCost = isX ? resAvail : MathF.Max(0f, ecostRaw);

            float hdrillMult = (ct.IdCHeavenlyDrill > 0 && cid == ct.IdCHeavenlyDrill && effX >= 4f) ? 2f : 1f;
            float effXTotDmg = (isX && dmgShown > 0f) ? Symlog(dmgShown * effX * hdrillMult) : 0f;
            bool zeroXTrigSyn = isZeroEffX && (hasAnyTrigPw || hasTopRel || (isAtk && hasAtkTrigRel) || (isSkl && hasSklTrigRel) || (hasExh && hasExhTrigPw));
            bool zeroXPunisher = isZeroEffX && ((isAtk && penNibArmed) || (isAtk && hasVigor) || ownsChoker || hasSloth || aeonglassWpIsOne
                || (isSkl && anyFoeEnrage) || (isAtk && anyThorns) || (isSkl && anyVspark) || (isAtk && anyPhive));
            float handOverflow = (playable && drawVar > 0f) ? Math.Clamp((seatHand - 1f + drawVar) - 10f, 0f, 5f) / 5f : 0f;

            bool playAtk = playable && isAtk;
            bool playBlk = playable && gainsBlk;
            bool playSkl = playable && isSkl;
            bool isMaxBlkDoubler = playBlk && blkDoublerArmed && blkShown > 0f && blkShown >= maxBlk - 1e-3f;
            bool isMaxDmgPenNib = playAtk && penNibArmed && dmgShown > 0f && dmgShown >= maxAtkDmg - 1e-3f;
            bool lowValFiller = isBasic || effCost <= 0f;
            bool echoOrBurstLow =
                ((echoArmed || dupArmed) && playable && lowValFiller && maxCostAny >= 1f && maxCostAny > effCost)
                || (burstArmed && playSkl && lowValFiller && maxCostSkl >= 1f && maxCostSkl > effCost)
                || (otpArmed && playAtk && lowValFiller && maxCostAtk >= 1f && maxCostAtk > effCost);

            int otherPlayAtk = nPlayAtk - (playAtk ? 1 : 0);
            int otherPlayBlk = nPlayBlk - (playBlk ? 1 : 0);
            int otherHighDebuff = nPlayHighDebuff - (playable && ct.CardTable[cs + 20] > 0.5f ? 1 : 0);
            bool setupVuln = playable && ct.CardTable[cs + 13] > 0.5f && otherPlayAtk > 0 && anyUnvuln;
            bool setupWeak = playable && ct.CardTable[cs + 14] > 0.5f && anyAtkUnweak;
            bool setupBuff = playable && (
                (ct.CardTable[cs + 15] > 0.5f && (otherPlayAtk > 0 || nPlayShiv > 0))
                || (ct.CardTable[cs + 16] > 0.5f && otherPlayBlk > 0)
                || (ct.CardTable[cs + 17] > 0.5f && nPlayOrbPayoff > 0));
            bool stripSlipOrArt = playable && (
                (anyFoeSlippery && ct.CardTable[cs + 19] > 0.5f)
                || (anyFoeArtifact && (ct.CardTable[cs + 13] > 0.5f || ct.CardTable[cs + 14] > 0.5f || ct.CardTable[cs + 19] > 0.5f)
                    && ct.CardTable[cs + 20] < 0.5f && otherHighDebuff > 0));
            bool setupAny = setupVuln || setupWeak || setupBuff || stripSlipOrArt;

            bool basicWithDraw = playable && isBasic && nPlayDraw > 0;
            bool turboExcess = playable && ct.IdCTurbo > 0 && cid == ct.IdCTurbo && (seatEn >= 4f || seatEn >= sumPlayCosts + 2f);
            bool helixZeroSpent = playable && ct.IdCHelixDrill > 0 && cid == ct.IdCHelixDrill && energySpent <= 0f;
            float skillVsEnrage = (playSkl && anyFoeEnrage) ? Math.Clamp(foeEnrageStacks / 4f, 0f, 2f) : 0f;

            float eotStatic = ct.CardTable[cs + (isUpg ? 12 : 11)];
            bool isRegret = ct.IdCRegret > 0 && cid == ct.IdCRegret;
            float eotCardVal = 0f;
            if (eotStatic > 0f || isRegret)
            {
                float eotLive = vDmg[t] > 0f ? vDmg[t] : vHpl[t];
                eotCardVal = Symlog(isRegret ? seatHand : (eotLive > 0f ? eotLive : eotStatic));
            }
            bool sleepFreeSetup = playable && anyAsleep && !isAtk && ct.CardTable[cs + 21] > 0.5f;

            cf[0] = isX ? 1f : 0f;
            cf[1] = Math.Clamp(effX / 5f, 0f, 4f);
            cf[2] = isZeroEffX ? 1f : 0f;
            cf[3] = (isZeroEffX && hasRetOrExh) ? 1f : 0f;
            cf[4] = effXTotDmg;
            cf[5] = zeroXTrigSyn ? 1f : 0f;
            cf[6] = zeroXPunisher ? 1f : 0f;
            cf[7] = handOverflow;
            cf[8] = isMaxBlkDoubler ? 1f : 0f;
            cf[9] = isMaxDmgPenNib ? 1f : 0f;
            cf[10] = echoOrBurstLow ? 1f : 0f;
            cf[11] = setupVuln ? 1f : 0f;
            cf[12] = setupWeak ? 1f : 0f;
            cf[13] = setupBuff ? 1f : 0f;
            cf[14] = stripSlipOrArt ? 1f : 0f;
            cf[15] = basicWithDraw ? 1f : 0f;
            cf[16] = turboExcess ? 1f : 0f;
            cf[17] = helixZeroSpent ? 1f : 0f;
            cf[18] = skillVsEnrage;
            cf[19] = eotCardVal;
            cf[20] = sleepFreeSetup ? 1f : 0f;
            cf[21] = playAtk ? 1f : 0f;
            cf[22] = playBlk ? 1f : 0f;
            cf[23] = setupAny ? 1f : 0f;

            LinearNoBiasInto(cf, ct.CardInW, tmpD, 24, d);
            AddInPlace(H.AsSpan(t * d, d), tmpD, d);
        }

        // Potions -> PotionInW (16 dims)
        int heldOwnedPots = 0, heldUsablePots = 0;
        for (int t = 0; t < T; t++)
        {
            if (sh.POwned[t]) heldOwnedPots++;
            if (sh.PUsable[t]) heldUsablePots++;
        }
        float potsRemAfterNorm = Math.Clamp(heldUsablePots - 1f, 0f, 4f) / 4f;
        float[] pFeat = new float[16];
        for (int t = 0; t < T; t++)
        {
            if (!sh.PUsable[t]) continue;
            int ptId = Math.Clamp((int)raw[t * W + ct.PtId], 0, ct.NPotionRows - 1);
            int ps = ptId * 11;
            float ptBlkRaw = vBlk[t] > 0f ? vBlk[t] : ct.PotionTable[ps + 0];
            float ptBlkEff = ct.PotionTable[ps + 3] > 0.5f ? 2f * seatBlk : ptBlkRaw;
            float ptDmgEff = vDmg[t] > 0f ? vDmg[t] : ct.PotionTable[ps + 1];
            float ptDrawEff = vDrw[t] > 0f ? vDrw[t] : ct.PotionTable[ps + 2];

            bool buffWasted;
            if (ct.Bugfix1204)
            {
                bool hasPlayAtkNow = nPlayAtk > 0 && (seatEn > 0f || nPlayZeroAtk > 0);
                bool potGenFreeAtk = ct.IdPAttackPot > 0 && ptId == ct.IdPAttackPot && seatHand < 9.5f;
                buffWasted = ct.PotionTable[ps + 6] > 0.5f && !hasPlayAtkNow && !potGenFreeAtk;
            }
            else
            {
                buffWasted = ct.PotionTable[ps + 6] > 0.5f && (nPlayAtk == 0 || seatEn <= 0f);
            }

            pFeat[0] = (turnHpLossMin > 0f && ptBlkEff >= turnHpLossMin) ? 1f : 0f;
            pFeat[1] = (ptBlkEff > 0f && turnHpLossMin > 0f) ? Math.Clamp(ptBlkEff / MathF.Max(1f, turnHpLossMin), 0f, 2f) : 0f;
            pFeat[2] = (turnLethalMin && ct.PotionTable[ps + 5] > 0.5f) ? 1f : 0f;
            pFeat[3] = (ptDmgEff > 0f && ptDmgEff >= minAtkToKill) ? 1f : 0f;
            pFeat[4] = buffWasted ? 1f : 0f;
            pFeat[5] = (ct.PotionTable[ps + 7] > 0.5f && allFoesPoisonLethal) ? 1f : 0f;
            pFeat[6] = potFreeRefill ? 1f : 0f;
            pFeat[7] = (ownsBeltBuckle && heldOwnedPots <= 1) ? 1f : 0f;
            pFeat[8] = (ownsReptileTrinket && nPlayAtk > 0) ? 1f : 0f;
            pFeat[9] = isAct3Boss1 ? 1f : 0f;
            pFeat[10] = isAct3Boss1 ? potsRemAfterNorm : 0f;
            pFeat[11] = isFinalBoss ? 1f : 0f;
            pFeat[12] = (ct.PotionTable[ps + 8] > 0.5f && ptDrawEff > 0f) ? Math.Clamp((seatHand + ptDrawEff) - 10f, 0f, 5f) / 5f : 0f;
            pFeat[13] = (ct.PotionTable[ps + 9] > 0.5f && seatHand > 0f && seatEn >= sumPlayCosts) ? 1f : 0f;
            pFeat[14] = ((ct.PotionTable[ps + 10] > 0.5f && allFoesArtifact) || (ptDmgEff > 0f && allFoesIntang)) ? 1f : 0f;
            pFeat[15] = (turnHpLossMin > 0f && turnHpLossMin >= 0.25f * seatHp) ? 1f : 0f;

            LinearNoBiasInto(pFeat, ct.PotionInW, tmpD, 16, d);
            AddInPlace(H.AsSpan(t * d, d), tmpD, d);
        }

        // Global tactical summary (20 dims)
        float eotUnblkDeficit = handEotStatusDmg > 0f ? Math.Clamp((turnIncoming + handEotStatusDmg) - seatBlk, 0f, 40f) / 40f : 0f;
        float heldUsableNorm = Math.Clamp(heldUsablePots / 4f, 0f, 2f);
        bool anyArmedDoubler = echoArmed || burstArmed || dupArmed || otpArmed || blkDoublerArmed || penNibArmed;
        float[] gf =
        {
            isAct3Boss1 ? 1f : 0f,
            isFinalBoss ? 1f : 0f,
            isAct3Boss1 ? Math.Clamp(seatHpFrac - 0.65f, -1f, 1f) : 0f,
            Math.Clamp(handEotStatusDmg / 30f, 0f, 3f),
            eotUnblkDeficit,
            aeonglassWpLeftNorm,
            aeonglassWpIsOne ? 1f : 0f,
            (eotUnblkDeficit > 0f && !aeonglassWpIsOne) ? 1f : 0f,
            dreadT1Cliff ? 1f : 0f,
            heldUsableNorm,
            isAct3Boss1 ? heldUsableNorm : 0f,
            isFinalBoss ? heldUsableNorm : 0f,
            anyZeroEffX ? 1f : 0f,
            anyArmedDoubler ? 1f : 0f,
            Math.Clamp(nPlayAtk / 5f, 0f, 2f),
            Math.Clamp(nPlayBlk / 5f, 0f, 2f),
            Math.Clamp((10f - seatHand) / 10f, 0f, 1f),
            anyFoeExplWarn ? 1f : 0f,
            anyFoeSlippery ? 1f : 0f,
            (anyFoeEnrage || anyAsleep) ? 1f : 0f,
        };
        LinearNoBiasInto(gf, ct.GlobalInW, tmpD, 20, d);
        AddInPlace(mechGlobalPre, tmpD, d);
        LinearNoBiasInto(gf, ct.GlobalPostW, tmpD, 20, d);
        AddInPlace(mechGlobalPost, tmpD, d);
    }
}
