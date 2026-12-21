using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class DefectDetailV1Data
{
    public bool HasTurn, HasFoe, HasRoute, HasFc5, HasTc6;
    public int NCardRows, NPotRows;
    public int IdOrbLight, IdOrbFrost, IdOrbDark, IdOrbPlasma, IdOrbGlass;
    public int IdPwEcho, IdPwDup, IdPwHailstorm, IdPwBuffer, IdPwAdaptable, IdPwEnrage;
    public int IdPwSteam, IdPwWitherPres, IdPwArtifact, IdPwAsleep, IdPwPlating, IdPwVuln;
    public int IdRPenNib, IdRVambrace, IdRThrowingAxe, IdRPocketwatch, IdRArtOfWar, IdRelicActive;
    public int IdCBulkUp, IdCHelixDrill, IdCCompileDriver, IdCBeamCell, IdCCompact, IdCFlakCannon;
    public int IdCSpinner, IdCBarrage, IdCDualcast, IdCQuadcast, IdCMultiCast, IdCShatter;
    public int IdAfflBound, IdRoomBoss, IdRoomElite, IdIntAtk, IdIntDeathblow;
    public int IdVarDmg, IdVarBlk, IdVarCards, IdVarCalcCards, IdVarCalcHits, IdVarHitCnt, IdVarHpLoss;
    public int CrEnemyOff, IdMonTestSubj, IdMonQueen, IdMonAmalgam, IdMonLagavulin;
    public int DecActSeat, GInCombat, GRound, GRoomType, GActIndex, GTotalFloor, GBossesWon, GSecondBoss;
    public int SSeat, SHp, SMaxHp, SBlk, SEn, SOrbCap, SCardsP, SAtksP, SEnSpent;
    public int CZone, CSeat, CCnt, CId, CUpg, CEcost, CCflags, CAffl, CHflags;
    public int OrbSeat, OrbPos, OrbId, OrbPas, OrbEvo;
    public int CrKind, CrSeat, CrModel, CrHp, CrBlk, CrAlive, CrHit;
    public int PwPid, PwAmt, IntType, IntHits, IntD0, IntD1, IntD2, IntD3;
    public int RSeat, RZone, RRid, RCnt, RStatus, RFlags;
    public int PtSeat, PtZone, PtId, PtFlags, VVid, VShown, VTgt, VFlags;
    public int THpLossNow, TFlags, FInc, RtNShop, Fc5DbDmg, Fc5Flags, Tc6Flags;
    public int HandHid, PotHid, CreHid;

    public required float[] CardTbl; // [NCardRows * 24]
    public required float[] PotTbl;  // [NPotRows * 7]
    public required float[] HandInW, HandInB, HandOutW;
    public required float[] PotInW, PotInB, PotOutW;
    public required float[] CreInW, CreInB, CreOutW;
}

public sealed partial class SpireNetModel
{
    private const int FoeCalc5FlagHasSteamEruption = 128;
    private const int TurnCalc6FlagOrbEvokeKillsAnyFoe = 256;
    private const int TurnCalc6FlagOrbDarkLethalNow = 32;
    private const int TurnFlagLethalNow = 1;

    private static DefectDetailV1Data LoadDefectDetailV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.GetBoolean();
        float[] T(string k) => tensors[k].Data;
        return new DefectDetailV1Data
        {
            HasTurn = Gb(j, "has_turn"),
            HasFoe = Gb(j, "has_foe"),
            HasRoute = Gb(j, "has_route"),
            HasFc5 = Gb(j, "has_fc5"),
            HasTc6 = Gb(j, "has_tc6"),
            NCardRows = Gi(j, "n_card_rows"),
            NPotRows = Gi(j, "n_pot_rows"),
            IdOrbLight = Gi(j, "id_orb_light"),
            IdOrbFrost = Gi(j, "id_orb_frost"),
            IdOrbDark = Gi(j, "id_orb_dark"),
            IdOrbPlasma = Gi(j, "id_orb_plasma"),
            IdOrbGlass = Gi(j, "id_orb_glass"),
            IdPwEcho = Gi(j, "id_pw_echo"),
            IdPwDup = Gi(j, "id_pw_dup"),
            IdPwHailstorm = Gi(j, "id_pw_hailstorm"),
            IdPwBuffer = Gi(j, "id_pw_buffer"),
            IdPwAdaptable = Gi(j, "id_pw_adaptable"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdPwSteam = Gi(j, "id_pw_steam"),
            IdPwWitherPres = Gi(j, "id_pw_wither_pres"),
            IdPwArtifact = Gi(j, "id_pw_artifact"),
            IdPwAsleep = Gi(j, "id_pw_asleep"),
            IdPwPlating = Gi(j, "id_pw_plating"),
            IdPwVuln = Gi(j, "id_pw_vuln"),
            IdRPenNib = Gi(j, "id_r_pen_nib"),
            IdRVambrace = Gi(j, "id_r_vambrace"),
            IdRThrowingAxe = Gi(j, "id_r_throwing_axe"),
            IdRPocketwatch = Gi(j, "id_r_pocketwatch"),
            IdRArtOfWar = Gi(j, "id_r_art_of_war"),
            IdRelicActive = Gi(j, "id_relic_active"),
            IdCBulkUp = Gi(j, "id_c_bulk_up"),
            IdCHelixDrill = Gi(j, "id_c_helix_drill"),
            IdCCompileDriver = Gi(j, "id_c_compile_driver"),
            IdCBeamCell = Gi(j, "id_c_beam_cell"),
            IdCCompact = Gi(j, "id_c_compact"),
            IdCFlakCannon = Gi(j, "id_c_flak_cannon"),
            IdCSpinner = Gi(j, "id_c_spinner"),
            IdCBarrage = Gi(j, "id_c_barrage"),
            IdCDualcast = Gi(j, "id_c_dualcast"),
            IdCQuadcast = Gi(j, "id_c_quadcast"),
            IdCMultiCast = Gi(j, "id_c_multi_cast"),
            IdCShatter = Gi(j, "id_c_shatter"),
            IdAfflBound = Gi(j, "id_affl_bound"),
            IdRoomBoss = Gi(j, "id_room_boss"),
            IdRoomElite = Gi(j, "id_room_elite"),
            IdIntAtk = Gi(j, "id_int_atk"),
            IdIntDeathblow = Gi(j, "id_int_deathblow"),
            IdVarDmg = Gi(j, "id_var_dmg"),
            IdVarBlk = Gi(j, "id_var_blk"),
            IdVarCards = Gi(j, "id_var_cards"),
            IdVarCalcCards = Gi(j, "id_var_calc_cards"),
            IdVarCalcHits = Gi(j, "id_var_calc_hits"),
            IdVarHitCnt = Gi(j, "id_var_hit_cnt"),
            IdVarHpLoss = Gi(j, "id_var_hploss"),
            CrEnemyOff = Gi(j, "cr_enemy_off"),
            IdMonTestSubj = Gi(j, "id_mon_test_subj"),
            IdMonQueen = Gi(j, "id_mon_queen"),
            IdMonAmalgam = Gi(j, "id_mon_amalgam"),
            IdMonLagavulin = Gi(j, "id_mon_lagavulin"),
            DecActSeat = Gi(j, "dec_act_seat"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            GRoomType = Gi(j, "g_room_type"),
            GActIndex = Gi(j, "g_act_index"),
            GTotalFloor = Gi(j, "g_total_floor"),
            GBossesWon = Gi(j, "g_bosses_won"),
            GSecondBoss = Gi(j, "g_second_boss"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SMaxHp = Gi(j, "s_maxhp"),
            SBlk = Gi(j, "s_blk"),
            SEn = Gi(j, "s_en"),
            SOrbCap = Gi(j, "s_orb_cap"),
            SCardsP = Gi(j, "s_cards_p"),
            SAtksP = Gi(j, "s_atks_p"),
            SEnSpent = Gi(j, "s_en_spent"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CCnt = Gi(j, "c_cnt"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CAffl = Gi(j, "c_affl"),
            CHflags = Gi(j, "c_hflags"),
            OrbSeat = Gi(j, "orb_seat"),
            OrbPos = Gi(j, "orb_pos"),
            OrbId = Gi(j, "orb_id"),
            OrbPas = Gi(j, "orb_pas"),
            OrbEvo = Gi(j, "orb_evo"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrBlk = Gi(j, "cr_blk"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            IntType = Gi(j, "int_type"),
            IntHits = Gi(j, "int_hits"),
            IntD0 = Gi(j, "int_d0"),
            IntD1 = Gi(j, "int_d1"),
            IntD2 = Gi(j, "int_d2"),
            IntD3 = Gi(j, "int_d3"),
            RSeat = Gi(j, "r_seat"),
            RZone = Gi(j, "r_zone"),
            RRid = Gi(j, "r_rid"),
            RCnt = Gi(j, "r_cnt"),
            RStatus = Gi(j, "r_status"),
            RFlags = Gi(j, "r_flags"),
            PtSeat = Gi(j, "pt_seat"),
            PtZone = Gi(j, "pt_zone"),
            PtId = Gi(j, "pt_id"),
            PtFlags = Gi(j, "pt_flags"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VTgt = Gi(j, "v_tgt"),
            VFlags = Gi(j, "v_flags"),
            THpLossNow = Gi(j, "t_hp_loss_now"),
            TFlags = Gi(j, "t_flags"),
            FInc = Gi(j, "f_inc"),
            RtNShop = Gi(j, "rt_n_shop"),
            Fc5DbDmg = Gi(j, "fc5_db_dmg"),
            Fc5Flags = Gi(j, "fc5_flags"),
            Tc6Flags = Gi(j, "tc6_flags"),
            HandHid = T("defect_detail_v1.hand_in.bias").Length,
            PotHid = T("defect_detail_v1.pot_in.bias").Length,
            CreHid = T("defect_detail_v1.cre_in.bias").Length,
            CardTbl = decF32["dd1.card_tbl"],
            PotTbl = decF32["dd1.pot_tbl"],
            HandInW = T("defect_detail_v1.hand_in.weight"),
            HandInB = T("defect_detail_v1.hand_in.bias"),
            HandOutW = T("defect_detail_v1.hand_out.weight"),
            PotInW = T("defect_detail_v1.pot_in.weight"),
            PotInB = T("defect_detail_v1.pot_in.bias"),
            PotOutW = T("defect_detail_v1.pot_out.weight"),
            CreInW = T("defect_detail_v1.cre_in.weight"),
            CreInB = T("defect_detail_v1.cre_in.bias"),
            CreOutW = T("defect_detail_v1.cre_out.weight"),
        };
    }

    private void ApplyDefectDetailV1PostKid(SpireNetSample sample, float[] P_tok, float[] tmpD)
    {
        DefectDetailV1Data dd = _defectDetailV1!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0) return;

        // 1. GLOBAL & DECISION
        int actSeat = 0;
        bool inCombat = false;
        float combatRound = 1f, actIndex = 0f, totalFloor = 0f, bossesWon = 0f;
        bool isBoss = false, isElite = false, hasSecondBoss = false;
        for (int t = 0; t < T; t++)
        {
            int ro = t * W;
            if (types[t] == EntDecision) actSeat += Math.Clamp((int)raw[ro + dd.DecActSeat], 0, 3);
            else if (types[t] == EntGlobal)
            {
                if (raw[ro + dd.GInCombat] > 0) inCombat = true;
                combatRound = MathF.Max(1f, raw[ro + dd.GRound]);
                isBoss = dd.IdRoomBoss > 0 && raw[ro + dd.GRoomType] == dd.IdRoomBoss;
                isElite = dd.IdRoomElite > 0 && raw[ro + dd.GRoomType] == dd.IdRoomElite;
                actIndex = MathF.Max(0f, raw[ro + dd.GActIndex]);
                totalFloor = MathF.Max(0f, raw[ro + dd.GTotalFloor]);
                bossesWon = MathF.Max(0f, raw[ro + dd.GBossesWon]);
                hasSecondBoss = raw[ro + dd.GSecondBoss] > 0;
            }
        }
        isBoss &= inCombat;
        isElite &= inCombat;
        bool isAct3Boss1 = isBoss && actIndex >= 1.5f && hasSecondBoss && bossesWon <= 2.5f;
        bool isFinalBoss = isBoss && (bossesWon >= 2.5f || (actIndex >= 1.5f && !hasSecondBoss));
        float nextWitherDmg = 3f * (1f + MathF.Floor(MathF.Max(0f, combatRound - 1f) / 3f));

        // 2. Acting SEAT + ORBS + RELICS + CREATURES
        float seatHp = 0f, seatMaxHp = 1f, seatBlk = 0f, seatEn = 0f, orbCap = 0f, cardsP = 0f, atksP = 0f, enSpent = 0f;
        bool[] isActPlayerTok = new bool[T], isAliveEnemyTok = new bool[T], isActSeatTok = new bool[T];
        int nOrbs = 0, maxOrbPos = -1;
        bool hasOL = false, hasOF = false, hasOD = false, hasOP = false, hasOG = false;
        float lightPas = 0f, glassPas = 0f, frostPas = 0f, frontEvo = 0f, allEvo = 0f;
        bool penNib = false, vambrace = false, axe = false, pocketwatch = false, artOfWar = false;

        for (int t = 0; t < T; t++)
        {
            int tp = types[t];
            int ro = t * W;
            if (tp == EntSeat && raw[ro + dd.SSeat] == actSeat)
            {
                isActSeatTok[t] = true;
                seatHp += MathF.Max(0f, raw[ro + dd.SHp]);
                seatMaxHp = MathF.Max(1f, raw[ro + dd.SMaxHp]);
                seatBlk += MathF.Max(0f, raw[ro + dd.SBlk]);
                seatEn += MathF.Max(0f, raw[ro + dd.SEn]);
                orbCap += MathF.Max(0f, raw[ro + dd.SOrbCap]);
                cardsP += MathF.Max(0f, raw[ro + dd.SCardsP]);
                atksP += MathF.Max(0f, raw[ro + dd.SAtksP]);
                enSpent += MathF.Max(0f, raw[ro + dd.SEnSpent]);
            }
            else if (inCombat && tp == EntOrb && raw[ro + dd.OrbSeat] == actSeat)
            {
                nOrbs++;
                int pos = raw[ro + dd.OrbPos];
                if (pos > maxOrbPos) maxOrbPos = pos;
                int oid = raw[ro + dd.OrbId];
                float pas = MathF.Max(0f, raw[ro + dd.OrbPas]);
                float evo = MathF.Max(0f, raw[ro + dd.OrbEvo]);
                bool isL = dd.IdOrbLight > 0 && oid == dd.IdOrbLight;
                bool isF = dd.IdOrbFrost > 0 && oid == dd.IdOrbFrost;
                bool isD = dd.IdOrbDark > 0 && oid == dd.IdOrbDark;
                bool isP = dd.IdOrbPlasma > 0 && oid == dd.IdOrbPlasma;
                bool isG = dd.IdOrbGlass > 0 && oid == dd.IdOrbGlass;
                if (isL) { hasOL = true; lightPas += pas; }
                if (isF) { hasOF = true; frostPas += pas; }
                if (isD) hasOD = true;
                if (isP) hasOP = true;
                if (isG) { hasOG = true; glassPas += pas; }
                if (isL || isD || isG)
                {
                    allEvo += evo;
                    if (pos == 0) frontEvo += evo;
                }
            }
            else if (tp == EntRelic && raw[ro + dd.RZone] == ItemZoneOwned && raw[ro + dd.RSeat] == actSeat
                     && (raw[ro + dd.RFlags] & RelicFlagUsedUp) == 0)
            {
                int rid = raw[ro + dd.RRid];
                if (rid <= 0) continue;
                bool act = dd.IdRelicActive > 0 && raw[ro + dd.RStatus] == dd.IdRelicActive;
                if (rid == dd.IdRPenNib && raw[ro + dd.RCnt] == 9) penNib = true;
                if (rid == dd.IdRVambrace && act) vambrace = true;
                if (rid == dd.IdRThrowingAxe && act) axe = true;
                if (rid == dd.IdRPocketwatch) pocketwatch = true;
                if (rid == dd.IdRArtOfWar) artOfWar = true;
            }
            else if (inCombat && tp == EntCreature)
            {
                int ck = raw[ro + dd.CrKind];
                if (ck == CreatureKindPlayer && raw[ro + dd.CrSeat] == actSeat) isActPlayerTok[t] = true;
                else if (ck == CreatureKindEnemy && raw[ro + dd.CrAlive] == 1 && raw[ro + dd.CrHit] == 1 && raw[ro + dd.CrHp] > 0)
                    isAliveEnemyTok[t] = true;
            }
        }

        float lastOrbVal = 0f;
        if (inCombat && maxOrbPos >= 0)
        {
            for (int t = 0; t < T; t++)
            {
                if (types[t] == EntOrb && raw[t * W + dd.OrbSeat] == actSeat && raw[t * W + dd.OrbPos] == maxOrbPos)
                {
                    lastOrbVal += MathF.Max(MathF.Max(0f, raw[t * W + dd.OrbEvo]), MathF.Max(0f, raw[t * W + dd.OrbPas]));
                }
            }
        }

        // 3. POWERS, INTENTS, CALC/ROUTE/VAR kid scans
        float echoAmt = 0f, dupAmt = 0f, hailstormAmt = 0f, bufferAmt = 0f, wpMin = 999f;
        float[,] crePw = new float[T, 7]; // art, enr, adapt, steam, asleep, plating, vuln
        float[] creInc = new float[T];
        float maxHits = 0f, totHits = 0f, intentTotInc = 0f;
        bool hasTurn = false, turnLethalNow = false, tc6EvokeKillsAny = false, hasRoute = false;
        float turnHpLossNow = 0f, rtNShopSum = 0f;
        float[,] varTok = new float[T, 6]; // dmg, blk, draw, calcHits, hitCnt, hpLoss

        for (int r = 0; r < N; r++)
        {
            int tp = types[r];
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;

            if (inCombat && tp == EntPower)
            {
                int pid = raw[ro + dd.PwPid];
                if (pid <= 0) continue;
                float amt = raw[ro + dd.PwAmt];
                float amtPos = MathF.Max(0f, amt);
                if (isActPlayerTok[own])
                {
                    if (pid == dd.IdPwEcho) echoAmt += amtPos;
                    if (pid == dd.IdPwDup) dupAmt += amtPos;
                    if (pid == dd.IdPwHailstorm) hailstormAmt += amtPos;
                    if (pid == dd.IdPwBuffer) bufferAmt += amtPos;
                }
                if (isAliveEnemyTok[own])
                {
                    if (pid == dd.IdPwArtifact) crePw[own, 0] += amtPos;
                    if (pid == dd.IdPwEnrage) crePw[own, 1] += amtPos;
                    if (pid == dd.IdPwAdaptable) crePw[own, 2] += 1f;
                    if (pid == dd.IdPwSteam) crePw[own, 3] += amtPos;
                    if (pid == dd.IdPwAsleep) crePw[own, 4] += MathF.Max(1f, amtPos);
                    if (pid == dd.IdPwPlating) crePw[own, 5] += amtPos;
                    if (pid == dd.IdPwVuln) crePw[own, 6] += amtPos;
                    if (pid == dd.IdPwWitherPres && amt > 0f && amt < wpMin) wpMin = amt;
                }
            }
            else if (inCombat && tp == EntIntent && isAliveEnemyTok[own])
            {
                float iDmg = actSeat == 0 ? raw[ro + dd.IntD0] : (actSeat == 1 ? raw[ro + dd.IntD1] : (actSeat == 2 ? raw[ro + dd.IntD2] : raw[ro + dd.IntD3]));
                int iType = raw[ro + dd.IntType];
                if (iDmg > 0f || (dd.IdIntAtk > 0 && iType == dd.IdIntAtk) || (dd.IdIntDeathblow > 0 && iType == dd.IdIntDeathblow))
                {
                    float hits = MathF.Max(1f, raw[ro + dd.IntHits]);
                    float tot = MathF.Max(0f, iDmg) * hits;
                    creInc[own] += tot;
                    if (hits > maxHits) maxHits = hits;
                    totHits += hits;
                    intentTotInc += tot;
                }
            }
            else if (inCombat && dd.HasFoe && tp == EntFoe && isAliveEnemyTok[own])
            {
                float fi = MathF.Max(0f, raw[ro + dd.FInc]);
                if (fi > creInc[own]) creInc[own] = fi;
            }
            else if (inCombat && dd.HasFc5 && tp == EntFoeCalc5 && isAliveEnemyTok[own])
            {
                if ((raw[ro + dd.Fc5Flags] & FoeCalc5FlagHasSteamEruption) != 0)
                {
                    float db = MathF.Max(0f, raw[ro + dd.Fc5DbDmg]);
                    if (db > crePw[own, 3]) crePw[own, 3] = db;
                }
            }
            else if (inCombat && dd.HasTurn && tp == EntTurn && isActSeatTok[own])
            {
                hasTurn = true;
                turnHpLossNow += MathF.Max(0f, raw[ro + dd.THpLossNow]);
                if ((raw[ro + dd.TFlags] & TurnFlagLethalNow) != 0) turnLethalNow = true;
            }
            else if (inCombat && dd.HasTc6 && tp == EntTurnCalc6 && isActSeatTok[own])
            {
                if ((raw[ro + dd.Tc6Flags] & (TurnCalc6FlagOrbEvokeKillsAnyFoe | TurnCalc6FlagOrbDarkLethalNow)) != 0)
                    tc6EvokeKillsAny = true;
            }
            else if (dd.HasRoute && tp == EntRoute)
            {
                hasRoute = true;
                rtNShopSum += MathF.Max(0f, raw[ro + dd.RtNShop]);
            }
            else if (tp == EntVar && (raw[ro + dd.VFlags] & VarFlagEnchantment) == 0 && raw[ro + dd.VTgt] < 0)
            {
                int vid = raw[ro + dd.VVid];
                if (vid <= 0) continue;
                float shv = MathF.Max(0f, raw[ro + dd.VShown]);
                if (vid == dd.IdVarDmg && shv > varTok[own, 0]) varTok[own, 0] = shv;
                if (vid == dd.IdVarBlk && shv > varTok[own, 1]) varTok[own, 1] = shv;
                if ((vid == dd.IdVarCards || vid == dd.IdVarCalcCards) && shv > varTok[own, 2]) varTok[own, 2] = shv;
                if (vid == dd.IdVarCalcHits && shv > varTok[own, 3]) varTok[own, 3] = shv;
                if (vid == dd.IdVarHitCnt && shv > varTok[own, 4]) varTok[own, 4] = shv;
                if (vid == dd.IdVarHpLoss && shv > varTok[own, 5]) varTok[own, 5] = shv;
            }
        }

        bool echoArmed = echoAmt > cardsP || dupAmt > 0.5f;
        bool hasBuffer = bufferAmt > 0.5f;
        float exactEotAoe = glassPas + (hasOF ? hailstormAmt : 0f);
        float exactEotDmg = lightPas + exactEotAoe;
        bool wpIsOne = wpMin < 900f && wpMin <= 1.5f;
        bool noShopAhead = (actIndex >= 1.5f && totalFloor >= 45f) || (actIndex >= 1.5f && hasRoute && rtNShopSum <= 0.5f);

        // 4. Enemy aggregates
        float minFoeEhp = 1e9f, steamFoeEhp = 1e9f, foeEnrageMax = 0f, steamDmg = 0f, lagaBlk = 0f;
        int nFoes = 0, nArtFoes = 0;
        bool anyAdaptAtk = false, anySteam = false, anyUnvulnNoArt = false, anyAsleepPlat = false, anyQueenAlive = false;
        for (int t = 0; t < T; t++)
        {
            if (!isAliveEnemyTok[t]) continue;
            nFoes++;
            int ro = t * W;
            float ehp = MathF.Max(1f, raw[ro + dd.CrHp] + MathF.Max(0f, raw[ro + dd.CrBlk]));
            if (ehp < minFoeEhp) minFoeEhp = ehp;
            int cm = raw[ro + dd.CrModel];
            bool isQueen = dd.IdMonQueen > 0 && cm == dd.CrEnemyOff + dd.IdMonQueen;
            bool isTest = dd.IdMonTestSubj > 0 && cm == dd.CrEnemyOff + dd.IdMonTestSubj;
            if (isQueen) anyQueenAlive = true;
            if (crePw[t, 0] > 0.5f) nArtFoes++;
            if (crePw[t, 1] > foeEnrageMax) foeEnrageMax = crePw[t, 1];
            if ((crePw[t, 2] > 0.5f || isTest) && creInc[t] > 0f) anyAdaptAtk = true;
            if (crePw[t, 3] > 0.5f)
            {
                anySteam = true;
                if (ehp < steamFoeEhp) steamFoeEhp = ehp;
                if (crePw[t, 3] > steamDmg) steamDmg = crePw[t, 3];
            }
            if (crePw[t, 6] <= 0.5f && crePw[t, 0] <= 0.5f) anyUnvulnNoArt = true;
            if (crePw[t, 4] > 0.5f)
            {
                anyAsleepPlat = true;
                float blk = MathF.Max(0f, raw[ro + dd.CrBlk]);
                if (blk > lagaBlk) lagaBlk = blk;
            }
        }
        bool hasFoe = minFoeEhp < 1e8f;
        bool allFoesArt = nFoes > 0 && nArtFoes >= nFoes;
        bool anyFoeArt = nArtFoes > 0;

        // 5. Status counts & debuff potion check
        float handStatCnt = 0f, handWitherEot = 0f, allNonExhStatCnt = 0f;
        if (inCombat)
        {
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard) continue;
                int ro = t * W;
                if (raw[ro + dd.CSeat] != actSeat) continue;
                int zone = raw[ro + dd.CZone];
                bool inH = zone == ZoneHand;
                bool nonExh = inH || zone == ZoneDraw || zone == ZoneDiscard;
                if (!nonExh) continue;
                int cid = Math.Clamp((int)raw[ro + dd.CId], 0, dd.NCardRows - 1);
                float cnt = MathF.Max(1f, raw[ro + dd.CCnt]);
                int csOff = cid * 24;
                if (dd.CardTbl[csOff + 3] > 0.5f)
                {
                    allNonExhStatCnt += cnt;
                    if (inH) handStatCnt += cnt;
                }
                if (inH)
                {
                    float eotSt = dd.CardTbl[csOff + (raw[ro + dd.CUpg] > 0 ? 21 : 20)];
                    if (eotSt > 0f)
                    {
                        float eotLive = varTok[t, 0] > 0f ? varTok[t, 0] : varTok[t, 5];
                        handWitherEot += (eotLive > 0f ? eotLive : eotSt) * cnt;
                    }
                }
            }
        }

        float fallbackUnblk = MathF.Max(0f, intentTotInc + handWitherEot - seatBlk - frostPas);
        float unblkIncNow = inCombat ? (hasTurn ? turnHpLossNow : fallbackUnblk) : 0f;
        bool lethalIncNow = inCombat && !hasBuffer && (turnLethalNow || (unblkIncNow >= seatHp && unblkIncNow > 0f));

        bool hasUsableDebPot = false;
        if (inCombat)
        {
            for (int t = 0; t < T; t++)
            {
                if (types[t] == EntPotion && raw[t * W + dd.PtZone] == ItemZoneOwned && raw[t * W + dd.PtSeat] == actSeat
                    && (raw[t * W + dd.PtFlags] & PotionFlagUsable) != 0)
                {
                    int pid = Math.Clamp((int)raw[t * W + dd.PtId], 0, dd.NPotRows - 1);
                    if (dd.PotTbl[pid * 7 + 0] > 0.5f) { hasUsableDebPot = true; break; }
                }
            }
        }

        // ================= BRANCH 1: Zone.HAND Ent.CARD (32 dims) =================
        if (inCombat)
        {
            float nUniqOrbs = (hasOL ? 1f : 0f) + (hasOF ? 1f : 0f) + (hasOD ? 1f : 0f) + (hasOP ? 1f : 0f) + (hasOG ? 1f : 0f);
            bool fullSlots = orbCap > 0.5f && nOrbs >= orbCap - 0.5f;

            // Prepass over playable hand cards
            float hMaxAtkDmg = -1f, hMaxBlk = -1f, hMaxCost = -1f, beamCellDmg = -1f, maxBoundScore = -1f, minSaverCost = 99f;
            bool hasPlayNonBasic = false, hasPlayCompile = false, hasPlayNewOrb = false, hasPlayBeam = false, hasPlayPDraw = false;
            bool anyEvokeLethal = tc6EvokeKillsAny;
            int nBoundPlay = 0;

            void EvalHandCardCore(int t, out bool cPlay, out bool bLethalStep, out float cEffCost, out float cDmgShown, out float cBlkShown,
                out float cDrawVar, out bool cIsAtk, out bool cIsSkill, out bool cIsPower, out bool cIsBasic, out bool cGainsBlk,
                out bool cIsEvoker, out float cTotDmg, out bool cIs0HitAtk, out bool cAddsNewOrb, out bool cChanFrostCap,
                out float evokeCardDmg, out bool isDeadZeroOrb, out bool isHelix0Hit, out bool cardExactKill, out bool cIsSaver,
                out bool cIsBound, out float cBoundScore, out int cid, out int csOff)
            {
                int ro = t * W;
                cid = Math.Clamp((int)raw[ro + dd.CId], 0, dd.NCardRows - 1);
                csOff = cid * 24;
                bool upg = raw[ro + dd.CUpg] > 0;
                int hf = raw[ro + dd.CHflags];
                cPlay = (hf & HandFlagCanPlay) != 0;
                bLethalStep = cPlay && (((hf >> 4) & 1) != 0);
                bool isX = (raw[ro + dd.CCflags] & CostFlagCostsX) != 0;
                cEffCost = isX ? seatEn : MathF.Max(0f, raw[ro + dd.CEcost]);
                cDmgShown = varTok[t, 0] > 0f ? varTok[t, 0] : dd.CardTbl[csOff + (upg ? 17 : 16)];
                cBlkShown = varTok[t, 1] > 0f ? varTok[t, 1] : dd.CardTbl[csOff + (upg ? 19 : 18)];
                cDrawVar = varTok[t, 2] > 0f ? varTok[t, 2] : dd.CardTbl[csOff + (upg ? 23 : 22)];
                cIsAtk = dd.CardTbl[csOff + 0] > 0.5f;
                cIsSkill = dd.CardTbl[csOff + 1] > 0.5f;
                cIsPower = dd.CardTbl[csOff + 2] > 0.5f;
                cIsBasic = dd.CardTbl[csOff + 4] > 0.5f;
                cGainsBlk = dd.CardTbl[csOff + 5] > 0.5f || cBlkShown > 0f;
                cIsEvoker = dd.CardTbl[csOff + 9] > 0.5f;

                bool isHelix = dd.IdCHelixDrill > 0 && cid == dd.IdCHelixDrill;
                bool isBarrage = dd.IdCBarrage > 0 && cid == dd.IdCBarrage;
                bool isFlak = dd.IdCFlakCannon > 0 && cid == dd.IdCFlakCannon;
                float hits;
                if (isHelix) hits = enSpent <= 0f ? 0f : (varTok[t, 3] > 0f ? varTok[t, 3] : enSpent);
                else if (isBarrage) hits = nOrbs <= 0 ? 0f : (varTok[t, 3] > 0f ? varTok[t, 3] : nOrbs);
                else if (isFlak) hits = allNonExhStatCnt <= 0f ? 0f : (varTok[t, 3] > 0f ? varTok[t, 3] : allNonExhStatCnt);
                else hits = MathF.Max(1f, varTok[t, 4]);
                cTotDmg = cIsAtk ? cDmgShown * hits : 0f;
                cIs0HitAtk = cIsAtk && hits <= 0f;

                bool chL = dd.CardTbl[csOff + 10] > 0.5f, chF = dd.CardTbl[csOff + 11] > 0.5f, chD = dd.CardTbl[csOff + 12] > 0.5f;
                bool chP = dd.CardTbl[csOff + 13] > 0.5f, chG = dd.CardTbl[csOff + 14] > 0.5f || (dd.IdCSpinner > 0 && cid == dd.IdCSpinner && upg);
                bool chR = dd.CardTbl[csOff + 15] > 0.5f;
                bool chanAny = chL || chF || chD || chP || chG || chR;
                cAddsNewOrb = orbCap > 0.5f && ((chL && !hasOL) || (chF && !hasOF) || (chD && !hasOD) || (chP && !hasOP) || (chG && !hasOG) || (chR && nUniqOrbs < 4.5f));
                cChanFrostCap = chF && orbCap > 0.5f;

                float mcMult = MathF.Max(0f, seatEn + (upg ? 1f : 0f));
                if (dd.IdCDualcast > 0 && cid == dd.IdCDualcast) evokeCardDmg = 2f * frontEvo;
                else if (dd.IdCQuadcast > 0 && cid == dd.IdCQuadcast) evokeCardDmg = 4f * frontEvo;
                else if (dd.IdCMultiCast > 0 && cid == dd.IdCMultiCast) evokeCardDmg = mcMult * frontEvo;
                else if (dd.IdCShatter > 0 && cid == dd.IdCShatter) evokeCardDmg = 2f * allEvo;
                else if (chanAny && fullSlots) evokeCardDmg = frontEvo;
                else evokeCardDmg = 0f;

                isDeadZeroOrb = cPlay && ((orbCap <= 0.5f && dd.CardTbl[csOff + 7] > 0.5f) || (nOrbs <= 0 && dd.CardTbl[csOff + 8] > 0.5f));
                isHelix0Hit = cPlay && isHelix && enSpent <= 0f;
                cardExactKill = cPlay && hasFoe && (bLethalStep
                    || (cIsAtk && cTotDmg + evokeCardDmg + exactEotDmg >= minFoeEhp)
                    || (evokeCardDmg > 0f && evokeCardDmg + exactEotDmg >= minFoeEhp));
                cIsSaver = cPlay && (cBlkShown > 0f || cChanFrostCap || cDrawVar > 0f || cardExactKill);
                cIsBound = cPlay && dd.IdAfflBound > 0 && raw[ro + dd.CAffl] == dd.IdAfflBound;
                cBoundScore = cEffCost * 8f + cBlkShown + cTotDmg + cDrawVar * 6f + (cIsBasic ? 0f : 6f) + (cIsPower ? 12f : 0f);
            }

            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard || raw[t * W + dd.CZone] != ZoneHand || raw[t * W + dd.CSeat] != actSeat) continue;
                EvalHandCardCore(t, out bool cPlay, out bool bLethalStep, out float cEffCost, out _, out float cBlkShown,
                    out _, out bool cIsAtk, out _, out _, out bool cIsBasic, out bool cGainsBlk,
                    out _, out float cTotDmg, out _, out bool cAddsNewOrb, out _,
                    out float evokeCardDmg, out bool isDeadZeroOrb, out _, out bool cardExactKill, out bool cIsSaver,
                    out bool cIsBound, out float cBoundScore, out int cid, out int csOff);
                if (!cPlay) continue;
                if (cIsAtk && cTotDmg > hMaxAtkDmg) hMaxAtkDmg = cTotDmg;
                if (cGainsBlk && cBlkShown > hMaxBlk) hMaxBlk = cBlkShown;
                if (cEffCost > hMaxCost) hMaxCost = cEffCost;
                if (dd.IdCBeamCell > 0 && cid == dd.IdCBeamCell && cTotDmg > beamCellDmg) beamCellDmg = cTotDmg;
                if (cIsBound) { nBoundPlay++; if (cBoundScore > maxBoundScore) maxBoundScore = cBoundScore; }
                if (cIsSaver && cEffCost < minSaverCost) minSaverCost = cEffCost;
                if (!cIsBasic && !isDeadZeroOrb) hasPlayNonBasic = true;
                if (dd.IdCCompileDriver > 0 && cid == dd.IdCCompileDriver) hasPlayCompile = true;
                if (cAddsNewOrb) hasPlayNewOrb = true;
                if (dd.IdCBeamCell > 0 && cid == dd.IdCBeamCell) hasPlayBeam = true;
                if (dd.CardTbl[csOff + 6] > 0.5f) hasPlayPDraw = true;
                if (cardExactKill && (evokeCardDmg > 0f || bLethalStep)) anyEvokeLethal = true;
            }

            float[] hIn = new float[32], hLn = new float[32], hHid = new float[dd.HandHid];
            float witherNorm = Math.Clamp(nextWitherDmg / 12f, 0f, 2f);
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard || raw[t * W + dd.CZone] != ZoneHand || raw[t * W + dd.CSeat] != actSeat) continue;
                EvalHandCardCore(t, out bool cPlay, out _, out float cEffCost, out _, out float cBlkShown,
                    out float cDrawVar, out bool cIsAtk, out bool cIsSkill, out bool cIsPower, out bool cIsBasic, out bool cGainsBlk,
                    out bool cIsEvoker, out float cTotDmg, out bool cIs0HitAtk, out bool cAddsNewOrb, out bool cChanFrostCap,
                    out float evokeCardDmg, out bool isDeadZeroOrb, out bool isHelix0Hit, out bool cardExactKill, out bool cIsSaver,
                    out bool cIsBound, out float cBoundScore, out int cid, out _);

                bool cPlayAtk = cPlay && cIsAtk;
                bool cPlayBlk = cPlay && cGainsBlk;
                bool isBulkUp = dd.IdCBulkUp > 0 && cid == dd.IdCBulkUp;
                bool isCompile = dd.IdCCompileDriver > 0 && cid == dd.IdCCompileDriver;
                bool isBeam = dd.IdCBeamCell > 0 && cid == dd.IdCBeamCell;
                bool isCompact = dd.IdCCompact > 0 && cid == dd.IdCCompact;
                bool isFlak = dd.IdCFlakCannon > 0 && cid == dd.IdCFlakCannon;

                bool cLowFiller = (cIsBasic && hasPlayNonBasic) || (cEffCost <= 0f && hMaxCost >= 1f && !cIsPower && cDrawVar <= 1.5f);
                bool pw4th = pocketwatch && cPlay && cardsP >= 2.5f && cardsP <= 3.5f;
                bool cLowImpact = cIsBasic || isDeadZeroOrb || isHelix0Hit
                    || (cEffCost <= 0f && cTotDmg <= 8f && cBlkShown <= 6f && cDrawVar <= 0f && !cIsPower);
                bool lethal0Blk = cPlay && lethalIncNow && cBlkShown <= 0f && !cChanFrostCap && cDrawVar <= 0f && !cardExactKill;

                hIn[0] = isDeadZeroOrb ? 1f : 0f;
                hIn[1] = (cPlay && isBulkUp && fullSlots) ? (1f + 0.25f * Symlog(lastOrbVal)) : 0f;
                hIn[2] = (echoArmed && cPlay && (cLowFiller || isDeadZeroOrb)) ? 1f : 0f;
                hIn[3] = (axe && cPlay && (cLowFiller || isDeadZeroOrb)) ? 1f : 0f;
                hIn[4] = (penNib && cPlayAtk && (cIs0HitAtk || (hMaxAtkDmg >= cTotDmg + 6f && hMaxAtkDmg > 0f))) ? 1f : 0f;
                hIn[5] = (penNib && cPlayAtk && hMaxAtkDmg > 0f) ? Math.Clamp(cTotDmg / MathF.Max(1f, hMaxAtkDmg), 0f, 1f) : 0f;
                hIn[6] = (vambrace && cPlayBlk && hMaxBlk >= cBlkShown + 6f) ? 1f : 0f;
                hIn[7] = (vambrace && cPlayBlk && hMaxBlk > 0f) ? Math.Clamp(cBlkShown / MathF.Max(1f, hMaxBlk), 0f, 1f) : 0f;
                hIn[8] = isHelix0Hit ? 1f : 0f;
                hIn[9] = pw4th ? 1f : 0f;
                hIn[10] = (pw4th && cLowImpact) ? 1f : 0f;
                hIn[11] = (artOfWar && atksP <= 0.5f && cPlayAtk && cTotDmg <= 10f && !cardExactKill) ? 1f : 0f;
                hIn[12] = Symlog(exactEotDmg);
                hIn[13] = (hasFoe && exactEotDmg > 0f && minFoeEhp > exactEotDmg && (minFoeEhp - exactEotDmg) <= 12f)
                    ? Math.Clamp((minFoeEhp - exactEotDmg) / 12f, 0f, 1f) : 0f;
                hIn[14] = cardExactKill ? 1f : 0f;
                hIn[15] = (cardExactKill && anyAdaptAtk) ? 1f : 0f;
                hIn[16] = (cPlay && anyEvokeLethal && !cardExactKill) ? 1f : 0f;
                hIn[17] = lethal0Blk ? 1f : 0f;
                hIn[18] = (lethalIncNow && cIsSaver) ? 1f : 0f;
                hIn[19] = (lethal0Blk && minSaverCost < 50f && (seatEn - cEffCost) < minSaverCost - 0.5f) ? 1f : 0f;
                hIn[20] = (cPlay && anySteam && (cIsAtk || cIsEvoker || evokeCardDmg > 0f)
                    && (cTotDmg + evokeCardDmg + exactEotDmg >= steamFoeEhp)
                    && ((seatHp + seatBlk) < steamDmg) && !hasBuffer) ? 1f : 0f;
                hIn[21] = (cPlay && isCompile && orbCap > 0.5f && hasPlayNewOrb) ? 1f : 0f;
                hIn[22] = (cPlay && hasPlayCompile && cAddsNewOrb) ? 1f : 0f;
                hIn[23] = (cPlayAtk && hasPlayBeam && anyUnvulnNoArt && !isBeam && cTotDmg > beamCellDmg) ? 1f : 0f;
                hIn[24] = (cPlay && cIsBasic && hasPlayPDraw) ? 1f : 0f;
                hIn[25] = (cPlay && isCompact && handStatCnt > 0.5f) ? Symlog(handStatCnt * 4f + handWitherEot)
                    : ((cPlay && isFlak && allNonExhStatCnt > 0.5f) ? Symlog(allNonExhStatCnt * 4f + handWitherEot) : 0f);
                hIn[26] = (cPlay && wpIsOne && cLowImpact) ? witherNorm : 0f;
                hIn[27] = (cPlay && wpIsOne) ? witherNorm : 0f;
                hIn[28] = (cPlay && cIsSkill && foeEnrageMax > 0.5f) ? Math.Clamp(foeEnrageMax / 3f, 0f, 2f) : 0f;
                hIn[29] = (cPlayAtk && anyAsleepPlat && cTotDmg > lagaBlk) ? 1f : 0f;
                hIn[30] = (cIsBound && nBoundPlay >= 2 && maxBoundScore > 0f) ? Math.Clamp(cBoundScore / MathF.Max(1f, maxBoundScore), 0f, 1f) : 0f;
                hIn[31] = (cIsBound && nBoundPlay >= 2 && cBoundScore < maxBoundScore - 3f) ? 1f : 0f;

                float absSum = 0f;
                for (int i = 0; i < 32; i++) absSum += MathF.Abs(hIn[i]);
                if (absSum <= 0f) continue;

                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, dd.HandInW, dd.HandInB, hHid, 32, dd.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, dd.HandOutW, tmpD, dd.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // ================= BRANCH 2: Ent.POTION (12 dims) =================
        bool isSafeHallway = inCombat && !isBoss && !isElite && !lethalIncNow && unblkIncNow <= 0.20f * seatHp && seatHp >= 0.45f * seatMaxHp;
        float[] pIn = new float[12], pLn = new float[12], pHid = new float[dd.PotHid];
        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntPotion) continue;
            int ro = t * W;
            if (raw[ro + dd.PtZone] != ItemZoneOwned || raw[ro + dd.PtSeat] != actSeat) continue;
            bool pUse = inCombat && (raw[ro + dd.PtFlags] & PotionFlagUsable) != 0;
            int pid = Math.Clamp((int)raw[ro + dd.PtId], 0, dd.NPotRows - 1);
            int ps = pid * 7;
            bool pDebArt = dd.PotTbl[ps + 0] > 0.5f, pBossSc = dd.PotTbl[ps + 1] > 0.5f, pShack = dd.PotTbl[ps + 2] > 0.5f;
            bool pDemise = dd.PotTbl[ps + 3] > 0.5f, pFoul = dd.PotTbl[ps + 4] > 0.5f, pDef = dd.PotTbl[ps + 5] > 0.5f, pSTier = dd.PotTbl[ps + 6] > 0.5f;

            pIn[0] = (pUse && pDebArt && allFoesArt) ? 1f : 0f;
            pIn[1] = (pUse && pDemise && anyFoeArt) ? 1f : 0f;
            pIn[2] = (pUse && pShack && maxHits >= 2.5f && !allFoesArt) ? 1f : 0f;
            pIn[3] = (pUse && pShack && !allFoesArt) ? Symlog(7f * totHits) : 0f;
            pIn[4] = (pUse && pShack && !allFoesArt && lethalIncNow && totHits >= 1.5f) ? 1f : 0f;
            pIn[5] = (pUse && pDef && lethalIncNow && !(pDebArt && allFoesArt)) ? 1f : 0f;
            pIn[6] = (pUse && pBossSc && isSafeHallway) ? 1f : 0f;
            pIn[7] = (pUse && pBossSc && isBoss) ? 1f : 0f;
            pIn[8] = (pFoul && noShopAhead) ? 1f : 0f;
            pIn[9] = (pFoul && inCombat) ? 1f : 0f;
            pIn[10] = pSTier ? 1f : 0f;
            pIn[11] = (pUse && isFinalBoss) ? 1f : ((pUse && isAct3Boss1 && !lethalIncNow) ? -0.5f : 0f);

            float absSum = 0f;
            for (int i = 0; i < 12; i++) absSum += MathF.Abs(pIn[i]);
            if (absSum <= 0f) continue;

            LayerNormNoAffine(pIn, pLn);
            LinearInto(pLn, dd.PotInW, dd.PotInB, pHid, 12, dd.PotHid);
            GeluTanhInPlace(pHid);
            LinearNoBiasInto(pHid, dd.PotOutW, tmpD, dd.PotHid, d);
            AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
        }

        // ================= BRANCH 3: Ent.CREATURE (8 dims) =================
        if (inCombat)
        {
            float[] cIn = new float[8], cLn = new float[8], cHid = new float[dd.CreHid];
            float eotRef = nFoes <= 1 ? exactEotDmg : exactEotAoe;
            for (int t = 0; t < T; t++)
            {
                if (!isAliveEnemyTok[t]) continue;
                int ro = t * W;
                int cm = raw[ro + dd.CrModel];
                float crEhp = MathF.Max(1f, raw[ro + dd.CrHp] + MathF.Max(0f, raw[ro + dd.CrBlk]));
                bool isTest = dd.IdMonTestSubj > 0 && cm == dd.CrEnemyOff + dd.IdMonTestSubj;
                bool isQueen = dd.IdMonQueen > 0 && cm == dd.CrEnemyOff + dd.IdMonQueen;
                bool isAmalg = dd.IdMonAmalgam > 0 && cm == dd.CrEnemyOff + dd.IdMonAmalgam;
                bool isLaga = dd.IdMonLagavulin > 0 && cm == dd.CrEnemyOff + dd.IdMonLagavulin;
                bool eotKills = (nFoes <= 1 && exactEotDmg > 0f && exactEotDmg >= crEhp) || (exactEotAoe > 0f && exactEotAoe >= crEhp);

                cIn[0] = ((crePw[t, 2] > 0.5f || isTest) && creInc[t] > 0f) ? 1f : 0f;
                cIn[1] = isQueen ? 1f : 0f;
                cIn[2] = (isAmalg && anyQueenAlive) ? 1f : 0f;
                cIn[3] = crePw[t, 3] > 0.5f ? Symlog(crePw[t, 3]) : 0f;
                cIn[4] = (isLaga && (crePw[t, 4] > 0.5f || crePw[t, 5] >= 12f)) ? 1f : 0f;
                cIn[5] = (crePw[t, 0] > 0.5f && hasUsableDebPot) ? 1f : 0f;
                cIn[6] = eotKills ? 1f : 0f;
                cIn[7] = (eotRef > 0f && crEhp > eotRef && (crEhp - eotRef) <= 12f) ? Math.Clamp((crEhp - eotRef) / 12f, 0f, 1f) : 0f;

                float absSum = 0f;
                for (int i = 0; i < 8; i++) absSum += MathF.Abs(cIn[i]);
                if (absSum <= 0f) continue;

                LayerNormNoAffine(cIn, cLn);
                LinearInto(cLn, dd.CreInW, dd.CreInB, cHid, 8, dd.CreHid);
                GeluTanhInPlace(cHid);
                LinearNoBiasInto(cHid, dd.CreOutW, tmpD, dd.CreHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }
    }
}
