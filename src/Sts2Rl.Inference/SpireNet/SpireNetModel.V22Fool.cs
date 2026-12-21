using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class FoolControlV1Data
{
    public bool HasTurn;
    public int NCardRows;
    public int IdCChofirm, IdCCholimbs, IdCChoki, IdCBlossomShot, IdCKirest, IdCWahblast, IdCCoda, IdCEpicRet, IdCHeavyShot;
    public int IdPwAim, IdPwStretch, IdPwSerrated, IdPwImpaled, IdPwHiddenRoots, IdPwEncore, IdPwMotif, IdPwArchery;
    public int IdPwChoBarbs, IdPwTune, IdPwViolentChord, IdPwLostLute, IdPwMythicForm, IdPwEnnui, IdPwRetainHand;
    public int IdPwSteam, IdPwIntangible, IdPwWithering, IdPwEnrage, IdPwRinging, IdPwDisint, IdPwChains;
    public int IdRPenNib, IdRPocketwatch, IdRVambrace, IdRStatActive, IdPPrecision;
    public int IdArrAvail, IdArrAway, IdIntAttack, IdIntStun, IdIntDeathblow, IdHpInfNonum;
    public int IdVDmg, IdVCalcDmg, IdVBlk, IdVCalcBlk, IdVHits, IdVCalcHits;
    public int GInCombat, DecActSeat, SSeat, SHp, SBlk, SEn, SArrSlots, SArrAvail, SMelody, SCardsPlayed;
    public int CZone, CSeat, CCnt, CId, CUpg, CEcost, CCflags, CHflags;
    public int VVid, VShown, VBase, VFlags, VTgt;
    public int CrKind, CrSeat, CrHp, CrHpDisp, CrBlk, CrAlive;
    public int PwPid, PwAmt, IntType, IntHits, IntDmg0, IntDmg1, IntDmg2, IntDmg3;
    public int RSeat, RZone, RRid, RCnt, RStatus, RFlags;
    public int PSeat, PZone, PPid, PFlags, ArrSeat, ArrStatus;
    public int TInc, TEdmg, TEblk, TLossNow;
    public int HandHid, ChoiceHid, CrHid, GlobHid;

    public required float[] CardTbl; // [NCardRows * 24]
    public required float[] HandInW, HandInB, HandOutW;
    public required float[] ChoiceInW, ChoiceInB, ChoiceOutW;
    public required float[] CrInW, CrInB, CrOutW;
    public required float[] GlobInW, GlobInB, GlobInOutW, GlobPostOutW;
}

public sealed partial class SpireNetModel
{
    private static FoolControlV1Data LoadFoolControlV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.GetBoolean();
        float[] T(string k) => tensors[k].Data;
        return new FoolControlV1Data
        {
            HasTurn = Gb(j, "has_turn"),
            NCardRows = Gi(j, "n_card_rows"),
            IdCChofirm = Gi(j, "id_c_chofirm"),
            IdCCholimbs = Gi(j, "id_c_cholimbs"),
            IdCChoki = Gi(j, "id_c_choki"),
            IdCBlossomShot = Gi(j, "id_c_blossom_shot"),
            IdCKirest = Gi(j, "id_c_kirest"),
            IdCWahblast = Gi(j, "id_c_wahblast"),
            IdCCoda = Gi(j, "id_c_coda"),
            IdCEpicRet = Gi(j, "id_c_epic_ret"),
            IdCHeavyShot = Gi(j, "id_c_heavy_shot"),
            IdPwAim = Gi(j, "id_pw_aim"),
            IdPwStretch = Gi(j, "id_pw_stretch"),
            IdPwSerrated = Gi(j, "id_pw_serrated"),
            IdPwImpaled = Gi(j, "id_pw_impaled"),
            IdPwHiddenRoots = Gi(j, "id_pw_hidden_roots"),
            IdPwEncore = Gi(j, "id_pw_encore"),
            IdPwMotif = Gi(j, "id_pw_motif"),
            IdPwArchery = Gi(j, "id_pw_archery"),
            IdPwChoBarbs = Gi(j, "id_pw_cho_barbs"),
            IdPwTune = Gi(j, "id_pw_tune"),
            IdPwViolentChord = Gi(j, "id_pw_violent_chord"),
            IdPwLostLute = Gi(j, "id_pw_lost_lute"),
            IdPwMythicForm = Gi(j, "id_pw_mythic_form"),
            IdPwEnnui = Gi(j, "id_pw_ennui"),
            IdPwRetainHand = Gi(j, "id_pw_retain_hand"),
            IdPwSteam = Gi(j, "id_pw_steam"),
            IdPwIntangible = Gi(j, "id_pw_intangible"),
            IdPwWithering = Gi(j, "id_pw_withering"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdPwRinging = Gi(j, "id_pw_ringing"),
            IdPwDisint = Gi(j, "id_pw_disint"),
            IdPwChains = Gi(j, "id_pw_chains"),
            IdRPenNib = Gi(j, "id_r_pen_nib"),
            IdRPocketwatch = Gi(j, "id_r_pocketwatch"),
            IdRVambrace = Gi(j, "id_r_vambrace"),
            IdRStatActive = Gi(j, "id_r_stat_active"),
            IdPPrecision = Gi(j, "id_p_precision"),
            IdArrAvail = Gi(j, "id_arr_avail"),
            IdArrAway = Gi(j, "id_arr_away"),
            IdIntAttack = Gi(j, "id_int_attack"),
            IdIntStun = Gi(j, "id_int_stun"),
            IdIntDeathblow = Gi(j, "id_int_deathblow"),
            IdHpInfNonum = Gi(j, "id_hp_inf_nonum"),
            IdVDmg = Gi(j, "id_v_dmg"),
            IdVCalcDmg = Gi(j, "id_v_calc_dmg"),
            IdVBlk = Gi(j, "id_v_blk"),
            IdVCalcBlk = Gi(j, "id_v_calc_blk"),
            IdVHits = Gi(j, "id_v_hits"),
            IdVCalcHits = Gi(j, "id_v_calc_hits"),
            GInCombat = Gi(j, "g_in_combat"),
            DecActSeat = Gi(j, "dec_act_seat"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SBlk = Gi(j, "s_blk"),
            SEn = Gi(j, "s_en"),
            SArrSlots = Gi(j, "s_arr_slots"),
            SArrAvail = Gi(j, "s_arr_avail"),
            SMelody = Gi(j, "s_melody"),
            SCardsPlayed = Gi(j, "s_cards_played"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CCnt = Gi(j, "c_cnt"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CHflags = Gi(j, "c_hflags"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VBase = Gi(j, "v_base"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrHp = Gi(j, "cr_hp"),
            CrHpDisp = Gi(j, "cr_hp_disp"),
            CrBlk = Gi(j, "cr_blk"),
            CrAlive = Gi(j, "cr_alive"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            IntType = Gi(j, "int_type"),
            IntHits = Gi(j, "int_hits"),
            IntDmg0 = Gi(j, "int_dmg0"),
            IntDmg1 = Gi(j, "int_dmg1"),
            IntDmg2 = Gi(j, "int_dmg2"),
            IntDmg3 = Gi(j, "int_dmg3"),
            RSeat = Gi(j, "r_seat"),
            RZone = Gi(j, "r_zone"),
            RRid = Gi(j, "r_rid"),
            RCnt = Gi(j, "r_cnt"),
            RStatus = Gi(j, "r_status"),
            RFlags = Gi(j, "r_flags"),
            PSeat = Gi(j, "p_seat"),
            PZone = Gi(j, "p_zone"),
            PPid = Gi(j, "p_pid"),
            PFlags = Gi(j, "p_flags"),
            ArrSeat = Gi(j, "arr_seat"),
            ArrStatus = Gi(j, "arr_status"),
            TInc = Gi(j, "t_inc"),
            TEdmg = Gi(j, "t_edmg"),
            TEblk = Gi(j, "t_eblk"),
            TLossNow = Gi(j, "t_loss_now"),
            HandHid = T("fool_control_v1.hand_in.bias").Length,
            ChoiceHid = T("fool_control_v1.choice_in.bias").Length,
            CrHid = T("fool_control_v1.cr_in.bias").Length,
            GlobHid = T("fool_control_v1.glob_in.bias").Length,
            CardTbl = decF32["fc1.card_tbl"],
            HandInW = T("fool_control_v1.hand_in.weight"),
            HandInB = T("fool_control_v1.hand_in.bias"),
            HandOutW = T("fool_control_v1.hand_out.weight"),
            ChoiceInW = T("fool_control_v1.choice_in.weight"),
            ChoiceInB = T("fool_control_v1.choice_in.bias"),
            ChoiceOutW = T("fool_control_v1.choice_out.weight"),
            CrInW = T("fool_control_v1.cr_in.weight"),
            CrInB = T("fool_control_v1.cr_in.bias"),
            CrOutW = T("fool_control_v1.cr_out.weight"),
            GlobInW = T("fool_control_v1.glob_in.weight"),
            GlobInB = T("fool_control_v1.glob_in.bias"),
            GlobInOutW = T("fool_control_v1.glob_in_out.weight"),
            GlobPostOutW = T("fool_control_v1.glob_post_out.weight"),
        };
    }

    private void ApplyFoolControlV1PostKid(
        SpireNetSample sample,
        float[] P_tok,
        ref float[]? fc1PostGlobal,
        float[] tmpD)
    {
        FoolControlV1Data fc = _foolControlV1!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0 || types[0] != EntGlobal || raw[fc.GInCombat] <= 0) return;

        int actSeat = 0;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision) actSeat += Math.Clamp((int)raw[t * W + fc.DecActSeat], 0, 3);
        }

        // SEAT, ARROW, CREATURE, RELIC, POTION scans
        float seatHp = 0f, seatBlk = 0f, seatEn = 0f, arrSlots = 0f, seatArrAvail = 0f;
        int melBits = 0, cardsPlayed = 0;
        float arrAvailTok = 0f, arrAwayTok = 0f, arrTotTok = 0f;
        float pCrHp = 0f, pCrBlk = 0f;
        byte[] tokRole = new byte[T]; // 1=actPlayer, 2=enemyActive
        bool penNib9 = false, hasPocketwatch = false, vambraceActive = false, hasPrecisionPot = false;

        for (int t = 0; t < T; t++)
        {
            int tp = types[t];
            int ro = t * W;
            if (tp == EntSeat && raw[ro + fc.SSeat] == actSeat)
            {
                seatHp += MathF.Max(0f, raw[ro + fc.SHp]);
                seatBlk += MathF.Max(0f, raw[ro + fc.SBlk]);
                seatEn += MathF.Max(0f, raw[ro + fc.SEn]);
                arrSlots += MathF.Max(0f, raw[ro + fc.SArrSlots]);
                seatArrAvail += MathF.Max(0f, raw[ro + fc.SArrAvail]);
                melBits += Math.Max(0, (int)raw[ro + fc.SMelody]);
                cardsPlayed += Math.Max(0, (int)raw[ro + fc.SCardsPlayed]);
            }
            else if (tp == EntArrow && raw[ro + fc.ArrSeat] == actSeat)
            {
                arrTotTok += 1f;
                int st = raw[ro + fc.ArrStatus];
                if (fc.IdArrAvail > 0 && st == fc.IdArrAvail) arrAvailTok += 1f;
                if (fc.IdArrAway > 0 && st == fc.IdArrAway) arrAwayTok += 1f;
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + fc.CrKind];
                if (ck == CreatureKindPlayer && raw[ro + fc.CrSeat] == actSeat)
                {
                    tokRole[t] = 1;
                    pCrHp += MathF.Max(0f, raw[ro + fc.CrHp]);
                    pCrBlk += MathF.Max(0f, raw[ro + fc.CrBlk]);
                }
                else if (ck == CreatureKindEnemy && raw[ro + fc.CrAlive] == 1)
                {
                    tokRole[t] = 2;
                }
            }
            else if (tp == EntRelic && raw[ro + fc.RZone] == ItemZoneOwned && raw[ro + fc.RSeat] == actSeat
                     && (raw[ro + fc.RFlags] & RelicFlagUsedUp) == 0)
            {
                int rid = raw[ro + fc.RRid];
                if (rid <= 0) continue;
                if (rid == fc.IdRPenNib && raw[ro + fc.RCnt] == 9) penNib9 = true;
                if (rid == fc.IdRPocketwatch) hasPocketwatch = true;
                if (rid == fc.IdRVambrace && ((fc.IdRStatActive > 0 && raw[ro + fc.RStatus] == fc.IdRStatActive)
                    || (raw[ro + fc.RFlags] & RelicFlagTriggerArmed) != 0)) vambraceActive = true;
            }
            else if (tp == EntPotion && raw[ro + fc.PZone] == ItemZoneOwned && raw[ro + fc.PSeat] == actSeat
                     && (raw[ro + fc.PFlags] & PotionFlagUsable) != 0 && fc.IdPPrecision > 0 && raw[ro + fc.PPid] == fc.IdPPrecision)
            {
                hasPrecisionPot = true;
            }
        }
        if (seatHp <= 0f) seatHp = pCrHp;
        if (pCrBlk > seatBlk) seatBlk = pCrBlk;
        float arrAvail = MathF.Max(seatArrAvail, arrAvailTok);
        melBits &= 7;
        bool playedWah = (melBits & 1) != 0, playedCho = ((melBits >> 1) & 1) != 0, playedKi = ((melBits >> 2) & 1) != 0;

        // INTENTS, TURN, POWERS, VARS
        float[,] crInt = new float[T, 3]; // stun, deathblow, deathblow_dmg
        float intentInc = 0f;
        bool hasTurn = false;
        float turnInc = 0f, turnEblk = 0f, turnLossNow = 0f;
        float[] pwP = new float[18];
        float[,] crPw = new float[T, 4]; // steam, intang, enrage, imp_rows
        float[] impMinHit = new float[T], wpMinTok = new float[T];
        Array.Fill(impMinHit, 999f);
        Array.Fill(wpMinTok, 999f);
        float[,] varTok = new float[T, 5]; // dmgS, dmgB, blkS, blkB, hitsS

        for (int r = 0; r < N; r++)
        {
            int tp = types[r];
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;

            if (tp == EntIntent && tokRole[own] == 2)
            {
                float dAct = actSeat == 0 ? raw[ro + fc.IntDmg0] : (actSeat == 1 ? raw[ro + fc.IntDmg1] : (actSeat == 2 ? raw[ro + fc.IntDmg2] : raw[ro + fc.IntDmg3]));
                float hits = MathF.Max(1f, raw[ro + fc.IntHits]);
                float tot = MathF.Max(0f, dAct) * hits;
                int it = raw[ro + fc.IntType];
                bool isStun = fc.IdIntStun > 0 && it == fc.IdIntStun;
                bool isDb = fc.IdIntDeathblow > 0 && it == fc.IdIntDeathblow;
                bool isAtk = (fc.IdIntAttack > 0 && it == fc.IdIntAttack) || isDb;
                if (isStun) crInt[own, 0] += 1f;
                if (isDb) { crInt[own, 1] += 1f; crInt[own, 2] += tot; }
                if (isAtk) intentInc += tot;
            }
            else if (fc.HasTurn && tp == EntTurn && tokRole[own] == 1)
            {
                hasTurn = true;
                turnInc += MathF.Max(0f, raw[ro + fc.TInc]) + MathF.Max(0f, raw[ro + fc.TEdmg]);
                turnEblk += MathF.Max(0f, raw[ro + fc.TEblk]);
                turnLossNow += MathF.Max(0f, raw[ro + fc.TLossNow]);
            }
            else if (tp == EntPower)
            {
                int pid = raw[ro + fc.PwPid];
                if (pid <= 0) continue;
                float amt = raw[ro + fc.PwAmt];
                float amtPos = MathF.Max(0f, amt);
                if (tokRole[own] == 1)
                {
                    if (pid == fc.IdPwAim) pwP[0] += amtPos;
                    if (pid == fc.IdPwStretch) pwP[1] += amtPos;
                    if (pid == fc.IdPwSerrated) pwP[2] += amtPos;
                    if (pid == fc.IdPwHiddenRoots) pwP[3] += amtPos;
                    if (pid == fc.IdPwEncore) { pwP[4] += amtPos; pwP[5] += 1f; }
                    if (pid == fc.IdPwMotif) pwP[6] += amtPos;
                    if (pid == fc.IdPwArchery) pwP[7] += amtPos;
                    if (pid == fc.IdPwChoBarbs) pwP[8] += amtPos;
                    if (pid == fc.IdPwTune) pwP[9] += amtPos;
                    if (pid == fc.IdPwViolentChord) pwP[10] += amtPos;
                    if (pid == fc.IdPwLostLute) pwP[11] += amtPos;
                    if (pid == fc.IdPwMythicForm) pwP[12] += amtPos;
                    if (pid == fc.IdPwEnnui) pwP[13] += amtPos;
                    if (pid == fc.IdPwRetainHand) pwP[14] += amtPos;
                    if (pid == fc.IdPwRinging) pwP[15] += 1f;
                    if (pid == fc.IdPwDisint) pwP[16] += amtPos;
                    if (pid == fc.IdPwChains) pwP[17] += amtPos;
                }
                else if (tokRole[own] == 2)
                {
                    if (pid == fc.IdPwSteam) crPw[own, 0] += amtPos;
                    if (pid == fc.IdPwIntangible) crPw[own, 1] += MathF.Max(1f, amtPos);
                    if (pid == fc.IdPwEnrage) crPw[own, 2] += amtPos;
                    int r1 = rel[r * 3 + 1];
                    bool appOk = r1 < 0 || r1 >= T || tokRole[r1] == 1;
                    if (pid == fc.IdPwImpaled && appOk)
                    {
                        crPw[own, 3] += 1f;
                        if (amtPos < impMinHit[own]) impMinHit[own] = amtPos;
                    }
                    if (pid == fc.IdPwWithering && amt > 0f && amt < wpMinTok[own]) wpMinTok[own] = amt;
                }
            }
            else if (tp == EntVar && (raw[ro + fc.VFlags] & VarFlagEnchantment) == 0 && raw[ro + fc.VTgt] < 0)
            {
                int vid = raw[ro + fc.VVid];
                if (vid <= 0) continue;
                float shv = MathF.Max(0f, raw[ro + fc.VShown]);
                float bv = MathF.Max(0f, raw[ro + fc.VBase]);
                if (vid == fc.IdVDmg || vid == fc.IdVCalcDmg)
                {
                    if (shv > varTok[own, 0]) varTok[own, 0] = shv;
                    if (bv > varTok[own, 1]) varTok[own, 1] = bv;
                }
                if (vid == fc.IdVBlk || vid == fc.IdVCalcBlk)
                {
                    if (shv > varTok[own, 2]) varTok[own, 2] = shv;
                    if (bv > varTok[own, 3]) varTok[own, 3] = bv;
                }
                if (vid == fc.IdVHits || vid == fc.IdVCalcHits)
                {
                    if (shv > varTok[own, 4]) varTok[own, 4] = shv;
                }
            }
        }

        float incDmg = hasTurn ? turnInc : intentInc;
        float effCurBlk = hasTurn ? (seatBlk + turnEblk) : seatBlk;
        bool fullBlocked = hasTurn ? (turnLossNow <= 0f) : (effCurBlk >= incDmg);
        float aim = pwP[0], stretch = pwP[1], serrated = pwP[2];
        bool encoreRemIs1 = pwP[5] > 0.5f && pwP[4] > 0.5f && pwP[4] <= 1.5f;

        // Enemy aggregates
        int nAliveEnemies = 0, nIntang = 0, nImpaled = 0;
        bool anyImpHit1 = false, wpIs1 = false, anyEnrage = false, anyAboutToBlow = false;
        float steamMax = 0f;
        for (int t = 0; t < T; t++)
        {
            if (tokRole[t] != 2) continue;
            nAliveEnemies++;
            int ro = t * W;
            float hp = raw[ro + fc.CrHp];
            int hpDisp = raw[ro + fc.CrHpDisp];
            if (crPw[t, 1] > 0.5f) nIntang++;
            if (crPw[t, 2] > 0.5f) anyEnrage = true;
            if (impMinHit[t] < 900f) { nImpaled++; if (impMinHit[t] <= 1.5f) anyImpHit1 = true; }
            if (wpMinTok[t] < 900f && wpMinTok[t] > 0.5f && wpMinTok[t] <= 1.5f) wpIs1 = true;
            bool atb = hp < 0f || (fc.IdHpInfNonum > 0 && hpDisp == fc.IdHpInfNonum)
                || (crPw[t, 0] > 0f && (crInt[t, 0] > 0.5f || crInt[t, 1] > 0.5f));
            if (atb) anyAboutToBlow = true;
            float seff = (atb && crInt[t, 1] > 0.5f) ? MathF.Max(crPw[t, 0], crInt[t, 2]) : crPw[t, 0];
            if (seff > steamMax) steamMax = seff;
        }
        bool allEnemiesIntang = nAliveEnemies > 0 && nIntang >= nAliveEnemies;

        // Cards prepass
        bool arrGe1 = arrAvail >= 0.5f, arrEq0 = !arrGe1, arrEq1 = arrAvail >= 0.5f && arrAvail <= 1.5f;
        bool hasChofirm = false, hasWahKi = false, hasWahCho = false, hasChoKi = false, has2xBlk = false, hasChoki = false;
        bool hasStretchGen = false, hasAimGen = false, hasLiveShoot = false, hasImpPayoff = false, hasDislodge = false;
        bool hasLiveAtk = false, hasNewMel = false, hasSadPayoff = false, has0eDraw = false, hasEpicRet = false;
        bool anyDeadShootHand = false, anyShootSeen = false;
        float nSadnessHand = 0f, nHandCards = 0f, maxHandAtkDmg = 0f;

        void EvalCard(int t, out bool isHand, out bool isChoice, out bool canPlay, out int cid, out int csOff,
            out float ecost, out bool isX, out bool isAtk, out bool isSkill, out bool gainsBlk, out bool isBasic,
            out bool isShoot, out bool isChofirm, out bool isCholimbs, out bool isChoki, out bool is2xBlk,
            out bool isImpWhiff, out bool isDislodgeAll, out bool isImpPayoff, out bool isStretchGen, out bool isAimGen,
            out bool isMelScalerBase, out bool isSadGen, out bool isSadPayoff, out bool isSadness, out bool isUncondDraw,
            out bool addsNewMel, out float blkBase, out float blkShown, out float effDmg, out bool isDeadShoot0Arr, out bool is0eDrawPlay)
        {
            int ro = t * W;
            int zone = raw[ro + fc.CZone], seat = raw[ro + fc.CSeat];
            isHand = zone == ZoneHand && seat == actSeat;
            isChoice = zone == ZoneChoice && (seat == actSeat || seat < 0);
            canPlay = isHand && (raw[ro + fc.CHflags] & HandFlagCanPlay) != 0;
            cid = Math.Clamp((int)raw[ro + fc.CId], 0, fc.NCardRows - 1);
            csOff = cid * 24;
            bool upg = raw[ro + fc.CUpg] > 0;
            ecost = raw[ro + fc.CEcost];
            isX = (raw[ro + fc.CCflags] & CostFlagCostsX) != 0;

            isAtk = fc.CardTbl[csOff + 0] > 0.5f;
            isSkill = fc.CardTbl[csOff + 1] > 0.5f;
            isBasic = fc.CardTbl[csOff + 3] > 0.5f;
            isShoot = fc.CardTbl[csOff + 4] > 0.5f;
            int cMel = (fc.CardTbl[csOff + 5] > 0.5f ? 1 : 0) | (fc.CardTbl[csOff + 6] > 0.5f ? 2 : 0) | (fc.CardTbl[csOff + 7] > 0.5f ? 4 : 0);
            addsNewMel = (cMel & (~melBits & 7)) != 0;
            isImpWhiff = fc.CardTbl[csOff + 8] > 0.5f;
            isDislodgeAll = fc.CardTbl[csOff + 9] > 0.5f;
            isImpPayoff = fc.CardTbl[csOff + 10] > 0.5f;
            isStretchGen = fc.CardTbl[csOff + 11] > 0.5f;
            isAimGen = fc.CardTbl[csOff + 12] > 0.5f;
            isMelScalerBase = fc.CardTbl[csOff + 13] > 0.5f;
            isSadGen = fc.CardTbl[csOff + 14] > 0.5f;
            isSadPayoff = fc.CardTbl[csOff + 15] > 0.5f;
            isSadness = fc.CardTbl[csOff + 16] > 0.5f;
            isUncondDraw = fc.CardTbl[csOff + 17] > 0.5f;

            isChofirm = fc.IdCChofirm > 0 && cid == fc.IdCChofirm;
            isCholimbs = fc.IdCCholimbs > 0 && cid == fc.IdCCholimbs;
            isChoki = fc.IdCChoki > 0 && cid == fc.IdCChoki;
            is2xBlk = (isChofirm && arrGe1) || isCholimbs;

            float catDmg = fc.CardTbl[csOff + (upg ? 19 : 18)];
            float catBlk = fc.CardTbl[csOff + (upg ? 21 : 20)];
            float catHits = MathF.Max(1f, fc.CardTbl[csOff + (upg ? 23 : 22)]);
            float dmgBase = varTok[t, 1] > 0f ? varTok[t, 1] : catDmg;
            float dmgShown = varTok[t, 0] > 0f ? varTok[t, 0] : dmgBase;
            blkBase = varTok[t, 3] > 0f ? varTok[t, 3] : catBlk;
            blkShown = varTok[t, 2] > 0f ? varTok[t, 2] : blkBase;
            float hits = MathF.Max(1f, varTok[t, 4] > 0f ? varTok[t, 4] : catHits);
            gainsBlk = fc.CardTbl[csOff + 2] > 0.5f || blkShown > 0f || blkBase > 0f;

            float aimMult = (fc.IdCHeavyShot > 0 && cid == fc.IdCHeavyShot) ? 3f : 1f;
            float dmgPlusAim = isShoot ? (dmgShown > dmgBase + 0.5f ? dmgShown : dmgBase + aim * aimMult) : dmgShown;
            effDmg = isAtk ? dmgPlusAim * hits : 0f;
            isDeadShoot0Arr = isShoot && canPlay && arrEq0;
            is0eDrawPlay = canPlay && isUncondDraw && ecost == 0f && !isX;
        }

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            EvalCard(t, out bool isHand, out bool isChoice, out bool canPlay, out int cid, out int csOff,
                out _, out bool isX, out bool isAtk, out _, out _, out _,
                out bool isShoot, out bool isChofirm, out _, out bool isChoki, out bool is2xBlk,
                out _, out bool isDislodgeAll, out bool isImpPayoff, out bool isStretchGen, out bool isAimGen,
                out _, out _, out bool isSadPayoff, out bool isSadness, out _,
                out bool addsNewMel, out _, out _, out float effDmg, out bool isDeadShoot0Arr, out bool is0eDrawPlay);
            if (!isHand && !isChoice) continue;
            if (isShoot) anyShootSeen = true;
            if (isHand)
            {
                float cnt = MathF.Max(1f, raw[t * W + fc.CCnt]);
                nHandCards += cnt;
                if (isSadness) nSadnessHand += cnt;
                if (isDeadShoot0Arr) anyDeadShootHand = true;
            }
            if (!canPlay) continue;
            bool isWah = fc.CardTbl[csOff + 5] > 0.5f, isCho = fc.CardTbl[csOff + 6] > 0.5f, isKi = fc.CardTbl[csOff + 7] > 0.5f;
            bool isBlossom = fc.IdCBlossomShot > 0 && cid == fc.IdCBlossomShot;
            bool isEpicRet = fc.IdCEpicRet > 0 && cid == fc.IdCEpicRet;
            if (isChofirm) hasChofirm = true;
            if (isWah || isKi) hasWahKi = true;
            if (isWah || isCho) hasWahCho = true;
            if (isCho || isKi) hasChoKi = true;
            if (is2xBlk) has2xBlk = true;
            if (isChoki) hasChoki = true;
            if (isStretchGen || (isBlossom && arrGe1)) hasStretchGen = true;
            if (isAimGen && (!isX || seatEn > 0.5f)) hasAimGen = true;
            if (isShoot && arrGe1) hasLiveShoot = true;
            if (isImpPayoff) hasImpPayoff = true;
            if (isDislodgeAll) hasDislodge = true;
            if (isAtk && !(isShoot && arrEq0)) hasLiveAtk = true;
            if (addsNewMel) hasNewMel = true;
            if (isSadPayoff) hasSadPayoff = true;
            if (is0eDrawPlay) has0eDraw = true;
            if (isEpicRet) hasEpicRet = true;
            if (isAtk && effDmg > maxHandAtkDmg) maxHandAtkDmg = effDmg;
        }

        bool hasArrowSys = arrSlots > 0.5f || arrTotTok > 0.5f || anyShootSeen;
        bool canDislodgeNow = nImpaled > 0 && (hasDislodge || (anyImpHit1 && hasLiveAtk));

        // Branches 1 & 2: Hand (28) & Choice (14)
        float[] hIn = new float[28], hLn = new float[28], hHid = new float[fc.HandHid];
        float[] chIn = new float[14], chLn = new float[14], chHid = new float[fc.ChoiceHid];
        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            EvalCard(t, out bool isHand, out bool isChoice, out bool canPlay, out int cid, out _,
                out float ecost, out bool isX, out bool isAtk, out bool isSkill, out bool gainsBlk, out bool isBasic,
                out bool isShoot, out bool isChofirm, out bool isCholimbs, out bool isChoki, out bool is2xBlk,
                out bool isImpWhiff, out bool isDislodgeAll, out bool isImpPayoff, out _, out _,
                out bool isMelScalerBase, out bool isSadGen, out _, out bool isSadness, out bool isUncondDraw,
                out bool addsNewMel, out float blkBase, out float blkShown, out float effDmg, out bool isDeadShoot0Arr, out bool is0eDrawPlay);

            if (isHand)
            {
                bool isKirest = fc.IdCKirest > 0 && cid == fc.IdCKirest;
                bool isWahblast = fc.IdCWahblast > 0 && cid == fc.IdCWahblast;
                bool isCoda = fc.IdCCoda > 0 && cid == fc.IdCCoda;
                bool isEpicRet = fc.IdCEpicRet > 0 && cid == fc.IdCEpicRet;
                bool isDeadImpWhiff = isImpWhiff && canPlay && nImpaled == 0;
                bool is1xBlk = gainsBlk && !is2xBlk && !isChoki;

                hIn[0] = isDeadShoot0Arr ? 1f : 0f;
                hIn[1] = isDeadImpWhiff ? 1f : 0f;
                hIn[2] = (isShoot && canPlay && ecost == 0f && !isX && arrGe1) ? 1f : 0f;
                hIn[3] = (isShoot && arrEq1 && hasChofirm) ? 1f : 0f;
                hIn[4] = (isChofirm && arrGe1) ? 1f : 0f;
                hIn[5] = (isCholimbs && ecost > 0f && !(playedWah || playedKi) && hasWahKi) ? 1f : 0f;
                hIn[6] = (is2xBlk && stretch > 0f) ? 1f : 0f;
                hIn[7] = (isChoki && stretch > 0f) ? 1f : 0f;
                hIn[8] = (is1xBlk && stretch > 0f && (has2xBlk || hasChoki)) ? 1f : 0f;
                hIn[9] = gainsBlk ? (Symlog(stretch) * (is2xBlk ? 2f : 1f)) : 0f;
                hIn[10] = (gainsBlk && hasStretchGen) ? 1f : 0f;
                hIn[11] = (isShoot && arrGe1 && (hasAimGen || hasPrecisionPot)) ? 1f : 0f;
                hIn[12] = (isAtk && !isShoot && serrated > 0f && nImpaled == 0 && hasLiveShoot) ? 1f : 0f;
                hIn[13] = (isImpPayoff && nImpaled == 0 && hasLiveShoot) ? 1f : 0f;
                hIn[14] = (isDislodgeAll && nImpaled == 1 && hasImpPayoff) ? 1f : 0f;
                hIn[15] = ((isMelScalerBase || (isCoda && ecost > 0f)) && hasNewMel) ? 1f : 0f;
                hIn[16] = ((isKirest && !(playedWah || playedCho) && hasWahCho) || (isWahblast && !(playedCho || playedKi) && hasChoKi)) ? 1f : 0f;
                hIn[17] = isSadGen ? (Math.Clamp((nSadnessHand + 2f) * 0.1f, 0f, 1f) * (hasSadPayoff ? 0f : 1f)) : 0f;
                hIn[18] = is0eDrawPlay ? 1f : 0f;
                hIn[19] = (isBasic && has0eDraw) ? 1f : 0f;
                hIn[20] = (wpIs1 && (isDeadShoot0Arr || isDeadImpWhiff || (isSkill && fullBlocked))) ? 1f : 0f;
                hIn[21] = (penNib9 && isAtk && canPlay) ? (Symlog(effDmg) - Symlog(maxHandAtkDmg)) : 0f;
                hIn[22] = (penNib9 && isAtk && allEnemiesIntang) ? 1f : 0f;
                hIn[23] = (vambraceActive && gainsBlk) ? (is2xBlk ? 2f : 1f) : 0f;
                hIn[24] = (encoreRemIs1 && canPlay) ? 1f : 0f;
                hIn[25] = (isEpicRet && anyImpHit1) ? 1f : 0f;
                hIn[26] = (isSkill && anyEnrage && ecost > 0f && incDmg <= 0.5f) ? 1f : 0f;
                hIn[27] = (hasPocketwatch && cardsPlayed == 3) ? 1f : 0f;

                float absSum = 0f;
                for (int i = 0; i < 28; i++) absSum += MathF.Abs(hIn[i]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(hIn, hLn);
                    LinearInto(hLn, fc.HandInW, fc.HandInB, hHid, 28, fc.HandHid);
                    GeluTanhInPlace(hHid);
                    LinearNoBiasInto(hHid, fc.HandOutW, tmpD, fc.HandHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
            if (isChoice)
            {
                bool isEpicRet = fc.IdCEpicRet > 0 && cid == fc.IdCEpicRet;
                bool arrReady = arrGe1 || canDislodgeNow;
                float blkSingle = blkShown > blkBase + 0.5f ? blkShown : blkBase + stretch;
                float blkMult = ((isChofirm && arrReady) || isCholimbs) ? 2f : 1f;
                float effBlk = gainsBlk ? blkSingle * blkMult : 0f;

                chIn[0] = (isShoot && arrReady) ? 1f : 0f;
                chIn[1] = (isShoot && !arrReady) ? 1f : 0f;
                chIn[2] = ((isDislodgeAll || (isEpicRet && anyImpHit1)) && nImpaled > 0) ? 1f : 0f;
                chIn[3] = isSadness ? 1f : 0f;
                chIn[4] = Symlog(effBlk);
                chIn[5] = (gainsBlk && incDmg > effCurBlk && effCurBlk + effBlk >= incDmg) ? 1f : 0f;
                chIn[6] = (ecost >= 0f && ecost <= seatEn) ? 1f : 0f;
                chIn[7] = (isChoki && stretch > 0f) ? 1f : 0f;
                chIn[8] = addsNewMel ? 1f : 0f;
                chIn[9] = (isShoot && aim > 0f) ? 1f : 0f;
                chIn[10] = (isImpPayoff && nImpaled > 0) ? 1f : 0f;
                chIn[11] = (isUncondDraw && ecost == 0f && !isX) ? 1f : 0f;
                chIn[12] = Symlog(effDmg);
                chIn[13] = isBasic ? 1f : 0f;

                float absSum = 0f;
                for (int i = 0; i < 14; i++) absSum += MathF.Abs(chIn[i]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(chIn, chLn);
                    LinearInto(chLn, fc.ChoiceInW, fc.ChoiceInB, chHid, 14, fc.ChoiceHid);
                    GeluTanhInPlace(chHid);
                    LinearNoBiasInto(chHid, fc.ChoiceOutW, tmpD, fc.ChoiceHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }

        // Branch 3: Enemy CREATURE (10 dims)
        float[] cIn = new float[10], cLn = new float[10], cHid = new float[fc.CrHid];
        for (int t = 0; t < T; t++)
        {
            if (tokRole[t] != 2) continue;
            int ro = t * W;
            float hp = raw[ro + fc.CrHp];
            int hpDisp = raw[ro + fc.CrHpDisp];
            bool atb = hp < 0f || (fc.IdHpInfNonum > 0 && hpDisp == fc.IdHpInfNonum)
                || (crPw[t, 0] > 0f && (crInt[t, 0] > 0.5f || crInt[t, 1] > 0.5f));
            float seff = (atb && crInt[t, 1] > 0.5f) ? MathF.Max(crPw[t, 0], crInt[t, 2]) : crPw[t, 0];
            bool isImp = impMinHit[t] < 900f;
            float wpAmt = wpMinTok[t] < 900f ? wpMinTok[t] : 0f;
            float impArr = isImp ? (nImpaled <= 1 ? MathF.Max(crPw[t, 3], arrAwayTok) : crPw[t, 3]) : 0f;

            cIn[0] = atb ? 1f : 0f;
            cIn[1] = Symlog(seff);
            cIn[2] = (seff > 0f && seff >= seatHp + effCurBlk) ? 1f : 0f;
            cIn[3] = crPw[t, 1] > 0.5f ? 1f : 0f;
            cIn[4] = (wpAmt > 0.5f && wpAmt <= 1.5f) ? 1f : 0f;
            cIn[5] = Symlog(wpAmt);
            cIn[6] = crPw[t, 2] > 0.5f ? 1f : 0f;
            cIn[7] = impArr * 0.5f;
            cIn[8] = (isImp && impMinHit[t] <= 1.5f && hasEpicRet) ? 1f : 0f;
            cIn[9] = (isImp && serrated > 0f) ? 1f : 0f;

            float absSum = 0f;
            for (int i = 0; i < 10; i++) absSum += MathF.Abs(cIn[i]);
            if (absSum <= 0f) continue;

            LayerNormNoAffine(cIn, cLn);
            LinearInto(cLn, fc.CrInW, fc.CrInB, cHid, 10, fc.CrHid);
            GeluTanhInPlace(cHid);
            LinearNoBiasInto(cHid, fc.CrOutW, tmpD, fc.CrHid, d);
            AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
        }

        // Branch 4: GLOBAL (28 dims -> pre & post)
        float[] gIn =
        {
            Symlog(pwP[3]), Symlog(pwP[4]), Symlog(pwP[6]), Symlog(pwP[7]), Symlog(pwP[8]),
            Symlog(pwP[9]), Symlog(pwP[10]), Symlog(pwP[11]), Symlog(pwP[12]), Symlog(pwP[13]),
            Symlog(pwP[14]), playedWah ? 1f : 0f, playedCho ? 1f : 0f, playedKi ? 1f : 0f,
            (hasArrowSys && arrEq0) ? 1f : 0f, canDislodgeNow ? 1f : 0f,
            Math.Clamp(nSadnessHand * 0.1f, 0f, 1f), Math.Clamp(nHandCards * 0.1f, 0f, 1f),
            hasPrecisionPot ? 1f : 0f, has2xBlk ? 1f : 0f, anyDeadShootHand ? 1f : 0f,
            wpIs1 ? 1f : 0f, Symlog(steamMax), anyAboutToBlow ? 1f : 0f,
            pwP[15] > 0.5f ? 1f : 0f, Symlog(pwP[16]), Symlog(pwP[17]), penNib9 ? 1f : 0f,
        };
        float gAbs = 0f;
        for (int i = 0; i < 28; i++) gAbs += MathF.Abs(gIn[i]);
        if (gAbs > 0f)
        {
            float[] gLn = new float[28], gHid = new float[fc.GlobHid];
            LayerNormNoAffine(gIn, gLn);
            LinearInto(gLn, fc.GlobInW, fc.GlobInB, gHid, 28, fc.GlobHid);
            GeluTanhInPlace(gHid);
            LinearNoBiasInto(gHid, fc.GlobInOutW, tmpD, fc.GlobHid, d);
            AddInPlace(P_tok.AsSpan(0, d), tmpD, d);
            fc1PostGlobal ??= new float[d];
            LinearNoBiasInto(gHid, fc.GlobPostOutW, tmpD, fc.GlobHid, d);
            AddInPlace(fc1PostGlobal, tmpD, d);
        }
    }
}
