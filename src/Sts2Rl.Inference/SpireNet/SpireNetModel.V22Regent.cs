using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class RegentControlV1Data
{
    public int NCardRows, NPromptRows;
    public int IdSb, IdConqueror, IdSummonForth, IdParryCard, IdSeekingEdgeCard, IdSwordSageCard, IdFurnaceCard;
    public int IdTheSmith, IdBeatIntoShape, IdSupermassive, IdRadiate, IdStardust, IdRoyalGamble, IdAlignment;
    public int IdKnockoutBlow, IdBlackHoleCard, IdChildStarsCard, IdSealedThroneCard, IdArsenalCard, IdPillarCrCard;
    public int IdWither, IdDisintegrationCard, IdSlothCard, IdMindRotCard, IdWasteAwayCard;
    public int IdPwBlackHole, IdPwChildStars, IdPwSealedThrone, IdPwParry, IdPwSeekingEdge, IdPwSwordSage;
    public int IdPwArsenal, IdPwPillarCr, IdPwConqueror, IdPwVuln, IdPwEnrage, IdPwWithering;
    public int IdPwDisintegration, IdPwSloth, IdPwMindRot, IdPwWasteAway;
    public int IdRelGalacticDust, IdRelMiniRegent, IdRelRegalite;
    public int ModKd, ModQueen, ModAmalgam, IdVarDamage, IdVarHits, IdVarCalcForge, IdVarCalcDmg;
    public int GInCombat, GRound, DecActSeat, DecPromptKey;
    public int SSeat, SHp, SMaxHp, SEnergy, SStars, SCardsPlayed, SStarsGained;
    public int CZone, CSeat, CId, CUpg, CEcost, CCflags, CScost, CReplay, CHflags;
    public int CrKind, CrSeat, CrModel, CrHp, CrBlock, CrAlive, CrHit;
    public int PwPid, PwAmt, RSeat, RZone, RRid, RCnt, RFlags, VVid, VShown, VFlags, VTgt;
    public int HandHid, ChoiceHid, CrHid;

    public required float[] CardStarGain, CardForgeAmt, CardCreatesCnt, CardEnergyGain; // [NCardRows * 2]
    public required byte[] CardIsSkill, CardIsStatus, CardIsCurse, CardIsBasic, CardIsSingleTgtAtk, CardIsDraw, CardIsEnergyRelief, CardIsFutureStar;
    public required float[] PromptPolarity; // [NPromptRows]
    public required float[] HandInW, HandInB, HandOutW;
    public required float[] ChoiceInW, ChoiceInB, ChoiceOutW;
    public required float[] CrInW, CrInB, CrOutW;
}

public sealed partial class SpireNetModel
{
    private static RegentControlV1Data LoadRegentControlV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;
        return new RegentControlV1Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            NPromptRows = Gi(j, "n_prompt_rows"),
            IdSb = Gi(j, "id_sb"),
            IdConqueror = Gi(j, "id_conqueror"),
            IdSummonForth = Gi(j, "id_summon_forth"),
            IdParryCard = Gi(j, "id_parry_card"),
            IdSeekingEdgeCard = Gi(j, "id_seeking_edge_card"),
            IdSwordSageCard = Gi(j, "id_sword_sage_card"),
            IdFurnaceCard = Gi(j, "id_furnace_card"),
            IdTheSmith = Gi(j, "id_the_smith"),
            IdBeatIntoShape = Gi(j, "id_beat_into_shape"),
            IdSupermassive = Gi(j, "id_supermassive"),
            IdRadiate = Gi(j, "id_radiate"),
            IdStardust = Gi(j, "id_stardust"),
            IdRoyalGamble = Gi(j, "id_royal_gamble"),
            IdAlignment = Gi(j, "id_alignment"),
            IdKnockoutBlow = Gi(j, "id_knockout_blow"),
            IdBlackHoleCard = Gi(j, "id_black_hole_card"),
            IdChildStarsCard = Gi(j, "id_child_stars_card"),
            IdSealedThroneCard = Gi(j, "id_sealed_throne_card"),
            IdArsenalCard = Gi(j, "id_arsenal_card"),
            IdPillarCrCard = Gi(j, "id_pillar_cr_card"),
            IdWither = Gi(j, "id_wither"),
            IdDisintegrationCard = Gi(j, "id_disintegration_card"),
            IdSlothCard = Gi(j, "id_sloth_card"),
            IdMindRotCard = Gi(j, "id_mind_rot_card"),
            IdWasteAwayCard = Gi(j, "id_waste_away_card"),
            IdPwBlackHole = Gi(j, "id_pw_black_hole"),
            IdPwChildStars = Gi(j, "id_pw_child_stars"),
            IdPwSealedThrone = Gi(j, "id_pw_sealed_throne"),
            IdPwParry = Gi(j, "id_pw_parry"),
            IdPwSeekingEdge = Gi(j, "id_pw_seeking_edge"),
            IdPwSwordSage = Gi(j, "id_pw_sword_sage"),
            IdPwArsenal = Gi(j, "id_pw_arsenal"),
            IdPwPillarCr = Gi(j, "id_pw_pillar_cr"),
            IdPwConqueror = Gi(j, "id_pw_conqueror"),
            IdPwVuln = Gi(j, "id_pw_vuln"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdPwWithering = Gi(j, "id_pw_withering"),
            IdPwDisintegration = Gi(j, "id_pw_disintegration"),
            IdPwSloth = Gi(j, "id_pw_sloth"),
            IdPwMindRot = Gi(j, "id_pw_mind_rot"),
            IdPwWasteAway = Gi(j, "id_pw_waste_away"),
            IdRelGalacticDust = Gi(j, "id_rel_galactic_dust"),
            IdRelMiniRegent = Gi(j, "id_rel_mini_regent"),
            IdRelRegalite = Gi(j, "id_rel_regalite"),
            ModKd = Gi(j, "mod_kd"),
            ModQueen = Gi(j, "mod_queen"),
            ModAmalgam = Gi(j, "mod_amalgam"),
            IdVarDamage = Gi(j, "id_var_damage"),
            IdVarHits = Gi(j, "id_var_hits"),
            IdVarCalcForge = Gi(j, "id_var_calc_forge"),
            IdVarCalcDmg = Gi(j, "id_var_calc_dmg"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            DecActSeat = Gi(j, "dec_act_seat"),
            DecPromptKey = Gi(j, "dec_prompt_key"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SMaxHp = Gi(j, "s_max_hp"),
            SEnergy = Gi(j, "s_energy"),
            SStars = Gi(j, "s_stars"),
            SCardsPlayed = Gi(j, "s_cards_played"),
            SStarsGained = Gi(j, "s_stars_gained"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CScost = Gi(j, "c_scost"),
            CReplay = Gi(j, "c_replay"),
            CHflags = Gi(j, "c_hflags"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrBlock = Gi(j, "cr_block"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            RSeat = Gi(j, "r_seat"),
            RZone = Gi(j, "r_zone"),
            RRid = Gi(j, "r_rid"),
            RCnt = Gi(j, "r_cnt"),
            RFlags = Gi(j, "r_flags"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            HandHid = T("regent_control_v1.hand_in.bias").Length,
            ChoiceHid = T("regent_control_v1.choice_in.bias").Length,
            CrHid = T("regent_control_v1.cr_in.bias").Length,
            CardStarGain = decF32["rc1.card_star_gain"],
            CardForgeAmt = decF32["rc1.card_forge_amt"],
            CardCreatesCnt = decF32["rc1.card_creates_cnt"],
            CardEnergyGain = decF32["rc1.card_energy_gain"],
            CardIsSkill = decU8["rc1.card_is_skill"],
            CardIsStatus = decU8["rc1.card_is_status"],
            CardIsCurse = decU8["rc1.card_is_curse"],
            CardIsBasic = decU8["rc1.card_is_basic"],
            CardIsSingleTgtAtk = decU8["rc1.card_is_single_tgt_atk"],
            CardIsDraw = decU8["rc1.card_is_draw"],
            CardIsEnergyRelief = decU8["rc1.card_is_energy_relief"],
            CardIsFutureStar = decU8["rc1.card_is_future_star"],
            PromptPolarity = decF32["rc1.prompt_polarity"],
            HandInW = T("regent_control_v1.hand_in.weight"),
            HandInB = T("regent_control_v1.hand_in.bias"),
            HandOutW = T("regent_control_v1.hand_out.weight"),
            ChoiceInW = T("regent_control_v1.choice_in.weight"),
            ChoiceInB = T("regent_control_v1.choice_in.bias"),
            ChoiceOutW = T("regent_control_v1.choice_out.weight"),
            CrInW = T("regent_control_v1.cr_in.weight"),
            CrInB = T("regent_control_v1.cr_in.bias"),
            CrOutW = T("regent_control_v1.cr_out.weight"),
        };
    }

    private void ApplyRegentControlV1PostKid(SpireNetSample sample, float[] P_tok, float[] tmpD)
    {
        RegentControlV1Data rc = _regentControlV1!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0 || types[0] != EntGlobal || raw[rc.GInCombat] != 1) return;

        float combatRound = MathF.Max(1f, raw[rc.GRound]);
        int actSeat = 0, promptKey = 0;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[t * W + rc.DecActSeat], 0, 3);
                promptKey += Math.Max(0, (int)raw[t * W + rc.DecPromptKey]);
            }
        }
        promptKey = Math.Clamp(promptKey, 0, rc.NPromptRows - 1);

        // SEAT, CREATURES, RELICS
        float curEnergy = 0f, curStars = 0f, starsGainedTurn = 0f, cardsPlayedTurn = 0f, seatHp = 0f, seatMaxHp = 1f;
        bool[] tokIsActPlayer = new bool[T], tokIsFoeAlive = new bool[T];
        int nAliveFoes = 0;
        bool hasKd = false, hasQueen = false, hasAmalgam = false;
        float weakestFoeEhp = 1e9f, maxFoeEhp = 0f;
        bool hasGd = false, hasMiniRegent = false, hasRegalite = false;
        float gdCtr = 0f;

        for (int t = 0; t < T; t++)
        {
            int tp = types[t];
            int ro = t * W;
            if (tp == EntSeat && raw[ro + rc.SSeat] == actSeat)
            {
                curEnergy += MathF.Max(0f, raw[ro + rc.SEnergy]);
                curStars += MathF.Max(0f, raw[ro + rc.SStars]);
                starsGainedTurn += MathF.Max(0f, raw[ro + rc.SStarsGained]);
                cardsPlayedTurn += MathF.Max(0f, raw[ro + rc.SCardsPlayed]);
                seatHp += MathF.Max(0f, raw[ro + rc.SHp]);
                seatMaxHp = MathF.Max(1f, raw[ro + rc.SMaxHp]);
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + rc.CrKind];
                if (ck == CreatureKindPlayer && raw[ro + rc.CrSeat] == actSeat) tokIsActPlayer[t] = true;
                else if (ck == CreatureKindEnemy && raw[ro + rc.CrAlive] == 1 && raw[ro + rc.CrHit] == 1 && raw[ro + rc.CrHp] > 0)
                {
                    tokIsFoeAlive[t] = true;
                    nAliveFoes++;
                    int cm = raw[ro + rc.CrModel];
                    if (rc.ModKd > 0 && cm == rc.ModKd) hasKd = true;
                    if (rc.ModQueen > 0 && cm == rc.ModQueen) hasQueen = true;
                    if (rc.ModAmalgam > 0 && cm == rc.ModAmalgam) hasAmalgam = true;
                    float ehp = raw[ro + rc.CrHp] + MathF.Max(0f, raw[ro + rc.CrBlock]);
                    if (ehp < weakestFoeEhp) weakestFoeEhp = ehp;
                    if (ehp > maxFoeEhp) maxFoeEhp = ehp;
                }
            }
            else if (tp == EntRelic && raw[ro + rc.RZone] == ItemZoneOwned && raw[ro + rc.RSeat] == actSeat
                     && (raw[ro + rc.RFlags] & RelicFlagUsedUp) == 0)
            {
                int rid = raw[ro + rc.RRid];
                if (rid <= 0) continue;
                if (rid == rc.IdRelGalacticDust) { hasGd = true; gdCtr += Math.Clamp((float)raw[ro + rc.RCnt], 0f, 9f); }
                if (rid == rc.IdRelMiniRegent) hasMiniRegent = true;
                if (rid == rc.IdRelRegalite) hasRegalite = true;
            }
        }
        float playerHpRatio = Math.Clamp(seatHp / seatMaxHp, 0f, 1f);
        bool queenAndAmalgam = hasQueen && hasAmalgam;
        bool hasFoe = weakestFoeEhp < 1e8f;

        // POWERS & VARS
        float blackHoleAmt = 0f, childStarsAmt = 0f, sealedThroneAmt = 0f, parryAmt = 0f;
        bool hasSeekingEdge = false, hasSloth = false;
        float arsenalAmt = 0f, pillarCrAmt = 0f, disintAmt = 0f, mindRotAmt = 0f, wasteAwayAmt = 0f;
        float[,] crPw = new float[T, 4]; // conq, vuln, enrage, wp
        float wpMin = 999f;
        float[,] varTok = new float[T, 4]; // dmg, hits, cforge, cdmg

        for (int r = 0; r < N; r++)
        {
            int tp = types[r];
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;

            if (tp == EntPower)
            {
                int pid = raw[ro + rc.PwPid];
                if (pid <= 0) continue;
                float amt = raw[ro + rc.PwAmt];
                float amtPos = MathF.Max(0f, amt);
                if (tokIsActPlayer[own])
                {
                    if (pid == rc.IdPwBlackHole) blackHoleAmt += amtPos;
                    if (pid == rc.IdPwChildStars) childStarsAmt += amtPos;
                    if (pid == rc.IdPwSealedThrone) sealedThroneAmt += amtPos;
                    if (pid == rc.IdPwParry) parryAmt += amtPos;
                    if (pid == rc.IdPwSeekingEdge) hasSeekingEdge = true;
                    if (pid == rc.IdPwArsenal) arsenalAmt += amtPos;
                    if (pid == rc.IdPwPillarCr) pillarCrAmt += amtPos;
                    if (pid == rc.IdPwDisintegration) disintAmt += amtPos;
                    if (pid == rc.IdPwSloth) hasSloth = true;
                    if (pid == rc.IdPwMindRot) mindRotAmt += MathF.Max(1f, amtPos);
                    if (pid == rc.IdPwWasteAway) wasteAwayAmt += MathF.Max(1f, amtPos);
                }
                else if (tokIsFoeAlive[own])
                {
                    if (pid == rc.IdPwConqueror) crPw[own, 0] += MathF.Max(1f, amtPos);
                    if (pid == rc.IdPwVuln) crPw[own, 1] += amtPos;
                    if (pid == rc.IdPwEnrage) crPw[own, 2] += amtPos;
                    if (pid == rc.IdPwWithering)
                    {
                        crPw[own, 3] += amtPos;
                        if (amt > 0f && amt < wpMin) wpMin = amt;
                    }
                }
            }
            else if (tp == EntVar && (raw[ro + rc.VFlags] & VarFlagEnchantment) == 0 && raw[ro + rc.VTgt] < 0)
            {
                int vid = raw[ro + rc.VVid];
                if (vid <= 0) continue;
                float shv = MathF.Max(0f, raw[ro + rc.VShown]);
                if (vid == rc.IdVarDamage) varTok[own, 0] += shv;
                if (vid == rc.IdVarHits) varTok[own, 1] += shv;
                if (vid == rc.IdVarCalcForge) varTok[own, 2] += shv;
                if (vid == rc.IdVarCalcDmg) varTok[own, 3] += shv;
            }
        }

        bool wpIsOne = wpMin < 900f && wpMin <= 1.5f;
        bool wpIsTwo = wpMin < 900f && wpMin > 1.5f && wpMin <= 2.5f;
        float nextWitherDmg = 3f * (1f + MathF.Floor((combatRound - 1f) / 3f));
        bool anyFoeConq = false;
        float enrageStacks = 0f;
        for (int t = 0; t < T; t++)
        {
            if (!tokIsFoeAlive[t]) continue;
            if (crPw[t, 0] > 0.5f) anyFoeConq = true;
            enrageStacks += crPw[t, 2];
        }

        // First card pass: Sovereign Blade stats, Star-locked table, hand aggregates
        bool sbInHand = false, sbExistsNonExh = false, sbInOtherPile = false;
        float sbMaxDmg = 0f, sbMaxBase = 0f, sbMaxMult = 1f, sbMaxRep = 0f;
        float sbMinEcostHandRaw = 99f, sbMinEcostOtherRaw = 99f;
        float[,] lockedB = new float[3, 7];
        float maxGainE0 = 0f, maxGainE1 = 0f, maxGainE2 = 0f;

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard || raw[t * W + rc.CSeat] != actSeat) continue;
            int ro = t * W;
            int zone = raw[ro + rc.CZone];
            int cid = Math.Clamp((int)raw[ro + rc.CId], 0, rc.NCardRows - 1);
            int upg = Math.Clamp((int)raw[ro + rc.CUpg], 0, 1);
            bool isHand = zone == ZoneHand;
            bool canPlay = isHand && (raw[ro + rc.CHflags] & HandFlagCanPlay) != 0;
            bool isXE = (raw[ro + rc.CCflags] & CostFlagCostsX) != 0;
            float ecost = isXE ? curEnergy : MathF.Max(0f, raw[ro + rc.CEcost]);
            bool isXS = (raw[ro + rc.CCflags] & CostFlagStarX) != 0;
            float rawScost = MathF.Max(0f, raw[ro + rc.CScost]);
            float starCost = isXS ? curStars : rawScost;
            float rep = MathF.Max(0f, raw[ro + rc.CReplay]);

            if (rc.IdSb > 0 && cid == rc.IdSb)
            {
                bool nonExh = zone == ZoneHand || zone == ZoneDraw || zone == ZoneDiscard || zone == ZonePlay;
                bool otherPile = zone == ZoneDraw || zone == ZoneDiscard || zone == ZoneExhaust;
                if (isHand) { sbInHand = true; if (ecost < sbMinEcostHandRaw) sbMinEcostHandRaw = ecost; }
                if (otherPile) { sbInOtherPile = true; if (ecost < sbMinEcostOtherRaw) sbMinEcostOtherRaw = ecost; }
                if (nonExh)
                {
                    sbExistsNonExh = true;
                    float bd = varTok[t, 0] > 0.5f ? varTok[t, 0] : 10f;
                    float hi = varTok[t, 1] > 0.5f ? varTok[t, 1] : 1f;
                    float mu = hi * (1f + rep);
                    float td = bd * mu;
                    if (td > sbMaxDmg) sbMaxDmg = td;
                    if (bd > sbMaxBase) sbMaxBase = bd;
                    if (mu > sbMaxMult) sbMaxMult = mu;
                    if (rep > sbMaxRep) sbMaxRep = rep;
                }
            }

            if (isHand)
            {
                int idx2 = cid * 2 + upg;
                float effStarGain = rc.CardStarGain[idx2] + (canPlay ? sealedThroneAmt : 0f);
                float netStarDelta = effStarGain - starCost;
                float remE = curEnergy - ecost + rc.CardEnergyGain[idx2];

                if (!canPlay && rawScost > curStars + 0.5f)
                {
                    int defIdx = Math.Clamp((int)MathF.Round(rawScost - curStars), 1, 7) - 1;
                    int tier = ecost <= 0.5f ? 0 : (ecost <= 1.5f ? 1 : 2);
                    lockedB[tier, defIdx] += 1f;
                }
                if (canPlay && netStarDelta > 0f)
                {
                    if (netStarDelta > maxGainE0) maxGainE0 = netStarDelta;
                    if (remE >= 1f && netStarDelta > maxGainE1) maxGainE1 = netStarDelta;
                    if (remE >= 2f && netStarDelta > maxGainE2) maxGainE2 = netStarDelta;
                }
            }
        }
        float sbMinEcostHand = sbInHand ? sbMinEcostHandRaw : 2f;
        float sbMinEcostOther = sbInOtherPile ? sbMinEcostOtherRaw : 2f;
        float[,] cumLocked = new float[3, 8];
        for (int tier = 0; tier < 3; tier++)
            for (int k = 0; k < 7; k++) cumLocked[tier, k + 1] = cumLocked[tier, k] + lockedB[tier, k];

        // Second card pass: hand summaries
        bool hasPlayRadiate = false, hasPlayRGamble = false, hasPlaySupermassive = false, hasELocked = false;
        bool hasSbBuffBeforeSb = false, hasPlayKb = false, hasHighImpact = false;
        int nPlayStarGen = 0, nPlayNonSdSpender = 0, nPlayCreation = 0, nPlayableHand = 0, nUnlockableSpenders = 0;
        float kbDmg = 0f, sumPlayBhTrigs = 0f;

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard || raw[t * W + rc.CSeat] != actSeat || raw[t * W + rc.CZone] != ZoneHand) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + rc.CId], 0, rc.NCardRows - 1);
            int upg = Math.Clamp((int)raw[ro + rc.CUpg], 0, 1);
            int idx2 = cid * 2 + upg;
            bool canPlay = (raw[ro + rc.CHflags] & HandFlagCanPlay) != 0;
            bool isXE = (raw[ro + rc.CCflags] & CostFlagCostsX) != 0;
            float ecost = isXE ? curEnergy : MathF.Max(0f, raw[ro + rc.CEcost]);
            bool isXS = (raw[ro + rc.CCflags] & CostFlagStarX) != 0;
            float rawScost = MathF.Max(0f, raw[ro + rc.CScost]);
            float starCost = isXS ? curStars : rawScost;
            float effStarGain = rc.CardStarGain[idx2] + (canPlay ? sealedThroneAmt : 0f);
            float remE = curEnergy - ecost + rc.CardEnergyGain[idx2];
            bool isBis = rc.IdBeatIntoShape > 0 && cid == rc.IdBeatIntoShape;
            float forgeAmt = (isBis && varTok[t, 2] > 0.5f) ? varTok[t, 2] : rc.CardForgeAmt[idx2];
            float createsEff = rc.CardCreatesCnt[idx2] + ((forgeAmt > 0.5f && !sbExistsNonExh) ? 1f : 0f);

            if (!canPlay)
            {
                if (ecost > curEnergy + 0.5f && rawScost <= curStars + 0.5f) hasELocked = true;
                if (rawScost > curStars + 0.5f)
                {
                    float defF = rawScost - curStars;
                    bool unl = (ecost <= 0.5f && maxGainE0 >= defF - 1e-4f)
                        || (ecost > 0.5f && ecost <= 1.5f && maxGainE1 >= defF - 1e-4f)
                        || (ecost > 1.5f && maxGainE2 >= defF - 1e-4f);
                    if (unl) nUnlockableSpenders++;
                }
                continue;
            }

            nPlayableHand++;
            bool isRad = rc.IdRadiate > 0 && cid == rc.IdRadiate;
            if (isRad) hasPlayRadiate = true;
            if (effStarGain > 0.5f && !isRad) nPlayStarGen++;
            if (rawScost > 0.5f) nPlayNonSdSpender++;
            if (rc.IdRoyalGamble > 0 && cid == rc.IdRoyalGamble) hasPlayRGamble = true;
            if (rc.IdSupermassive > 0 && cid == rc.IdSupermassive) hasPlaySupermassive = true;
            if (createsEff > 0.5f) nPlayCreation++;
            bool isSbBuff = forgeAmt > 0.5f || (rc.IdConqueror > 0 && cid == rc.IdConqueror)
                || (rc.IdParryCard > 0 && cid == rc.IdParryCard)
                || (rc.IdSeekingEdgeCard > 0 && cid == rc.IdSeekingEdgeCard)
                || (rc.IdSwordSageCard > 0 && cid == rc.IdSwordSageCard);
            if (isSbBuff && remE >= sbMinEcostHand - 1e-4f) hasSbBuffBeforeSb = true;
            if (rc.IdKnockoutBlow > 0 && cid == rc.IdKnockoutBlow) { hasPlayKb = true; kbDmg += upg > 0 ? 38f : 30f; }
            sumPlayBhTrigs += (effStarGain > 0.5f ? 1f : 0f) + (starCost > 0.5f ? 1f : 0f);
            if (ecost >= 1f || rawScost > 0.5f || forgeAmt > 0.5f || rc.CardStarGain[idx2] > 0.5f) hasHighImpact = true;
        }
        kbDmg = Math.Clamp(kbDmg, 0f, 38f);
        float maxBhAoe = blackHoleAmt * (sumPlayBhTrigs + MathF.Min(1f, nUnlockableSpenders));

        // Branches 1 & 2: Hand (28) & Choice (12)
        float sbEffDmg = sbMaxDmg * (anyFoeConq ? 2f : 1f);
        float weakEhpSafe = MathF.Max(1f, weakestFoeEhp);
        bool kdCurseTurn = hasKd && (combatRound == 1f || combatRound == 5f || combatRound == 9f);
        float slothLeft = Math.Clamp(3f - cardsPlayedTurn, 0f, 3f);
        bool hasCrPayoffPw = arsenalAmt > 0.5f || pillarCrAmt > 0.5f || hasRegalite;
        float[] hIn = new float[28], hLn = new float[28], hHid = new float[rc.HandHid];
        float[] chIn = new float[12], chLn = new float[12], chHid = new float[rc.ChoiceHid];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard || raw[t * W + rc.CSeat] != actSeat) continue;
            int ro = t * W;
            int zone = raw[ro + rc.CZone];
            bool isHand = zone == ZoneHand, isChoice = zone == ZoneChoice;
            if (!isHand && !isChoice) continue;

            int cid = Math.Clamp((int)raw[ro + rc.CId], 0, rc.NCardRows - 1);
            int upg = Math.Clamp((int)raw[ro + rc.CUpg], 0, 1);
            int idx2 = cid * 2 + upg;
            bool canPlay = isHand && (raw[ro + rc.CHflags] & HandFlagCanPlay) != 0;
            bool isXE = (raw[ro + rc.CCflags] & CostFlagCostsX) != 0;
            float ecost = isXE ? curEnergy : MathF.Max(0f, raw[ro + rc.CEcost]);
            bool isXS = (raw[ro + rc.CCflags] & CostFlagStarX) != 0;
            float rawScost = MathF.Max(0f, raw[ro + rc.CScost]);
            float starCost = isXS ? curStars : rawScost;
            float rep = MathF.Max(0f, raw[ro + rc.CReplay]);
            float baseStarGain = rc.CardStarGain[idx2];
            float effStarGain = baseStarGain + (canPlay ? sealedThroneAmt : 0f);
            float netStarDelta = effStarGain - starCost;
            float remE = curEnergy - ecost + rc.CardEnergyGain[idx2];

            bool isSb = rc.IdSb > 0 && cid == rc.IdSb;
            bool isConq = rc.IdConqueror > 0 && cid == rc.IdConqueror;
            bool isSForth = rc.IdSummonForth > 0 && cid == rc.IdSummonForth;
            bool isParry = rc.IdParryCard > 0 && cid == rc.IdParryCard;
            bool isSEdge = rc.IdSeekingEdgeCard > 0 && cid == rc.IdSeekingEdgeCard;
            bool isSSage = rc.IdSwordSageCard > 0 && cid == rc.IdSwordSageCard;
            bool isFurnace = rc.IdFurnaceCard > 0 && cid == rc.IdFurnaceCard;
            bool isSmith = rc.IdTheSmith > 0 && cid == rc.IdTheSmith;
            bool isBis = rc.IdBeatIntoShape > 0 && cid == rc.IdBeatIntoShape;
            bool isSupermassive = rc.IdSupermassive > 0 && cid == rc.IdSupermassive;
            bool isRadiate = rc.IdRadiate > 0 && cid == rc.IdRadiate;
            bool isStardust = (rc.IdStardust > 0 && cid == rc.IdStardust) || isXS;
            bool isRGamble = rc.IdRoyalGamble > 0 && cid == rc.IdRoyalGamble;
            bool isAlign = rc.IdAlignment > 0 && cid == rc.IdAlignment;
            bool isKb = rc.IdKnockoutBlow > 0 && cid == rc.IdKnockoutBlow;
            bool isBhCard = rc.IdBlackHoleCard > 0 && cid == rc.IdBlackHoleCard;
            bool isCsCard = rc.IdChildStarsCard > 0 && cid == rc.IdChildStarsCard;
            bool isStCard = rc.IdSealedThroneCard > 0 && cid == rc.IdSealedThroneCard;
            bool isArsenalCard = rc.IdArsenalCard > 0 && cid == rc.IdArsenalCard;
            bool isPillarCard = rc.IdPillarCrCard > 0 && cid == rc.IdPillarCrCard;

            float forgeAmt = (isBis && varTok[t, 2] > 0.5f) ? varTok[t, 2] : rc.CardForgeAmt[idx2];
            float createsEff = rc.CardCreatesCnt[idx2] + ((forgeAmt > 0.5f && !sbExistsNonExh) ? 1f : 0f);

            if (isHand)
            {
                int netK = Math.Clamp((int)MathF.Floor(netStarDelta), 0, 7);
                float unlockedCnt = (canPlay && netStarDelta > 0.5f)
                    ? (cumLocked[0, netK] + (remE >= 1f ? cumLocked[1, netK] : 0f) + (remE >= 2f ? cumLocked[2, netK] : 0f))
                    : 0f;
                bool unlockableThisTurn = !canPlay && rawScost > curStars + 0.5f && (
                    (ecost <= 0.5f && maxGainE0 >= (rawScost - curStars) - 1e-4f)
                    || (ecost > 0.5f && ecost <= 1.5f && maxGainE1 >= (rawScost - curStars) - 1e-4f)
                    || (ecost > 1.5f && maxGainE2 >= (rawScost - curStars) - 1e-4f));

                float bhTrigsSelf = (effStarGain > 0.5f ? 1f : 0f) + (starCost > 0.5f ? 1f : 0f);
                float cotsBlk = childStarsAmt * starCost;
                float gdBlk = (hasGd && starCost > 0.5f) ? 10f * MathF.Floor((gdCtr + starCost) / 10f) : 0f;
                bool isPlayStarGenCard = canPlay && effStarGain > 0.5f && !isRadiate;
                bool otherPlayStarGen = (nPlayStarGen - (isPlayStarGenCard ? 1 : 0)) > 0;
                bool isSbBuff = canPlay && (forgeAmt > 0.5f || isConq || isParry || isSEdge || isSSage);
                bool sbBuffLeavesE = isSbBuff && remE >= sbMinEcostHand - 1e-4f;

                hIn[0] = Symlog(curStars) / 3f;
                hIn[1] = Math.Clamp(effStarGain / 4f, 0f, 2.5f)
                    + (isKb && canPlay && hasFoe && (upg > 0 ? 38f : 30f) >= weakestFoeEhp - 1e-4f ? 1.25f : 0f);
                hIn[2] = Math.Clamp(starCost / 5f, 0f, 2f);
                hIn[3] = Math.Clamp(unlockedCnt, 0f, 3f);
                hIn[4] = unlockableThisTurn ? 1f : 0f;
                hIn[5] = Symlog(blackHoleAmt * bhTrigsSelf) / 3f;
                hIn[6] = Symlog(cotsBlk + gdBlk) / 3f;
                hIn[7] = isRadiate
                    ? ((otherPlayStarGen || starsGainedTurn < 0.5f) ? -1f : Symlog(starsGainedTurn) / 2f)
                    : ((hasPlayRadiate && isPlayStarGenCard) ? Math.Clamp(effStarGain / 3f, 0f, 2f) : 0f);
                bool sdZero = isStardust && curStars < 0.5f;
                bool radZero = isRadiate && starsGainedTurn < 0.5f;
                bool rgLock = canPlay && !isRGamble && starCost > 0.5f && hasPlayRGamble && (curStars - starCost) < 4.5f;
                bool sdDrain = isStardust && curStars > 0.5f && nPlayNonSdSpender > 0;
                hIn[8] = (sdZero || radZero) ? 1f : (rgLock ? 0.85f : (sdDrain ? 0.75f : 0f));
                hIn[9] = (canPlay && remE >= 0f && (
                    (isBhCard && (nPlayStarGen + nPlayNonSdSpender) > 0)
                    || (isCsCard && nPlayNonSdSpender > 0)
                    || (isStCard && nPlayableHand > 1)
                    || ((isArsenalCard || isPillarCard) && nPlayCreation > 0))) ? 1f : 0f;
                hIn[10] = isSupermassive
                    ? (nPlayCreation > 0 ? -0.5f : Symlog(varTok[t, 3] > 0.5f ? varTok[t, 3] : 5f) / 3f)
                    : ((canPlay && createsEff > 0.5f && (hasPlaySupermassive || hasCrPayoffPw)) ? Math.Clamp(createsEff / 2f, 0.25f, 2f) : 0f);
                hIn[11] = (isAlign && canPlay && hasELocked ? 1.25f : 0f)
                    + (isRGamble && canPlay ? 1f : 0f)
                    + (canPlay && starCost > 0.5f && hasMiniRegent ? 0.5f : 0f);

                hIn[12] = Symlog(sbEffDmg) / 3f;
                hIn[13] = sbInHand ? 1f : 0f;
                hIn[14] = Symlog(forgeAmt) / 3f;
                float buffOrdVal = Math.Clamp((forgeAmt * sbMaxMult) / 15f, (isConq || isParry || isSEdge || isSSage) ? 0.8f : 0.4f, 2f);
                hIn[15] = isSb ? (hasSbBuffBeforeSb ? -1f : 0f) : ((sbInHand && sbBuffLeavesE) ? buffOrdVal : 0f);
                hIn[16] = (canPlay && forgeAmt > 0.5f && !sbExistsNonExh) ? (remE >= 2f ? 1.5f : 1f) : 0f;
                hIn[17] = isSb ? (Symlog(parryAmt * (1f + rep)) / 3f)
                    : ((isParry && canPlay && sbInHand && remE >= sbMinEcostHand - 1e-4f) ? (Symlog((upg > 0 ? 14f : 10f) * (1f + sbMaxRep)) / 3f) : 0f);
                hIn[18] = (isSForth && canPlay)
                    ? ((sbInOtherPile && !sbInHand) ? (remE >= sbMinEcostOther - 1e-4f ? 1.5f : 1f)
                        : ((sbInHand && !sbInOtherPile) ? -0.5f : 0.25f))
                    : 0f;
                hIn[19] = (isConq && canPlay)
                    ? ((sbInHand && remE >= sbMinEcostHand - 1e-4f) ? Math.Clamp(1f + Symlog(sbMaxDmg) / 3f, 1f, 2.5f)
                        : (!sbExistsNonExh ? 0.5f : 0.25f))
                    : ((isSb && anyFoeConq) ? 1.5f : 0f);

                float sbAfterBuff = (sbMaxBase + forgeAmt) * (sbMaxMult + (isSSage ? 1f : 0f)) * ((isConq || anyFoeConq) ? 2f : 1f);
                bool buffPushesLethal = hasFoe && sbInHand && sbBuffLeavesE && sbEffDmg < weakEhpSafe - 1e-4f && sbAfterBuff >= weakEhpSafe - 1e-4f;
                bool sbAoeWipe = hasSeekingEdge && nAliveFoes >= 2 && sbEffDmg >= maxFoeEhp - 1e-4f;
                hIn[20] = (isSb && hasFoe)
                    ? (sbAoeWipe ? 1.5f : (sbEffDmg >= weakEhpSafe - 1e-4f ? 1f : Math.Clamp(sbEffDmg / weakEhpSafe, 0f, 0.99f)))
                    : (buffPushesLethal ? 1f : 0f);
                hIn[21] = (isFurnace && canPlay ? (combatRound <= 4.5f ? 1f : -0.5f) : 0f)
                    + (isSEdge && canPlay && nAliveFoes >= 2 ? 1f : 0f)
                    + (isSSage && canPlay && sbMaxDmg >= 15f ? 1f : 0f)
                    + (isSmith && canPlay ? 1f : 0f);

                hIn[22] = Math.Clamp(disintAmt / 10f, 0f, 2.5f) + (kdCurseTurn && disintAmt < 0.5f ? 0.5f : 0f);
                bool isLowFiller = canPlay && ecost < 0.5f && rawScost < 0.5f && forgeAmt < 0.5f && baseStarGain < 0.5f && !isSb;
                hIn[23] = hasSloth ? ((isLowFiller && hasHighImpact) ? -1f : slothLeft / 3f) : 0f;
                float mrSig = mindRotAmt > 0.5f ? (rc.CardIsDraw[cid] != 0 ? 1f : Math.Clamp(0.3f * mindRotAmt, 0f, 1f)) : 0f;
                float waSig = wasteAwayAmt > 0.5f ? (((ecost < 0.5f && rawScost > 0.5f) || rc.CardIsEnergyRelief[cid] != 0) ? 0.8f : 0.2f) : 0f;
                hIn[24] = Math.Clamp(mrSig + waSig, 0f, 2f);
                hIn[25] = (canPlay && wpIsOne) ? Math.Clamp(nextWitherDmg / 9f, 0f, 2f) : ((canPlay && wpIsTwo) ? 0.25f : 0f);
                hIn[26] = (canPlay && rc.CardIsSkill[cid] != 0 && enrageStacks > 0.5f) ? Math.Clamp(enrageStacks / 3f, 0f, 2f) : 0f;
                hIn[27] = (canPlay && rc.CardIsSingleTgtAtk[cid] != 0 && queenAndAmalgam) ? 1f : 0f;

                float absSum = 0f;
                for (int i = 0; i < 28; i++) absSum += MathF.Abs(hIn[i]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(hIn, hLn);
                    LinearInto(hLn, rc.HandInW, rc.HandInB, hHid, 28, rc.HandHid);
                    GeluTanhInPlace(hHid);
                    LinearNoBiasInto(hHid, rc.HandOutW, tmpD, rc.HandHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
            if (isChoice)
            {
                chIn[0] = isSb ? 1f : 0f;
                chIn[1] = isSb ? (Symlog(varTok[t, 0] > 0.5f ? varTok[t, 0] : MathF.Max(10f, sbMaxDmg)) / 3f) : (Symlog(forgeAmt) / 3f);
                chIn[2] = Math.Clamp(baseStarGain / 3f, 0f, 1.5f) + ((rc.CardIsFutureStar[cid] != 0 && baseStarGain < 0.5f) ? 0.5f : 0f);
                chIn[3] = Math.Clamp(rawScost / 5f, 0f, 1.5f) + (isStardust ? 0.5f : 0f);
                chIn[4] = (Symlog(forgeAmt) / 3f) + ((isFurnace || isParry || isSSage) ? 0.5f : 0f);
                chIn[5] = (rc.IdWither > 0 && cid == rc.IdWither) ? 1f : 0f;
                chIn[6] = (rc.CardIsStatus[cid] != 0 || rc.CardIsCurse[cid] != 0) ? 1f : 0f;
                chIn[7] = rc.CardIsBasic[cid] != 0 ? 1f : 0f;
                chIn[8] = (rc.IdDisintegrationCard > 0 && cid == rc.IdDisintegrationCard) ? 1f : 0f;
                chIn[9] = (rc.IdSlothCard > 0 && cid == rc.IdSlothCard ? 1f : 0f)
                    + (rc.IdWasteAwayCard > 0 && cid == rc.IdWasteAwayCard ? 0.6f : 0f)
                    + (rc.IdMindRotCard > 0 && cid == rc.IdMindRotCard ? 0.3f : 0f);
                chIn[10] = rc.PromptPolarity[promptKey];
                chIn[11] = playerHpRatio;

                float absSum = 0f;
                for (int i = 0; i < 12; i++) absSum += MathF.Abs(chIn[i]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(chIn, chLn);
                    LinearInto(chLn, rc.ChoiceInW, rc.ChoiceInB, chHid, 12, rc.ChoiceHid);
                    GeluTanhInPlace(chHid);
                    LinearNoBiasInto(chHid, rc.ChoiceOutW, tmpD, rc.ChoiceHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }

        // Branch 3: Living Hittable Enemy CREATURE (10 dims)
        bool sbCanPlayNow = sbInHand && curEnergy >= sbMinEcostHand - 1e-4f;
        float[] cIn = new float[10], cLn = new float[10], cHid = new float[rc.CrHid];
        for (int t = 0; t < T; t++)
        {
            if (!tokIsFoeAlive[t]) continue;
            int ro = t * W;
            int cm = raw[ro + rc.CrModel];
            float foeEhp = raw[ro + rc.CrHp] + MathF.Max(0f, raw[ro + rc.CrBlock]);
            float foeEhpSafe = MathF.Max(1f, foeEhp);
            bool eConq = crPw[t, 0] > 0.5f, eVuln = crPw[t, 1] > 0.5f;
            float foeSbDmg = sbMaxDmg * (eConq ? 2f : 1f) * (eVuln ? 1.5f : 1f);
            float kbVsFoe = kbDmg * (eVuln ? 1.5f : 1f);
            bool isKd = rc.ModKd > 0 && cm == rc.ModKd;
            bool isQueen = rc.ModQueen > 0 && cm == rc.ModQueen;
            bool isAmalg = rc.ModAmalgam > 0 && cm == rc.ModAmalgam;

            cIn[0] = (sbCanPlayNow && foeSbDmg >= foeEhp - 1e-4f && foeEhp > 0f) ? 1f : 0f;
            cIn[1] = sbExistsNonExh ? Math.Clamp(foeSbDmg / foeEhpSafe, 0f, 2f) : 0f;
            cIn[2] = eConq ? 1f : 0f;
            cIn[3] = blackHoleAmt > 0.5f ? (maxBhAoe >= foeEhp - 1e-4f ? 1f : Math.Clamp(maxBhAoe / foeEhpSafe, 0f, 0.99f)) : 0f;
            cIn[4] = (hasPlayKb && kbVsFoe >= foeEhp - 1e-4f && foeEhp > 0f) ? 1f : 0f;
            cIn[5] = isKd ? (Math.Clamp(disintAmt / 10f, 0f, 2.5f) + (kdCurseTurn && disintAmt < 0.5f ? 0.5f : 0f)) : 0f;
            cIn[6] = (isQueen && queenAndAmalgam) ? 1f : 0f;
            cIn[7] = (isAmalg && queenAndAmalgam) ? 1f : 0f;
            cIn[8] = Math.Clamp(crPw[t, 2] / 3f, 0f, 2f);
            cIn[9] = crPw[t, 3] > 0.5f ? Math.Clamp(7f - crPw[t, 3], 0f, 6f) / 6f : 0f;

            float absSum = 0f;
            for (int i = 0; i < 10; i++) absSum += MathF.Abs(cIn[i]);
            if (absSum <= 0f) continue;

            LayerNormNoAffine(cIn, cLn);
            LinearInto(cLn, rc.CrInW, rc.CrInB, cHid, 10, rc.CrHid);
            GeluTanhInPlace(cHid);
            LinearNoBiasInto(cHid, rc.CrOutW, tmpD, rc.CrHid, d);
            AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
        }
    }
}
