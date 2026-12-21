using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class SilentControlV1Data
{
    public int NCardRows;
    public int IdPwPoison, IdPwAccelerant, IdPwArtifact, IdPwWlp, IdPwRetainHand, IdPwWp, IdPwEnrage;
    public int IdPwAfterimage, IdPwBlur, IdPwAccuracy, IdPwEnvenom, IdPwPhantom, IdPwSerpent, IdPwCorrosive, IdPwBurst, IdPwMasterPlanner;
    public int CrModelQueen, CrModelAmalgam;
    public int PkToDiscard, PkMockDiscard, PkGamblersBrew, PkGamblingChip, PkHandTrick, PkNightmare, PkChooseCard, PkChooseCardUpg;
    public int GInCombat, GRound, GKindSub, DecActSeat, DecKind, DecPromptKey, DecSelMax, DecSelCnt;
    public int SSeat, SEnergy, SBlock, SHandCnt;
    public int CZone, CSeat, CId, CUpg, CEcost, CCflags, CKw, CHflags, CUnplay;
    public int CrKind, CrSeat, CrModel, CrHp, CrAlive, CrHit;
    public int PwPid, PwAmt, InHits, InDmg0, InDmg1, InDmg2, InDmg3;
    public int HandHid, ChoiceHid, CreHid;

    public required float[] CardTbl; // [NCardRows * 31]
    public required float[] HandInW, HandInB, HandOutW;
    public required float[] ChoiceInW, ChoiceInB, ChoiceOutW;
    public required float[] CreInW, CreInB, CreOutW;
}

internal sealed class SilentControlV2Data
{
    public int NCardRows;
    public int IdPwPoison, IdPwAccelerant, IdPwArtifact, IdPwIntangible, IdPwSlippery, IdPwNemesis, IdPwEnrage, IdPwAdaptable;
    public int IdPwWp, IdPwDisint, IdPwConstrict, IdPwVitalSpark, IdPwTainted, IdPwChains, IdPwRinging, IdPwPlow, IdPwReattach;
    public int IdPwSurrounded, IdPwBackLeft, IdPwBackRight, IdPwCrabRage, IdPwSandpit, IdPwVuln, IdPwWeak, IdPwFrail;
    public int IdPwStr, IdPwDex, IdPwBuffer;
    public int IdAffBound, IdAffTainted, IdAffRinging;
    public int IdVarDmg, IdVarCalcDmg, IdVarBlk, IdVarCalcBlk, IdVarHploss, IdVarStrloss, IdVarEnStrloss;
    public int IdIntStatus, IdIntBuff;
    public int CrModelQueen, CrModelAmalgam, CrModelWriggler, CrModelDeciF, CrModelDeciM, CrModelDeciB;
    public int GInCombat, GRound, DecActSeat, SSeat, SHp, SBlock, SHandCnt;
    public int CZone, CSeat, CId, CUpg, CEcost, CHflags, CAffId;
    public int CrKind, CrSeat, CrModel, CrHp, CrBlock, CrAlive, CrHit;
    public int PwPid, PwAmt, InType, InHits, InDmg0, InDmg1, InDmg2, InDmg3;
    public int VVid, VShown, VFlags, VTgt;
    public bool HasTc6, HasFc6;
    public int Tc6Facing, Tc6FlipDelta, Fc6FlagsLo, Fc6FlagsHi;
    public int HandHid, CreHid;

    public required float[] CardTbl; // [NCardRows * 31]
    public required float[] HandInW, HandInB, HandOutW;
    public required float[] CreInW, CreInB, CreOutW;
}

public sealed partial class SpireNetModel
{
    private const int SC_KW_BIT_UNPLAYABLE = 3;
    private const int SC_KW_BIT_SLY = 5;

    private static float PoisonEotUncapped(float p, float triggers)
    {
        float pPos = MathF.Max(0f, p);
        float k = MathF.Min(pPos, MathF.Max(0f, triggers));
        return k * pPos - 0.5f * k * (k - 1f);
    }

    private static float PoisonEotCapped(float p, float triggers, bool hasIntang, float slipAmt)
    {
        float pPos = MathF.Max(0f, p);
        float k = MathF.Min(pPos, MathF.Max(0f, triggers));
        if (hasIntang) return k;
        float c = MathF.Min(k, MathF.Max(0f, slipAmt));
        float r = MathF.Max(0f, k - c);
        float pRem = MathF.Max(0f, pPos - c);
        return c + r * pRem - 0.5f * r * (r - 1f);
    }

    private static SilentControlV1Data LoadSilentControlV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;

        return new SilentControlV1Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            IdPwPoison = Gi(j, "id_pw_poison"),
            IdPwAccelerant = Gi(j, "id_pw_accelerant"),
            IdPwArtifact = Gi(j, "id_pw_artifact"),
            IdPwWlp = Gi(j, "id_pw_wlp"),
            IdPwRetainHand = Gi(j, "id_pw_retain_hand"),
            IdPwWp = Gi(j, "id_pw_wp"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdPwAfterimage = Gi(j, "id_pw_afterimage"),
            IdPwBlur = Gi(j, "id_pw_blur"),
            IdPwAccuracy = Gi(j, "id_pw_accuracy"),
            IdPwEnvenom = Gi(j, "id_pw_envenom"),
            IdPwPhantom = Gi(j, "id_pw_phantom"),
            IdPwSerpent = Gi(j, "id_pw_serpent"),
            IdPwCorrosive = Gi(j, "id_pw_corrosive"),
            IdPwBurst = Gi(j, "id_pw_burst"),
            IdPwMasterPlanner = Gi(j, "id_pw_master_planner"),
            CrModelQueen = Gi(j, "cr_model_queen"),
            CrModelAmalgam = Gi(j, "cr_model_amalgam"),
            PkToDiscard = Gi(j, "pk_to_discard"),
            PkMockDiscard = Gi(j, "pk_mock_discard"),
            PkGamblersBrew = Gi(j, "pk_gamblers_brew"),
            PkGamblingChip = Gi(j, "pk_gambling_chip"),
            PkHandTrick = Gi(j, "pk_hand_trick"),
            PkNightmare = Gi(j, "pk_nightmare"),
            PkChooseCard = Gi(j, "pk_choose_card"),
            PkChooseCardUpg = Gi(j, "pk_choose_card_upg"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            GKindSub = Gi(j, "g_kind_sub"),
            DecActSeat = Gi(j, "dec_act_seat"),
            DecKind = Gi(j, "dec_kind"),
            DecPromptKey = Gi(j, "dec_prompt_key"),
            DecSelMax = Gi(j, "dec_sel_max"),
            DecSelCnt = Gi(j, "dec_sel_cnt"),
            SSeat = Gi(j, "s_seat"),
            SEnergy = Gi(j, "s_energy"),
            SBlock = Gi(j, "s_block"),
            SHandCnt = Gi(j, "s_hand_cnt"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CKw = Gi(j, "c_kw"),
            CHflags = Gi(j, "c_hflags"),
            CUnplay = Gi(j, "c_unplay"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            InHits = Gi(j, "in_hits"),
            InDmg0 = Gi(j, "in_dmg0"),
            InDmg1 = Gi(j, "in_dmg1"),
            InDmg2 = Gi(j, "in_dmg2"),
            InDmg3 = Gi(j, "in_dmg3"),
            HandHid = tensors["silent_control_v1.hand_in.weight"].Shape[0],
            ChoiceHid = tensors["silent_control_v1.choice_in.weight"].Shape[0],
            CreHid = tensors["silent_control_v1.cre_in.weight"].Shape[0],
            CardTbl = decF32["sc1.card_tbl"],
            HandInW = T("silent_control_v1.hand_in.weight"),
            HandInB = T("silent_control_v1.hand_in.bias"),
            HandOutW = T("silent_control_v1.hand_out.weight"),
            ChoiceInW = T("silent_control_v1.choice_in.weight"),
            ChoiceInB = T("silent_control_v1.choice_in.bias"),
            ChoiceOutW = T("silent_control_v1.choice_out.weight"),
            CreInW = T("silent_control_v1.cre_in.weight"),
            CreInB = T("silent_control_v1.cre_in.bias"),
            CreOutW = T("silent_control_v1.cre_out.weight"),
        };
    }

    private static SilentControlV2Data LoadSilentControlV2(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.GetProperty(k).GetBoolean();
        float[] T(string k) => tensors[k].Data;

        return new SilentControlV2Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            IdPwPoison = Gi(j, "id_pw_poison"),
            IdPwAccelerant = Gi(j, "id_pw_accelerant"),
            IdPwArtifact = Gi(j, "id_pw_artifact"),
            IdPwIntangible = Gi(j, "id_pw_intangible"),
            IdPwSlippery = Gi(j, "id_pw_slippery"),
            IdPwNemesis = Gi(j, "id_pw_nemesis"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdPwAdaptable = Gi(j, "id_pw_adaptable"),
            IdPwWp = Gi(j, "id_pw_wp"),
            IdPwDisint = Gi(j, "id_pw_disint"),
            IdPwConstrict = Gi(j, "id_pw_constrict"),
            IdPwVitalSpark = Gi(j, "id_pw_vital_spark"),
            IdPwTainted = Gi(j, "id_pw_tainted"),
            IdPwChains = Gi(j, "id_pw_chains"),
            IdPwRinging = Gi(j, "id_pw_ringing"),
            IdPwPlow = Gi(j, "id_pw_plow"),
            IdPwReattach = Gi(j, "id_pw_reattach"),
            IdPwSurrounded = Gi(j, "id_pw_surrounded"),
            IdPwBackLeft = Gi(j, "id_pw_back_left"),
            IdPwBackRight = Gi(j, "id_pw_back_right"),
            IdPwCrabRage = Gi(j, "id_pw_crab_rage"),
            IdPwSandpit = Gi(j, "id_pw_sandpit"),
            IdPwVuln = Gi(j, "id_pw_vuln"),
            IdPwWeak = Gi(j, "id_pw_weak"),
            IdPwFrail = Gi(j, "id_pw_frail"),
            IdPwStr = Gi(j, "id_pw_str"),
            IdPwDex = Gi(j, "id_pw_dex"),
            IdPwBuffer = Gi(j, "id_pw_buffer"),
            IdAffBound = Gi(j, "id_aff_bound"),
            IdAffTainted = Gi(j, "id_aff_tainted"),
            IdAffRinging = Gi(j, "id_aff_ringing"),
            IdVarDmg = Gi(j, "id_var_dmg"),
            IdVarCalcDmg = Gi(j, "id_var_calc_dmg"),
            IdVarBlk = Gi(j, "id_var_blk"),
            IdVarCalcBlk = Gi(j, "id_var_calc_blk"),
            IdVarHploss = Gi(j, "id_var_hploss"),
            IdVarStrloss = Gi(j, "id_var_strloss"),
            IdVarEnStrloss = Gi(j, "id_var_en_strloss"),
            IdIntStatus = Gi(j, "id_int_status"),
            IdIntBuff = Gi(j, "id_int_buff"),
            CrModelQueen = Gi(j, "cr_model_queen"),
            CrModelAmalgam = Gi(j, "cr_model_amalgam"),
            CrModelWriggler = Gi(j, "cr_model_wriggler"),
            CrModelDeciF = Gi(j, "cr_model_deci_f"),
            CrModelDeciM = Gi(j, "cr_model_deci_m"),
            CrModelDeciB = Gi(j, "cr_model_deci_b"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            DecActSeat = Gi(j, "dec_act_seat"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SBlock = Gi(j, "s_block"),
            SHandCnt = Gi(j, "s_hand_cnt"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CHflags = Gi(j, "c_hflags"),
            CAffId = Gi(j, "c_aff_id"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrBlock = Gi(j, "cr_block"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            InType = Gi(j, "in_type"),
            InHits = Gi(j, "in_hits"),
            InDmg0 = Gi(j, "in_dmg0"),
            InDmg1 = Gi(j, "in_dmg1"),
            InDmg2 = Gi(j, "in_dmg2"),
            InDmg3 = Gi(j, "in_dmg3"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            HasTc6 = Gb(j, "has_tc6"),
            HasFc6 = Gb(j, "has_fc6"),
            Tc6Facing = Gi(j, "tc6_facing"),
            Tc6FlipDelta = Gi(j, "tc6_flip_delta"),
            Fc6FlagsLo = Gi(j, "fc6_flags_lo"),
            Fc6FlagsHi = Gi(j, "fc6_flags_hi"),
            HandHid = tensors["silent_control_v2.hand_in.weight"].Shape[0],
            CreHid = tensors["silent_control_v2.cre_in.weight"].Shape[0],
            CardTbl = decF32["sc2.card_tbl"],
            HandInW = T("silent_control_v2.hand_in.weight"),
            HandInB = T("silent_control_v2.hand_in.bias"),
            HandOutW = T("silent_control_v2.hand_out.weight"),
            CreInW = T("silent_control_v2.cre_in.weight"),
            CreInB = T("silent_control_v2.cre_in.bias"),
            CreOutW = T("silent_control_v2.cre_out.weight"),
        };
    }

    private void ApplySilentControlV1PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, float[] tmpD)
    {
        SilentControlV1Data w = _silentControlV1!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        int inCombatSum = 0, kindSubSum = 0, actSeat = 0, decKind = 0, pk = 0;
        float combatRound = 0f, selMax = 0f, selCnt = 0f;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                inCombatSum += raw[ro + w.GInCombat];
                combatRound += MathF.Max(1f, raw[ro + w.GRound]);
                kindSubSum += raw[ro + w.GKindSub];
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
                decKind += raw[ro + w.DecKind];
                pk += raw[ro + w.DecPromptKey];
                selMax += MathF.Max(0f, raw[ro + w.DecSelMax]);
                selCnt += MathF.Max(0f, raw[ro + w.DecSelCnt]);
            }
        }
        bool inCombat = inCombatSum > 0;
        combatRound = MathF.Max(1f, combatRound);
        float nextWitherDmg = 3f * (1f + MathF.Floor(MathF.Max(0f, combatRound - 1f) / 3f));
        float nextWitherNorm = Math.Clamp(nextWitherDmg / 12f, 0f, 2f);
        int kindSub = kindSubSum & 15;
        bool isCardSelect = decKind == KindCardSelect;
        float selRemNorm = Math.Clamp(MathF.Max(0f, selMax - selCnt) / 5f, 0f, 2f);

        bool Pkeq(int id) => pk > 0 && pk == id;
        bool isDiscardPrompt = Pkeq(w.PkToDiscard) || Pkeq(w.PkMockDiscard) || Pkeq(w.PkGamblersBrew) || Pkeq(w.PkGamblingChip)
            || (isCardSelect && kindSub == 5);
        bool isHandTrickPrompt = Pkeq(w.PkHandTrick);
        bool isPositivePickPrompt = isHandTrickPrompt || Pkeq(w.PkNightmare) || Pkeq(w.PkChooseCard) || Pkeq(w.PkChooseCardUpg)
            || (isCardSelect && (kindSub == 12 || kindSub == 3));

        float actEnergy = 0f, actBlock = 0f, seatHandCnt = 0f;
        bool[] isActPlayer = new bool[T], isFoeAlive = new bool[T], isFoeHittable = new bool[T];
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat && raw[ro + w.SSeat] == actSeat)
            {
                actEnergy += MathF.Max(0f, raw[ro + w.SEnergy]);
                actBlock += MathF.Max(0f, raw[ro + w.SBlock]);
                seatHandCnt += MathF.Max(0f, raw[ro + w.SHandCnt]);
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + w.CrKind];
                if (ck == CreatureKindPlayer && raw[ro + w.CrSeat] == actSeat) isActPlayer[t] = true;
                else if (ck == CreatureKindEnemy && raw[ro + w.CrAlive] == 1 && raw[ro + w.CrHp] > 0 && inCombat)
                {
                    isFoeAlive[t] = true;
                    if (raw[ro + w.CrHit] == 1) isFoeHittable[t] = true;
                }
            }
        }

        // 2. Powers & Intents
        float acc = 0f, wlpRaw = 0f, afterimage = 0f, blur = 0f, accuracy = 0f, envenom = 0f, phantom = 0f, serpent = 0f, corrosive = 0f, burst = 0f, masterPlannerRaw = 0f;
        float[] pE = new float[T], artE = new float[T], enrE = new float[T], wpE = new float[T];
        Array.Fill(wpE, 999f);
        float incomingDmg = 0f;
        int dmgCol = actSeat == 0 ? w.InDmg0 : (actSeat == 1 ? w.InDmg1 : (actSeat == 2 ? w.InDmg2 : w.InDmg3));

        void Accum(int rStart, int rEnd)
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
                    if (isActPlayer[own])
                    {
                        if (pid == w.IdPwAccelerant) acc += amt;
                        if (pid == w.IdPwWlp || pid == w.IdPwRetainHand) wlpRaw += MathF.Max(1f, amt);
                        if (pid == w.IdPwAfterimage) afterimage += amt;
                        if (pid == w.IdPwBlur) blur += amt;
                        if (pid == w.IdPwAccuracy) accuracy += amt;
                        if (pid == w.IdPwEnvenom) envenom += amt;
                        if (pid == w.IdPwPhantom) phantom += amt;
                        if (pid == w.IdPwSerpent) serpent += amt;
                        if (pid == w.IdPwCorrosive) corrosive += amt;
                        if (pid == w.IdPwBurst) burst += amt;
                        if (pid == w.IdPwMasterPlanner) masterPlannerRaw += MathF.Max(1f, amt);
                    }
                    if (isFoeAlive[own])
                    {
                        if (pid == w.IdPwPoison) pE[own] += amt;
                        if (pid == w.IdPwArtifact) artE[own] += amt;
                        if (pid == w.IdPwEnrage) enrE[own] += amt;
                        if (pid == w.IdPwWp && amt > 0f && amt < wpE[own]) wpE[own] = amt;
                    }
                }
                else if (et == EntIntent && isFoeAlive[own])
                {
                    float dmgS = MathF.Max(0f, raw[ro + dmgCol]);
                    if (dmgS > 0f) incomingDmg += dmgS * MathF.Max(1f, raw[ro + w.InHits]);
                }
            }
        }
        if (v0 > k0) Accum(k0, v0);
        Accum(0, T);

        float wlpActive = wlpRaw > 0.5f ? 1f : 0f;
        float masterPlanner = masterPlannerRaw > 0.5f ? 1f : 0f;
        float trigNow = 1f + acc;
        float trigOb = 2f * trigNow;

        // 3. Closed-form Poison / Accelerant / Outbreak / Mirage math
        float[] eotNow = new float[T];
        bool[] foePoisLethal = new bool[T];
        float nValidFoes = 0f, totalPoisAlive = 0f, nNoArtFoes = 0f, singleFoeArt = 0f;
        bool anyFoeNotLethal = false, anyFoePoisNoArt = false, hasStNl = false, hasBubNl = false;
        float maxPStNl = 0f, maxPStAll = 0f, minDefSt = 1e9f;
        float maxPBubNl = 0f, maxPBubAll = 0f, minDefBub = 1e9f;
        float ob0Total = 0f, ob0Delta = 0f, ob0MirDelta = 0f, ob1Total = 0f, ob1Delta = 0f, ob1MirDelta = 0f;
        float hz0Delta = 0f, hz1Delta = 0f, ac1Delta = 0f, ac2Delta = 0f;
        bool ob0Lethal = false, ob1Lethal = false, hz0Lethal = false, hz1Lethal = false, ac1Lethal = false, ac2Lethal = false;
        bool hasQueen = false;
        float foeEnrageMax = 0f, wpMin = 999f;

        for (int t = 0; t < T; t++)
        {
            if (!isFoeAlive[t]) continue;
            int ro = t * W;
            float hp = raw[ro + w.CrHp];
            float eot = PoisonEotUncapped(pE[t], trigNow);
            eotNow[t] = eot;
            bool pl = eot >= hp;
            foePoisLethal[t] = pl;
            totalPoisAlive += pE[t];
            if (enrE[t] > foeEnrageMax) foeEnrageMax = enrE[t];
            if (wpE[t] < 900f && wpE[t] < wpMin) wpMin = wpE[t];
            if (w.CrModelQueen > 0 && raw[ro + w.CrModel] == w.CrModelQueen) hasQueen = true;

            float ac1 = PoisonEotUncapped(pE[t], trigNow + 1f);
            float ac2 = PoisonEotUncapped(pE[t], trigNow + 2f);
            ac1Delta += MathF.Max(0f, ac1 - eot);
            ac2Delta += MathF.Max(0f, ac2 - eot);
            if (!pl && ac1 >= hp) ac1Lethal = true;
            if (!pl && ac2 >= hp) ac2Lethal = true;

            if (!isFoeHittable[t]) continue;
            nValidFoes += 1f;
            singleFoeArt += artE[t];
            if (!pl) anyFoeNotLethal = true;
            bool noArt = artE[t] <= 0.5f;
            if (noArt)
            {
                nNoArtFoes += 1f;
                if (pE[t] > maxPStAll) maxPStAll = pE[t];
                if (pE[t] > 0.5f) { anyFoePoisNoArt = true; if (pE[t] > maxPBubAll) maxPBubAll = pE[t]; }
                if (!pl)
                {
                    hasStNl = true;
                    if (pE[t] > maxPStNl) maxPStNl = pE[t];
                    float def = MathF.Max(0f, hp - eot);
                    if (def < minDefSt) minDefSt = def;
                    if (pE[t] > 0.5f)
                    {
                        hasBubNl = true;
                        if (pE[t] > maxPBubNl) maxPBubNl = pE[t];
                        if (def < minDefBub) minDefBub = def;
                    }
                }
            }

            float pOb0 = noArt ? pE[t] + 9f : pE[t];
            float dOb0 = PoisonEotUncapped(pOb0, trigOb);
            ob0Total += dOb0; ob0Delta += MathF.Max(0f, dOb0 - eot);
            if (!pl && dOb0 >= hp) ob0Lethal = true;
            ob0MirDelta += pOb0 - MathF.Min(pOb0, trigNow) - pE[t];

            float pOb1 = noArt ? pE[t] + 12f : pE[t];
            float dOb1 = PoisonEotUncapped(pOb1, trigOb);
            ob1Total += dOb1; ob1Delta += MathF.Max(0f, dOb1 - eot);
            if (!pl && dOb1 >= hp) ob1Lethal = true;
            ob1MirDelta += pOb1 - MathF.Min(pOb1, trigNow) - pE[t];

            float dHz0 = PoisonEotUncapped(noArt ? pE[t] + 4f : pE[t], trigNow);
            hz0Delta += MathF.Max(0f, dHz0 - eot); if (!pl && dHz0 >= hp) hz0Lethal = true;
            float dHz1 = PoisonEotUncapped(noArt ? pE[t] + 6f : pE[t], trigNow);
            hz1Delta += MathF.Max(0f, dHz1 - eot); if (!pl && dHz1 >= hp) hz1Lethal = true;
        }
        bool hasValidFoe = nValidFoes > 0.5f;
        bool allFoesPoisLethal = hasValidFoe && !anyFoeNotLethal;
        bool allFoesHaveArt = hasValidFoe && nNoArtFoes < 0.5f;
        float maxPSt = hasStNl ? maxPStNl : maxPStAll;
        float maxPBub = hasBubNl ? maxPBubNl : maxPBubAll;

        float pCloseSt = 0f, hpCloseSt = 0f, pCloseBub = 0f, hpCloseBub = 0f;
        bool foundSt = false, foundBub = false;
        for (int t = 0; t < T; t++)
        {
            if (!isFoeHittable[t] || artE[t] > 0.5f || foePoisLethal[t]) continue;
            float hp = raw[t * W + w.CrHp];
            float def = MathF.Max(0f, hp - eotNow[t]);
            if (!foundSt && hasStNl && def <= minDefSt + 0.5f) { foundSt = true; pCloseSt = pE[t]; hpCloseSt = hp; }
            if (!foundBub && hasBubNl && pE[t] > 0.5f && def <= minDefBub + 0.5f) { foundBub = true; pCloseBub = pE[t]; hpCloseBub = hp; }
        }
        bool hasWp = wpMin < 900f;
        float foeEnrageActive = foeEnrageMax > 0.5f ? 1f : 0f;

        // 5. Hand pass 1: counts & aggregates
        bool[] isHand = new bool[T], canPlayArr = new bool[T], isSlyArr = new bool[T];
        float handCnt = 0f, handWitherCnt = 0f, handSlyCnt = 0f, handSlyCostSum = 0f, handRefCnt = 0f, handTacCnt = 0f, handDrawCnt = 0f, handNonSlySkillCost = 0f;
        bool hasPlayMirage = false, hasPlayBubble = false, hasPlayCw = false, hasPlayDisc = false;
        float handAddPoison = 0f, handShivGenCnt = 0f;
        bool isSingleFoe = nValidFoes > 0.5f && nValidFoes < 1.5f;

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard || !inCombat) continue;
            int ro = t * W;
            if (raw[ro + w.CZone] != ZoneHand || raw[ro + w.CSeat] != actSeat) continue;
            isHand[t] = true;
            handCnt += 1f;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int co = cid * 31;
            float ecost = Math.Clamp((float)raw[ro + w.CEcost], 0f, 5f);
            bool upg = raw[ro + w.CUpg] > 0;
            bool canPlay = (raw[ro + w.CHflags] & 1) != 0;
            canPlayArr[t] = canPlay;
            bool isSly = (((raw[ro + w.CKw] >> SC_KW_BIT_SLY) & 1) != 0) || w.CardTbl[co + 15] > 0.5f;
            isSlyArr[t] = isSly;

            handWitherCnt += w.CardTbl[co + 18];
            if (isSly) { handSlyCnt += 1f; handSlyCostSum += ecost; }
            handRefCnt += w.CardTbl[co + 16];
            handTacCnt += w.CardTbl[co + 17];
            handDrawCnt += w.CardTbl[co + 29];
            if (!isSly) handNonSlySkillCost += w.CardTbl[co + 22] * ecost;
            if (canPlay)
            {
                if (w.CardTbl[co + 8] > 0.5f) hasPlayMirage = true;
                if (w.CardTbl[co + 4] > 0.5f) hasPlayBubble = true;
                if (w.CardTbl[co + 9] > 0.5f) hasPlayCw = true;
                if (w.CardTbl[co + 11] > 0.5f) hasPlayDisc = true;

                float cPois = upg ? w.CardTbl[co + 1] : w.CardTbl[co + 0];
                float addP = 0f;
                if (w.CardTbl[co + 2] > 0.5f) addP += allFoesHaveArt ? 0f : cPois;
                if (w.CardTbl[co + 4] > 0.5f) addP += anyFoePoisNoArt ? cPois : 0f;
                if (w.CardTbl[co + 5] > 0.5f)
                {
                    float bnc = upg ? 4f : 3f;
                    addP += isSingleFoe ? 3f * MathF.Max(0f, bnc - singleFoeArt) : 3f * bnc * (nNoArtFoes / MathF.Max(1f, nValidFoes));
                }
                if (w.CardTbl[co + 3] > 0.5f && w.CardTbl[co + 6] <= 0.5f) addP += cPois * nNoArtFoes;
                handAddPoison += addP;
            }
        }
        float handSize = Math.Clamp(MathF.Max(handCnt, seatHandCnt), 0f, 12f);
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W, cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1), co = cid * 31;
            bool upg = raw[ro + w.CUpg] > 0;
            float shivCnt = (upg ? w.CardTbl[co + 25] : w.CardTbl[co + 24]) + w.CardTbl[co + 27] * MathF.Max(0f, handSize - 1f);
            if (w.CardTbl[co + 26] > 0.5f || shivCnt > 0.5f) handShivGenCnt += 1f;
        }

        // Branch 1: Zone.HAND (28 dims)
        float handFill = Math.Clamp(handSize / 10f, 0f, 1.5f);
        float wlpFill = wlpActive * handFill;
        float wlpWitherChoke = wlpActive * Math.Clamp(handWitherCnt / 4f, 0f, 2f) * handFill;
        float hasWpOrWither = (hasWp || handWitherCnt > 0.5f) ? 1f : 0f;
        float hasPlayDiscF = hasPlayDisc ? 1f : 0f;
        float hasPlayMirF = hasPlayMirage ? 1f : 0f;
        float hasPlayCwF = hasPlayCw ? 1f : 0f;
        float shivPayoffPow = accuracy + phantom + 3f * envenom + afterimage + serpent;
        float wp1Cost = (hasWp && wpMin <= 1.5f) ? nextWitherNorm : 0f;

        Span<float> hIn = stackalloc float[28];
        Span<float> hLn = stackalloc float[28];
        float[] hHid = new float[w.HandHid];
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int co = cid * 31;
            bool upg = raw[ro + w.CUpg] > 0;
            float ecost = Math.Clamp((float)raw[ro + w.CEcost], 0f, 5f);
            float canPlayF = canPlayArr[t] ? 1f : 0f;
            float glowGoldF = (raw[ro + w.CHflags] & 2) != 0 ? 1f : 0f;
            float isSlyF = isSlyArr[t] ? 1f : 0f;

            float cPois = upg ? w.CardTbl[co + 1] : w.CardTbl[co + 0];
            bool isStP = w.CardTbl[co + 2] > 0.5f, isAoeP = w.CardTbl[co + 3] > 0.5f;
            bool isBub = w.CardTbl[co + 4] > 0.5f, isBnc = w.CardTbl[co + 5] > 0.5f;
            bool isOb = w.CardTbl[co + 6] > 0.5f, isAcc = w.CardTbl[co + 7] > 0.5f;
            bool isMir = w.CardTbl[co + 8] > 0.5f, isCw = w.CardTbl[co + 9] > 0.5f;
            bool isHaze = isAoeP && !isOb;

            float stAdd = allFoesHaveArt ? 0f : cPois;
            float stDelta = MathF.Max(0f, PoisonEotUncapped(maxPSt + stAdd, trigNow) - PoisonEotUncapped(maxPSt, trigNow));
            bool stLethal = hasStNl && stAdd > 0f && PoisonEotUncapped(pCloseSt + stAdd, trigNow) >= hpCloseSt;

            float bubAdd = anyFoePoisNoArt ? cPois : 0f;
            float bubDelta = MathF.Max(0f, PoisonEotUncapped(maxPBub + bubAdd, trigNow) - PoisonEotUncapped(maxPBub, trigNow));
            bool bubLethal = hasBubNl && bubAdd > 0f && PoisonEotUncapped(pCloseBub + bubAdd, trigNow) >= hpCloseBub;

            float bncB = upg ? 4f : 3f;
            float bncSingle = 3f * MathF.Max(0f, bncB - singleFoeArt);
            float bncMulti = nNoArtFoes > 0.5f ? (3f * bncB) / MathF.Max(1f, nValidFoes) : 0f;
            float bncAdd = isSingleFoe ? bncSingle : bncMulti;
            float bncDelta = MathF.Max(0f, PoisonEotUncapped(maxPSt + bncAdd, trigNow) - PoisonEotUncapped(maxPSt, trigNow)) * (isSingleFoe ? 1f : MathF.Max(1f, nNoArtFoes));
            bool bncLethal = hasStNl && bncAdd > 0f && PoisonEotUncapped(pCloseSt + bncAdd, trigNow) >= hpCloseSt;

            float obDelta = upg ? ob1Delta : ob0Delta, obTotal = upg ? ob1Total : ob0Total, obMirDelta = upg ? ob1MirDelta : ob0MirDelta;
            bool obLethal = upg ? ob1Lethal : ob0Lethal;
            float hzDelta = upg ? hz1Delta : hz0Delta; bool hzLethal = upg ? hz1Lethal : hz0Lethal;
            float acDelta = upg ? ac2Delta : ac1Delta; bool acLethal = upg ? ac2Lethal : ac1Lethal;

            float cardEotDelta = (isStP ? stDelta : 0f) + (isBub ? bubDelta : 0f) + (isBnc ? bncDelta : 0f) + (isHaze ? hzDelta : 0f) + (isOb ? obDelta : 0f) + (isAcc ? acDelta : 0f);
            float cardTrigLethal = ((isStP && stLethal) || (isBub && bubLethal) || (isBnc && bncLethal) || (isHaze && hzLethal) || (isOb && obLethal) || (isAcc && acLethal)) ? 1f : 0f;
            float cardPoisBlocked = (((isStP || isHaze) && allFoesHaveArt)
                || (isBub && !anyFoePoisNoArt && hasValidFoe)
                || (isBnc && allFoesHaveArt && bncAdd <= 0f)
                || (isOb && allFoesHaveArt && totalPoisAlive <= 0.5f)) ? 1f : 0f;

            float cardMirAdd = (isStP ? stAdd : 0f) + (isBub ? bubAdd : 0f)
                + (isBnc ? (isSingleFoe ? bncSingle : 3f * bncB * (nNoArtFoes / MathF.Max(1f, nValidFoes))) : 0f)
                + (isHaze ? cPois * nNoArtFoes : 0f);
            float cardMirSigned = cardMirAdd + (isOb ? obMirDelta : 0f);
            float bubUnlock = ((isStP || isHaze || isBnc) && !allFoesHaveArt && !anyFoePoisNoArt && hasPlayBubble) ? 1f : 0f;
            float playPoisBeforeMir = hasPlayMirF * Symlog(cardMirSigned) + 0.5f * bubUnlock;

            float isDrawF = w.CardTbl[co + 29];
            float cwDrawOrder = (isCw ? Math.Clamp(handDrawCnt / 4f, 0f, 2f) : 0f) + isDrawF * Symlog(corrosive) - isDrawF * hasPlayCwF;
            float accScaleCtx = ((isStP || isBub || isBnc || isAoeP) ? Symlog(acc) : 0f) + (isAcc ? Symlog(totalPoisAlive + handAddPoison) : 0f);

            float isDiscF = w.CardTbl[co + 11];
            float discClearsWither = isDiscF * Math.Clamp(handWitherCnt / 4f, 0f, 2f) * (1f + wlpActive);
            float cardWitherWarn = w.CardTbl[co + 18] + 0.5f * w.CardTbl[co + 19] - w.CardTbl[co + 10] * hasWpOrWither;

            float otherSlyCnt = MathF.Max(0f, handSlyCnt - isSlyF);
            float otherSlyCost = MathF.Max(0f, handSlyCostSum - isSlyF * ecost);
            float otherNonSlySkillCost = MathF.Max(0f, handNonSlySkillCost - w.CardTbl[co + 22] * (1f - isSlyF) * ecost);
            float htSyn = w.CardTbl[co + 13] * Math.Clamp(otherNonSlySkillCost / 5f, 0f, 2f) * hasPlayDiscF
                + w.CardTbl[co + 14] * (0.5f + 0.5f * hasPlayDiscF) + isSlyF * masterPlanner * 0.25f;

            float cardShivCnt = (upg ? w.CardTbl[co + 25] : w.CardTbl[co + 24]) + w.CardTbl[co + 27] * MathF.Max(0f, handSize - 1f);
            float isShivOrGenF = (w.CardTbl[co + 26] > 0.5f || cardShivCnt > 0.5f) ? 1f : 0f;
            float shivEngCross = isShivOrGenF * Symlog(shivPayoffPow) + w.CardTbl[co + 28] * Math.Clamp(handShivGenCnt / 4f, 0f, 2f);
            float shivTrigWp = (hasWp && (1f + cardShivCnt) >= wpMin - 0.5f && cardShivCnt > 0.5f) ? nextWitherNorm : 0f;
            float enrSkillPen = w.CardTbl[co + 22] * foeEnrageActive * Math.Clamp(foeEnrageMax / 5f, 0f, 2f);
            float aiBlurCarry = Math.Clamp(w.CardTbl[co + 30] + 0.5f * w.CardTbl[co + 23], 0f, 1f) * ((blur > 0.5f ? 1f : 0f) + Symlog(afterimage));

            hIn[0] = Symlog(cardEotDelta);
            hIn[1] = cardTrigLethal;
            hIn[2] = allFoesPoisLethal ? 1f : 0f;
            hIn[3] = isOb ? Symlog(obTotal) : 0f;
            hIn[4] = cardPoisBlocked;
            hIn[5] = playPoisBeforeMir;
            hIn[6] = isMir ? Symlog(totalPoisAlive) : 0f;
            hIn[7] = isMir ? Symlog(handAddPoison) : 0f;
            hIn[8] = cwDrawOrder;
            hIn[9] = accScaleCtx;
            hIn[10] = wlpFill;
            hIn[11] = wlpWitherChoke;
            hIn[12] = discClearsWither;
            hIn[13] = cardWitherWarn;
            hIn[14] = isSlyF;
            hIn[15] = isSlyF * hasPlayDiscF * (ecost / 3f);
            hIn[16] = isDiscF * Math.Clamp(otherSlyCnt / 4f, 0f, 2f) * (1f + 0.5f * w.CardTbl[co + 12]);
            hIn[17] = isDiscF * Symlog(otherSlyCost);
            hIn[18] = isDiscF * Math.Clamp((handRefCnt + handTacCnt) / 3f, 0f, 2f);
            hIn[19] = htSyn;
            hIn[20] = glowGoldF;
            hIn[21] = Math.Clamp(cardShivCnt / 4f, 0f, 2f);
            hIn[22] = shivEngCross;
            hIn[23] = wp1Cost;
            hIn[24] = shivTrigWp;
            hIn[25] = enrSkillPen;
            hIn[26] = aiBlurCarry;
            hIn[27] = canPlayF * (1f + w.CardTbl[co + 22] * (burst > 0.5f ? 1f : 0f));

            float absSum = 0f;
            for (int k = 0; k < 28; k++) absSum += MathF.Abs(hIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, w.HandInW, w.HandInB, hHid, 28, w.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, w.HandOutW, tmpD, w.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // Branch 2: Combat Zone.CHOICE (16 dims)
        if (inCombat && isCardSelect)
        {
            float isDiscPF = isDiscardPrompt ? 1f : 0f;
            float isPosPF = isPositivePickPrompt ? 1f : 0f;
            float isHtPF = isHandTrickPrompt ? 1f : 0f;
            float underThreatF = incomingDmg > actBlock + 0.5f ? 1f : 0f;

            Span<float> chIn = stackalloc float[16];
            Span<float> chLn = stackalloc float[16];
            float[] chHid = new float[w.ChoiceHid];
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard) continue;
                int ro = t * W;
                int cSeat = raw[ro + w.CSeat];
                if (raw[ro + w.CZone] != ZoneChoice || (cSeat != actSeat && cSeat >= 0)) continue;
                int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
                int co = cid * 31;
                float ecostRaw = raw[ro + w.CEcost];
                float ecost = Math.Clamp(ecostRaw, 0f, 5f);
                int kw = raw[ro + w.CKw];
                bool isSly = (((kw >> SC_KW_BIT_SLY) & 1) != 0) || w.CardTbl[co + 15] > 0.5f;
                float isSlyF = isSly ? 1f : 0f;
                bool isUnplayKw = ((kw >> SC_KW_BIT_UNPLAYABLE) & 1) != 0;
                bool costsX = (raw[ro + w.CCflags] & 1) != 0;

                float cRef = w.CardTbl[co + 16], cTac = w.CardTbl[co + 17], cWit = w.CardTbl[co + 18], cJunk = w.CardTbl[co + 19];
                float cBasic = w.CardTbl[co + 20], cKeep = w.CardTbl[co + 21] * (1f - isSlyF);
                float cUnaff = (isUnplayKw || raw[ro + w.CUnplay] != 0 || (!costsX && ecostRaw > actEnergy + 0.5f)) ? 1f : 0f;

                chIn[0] = isDiscPF;
                chIn[1] = isPosPF;
                chIn[2] = isSlyF;
                chIn[3] = isSlyF * (ecost / 3f);
                chIn[4] = cRef;
                chIn[5] = cTac;
                chIn[6] = cWit;
                chIn[7] = cWit * (1f + wlpActive) * nextWitherNorm;
                chIn[8] = cJunk;
                chIn[9] = cUnaff;
                chIn[10] = cBasic;
                chIn[11] = cKeep;
                chIn[12] = w.CardTbl[co + 23] * (1f - isSlyF) * underThreatF;
                chIn[13] = isDiscPF * isSlyF * (1f + 0.5f * cRef + 0.5f * cTac + 0.3f * (ecost / 3f));
                chIn[14] = isDiscPF * (1.5f * cWit * (1f + wlpActive) + cJunk);
                chIn[15] = isHtPF * w.CardTbl[co + 22] * (1f - isSlyF) * (ecost / 3f) + (1f - isHtPF) * selRemNorm;

                float absSum = 0f;
                for (int k = 0; k < 16; k++) absSum += MathF.Abs(chIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(chIn, chLn);
                    LinearInto(chLn, w.ChoiceInW, w.ChoiceInB, chHid, 16, w.ChoiceHid);
                    GeluTanhInPlace(chHid);
                    LinearNoBiasInto(chHid, w.ChoiceOutW, tmpD, w.ChoiceHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }

        // Branch 3: Ent.CREATURE Living Enemies (10 dims)
        if (inCombat)
        {
            Span<float> cIn = stackalloc float[10];
            Span<float> cLn = stackalloc float[10];
            float[] cHid = new float[w.CreHid];
            float totPoisSym = Symlog(totalPoisAlive);
            for (int t = 0; t < T; t++)
            {
                if (!isFoeAlive[t]) continue;
                int ro = t * W;
                float hp = raw[ro + w.CrHp];
                int cm = raw[ro + w.CrModel];
                bool isQ = w.CrModelQueen > 0 && cm == w.CrModelQueen;
                bool isA = w.CrModelAmalgam > 0 && cm == w.CrModelAmalgam;
                bool hasWpE = wpE[t] < 900f;

                cIn[0] = Symlog(eotNow[t]);
                cIn[1] = foePoisLethal[t] ? 1f : 0f;
                cIn[2] = Math.Clamp(eotNow[t] / MathF.Max(1f, hp), 0f, 2f);
                cIn[3] = totPoisSym;
                cIn[4] = artE[t] > 0.5f ? 1f : 0f;
                cIn[5] = Symlog(artE[t]);
                cIn[6] = (isA && hasQueen) ? 1f : (isQ ? -1f : 0f);
                cIn[7] = enrE[t] > 0.5f ? Math.Clamp(enrE[t] / 5f, 0f, 2f) : 0f;
                cIn[8] = hasWpE ? Math.Clamp(wpE[t], 0f, 12f) / 6f : 0f;
                cIn[9] = (hasWpE && wpE[t] <= 1.5f) ? nextWitherNorm : 0f;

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
    }

    private void ApplySilentControlV2PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, float[] tmpD)
    {
        SilentControlV2Data w = _silentControlV2!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        int inCombatSum = 0, actSeat = 0;
        float combatRound = 0f;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                inCombatSum += raw[ro + w.GInCombat];
                combatRound += MathF.Max(1f, raw[ro + w.GRound]);
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
            }
        }
        bool inCombat = inCombatSum > 0;
        combatRound = MathF.Max(1f, combatRound);
        float nextWitherDmg = 3f * (1f + MathF.Floor(MathF.Max(0f, combatRound - 1f) / 3f));

        float seatHp = 0f, seatBlock = 0f, seatHandCnt = 0f, pCrHp = 0f, pCrBlk = 0f;
        bool[] isActSeat = new bool[T], isActPlayer = new bool[T], isFoeAny = new bool[T], isFoeAlive = new bool[T], isFoeHittable = new bool[T];
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat && raw[ro + w.SSeat] == actSeat)
            {
                isActSeat[t] = true;
                seatHp += MathF.Max(0f, raw[ro + w.SHp]);
                seatBlock += MathF.Max(0f, raw[ro + w.SBlock]);
                seatHandCnt += MathF.Max(0f, raw[ro + w.SHandCnt]);
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + w.CrKind];
                if (ck == CreatureKindPlayer && raw[ro + w.CrSeat] == actSeat)
                {
                    isActPlayer[t] = true;
                    pCrHp += MathF.Max(0f, raw[ro + w.CrHp]);
                    pCrBlk += MathF.Max(0f, raw[ro + w.CrBlock]);
                }
                else if (ck == CreatureKindEnemy && inCombat)
                {
                    isFoeAny[t] = true;
                    if (raw[ro + w.CrAlive] == 1 && raw[ro + w.CrHp] > 0)
                    {
                        isFoeAlive[t] = true;
                        if (raw[ro + w.CrHit] == 1) isFoeHittable[t] = true;
                    }
                }
            }
        }
        float actHp = MathF.Max(1f, MathF.Max(seatHp, pCrHp));
        float actBlock = MathF.Max(seatBlock, pCrBlk);

        // 2. Powers, Intents, Calc6
        float acc = 0f, pVuln = 0f, pWeak = 0f, pFrail = 0f, pStr = 0f, pDex = 0f, pIntang = 0f, pBuffer = 0f;
        float pDisint = 0f, pConstrict = 0f, pChains = 0f, pRinging = 0f, pSurrounded = 0f;
        float[] pE = new float[T], artE = new float[T], enrE = new float[T], adapE = new float[T], intangE = new float[T];
        float[] slipE = new float[T], nemE = new float[T], vsparkE = new float[T], reattachE = new float[T], plowE = new float[T];
        float[] crabE = new float[T], backLE = new float[T], backRE = new float[T], sandpitE = new float[T], wpE = new float[T];
        float[] foeIncDmg = new float[T], foeAtkHits = new float[T], foeSbInt = new float[T];
        float tc6Cnt = 0f, tc6Facing = 0f, tc6FlipDelta = 0f;
        float[] fc6Cnt = new float[T], fc6Bs = new float[T];
        Array.Fill(wpE, 999f);
        int dmgCol = actSeat == 0 ? w.InDmg0 : (actSeat == 1 ? w.InDmg1 : (actSeat == 2 ? w.InDmg2 : w.InDmg3));

        void Accum(int rStart, int rEnd)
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
                    float amtRaw = raw[ro + w.PwAmt];
                    float amt = MathF.Max(0f, amtRaw);
                    if (isActPlayer[own])
                    {
                        if (pid == w.IdPwAccelerant) acc += amt;
                        if (pid == w.IdPwVuln) pVuln += MathF.Max(1f, amt);
                        if (pid == w.IdPwWeak) pWeak += MathF.Max(1f, amt);
                        if (pid == w.IdPwFrail) pFrail += MathF.Max(1f, amt);
                        if (pid == w.IdPwStr) pStr += amtRaw;
                        if (pid == w.IdPwDex) pDex += amtRaw;
                        if (pid == w.IdPwIntangible) pIntang += MathF.Max(1f, amt);
                        if (pid == w.IdPwBuffer) pBuffer += MathF.Max(1f, amt);
                        if (pid == w.IdPwDisint) pDisint += amt;
                        if (pid == w.IdPwConstrict) pConstrict += amt;
                        if (pid == w.IdPwChains) pChains += MathF.Max(1f, amt);
                        if (pid == w.IdPwRinging) pRinging += MathF.Max(1f, amt);
                        if (pid == w.IdPwSurrounded) pSurrounded += MathF.Max(1f, amt);
                    }
                    if (isFoeAny[own])
                    {
                        if (pid == w.IdPwPoison) pE[own] += amt;
                        if (pid == w.IdPwArtifact) artE[own] += amt;
                        if (pid == w.IdPwEnrage) enrE[own] += amt;
                        if (pid == w.IdPwAdaptable) adapE[own] += MathF.Max(1f, amt);
                        if (pid == w.IdPwIntangible) intangE[own] += MathF.Max(1f, amt);
                        if (pid == w.IdPwSlippery) slipE[own] += amt;
                        if (pid == w.IdPwNemesis) nemE[own] += MathF.Max(1f, amt);
                        if (pid == w.IdPwVitalSpark) vsparkE[own] += amt;
                        if (pid == w.IdPwReattach) reattachE[own] += MathF.Max(1f, amt);
                        if (pid == w.IdPwPlow) plowE[own] += amt;
                        if (pid == w.IdPwCrabRage) crabE[own] += MathF.Max(1f, amt);
                        if (pid == w.IdPwBackLeft) backLE[own] += MathF.Max(1f, amt);
                        if (pid == w.IdPwBackRight) backRE[own] += MathF.Max(1f, amt);
                        if (pid == w.IdPwSandpit) sandpitE[own] += amt;
                        if (isFoeAlive[own] && pid == w.IdPwWp && amt > 0f && amt < wpE[own]) wpE[own] = amt;
                    }
                }
                else if (et == EntIntent && isFoeAlive[own])
                {
                    float dmgS = MathF.Max(0f, raw[ro + dmgCol]);
                    float hitsS = MathF.Max(1f, raw[ro + w.InHits]);
                    if (dmgS > 0f) { foeIncDmg[own] += dmgS * hitsS; foeAtkHits[own] += hitsS; }
                    int it = raw[ro + w.InType];
                    if ((w.IdIntStatus > 0 && it == w.IdIntStatus) || (w.IdIntBuff > 0 && it == w.IdIntBuff))
                        foeSbInt[own] += 1f;
                }
                else if (w.HasTc6 && et == EntTurnCalc6 && isActSeat[own])
                {
                    tc6Cnt += 1f;
                    tc6Facing += raw[ro + w.Tc6Facing];
                    tc6FlipDelta += raw[ro + w.Tc6FlipDelta];
                }
                else if (w.HasFc6 && et == EntFoeCalc6 && isFoeAlive[own])
                {
                    fc6Cnt[own] += 1f;
                    int bits = ((int)raw[ro + w.Fc6FlagsLo] & 0x7FFF) | (((int)raw[ro + w.Fc6FlagsHi] & 0x7FFF) << 15);
                    if ((bits & 16384) != 0) fc6Bs[own] += 1f;
                }
            }
        }
        if (v0 > k0) Accum(k0, v0);
        Accum(0, T);

        bool pIntangB = pIntang > 0.5f, pBufferB = pBuffer > 0.5f, pChainsB = pChains > 0.5f, pRingingB = pRinging > 0.5f, pSurroundedB = pSurrounded > 0.5f;
        float vulnMult = pVuln > 0.5f ? 1.5f : 1f;
        float weakMult = pWeak > 0.5f ? 0.75f : 1f;
        float frailMult = pFrail > 0.5f ? 0.75f : 1f;

        // 4. Optional Ent.VAR scan over ALL rows 0..N
        float[] varDmg = new float[T], varBlk = new float[T], varHpl = new float[T], varStrl = new float[T];
        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntVar) continue;
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;
            if ((raw[ro + w.VFlags] & NC_VAR_FLAG_ENCHANTMENT) != 0 || raw[ro + w.VTgt] >= 0) continue;
            int vid = raw[ro + w.VVid];
            float vsh = MathF.Max(0f, raw[ro + w.VShown]);
            if ((w.IdVarDmg > 0 && vid == w.IdVarDmg) || (w.IdVarCalcDmg > 0 && vid == w.IdVarCalcDmg)) { if (vsh > varDmg[own]) varDmg[own] = vsh; }
            if ((w.IdVarBlk > 0 && vid == w.IdVarBlk) || (w.IdVarCalcBlk > 0 && vid == w.IdVarCalcBlk)) { if (vsh > varBlk[own]) varBlk[own] = vsh; }
            if (w.IdVarHploss > 0 && vid == w.IdVarHploss) { if (vsh > varHpl[own]) varHpl[own] = vsh; }
            if ((w.IdVarStrloss > 0 && vid == w.IdVarStrloss) || (w.IdVarEnStrloss > 0 && vid == w.IdVarEnStrloss)) { if (vsh > varStrl[own]) varStrl[own] = vsh; }
        }

        // 3. Capped vs Uncapped Poison EOT & Enemy summaries
        float trigNow = 1f + acc, trigOb = 2f * trigNow;
        float[] uncEot = new float[T], capEot = new float[T], effHp = new float[T];
        bool[] uncLethal = new bool[T], capLethal = new bool[T];
        float incomingDmg = 0f, totalFoeAtkHits = 0f, wpMin = 999f;
        float nValidFoes = 0f, totalPoisAlive = 0f, nNoArtFoes = 0f, singleFoeArt = 0f, maxFoeHp = 0f;
        bool anyUncNotLethal = false, anyCapNotLethal = false, anyFoePoisNoArt = false, foeHasRevive = false;
        bool hasEnrFoe = false, anyEnrNotDead = false, hasAdapFoe = false, anyAdapNotDead = false;
        float enrMax = 0f, enrFoeHits = 0f, enrMinEffHp = 1e9f, adapRemHp = 1e9f, vsparkSum = 0f;
        bool hasPlowFoe = false, hasSandpit = false, anySandpitNotDead = false;
        float plowGap = 1e9f, sandpitMin = 999f, sandpitRemHp = 1e9f;
        float nCrabAlive = 0f, crabMinEff = 1e9f, crabMaxEff = 0f;
        float ob0CapD = 0f, ob1CapD = 0f, ob0UncD = 0f, ob1UncD = 0f;
        float hz0CapD = 0f, hz1CapD = 0f, hz0UncD = 0f, hz1UncD = 0f;
        float ac1CapD = 0f, ac2CapD = 0f, ac1UncD = 0f, ac2UncD = 0f;

        bool[] isReattachSeg = new bool[T], isReattachAlive = new bool[T];
        float nReattachTotal = 0f, nReattachReviving = 0f, minReattachEff = 1e9f, maxReattachEff = -1f;
        int reFirstTop1 = T + 1;
        bool hasQueen = false, hasAmalgam = false;
        float queenHp = 0f;

        for (int t = 0; t < T; t++)
        {
            if (isFoeAny[t])
            {
                int cm = raw[t * W + w.CrModel];
                bool isDeci = (w.CrModelDeciF > 0 && cm == w.CrModelDeciF) || (w.CrModelDeciM > 0 && cm == w.CrModelDeciM) || (w.CrModelDeciB > 0 && cm == w.CrModelDeciB);
                if (reattachE[t] > 0.5f || isDeci)
                {
                    isReattachSeg[t] = true; nReattachTotal += 1f;
                    if (isFoeHittable[t]) isReattachAlive[t] = true;
                    else nReattachReviving += 1f;
                }
            }
            if (!isFoeAlive[t]) continue;
            int ro = t * W;
            float hp = raw[ro + w.CrHp];
            bool intg = intangE[t] > 0.5f;
            float ue = PoisonEotUncapped(pE[t], trigNow);
            float ce = PoisonEotCapped(pE[t], trigNow, intg, slipE[t]);
            uncEot[t] = ue; capEot[t] = ce; effHp[t] = MathF.Max(0f, hp - ce);
            uncLethal[t] = ue >= hp; capLethal[t] = ce >= hp;

            incomingDmg += foeIncDmg[t];
            totalFoeAtkHits += foeAtkHits[t];
            if (wpE[t] < 900f && wpE[t] < wpMin) wpMin = wpE[t];
            totalPoisAlive += pE[t];
            vsparkSum += vsparkE[t];

            ac1CapD += MathF.Max(0f, PoisonEotCapped(pE[t], trigNow + 1f, intg, slipE[t]) - ce);
            ac2CapD += MathF.Max(0f, PoisonEotCapped(pE[t], trigNow + 2f, intg, slipE[t]) - ce);
            ac1UncD += MathF.Max(0f, PoisonEotUncapped(pE[t], trigNow + 1f) - ue);
            ac2UncD += MathF.Max(0f, PoisonEotUncapped(pE[t], trigNow + 2f) - ue);

            if (sandpitE[t] > 0.5f)
            {
                hasSandpit = true;
                if (sandpitE[t] < sandpitMin) sandpitMin = sandpitE[t];
                if (!capLethal[t]) anySandpitNotDead = true;
                if (effHp[t] < sandpitRemHp) sandpitRemHp = effHp[t];
            }

            if (!isFoeHittable[t]) continue;
            nValidFoes += 1f;
            singleFoeArt += artE[t];
            if (hp > maxFoeHp) maxFoeHp = hp;
            if (!uncLethal[t]) anyUncNotLethal = true;
            if (!capLethal[t]) anyCapNotLethal = true;
            if (adapE[t] > 0.5f || reattachE[t] > 0.5f) foeHasRevive = true;

            bool noArt = artE[t] <= 0.5f;
            if (noArt) { nNoArtFoes += 1f; if (pE[t] > 0.5f) anyFoePoisNoArt = true; }

            ob0CapD += MathF.Max(0f, PoisonEotCapped(noArt ? pE[t] + 9f : pE[t], trigOb, intg, slipE[t]) - ce);
            ob1CapD += MathF.Max(0f, PoisonEotCapped(noArt ? pE[t] + 12f : pE[t], trigOb, intg, slipE[t]) - ce);
            ob0UncD += MathF.Max(0f, PoisonEotUncapped(noArt ? pE[t] + 9f : pE[t], trigOb) - ue);
            ob1UncD += MathF.Max(0f, PoisonEotUncapped(noArt ? pE[t] + 12f : pE[t], trigOb) - ue);
            hz0CapD += MathF.Max(0f, PoisonEotCapped(noArt ? pE[t] + 4f : pE[t], trigNow, intg, slipE[t]) - ce);
            hz1CapD += MathF.Max(0f, PoisonEotCapped(noArt ? pE[t] + 6f : pE[t], trigNow, intg, slipE[t]) - ce);
            hz0UncD += MathF.Max(0f, PoisonEotUncapped(noArt ? pE[t] + 4f : pE[t], trigNow) - ue);
            hz1UncD += MathF.Max(0f, PoisonEotUncapped(noArt ? pE[t] + 6f : pE[t], trigNow) - ue);

            if (enrE[t] > 0.5f)
            {
                hasEnrFoe = true;
                if (enrE[t] > enrMax) enrMax = enrE[t];
                enrFoeHits += foeAtkHits[t];
                if (effHp[t] < enrMinEffHp) enrMinEffHp = effHp[t];
                if (!capLethal[t]) anyEnrNotDead = true;
            }
            if (adapE[t] > 0.5f)
            {
                hasAdapFoe = true;
                if (effHp[t] < adapRemHp) adapRemHp = effHp[t];
                if (!capLethal[t]) anyAdapNotDead = true;
            }
            if (plowE[t] > 0.5f)
            {
                hasPlowFoe = true;
                float pg = MathF.Max(0f, hp - plowE[t]);
                if (pg < plowGap) plowGap = pg;
            }
            if (crabE[t] > 0.5f)
            {
                nCrabAlive += 1f;
                if (effHp[t] < crabMinEff) crabMinEff = effHp[t];
                if (effHp[t] > crabMaxEff) crabMaxEff = effHp[t];
            }
            if (isReattachAlive[t])
            {
                if (effHp[t] < minReattachEff) minReattachEff = effHp[t];
                if (effHp[t] > maxReattachEff) maxReattachEff = effHp[t];
            }
            int cm2 = raw[ro + w.CrModel];
            if (w.CrModelQueen > 0 && cm2 == w.CrModelQueen) { hasQueen = true; if (hp > queenHp) queenHp = hp; }
            if (w.CrModelAmalgam > 0 && cm2 == w.CrModelAmalgam) hasAmalgam = true;
        }
        bool hasValidFoe = nValidFoes > 0.5f;
        bool allFoesUncLethal = hasValidFoe && !anyUncNotLethal;
        bool allFoesCapLethal = hasValidFoe && !anyCapNotLethal;
        bool allFoesHaveArt = hasValidFoe && nNoArtFoes < 0.5f;
        bool nHitIsOne = nValidFoes > 0.5f && nValidFoes < 1.5f;
        bool wpIsOne = wpMin < 900f && wpMin <= 1.5f;
        bool allEnrDead = hasEnrFoe && !anyEnrNotDead;
        bool allAdapDead = hasAdapFoe && !anyAdapNotDead;
        bool hasVspark = vsparkSum > 0.5f;
        bool sandpitIsOne = hasSandpit && sandpitMin <= 1.5f;
        bool isMultiReattach = nReattachTotal >= 1.5f;

        // Reattach top1 / top2
        float reTop2 = -1f;
        for (int t = 0; t < T; t++)
        {
            if (isReattachAlive[t] && effHp[t] >= maxReattachEff - 1e-4f) { reFirstTop1 = t; break; }
        }
        for (int t = 0; t < T; t++)
        {
            if (isReattachAlive[t] && t != reFirstTop1 && effHp[t] > reTop2) reTop2 = effHp[t];
        }
        float maxReattachEffClamped = MathF.Max(0f, maxReattachEff);

        // Best ST / Bubble target preserving Intangible & Slippery
        bool hasStNl = false, hasBubNl = false;
        for (int t = 0; t < T; t++)
        {
            if (!isFoeHittable[t] || artE[t] > 0.5f || capLethal[t]) continue;
            hasStNl = true;
            if (pE[t] > 0.5f) hasBubNl = true;
        }
        float bestStScore = -1e9f, bestBubScore = -1e9f;
        for (int t = 0; t < T; t++)
        {
            if (!isFoeHittable[t] || artE[t] > 0.5f) continue;
            float sc = pE[t] + (intangE[t] > 0.5f ? -1000f : 0f) - 2f * slipE[t];
            if ((!hasStNl || !capLethal[t]) && sc > bestStScore) bestStScore = sc;
            if (pE[t] > 0.5f && (!hasBubNl || !capLethal[t]) && sc > bestBubScore) bestBubScore = sc;
        }
        float stP = 0f, stSlip = 0f, bubP = 0f, bubSlip = 0f;
        bool stInt = false, bubInt = false, foundSt = false, foundBub = false;
        for (int t = 0; t < T; t++)
        {
            if (!isFoeHittable[t] || artE[t] > 0.5f) continue;
            float sc = pE[t] + (intangE[t] > 0.5f ? -1000f : 0f) - 2f * slipE[t];
            if (!foundSt && (!hasStNl || !capLethal[t]) && sc >= bestStScore - 0.5f)
            {
                foundSt = true; stP = pE[t]; stInt = intangE[t] > 0.5f; stSlip = slipE[t];
            }
            if (!foundBub && pE[t] > 0.5f && (!hasBubNl || !capLethal[t]) && sc >= bestBubScore - 0.5f)
            {
                foundBub = true; bubP = pE[t]; bubInt = intangE[t] > 0.5f; bubSlip = slipE[t];
            }
        }

        // Surrounded facing-flip savings
        bool tc6Present = tc6Cnt > 0.5f;
        bool facingRight = tc6Present ? (tc6Facing > 0.5f && tc6Facing < 1.5f) : pSurroundedB;
        bool facingLeft = tc6Present && tc6Facing > 1.5f;
        bool[] isBackstab = new bool[T], isFrontArm = new bool[T];
        float backInc = 0f, frontInc = 0f;
        for (int t = 0; t < T; t++)
        {
            if (!isFoeHittable[t]) continue;
            bool hasBackPw = backLE[t] > 0.5f || backRE[t] > 0.5f;
            bool fbBs = hasBackPw && ((facingRight && backLE[t] > 0.5f) || (facingLeft && backRE[t] > 0.5f));
            bool bs = fc6Cnt[t] > 0.5f ? fc6Bs[t] > 0.5f : fbBs;
            isBackstab[t] = bs;
            isFrontArm[t] = hasBackPw && !bs;
            if (bs) backInc += foeIncDmg[t];
            if (isFrontArm[t]) frontInc += foeIncDmg[t];
        }
        float flipSavings = tc6Present ? -tc6FlipDelta : (backInc / 3f - 0.5f * frontInc);

        // 5. Hand pass 1: pre-Poison EOT damage, per-card dmg/blk/cap_delta, Bound & Ringing ranking
        bool[] isHand = new bool[T], canPlayArr = new bool[T];
        float handCnt = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntCard && inCombat && raw[t * W + w.CZone] == ZoneHand && raw[t * W + w.CSeat] == actSeat)
            {
                isHand[t] = true;
                handCnt += 1f;
                canPlayArr[t] = (raw[t * W + w.CHflags] & 1) != 0;
            }
        }
        float handSize = Math.Clamp(MathF.Max(handCnt, seatHandCnt), 0f, 12f);

        float[] cardDmg = new float[T], cardBlkEff = new float[T], cardDefVal = new float[T], effSelfHpl = new float[T];
        float[] otherBlkEotEff = new float[T], unblkEotEff = new float[T], cardCapDelta = new float[T], cardUncDelta = new float[T];
        float handWitherCnt = 0f, handEotBlkCards = 0f, unblockableEotNow = 0f, maxHandKillPot = 0f;

        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W, cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1), co = cid * 31;
            bool upg = raw[ro + w.CUpg] > 0;

            bool isAtk = w.CardTbl[co + 9] > 0.5f;
            float cHits = upg ? w.CardTbl[co + 16] : w.CardTbl[co + 15];
            float catDmg = upg ? w.CardTbl[co + 14] : w.CardTbl[co + 13];
            float catDmgTot = (isAtk && catDmg > 0f) ? MathF.Max(0f, (catDmg + pStr) * weakMult) * cHits : 0f;
            cardDmg[t] = isAtk ? (varDmg[t] > 0f ? varDmg[t] * cHits : catDmgTot) : 0f;

            float catBlkRaw = upg ? w.CardTbl[co + 18] : w.CardTbl[co + 17];
            float catBlkAdj = catBlkRaw > 0f ? MathF.Max(0f, (catBlkRaw + pDex) * frailMult) : 0f;
            float cBlkRaw = varBlk[t] > 0f ? varBlk[t] : catBlkAdj;
            if (w.CardTbl[co + 8] > 0.5f) cBlkRaw = MathF.Max(cBlkRaw, totalPoisAlive);
            cardBlkEff[t] = w.CardTbl[co + 30] > 0.5f ? 0.5f * cBlkRaw : cBlkRaw;

            float catStrl = upg ? w.CardTbl[co + 20] : w.CardTbl[co + 19];
            float cStrl = varStrl[t] > 0f ? varStrl[t] : catStrl;
            cardDefVal[t] = cardBlkEff[t] + cStrl * totalFoeAtkHits;

            float catHpl = upg ? w.CardTbl[co + 28] : w.CardTbl[co + 27];
            float rawHpl = catHpl > 0f ? (varHpl[t] > 0f ? varHpl[t] : catHpl) : 0f;
            effSelfHpl[t] = pBufferB ? 0f : (pIntangB ? MathF.Min(rawHpl, 1f) : rawHpl);

            float wDmg = w.CardTbl[co + 21] > 0.5f ? MathF.Max(varDmg[t], nextWitherDmg) : 0f;
            float wDmgEff = pIntangB ? (wDmg > 0f ? 1f : 0f) : wDmg;
            otherBlkEotEff[t] = pIntangB ? (w.CardTbl[co + 22] > 0f ? 1f : 0f) : w.CardTbl[co + 22];
            float uBase = w.CardTbl[co + 23] + w.CardTbl[co + 24] * handSize;
            unblkEotEff[t] = pIntangB ? (uBase > 0f ? 1f : 0f) : uBase;
            handWitherCnt += w.CardTbl[co + 21];
            handEotBlkCards += wDmgEff + otherBlkEotEff[t];
            unblockableEotNow += unblkEotEff[t];

            // Capped vs Uncapped poison deltas
            float cPois = upg ? w.CardTbl[co + 1] : w.CardTbl[co + 0];
            bool isStP = w.CardTbl[co + 2] > 0.5f, isAoeP = w.CardTbl[co + 3] > 0.5f;
            bool isBub = w.CardTbl[co + 4] > 0.5f, isBnc = w.CardTbl[co + 5] > 0.5f;
            bool isOb = w.CardTbl[co + 6] > 0.5f, isAcc = w.CardTbl[co + 7] > 0.5f;
            bool isHaze = isAoeP && !isOb;

            float stAdd = allFoesHaveArt ? 0f : cPois;
            float stCap = MathF.Max(0f, PoisonEotCapped(stP + stAdd, trigNow, stInt, stSlip) - PoisonEotCapped(stP, trigNow, stInt, stSlip));
            float stUnc = MathF.Max(0f, PoisonEotUncapped(stP + stAdd, trigNow) - PoisonEotUncapped(stP, trigNow));

            float bubAdd = anyFoePoisNoArt ? cPois : 0f;
            float bubCap = MathF.Max(0f, PoisonEotCapped(bubP + bubAdd, trigNow, bubInt, bubSlip) - PoisonEotCapped(bubP, trigNow, bubInt, bubSlip));
            float bubUnc = MathF.Max(0f, PoisonEotUncapped(bubP + bubAdd, trigNow) - PoisonEotUncapped(bubP, trigNow));

            float bncB = upg ? 4f : 3f;
            float bncAdd = nHitIsOne ? 3f * MathF.Max(0f, bncB - singleFoeArt) : (nNoArtFoes > 0.5f ? (3f * bncB) / MathF.Max(1f, nValidFoes) : 0f);
            float bncMult = nHitIsOne ? 1f : MathF.Max(1f, nNoArtFoes);
            float bncCap = MathF.Max(0f, PoisonEotCapped(stP + bncAdd, trigNow, stInt, stSlip) - PoisonEotCapped(stP, trigNow, stInt, stSlip)) * bncMult;
            float bncUnc = MathF.Max(0f, PoisonEotUncapped(stP + bncAdd, trigNow) - PoisonEotUncapped(stP, trigNow)) * bncMult;

            cardCapDelta[t] = (isStP ? stCap : 0f) + (isBub ? bubCap : 0f) + (isBnc ? bncCap : 0f)
                + (isHaze ? (upg ? hz1CapD : hz0CapD) : 0f) + (isOb ? (upg ? ob1CapD : ob0CapD) : 0f) + (isAcc ? (upg ? ac2CapD : ac1CapD) : 0f);
            cardUncDelta[t] = (isStP ? stUnc : 0f) + (isBub ? bubUnc : 0f) + (isBnc ? bncUnc : 0f)
                + (isHaze ? (upg ? hz1UncD : hz0UncD) : 0f) + (isOb ? (upg ? ob1UncD : ob0UncD) : 0f) + (isAcc ? (upg ? ac2UncD : ac1UncD) : 0f);
            if (canPlayArr[t]) maxHandKillPot += cardDmg[t] + cardCapDelta[t];
        }

        float powDisintEff = pIntangB ? (pDisint > 0.5f ? 1f : 0f) : pDisint;
        float powConstrictEff = pIntangB ? (pConstrict > 0.5f ? 1f : 0f) : pConstrict;
        float blockableEotNow = handEotBlkCards + powDisintEff + powConstrictEff;
        float prePoisonHpLossNow = MathF.Max(0f, blockableEotNow - actBlock) + unblockableEotNow;
        bool prePoisonSelfLethalNow = prePoisonHpLossNow >= actHp && prePoisonHpLossNow > 0f;
        float nextWitherEff = pIntangB ? 1f : nextWitherDmg;

        float incExcessNow = MathF.Max(0f, incomingDmg + blockableEotNow - actBlock) + unblockableEotNow;
        bool playerFacesLethal = incExcessNow >= actHp;
        bool underThreat = incExcessNow > 0.5f;

        // Bound & Ringing competing scores
        bool[] boundPlay = new bool[T], ringPlay = new bool[T], cardKillsAllDir = new bool[T], cardSavesTurnLethal = new bool[T], cardTriggersPlow = new bool[T];
        float[] boundScore = new float[T], ringScore = new float[T];
        float nBoundPlay = 0f, maxBoundScore = -1e9f, nRingPlay = 0f, maxRingScore = -1e9f;

        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W, cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1), co = cid * 31;
            float ecost = Math.Clamp((float)raw[ro + w.CEcost], 0f, 5f);
            bool isAoe = w.CardTbl[co + 11] > 0.5f;
            bool killsAll = hasValidFoe && !foeHasRevive && cardDmg[t] >= maxFoeHp && (nHitIsOne || isAoe) && cardDmg[t] > 0f;
            cardKillsAllDir[t] = killsAll;
            bool savesLethal = playerFacesLethal && cardDefVal[t] >= MathF.Max(1f, incExcessNow - actHp + 1f);
            cardSavesTurnLethal[t] = savesLethal;
            bool trigPlow = hasPlowFoe && cardDmg[t] >= plowGap && cardDmg[t] > 0f;
            cardTriggersPlow[t] = trigPlow;

            float bsThreat = ((savesLethal || killsAll) ? 100f : 0f) + 2f * cardDefVal[t] + 0.5f * (cardDmg[t] + cardCapDelta[t]) + 2f * ecost;
            float bsSafe = cardDmg[t] + cardCapDelta[t] + 3f * ecost + 0.5f * cardDefVal[t];
            float bs = underThreat ? bsThreat : bsSafe;
            boundScore[t] = bs;
            float rs = bs + (trigPlow ? 50f : 0f);
            ringScore[t] = rs;

            if (canPlayArr[t])
            {
                int aff = raw[ro + w.CAffId];
                if (w.IdAffBound > 0 && aff == w.IdAffBound)
                {
                    boundPlay[t] = true; nBoundPlay += 1f;
                    if (bs > maxBoundScore) maxBoundScore = bs;
                }
                if ((w.IdAffRinging > 0 && aff == w.IdAffRinging) || pRingingB)
                {
                    ringPlay[t] = true; nRingPlay += 1f;
                    if (rs > maxRingScore) maxRingScore = rs;
                }
            }
        }

        // Branch 1: Zone.HAND (20 dims)
        bool trueSafePoisonWin = allFoesCapLethal && !prePoisonSelfLethalNow;
        bool v1FalsePoisonWin = allFoesUncLethal && !trueSafePoisonWin;
        float trueAllPoisSafe = trueSafePoisonWin ? 1f : (v1FalsePoisonWin ? -1f : 0f);
        float enrDmgDelta = enrMax * MathF.Max(1f, enrFoeHits) * vulnMult;
        bool sandpitPoisSaves = sandpitIsOne && !anySandpitNotDead && !prePoisonSelfLethalNow;
        bool reattachInSync = isMultiReattach && nReattachReviving >= 0.5f;
        bool reattachDesyncRisk = isMultiReattach && nReattachReviving < 0.5f && minReattachEff <= 15f && maxReattachEffClamped > 25f;
        float prePoisonLossSym = Symlog(prePoisonHpLossNow);

        Span<float> hIn = stackalloc float[20];
        Span<float> hLn = stackalloc float[20];
        float[] hHid = new float[w.HandHid];
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W, cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1), co = cid * 31;
            bool canPlay = canPlayArr[t];
            float ecost = Math.Clamp((float)raw[ro + w.CEcost], 0f, 5f);
            bool isSkill = w.CardTbl[co + 10] > 0.5f, isAoe = w.CardTbl[co + 11] > 0.5f;
            bool isTargeted = w.CardTbl[co + 12] > 0.5f, isDisc = w.CardTbl[co + 26] > 0.5f;
            bool isFrantic = w.CardTbl[co + 29] > 0.5f;
            bool isPlayEot = w.CardTbl[co + 25] > 0.5f;
            bool isAnyPois = w.CardTbl[co + 2] > 0.5f || w.CardTbl[co + 3] > 0.5f || w.CardTbl[co + 4] > 0.5f || w.CardTbl[co + 5] > 0.5f || w.CardTbl[co + 7] > 0.5f;

            float blkEotAfter = MathF.Max(0f, blockableEotNow + (wpIsOne ? nextWitherEff : 0f) - (isPlayEot ? otherBlkEotEff[t] : 0f) - ((isDisc && handWitherCnt > 0.5f) ? nextWitherEff : 0f));
            float unblkEotAfter = MathF.Max(0f, unblockableEotNow - (isPlayEot ? unblkEotEff[t] : 0f));
            float prePoisAfter = MathF.Max(0f, blkEotAfter - (actBlock + cardBlkEff[t])) + unblkEotAfter;
            bool savesPrePois = canPlay && prePoisonSelfLethalNow && (prePoisAfter < actHp || cardKillsAllDir[t]);

            float f1 = (canPlay && prePoisonSelfLethalNow) ? (savesPrePois ? 1f : -1f) : 0f;
            float f2 = (canPlay && wpIsOne && !prePoisonSelfLethalNow && prePoisAfter >= actHp && !cardKillsAllDir[t]) ? 1f : 0f;
            float overestGap = MathF.Max(0f, cardUncDelta[t] - cardCapDelta[t]);

            bool killsEnr = hasEnrFoe && !allEnrDead && (cardDmg[t] + cardCapDelta[t]) >= enrMinEffHp && (cardDmg[t] + cardCapDelta[t]) > 0f;
            bool lowValEnrSkill = isSkill && (cardDefVal[t] <= enrDmgDelta || (ecost <= 0.5f && !cardSavesTurnLethal[t]));
            float enrMult = (allEnrDead && !cardSavesTurnLethal[t]) ? 2f : ((lowValEnrSkill && !cardSavesTurnLethal[t]) ? 1.5f : 1f);
            float f6 = (isSkill && hasEnrFoe && !killsEnr) ? Symlog(enrDmgDelta) * enrMult : 0f;
            float enrPushFrac = Math.Clamp((cardDmg[t] + cardCapDelta[t]) / MathF.Max(1f, enrMinEffHp), 0f, 1f);
            float f7 = hasEnrFoe ? (killsEnr ? 1f : ((!isSkill && !allEnrDead) ? 0.5f * enrPushFrac : 0f)) : 0f;
            float adapOverFrac = Math.Clamp(MathF.Max(0f, cardCapDelta[t] - adapRemHp) / MathF.Max(1f, cardCapDelta[t]), 0f, 1f);
            float f8 = (hasAdapFoe && isAnyPois) ? (allAdapDead ? 1f : adapOverFrac) : 0f;

            bool isTaintedAff = w.IdAffTainted > 0 && raw[ro + w.CAffId] == w.IdAffTainted;
            bool trigTainted = hasVspark && (isTaintedAff || isSkill);
            float taintedAdded = trigTainted ? vsparkSum * totalFoeAtkHits * vulnMult : 0f;
            bool taintedWorse = trigTainted && totalFoeAtkHits > 0.5f && taintedAdded > cardDefVal[t] + 1e-4f && !cardKillsAllDir[t];
            bool taintedFlips = taintedWorse && !playerFacesLethal && (incExcessNow + taintedAdded - cardDefVal[t]) >= actHp;
            float f10 = taintedFlips ? 2f : (taintedWorse ? 1f : 0f);

            bool boundComp = boundPlay[t] && nBoundPlay >= 1.5f;
            float f12 = boundComp ? (boundScore[t] >= maxBoundScore - 0.5f ? 1f : -Math.Clamp((maxBoundScore - boundScore[t]) / MathF.Max(1f, maxBoundScore), 0.25f, 1f)) : 0f;
            bool ringComp = ringPlay[t] && nRingPlay >= 1.5f;
            float plowBonus = (hasPlowFoe && cardDmg[t] > 0f) ? (cardTriggersPlow[t] ? 0.75f : 0.4f * Math.Clamp(cardDmg[t] / MathF.Max(1f, plowGap), 0f, 1f)) : 0f;
            float f13 = ringComp ? (ringScore[t] >= maxRingScore - 0.5f ? 1f : -Math.Clamp((maxRingScore - ringScore[t]) / MathF.Max(1f, maxRingScore), 0.25f, 1f)) : plowBonus;

            float f14 = (canPlay && pSurroundedB && isTargeted && flipSavings > 0.5f) ? Symlog(flipSavings) : 0f;
            float f15 = (nCrabAlive >= 1.5f && !isAoe && crabMaxEff > 35f && (cardDmg[t] + cardCapDelta[t]) >= crabMinEff && (cardDmg[t] + cardCapDelta[t]) > 0f) ? 1f : 0f;

            bool killsSandpit = sandpitIsOne && !sandpitPoisSaves && (cardDmg[t] + cardCapDelta[t]) >= sandpitRemHp && (cardDmg[t] + cardCapDelta[t]) > 0f;
            bool franticWaste = isFrantic && hasSandpit && sandpitMin >= 2.5f && incomingDmg > actBlock + 0.5f;
            float f16 = (isFrantic && sandpitIsOne) ? (sandpitPoisSaves ? -1f : 1f)
                : (franticWaste ? (playerFacesLethal ? -1f : -0.5f) : (killsSandpit ? 1f : 0f));

            bool hplKills = effSelfHpl[t] >= actHp && effSelfHpl[t] > 0f;
            bool hplLethal = effSelfHpl[t] > 0f && !hplKills && (actHp - effSelfHpl[t]) <= incExcessNow && incExcessNow > 0f;
            float f17 = hplKills ? 1f : (hplLethal ? 0.5f : 0f);

            float f18 = isMultiReattach ? ((isAoe && (cardDmg[t] + cardCapDelta[t]) > 0f) ? 1f
                : ((reattachInSync && (cardDmg[t] + cardCapDelta[t]) > 0f) ? 1f
                    : ((reattachDesyncRisk && isTargeted && (cardDmg[t] + cardCapDelta[t]) > 0f) ? -0.5f : 0f))) : 0f;

            bool wp1PoisSpam = canPlay && wpIsOne && allFoesCapLethal && !prePoisonSelfLethalNow && !cardKillsAllDir[t] && !isDisc && cardBlkEff[t] < nextWitherEff;
            bool wp1ZeroSpam = canPlay && wpIsOne && ecost <= 0.5f && incomingDmg <= actBlock + 0.5f && !isDisc && cardBlkEff[t] < nextWitherEff && !cardKillsAllDir[t];
            float f19 = wp1PoisSpam ? 1f : (wp1ZeroSpam ? 0.5f : 0f);

            hIn[0] = prePoisonLossSym;
            hIn[1] = f1;
            hIn[2] = f2;
            hIn[3] = Symlog(cardCapDelta[t]);
            hIn[4] = Symlog(overestGap);
            hIn[5] = trueAllPoisSafe;
            hIn[6] = f6;
            hIn[7] = f7;
            hIn[8] = f8;
            hIn[9] = Symlog(taintedAdded);
            hIn[10] = f10;
            hIn[11] = boundPlay[t] ? 1f : 0f;
            hIn[12] = f12;
            hIn[13] = f13;
            hIn[14] = f14;
            hIn[15] = f15;
            hIn[16] = f16;
            hIn[17] = f17;
            hIn[18] = f18;
            hIn[19] = f19;

            float absSum = 0f;
            for (int k = 0; k < 20; k++) absSum += MathF.Abs(hIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, w.HandInW, w.HandInB, hHid, 20, w.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, w.HandOutW, tmpD, w.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // Branch 2: Living Hittable Enemy Ent.CREATURE (10 dims)
        Span<float> cIn = stackalloc float[10];
        Span<float> cLn = stackalloc float[10];
        float[] cHid = new float[w.CreHid];
        float chainsMod = 1f + (pChainsB ? 0.25f : 0f);
        for (int t = 0; t < T; t++)
        {
            if (!isFoeHittable[t]) continue;
            int ro = t * W;
            float hp = raw[ro + w.CrHp];
            int cm = raw[ro + w.CrModel];

            float maxOtherRe = MathF.Max(0f, t == reFirstTop1 ? reTop2 : maxReattachEff);
            bool reSoloTrap = isReattachAlive[t] && isMultiReattach && nReattachReviving < 0.5f && (effHp[t] <= 15f || capLethal[t]) && maxOtherRe > 25f;
            bool reEvenTgt = isReattachAlive[t] && isMultiReattach && (reattachInSync || (effHp[t] >= maxReattachEff - 1f && maxReattachEff > 0.5f));
            float c0 = reSoloTrap ? -1f : (reEvenTgt ? 1f : 0f);
            float c1 = (isReattachAlive[t] && isMultiReattach)
                ? (Math.Clamp(nReattachReviving / 2f, 0f, 1f) + 0.5f * Math.Clamp(MathF.Max(0f, effHp[t] - minReattachEff) / MathF.Max(1f, maxReattachEffClamped), 0f, 1f)) : 0f;

            float c2 = intangE[t] > 0.5f ? 1f : (slipE[t] > 0.5f ? 0.75f * Math.Clamp(slipE[t] / 9f, 0f, 1f) : (nemE[t] > 0.5f ? 0.25f : 0f));
            float c3 = Symlog(MathF.Max(0f, uncEot[t] - capEot[t])) + ((uncLethal[t] && !capLethal[t]) ? 1f : 0f);

            bool enrKillable = enrE[t] > 0.5f && (capLethal[t] || effHp[t] <= maxHandKillPot);
            bool adapOver = adapE[t] > 0.5f && capEot[t] > hp * 1.25f;
            float c4 = enrE[t] > 0.5f ? (enrKillable ? 1f : 0.5f * Math.Clamp(enrE[t] / 3f, 0f, 2f)) : (adapOver ? -0.5f : 0f);
            float c5 = vsparkE[t] > 0.5f ? Symlog(vsparkE[t] * MathF.Max(1f, foeAtkHits[t]) * vulnMult) : 0f;

            bool crabSoloWarn = crabE[t] > 0.5f && nCrabAlive >= 1.5f && effHp[t] <= 20f && crabMaxEff > 35f && effHp[t] < crabMaxEff - 10f;
            float c6 = ((pSurroundedB && isBackstab[t] && flipSavings > 0.5f) ? 1f
                : ((pSurroundedB && isBackstab[t] && flipSavings < -0.5f) ? -1f
                    : ((pSurroundedB && isFrontArm[t] && flipSavings > 0.5f) ? -0.5f : 0f))) - (crabSoloWarn ? 0.5f : 0f);

            float c7 = sandpitE[t] > 0.5f ? (sandpitE[t] <= 1.5f ? ((capLethal[t] && !prePoisonSelfLethalNow) ? -1f : 1f) : 0.3f / MathF.Max(1f, sandpitE[t])) : 0f;

            bool isQ = w.CrModelQueen > 0 && cm == w.CrModelQueen;
            bool isA = w.CrModelAmalgam > 0 && cm == w.CrModelAmalgam;
            float c8 = (isQ && hasAmalgam) ? chainsMod : ((isA && hasQueen && queenHp > 80f) ? -chainsMod : ((isQ && pChainsB) ? 0.5f : 0f));

            bool isWrig = w.CrModelWriggler > 0 && cm == w.CrModelWriggler;
            float plowProx = plowE[t] > 0.5f ? Math.Clamp(1f - MathF.Max(0f, hp - plowE[t]) / 100f, 0.1f, 1f) : 0f;
            float wrigPrio = isWrig ? (foeSbInt[t] > 0.5f ? 1f : 0.5f) : 0f;
            float c9 = MathF.Max(plowProx, wrigPrio);

            cIn[0] = c0; cIn[1] = c1; cIn[2] = c2; cIn[3] = c3; cIn[4] = c4;
            cIn[5] = c5; cIn[6] = c6; cIn[7] = c7; cIn[8] = c8; cIn[9] = c9;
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
}
