using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class Calc5InputsData
{
    public int PotOff, PotRows, PotStOff, PotStRows;
    public int GDomId, GDomFlags, PotId, CreHp, CreBlock, DecActSeat, SeatId, SeatHp, SeatMaxHp, SeatBlock;
    public int PcDmgS, PcDmgA, PcBlk, PcHeal, PcEn, PcDraw, PcVuln, PcWeak, PcStr, PcDex, PcPoi, PcAux, PcHpLoss, PcKills, PcFlo, PcFhi;
    public int CxSent, CxRaw, CxEffX, CxHits, CxDmg, CxFlags;
    public int Fc5Slip, Fc5Hits, Fc5HpDmg, Fc5Poi, Fc5Exp, Fc5ExpNow, Fc5ExpMin, Fc5Db, Fc5Cd, Fc5Flags;
    public int DPot, DCx, DFc5, DDom;

    public required float[] PotInW, PotInB, PotOwnerOutW, PotGlobalOutW;
    public required float[] CxInW, CxInB, CxOwnerOutW;
    public required float[] Fc5InW, Fc5InB, Fc5OwnerOutW;
    public required float[] DomEmbW, DomInW, DomInB, DomGlobalOutW;
}

internal sealed class Calc6InputsData
{
    public int CreHp, CreBlock, CreSeat, DecActSeat, SeatId, SeatHp, SeatMaxHp, SeatBlock;
    public int Fc6PhaseDmg, Fc6KoGap, Fc6StunThr, Fc6HpToStun, Fc6StunDef, Fc6DoomPlay, Fc6DoomGap, Fc6Art, Fc6OrbDmg, Fc6BsNow, Fc6BsFlip, Fc6PartnerStr, Fc6Flo, Fc6Fhi;
    public int Tc6BHand, Tc6BPlay, Tc6BRem, Tc6BBlk, Tc6BDmg, Tc6OrbKind, Tc6EvokeV, Tc6FrostBlk, Tc6PlasmaEn, Tc6OrbBestDmg, Tc6OrbHpMin, Tc6OstyHp, Tc6OstyHpMin, Tc6UnpowDmg, Tc6Facing, Tc6FlipDelta, Tc6HpNowFlip, Tc6HpMinFlip, Tc6Flags;
    public int DFc6, DTc6;

    public required float[] Fc6InW, Fc6InB, Fc6OwnerOutW, Fc6GlobalOutW;
    public required float[] Tc6InW, Tc6InB, Tc6GlobalOutW, Tc6SeatOutW;
}

internal sealed class OrbControlV1Data
{
    public int NCardRows, IdDark, IdLoop, IdCables;
    public int DecActSeat, CZone, CSeat, CId, CHFlags;
    public int OrbSeat, OrbPos, OrbId, OrbEvoke;
    public int CrKind, CrSeat, CrHp, CrBlock, CrAlive, CrHit;
    public int PwPid, PwAmt, RSeat, RZone, RRid, RFlags;
    public int Hidden;

    public required byte[] CardIsEvoker;
    public required float[] InProjW, InProjB, OutW;
}

internal sealed class CrystalMechData
{
    public int IdCurse, IdBigTool, IdSmallTool;
    public int GKind, DDivinations, CellX, CellY, CellHidden, CellItemType, CellItemGood, AVerb, AAux;
    public required float[] CellInW, ActInW, GlobalPostW;
}

internal sealed class CrystalMechV2Data
{
    public int IdCardReward, IdCurse, IdGold, IdPotion, IdRelic, IdBigTool, IdSmallTool;
    public int GKind, DDivinations, SSeat, SActs, SPotSlots, PtZone, PtSeat;
    public int CellX, CellY, CellHidden, CellItemType, CellItemGood, CellItemIdx, AVerb, AAux;
    public required float[] CellInW, ActInW, GlobalPostW;
}

public sealed partial class SpireNetModel
{
    private static Calc5InputsData LoadCalc5Inputs(
        JsonElement j,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        int dModel)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;
        return new Calc5InputsData
        {
            PotOff = Gi(j, "pot_off"),
            PotRows = Gi(j, "pot_rows"),
            PotStOff = Gi(j, "pot_st_off"),
            PotStRows = Gi(j, "pot_st_rows"),
            GDomId = Gi(j, "g_dom_id"),
            GDomFlags = Gi(j, "g_dom_flags"),
            PotId = Gi(j, "pot_id"),
            CreHp = Gi(j, "cre_hp"),
            CreBlock = Gi(j, "cre_block"),
            DecActSeat = Gi(j, "dec_act_seat"),
            SeatId = Gi(j, "seat_id"),
            SeatHp = Gi(j, "seat_hp"),
            SeatMaxHp = Gi(j, "seat_max_hp"),
            SeatBlock = Gi(j, "seat_block"),
            PcDmgS = Gi(j, "pc_dmg_s"),
            PcDmgA = Gi(j, "pc_dmg_a"),
            PcBlk = Gi(j, "pc_blk"),
            PcHeal = Gi(j, "pc_heal"),
            PcEn = Gi(j, "pc_en"),
            PcDraw = Gi(j, "pc_draw"),
            PcVuln = Gi(j, "pc_vuln"),
            PcWeak = Gi(j, "pc_weak"),
            PcStr = Gi(j, "pc_str"),
            PcDex = Gi(j, "pc_dex"),
            PcPoi = Gi(j, "pc_poi"),
            PcAux = Gi(j, "pc_aux"),
            PcHpLoss = Gi(j, "pc_hploss"),
            PcKills = Gi(j, "pc_kills"),
            PcFlo = Gi(j, "pc_flo"),
            PcFhi = Gi(j, "pc_fhi"),
            CxSent = Gi(j, "cx_sent"),
            CxRaw = Gi(j, "cx_raw"),
            CxEffX = Gi(j, "cx_eff_x"),
            CxHits = Gi(j, "cx_hits"),
            CxDmg = Gi(j, "cx_dmg"),
            CxFlags = Gi(j, "cx_flags"),
            Fc5Slip = Gi(j, "fc5_slip"),
            Fc5Hits = Gi(j, "fc5_hits"),
            Fc5HpDmg = Gi(j, "fc5_hpdmg"),
            Fc5Poi = Gi(j, "fc5_poi"),
            Fc5Exp = Gi(j, "fc5_exp"),
            Fc5ExpNow = Gi(j, "fc5_exp_now"),
            Fc5ExpMin = Gi(j, "fc5_exp_min"),
            Fc5Db = Gi(j, "fc5_db"),
            Fc5Cd = Gi(j, "fc5_cd"),
            Fc5Flags = Gi(j, "fc5_flags"),
            DPot = Math.Min(dModel, 128),
            DCx = Math.Min(dModel, 96),
            DFc5 = Math.Min(dModel, 96),
            DDom = Math.Min(dModel, 64),
            PotInW = T("calc5_inputs.pot_calc_in.weight"),
            PotInB = T("calc5_inputs.pot_calc_in.bias"),
            PotOwnerOutW = T("calc5_inputs.pot_calc_owner_out.weight"),
            PotGlobalOutW = T("calc5_inputs.pot_calc_global_out.weight"),
            CxInW = T("calc5_inputs.card_x_in.weight"),
            CxInB = T("calc5_inputs.card_x_in.bias"),
            CxOwnerOutW = T("calc5_inputs.card_x_owner_out.weight"),
            Fc5InW = T("calc5_inputs.foe_calc5_in.weight"),
            Fc5InB = T("calc5_inputs.foe_calc5_in.bias"),
            Fc5OwnerOutW = T("calc5_inputs.foe_calc5_owner_out.weight"),
            DomEmbW = T("calc5_inputs.dominion_emb.weight"),
            DomInW = T("calc5_inputs.dominion_in.weight"),
            DomInB = T("calc5_inputs.dominion_in.bias"),
            DomGlobalOutW = T("calc5_inputs.dominion_global_out.weight"),
        };
    }

    private static Calc6InputsData LoadCalc6Inputs(
        JsonElement j,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        int dModel)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;
        return new Calc6InputsData
        {
            CreHp = Gi(j, "cre_hp"),
            CreBlock = Gi(j, "cre_block"),
            CreSeat = Gi(j, "cre_seat"),
            DecActSeat = Gi(j, "dec_act_seat"),
            SeatId = Gi(j, "seat_id"),
            SeatHp = Gi(j, "seat_hp"),
            SeatMaxHp = Gi(j, "seat_max_hp"),
            SeatBlock = Gi(j, "seat_block"),
            Fc6PhaseDmg = Gi(j, "fc6_phase_dmg"),
            Fc6KoGap = Gi(j, "fc6_ko_gap"),
            Fc6StunThr = Gi(j, "fc6_stun_thr"),
            Fc6HpToStun = Gi(j, "fc6_hp_to_stun"),
            Fc6StunDef = Gi(j, "fc6_stun_def"),
            Fc6DoomPlay = Gi(j, "fc6_doom_play"),
            Fc6DoomGap = Gi(j, "fc6_doom_gap"),
            Fc6Art = Gi(j, "fc6_art"),
            Fc6OrbDmg = Gi(j, "fc6_orb_dmg"),
            Fc6BsNow = Gi(j, "fc6_bs_now"),
            Fc6BsFlip = Gi(j, "fc6_bs_flip"),
            Fc6PartnerStr = Gi(j, "fc6_partner_str"),
            Fc6Flo = Gi(j, "fc6_flo"),
            Fc6Fhi = Gi(j, "fc6_fhi"),
            Tc6BHand = Gi(j, "tc6_b_hand"),
            Tc6BPlay = Gi(j, "tc6_b_play"),
            Tc6BRem = Gi(j, "tc6_b_rem"),
            Tc6BBlk = Gi(j, "tc6_b_blk"),
            Tc6BDmg = Gi(j, "tc6_b_dmg"),
            Tc6OrbKind = Gi(j, "tc6_orb_kind"),
            Tc6EvokeV = Gi(j, "tc6_evoke_v"),
            Tc6FrostBlk = Gi(j, "tc6_frost_blk"),
            Tc6PlasmaEn = Gi(j, "tc6_plasma_en"),
            Tc6OrbBestDmg = Gi(j, "tc6_orb_best_dmg"),
            Tc6OrbHpMin = Gi(j, "tc6_orb_hp_min"),
            Tc6OstyHp = Gi(j, "tc6_osty_hp"),
            Tc6OstyHpMin = Gi(j, "tc6_osty_hp_min"),
            Tc6UnpowDmg = Gi(j, "tc6_unpow_dmg"),
            Tc6Facing = Gi(j, "tc6_facing"),
            Tc6FlipDelta = Gi(j, "tc6_flip_delta"),
            Tc6HpNowFlip = Gi(j, "tc6_hp_now_flip"),
            Tc6HpMinFlip = Gi(j, "tc6_hp_min_flip"),
            Tc6Flags = Gi(j, "tc6_flags"),
            DFc6 = Math.Min(dModel, 128),
            DTc6 = Math.Min(dModel, 128),
            Fc6InW = T("calc6_inputs.foe_calc6_in.weight"),
            Fc6InB = T("calc6_inputs.foe_calc6_in.bias"),
            Fc6OwnerOutW = T("calc6_inputs.foe_calc6_owner_out.weight"),
            Fc6GlobalOutW = T("calc6_inputs.foe_calc6_global_out.weight"),
            Tc6InW = T("calc6_inputs.turn_calc6_in.weight"),
            Tc6InB = T("calc6_inputs.turn_calc6_in.bias"),
            Tc6GlobalOutW = T("calc6_inputs.turn_calc6_global_out.weight"),
            Tc6SeatOutW = T("calc6_inputs.turn_calc6_seat_out.weight"),
        };
    }

    private static OrbControlV1Data LoadOrbControlV1(
        JsonElement j,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;
        return new OrbControlV1Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            IdDark = Gi(j, "id_dark"),
            IdLoop = Gi(j, "id_loop"),
            IdCables = Gi(j, "id_cables"),
            DecActSeat = Gi(j, "dec_act_seat"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CHFlags = Gi(j, "c_hflags"),
            OrbSeat = Gi(j, "orb_seat"),
            OrbPos = Gi(j, "orb_pos"),
            OrbId = Gi(j, "orb_id"),
            OrbEvoke = Gi(j, "orb_evoke"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrHp = Gi(j, "cr_hp"),
            CrBlock = Gi(j, "cr_block"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            RSeat = Gi(j, "r_seat"),
            RZone = Gi(j, "r_zone"),
            RRid = Gi(j, "r_rid"),
            RFlags = Gi(j, "r_flags"),
            Hidden = tensors["orb_control_v1.in_proj.bias"].Data.Length,
            CardIsEvoker = decU8["oc1.card_is_evoker"],
            InProjW = T("orb_control_v1.in_proj.weight"),
            InProjB = T("orb_control_v1.in_proj.bias"),
            OutW = T("orb_control_v1.out.weight"),
        };
    }

    private static CrystalMechData LoadCrystalMech(
        JsonElement j,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;
        return new CrystalMechData
        {
            IdCurse = Gi(j, "id_curse"),
            IdBigTool = Gi(j, "id_big_tool"),
            IdSmallTool = Gi(j, "id_small_tool"),
            GKind = Gi(j, "g_kind"),
            DDivinations = Gi(j, "d_divinations"),
            CellX = Gi(j, "cell_x"),
            CellY = Gi(j, "cell_y"),
            CellHidden = Gi(j, "cell_hidden"),
            CellItemType = Gi(j, "cell_item_type"),
            CellItemGood = Gi(j, "cell_item_good"),
            AVerb = Gi(j, "a_verb"),
            AAux = Gi(j, "a_aux"),
            CellInW = T("crystal_mech.cell_in.weight"),
            ActInW = T("crystal_mech.act_in.weight"),
            GlobalPostW = T("crystal_mech.global_post.weight"),
        };
    }

    private static CrystalMechV2Data LoadCrystalMechV2(
        JsonElement j,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        float[] T(string k) => tensors[k].Data;
        return new CrystalMechV2Data
        {
            IdCardReward = Gi(j, "id_card_reward"),
            IdCurse = Gi(j, "id_curse"),
            IdGold = Gi(j, "id_gold"),
            IdPotion = Gi(j, "id_potion"),
            IdRelic = Gi(j, "id_relic"),
            IdBigTool = Gi(j, "id_big_tool"),
            IdSmallTool = Gi(j, "id_small_tool"),
            GKind = Gi(j, "g_kind"),
            DDivinations = Gi(j, "d_divinations"),
            SSeat = Gi(j, "s_seat"),
            SActs = Gi(j, "s_acts"),
            SPotSlots = Gi(j, "s_pot_slots"),
            PtZone = Gi(j, "pt_zone"),
            PtSeat = Gi(j, "pt_seat"),
            CellX = Gi(j, "cell_x"),
            CellY = Gi(j, "cell_y"),
            CellHidden = Gi(j, "cell_hidden"),
            CellItemType = Gi(j, "cell_item_type"),
            CellItemGood = Gi(j, "cell_item_good"),
            CellItemIdx = Gi(j, "cell_item_idx"),
            AVerb = Gi(j, "a_verb"),
            AAux = Gi(j, "a_aux"),
            CellInW = T("crystal_mech_v2.cell_in.weight"),
            ActInW = T("crystal_mech_v2.act_in.weight"),
            GlobalPostW = T("crystal_mech_v2.global_post.weight"),
        };
    }

    // ------------------------------------------------------------------ Calc5Inputs (Tables 27..29 + ACT_DOMINION)
    private void ApplyCalc5InputsPostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, float[] tmpD)
    {
        Calc5InputsData c5 = _calc5!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        int dId = DId;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        // Channel 4: Dread ACT_DOMINION on GLOBAL token (row 0)
        if (T > 0 && types[0] == EntGlobal)
        {
            int domId = Math.Clamp((int)raw[c5.GDomId], 0, 15);
            int domFl = raw[c5.GDomFlags];
            if (domId > 0 || domFl != 0)
            {
                float[] domIn = new float[24];
                float[] domLn = new float[24];
                float[] domHid = new float[c5.DDom];
                c5.DomEmbW.AsSpan(domId * 16, 16).CopyTo(domIn.AsSpan(0, 16));
                for (int b = 0; b < 8; b++) domIn[16 + b] = ((domFl >> b) & 1) != 0 ? 1f : 0f;
                LayerNormNoAffine(domIn, domLn);
                LinearInto(domLn, c5.DomInW, c5.DomInB, domHid, 24, c5.DDom);
                GeluTanhInPlace(domHid);
                LinearNoBiasInto(domHid, c5.DomGlobalOutW, tmpD, c5.DDom, d);
                AddInPlace(P_tok.AsSpan(0, d), tmpD, d);
            }
        }

        if (k0 >= v0) return;

        // Acting seat HP / MaxHP / Block
        int actSeat = 0;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[t * W + c5.DecActSeat], 0, 3);
            }
        }
        float pHp = 0f, pMhp = 0f, pBlk = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntSeat && raw[t * W + c5.SeatId] == actSeat)
            {
                pHp += MathF.Max(0f, raw[t * W + c5.SeatHp]);
                pMhp += MathF.Max(0f, raw[t * W + c5.SeatMaxHp]);
                pBlk += MathF.Max(0f, raw[t * W + c5.SeatBlock]);
            }
        }
        float pHpSafe = MathF.Max(1f, pHp);
        float pMhpSafe = MathF.Max(1f, pMhp);
        float pEhpSafe = MathF.Max(1f, pHp + pBlk);

        int potInDim = 2 * dId + 44;
        float[]? potIn = null, potLn = null, potHid = null;
        float[]? cxIn = null, cxLn = null, cxHid = null;
        float[]? fc5In = null, fc5Ln = null, fc5Hid = null;

        for (int row = k0; row < v0; row++)
        {
            int kt = types[row];
            if (kt != EntPotCalc && kt != EntCardXCalc && kt != EntFoeCalc5) continue;

            int owner = rel[row * 3 + 0];
            if (owner < 0 || owner >= T) continue;
            int rel1 = rel[row * 3 + 1];
            bool rel1IsCre = rel1 >= 0 && rel1 < T && types[rel1] == EntCreature;
            float rel1Ehp = rel1IsCre
                ? MathF.Max(0f, raw[rel1 * W + c5.CreHp]) + MathF.Max(0f, raw[rel1 * W + c5.CreBlock])
                : 0f;
            int ro = row * W;

            if (kt == EntPotCalc)
            {
                potIn ??= new float[potInDim];
                potLn ??= new float[potInDim];
                potHid ??= new float[c5.DPot];

                bool ownPot = types[owner] == EntPotion;
                int potVid = ownPot ? raw[owner * W + c5.PotId] : 0;
                bool potOk = ownPot && potVid > 0 && potVid < c5.PotRows;
                bool potStOk = ownPot && potVid > 0 && potVid < c5.PotStRows;
                CopyIdRowOrZero(c5.PotOff + potVid, potOk, potIn.AsSpan(0, dId));
                CopyIdRowOrZero(c5.PotStOff + potVid, potStOk, potIn.AsSpan(dId, dId));

                float hasTgtF = rel1IsCre ? 1f : 0f;
                float tgtEhpSafe = MathF.Max(1f, rel1IsCre ? rel1Ehp : 0f);
                float dmgS = MathF.Max(0f, raw[ro + c5.PcDmgS]);
                float dmgA = MathF.Max(0f, raw[ro + c5.PcDmgA]);
                float blk = MathF.Max(0f, raw[ro + c5.PcBlk]);
                float heal = MathF.Max(0f, raw[ro + c5.PcHeal]);
                float en = MathF.Max(0f, raw[ro + c5.PcEn]);
                float draw = MathF.Max(0f, raw[ro + c5.PcDraw]);
                float vuln = MathF.Max(0f, raw[ro + c5.PcVuln]);
                float weak = MathF.Max(0f, raw[ro + c5.PcWeak]);
                float str = MathF.Max(0f, raw[ro + c5.PcStr]);
                float dex = MathF.Max(0f, raw[ro + c5.PcDex]);
                float poi = MathF.Max(0f, raw[ro + c5.PcPoi]);
                float aux = MathF.Max(0f, raw[ro + c5.PcAux]);
                float hpLoss = MathF.Max(0f, raw[ro + c5.PcHpLoss]);
                float kills = MathF.Max(0f, raw[ro + c5.PcKills]);

                int nb = 2 * dId;
                potIn[nb + 0] = Symlog(dmgS);
                potIn[nb + 1] = dmgS > 0f ? 1f : 0f;
                potIn[nb + 2] = Math.Clamp(dmgS / tgtEhpSafe, 0f, 2f) * hasTgtF;
                potIn[nb + 3] = Symlog(dmgA);
                potIn[nb + 4] = dmgA > 0f ? 1f : 0f;
                potIn[nb + 5] = Symlog(blk);
                potIn[nb + 6] = blk > 0f ? 1f : 0f;
                potIn[nb + 7] = Math.Clamp(blk / pHpSafe, 0f, 2f);
                potIn[nb + 8] = Symlog(heal);
                potIn[nb + 9] = heal > 0f ? 1f : 0f;
                potIn[nb + 10] = Math.Clamp(heal / pMhpSafe, 0f, 1f);
                potIn[nb + 11] = Math.Clamp(en * 0.25f, 0f, 4f);
                potIn[nb + 12] = en > 0f ? 1f : 0f;
                potIn[nb + 13] = Math.Clamp(draw * 0.25f, 0f, 4f);
                potIn[nb + 14] = draw > 0f ? 1f : 0f;
                potIn[nb + 15] = Symlog(vuln);
                potIn[nb + 16] = Symlog(weak);
                potIn[nb + 17] = Symlog(str);
                potIn[nb + 18] = Symlog(dex);
                potIn[nb + 19] = Symlog(poi);
                potIn[nb + 20] = poi > 0f ? 1f : 0f;
                potIn[nb + 21] = Symlog(aux);
                potIn[nb + 22] = aux > 0f ? 1f : 0f;
                potIn[nb + 23] = Symlog(hpLoss);
                potIn[nb + 24] = Math.Clamp(hpLoss / pHpSafe, 0f, 2f);
                potIn[nb + 25] = Math.Clamp(kills * 0.25f, 0f, 4f);
                potIn[nb + 26] = kills > 0f ? 1f : 0f;
                potIn[nb + 27] = hasTgtF;
                int pcFlags = (raw[ro + c5.PcFlo] & 0x7FFF) | ((raw[ro + c5.PcFhi] & 0x7FFF) << 15);
                for (int b = 0; b < 16; b++) potIn[nb + 28 + b] = ((pcFlags >> b) & 1) != 0 ? 1f : 0f;

                LayerNormNoAffine(potIn, potLn);
                LinearInto(potLn, c5.PotInW, c5.PotInB, potHid, potInDim, c5.DPot);
                GeluTanhInPlace(potHid);
                LinearNoBiasInto(potHid, c5.PotOwnerOutW, tmpD, c5.DPot, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
                LinearNoBiasInto(potHid, c5.PotGlobalOutW, tmpD, c5.DPot, d);
                AddInPlace(P_tok.AsSpan(0, d), tmpD, d);
            }
            else if (kt == EntCardXCalc)
            {
                cxIn ??= new float[28];
                cxLn ??= new float[28];
                cxHid ??= new float[c5.DCx];

                float hasFoeF = rel1IsCre ? 1f : 0f;
                float cxEhp = rel1IsCre ? rel1Ehp : 0f;
                float cxEhpSafe = MathF.Max(1f, cxEhp);
                int sent = raw[ro + c5.CxSent];
                float rawRes = MathF.Max(0f, raw[ro + c5.CxRaw]);
                float effX = MathF.Max(0f, raw[ro + c5.CxEffX]);
                float effHits = MathF.Max(0f, raw[ro + c5.CxHits]);
                float totDmg = MathF.Max(0f, raw[ro + c5.CxDmg]);
                int cxFlags = raw[ro + c5.CxFlags];

                cxIn[0] = sent == CardXSentinelEnergyX ? 1f : 0f;
                cxIn[1] = sent == CardXSentinelStarX ? 1f : 0f;
                cxIn[2] = Math.Clamp(rawRes * 0.2f, 0f, 4f);
                cxIn[3] = Symlog(rawRes);
                cxIn[4] = rawRes > 0f ? 1f : 0f;
                cxIn[5] = Math.Clamp(effX * 0.2f, 0f, 4f);
                cxIn[6] = Symlog(effX);
                cxIn[7] = effX == 0f ? 1f : 0f;
                cxIn[8] = effX > rawRes ? 1f : 0f;
                cxIn[9] = Math.Clamp(effHits * 0.2f, 0f, 4f);
                cxIn[10] = Symlog(effHits);
                cxIn[11] = effHits > 0f ? 1f : 0f;
                cxIn[12] = Symlog(totDmg);
                cxIn[13] = totDmg > 0f ? 1f : 0f;
                cxIn[14] = Math.Clamp(totDmg / cxEhpSafe, 0f, 2f) * hasFoeF;
                cxIn[15] = Symlog(cxEhp - totDmg) * hasFoeF;
                cxIn[16] = hasFoeF;
                for (int b = 0; b < 11; b++) cxIn[17 + b] = ((cxFlags >> b) & 1) != 0 ? 1f : 0f;

                LayerNormNoAffine(cxIn, cxLn);
                LinearInto(cxLn, c5.CxInW, c5.CxInB, cxHid, 28, c5.DCx);
                GeluTanhInPlace(cxHid);
                LinearNoBiasInto(cxHid, c5.CxOwnerOutW, tmpD, c5.DCx, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
            }
            else // EntFoeCalc5
            {
                fc5In ??= new float[39];
                fc5Ln ??= new float[39];
                fc5Hid ??= new float[c5.DFc5];

                float foeHp = types[owner] == EntCreature ? MathF.Max(0f, raw[owner * W + c5.CreHp]) : 0f;
                float foeHpSafe = MathF.Max(1f, foeHp);
                float slip = MathF.Max(0f, raw[ro + c5.Fc5Slip]);
                float maxHits = MathF.Max(0f, raw[ro + c5.Fc5Hits]);
                float hpDmg = MathF.Max(0f, raw[ro + c5.Fc5HpDmg]);
                float postPoi = MathF.Max(0f, raw[ro + c5.Fc5Poi]);
                float expDmg = MathF.Max(0f, raw[ro + c5.Fc5Exp]);
                float expNow = MathF.Max(0f, raw[ro + c5.Fc5ExpNow]);
                float expMin = MathF.Max(0f, raw[ro + c5.Fc5ExpMin]);
                float dbDmg = MathF.Max(0f, raw[ro + c5.Fc5Db]);
                float cd = MathF.Max(0f, raw[ro + c5.Fc5Cd]);
                int fc5Flags = raw[ro + c5.Fc5Flags];

                fc5In[0] = Symlog(slip);
                fc5In[1] = slip > 0f ? 1f : 0f;
                fc5In[2] = Math.Clamp(maxHits - slip, -8f, 8f) * 0.125f;
                fc5In[3] = Math.Clamp(slip / MathF.Max(1f, maxHits), 0f, 2f);
                fc5In[4] = Symlog(maxHits);
                fc5In[5] = Math.Clamp(maxHits * 0.125f, 0f, 4f);
                fc5In[6] = Symlog(hpDmg);
                fc5In[7] = Math.Clamp(hpDmg / foeHpSafe, 0f, 2f);
                fc5In[8] = Symlog(foeHp - hpDmg);
                fc5In[9] = Symlog(postPoi);
                fc5In[10] = postPoi > 0f ? 1f : 0f;
                fc5In[11] = Math.Clamp(postPoi / foeHpSafe, 0f, 2f);
                fc5In[12] = Symlog(expDmg);
                fc5In[13] = expDmg > 0f ? 1f : 0f;
                fc5In[14] = Math.Clamp(expDmg / pHpSafe, 0f, 2f);
                fc5In[15] = Symlog(expNow);
                fc5In[16] = expNow > 0f ? 1f : 0f;
                fc5In[17] = Math.Clamp(expNow / pHpSafe, 0f, 2f);
                fc5In[18] = Symlog(expMin);
                fc5In[19] = expMin > 0f ? 1f : 0f;
                fc5In[20] = Math.Clamp(expMin / pHpSafe, 0f, 2f);
                fc5In[21] = Symlog(dbDmg);
                fc5In[22] = dbDmg > 0f ? 1f : 0f;
                fc5In[23] = Math.Clamp(dbDmg / pEhpSafe, 0f, 2f);
                fc5In[24] = Math.Clamp(cd * 0.25f, 0f, 4f);
                fc5In[25] = cd > 0f ? 1f : 0f;
                fc5In[26] = cd == 1f ? 1f : 0f;
                fc5In[27] = cd == 2f ? 1f : 0f;
                for (int b = 0; b < 11; b++) fc5In[28 + b] = ((fc5Flags >> b) & 1) != 0 ? 1f : 0f;

                LayerNormNoAffine(fc5In, fc5Ln);
                LinearInto(fc5Ln, c5.Fc5InW, c5.Fc5InB, fc5Hid, 39, c5.DFc5);
                GeluTanhInPlace(fc5Hid);
                LinearNoBiasInto(fc5Hid, c5.Fc5OwnerOutW, tmpD, c5.DFc5, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
            }
        }
    }

    // ------------------------------------------------------------------ Calc6Inputs (Tables 30..31)
    private void ApplyCalc6InputsPostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, float[] tmpD)
    {
        if (k0 >= v0) return;
        Calc6InputsData c6 = _calc6!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        int actSeat = 0;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[t * W + c6.DecActSeat], 0, 3);
            }
        }
        int[] seatTok = new int[4];
        bool[] seatExists = new bool[4];
        float pHp = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntSeat)
            {
                int sid = Math.Clamp((int)raw[t * W + c6.SeatId], 0, 3);
                seatExists[sid] = true;
                seatTok[sid] += t;
                if (sid == actSeat)
                {
                    pHp += MathF.Max(0f, raw[t * W + c6.SeatHp]);
                }
            }
        }
        float pHpSafe = MathF.Max(1f, pHp);

        float[]? fc6In = null, fc6Ln = null, fc6Hid = null;
        float[]? tc6In = null, tc6Ln = null, tc6Hid = null;

        for (int row = k0; row < v0; row++)
        {
            int kt = types[row];
            if (kt != EntFoeCalc6 && kt != EntTurnCalc6) continue;
            int owner = rel[row * 3 + 0];
            if (owner < 0 || owner >= T) continue;
            int ro = row * W;

            if (kt == EntFoeCalc6)
            {
                fc6In ??= new float[55];
                fc6Ln ??= new float[55];
                fc6Hid ??= new float[c6.DFc6];

                bool ownCre = types[owner] == EntCreature;
                float foeHp = ownCre ? MathF.Max(0f, raw[owner * W + c6.CreHp]) : 0f;
                float foeBlk = ownCre ? MathF.Max(0f, raw[owner * W + c6.CreBlock]) : 0f;
                float foeHpSafe = MathF.Max(1f, foeHp);
                float foeEhpSafe = MathF.Max(1f, foeHp + foeBlk);

                float phaseDmg = MathF.Max(0f, raw[ro + c6.Fc6PhaseDmg]);
                float koGapRaw = raw[ro + c6.Fc6KoGap];
                float koInvul = koGapRaw < 0f ? 1f : 0f;
                float koGapPos = MathF.Max(0f, koGapRaw);
                float stunThr = MathF.Max(0f, raw[ro + c6.Fc6StunThr]);
                float hpToStun = MathF.Max(0f, raw[ro + c6.Fc6HpToStun]);
                float stunDef = MathF.Max(0f, raw[ro + c6.Fc6StunDef]);
                float doomPlay = MathF.Max(0f, raw[ro + c6.Fc6DoomPlay]);
                float doomGapRaw = raw[ro + c6.Fc6DoomGap];
                float doomMiss = doomGapRaw < 0f ? 1f : 0f;
                float doomGapPos = MathF.Max(0f, doomGapRaw);
                float artAmt = MathF.Max(0f, raw[ro + c6.Fc6Art]);
                float orbDmg = MathF.Max(0f, raw[ro + c6.Fc6OrbDmg]);
                float bsNow = MathF.Max(0f, raw[ro + c6.Fc6BsNow]);
                float bsFlip = MathF.Max(0f, raw[ro + c6.Fc6BsFlip]);
                float partnerStr = MathF.Max(0f, raw[ro + c6.Fc6PartnerStr]);

                fc6In[0] = Symlog(phaseDmg);
                fc6In[1] = phaseDmg > 0f ? 1f : 0f;
                fc6In[2] = Math.Clamp(phaseDmg / foeEhpSafe, 0f, 2f);
                fc6In[3] = koInvul;
                fc6In[4] = Symlog(koGapPos);
                fc6In[5] = koGapRaw == 0f ? 1f : 0f;
                fc6In[6] = Math.Clamp(koGapPos / foeEhpSafe, 0f, 2f) * (1f - koInvul);
                fc6In[7] = koGapRaw > 0f ? 1f : 0f;
                fc6In[8] = Symlog(stunThr);
                fc6In[9] = stunThr > 0f ? 1f : 0f;
                fc6In[10] = Math.Clamp(stunThr / foeHpSafe, 0f, 2f);
                fc6In[11] = Symlog(hpToStun);
                fc6In[12] = hpToStun > 0f ? 1f : 0f;
                fc6In[13] = Math.Clamp(hpToStun / foeHpSafe, 0f, 2f);
                fc6In[14] = Symlog(stunDef);
                fc6In[15] = (stunThr > 0f && stunDef == 0f) ? 1f : 0f;
                fc6In[16] = Math.Clamp(stunDef / foeHpSafe, 0f, 2f);
                fc6In[17] = Symlog(doomPlay);
                fc6In[18] = doomPlay > 0f ? 1f : 0f;
                fc6In[19] = Math.Clamp(doomPlay / foeHpSafe, 0f, 2f);
                fc6In[20] = doomMiss;
                fc6In[21] = Symlog(doomGapPos);
                fc6In[22] = doomGapRaw == 0f ? 1f : 0f;
                fc6In[23] = Math.Clamp(doomGapPos / foeHpSafe, 0f, 2f) * (1f - doomMiss);
                fc6In[24] = doomGapRaw > 0f ? 1f : 0f;
                fc6In[25] = Symlog(artAmt);
                fc6In[26] = artAmt > 0f ? 1f : 0f;
                fc6In[27] = Math.Clamp(artAmt * 0.25f, 0f, 4f);
                fc6In[28] = Symlog(orbDmg);
                fc6In[29] = orbDmg > 0f ? 1f : 0f;
                fc6In[30] = Math.Clamp(orbDmg / foeEhpSafe, 0f, 2f);
                fc6In[31] = Symlog(bsNow);
                fc6In[32] = Math.Clamp(bsNow / pHpSafe, 0f, 2f);
                fc6In[33] = Symlog(bsFlip);
                fc6In[34] = Math.Clamp(bsFlip / pHpSafe, 0f, 2f);
                fc6In[35] = Symlog(bsNow - bsFlip);
                fc6In[36] = Symlog(partnerStr);
                fc6In[37] = partnerStr > 0f ? 1f : 0f;
                fc6In[38] = Math.Clamp(partnerStr * 0.2f, 0f, 4f);
                int fc6Flags = (raw[ro + c6.Fc6Flo] & 0x7FFF) | ((raw[ro + c6.Fc6Fhi] & 0x7FFF) << 15);
                for (int b = 0; b < 16; b++) fc6In[39 + b] = ((fc6Flags >> b) & 1) != 0 ? 1f : 0f;

                LayerNormNoAffine(fc6In, fc6Ln);
                LinearInto(fc6Ln, c6.Fc6InW, c6.Fc6InB, fc6Hid, 55, c6.DFc6);
                GeluTanhInPlace(fc6Hid);
                LinearNoBiasInto(fc6Hid, c6.Fc6OwnerOutW, tmpD, c6.DFc6, d);
                AddInPlace(P_tok.AsSpan(owner * d, d), tmpD, d);
                LinearNoBiasInto(fc6Hid, c6.Fc6GlobalOutW, tmpD, c6.DFc6, d);
                AddInPlace(P_tok.AsSpan(0, d), tmpD, d);
            }
            else // EntTurnCalc6
            {
                tc6In ??= new float[62];
                tc6Ln ??= new float[62];
                tc6Hid ??= new float[c6.DTc6];

                bool ownCre = types[owner] == EntCreature;
                int creSeat = ownCre ? raw[owner * W + c6.CreSeat] : -1;
                int tc6SeatId = Math.Clamp((ownCre && creSeat >= 0 && creSeat < 4) ? creSeat : actSeat, 0, 3);
                float tc6CreHp = ownCre ? MathF.Max(0f, raw[owner * W + c6.CreHp]) : 0f;
                float tc6HpSafe = MathF.Max(1f, tc6CreHp > 0f ? tc6CreHp : pHpSafe);

                float bHand = MathF.Max(0f, raw[ro + c6.Tc6BHand]);
                float bPlay = MathF.Max(0f, raw[ro + c6.Tc6BPlay]);
                float bRem = Math.Clamp((float)raw[ro + c6.Tc6BRem], 0f, 1f);
                float bBlk = MathF.Max(0f, raw[ro + c6.Tc6BBlk]);
                float bDmg = MathF.Max(0f, raw[ro + c6.Tc6BDmg]);
                int orbKind = raw[ro + c6.Tc6OrbKind];
                float evokeV = MathF.Max(0f, raw[ro + c6.Tc6EvokeV]);
                float frostBlk = MathF.Max(0f, raw[ro + c6.Tc6FrostBlk]);
                float plasmaEn = MathF.Max(0f, raw[ro + c6.Tc6PlasmaEn]);
                float orbBestDmg = MathF.Max(0f, raw[ro + c6.Tc6OrbBestDmg]);
                float orbHpMin = MathF.Max(0f, raw[ro + c6.Tc6OrbHpMin]);
                float ostyHp = MathF.Max(0f, raw[ro + c6.Tc6OstyHp]);
                float ostyHpMin = MathF.Max(0f, raw[ro + c6.Tc6OstyHpMin]);
                float unpowDmg = MathF.Max(0f, raw[ro + c6.Tc6UnpowDmg]);
                int facing = raw[ro + c6.Tc6Facing];
                float flipDelta = raw[ro + c6.Tc6FlipDelta]; // signed!
                float hpNowFlip = MathF.Max(0f, raw[ro + c6.Tc6HpNowFlip]);
                float hpMinFlip = MathF.Max(0f, raw[ro + c6.Tc6HpMinFlip]);
                int tc6Flags = raw[ro + c6.Tc6Flags];

                tc6In[0] = Math.Clamp(bHand * 0.2f, 0f, 4f);
                tc6In[1] = bHand > 0f ? 1f : 0f;
                tc6In[2] = Math.Clamp(bPlay * 0.2f, 0f, 4f);
                tc6In[3] = bPlay > 0f ? 1f : 0f;
                tc6In[4] = bRem;
                tc6In[5] = Symlog(bBlk);
                tc6In[6] = Math.Clamp(bBlk / tc6HpSafe, 0f, 2f);
                tc6In[7] = Symlog(bDmg);
                tc6In[8] = bDmg > 0f ? 1f : 0f;
                tc6In[9] = Symlog(evokeV);
                tc6In[10] = evokeV > 0f ? 1f : 0f;
                tc6In[11] = Symlog(frostBlk);
                tc6In[12] = frostBlk > 0f ? 1f : 0f;
                tc6In[13] = Math.Clamp(frostBlk / tc6HpSafe, 0f, 2f);
                tc6In[14] = Math.Clamp(plasmaEn * 0.25f, 0f, 4f);
                tc6In[15] = plasmaEn > 0f ? 1f : 0f;
                tc6In[16] = Symlog(orbBestDmg);
                tc6In[17] = orbBestDmg > 0f ? 1f : 0f;
                tc6In[18] = Symlog(orbHpMin);
                tc6In[19] = orbHpMin > 0f ? 1f : 0f;
                tc6In[20] = Math.Clamp(orbHpMin / tc6HpSafe, 0f, 2f);
                tc6In[21] = Symlog(ostyHp);
                tc6In[22] = ostyHp > 0f ? 1f : 0f;
                tc6In[23] = Math.Clamp(ostyHp / tc6HpSafe, 0f, 2f);
                tc6In[24] = Symlog(ostyHpMin);
                tc6In[25] = ostyHpMin > 0f ? 1f : 0f;
                tc6In[26] = Math.Clamp(ostyHpMin / tc6HpSafe, 0f, 2f);
                tc6In[27] = Symlog(unpowDmg);
                tc6In[28] = unpowDmg > 0f ? 1f : 0f;
                tc6In[29] = Math.Clamp(unpowDmg / tc6HpSafe, 0f, 2f);
                tc6In[30] = Symlog(flipDelta);
                tc6In[31] = flipDelta > 0f ? 1f : 0f;
                tc6In[32] = flipDelta < 0f ? 1f : 0f;
                tc6In[33] = Math.Clamp(flipDelta / tc6HpSafe, -2f, 2f);
                tc6In[34] = Symlog(hpNowFlip);
                tc6In[35] = Math.Clamp(hpNowFlip / tc6HpSafe, 0f, 2f);
                tc6In[36] = Symlog(hpMinFlip);
                tc6In[37] = Math.Clamp(hpMinFlip / tc6HpSafe, 0f, 2f);
                for (int k = 0; k < 6; k++) tc6In[38 + k] = orbKind == k ? 1f : 0f;
                for (int k = 0; k < 3; k++) tc6In[44 + k] = facing == k ? 1f : 0f;
                for (int b = 0; b < 15; b++) tc6In[47 + b] = ((tc6Flags >> b) & 1) != 0 ? 1f : 0f;

                LayerNormNoAffine(tc6In, tc6Ln);
                LinearInto(tc6Ln, c6.Tc6InW, c6.Tc6InB, tc6Hid, 62, c6.DTc6);
                GeluTanhInPlace(tc6Hid);
                LinearNoBiasInto(tc6Hid, c6.Tc6GlobalOutW, tmpD, c6.DTc6, d);
                AddInPlace(P_tok.AsSpan(0, d), tmpD, d);
                if (seatExists[tc6SeatId] && seatTok[tc6SeatId] >= 0 && seatTok[tc6SeatId] < T)
                {
                    LinearNoBiasInto(tc6Hid, c6.Tc6SeatOutW, tmpD, c6.DTc6, d);
                    AddInPlace(P_tok.AsSpan(seatTok[tc6SeatId] * d, d), tmpD, d);
                }
            }
        }
    }

    // ------------------------------------------------------------------ OrbControlV1 (Defect)
    private void ApplyOrbControlV1PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, float[] tmpD)
    {
        OrbControlV1Data oc = _orbControlV1!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        int actSeat = 0;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[t * W + oc.DecActSeat], 0, 3);
            }
        }

        bool anyProtect = false, anyEvoker = false, anyLethal = false;
        float frontDarkEvoke = 0f;
        float minFoeHp = 1e9f;
        bool hasFoe = false;
        bool hasCables = false;
        int actPlayerTok = -1;

        for (int t = 0; t < T; t++)
        {
            int tp = types[t];
            int ro = t * W;
            if (tp == EntCard && raw[ro + oc.CZone] == ZoneHand && raw[ro + oc.CSeat] == actSeat)
            {
                int hf = raw[ro + oc.CHFlags];
                if (((hf >> 4) & 1) != 0) anyLethal = true;
                if (((hf >> 6) & 1) != 0) anyProtect = true;
                int cid = Math.Clamp((int)raw[ro + oc.CId], 0, oc.NCardRows - 1);
                if (oc.CardIsEvoker[cid] != 0) anyEvoker = true;
            }
            else if (tp == EntOrb && raw[ro + oc.OrbSeat] == actSeat && raw[ro + oc.OrbPos] == 0)
            {
                int oid = raw[ro + oc.OrbId];
                if (oid > 0 && oid == oc.IdDark)
                {
                    frontDarkEvoke += MathF.Max(0f, raw[ro + oc.OrbEvoke]);
                }
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + oc.CrKind];
                if (ck == CreatureKindEnemy && raw[ro + oc.CrAlive] == 1 && raw[ro + oc.CrHit] == 1 && raw[ro + oc.CrHp] > 0)
                {
                    float hp = raw[ro + oc.CrHp];
                    if (hp < minFoeHp) minFoeHp = hp;
                    hasFoe = true;
                }
                else if (ck == CreatureKindPlayer && raw[ro + oc.CrSeat] == actSeat)
                {
                    actPlayerTok = t;
                }
            }
            else if (tp == EntRelic && raw[ro + oc.RZone] == ItemZoneOwned && raw[ro + oc.RSeat] == actSeat
                     && (raw[ro + oc.RFlags] & RelicFlagUsedUp) == 0)
            {
                int rid = raw[ro + oc.RRid];
                if (rid > 0 && rid == oc.IdCables) hasCables = true;
            }
        }

        float weakestEhp = 0f;
        if (hasFoe)
        {
            for (int t = 0; t < T; t++)
            {
                if (types[t] == EntCreature)
                {
                    int ro = t * W;
                    if (raw[ro + oc.CrKind] == CreatureKindEnemy && raw[ro + oc.CrAlive] == 1 && raw[ro + oc.CrHit] == 1
                        && raw[ro + oc.CrHp] > 0 && raw[ro + oc.CrHp] <= minFoeHp + 0.5f)
                    {
                        weakestEhp = raw[ro + oc.CrHp] + MathF.Max(0f, raw[ro + oc.CrBlock]);
                        break;
                    }
                }
            }
        }

        float loopAmt = 0f;
        if (actPlayerTok >= 0 && oc.IdLoop > 0)
        {
            for (int row = k0; row < v0; row++)
            {
                if (types[row] == EntPower && rel[row * 3 + 0] == actPlayerTok && raw[row * W + oc.PwPid] == oc.IdLoop)
                {
                    loopAmt += MathF.Max(0f, raw[row * W + oc.PwAmt]);
                }
            }
            for (int t = 0; t < T; t++)
            {
                if (types[t] == EntPower && rel[t * 3 + 0] == actPlayerTok && raw[t * W + oc.PwPid] == oc.IdLoop)
                {
                    loopAmt += MathF.Max(0f, raw[t * W + oc.PwAmt]);
                }
            }
        }

        float anyProtectF = anyProtect ? 1f : 0f;
        float anyEvokerF = anyEvoker ? 1f : 0f;
        float anyLethalF = anyLethal ? 1f : 0f;
        float frontDarkSym = Symlog(frontDarkEvoke);
        float frontDarkRatio = hasFoe ? Math.Clamp(frontDarkEvoke / MathF.Max(1f, weakestEhp), 0f, 2f) : 0f;
        float loopSym = Symlog(loopAmt);
        float hasCablesF = hasCables ? 1f : 0f;

        float[] feats = new float[15];
        float[] ln = new float[15];
        float[] hid = new float[oc.Hidden];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            if (raw[ro + oc.CZone] != ZoneHand || raw[ro + oc.CSeat] != actSeat) continue;

            int hf = raw[ro + oc.CHFlags];
            float bLethal = ((hf >> 4) & 1) != 0 ? 1f : 0f;
            float bDarkOverfl = ((hf >> 5) & 1) != 0 ? 1f : 0f;
            float bDarkProt = ((hf >> 6) & 1) != 0 ? 1f : 0f;
            float bLoopRot = ((hf >> 7) & 1) != 0 ? 1f : 0f;

            feats[0] = bLethal;
            feats[1] = bDarkOverfl;
            feats[2] = bDarkProt;
            feats[3] = bLoopRot;
            feats[4] = anyProtectF;
            feats[5] = anyEvokerF;
            feats[6] = anyLethalF;
            feats[7] = frontDarkSym;
            feats[8] = frontDarkRatio;
            feats[9] = bDarkOverfl * anyProtectF;
            feats[10] = bDarkOverfl * anyEvokerF;
            feats[11] = bDarkOverfl * frontDarkRatio;
            feats[12] = loopSym;
            feats[13] = hasCablesF;
            feats[14] = bLoopRot * (loopSym + hasCablesF);

            float absSum = 0f;
            for (int i = 0; i < 15; i++) absSum += MathF.Abs(feats[i]);
            if (absSum <= 0f) continue;

            LayerNormNoAffine(feats, ln);
            LinearInto(ln, oc.InProjW, oc.InProjB, hid, 15, oc.Hidden);
            GeluTanhInPlace(hid);
            LinearNoBiasInto(hid, oc.OutW, tmpD, oc.Hidden, d);
            AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
        }
    }

    // ------------------------------------------------------------------ CrystalMech (v1 + v2)
    private void ApplyCrystalMech(
        SpireNetSample sample,
        float[] H,
        ref float[]? cmActDelta,
        ref float[]? mechGlobalPost,
        float[] tmpD)
    {
        CrystalMechData cm = _crystalMech!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0 || types[0] != EntGlobal || raw[cm.GKind] != KindCrystal) return;

        float divinations = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision) divinations += raw[t * W + cm.DDivinations];
        }
        float divNorm = Math.Clamp(divinations, 0f, 6f) / 6f;

        const int GH = 11, GW = 11;
        float[,] hidden = new float[GH, GW];
        float[,] curseRev = new float[GH, GW];
        float[,] goodRev = new float[GH, GW];
        float[,] emptyRev = new float[GH, GW];
        float[,] present = new float[GH, GW];
        int[] tokCellY = new int[T];
        int[] tokCellX = new int[T];
        bool[] tokIsCell = new bool[T];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCell) continue;
            int ro = t * W;
            int cx = raw[ro + cm.CellX];
            int cy = raw[ro + cm.CellY];
            if (cx < 0 || cx >= GW || cy < 0 || cy >= GH) continue;
            tokIsCell[t] = true;
            tokCellX[t] = cx;
            tokCellY[t] = cy;
            present[cy, cx] = 1f;
            if (raw[ro + cm.CellHidden] != 0)
            {
                hidden[cy, cx] = 1f;
            }
            else
            {
                int itype = raw[ro + cm.CellItemType];
                int igood = raw[ro + cm.CellItemGood];
                bool isCurse = cm.IdCurse > 0 ? itype == cm.IdCurse : igood == 0;
                bool isGood = !isCurse && igood == 1;
                if (isCurse) curseRev[cy, cx] = 1f;
                else if (isGood) goodRev[cy, cx] = 1f;
                else emptyRev[cy, cx] = 1f;
            }
        }

        float totalCurseRev = 0f, totalPresent = 0f, totalHidden = 0f, totalGoodRev = 0f;
        for (int y = 0; y < GH; y++)
            for (int x = 0; x < GW; x++)
            {
                totalCurseRev += curseRev[y, x];
                totalPresent += present[y, x];
                totalHidden += hidden[y, x];
                totalGoodRev += goodRev[y, x];
            }

        float[,] feasProb = new float[10, 10];
        float nFeas = 0f;
        bool inPartial = totalCurseRev >= 0.5f && totalCurseRev <= 3.5f;
        if (inPartial)
        {
            for (int ty = 0; ty < 10; ty++)
                for (int tx = 0; tx < 10; tx++)
                {
                    float sc = curseRev[ty, tx] + curseRev[ty, tx + 1] + curseRev[ty + 1, tx] + curseRev[ty + 1, tx + 1];
                    float sn = (goodRev[ty, tx] + emptyRev[ty, tx]) + (goodRev[ty, tx + 1] + emptyRev[ty, tx + 1])
                             + (goodRev[ty + 1, tx] + emptyRev[ty + 1, tx]) + (goodRev[ty + 1, tx + 1] + emptyRev[ty + 1, tx + 1]);
                    float sp = present[ty, tx] + present[ty, tx + 1] + present[ty + 1, tx] + present[ty + 1, tx + 1];
                    if (sc > totalCurseRev - 0.5f && sn < 0.5f && sp > 3.5f)
                    {
                        feasProb[ty, tx] = 1f;
                        nFeas += 1f;
                    }
                }
            if (nFeas > 0.5f)
            {
                float inv = 1f / nFeas;
                for (int ty = 0; ty < 10; ty++)
                    for (int tx = 0; tx < 10; tx++) feasProb[ty, tx] *= inv;
            }
        }
        float hasPartialCurse = (inPartial && nFeas > 0.5f) ? 1f : 0f;

        float[,] pCurseCell = new float[GH, GW];
        for (int ty = 0; ty < 10; ty++)
            for (int tx = 0; tx < 10; tx++)
            {
                float p = feasProb[ty, tx];
                if (p <= 0f) continue;
                pCurseCell[ty, tx] += p;
                pCurseCell[ty, tx + 1] += p;
                pCurseCell[ty + 1, tx] += p;
                pCurseCell[ty + 1, tx + 1] += p;
            }
        for (int y = 0; y < GH; y++)
            for (int x = 0; x < GW; x++)
                pCurseCell[y, x] = Math.Clamp(pCurseCell[y, x] * hidden[y, x], 0f, 1f);

        float[,] goodOrthoHid = new float[GH, GW];
        float[,] goodDiagHid = new float[GH, GW];
        float[,] borderAdj = new float[GH, GW];
        for (int y = 0; y < GH; y++)
            for (int x = 0; x < GW; x++)
            {
                float gO = 0f, gD = 0f, pO = 0f, rO = 0f;
                int[] ody = { -1, 1, 0, 0 }, odx = { 0, 0, -1, 1 };
                for (int k = 0; k < 4; k++)
                {
                    int ny = y + ody[k], nx = x + odx[k];
                    if (ny >= 0 && ny < GH && nx >= 0 && nx < GW)
                    {
                        gO += goodRev[ny, nx];
                        pO += present[ny, nx];
                        rO += present[ny, nx] * (1f - hidden[ny, nx]);
                    }
                }
                int[] ddy = { -1, -1, 1, 1 }, ddx = { -1, 1, -1, 1 };
                for (int k = 0; k < 4; k++)
                {
                    int ny = y + ddy[k], nx = x + ddx[k];
                    if (ny >= 0 && ny < GH && nx >= 0 && nx < GW) gD += goodRev[ny, nx];
                }
                goodOrthoHid[y, x] = (gO > 0.5f ? 1f : 0f) * hidden[y, x];
                goodDiagHid[y, x] = (gD > 0.5f ? 1f : 0f) * hidden[y, x];
                borderAdj[y, x] = ((pO < 3.5f || rO > 0.5f) ? 1f : 0f) * present[y, x];
            }

        float[,] hid3 = new float[GH, GW], pCurse3 = new float[GH, GW], gO3 = new float[GH, GW], gD3 = new float[GH, GW];
        for (int y = 0; y < GH; y++)
            for (int x = 0; x < GW; x++)
            {
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        int ny = y + dy, nx = x + dx;
                        if (ny >= 0 && ny < GH && nx >= 0 && nx < GW)
                        {
                            hid3[y, x] += hidden[ny, nx];
                            pCurse3[y, x] += pCurseCell[ny, nx];
                            gO3[y, x] += goodOrthoHid[ny, nx];
                            gD3[y, x] += goodDiagHid[ny, nx];
                        }
                    }
            }

        // Cell features -> H[cellRow]
        float[] cf = new float[6];
        for (int t = 0; t < T; t++)
        {
            if (!tokIsCell[t]) continue;
            int y = tokCellY[t], x = tokCellX[t];
            cf[0] = pCurseCell[y, x];
            cf[1] = hasPartialCurse * hidden[y, x];
            cf[2] = goodOrthoHid[y, x];
            cf[3] = goodDiagHid[y, x];
            cf[4] = hid3[y, x] / 9f;
            cf[5] = borderAdj[y, x];
            LinearNoBiasInto(cf, cm.CellInW, tmpD, 6, d);
            AddInPlace(H.AsSpan(t * d, d), tmpD, d);
        }

        // Action features -> cmActDelta
        int A = sample.NActions;
        int a0 = T + sample.NKids + sample.NVars;
        cmActDelta ??= new float[A * d];
        float[] af = new float[10];
        for (int a = 0; a < A; a++)
        {
            int r = a0 + a;
            if (raw[r * W + cm.AVerb] != VerbCrystalClick) continue;
            int src = rel[r * 3 + 0];
            if (src < 0 || src >= T || !tokIsCell[src]) continue;
            int cy = tokCellY[src], cx = tokCellX[src];
            int aux = raw[r * W + cm.AAux];
            bool isBig = cm.IdBigTool > 0 ? aux == cm.IdBigTool : aux >= 3;

            float pComp = 0f, pHit = 0f;
            if (hasPartialCurse > 0.5f)
            {
                int rad = isBig ? 1 : 0;
                for (int ty = Math.Max(0, cy - 2); ty <= Math.Min(9, cy + 1); ty++)
                    for (int tx = Math.Max(0, cx - 2); tx <= Math.Min(9, cx + 1); tx++)
                    {
                        float fp = feasProb[ty, tx];
                        if (fp <= 0f) continue;
                        float cov = 0f, tot = 0f;
                        for (int oy = 0; oy < 2; oy++)
                            for (int ox = 0; ox < 2; ox++)
                            {
                                float hv = hidden[ty + oy, tx + ox];
                                tot += hv;
                                if (Math.Abs(ty + oy - cy) <= rad && Math.Abs(tx + ox - cx) <= rad) cov += hv;
                            }
                        if (cov > 0.5f)
                        {
                            pHit += fp;
                            if (tot - cov < 0.5f) pComp += fp;
                        }
                    }
            }
            pComp = Math.Clamp(pComp, 0f, 1f);
            pHit = Math.Clamp(pHit, 0f, 1f);

            af[0] = (isBig ? hid3[cy, cx] : hidden[cy, cx]) / 9f;
            af[1] = pComp;
            af[2] = pComp >= 0.999f ? 1f : 0f;
            af[3] = pHit;
            af[4] = (isBig ? pCurse3[cy, cx] : pCurseCell[cy, cx]) / 3f;
            af[5] = (isBig ? gO3[cy, cx] : goodOrthoHid[cy, cx]) / 4f;
            af[6] = (isBig ? gD3[cy, cx] : goodDiagHid[cy, cx]) / 4f;
            af[7] = hasPartialCurse;
            af[8] = isBig ? 1f : 0f;
            af[9] = divNorm;
            LinearNoBiasInto(af, cm.ActInW, tmpD, 10, d);
            AddInPlace(cmActDelta.AsSpan(a * d, d), tmpD, d);
        }

        // Global post features
        mechGlobalPost ??= new float[d];
        float[] gf =
        {
            hasPartialCurse,
            totalCurseRev / 4f,
            nFeas / 4f,
            totalHidden / MathF.Max(1f, totalPresent),
            totalGoodRev / 12f,
            divNorm,
        };
        LinearNoBiasInto(gf, cm.GlobalPostW, tmpD, 6, d);
        AddInPlace(mechGlobalPost, tmpD, d);
    }

    private static void EvalRectActionAt(
        float[,] hidden,
        float[,] probMap,
        int rh,
        int rw,
        int cy,
        int cx,
        int rad,
        out float expComp,
        out float expProg,
        out float expHit)
    {
        int nh = 11 - rh + 1;
        int nw = 11 - rw + 1;
        expComp = 0f;
        expProg = 0f;
        expHit = 0f;
        int tyMin = Math.Max(0, cy - rh);
        int tyMax = Math.Min(nh - 1, cy + 1);
        int txMin = Math.Max(0, cx - rw);
        int txMax = Math.Min(nw - 1, cx + 1);
        for (int ty = tyMin; ty <= tyMax; ty++)
            for (int tx = txMin; tx <= txMax; tx++)
            {
                float fp = probMap[ty, tx];
                if (fp <= 0f) continue;
                float cov = 0f, tot = 0f;
                for (int oy = 0; oy < rh; oy++)
                    for (int ox = 0; ox < rw; ox++)
                    {
                        float hv = hidden[ty + oy, tx + ox];
                        tot += hv;
                        if (Math.Abs(ty + oy - cy) <= rad && Math.Abs(tx + ox - cx) <= rad) cov += hv;
                    }
                if (cov > 0.5f)
                {
                    expHit += fp;
                    if (tot - cov < 0.5f) expComp += fp;
                }
                if (tot > 0.5f) expProg += fp * (cov / tot);
            }
    }

    private void ApplyCrystalMechV2(
        SpireNetSample sample,
        float[] H,
        ref float[]? cmActDelta,
        ref float[]? mechGlobalPost,
        float[] tmpD)
    {
        CrystalMechV2Data c2 = _crystalMechV2!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        if (T <= 0 || types[0] != EntGlobal || raw[c2.GKind] != KindCrystal) return;

        float divinations = 0f, potSlots = 0f, potOwned = 0f;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t];
            int ro = t * W;
            if (tp == EntDecision) divinations += raw[ro + c2.DDivinations];
            else if (tp == EntSeat && (raw[ro + c2.SActs] & 1) != 0) potSlots += raw[ro + c2.SPotSlots];
            else if (tp == EntPotion && raw[ro + c2.PtZone] == ItemZoneOwned) potOwned += 1f;
        }
        divinations = Math.Clamp(divinations, 0f, 12f);
        float hasEmptyPot = (potSlots - potOwned) > 0.5f ? 1f : 0f;

        const int GH = 11, GW = 11, K = 16;
        float[,] hidden = new float[GH, GW];
        float[,] present = new float[GH, GW];
        float[,] revealed = new float[GH, GW];
        float[,] curseRev = new float[GH, GW];
        float[,] relicRev = new float[GH, GW];
        float[,,] itemRev = new float[K, GH, GW];
        bool[] slotIsCard = new bool[K], slotIsPot = new bool[K], slotIsGold = new bool[K];
        float[] slotNRev = new float[K];
        int[] tokCellY = new int[T], tokCellX = new int[T];
        bool[] tokIsCell = new bool[T];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCell) continue;
            int ro = t * W;
            int cx = raw[ro + c2.CellX], cy = raw[ro + c2.CellY];
            if (cx < 0 || cx >= GW || cy < 0 || cy >= GH) continue;
            tokIsCell[t] = true;
            tokCellX[t] = cx;
            tokCellY[t] = cy;
            present[cy, cx] = 1f;
            if (raw[ro + c2.CellHidden] != 0)
            {
                hidden[cy, cx] = 1f;
                continue;
            }
            revealed[cy, cx] = 1f;
            int itype = raw[ro + c2.CellItemType];
            int igood = raw[ro + c2.CellItemGood];
            int iidx = raw[ro + c2.CellItemIdx];
            bool isCurse = c2.IdCurse > 0 ? itype == c2.IdCurse : igood == 0;
            bool isCard = c2.IdCardReward > 0 && itype == c2.IdCardReward;
            bool isPot = c2.IdPotion > 0 && itype == c2.IdPotion;
            bool isGold = c2.IdGold > 0 && itype == c2.IdGold;
            bool isRelic = c2.IdRelic > 0 && itype == c2.IdRelic;
            if (isCurse) curseRev[cy, cx] = 1f;
            if (isRelic) relicRev[cy, cx] = 1f;
            if (isCard || isPot || isGold)
            {
                int slot = Math.Clamp(iidx >= 0 ? iidx : 0, 0, K - 1);
                if (itemRev[slot, cy, cx] < 0.5f)
                {
                    itemRev[slot, cy, cx] = 1f;
                    slotNRev[slot] += 1f;
                }
                if (isCard) slotIsCard[slot] = true;
                if (isPot) slotIsPot[slot] = true;
                if (isGold) slotIsGold[slot] = true;
            }
        }

        // Exact 2x2 Curse
        float totalCurseRev = 0f, totalRelicRev = 0f;
        for (int y = 0; y < GH; y++)
            for (int x = 0; x < GW; x++) { totalCurseRev += curseRev[y, x]; totalRelicRev += relicRev[y, x]; }

        float[,] probCurse2x2 = new float[10, 10];
        if (totalCurseRev >= 0.5f && totalCurseRev <= 3.5f)
        {
            float nf = 0f;
            for (int ty = 0; ty < 10; ty++)
                for (int tx = 0; tx < 10; tx++)
                {
                    float sc = 0f, so = 0f, sp = 0f;
                    for (int oy = 0; oy < 2; oy++)
                        for (int ox = 0; ox < 2; ox++)
                        {
                            sc += curseRev[ty + oy, tx + ox];
                            so += MathF.Max(0f, revealed[ty + oy, tx + ox] - curseRev[ty + oy, tx + ox]);
                            sp += present[ty + oy, tx + ox];
                        }
                    if (sc > totalCurseRev - 0.5f && so < 0.5f && sp > 3.5f) { probCurse2x2[ty, tx] = 1f; nf += 1f; }
                }
            if (nf > 0.5f) for (int ty = 0; ty < 10; ty++) for (int tx = 0; tx < 10; tx++) probCurse2x2[ty, tx] /= nf;
        }
        float[,] pCurseCell = new float[GH, GW];
        for (int ty = 0; ty < 10; ty++)
            for (int tx = 0; tx < 10; tx++)
            {
                float p = probCurse2x2[ty, tx];
                if (p <= 0f) continue;
                for (int oy = 0; oy < 2; oy++) for (int ox = 0; ox < 2; ox++) pCurseCell[ty + oy, tx + ox] += p;
            }
        for (int y = 0; y < GH; y++) for (int x = 0; x < GW; x++) pCurseCell[y, x] = Math.Clamp(pCurseCell[y, x] * hidden[y, x], 0f, 1f);

        // Per-slot CardReward (2x2), Potion (3x1 + 2x2), Gold (1x2)
        float[,] probCard2x2 = new float[10, 10];
        float[,] probPot3x1 = new float[9, 11];
        float[,] probPot2x2 = new float[10, 10];
        float[,] probGold1x2 = new float[11, 10];
        bool[] cardIncomp = new bool[K], cardComp = new bool[K], potIncomp = new bool[K], potComp = new bool[K], goldComp = new bool[K];

        for (int s = 0; s < K; s++)
        {
            if (slotNRev[s] < 0.5f) continue;
            if (slotIsCard[s])
            {
                if (slotNRev[s] >= 3.5f) { cardComp[s] = true; }
                else
                {
                    float[,] f = new float[10, 10];
                    float nf = 0f;
                    for (int ty = 0; ty < 10; ty++)
                        for (int tx = 0; tx < 10; tx++)
                        {
                            float sr = 0f, so = 0f, sp = 0f, sh = 0f;
                            for (int oy = 0; oy < 2; oy++)
                                for (int ox = 0; ox < 2; ox++)
                                {
                                    sr += itemRev[s, ty + oy, tx + ox];
                                    so += MathF.Max(0f, revealed[ty + oy, tx + ox] - itemRev[s, ty + oy, tx + ox]);
                                    sp += present[ty + oy, tx + ox];
                                    sh += hidden[ty + oy, tx + ox];
                                }
                            if (sr > slotNRev[s] - 0.5f && so < 0.5f && sp > 3.5f && sh > 0.5f) { f[ty, tx] = 1f; nf += 1f; }
                        }
                    if (nf > 0.5f)
                    {
                        cardIncomp[s] = true;
                        float inv = 1f / nf;
                        for (int ty = 0; ty < 10; ty++) for (int tx = 0; tx < 10; tx++) probCard2x2[ty, tx] += f[ty, tx] * inv;
                    }
                }
            }
            if (slotIsPot[s])
            {
                bool isComp3x1 = false;
                float[,] f3 = new float[9, 11];
                float n3 = 0f;
                for (int ty = 0; ty < 9; ty++)
                    for (int tx = 0; tx < 11; tx++)
                    {
                        float sr = 0f, so = 0f, sp = 0f, sh = 0f;
                        for (int oy = 0; oy < 3; oy++)
                        {
                            sr += itemRev[s, ty + oy, tx];
                            so += MathF.Max(0f, revealed[ty + oy, tx] - itemRev[s, ty + oy, tx]);
                            sp += present[ty + oy, tx];
                            sh += hidden[ty + oy, tx];
                        }
                        if (sr > slotNRev[s] - 0.5f && so < 0.5f && sp > 2.5f)
                        {
                            if (slotNRev[s] >= 2.5f && slotNRev[s] <= 3.5f && sh < 0.5f) isComp3x1 = true;
                            if (sh > 0.5f) { f3[ty, tx] = 1f; n3 += 1f; }
                        }
                    }
                bool isComp2x2 = slotNRev[s] >= 3.5f;
                if (isComp3x1 || isComp2x2)
                {
                    potComp[s] = true;
                }
                else
                {
                    float[,] f2 = new float[10, 10];
                    float n2 = 0f;
                    for (int ty = 0; ty < 10; ty++)
                        for (int tx = 0; tx < 10; tx++)
                        {
                            float sr = 0f, so = 0f, sp = 0f, sh = 0f;
                            for (int oy = 0; oy < 2; oy++)
                                for (int ox = 0; ox < 2; ox++)
                                {
                                    sr += itemRev[s, ty + oy, tx + ox];
                                    so += MathF.Max(0f, revealed[ty + oy, tx + ox] - itemRev[s, ty + oy, tx + ox]);
                                    sp += present[ty + oy, tx + ox];
                                    sh += hidden[ty + oy, tx + ox];
                                }
                            if (sr > slotNRev[s] - 0.5f && so < 0.5f && sp > 3.5f && sh > 0.5f) { f2[ty, tx] = 1f; n2 += 1f; }
                        }
                    if (n3 + n2 > 0.5f)
                    {
                        potIncomp[s] = true;
                        float wt = 2f * n3 + n2;
                        for (int ty = 0; ty < 9; ty++) for (int tx = 0; tx < 11; tx++) probPot3x1[ty, tx] += (2f * f3[ty, tx]) / wt;
                        for (int ty = 0; ty < 10; ty++) for (int tx = 0; tx < 10; tx++) probPot2x2[ty, tx] += f2[ty, tx] / wt;
                    }
                }
            }
            if (slotIsGold[s])
            {
                if (slotNRev[s] >= 1.5f) { goldComp[s] = true; }
                else
                {
                    float[,] f12 = new float[11, 10];
                    float nf = 0f;
                    for (int ty = 0; ty < 11; ty++)
                        for (int tx = 0; tx < 10; tx++)
                        {
                            float sr = itemRev[s, ty, tx] + itemRev[s, ty, tx + 1];
                            float so = MathF.Max(0f, revealed[ty, tx] - itemRev[s, ty, tx]) + MathF.Max(0f, revealed[ty, tx + 1] - itemRev[s, ty, tx + 1]);
                            float sp = present[ty, tx] + present[ty, tx + 1];
                            float sh = hidden[ty, tx] + hidden[ty, tx + 1];
                            if (sr > 0.5f && so < 0.5f && sp > 1.5f && sh > 0.5f) { f12[ty, tx] = 1f; nf += 1f; }
                        }
                    if (nf > 0.5f)
                    {
                        float sc = (2f / 7f) / nf;
                        for (int ty = 0; ty < 11; ty++) for (int tx = 0; tx < 10; tx++) probGold1x2[ty, tx] += f12[ty, tx] * sc;
                    }
                    else
                    {
                        goldComp[s] = true;
                    }
                }
            }
        }

        // Exact 4x4 Relic with divinations >= min_clicks_needed gate
        float[,] probRelicOk = new float[8, 8];
        float[,] probRelicDead = new float[8, 8];
        bool hasCompRelic = false, hasDeadRelic = false;
        bool relicDone = totalRelicRev >= 15.5f;
        if (totalRelicRev >= 0.5f && totalRelicRev <= 15.5f)
        {
            float[,] fOk = new float[8, 8], fDead = new float[8, 8];
            float nAll = 0f, nOk = 0f, nDead = 0f;
            for (int ty = 0; ty < 8; ty++)
                for (int tx = 0; tx < 8; tx++)
                {
                    float sr = 0f, so = 0f, sp = 0f, nh = 0f;
                    for (int oy = 0; oy < 4; oy++)
                        for (int ox = 0; ox < 4; ox++)
                        {
                            sr += relicRev[ty + oy, tx + ox];
                            so += MathF.Max(0f, revealed[ty + oy, tx + ox] - relicRev[ty + oy, tx + ox]);
                            sp += present[ty + oy, tx + ox];
                            nh += hidden[ty + oy, tx + ox];
                        }
                    if (!(sr > totalRelicRev - 0.5f && so < 0.5f && sp > 15.5f && nh > 0.5f)) continue;
                    bool c00 = hidden[ty, tx] > 0.5f, c03 = hidden[ty, tx + 3] > 0.5f;
                    bool c30 = hidden[ty + 3, tx] > 0.5f, c33 = hidden[ty + 3, tx + 3] > 0.5f;
                    float corners = (c00 ? 1f : 0f) + (c03 ? 1f : 0f) + (c30 ? 1f : 0f) + (c33 ? 1f : 0f);
                    bool row0 = (hidden[ty, tx] + hidden[ty, tx + 1] + hidden[ty, tx + 2] + hidden[ty, tx + 3]) > 0.5f;
                    bool row3 = (hidden[ty + 3, tx] + hidden[ty + 3, tx + 1] + hidden[ty + 3, tx + 2] + hidden[ty + 3, tx + 3]) > 0.5f;
                    bool col0 = (hidden[ty, tx] + hidden[ty + 1, tx] + hidden[ty + 2, tx] + hidden[ty + 3, tx]) > 0.5f;
                    bool col3 = (hidden[ty, tx + 3] + hidden[ty + 1, tx + 3] + hidden[ty + 2, tx + 3] + hidden[ty + 3, tx + 3]) > 0.5f;
                    bool ge2 = (row0 && row3) || (col0 && col3) || nh > 9.5f;
                    bool ge3 = (row0 && c30 && c33) || (row3 && c00 && c03) || (col0 && c03 && c33) || (col3 && c00 && c30);
                    float minClicks = MathF.Max(corners, 1f);
                    if (ge2) minClicks = MathF.Max(minClicks, 2f);
                    if (ge3) minClicks = MathF.Max(minClicks, 3f);
                    nAll += 1f;
                    if (divinations >= minClicks - 0.5f) { fOk[ty, tx] = 1f; nOk += 1f; }
                    else { fDead[ty, tx] = 1f; nDead += 1f; }
                }
            if (nAll > 0.5f)
            {
                float inv = 1f / nAll;
                for (int ty = 0; ty < 8; ty++)
                    for (int tx = 0; tx < 8; tx++)
                    {
                        probRelicOk[ty, tx] = fOk[ty, tx] * inv;
                        probRelicDead[ty, tx] = fDead[ty, tx] * inv;
                    }
            }
            hasCompRelic = nOk > 0.5f;
            hasDeadRelic = nDead > 0.5f && !hasCompRelic;
        }

        // Per-cell posteriors
        float[,] pCardCell = new float[GH, GW], pPotCell = new float[GH, GW], pRelOkCell = new float[GH, GW], pRelDeadCell = new float[GH, GW], pGoldCell = new float[GH, GW];
        for (int ty = 0; ty < 10; ty++)
            for (int tx = 0; tx < 10; tx++)
            {
                float pc = probCard2x2[ty, tx], pp = probPot2x2[ty, tx];
                for (int oy = 0; oy < 2; oy++)
                    for (int ox = 0; ox < 2; ox++)
                    {
                        pCardCell[ty + oy, tx + ox] += pc;
                        pPotCell[ty + oy, tx + ox] += pp;
                    }
            }
        for (int ty = 0; ty < 9; ty++)
            for (int tx = 0; tx < 11; tx++)
            {
                float pp = probPot3x1[ty, tx];
                if (pp <= 0f) continue;
                for (int oy = 0; oy < 3; oy++) pPotCell[ty + oy, tx] += pp;
            }
        for (int ty = 0; ty < 8; ty++)
            for (int tx = 0; tx < 8; tx++)
            {
                float po = probRelicOk[ty, tx], pd = probRelicDead[ty, tx];
                if (po <= 0f && pd <= 0f) continue;
                for (int oy = 0; oy < 4; oy++)
                    for (int ox = 0; ox < 4; ox++)
                    {
                        pRelOkCell[ty + oy, tx + ox] += po;
                        pRelDeadCell[ty + oy, tx + ox] += pd;
                    }
            }
        for (int ty = 0; ty < 11; ty++)
            for (int tx = 0; tx < 10; tx++)
            {
                float pg = probGold1x2[ty, tx];
                if (pg <= 0f) continue;
                pGoldCell[ty, tx] += pg;
                pGoldCell[ty, tx + 1] += pg;
            }

        float[,] compGoodRev = new float[GH, GW], incompGoodRev = new float[GH, GW], pGoodHi = new float[GH, GW];
        for (int y = 0; y < GH; y++)
            for (int x = 0; x < GW; x++)
            {
                pCardCell[y, x] = Math.Clamp(pCardCell[y, x] * hidden[y, x], 0f, 1f);
                pPotCell[y, x] = Math.Clamp(pPotCell[y, x] * hidden[y, x], 0f, 1f);
                pRelOkCell[y, x] = Math.Clamp(pRelOkCell[y, x] * hidden[y, x], 0f, 1f);
                pRelDeadCell[y, x] = Math.Clamp(pRelDeadCell[y, x] * hidden[y, x], 0f, 1f);
                pGoldCell[y, x] = Math.Clamp(pGoldCell[y, x] * hidden[y, x], 0f, 1f);
                pGoodHi[y, x] = Math.Clamp(pCardCell[y, x] + pPotCell[y, x] + pRelOkCell[y, x], 0f, 2f);
                float cSum = relicDone ? relicRev[y, x] : 0f;
                float iSum = hasCompRelic ? relicRev[y, x] : 0f;
                for (int s = 0; s < K; s++)
                {
                    if (itemRev[s, y, x] < 0.5f) continue;
                    if (cardComp[s] || potComp[s] || goldComp[s]) cSum += 1f;
                    if (cardIncomp[s] || potIncomp[s]) iSum += 1f;
                }
                compGoodRev[y, x] = Math.Clamp(cSum, 0f, 1f);
                incompGoodRev[y, x] = Math.Clamp(iSum, 0f, 1f);
            }

        // Cell features -> H[cellRow]
        float[] cf = new float[8];
        for (int t = 0; t < T; t++)
        {
            if (!tokIsCell[t]) continue;
            int y = tokCellY[t], x = tokCellX[t];
            cf[0] = pCardCell[y, x];
            cf[1] = pPotCell[y, x];
            cf[2] = pRelOkCell[y, x];
            cf[3] = pRelDeadCell[y, x];
            cf[4] = pGoldCell[y, x];
            cf[5] = compGoodRev[y, x];
            cf[6] = incompGoodRev[y, x];
            cf[7] = Math.Clamp(pCardCell[y, x] + pPotCell[y, x] + pRelOkCell[y, x], 0f, 1f) * (1f - pCurseCell[y, x]);
            LinearNoBiasInto(cf, c2.CellInW, tmpD, 8, d);
            AddInPlace(H.AsSpan(t * d, d), tmpD, d);
        }

        // Precompute per-cell/tool action stats (only for hidden cells & clicked actions)
        float divEq1 = (divinations >= 0.5f && divinations <= 1.5f) ? 1f : 0f;
        float maxSafeComp = 0f;
        bool hasSurgSmall = false;

        float[] af = new float[16];
        void ComputeActionFeats(int cy, int cx, bool isBig, Span<float> dst, out float safeCompOut, out float smallSurgAdvOut)
        {
            EvalRectActionAt(hidden, probCurse2x2, 2, 2, cy, cx, 0, out float smallPCurse, out _, out _);
            EvalRectActionAt(hidden, probCurse2x2, 2, 2, cy, cx, 1, out float bigPCurse, out _, out _);
            smallPCurse = Math.Clamp(smallPCurse, 0f, 1f);
            bigPCurse = Math.Clamp(bigPCurse, 0f, 1f);

            EvalRectActionAt(hidden, probCard2x2, 2, 2, cy, cx, 0, out float smCardC, out _, out _);
            EvalRectActionAt(hidden, probPot3x1, 3, 1, cy, cx, 0, out float smP3C, out _, out _);
            EvalRectActionAt(hidden, probPot2x2, 2, 2, cy, cx, 0, out float smP2C, out _, out _);
            EvalRectActionAt(hidden, probRelicOk, 4, 4, cy, cx, 0, out float smRelC, out _, out _);
            float smallSafeComp = Math.Clamp((smCardC + smP3C + smP2C + smRelC) * (1f - smallPCurse), 0f, 3f);
            smallSurgAdvOut = (smallSafeComp > 0.01f && bigPCurse > 0.01f && smallPCurse < 0.01f) ? smallSafeComp : 0f;

            int rad = isBig ? 1 : 0;
            float pCompCurse = isBig ? bigPCurse : smallPCurse;
            EvalRectActionAt(hidden, probCard2x2, 2, 2, cy, cx, rad, out float cardC, out float cardP, out _);
            EvalRectActionAt(hidden, probPot3x1, 3, 1, cy, cx, rad, out float p3C, out float p3P, out _);
            EvalRectActionAt(hidden, probPot2x2, 2, 2, cy, cx, rad, out float p2C, out float p2P, out _);
            EvalRectActionAt(hidden, probRelicOk, 4, 4, cy, cx, rad, out float relC, out float relP, out _);
            EvalRectActionAt(hidden, probRelicDead, 4, 4, cy, cx, rad, out _, out _, out float deadRelHit);
            EvalRectActionAt(hidden, probGold1x2, 1, 2, cy, cx, rad, out float goldC, out _, out _);
            float potC = p3C + p2C;
            float potP = p3P + p2P;

            float expGoodCells = 0f, nHid = 0f;
            for (int dy = -rad; dy <= rad; dy++)
                for (int dx = -rad; dx <= rad; dx++)
                {
                    int ny = cy + dy, nx = cx + dx;
                    if (ny >= 0 && ny < GH && nx >= 0 && nx < GW)
                    {
                        expGoodCells += pGoodHi[ny, nx];
                        nHid += hidden[ny, nx];
                    }
                }
            float defComp = (cardC >= 0.999f || potC >= 0.999f || relC >= 0.999f) ? 1f : 0f;
            float progIncomp = Math.Clamp(cardP + potP + relP, 0f, 2f);
            float safeComp = Math.Clamp((cardC + potC + relC) * (1f - pCompCurse), 0f, 3f);
            float safeProg = Math.Clamp(progIncomp * (1f - pCompCurse), 0f, 2f);
            safeCompOut = safeComp;

            dst[0] = Math.Clamp(cardC, 0f, 3f);
            dst[1] = Math.Clamp(potC, 0f, 3f);
            dst[2] = Math.Clamp(relC, 0f, 2f);
            dst[3] = Math.Clamp(goldC, 0f, 2f);
            dst[4] = defComp;
            dst[5] = progIncomp;
            dst[6] = Math.Clamp(expGoodCells / 4f, 0f, 2f);
            dst[7] = safeComp;
            dst[8] = safeProg;
            dst[9] = isBig ? 0f : smallSurgAdvOut;
            dst[10] = (!isBig && pGoodHi[cy, cx] > 0.01f && bigPCurse > 0.01f && smallPCurse < 0.01f) ? 1f : 0f;
            dst[11] = (isBig && bigPCurse > 0.01f && smallSafeComp > 0.01f && smallPCurse < 0.01f) ? 1f : 0f;
            dst[12] = (deadRelHit > 0.01f && expGoodCells < 0.01f) ? 1f : 0f;
            dst[13] = divEq1 * safeComp;
            dst[14] = (nHid < 8.5f && safeComp > 0.25f) ? 1f : 0f;
            dst[15] = Math.Clamp(potC * hasEmptyPot, 0f, 3f);
        }

        // Global summary over hidden cells
        for (int y = 0; y < GH; y++)
            for (int x = 0; x < GW; x++)
            {
                if (hidden[y, x] < 0.5f) continue;
                ComputeActionFeats(y, x, false, af, out float sc0, out float sa0);
                if (sc0 > maxSafeComp) maxSafeComp = sc0;
                if (sa0 > 0.01f) hasSurgSmall = true;
                ComputeActionFeats(y, x, true, af, out float sc1, out _);
                if (sc1 > maxSafeComp) maxSafeComp = sc1;
            }

        int A = sample.NActions;
        int a0 = T + sample.NKids + sample.NVars;
        cmActDelta ??= new float[A * d];
        for (int a = 0; a < A; a++)
        {
            int r = a0 + a;
            if (raw[r * W + c2.AVerb] != VerbCrystalClick) continue;
            int src = rel[r * 3 + 0];
            if (src < 0 || src >= T || !tokIsCell[src]) continue;
            int aux = raw[r * W + c2.AAux];
            bool isBig = c2.IdBigTool > 0 ? aux == c2.IdBigTool : aux >= 3;
            ComputeActionFeats(tokCellY[src], tokCellX[src], isBig, af, out _, out _);
            LinearNoBiasInto(af, c2.ActInW, tmpD, 16, d);
            AddInPlace(cmActDelta.AsSpan(a * d, d), tmpD, d);
        }

        float nIncompCards = 0f, nIncompPots = 0f, nCompGood = relicDone ? 1f : 0f;
        for (int s = 0; s < K; s++)
        {
            if (cardIncomp[s]) nIncompCards += 1f;
            if (potIncomp[s]) nIncompPots += 1f;
            if (cardComp[s]) nCompGood += 1f;
            if (potComp[s]) nCompGood += 1f;
            if (goldComp[s]) nCompGood += 1f;
        }
        mechGlobalPost ??= new float[d];
        float[] gf =
        {
            Math.Clamp(nIncompCards / 3f, 0f, 2f),
            Math.Clamp(nIncompPots / 3f, 0f, 2f),
            hasCompRelic ? 1f : 0f,
            hasDeadRelic ? 1f : 0f,
            Math.Clamp(maxSafeComp, 0f, 3f),
            hasSurgSmall ? 1f : 0f,
            Math.Clamp(nCompGood / 6f, 0f, 2f),
            divEq1,
        };
        LinearNoBiasInto(gf, c2.GlobalPostW, tmpD, 8, d);
        AddInPlace(mechGlobalPost, tmpD, d);
    }
}
