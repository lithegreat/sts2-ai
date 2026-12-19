using System;
using System.Collections.Generic;
using System.Text.Json;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class MechSharedMeta
{
    public int SSeat, SActs;
    public int RSeat, RZone, RFlags;
    public int CrKind, CrSeat, CrHp, CrBlock, CrAlive, CrHit;
    public int PwPid, PwAmt;
    public int OrbSeat, OrbPos, OrbId, OrbPas, OrbEvo;
    public int CZone, CSeat;
    public int PtZone, PtSeat, PtFlags;
    public bool HasTurn;
    public int NOrbRows;
    public int[] SeatCols = Array.Empty<int>();
    public int[] TurnCols = Array.Empty<int>();
    public float[]? OrbTypeTbl; // [n_orb_rows * 5]
}

internal sealed class RelicMechData
{
    public int NRelicRows, GlobalInDim;
    public bool V2;
    public int ActiveStatusId, IdStoneCalendar, IdBrilliantScarf, IdMetronome, IdJossPaper, IdGalacticDust;
    public int RRid, RCnt, RStatus, RZone, RFlags;

    public required float[] RelicMechTbl;   // [n_relic_rows * 32]
    public required int[] RelicThresh;      // [n_relic_rows]
    public required byte[] RelicCountdown;  // [n_relic_rows]
    public required byte[] IsRepTurn;       // [n_relic_rows]
    public required float[] GMechTable;     // [n_relic_rows * 20]
    public required int[] GScaleIdx;        // [20]

    public required float[] CntEmbW;        // [18 * 16]
    public required float[] RemEmbW;        // [12 * 16]
    public required float[] RelicInW;       // [d * 72]
    public required float[] GlobalInW;      // [d * global_in_dim]
    public required float[] GlobalPostW;    // [d * global_in_dim]
}

internal sealed class ClassMechData
{
    public int NCardRows, NPotionRows, NVarRows;
    public int CrMaxHp, CrModel, OstyModelVal;
    public int VVid, VShown, VFlags, VTgt;
    public int RRid;
    public int ArrSeat, ArrStatus;
    public int CId, CUp, CHFlags, CReplay;
    public int PtId, OptRefT;
    public int IdDoom, IdAccuracy, IdStrength, IdPlating, IdOrichalcum, IdFakeOrichalcum;
    public int IdArrAvail, IdArrAway, IdArrDest, IdKnifeTrap, IdSovBlade;

    public required float[] CardMechTbl;    // [n_card_rows * 24]
    public required float[] PotionMechTbl;  // [n_potion_rows * 12]
    public required float[] VarFlagsTbl;    // [n_var_rows * 10]
    public required float[] VarAggTbl;      // [n_var_rows * 4]
    public required byte[] CFoolShootTbl;   // [n_card_rows]

    public required float[] VarValEmbW;     // [19 * 16]
    public required float[] ArrowEmbW;      // [10 * 8]
    public required float[] MelodyEmbW;     // [8 * 8]
    public required float[] VarInW;         // [d * 28]
    public required float[] CreatureInW;    // [d * 12]
    public required float[] CardInW;        // [d * 32]
    public required float[] PotionInW;      // [d * 16]
    public required float[] GlobalInW;      // [d * 68]
    public required float[] GlobalPostW;    // [d * 68]
}

internal sealed class TacticalMechData
{
    public int NPowerRows, NEventOptRows, NRelicRows, NMpRows;
    public bool HasForecast, DarkOrbFix;
    public int GKind, CrPoison;
    public int FcDmg0, FcHits, FcProb, FcAhead;
    public int MnType, MnState, MnFlags;
    public int RRid, RCnt, PtId;
    public int OptKind, OptFlags, OptPrice, OptKey, EventOptOff;
    public int CId, CKw;
    public int IdFoulPotion, IdShiv, IdIntangible, IdBuffer, IdSlippery, IdHardToKill, IdHardenedShell;

    public required float[] PowerMechTbl;    // [n_power_rows * 20]
    public required float[] EventOptMechTbl; // [n_event_opt_rows * 20]
    public required float[] MpTypeTbl;       // [n_mp_rows * 5]
    public required float[] PwGTable;        // [n_power_rows * 23]
    public required int[] PwGMaskIdx;        // [23]
    public required float[] RelFlagTbl;      // [n_relic_rows * 4]

    public required float[] PwAmtEmbW;       // [23 * 16]
    public required float[] PowerInW;        // [d * 42]
    public required float[] MapDpInW;        // [d * 16]
    public required float[] OptionInW;       // [d * 28]
    public float[]? ForecastFixInW;          // [d * 8]
    public required float[] GlobalInW;       // [d * 48]
    public required float[] GlobalPostW;     // [d * 48]
}

internal sealed class FoolMechData
{
    public int NCardRows, GInCombat;
    public int CZone, CSeat, CCnt, CId, CHFlags;
    public int ArrSeat, ArrStatus;
    public int IdArrAvail, IdJoy;
    public int IdAim, IdStretch, IdQuietus, IdHoning, IdSerrated, IdExplosiveArr;
    public int IdKiVerse, IdLullaby, IdSongPath, IdImpaled, IdYah, IdDislikeYou, IdExtraTurn;
    public int[] DeckColsIdx = Array.Empty<int>();

    public required float[] FoolCardTbl;     // [n_card_rows * 23]
    public required float[] CardInW;         // [d * 27]
    public required float[] CreatureInW;     // [d * 6]
    public required float[] GlobalInW;       // [d * 32]
    public required float[] GlobalPostW;     // [d * 32]
}

internal sealed class StructuredObsData
{
    public bool HasForecast;
    public int CharOff, CharRows, CardOff, CardRows, RelicOff, RelicRows, EnchOff, EnchRows;
    public int CardStOff, CardStRows, CardLevels, RelicStOff, RelicStRows, ItOff, ItRows;
    public int SrRole, SrVid, SrUp, SrEnch, SrCnt;
    public int FcItype, FcHits, FcCcnt, FcDmg0, FcDmg1, FcDmg2, FcDmg3, FcFlags;
    public int FcAhead, FcCand, FcNcand, FcCls, FcProb, FcMord, FcSord;

    public int DAoe, DFc, DSr;
    public required float[] AoeToTgtInW, AoeToTgtInB, AoeToTgtOutW;
    public required float[] AoeToSrcInW, AoeToSrcInB, AoeToSrcOutW;
    public float[]? FcIntentInW, FcIntentInB, FcMoveOrdEmbW, FcShownOrdEmbW;
    public float[]? FcCandInW, FcCandInB, FcCandOutW;
    public required float[] SrRoleEmbW, SrCardTypeEmbW;
    public required float[] SrInW, SrInB, SrOwnerOutW, SrGlobalOutW;
}

internal sealed class PublicInputsV2Data
{
    public int CardOff, CardRows, CardStOff, CardStRows, CardLevels;
    public int EnchOff, EnchRows, RelicOff, RelicRows, EncOff, EncRows;
    public int RId, RFlags, DecActSeat, SeatId, SeatGold, CreHp, CreBlock, CCnt, CZone;
    public int PrRemUsed, PrRemPrice, PrNormVis, PrEliteVis, PrWeakLen, PrLastNorm, PrLastElite;
    public int PrPMon, PrPEl, PrPTr, PrPSh, PrPEv;
    public int PcmRole, PcmCid, PcmUp, PcmEnch, PcmEamt, PcmEcost, PcmBdmg, PcmBblk, PcmRep, PcmFlags, PcmCnt;
    public int PfEnd, PfNext, PfStuck, PfFlags;
    public int PceRet, PceMsType, PceMsRider, PceVCnt, PceFlags;
    public int PmnoMon, PmnoEl, PmnoTr, PmnoSh, PmnoEv, PmnoFl;
    public int PpmPKind, PpmIKind, PpmVCat, PpmVid, PpmPrice, PpmAmt, PpmFl, PpmSlot;
    public int[] PpmCatOff = Array.Empty<int>();
    public int[] PpmCatLim = Array.Empty<int>();

    public int DRel, DPrun, DPcm, DPfoe, DPcrex, DPmno, DPpm;
    public required float[] RelicArmedInW, RelicArmedInB, RelicArmedOutW;
    public required float[] PrunInW, PrunInB, PrunOutW;
    public required float[] PcmRoleEmbW, PcmInW, PcmInB, PcmOwnerOutW, PcmGlobalOutW;
    public required float[] PfoeStuckEmbW, PfoeInW, PfoeInB, PfoeOutW;
    public required float[] MsTypeEmbW, MsRiderEmbW, MsComboEmbW, PcrexInW, PcrexInB, PcrexOutW;
    public required float[] PmnoInW, PmnoInB, PmnoOutW;
    public required float[] PpmPKindEmbW, PpmIKindEmbW, PpmVCatEmbW, PpmInW, PpmInB, PpmOutW;
}

internal static class SpireNetMechParser
{
    private static int Int(JsonElement e, string k) => e.GetProperty(k).GetInt32();
    private static bool Bool(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.GetBoolean();
    private static int[] Ints(JsonElement e, string k)
    {
        var arr = e.GetProperty(k);
        var res = new int[arr.GetArrayLength()];
        int i = 0;
        foreach (var x in arr.EnumerateArray()) res[i++] = x.GetInt32();
        return res;
    }

    public static MechSharedMeta? ParseShared(JsonElement mech, Dictionary<string, float[]> decF32)
    {
        if (!mech.TryGetProperty("shared", out var s)) return null;
        decF32.TryGetValue("mech.orb_type_tbl", out float[]? orbTbl);
        return new MechSharedMeta
        {
            SSeat = Int(s, "s_seat"), SActs = Int(s, "s_acts"),
            RSeat = Int(s, "r_seat"), RZone = Int(s, "r_zone"), RFlags = Int(s, "r_flags"),
            CrKind = Int(s, "cr_kind"), CrSeat = Int(s, "cr_seat"), CrHp = Int(s, "cr_hp"),
            CrBlock = Int(s, "cr_block"), CrAlive = Int(s, "cr_alive"), CrHit = Int(s, "cr_hit"),
            PwPid = Int(s, "pw_pid"), PwAmt = Int(s, "pw_amt"),
            OrbSeat = Int(s, "orb_seat"), OrbPos = Int(s, "orb_pos"), OrbId = Int(s, "orb_id"),
            OrbPas = Int(s, "orb_pas"), OrbEvo = Int(s, "orb_evo"),
            CZone = Int(s, "c_zone"), CSeat = Int(s, "c_seat"),
            PtZone = Int(s, "pt_zone"), PtSeat = Int(s, "pt_seat"), PtFlags = Int(s, "pt_flags"),
            HasTurn = Bool(s, "has_turn"), NOrbRows = Int(s, "n_orb_rows"),
            SeatCols = Ints(s, "seat_cols"), TurnCols = Ints(s, "turn_cols"),
            OrbTypeTbl = orbTbl,
        };
    }

    public static RelicMechData? ParseRelicMech(
        JsonElement mech, Dictionary<string, float[]> decF32, Dictionary<string, int[]> decI32,
        Dictionary<string, byte[]> decU8, Dictionary<string, (float[] Data, int[] Shape)> w)
    {
        if (!mech.TryGetProperty("relic_mech", out var r)) return null;
        return new RelicMechData
        {
            NRelicRows = Int(r, "n_relic_rows"), V2 = Bool(r, "v2"), GlobalInDim = Int(r, "global_in_dim"),
            ActiveStatusId = Int(r, "active_status_id"), IdStoneCalendar = Int(r, "id_stone_calendar"),
            IdBrilliantScarf = Int(r, "id_brilliant_scarf"), IdMetronome = Int(r, "id_metronome"),
            IdJossPaper = Int(r, "id_joss_paper"), IdGalacticDust = Int(r, "id_galactic_dust"),
            RRid = Int(r, "r_rid"), RCnt = Int(r, "r_cnt"), RStatus = Int(r, "r_status"),
            RZone = Int(r, "r_zone"), RFlags = Int(r, "r_flags"),
            RelicMechTbl = decF32["rm.relic_mech"], RelicThresh = decI32["rm.relic_thresh"],
            RelicCountdown = decU8["rm.relic_countdown"], IsRepTurn = decU8["rm.is_rep_turn"],
            GMechTable = decF32["rm.g_mech_table"], GScaleIdx = decI32["rm.g_scale_idx"],
            CntEmbW = w["relic_mech.cnt_emb.weight"].Data, RemEmbW = w["relic_mech.rem_emb.weight"].Data,
            RelicInW = w["relic_mech.relic_in.weight"].Data, GlobalInW = w["relic_mech.global_in.weight"].Data,
            GlobalPostW = w["relic_mech.global_post.weight"].Data,
        };
    }

    public static ClassMechData? ParseClassMech(
        JsonElement mech, Dictionary<string, float[]> decF32, Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> w)
    {
        if (!mech.TryGetProperty("class_mech", out var c)) return null;
        return new ClassMechData
        {
            NCardRows = Int(c, "n_card_rows"), NPotionRows = Int(c, "n_potion_rows"), NVarRows = Int(c, "n_var_rows"),
            CrMaxHp = Int(c, "cr_maxhp"), CrModel = Int(c, "cr_model"), OstyModelVal = Int(c, "osty_model_val"),
            VVid = Int(c, "v_vid"), VShown = Int(c, "v_shown"), VFlags = Int(c, "v_flags"), VTgt = Int(c, "v_tgt"),
            RRid = Int(c, "r_rid"), ArrSeat = Int(c, "arr_seat"), ArrStatus = Int(c, "arr_status"),
            CId = Int(c, "c_id"), CUp = Int(c, "c_up"), CHFlags = Int(c, "c_hflags"), CReplay = Int(c, "c_replay"),
            PtId = Int(c, "pt_id"), OptRefT = Int(c, "opt_reft"),
            IdDoom = Int(c, "id_doom"), IdAccuracy = Int(c, "id_accuracy"), IdStrength = Int(c, "id_strength"),
            IdPlating = Int(c, "id_plating"), IdOrichalcum = Int(c, "id_orichalcum"), IdFakeOrichalcum = Int(c, "id_fake_orichalcum"),
            IdArrAvail = Int(c, "id_arr_avail"), IdArrAway = Int(c, "id_arr_away"), IdArrDest = Int(c, "id_arr_dest"),
            IdKnifeTrap = Int(c, "id_knife_trap"), IdSovBlade = Int(c, "id_sov_blade"),
            CardMechTbl = decF32["cm.card_mech"], PotionMechTbl = decF32["cm.potion_mech"],
            VarFlagsTbl = decF32["cm.var_flags"], VarAggTbl = decF32["cm.var_agg_tbl"],
            CFoolShootTbl = decU8["cm.c_fool_shoot_tbl"],
            VarValEmbW = w["class_mech.var_val_emb.weight"].Data, ArrowEmbW = w["class_mech.arrow_emb.weight"].Data,
            MelodyEmbW = w["class_mech.melody_emb.weight"].Data, VarInW = w["class_mech.var_in.weight"].Data,
            CreatureInW = w["class_mech.creature_in.weight"].Data, CardInW = w["class_mech.card_in.weight"].Data,
            PotionInW = w["class_mech.potion_in.weight"].Data, GlobalInW = w["class_mech.global_in.weight"].Data,
            GlobalPostW = w["class_mech.global_post.weight"].Data,
        };
    }

    public static TacticalMechData? ParseTacticalMech(
        JsonElement mech, Dictionary<string, float[]> decF32, Dictionary<string, int[]> decI32,
        Dictionary<string, (float[] Data, int[] Shape)> w)
    {
        if (!mech.TryGetProperty("tactical_mech", out var t)) return null;
        w.TryGetValue("tactical_mech.forecast_fix_in.weight", out var fcFix);
        return new TacticalMechData
        {
            NPowerRows = Int(t, "n_power_rows"), NEventOptRows = Int(t, "n_event_opt_rows"),
            NRelicRows = Int(t, "n_relic_rows"), NMpRows = Int(t, "n_mp_rows"),
            HasForecast = Bool(t, "has_forecast"), DarkOrbFix = Bool(t, "dark_orb_fix"),
            GKind = Int(t, "g_kind"), CrPoison = Int(t, "cr_poison"),
            FcDmg0 = Int(t, "fc_dmg0"), FcHits = Int(t, "fc_hits"), FcProb = Int(t, "fc_prob"), FcAhead = Int(t, "fc_ahead"),
            MnType = Int(t, "mn_type"), MnState = Int(t, "mn_state"), MnFlags = Int(t, "mn_flags"),
            RRid = Int(t, "r_rid"), RCnt = Int(t, "r_cnt"), PtId = Int(t, "pt_id"),
            OptKind = Int(t, "opt_kind"), OptFlags = Int(t, "opt_flags"), OptPrice = Int(t, "opt_price"),
            OptKey = Int(t, "opt_key"), EventOptOff = Int(t, "event_opt_off"),
            CId = Int(t, "c_id"), CKw = Int(t, "c_kw"),
            IdFoulPotion = Int(t, "id_foul_potion"), IdShiv = Int(t, "id_shiv"),
            IdIntangible = Int(t, "id_intangible"), IdBuffer = Int(t, "id_buffer"),
            IdSlippery = Int(t, "id_slippery"), IdHardToKill = Int(t, "id_hard_to_kill"),
            IdHardenedShell = Int(t, "id_hardened_shell"),
            PowerMechTbl = decF32["tm.power_mech"], EventOptMechTbl = decF32["tm.event_opt_mech"],
            MpTypeTbl = decF32["tm.mp_type_tbl"], PwGTable = decF32["tm.pw_g_table"],
            PwGMaskIdx = decI32["tm.pw_g_mask_idx"], RelFlagTbl = decF32["tm.rel_flag_tbl"],
            PwAmtEmbW = w["tactical_mech.pw_amt_emb.weight"].Data, PowerInW = w["tactical_mech.power_in.weight"].Data,
            MapDpInW = w["tactical_mech.map_dp_in.weight"].Data, OptionInW = w["tactical_mech.option_in.weight"].Data,
            ForecastFixInW = fcFix.Data, GlobalInW = w["tactical_mech.global_in.weight"].Data,
            GlobalPostW = w["tactical_mech.global_post.weight"].Data,
        };
    }

    public static FoolMechData? ParseFoolMech(
        JsonElement mech, Dictionary<string, float[]> decF32, Dictionary<string, (float[] Data, int[] Shape)> w)
    {
        if (!mech.TryGetProperty("fool_mech", out var f)) return null;
        return new FoolMechData
        {
            NCardRows = Int(f, "n_card_rows"), GInCombat = Int(f, "g_in_combat"),
            CZone = Int(f, "c_zone"), CSeat = Int(f, "c_seat"), CCnt = Int(f, "c_cnt"),
            CId = Int(f, "c_id"), CHFlags = Int(f, "c_hflags"),
            ArrSeat = Int(f, "arr_seat"), ArrStatus = Int(f, "arr_status"),
            IdArrAvail = Int(f, "id_arr_avail"), IdJoy = Int(f, "id_joy"),
            IdAim = Int(f, "id_aim"), IdStretch = Int(f, "id_stretch"), IdQuietus = Int(f, "id_quietus"),
            IdHoning = Int(f, "id_honing"), IdSerrated = Int(f, "id_serrated"),
            IdExplosiveArr = Int(f, "id_explosive_arr"), IdKiVerse = Int(f, "id_ki_verse"),
            IdLullaby = Int(f, "id_lullaby"), IdSongPath = Int(f, "id_song_path"),
            IdImpaled = Int(f, "id_impaled"), IdYah = Int(f, "id_yah"),
            IdDislikeYou = Int(f, "id_dislike_you"), IdExtraTurn = Int(f, "id_extra_turn"),
            DeckColsIdx = Ints(f, "deck_cols_idx"),
            FoolCardTbl = decF32["fm.fool_card_table"],
            CardInW = w["fool_mech.card_in.weight"].Data, CreatureInW = w["fool_mech.creature_in.weight"].Data,
            GlobalInW = w["fool_mech.global_in.weight"].Data, GlobalPostW = w["fool_mech.global_post.weight"].Data,
        };
    }

    public static StructuredObsData? ParseStructuredObs(JsonElement mech, Dictionary<string, (float[] Data, int[] Shape)> w)
    {
        if (!mech.TryGetProperty("structured_obs", out var s)) return null;
        bool hasFc = Bool(s, "has_forecast");
        var data = new StructuredObsData
        {
            HasForecast = hasFc,
            CharOff = Int(s, "char_off"), CharRows = Int(s, "char_rows"),
            CardOff = Int(s, "card_off"), CardRows = Int(s, "card_rows"),
            RelicOff = Int(s, "relic_off"), RelicRows = Int(s, "relic_rows"),
            EnchOff = Int(s, "ench_off"), EnchRows = Int(s, "ench_rows"),
            CardStOff = Int(s, "card_st_off"), CardStRows = Int(s, "card_st_rows"), CardLevels = Int(s, "card_levels"),
            RelicStOff = Int(s, "relic_st_off"), RelicStRows = Int(s, "relic_st_rows"),
            ItOff = Int(s, "it_off"), ItRows = Int(s, "it_rows"),
            SrRole = Int(s, "sr_role"), SrVid = Int(s, "sr_vid"), SrUp = Int(s, "sr_up"),
            SrEnch = Int(s, "sr_ench"), SrCnt = Int(s, "sr_cnt"),
            DAoe = w["structured_obs.aoe_to_tgt_in.weight"].Shape[0],
            DSr = w["structured_obs.sr_in.weight"].Shape[0],
            AoeToTgtInW = w["structured_obs.aoe_to_tgt_in.weight"].Data,
            AoeToTgtInB = w["structured_obs.aoe_to_tgt_in.bias"].Data,
            AoeToTgtOutW = w["structured_obs.aoe_to_tgt_out.weight"].Data,
            AoeToSrcInW = w["structured_obs.aoe_to_src_in.weight"].Data,
            AoeToSrcInB = w["structured_obs.aoe_to_src_in.bias"].Data,
            AoeToSrcOutW = w["structured_obs.aoe_to_src_out.weight"].Data,
            SrRoleEmbW = w["structured_obs.sr_role_emb.weight"].Data,
            SrCardTypeEmbW = w["structured_obs.sr_card_type_emb.weight"].Data,
            SrInW = w["structured_obs.sr_in.weight"].Data,
            SrInB = w["structured_obs.sr_in.bias"].Data,
            SrOwnerOutW = w["structured_obs.sr_owner_out.weight"].Data,
            SrGlobalOutW = w["structured_obs.sr_global_out.weight"].Data,
        };
        if (hasFc)
        {
            data.FcItype = Int(s, "fc_itype"); data.FcHits = Int(s, "fc_hits"); data.FcCcnt = Int(s, "fc_ccnt");
            data.FcDmg0 = Int(s, "fc_dmg0"); data.FcDmg1 = Int(s, "fc_dmg1"); data.FcDmg2 = Int(s, "fc_dmg2"); data.FcDmg3 = Int(s, "fc_dmg3");
            data.FcFlags = Int(s, "fc_flags"); data.FcAhead = Int(s, "fc_ahead"); data.FcCand = Int(s, "fc_cand");
            data.FcNcand = Int(s, "fc_ncand"); data.FcCls = Int(s, "fc_cls"); data.FcProb = Int(s, "fc_prob");
            data.FcMord = Int(s, "fc_mord"); data.FcSord = Int(s, "fc_sord");
            data.DFc = w["structured_obs.fc_intent_in.weight"].Shape[0];
            data.FcIntentInW = w["structured_obs.fc_intent_in.weight"].Data;
            data.FcIntentInB = w["structured_obs.fc_intent_in.bias"].Data;
            data.FcMoveOrdEmbW = w["structured_obs.fc_move_ord_emb.weight"].Data;
            data.FcShownOrdEmbW = w["structured_obs.fc_shown_ord_emb.weight"].Data;
            data.FcCandInW = w["structured_obs.fc_cand_in.weight"].Data;
            data.FcCandInB = w["structured_obs.fc_cand_in.bias"].Data;
            data.FcCandOutW = w["structured_obs.fc_cand_out.weight"].Data;
        }
        return data;
    }

    public static PublicInputsV2Data? ParsePublicInputsV2(JsonElement mech, Dictionary<string, (float[] Data, int[] Shape)> w)
    {
        if (!mech.TryGetProperty("public_inputs_v2", out var p)) return null;
        return new PublicInputsV2Data
        {
            CardOff = Int(p, "card_off"), CardRows = Int(p, "card_rows"),
            CardStOff = Int(p, "card_st_off"), CardStRows = Int(p, "card_st_rows"), CardLevels = Int(p, "card_levels"),
            EnchOff = Int(p, "ench_off"), EnchRows = Int(p, "ench_rows"),
            RelicOff = Int(p, "relic_off"), RelicRows = Int(p, "relic_rows"),
            EncOff = Int(p, "enc_off"), EncRows = Int(p, "enc_rows"),
            RId = Int(p, "r_id"), RFlags = Int(p, "r_flags"),
            DecActSeat = Int(p, "dec_act_seat"), SeatId = Int(p, "seat_id"), SeatGold = Int(p, "seat_gold"),
            CreHp = Int(p, "cre_hp"), CreBlock = Int(p, "cre_block"), CCnt = Int(p, "c_cnt"), CZone = Int(p, "c_zone"),
            PrRemUsed = Int(p, "pr_rem_used"), PrRemPrice = Int(p, "pr_rem_price"),
            PrNormVis = Int(p, "pr_norm_vis"), PrEliteVis = Int(p, "pr_elite_vis"),
            PrWeakLen = Int(p, "pr_weak_len"), PrLastNorm = Int(p, "pr_last_norm"), PrLastElite = Int(p, "pr_last_elite"),
            PrPMon = Int(p, "pr_p_mon"), PrPEl = Int(p, "pr_p_el"), PrPTr = Int(p, "pr_p_tr"),
            PrPSh = Int(p, "pr_p_sh"), PrPEv = Int(p, "pr_p_ev"),
            PcmRole = Int(p, "pcm_role"), PcmCid = Int(p, "pcm_cid"), PcmUp = Int(p, "pcm_up"),
            PcmEnch = Int(p, "pcm_ench"), PcmEamt = Int(p, "pcm_eamt"), PcmEcost = Int(p, "pcm_ecost"),
            PcmBdmg = Int(p, "pcm_bdmg"), PcmBblk = Int(p, "pcm_bblk"), PcmRep = Int(p, "pcm_rep"),
            PcmFlags = Int(p, "pcm_flags"), PcmCnt = Int(p, "pcm_cnt"),
            PfEnd = Int(p, "pf_end"), PfNext = Int(p, "pf_next"), PfStuck = Int(p, "pf_stuck"), PfFlags = Int(p, "pf_flags"),
            PceRet = Int(p, "pce_ret"), PceMsType = Int(p, "pce_mstype"), PceMsRider = Int(p, "pce_msrider"),
            PceVCnt = Int(p, "pce_vcnt"), PceFlags = Int(p, "pce_flags"),
            PmnoMon = Int(p, "pmno_mon"), PmnoEl = Int(p, "pmno_el"), PmnoTr = Int(p, "pmno_tr"),
            PmnoSh = Int(p, "pmno_sh"), PmnoEv = Int(p, "pmno_ev"), PmnoFl = Int(p, "pmno_fl"),
            PpmPKind = Int(p, "ppm_pkind"), PpmIKind = Int(p, "ppm_ikind"), PpmVCat = Int(p, "ppm_vcat"),
            PpmVid = Int(p, "ppm_vid"), PpmPrice = Int(p, "ppm_price"), PpmAmt = Int(p, "ppm_amt"),
            PpmFl = Int(p, "ppm_fl"), PpmSlot = Int(p, "ppm_slot"),
            PpmCatOff = Ints(p, "ppm_cat_off"), PpmCatLim = Ints(p, "ppm_cat_lim"),
            DRel = w["public_inputs_v2.relic_armed_in.weight"].Shape[0],
            DPrun = w["public_inputs_v2.prun_in.weight"].Shape[0],
            DPcm = w["public_inputs_v2.pcm_in.weight"].Shape[0],
            DPfoe = w["public_inputs_v2.pfoe_in.weight"].Shape[0],
            DPcrex = w["public_inputs_v2.pcrex_in.weight"].Shape[0],
            DPmno = w["public_inputs_v2.pmno_in.weight"].Shape[0],
            DPpm = w["public_inputs_v2.ppm_in.weight"].Shape[0],
            RelicArmedInW = w["public_inputs_v2.relic_armed_in.weight"].Data,
            RelicArmedInB = w["public_inputs_v2.relic_armed_in.bias"].Data,
            RelicArmedOutW = w["public_inputs_v2.relic_armed_out.weight"].Data,
            PrunInW = w["public_inputs_v2.prun_in.weight"].Data,
            PrunInB = w["public_inputs_v2.prun_in.bias"].Data,
            PrunOutW = w["public_inputs_v2.prun_out.weight"].Data,
            PcmRoleEmbW = w["public_inputs_v2.pcm_role_emb.weight"].Data,
            PcmInW = w["public_inputs_v2.pcm_in.weight"].Data,
            PcmInB = w["public_inputs_v2.pcm_in.bias"].Data,
            PcmOwnerOutW = w["public_inputs_v2.pcm_owner_out.weight"].Data,
            PcmGlobalOutW = w["public_inputs_v2.pcm_global_out.weight"].Data,
            PfoeStuckEmbW = w["public_inputs_v2.pfoe_stuck_emb.weight"].Data,
            PfoeInW = w["public_inputs_v2.pfoe_in.weight"].Data,
            PfoeInB = w["public_inputs_v2.pfoe_in.bias"].Data,
            PfoeOutW = w["public_inputs_v2.pfoe_out.weight"].Data,
            MsTypeEmbW = w["public_inputs_v2.ms_type_emb.weight"].Data,
            MsRiderEmbW = w["public_inputs_v2.ms_rider_emb.weight"].Data,
            MsComboEmbW = w["public_inputs_v2.ms_combo_emb.weight"].Data,
            PcrexInW = w["public_inputs_v2.pcrex_in.weight"].Data,
            PcrexInB = w["public_inputs_v2.pcrex_in.bias"].Data,
            PcrexOutW = w["public_inputs_v2.pcrex_out.weight"].Data,
            PmnoInW = w["public_inputs_v2.pmno_in.weight"].Data,
            PmnoInB = w["public_inputs_v2.pmno_in.bias"].Data,
            PmnoOutW = w["public_inputs_v2.pmno_out.weight"].Data,
            PpmPKindEmbW = w["public_inputs_v2.ppm_pkind_emb.weight"].Data,
            PpmIKindEmbW = w["public_inputs_v2.ppm_ikind_emb.weight"].Data,
            PpmVCatEmbW = w["public_inputs_v2.ppm_vcat_emb.weight"].Data,
            PpmInW = w["public_inputs_v2.ppm_in.weight"].Data,
            PpmInB = w["public_inputs_v2.ppm_in.bias"].Data,
            PpmOutW = w["public_inputs_v2.ppm_out.weight"].Data,
        };
    }
}
