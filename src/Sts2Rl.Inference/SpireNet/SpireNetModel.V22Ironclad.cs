using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class IroncladControlV1Data
{
    public int NCardRows, NPromptRows, NPowerRows, NVarRows, NPotRows;
    public int IdPwWithering, IdPwEnrage, IdMQueen, IdMAmalgam, IdRoomBoss, IdRoomElite;
    public int CrEnemyOff;
    public int GKind, GInCombat, GRound, GAct, GRoom, DecActSeat, DecPrompt;
    public int SSeat, SHp, SMaxHp, SBlk, SEnergy, SExhaust, SDraw, SCardsTurn;
    public int CZone, CSeat, CId, CUpg, CEcost, CKw, CHflags;
    public int CrKind, CrSeat, CrModel, CrHp, CrBlk, CrAlive, CrHit;
    public int PwPid, PwAmt, PotSeat, PotZone, PotId, PotFlags, VVid, VShown;
    public bool HasTurn, HasPotCalc;
    public int THpNow, THpMin, TFlags, PcFlo;
    public int HandHid, ChoiceHid, PotHid;

    public required int[] CBits;       // [NCardRows]
    public required float[] CVals;     // [NCardRows * 6]
    public required int[] PBits;       // [NPromptRows]
    public required float[] PwPVec;    // [NPowerRows * 12]
    public required byte[] PwPUnit;    // [NPowerRows]
    public required float[] PwEVec;    // [NPowerRows * 2]
    public required float[] VVec;      // [NVarRows * 6]
    public required float[] PotVals;   // [NPotRows * 8]

    public required float[] HandInW, HandInB, HandOutW;
    public required float[] ChoiceInW, ChoiceInB, ChoiceOutW;
    public required float[] PotInW, PotInB, PotOutW;
}

internal sealed class IroncladControlV2Data
{
    public int NCardRows, NPromptRows, NPowerRows, NVarRows, NPotRows;
    public int IdAffBound, IdPwDex, IdPwWithering, IdMQueen, IdMAmalgam, IdMTestSubject, IdMKnowledgeDemon;
    public int IdRoomBoss, IdRoomElite, IdRestHeal, IdRestSmith, IdPrParadox, IdPrChoose;
    public int CrEnemyOff, RestOptOff;
    public int GKind, GKindSub, GInCombat, GRound, GAct, GRoom, GTotalFloor, GMapRows, GCurRow;
    public int DecActSeat, DecPrompt;
    public int SSeat, SHp, SMaxHp, SBlk, SDraw, SDiscard, SCardsTurn;
    public int CZone, CSeat, CId, CEcost, CAff, CHflags;
    public int CrKind, CrSeat, CrModel, CrHp, CrBlk, CrAlive, CrHit;
    public int PwPid, PwAmt, IntHits, IntDmg0, IntDmg1, IntDmg2, IntDmg3;
    public int PotSeat, PotZone, PotId, PotFlags, OptKind, OptKey, VVid, VShown, VBase, VEnch;
    public bool HasTurn, HasFoe, HasFoeCalc6, HasPotCalc;
    public int TInc, THpNow, THpMin, TFlags, FInc, FFlags, Fc6Flo, Fc6Fhi, PcFlo, PcFhi;
    public int HandHid, CreHid, PotHid, OptHid;

    public required int[] CBits;       // [NCardRows]
    public required float[] CVals;     // [NCardRows * 4]
    public required float[] PwPVec;    // [NPowerRows * 6]
    public required byte[] PwPUnit;    // [NPowerRows]
    public required float[] PwEVec;    // [NPowerRows * 7]
    public required byte[] PwEUnit;    // [NPowerRows]
    public required float[] VVec;      // [NVarRows * 7]
    public required float[] PotVals;   // [NPotRows * 8]

    public required float[] HandInW, HandInB, HandOutW;
    public required float[] CreInW, CreInB, CreOutW;
    public required float[] PotInW, PotInB, PotOutW;
    public required float[] OptInW, OptInB, OptOutW;
}

public sealed partial class SpireNetModel
{
    private const int IC1_KW_EXHAUST = 1 << 0;
    private const int IC1_KW_UNPLAYABLE = 1 << 3;

    private const int IC1_CB_ATK = 1 << 0;
    private const int IC1_CB_SKILL = 1 << 1;
    private const int IC1_CB_SC = 1 << 2;
    private const int IC1_CB_BASIC_SD = 1 << 3;
    private const int IC1_CB_RARE_PW = 1 << 4;
    private const int IC1_CB_SELF_HP = 1 << 5;
    private const int IC1_CB_EOT_DMG = 1 << 6;
    private const int IC1_CB_SECOND_WIND = 1 << 7;
    private const int IC1_CB_MASS_EXH = 1 << 8;
    private const int IC1_CB_ONE_EXH = 1 << 9;
    private const int IC1_CB_THRASH = 1 << 10;
    private const int IC1_CB_PURITY = 1 << 11;
    private const int IC1_CB_HAVOC = 1 << 12;
    private const int IC1_CB_FORGOTTEN_RITUAL = 1 << 13;
    private const int IC1_CB_EVIL_EYE = 1 << 14;
    private const int IC1_CB_PACTS_END = 1 << 15;
    private const int IC1_CB_HOWL = 1 << 16;
    private const int IC1_CB_DRUM = 1 << 17;
    private const int IC1_CB_RUP_INF = 1 << 18;
    private const int IC1_CB_SPITE = 1 << 19;
    private const int IC1_CB_TEAR = 1 << 20;
    private const int IC1_CB_BODY_SLAM = 1 << 21;
    private const int IC1_CB_ENTRENCH = 1 << 22;
    private const int IC1_CB_BARRICADE = 1 << 23;
    private const int IC1_CB_RAGE = 1 << 24;
    private const int IC1_CB_FEED = 1 << 25;
    private const int IC1_CB_NOT_YET = 1 << 26;
    private const int IC1_CB_WITHER = 1 << 27;

    private const int IC1_PB_EXHAUST = 1 << 0;
    private const int IC1_PB_DISCARD = 1 << 1;
    private const int IC1_PB_POSITIVE = 1 << 2;

    private const int IC2_CB_ATK = 1 << 0;
    private const int IC2_CB_SKILL = 1 << 1;
    private const int IC2_CB_POWER = 1 << 2;
    private const int IC2_CB_BASIC_SD = 1 << 4;
    private const int IC2_CB_GAINS_BLK = 1 << 5;
    private const int IC2_CB_HIGH_VAL = 1 << 6;
    private const int IC2_CB_REGRET = 1 << 7;
    private const int IC2_CB_STACK = 1 << 8;
    private const int IC2_CB_WITHER = 1 << 9;
    private const int IC2_CB_EXH_HAND = 1 << 10;
    private const int IC2_CB_SECOND_WIND = 1 << 11;
    private const int IC2_CB_FIEND_FIRE = 1 << 12;
    private const int IC2_CB_EVIL_EYE = 1 << 13;
    private const int IC2_CB_ENTRENCH = 1 << 14;
    private const int IC2_CB_TORIC = 1 << 15;
    private const int IC2_CB_SURV_BLK = 1 << 16;
    private const int IC2_CB_IMPERV_UNMOV = 1 << 17;
    private const int IC2_CB_DISINT_CARD = 1 << 18;
    private const int IC2_CB_KD_ALT_CURSE = 1 << 19;
    private const int IC2_CB_AOE_ATK = 1 << 20;
    private const int IC2_CB_MULTI_HIT_ATK = 1 << 21;

    private static IroncladControlV1Data LoadIroncladControlV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, int[]> decI32,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.GetProperty(k).GetBoolean();
        float[] T(string k) => tensors[k].Data;

        return new IroncladControlV1Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            NPromptRows = Gi(j, "n_prompt_rows"),
            NPowerRows = Gi(j, "n_power_rows"),
            NVarRows = Gi(j, "n_var_rows"),
            NPotRows = Gi(j, "n_pot_rows"),
            IdPwWithering = Gi(j, "id_pw_withering"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdMQueen = Gi(j, "id_m_queen"),
            IdMAmalgam = Gi(j, "id_m_amalgam"),
            IdRoomBoss = Gi(j, "id_room_boss"),
            IdRoomElite = Gi(j, "id_room_elite"),
            CrEnemyOff = Gi(j, "cr_enemy_off"),
            GKind = Gi(j, "g_kind"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            GAct = Gi(j, "g_act"),
            GRoom = Gi(j, "g_room"),
            DecActSeat = Gi(j, "dec_act_seat"),
            DecPrompt = Gi(j, "dec_prompt"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SMaxHp = Gi(j, "s_max_hp"),
            SBlk = Gi(j, "s_blk"),
            SEnergy = Gi(j, "s_energy"),
            SExhaust = Gi(j, "s_exhaust"),
            SDraw = Gi(j, "s_draw"),
            SCardsTurn = Gi(j, "s_cards_turn"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CKw = Gi(j, "c_kw"),
            CHflags = Gi(j, "c_hflags"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrBlk = Gi(j, "cr_blk"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            PotSeat = Gi(j, "pot_seat"),
            PotZone = Gi(j, "pot_zone"),
            PotId = Gi(j, "pot_id"),
            PotFlags = Gi(j, "pot_flags"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            HasTurn = Gb(j, "has_turn"),
            HasPotCalc = Gb(j, "has_pot_calc"),
            THpNow = Gi(j, "t_hp_now"),
            THpMin = Gi(j, "t_hp_min"),
            TFlags = Gi(j, "t_flags"),
            PcFlo = Gi(j, "pc_flo"),
            HandHid = tensors["ironclad_control_v1.hand_in.weight"].Shape[0],
            ChoiceHid = tensors["ironclad_control_v1.choice_in.weight"].Shape[0],
            PotHid = tensors["ironclad_control_v1.pot_in.weight"].Shape[0],
            CBits = decI32["ic1.c_bits"],
            CVals = decF32["ic1.c_vals"],
            PBits = decI32["ic1.p_bits"],
            PwPVec = decF32["ic1.pw_p_vec"],
            PwPUnit = decU8["ic1.pw_p_unit"],
            PwEVec = decF32["ic1.pw_e_vec"],
            VVec = decF32["ic1.v_vec"],
            PotVals = decF32["ic1.pot_vals"],
            HandInW = T("ironclad_control_v1.hand_in.weight"),
            HandInB = T("ironclad_control_v1.hand_in.bias"),
            HandOutW = T("ironclad_control_v1.hand_out.weight"),
            ChoiceInW = T("ironclad_control_v1.choice_in.weight"),
            ChoiceInB = T("ironclad_control_v1.choice_in.bias"),
            ChoiceOutW = T("ironclad_control_v1.choice_out.weight"),
            PotInW = T("ironclad_control_v1.pot_in.weight"),
            PotInB = T("ironclad_control_v1.pot_in.bias"),
            PotOutW = T("ironclad_control_v1.pot_out.weight"),
        };
    }

    private static IroncladControlV2Data LoadIroncladControlV2(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, int[]> decI32,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.GetProperty(k).GetBoolean();
        float[] T(string k) => tensors[k].Data;

        return new IroncladControlV2Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            NPromptRows = Gi(j, "n_prompt_rows"),
            NPowerRows = Gi(j, "n_power_rows"),
            NVarRows = Gi(j, "n_var_rows"),
            NPotRows = Gi(j, "n_pot_rows"),
            IdAffBound = Gi(j, "id_aff_bound"),
            IdPwDex = Gi(j, "id_pw_dex"),
            IdPwWithering = Gi(j, "id_pw_withering"),
            IdMQueen = Gi(j, "id_m_queen"),
            IdMAmalgam = Gi(j, "id_m_amalgam"),
            IdMTestSubject = Gi(j, "id_m_test_subject"),
            IdMKnowledgeDemon = Gi(j, "id_m_knowledge_demon"),
            IdRoomBoss = Gi(j, "id_room_boss"),
            IdRoomElite = Gi(j, "id_room_elite"),
            IdRestHeal = Gi(j, "id_rest_heal"),
            IdRestSmith = Gi(j, "id_rest_smith"),
            IdPrParadox = Gi(j, "id_pr_paradox"),
            IdPrChoose = Gi(j, "id_pr_choose"),
            CrEnemyOff = Gi(j, "cr_enemy_off"),
            RestOptOff = Gi(j, "rest_opt_off"),
            GKind = Gi(j, "g_kind"),
            GKindSub = Gi(j, "g_kind_sub"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            GAct = Gi(j, "g_act"),
            GRoom = Gi(j, "g_room"),
            GTotalFloor = Gi(j, "g_total_floor"),
            GMapRows = Gi(j, "g_map_rows"),
            GCurRow = Gi(j, "g_cur_row"),
            DecActSeat = Gi(j, "dec_act_seat"),
            DecPrompt = Gi(j, "dec_prompt"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SMaxHp = Gi(j, "s_max_hp"),
            SBlk = Gi(j, "s_blk"),
            SDraw = Gi(j, "s_draw"),
            SDiscard = Gi(j, "s_discard"),
            SCardsTurn = Gi(j, "s_cards_turn"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CId = Gi(j, "c_id"),
            CEcost = Gi(j, "c_ecost"),
            CAff = Gi(j, "c_aff"),
            CHflags = Gi(j, "c_hflags"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrBlk = Gi(j, "cr_blk"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            IntHits = Gi(j, "int_hits"),
            IntDmg0 = Gi(j, "int_dmg0"),
            IntDmg1 = Gi(j, "int_dmg1"),
            IntDmg2 = Gi(j, "int_dmg2"),
            IntDmg3 = Gi(j, "int_dmg3"),
            PotSeat = Gi(j, "pot_seat"),
            PotZone = Gi(j, "pot_zone"),
            PotId = Gi(j, "pot_id"),
            PotFlags = Gi(j, "pot_flags"),
            OptKind = Gi(j, "opt_kind"),
            OptKey = Gi(j, "opt_key"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VBase = Gi(j, "v_base"),
            VEnch = Gi(j, "v_ench"),
            HasTurn = Gb(j, "has_turn"),
            HasFoe = Gb(j, "has_foe"),
            HasFoeCalc6 = Gb(j, "has_foe_calc6"),
            HasPotCalc = Gb(j, "has_pot_calc"),
            TInc = Gi(j, "t_inc"),
            THpNow = Gi(j, "t_hp_now"),
            THpMin = Gi(j, "t_hp_min"),
            TFlags = Gi(j, "t_flags"),
            FInc = Gi(j, "f_inc"),
            FFlags = Gi(j, "f_flags"),
            Fc6Flo = Gi(j, "fc6_flo"),
            Fc6Fhi = Gi(j, "fc6_fhi"),
            PcFlo = Gi(j, "pc_flo"),
            PcFhi = Gi(j, "pc_fhi"),
            HandHid = tensors["ironclad_control_v2.hand_in.weight"].Shape[0],
            CreHid = tensors["ironclad_control_v2.cre_in.weight"].Shape[0],
            PotHid = tensors["ironclad_control_v2.pot_in.weight"].Shape[0],
            OptHid = tensors["ironclad_control_v2.opt_in.weight"].Shape[0],
            CBits = decI32["ic2.c_bits"],
            CVals = decF32["ic2.c_vals"],
            PwPVec = decF32["ic2.pw_p_vec"],
            PwPUnit = decU8["ic2.pw_p_unit"],
            PwEVec = decF32["ic2.pw_e_vec"],
            PwEUnit = decU8["ic2.pw_e_unit"],
            VVec = decF32["ic2.v_vec"],
            PotVals = decF32["ic2.pot_vals"],
            HandInW = T("ironclad_control_v2.hand_in.weight"),
            HandInB = T("ironclad_control_v2.hand_in.bias"),
            HandOutW = T("ironclad_control_v2.hand_out.weight"),
            CreInW = T("ironclad_control_v2.cre_in.weight"),
            CreInB = T("ironclad_control_v2.cre_in.bias"),
            CreOutW = T("ironclad_control_v2.cre_out.weight"),
            PotInW = T("ironclad_control_v2.pot_in.weight"),
            PotInB = T("ironclad_control_v2.pot_in.bias"),
            PotOutW = T("ironclad_control_v2.pot_out.weight"),
            OptInW = T("ironclad_control_v2.opt_in.weight"),
            OptInB = T("ironclad_control_v2.opt_in.bias"),
            OptOutW = T("ironclad_control_v2.opt_out.weight"),
        };
    }

    private void ApplyIroncladControlV1PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, int a0, float[] tmpD)
    {
        IroncladControlV1Data w = _ironcladControlV1!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        int kind = 0, roomType = 0, actSeat = 0, promptId = 0;
        bool inCombat = false;
        float round = 0f, actIdx = 0f;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                kind += raw[ro + w.GKind];
                if (raw[ro + w.GInCombat] > 0) inCombat = true;
                round += MathF.Max(1f, raw[ro + w.GRound]);
                actIdx += MathF.Max(0f, raw[ro + w.GAct]);
                roomType += raw[ro + w.GRoom];
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
                promptId += raw[ro + w.DecPrompt];
            }
        }
        round = MathF.Max(1f, round);
        promptId = Math.Clamp(promptId, 0, w.NPromptRows - 1);
        int pBits = w.PBits[promptId];
        bool isBoss = w.IdRoomBoss > 0 && roomType == w.IdRoomBoss;
        bool isElite = w.IdRoomElite > 0 && roomType == w.IdRoomElite;
        bool isCardSel = kind == KindCardSelect;

        float playerHp = 0f, playerMaxHp = 0f, playerBlk = 0f, seatEnergy = 0f, exhaustCnt = 0f, drawCnt = 0f, cardsTurn = 0f;
        bool[] isActPlayer = new bool[T];
        bool[] isValidFoe = new bool[T];
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat && raw[ro + w.SSeat] == actSeat)
            {
                playerHp += MathF.Max(0f, raw[ro + w.SHp]);
                playerMaxHp += MathF.Max(1f, raw[ro + w.SMaxHp]);
                playerBlk += MathF.Max(0f, raw[ro + w.SBlk]);
                seatEnergy += MathF.Max(0f, raw[ro + w.SEnergy]);
                exhaustCnt += MathF.Max(0f, raw[ro + w.SExhaust]);
                drawCnt += MathF.Max(0f, raw[ro + w.SDraw]);
                cardsTurn += MathF.Max(0f, raw[ro + w.SCardsTurn]);
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + w.CrKind];
                if (ck == CreatureKindPlayer && raw[ro + w.CrSeat] == actSeat) isActPlayer[t] = true;
                else if (ck == CreatureKindEnemy && raw[ro + w.CrAlive] == 1 && raw[ro + w.CrHit] == 1 && raw[ro + w.CrHp] > 0)
                    isValidFoe[t] = true;
            }
        }
        playerMaxHp = MathF.Max(1f, playerMaxHp);

        // 1. Scatter Ent.VAR onto owning tokens (T, 6)
        float[] tokVars = new float[T * 6];
        for (int r = v0; r < a0; r++)
        {
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;
            int vid = Math.Clamp((int)raw[ro + w.VVid], 0, w.NVarRows - 1);
            float vsh = MathF.Max(0f, raw[ro + w.VShown]);
            int vv = vid * 6, tv = own * 6;
            for (int k = 0; k < 6; k++) tokVars[tv + k] += w.VVec[vv + k] * vsh;
        }

        // 2. Scatter kids (k0..v0) or fallback tokens (0..T)
        float[] bCtx = new float[15];
        float[] btCtx = new float[T * 3];
        float wpMin = 999f, enrageMax = 0f;
        bool useKids = v0 > k0;
        int rStart = useKids ? k0 : 0;
        int rEnd = useKids ? v0 : T;
        for (int r = rStart; r < rEnd; r++)
        {
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int et = types[r];
            int ro = r * W;
            if (et == EntPower)
            {
                int pid = Math.Clamp((int)raw[ro + w.PwPid], 0, w.NPowerRows - 1);
                if (pid <= 0) continue;
                float amt = raw[ro + w.PwAmt];
                float amtPos = MathF.Max(0f, amt);
                if (isActPlayer[own])
                {
                    float pwVal = w.PwPUnit[pid] != 0 ? 1f : amtPos;
                    int po = pid * 12;
                    for (int k = 0; k < 12; k++) bCtx[k] += w.PwPVec[po + k] * pwVal;
                }
                if (isValidFoe[own])
                {
                    int eo = pid * 2, bo = own * 3;
                    btCtx[bo + 0] += w.PwEVec[eo + 0];
                    btCtx[bo + 1] += w.PwEVec[eo + 1];
                    if (w.IdPwWithering > 0 && pid == w.IdPwWithering && amt > 0f) wpMin = MathF.Min(wpMin, amt);
                    if (w.IdPwEnrage > 0 && pid == w.IdPwEnrage && amtPos > 0f) enrageMax = MathF.Max(enrageMax, amtPos);
                }
            }
            else if (useKids && w.HasTurn && et == EntTurn && isActPlayer[own])
            {
                bCtx[12] += MathF.Max(0f, raw[ro + w.THpNow]);
                bCtx[13] += MathF.Max(0f, raw[ro + w.THpMin]);
                if ((raw[ro + w.TFlags] & 2) != 0) bCtx[14] += 1f;
            }
            else if (useKids && w.HasPotCalc && et == EntPotCalc)
            {
                if ((raw[ro + w.PcFlo] & 16) != 0) btCtx[own * 3 + 2] += 1f;
            }
        }

        float fnpAmt = bCtx[0], deAmt = bCtx[1];
        bool hasCorr = bCtx[2] > 0.5f;
        float ruptureAmt = bCtx[3], infernoAmt = bCtx[4], crimsonAmt = bCtx[5];
        bool hasBarricade = bCtx[6] > 0.5f;
        float unmovableAmt = bCtx[7], juggernautAmt = bCtx[8], rageAmt = bCtx[9], crueltyAmt = bCtx[10];
        bool hasNoDraw = bCtx[11] > 0.5f;
        float hpLossNow = bCtx[12], hpLossMin = bCtx[13], lethalUnav = bCtx[14];

        float wpIsOne = (wpMin < 900f && wpMin <= 1.5f) ? 1f : 0f;
        float nextWitherDmg = 3f * (1f + MathF.Floor(MathF.Max(0f, round - 1f) / 3f));

        bool hasQueen = false, hasAmalgam = false;
        float minNmEffEhp = 1e9f;
        for (int t = 0; t < T; t++)
        {
            if (!isValidFoe[t]) continue;
            int ro = t * W;
            int modelId = raw[ro + w.CrModel] - w.CrEnemyOff;
            if (w.IdMQueen > 0 && modelId == w.IdMQueen) hasQueen = true;
            if (w.IdMAmalgam > 0 && modelId == w.IdMAmalgam) hasAmalgam = true;
            if (btCtx[t * 3 + 0] < 0.5f)
            {
                float vulnMult = btCtx[t * 3 + 1] > 0.5f ? (1.5f + crueltyAmt * 0.01f) : 1f;
                float ehp = (raw[ro + w.CrHp] + MathF.Max(0f, raw[ro + w.CrBlk])) / vulnMult;
                if (ehp < minNmEffEhp) minNmEffEhp = ehp;
            }
        }
        float queenAmalgam = (hasQueen && hasAmalgam) ? 1f : 0f;
        bool hasNmFoe = minNmEffEhp < 1e8f;

        float handCnt = 0f, handNonAtkCnt = 0f, handAtkCnt = 0f, handScCnt = 0f, handHdCnt = 0f, handDrumCnt = 0f;
        float handEotSum = 0f, handEotNonAtkSum = 0f, handEotMax = 0f;
        bool anyUnlitFrOrEe = false, anyUnlitPe = false, anyPlayExh = false, anyPlaySelfHp = false, anyUnlitSpiteTear = false;
        bool hasBsH = false, hasEntrH = false, anyPlayEntr = false, anyPlayAtk = false, anyPlayBlkC = false;
        float sumPlayBlk = 0f, maxCardBlk = 0f;

        bool[] isHand = new bool[T];
        int[] cBitsArr = new int[T];
        bool[] cCanPlayArr = new bool[T];
        bool[] cGlowGoldArr = new bool[T];
        float[] effDmgArr = new float[T];
        float[] effBlkBaseArr = new float[T];
        float[] effHpLossArr = new float[T];
        float[] effEotDmgArr = new float[T];
        float[] exhCntArr = new float[T];
        float[] fnpBlkGainArr = new float[T];
        float[] cardDirBlkArr = new float[T];
        float[] totCardBlkArr = new float[T];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            if (raw[ro + w.CSeat] != actSeat) continue;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cb = w.CBits[cid];
            cBitsArr[t] = cb;
            int cvo = cid * 6, tvo = t * 6;
            float vDmg = tokVars[tvo + 0], vBlk = tokVars[tvo + 1], vHp = tokVars[tvo + 2];
            effDmgArr[t] = vDmg > 0f ? vDmg : w.CVals[cvo + 3];
            effBlkBaseArr[t] = vBlk > 0f ? vBlk : w.CVals[cvo + 2];
            effHpLossArr[t] = (cb & IC1_CB_SELF_HP) != 0 ? (vHp > 0f ? vHp : w.CVals[cvo + 0]) : 0f;
            effEotDmgArr[t] = (cb & IC1_CB_EOT_DMG) != 0 ? (vDmg > 0f ? vDmg : (vHp > 0f ? vHp : w.CVals[cvo + 1])) : 0f;

            if (!inCombat || raw[ro + w.CZone] != ZoneHand) continue;
            isHand[t] = true;
            handCnt += 1f;
            int hf = raw[ro + w.CHflags];
            bool canPlay = (hf & 1) != 0;
            bool glowGold = (hf & 2) != 0;
            cCanPlayArr[t] = canPlay;
            cGlowGoldArr[t] = glowGold;

            bool isAtk = (cb & IC1_CB_ATK) != 0;
            if (isAtk) handAtkCnt += 1f; else handNonAtkCnt += 1f;
            if ((cb & IC1_CB_SC) != 0) handScCnt += 1f;
            handEotSum += effEotDmgArr[t];
            if (!isAtk) handEotNonAtkSum += effEotDmgArr[t];
            if (effEotDmgArr[t] > handEotMax) handEotMax = effEotDmgArr[t];
            if ((cb & (IC1_CB_HOWL | IC1_CB_DRUM)) != 0) handHdCnt += 1f;
            if ((cb & IC1_CB_DRUM) != 0) handDrumCnt += 1f;

            if ((cb & IC1_CB_FORGOTTEN_RITUAL) != 0 && !glowGold) anyUnlitFrOrEe = true;
            if ((cb & IC1_CB_EVIL_EYE) != 0 && !glowGold) anyUnlitFrOrEe = true;
            if ((cb & IC1_CB_PACTS_END) != 0 && exhaustCnt < 2.5f) anyUnlitPe = true;
            if (canPlay && (cb & (IC1_CB_SECOND_WIND | IC1_CB_MASS_EXH | IC1_CB_ONE_EXH | IC1_CB_PURITY)) != 0) anyPlayExh = true;
            if (canPlay && effHpLossArr[t] > 0.5f) anyPlaySelfHp = true;
            if (((cb & IC1_CB_SPITE) != 0 && !glowGold) || (cb & IC1_CB_TEAR) != 0) anyUnlitSpiteTear = true;
            if ((cb & IC1_CB_BODY_SLAM) != 0) hasBsH = true;
            if ((cb & IC1_CB_ENTRENCH) != 0) hasEntrH = true;
            if (canPlay && (cb & IC1_CB_ENTRENCH) != 0) anyPlayEntr = true;
            if (canPlay && isAtk) anyPlayAtk = true;
        }

        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cb = cBitsArr[t];
            int kw = raw[ro + w.CKw];
            float upg = MathF.Max(0f, raw[ro + w.CUpg]);
            float vCd = tokVars[t * 6 + 4];
            bool isAtk = (cb & IC1_CB_ATK) != 0;
            bool isSkill = (cb & IC1_CB_SKILL) != 0;
            float handOther = MathF.Max(0f, handCnt - 1f);
            float handNonAtkOther = MathF.Max(0f, handNonAtkCnt - (isAtk ? 0f : 1f));
            float handAtkOther = MathF.Max(0f, handAtkCnt - (isAtk ? 1f : 0f));

            float selfExh = (((kw & IC1_KW_EXHAUST) != 0) || (isSkill && hasCorr)) ? 1f : 0f;
            float purityCap = vCd > 0f ? vCd : 3f + 2f * (upg > 0.5f ? 1f : 0f);
            float extraExh = 0f;
            if ((cb & IC1_CB_SECOND_WIND) != 0) extraExh += handNonAtkOther;
            if ((cb & IC1_CB_MASS_EXH) != 0) extraExh += handOther;
            if ((cb & IC1_CB_PURITY) != 0) extraExh += MathF.Min(purityCap, handOther);
            if ((cb & IC1_CB_ONE_EXH) != 0) extraExh += MathF.Min(handOther, 1f);
            if ((cb & IC1_CB_THRASH) != 0) extraExh += MathF.Min(handAtkOther, 1f);
            if ((cb & IC1_CB_HAVOC) != 0) extraExh += drawCnt > 0.5f ? 1f : 0f;
            float exhCnt = selfExh + extraExh;
            exhCntArr[t] = exhCnt;
            float fnpBlk = exhCnt * fnpAmt;
            fnpBlkGainArr[t] = fnpBlk;

            bool isSw = (cb & IC1_CB_SECOND_WIND) != 0;
            bool isEe = (cb & IC1_CB_EVIL_EYE) != 0;
            bool isEntr = (cb & IC1_CB_ENTRENCH) != 0;
            float dirBlk = isSw ? effBlkBaseArr[t] * handNonAtkOther
                : isEe ? effBlkBaseArr[t] * (cGlowGoldArr[t] ? 2f : 1f)
                : isEntr ? playerBlk
                : effBlkBaseArr[t];
            cardDirBlkArr[t] = dirBlk;
            float totBlk = dirBlk + fnpBlk;
            totCardBlkArr[t] = totBlk;
            if (cCanPlayArr[t] && !isEntr)
            {
                sumPlayBlk += totBlk;
                if (totBlk > 0.5f) anyPlayBlkC = true;
                if (dirBlk > maxCardBlk) maxCardBlk = dirBlk;
            }
        }
        maxCardBlk = MathF.Max(1f, maxCardBlk);
        float postHandBlk = anyPlayEntr ? (playerBlk + sumPlayBlk) * 2f : (playerBlk + sumPlayBlk);
        float blkDeltaBs = MathF.Max(0f, postHandBlk - playerBlk);
        bool unmovLikely = unmovableAmt > 0.5f && cardsTurn < unmovableAmt + 0.5f;
        float hpMissing = MathF.Max(0f, playerMaxHp - playerHp);
        float noDrawF = hasNoDraw ? 0f : 1f;

        // Branch 1: Zone.HAND (29 dims)
        Span<float> hIn = stackalloc float[29];
        Span<float> hLn = stackalloc float[29];
        float[] hHid = new float[w.HandHid];
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cb = cBitsArr[t];
            int cvo = cid * 6, tvo = t * 6;
            float upg = MathF.Max(0f, raw[ro + w.CUpg]);
            float ecost = raw[ro + w.CEcost];
            bool canPlay = cCanPlayArr[t];
            bool glowGold = cGlowGoldArr[t];
            bool isAtk = (cb & IC1_CB_ATK) != 0;
            bool isSkill = (cb & IC1_CB_SKILL) != 0;
            bool isSc = (cb & IC1_CB_SC) != 0;
            bool isSw = (cb & IC1_CB_SECOND_WIND) != 0;
            bool isMass = (cb & IC1_CB_MASS_EXH) != 0;
            bool isOne = (cb & IC1_CB_ONE_EXH) != 0;
            bool isPu = (cb & IC1_CB_PURITY) != 0;
            bool isFr = (cb & IC1_CB_FORGOTTEN_RITUAL) != 0;
            bool isEe = (cb & IC1_CB_EVIL_EYE) != 0;
            bool isPe = (cb & IC1_CB_PACTS_END) != 0;
            bool isHowl = (cb & IC1_CB_HOWL) != 0;
            bool isDrum = (cb & IC1_CB_DRUM) != 0;
            bool isRupInf = (cb & IC1_CB_RUP_INF) != 0;
            bool isSpite = (cb & IC1_CB_SPITE) != 0;
            bool isBs = (cb & IC1_CB_BODY_SLAM) != 0;
            bool isEntr = (cb & IC1_CB_ENTRENCH) != 0;
            bool isBarr = (cb & IC1_CB_BARRICADE) != 0;
            bool isRageC = (cb & IC1_CB_RAGE) != 0;
            bool isFeed = (cb & IC1_CB_FEED) != 0;
            bool isNotYet = (cb & IC1_CB_NOT_YET) != 0;

            float handOther = MathF.Max(0f, handCnt - 1f);
            float handNonAtkOther = MathF.Max(0f, handNonAtkCnt - (isAtk ? 0f : 1f));
            float handScOther = MathF.Max(0f, handScCnt - (isSc ? 1f : 0f));
            float handHdOther = MathF.Max(0f, handHdCnt - ((isHowl || isDrum) ? 1f : 0f));
            float handDrumOther = MathF.Max(0f, handDrumCnt - (isDrum ? 1f : 0f));

            float exhCnt = exhCntArr[t];
            float fnpBlk = fnpBlkGainArr[t];
            float deDraw = exhCnt * deAmt * noDrawF;

            bool unlitFr = isFr && !glowGold;
            bool unlitEe = isEe && !glowGold;
            bool unlitPe = isPe && exhaustCnt < 2.5f;
            float cardWhiffs = (unlitFr ? 1f : 0f) + (unlitEe ? 0.5f : 0f) + (unlitPe ? 1f : 0f);
            float triggersUnlock = (exhCnt > 0.5f && (anyUnlitFrOrEe || (anyUnlitPe && exhaustCnt + exhCnt >= 2.5f)) && !(unlitFr || unlitEe || unlitPe)) ? 1f : 0f;

            float eotSaved = (isSw ? handEotNonAtkSum : 0f) + ((isMass || isPu) ? handEotSum : 0f) + (isOne ? handEotMax : 0f);
            bool isHandExh = isSw || isMass || isOne || isPu;
            bool enablerHitsHd = ((isMass || isOne || isPu) && handHdOther > 0.5f) || (isSw && handDrumOther > 0.5f);
            float howlDrumSyn = (enablerHitsHd ? 1f : 0f) - ((isHowl && anyPlayExh) ? 1f : 0f);
            float exhEnablerPayoff = (exhCnt > 0.5f && (fnpAmt > 0.5f || deAmt > 0.5f || triggersUnlock > 0.5f || (isHandExh && (handScOther > 0.5f || enablerHitsHd)))) ? 1f : 0f;

            float effHpLoss = effHpLossArr[t];
            float selfHpLethal = (effHpLoss > 0.5f && effHpLoss >= playerHp) ? 1f : 0f;
            float selfHpFrac = Math.Clamp(effHpLoss / MathF.Max(1f, playerHp), 0f, 2f);
            float rupStrGain = effHpLoss > 0.5f ? ruptureAmt : 0f;
            float selfDmgSyn = (effHpLoss > 0.5f ? (Symlog(infernoAmt) + (anyUnlitSpiteTear ? 0.5f : 0f)) : 0f)
                + (isRupInf ? ((crimsonAmt > 0.5f || anyPlaySelfHp) ? 1f : 0f) : 0f)
                - ((isSpite && !glowGold && anyPlaySelfHp) ? 1f : 0f);

            float vEn = tokVars[tvo + 3], vCd = tokVars[tvo + 4], vHl = tokVars[tvo + 5];
            float cardEnGain = isFr
                ? (glowGold ? (vEn > 0f ? vEn : 3f + (upg > 0.5f ? 1f : 0f)) : 0f)
                : (w.CVals[cvo + 4] > 0f ? (vEn > 0f ? vEn : w.CVals[cvo + 4]) : 0f);
            float netEnNorm = Math.Clamp((cardEnGain - MathF.Max(0f, ecost)) / 5f, -1f, 1f);
            float cardDrawOwn = w.CVals[cvo + 5] > 0f ? (vCd > 0f ? vCd : w.CVals[cvo + 5]) : 0f;
            float netDrawTot = cardDrawOwn * noDrawF + deDraw;

            float dirBlk = cardDirBlkArr[t];
            float totBlk = totCardBlkArr[t];
            float bsEntrCurBlkSym = (isBs || isEntr) ? Symlog(playerBlk) : (isBarr ? Symlog(postHandBlk) : 0f);
            float blkAfterHandSym = (isBs ? Symlog(blkDeltaBs) : 0f)
                + (isEntr ? Symlog(sumPlayBlk) : 0f)
                + ((!isBs && !isEntr && totBlk > 0.5f && (hasBsH || hasEntrH || hasBarricade || juggernautAmt > 0.5f)) ? Symlog(totBlk) : 0f);
            float playBlkBefore = ((canPlay && !isEntr && totBlk > 0.5f && (hasBsH || hasEntrH)) ? 1f : 0f)
                + ((isEntr && hasBsH && playerBlk > 0.5f) ? 1f : 0f)
                - ((isBs && (anyPlayBlkC || (anyPlayEntr && playerBlk > 0.5f))) ? 1f : 0f);

            float unmovBarrRage = ((unmovLikely && dirBlk > 0.5f && !isEntr) ? Math.Clamp(dirBlk / maxCardBlk, 0f, 1f) : 0f)
                + ((hasBarricade && totBlk > 0.5f) ? 0.5f : 0f)
                + ((isRageC && anyPlayAtk) ? 1f : 0f)
                + ((rageAmt > 0.5f && isAtk) ? 0.5f : 0f);

            float feedDmg = effDmgArr[t] > 0f ? effDmgArr[t] : 10f + 2f * (upg > 0.5f ? 1f : 0f);
            float feedFatal = (isFeed && hasNmFoe && feedDmg >= minNmEffEhp - 1e-3f) ? 1f : 0f;
            float notYetHeal = vHl > 0f ? vHl : 10f + 3f * (upg > 0.5f ? 1f : 0f);
            float feedGapSustain = ((isFeed && hasNmFoe) ? Math.Clamp((minNmEffEhp - feedDmg) / 20f, -1f, 2f) : 0f)
                + (isNotYet ? Math.Clamp(MathF.Min(notYetHeal, hpMissing) / 15f, 0f, 2f) : 0f);

            float blkCovDef = (hpLossNow > 0.5f && totBlk > 0.5f) ? Math.Clamp(totBlk / MathF.Max(1f, hpLossNow), 0f, 2f) : 0f;

            hIn[0] = Symlog(exhCnt);
            hIn[1] = Symlog(fnpBlk);
            hIn[2] = Symlog(deDraw);
            hIn[3] = exhEnablerPayoff;
            hIn[4] = triggersUnlock;
            hIn[5] = cardWhiffs;
            hIn[6] = isSw ? Math.Clamp(handNonAtkOther / 10f, 0f, 2f) : 0f;
            hIn[7] = (isMass || isPu) ? Math.Clamp(handOther / 10f, 0f, 2f) : 0f;
            hIn[8] = Symlog(exhaustCnt);
            hIn[9] = howlDrumSyn;
            hIn[10] = Symlog(effHpLoss);
            hIn[11] = selfHpLethal;
            hIn[12] = selfHpFrac;
            hIn[13] = Symlog(rupStrGain);
            hIn[14] = selfDmgSyn;
            hIn[15] = netEnNorm;
            hIn[16] = Symlog(netDrawTot);
            hIn[17] = bsEntrCurBlkSym;
            hIn[18] = blkAfterHandSym;
            hIn[19] = playBlkBefore;
            hIn[20] = unmovBarrRage;
            hIn[21] = feedFatal;
            hIn[22] = feedGapSustain;
            hIn[23] = blkCovDef;
            hIn[24] = wpIsOne;
            hIn[25] = wpIsOne * Math.Clamp(nextWitherDmg / 12f, 0f, 2f);
            hIn[26] = (isSkill ? 1f : 0f) * Symlog(enrageMax);
            hIn[27] = Math.Clamp(eotSaved / 15f, 0f, 2f);
            hIn[28] = queenAmalgam * (isAtk ? 1f : 0f);

            float absSum = 0f;
            for (int k = 0; k < 29; k++) absSum += MathF.Abs(hIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, w.HandInW, w.HandInB, hHid, 29, w.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, w.HandOutW, tmpD, w.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // Branch 2: Combat Zone.CHOICE (14 dims)
        if (inCombat && isCardSel)
        {
            float chExh = (pBits & IC1_PB_EXHAUST) != 0 ? 1f : 0f;
            float chDis = (pBits & IC1_PB_DISCARD) != 0 ? 1f : 0f;
            float chPos = (pBits & IC1_PB_POSITIVE) != 0 ? 1f : 0f;
            Span<float> cIn = stackalloc float[14];
            Span<float> cLn = stackalloc float[14];
            float[] cHid = new float[w.ChoiceHid];
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard) continue;
                int ro = t * W;
                if (raw[ro + w.CSeat] != actSeat || raw[ro + w.CZone] != ZoneChoice) continue;
                int cb = cBitsArr[t];
                float ecost = raw[ro + w.CEcost];
                int kw = raw[ro + w.CKw];
                cIn[0] = chExh;
                cIn[1] = chDis;
                cIn[2] = chPos;
                cIn[3] = (cb & IC1_CB_WITHER) != 0 ? 1f : 0f;
                cIn[4] = (cb & IC1_CB_SC) != 0 ? 1f : 0f;
                cIn[5] = Math.Clamp(effEotDmgArr[t] / 15f, 0f, 2f);
                cIn[6] = (cb & IC1_CB_BASIC_SD) != 0 ? 1f : 0f;
                cIn[7] = (cb & (IC1_CB_HOWL | IC1_CB_DRUM)) != 0 ? 1f : 0f;
                cIn[8] = (cb & IC1_CB_RARE_PW) != 0 ? 1f : 0f;
                cIn[9] = (((kw & IC1_KW_UNPLAYABLE) != 0) || ecost > seatEnergy) ? 1f : 0f;
                cIn[10] = Symlog(fnpAmt) * chExh;
                cIn[11] = Symlog(deAmt * noDrawF) * chExh;
                cIn[12] = (hpLossNow > 0.5f ? Math.Clamp(fnpAmt / MathF.Max(1f, hpLossNow), 0f, 2f) : 0f) * chExh;
                cIn[13] = Math.Clamp(ecost, 0f, 4f) / 4f;

                float absSum = 0f;
                for (int k = 0; k < 14; k++) absSum += MathF.Abs(cIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(cIn, cLn);
                    LinearInto(cLn, w.ChoiceInW, w.ChoiceInB, cHid, 14, w.ChoiceHid);
                    GeluTanhInPlace(cHid);
                    LinearNoBiasInto(cHid, w.ChoiceOutW, tmpD, w.ChoiceHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }

        // Branch 3: Acting-seat Owned Ent.POTION (14 dims)
        Span<float> pIn = stackalloc float[14];
        Span<float> pLn = stackalloc float[14];
        float[] pHid = new float[w.PotHid];
        float inCmbF = inCombat ? 1f : 0f;
        float lethalHighLoss = MathF.Max(lethalUnav, Math.Clamp(hpLossMin / MathF.Max(1f, playerHp), 0f, 2f)) * inCmbF;
        float bossF = isBoss ? 1f : 0f;
        float bossElF = (isBoss || isElite) ? 1f : 0f;
        float actNorm = Math.Clamp(actIdx / 2f, 0f, 1.5f);
        float hpFrac = Math.Clamp(playerHp / MathF.Max(1f, playerMaxHp), 0f, 1f);
        float bossBleedNeed = hpLossMin + MathF.Max(0f, 0.65f * playerMaxHp - playerHp);

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntPotion) continue;
            int ro = t * W;
            if (raw[ro + w.PotZone] != ItemZoneOwned || raw[ro + w.PotSeat] != actSeat) continue;
            int potId = Math.Clamp((int)raw[ro + w.PotId], 0, w.NPotRows - 1);
            if (potId <= 0) continue;
            float potUsable = (raw[ro + w.PotFlags] & 1) != 0 ? 1f : 0f;
            int po = potId * 8;
            float pv0 = w.PotVals[po + 0], pv1 = w.PotVals[po + 1], pv2 = w.PotVals[po + 2], pv3 = w.PotVals[po + 3];
            float pv4 = w.PotVals[po + 4], pv5 = w.PotVals[po + 5], pv6 = w.PotVals[po + 6], pv7 = w.PotVals[po + 7];

            float ashFnpBlk = pv0 * handCnt * fnpAmt * inCmbF;
            float ashDeJunk = pv0 * (handCnt * deAmt * noDrawF + handScCnt + 2f * handHdCnt) * inCmbF;
            float healAmt = MathF.Floor(playerMaxHp * pv1) + pv2;
            float effHeal = MathF.Min(healAmt, hpMissing);
            float bloodHealFrac = Math.Clamp(effHeal / MathF.Max(1f, playerMaxHp), 0f, 1f);
            float bloodBossBleed = (healAmt > 0.5f && bossElF > 0.5f && inCombat) ? Math.Clamp(bossBleedNeed / MathF.Max(1f, healAmt), 0f, 2f) : 0f;
            float estPotBlk = (pv3 + pv4 * playerBlk * 2f) * inCmbF + ashFnpBlk;
            float estSurvVal = estPotBlk + effHeal + pv7 * hpLossMin;
            float potCoversLoss = MathF.Max(btCtx[t * 3 + 2], (inCombat && hpLossMin > 0.5f) ? Math.Clamp(estSurvVal / MathF.Max(1f, hpLossMin), 0f, 2f) : 0f);
            float strBossUrg = pv5 * bossElF * (round <= 3.5f ? 1f : 0.5f) * inCmbF;
            float act3BossUse = potUsable * bossF * (actIdx >= 1.5f ? 1f : 0f) * (1f - pv6) * inCmbF;

            pIn[0] = potUsable;
            pIn[1] = lethalHighLoss;
            pIn[2] = bossF;
            pIn[3] = actNorm;
            pIn[4] = hpFrac;
            pIn[5] = Symlog(ashFnpBlk);
            pIn[6] = Symlog(ashDeJunk);
            pIn[7] = bloodHealFrac;
            pIn[8] = bloodBossBleed;
            pIn[9] = Symlog(estPotBlk);
            pIn[10] = potCoversLoss;
            pIn[11] = strBossUrg;
            pIn[12] = pv6;
            pIn[13] = act3BossUse;

            float absSum = 0f;
            for (int k = 0; k < 14; k++) absSum += MathF.Abs(pIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(pIn, pLn);
                LinearInto(pLn, w.PotInW, w.PotInB, pHid, 14, w.PotHid);
                GeluTanhInPlace(pHid);
                LinearNoBiasInto(pHid, w.PotOutW, tmpD, w.PotHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }
    }

    private void ApplyIroncladControlV2PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, int a0, float[] tmpD)
    {
        IroncladControlV2Data w = _ironcladControlV2!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        int kind = 0, kindSub = 0, roomType = 0, actSeat = 0, promptId = 0;
        bool inCombat = false;
        float round = 0f, actIdx = 0f, totalFloor = 0f, mapRows = 0f, curRow = 0f;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                kind += raw[ro + w.GKind];
                kindSub += raw[ro + w.GKindSub] & 15;
                if (raw[ro + w.GInCombat] > 0) inCombat = true;
                round += MathF.Max(1f, raw[ro + w.GRound]);
                actIdx += MathF.Max(0f, raw[ro + w.GAct]);
                roomType += raw[ro + w.GRoom];
                totalFloor += MathF.Max(0f, raw[ro + w.GTotalFloor]);
                mapRows += MathF.Max(0f, raw[ro + w.GMapRows]);
                curRow += raw[ro + w.GCurRow];
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
                promptId += raw[ro + w.DecPrompt];
            }
        }
        round = MathF.Max(1f, round);
        promptId = Math.Clamp(promptId, 0, w.NPromptRows - 1);
        bool isBoss = w.IdRoomBoss > 0 && roomType == w.IdRoomBoss;
        bool isElite = w.IdRoomElite > 0 && roomType == w.IdRoomElite;

        float playerHp = 0f, playerMaxHp = 0f, playerBlk = 0f, drawCnt = 0f, discardCnt = 0f, cardsTurn = 0f;
        bool[] isActPlayer = new bool[T];
        bool[] isValidFoe = new bool[T];
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat && raw[ro + w.SSeat] == actSeat)
            {
                playerHp += MathF.Max(0f, raw[ro + w.SHp]);
                playerMaxHp += MathF.Max(1f, raw[ro + w.SMaxHp]);
                playerBlk += MathF.Max(0f, raw[ro + w.SBlk]);
                drawCnt += MathF.Max(0f, raw[ro + w.SDraw]);
                discardCnt += MathF.Max(0f, raw[ro + w.SDiscard]);
                cardsTurn += MathF.Max(0f, raw[ro + w.SCardsTurn]);
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + w.CrKind];
                if (ck == CreatureKindPlayer && raw[ro + w.CrSeat] == actSeat) isActPlayer[t] = true;
                else if (ck == CreatureKindEnemy && raw[ro + w.CrAlive] == 1 && raw[ro + w.CrHit] == 1 && raw[ro + w.CrHp] > 0 && inCombat)
                    isValidFoe[t] = true;
            }
        }
        playerMaxHp = MathF.Max(1f, playerMaxHp);
        float hpRatio = Math.Clamp(playerHp / MathF.Max(1f, playerMaxHp), 0f, 1f);

        // 1. Scatter Ent.VAR onto owning tokens (T, 9)
        float[] tokVars = new float[T * 9];
        for (int r = v0; r < a0; r++)
        {
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int ro = r * W;
            int vid = Math.Clamp((int)raw[ro + w.VVid], 0, w.NVarRows - 1);
            int vv = vid * 7, tv = own * 9;
            float vsh = MathF.Max(0f, raw[ro + w.VShown]);
            float vbaseRaw = MathF.Max(0f, raw[ro + w.VBase]);
            float venchRaw = raw[ro + w.VEnch];
            float vbase = venchRaw > 0f ? venchRaw : vbaseRaw;
            float isBlkEx = (w.VVec[vv + 2] > 0.5f && vbase >= 2f) ? 1f : 0f;
            tokVars[tv + 0] += w.VVec[vv + 0] * vsh;
            tokVars[tv + 1] += w.VVec[vv + 1] * vsh;
            tokVars[tv + 2] += w.VVec[vv + 2] * vsh;
            tokVars[tv + 3] += w.VVec[vv + 2] * vbase;
            tokVars[tv + 4] += isBlkEx;
            tokVars[tv + 5] += w.VVec[vv + 3] * vsh;
            tokVars[tv + 6] += w.VVec[vv + 4] * vsh;
            tokVars[tv + 7] += w.VVec[vv + 5] * vsh;
            tokVars[tv + 8] += w.VVec[vv + 6] * vsh;
        }

        // 2. Scatter kids
        float[] bCtx = new float[13];
        float[] btCtx = new float[T * 19];
        float[] foeMaxHits = new float[T];
        float wpMin = 999f;
        bool useKids = v0 > k0;
        int rStart = useKids ? k0 : 0;
        int rEnd = useKids ? v0 : T;
        int intDmgCol = actSeat == 0 ? w.IntDmg0 : (actSeat == 1 ? w.IntDmg1 : (actSeat == 2 ? w.IntDmg2 : w.IntDmg3));
        for (int r = rStart; r < rEnd; r++)
        {
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int et = types[r];
            int ro = r * W;

            if (et == EntPower)
            {
                int pid = Math.Clamp((int)raw[ro + w.PwPid], 0, w.NPowerRows - 1);
                if (pid <= 0) continue;
                float amt = raw[ro + w.PwAmt];
                float amtPos = MathF.Max(0f, amt);
                if (isActPlayer[own])
                {
                    float pv = w.PwPUnit[pid] != 0 ? 1f : amtPos;
                    int po = pid * 6;
                    for (int k = 0; k < 6; k++) bCtx[k] += w.PwPVec[po + k] * pv;
                    if (w.IdPwDex > 0 && pid == w.IdPwDex) bCtx[6] += amt;
                }
                if (isValidFoe[own])
                {
                    float ev = w.PwEUnit[pid] != 0 ? 1f : amtPos;
                    int eo = pid * 7, bo = own * 19;
                    for (int k = 0; k < 7; k++) btCtx[bo + k] += w.PwEVec[eo + k] * ev;
                    if (w.IdPwWithering > 0 && pid == w.IdPwWithering && amt > 0f) wpMin = MathF.Min(wpMin, amt);
                }
            }
            else if (et == EntIntent && isValidFoe[own])
            {
                float dmgS = MathF.Max(0f, raw[ro + intDmgCol]);
                if (dmgS > 0f)
                {
                    float hitsS = MathF.Max(1f, raw[ro + w.IntHits]);
                    btCtx[own * 19 + 7] += dmgS * hitsS;
                    if (hitsS > foeMaxHits[own]) foeMaxHits[own] = hitsS;
                }
            }
            else if (useKids && w.HasTurn && et == EntTurn && isActPlayer[own])
            {
                int tFl = raw[ro + w.TFlags];
                bCtx[7] += MathF.Max(0f, raw[ro + w.TInc]);
                bCtx[8] += MathF.Max(0f, raw[ro + w.THpNow]);
                bCtx[9] += MathF.Max(0f, raw[ro + w.THpMin]);
                if ((tFl & 1) != 0) bCtx[10] += 1f;
                if ((tFl & 2) != 0) bCtx[11] += 1f;
                bCtx[12] += 1f;
            }
            else if (useKids && w.HasFoe && et == EntFoe && isValidFoe[own])
            {
                int bo = own * 19;
                btCtx[bo + 8] += MathF.Max(0f, raw[ro + w.FInc]);
                if ((raw[ro + w.FFlags] & 1) != 0) btCtx[bo + 9] += 1f;
                btCtx[bo + 10] += 1f;
            }
            else if (useKids && w.HasFoeCalc6 && et == EntFoeCalc6 && isValidFoe[own])
            {
                int fc6Fl = (raw[ro + w.Fc6Flo] & 0x7FFF) | ((raw[ro + w.Fc6Fhi] & 0x7FFF) << 15);
                int bo = own * 19;
                if ((fc6Fl & 1) != 0) btCtx[bo + 11] += 1f;
                if ((fc6Fl & 32768) != 0) btCtx[bo + 12] += 1f;
                if ((fc6Fl & 8) != 0) btCtx[bo + 13] += 1f;
            }
            else if (useKids && w.HasPotCalc && et == EntPotCalc)
            {
                int pcFl = (raw[ro + w.PcFlo] & 0x7FFF) | ((raw[ro + w.PcFhi] & 0x7FFF) << 15);
                int bo = own * 19;
                if ((pcFl & 2) != 0) btCtx[bo + 14] += 1f;
                if ((pcFl & 4) != 0) btCtx[bo + 15] += 1f;
                if ((pcFl & 16) != 0) btCtx[bo + 16] += 1f;
                if ((pcFl & 32) != 0) btCtx[bo + 17] += 1f;
                if ((pcFl & 4096) != 0) btCtx[bo + 18] += 1f;
            }
        }

        float chainsAmt = bCtx[0], unmovableAmt = bCtx[1];
        bool hasFrail = bCtx[2] > 0.5f, hasNoBlk = bCtx[3] > 0.5f, hasNoDraw = bCtx[4] > 0.5f;
        float disintAmt = bCtx[5], dexAmt = bCtx[6];
        bool hasTurnRow = bCtx[12] > 0.5f;
        float turnInc = bCtx[7], turnHpNow = bCtx[8], turnHpMin = bCtx[9], turnLethalUnav = bCtx[11];

        float[] foeEhp = new float[T], foeInc = new float[T];
        bool[] foeIntangible = new bool[T], foeKillFlag = new bool[T], fc6KoPhase = new bool[T], fc6PartnerEnr = new bool[T];
        bool[] isQueenFoe = new bool[T], isAmalgamFoe = new bool[T], isTsP1Foe = new bool[T], isKdFoe = new bool[T], foeCrabRage = new bool[T];

        float sumFoeInc = 0f, aliveFoeCnt = 0f, minFoeEhp = 1e9f;
        bool queenAlive = false, amalgamAlive = false, hasTsP1 = false, tsP1Fc6Ko = false, hasTsNemesis = false;
        float tsP1Ehp = 1e9f, tsP1Enrage = 0f, nIntangFoes = 0f, nVulnFoes = 0f, crabRageCnt = 0f, sumCrabEhp = 0f;
        float amalgamEhp = 1e9f, amalgamInc = 0f, amalgamHits = 0f;
        bool amalgamKillFlag = false;

        for (int t = 0; t < T; t++)
        {
            if (!isValidFoe[t]) continue;
            int ro = t * W, bo = t * 19;
            aliveFoeCnt += 1f;
            float ehp = MathF.Max(0f, raw[ro + w.CrHp] + MathF.Max(0f, raw[ro + w.CrBlk]));
            foeEhp[t] = ehp;
            if (ehp < minFoeEhp) minFoeEhp = ehp;
            sumCrabEhp += ehp;

            float inc = btCtx[bo + 10] > 0.5f ? btCtx[bo + 8] : btCtx[bo + 7];
            foeInc[t] = inc;
            sumFoeInc += inc;
            foeKillFlag[t] = btCtx[bo + 9] > 0.5f;
            fc6KoPhase[t] = btCtx[bo + 11] > 0.5f;
            fc6PartnerEnr[t] = btCtx[bo + 12] > 0.5f;
            foeIntangible[t] = btCtx[bo + 4] > 0.5f || btCtx[bo + 13] > 0.5f;
            if (foeIntangible[t]) nIntangFoes += 1f;
            if (btCtx[bo + 6] > 0.5f) nVulnFoes += 1f;
            foeCrabRage[t] = btCtx[bo + 5] > 0.5f;
            if (foeCrabRage[t]) crabRageCnt += 1f;

            int modelId = raw[ro + w.CrModel] - w.CrEnemyOff;
            if (w.IdMQueen > 0 && modelId == w.IdMQueen) { isQueenFoe[t] = true; queenAlive = true; }
            if (w.IdMAmalgam > 0 && modelId == w.IdMAmalgam)
            {
                isAmalgamFoe[t] = true; amalgamAlive = true;
                if (ehp < amalgamEhp) amalgamEhp = ehp;
                if (inc > amalgamInc) amalgamInc = inc;
                if (foeMaxHits[t] > amalgamHits) amalgamHits = foeMaxHits[t];
                if (foeKillFlag[t]) amalgamKillFlag = true;
            }
            if (w.IdMTestSubject > 0 && modelId == w.IdMTestSubject)
            {
                float enr = btCtx[bo + 1];
                if (enr > 0.5f)
                {
                    isTsP1Foe[t] = true; hasTsP1 = true;
                    if (ehp < tsP1Ehp) tsP1Ehp = ehp;
                    if (enr > tsP1Enrage) tsP1Enrage = enr;
                    if (fc6KoPhase[t] || foeKillFlag[t]) tsP1Fc6Ko = true;
                }
                if (btCtx[bo + 3] > 0.5f) hasTsNemesis = true;
            }
            if (w.IdMKnowledgeDemon > 0 && modelId == w.IdMKnowledgeDemon) isKdFoe[t] = true;
        }

        float incEnemyDmg = hasTurnRow ? turnInc : sumFoeInc;
        float hpLossNow = hasTurnRow ? turnHpNow : MathF.Max(0f, incEnemyDmg - playerBlk);
        bool bothQa = queenAlive && amalgamAlive;
        bool allFoesIntangible = aliveFoeCnt > 0.5f && nIntangFoes >= aliveFoeCnt - 0.5f;
        bool allFoesVuln = aliveFoeCnt > 0.5f && nVulnFoes >= aliveFoeCnt - 0.5f;

        bool[] foeTriggersCrab = new bool[T];
        bool crabPartnerActive = false;
        float minCrabEhp = 1e9f;
        for (int t = 0; t < T; t++)
        {
            if (!isValidFoe[t]) continue;
            bool otherCrab = (crabRageCnt - (foeCrabRage[t] ? 1f : 0f)) > 0.5f;
            if (aliveFoeCnt >= 1.5f && (otherCrab || fc6PartnerEnr[t]))
            {
                foeTriggersCrab[t] = true;
                crabPartnerActive = true;
                if (foeEhp[t] < minCrabEhp) minCrabEhp = foeEhp[t];
            }
        }
        bool wpIsOne = wpMin < 900f && wpMin <= 1.5f;
        float nextWitherDmg = 3f * (1f + MathF.Floor(MathF.Max(0f, round - 1f) / 3f));

        bool[] isHand = new bool[T], cCanPlayArr = new bool[T], cGlowGoldArr = new bool[T];
        int[] cBitsArr = new int[T];
        float handCnt = 0f, handNonAtkCnt = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            if (raw[ro + w.CSeat] != actSeat) continue;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            cBitsArr[t] = w.CBits[cid];
            if (!inCombat || raw[ro + w.CZone] != ZoneHand) continue;
            isHand[t] = true;
            handCnt += 1f;
            if ((cBitsArr[t] & IC2_CB_ATK) == 0) handNonAtkCnt += 1f;
            int hf = raw[ro + w.CHflags];
            cCanPlayArr[t] = (hf & 1) != 0;
            cGlowGoldArr[t] = (hf & 2) != 0;
        }

        float[] cDmgVal = new float[T], cEffHits = new float[T], cBlkVal = new float[T], cBlkRankVal = new float[T], cardDrawOwn = new float[T];
        float estPlayAtkDmg = 0f, sumPlayBlk = 0f, nPlayBlkCards = 0f, nRegret = 0f, maxPlayBlk = 0f, witherDmgNow = 0f;
        bool anyPlayAtk = false, anyPlayHv = false, anyBoundInHand = false, hasStackH = false, anyPlayDraw = false, anyBlkVarInHand = false, unmovArmedFromVar = false;

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            if (raw[ro + w.CSeat] != actSeat) continue;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cb = cBitsArr[t];
            int cvo = cid * 4, tvo = t * 9;
            float handOther = isHand[t] ? MathF.Max(0f, handCnt - 1f) : 0f;
            float handNonAtkOther = isHand[t] ? MathF.Max(0f, handNonAtkCnt - ((cb & IC2_CB_ATK) != 0 ? 0f : 1f)) : 0f;

            float vDmg = tokVars[tvo + 0], vBlkAny = tokVars[tvo + 1], vBlkEx = tokVars[tvo + 2];
            float vBlkBase = tokVars[tvo + 3], vHasBlkEx = tokVars[tvo + 4], vCards = tokVars[tvo + 5], vHits = tokVars[tvo + 6];
            float effDmg1 = vDmg > 0f ? vDmg : w.CVals[cvo + 1];
            float hits = vHits > 0.5f ? vHits : ((cb & IC2_CB_FIEND_FIRE) != 0 ? MathF.Max(1f, handOther) : w.CVals[cvo + 3]);
            if ((cb & IC2_CB_MULTI_HIT_ATK) != 0 && hits < 2f) hits = 2f;
            cEffHits[t] = hits;
            cDmgVal[t] = effDmg1 * hits;

            float effBlkRaw = (cb & IC2_CB_STACK) != 0 ? (vBlkAny > 0f ? vBlkAny : discardCnt) : (vBlkAny > 0f ? vBlkAny : w.CVals[cvo + 0]);
            bool isSw = (cb & IC2_CB_SECOND_WIND) != 0, isEe = (cb & IC2_CB_EVIL_EYE) != 0, isEntr = (cb & IC2_CB_ENTRENCH) != 0;
            float blkV = isSw ? effBlkRaw * handNonAtkOther : (isEe ? effBlkRaw * (cGlowGoldArr[t] ? 2f : 1f) : (isEntr ? playerBlk : effBlkRaw));
            cBlkVal[t] = blkV;
            cBlkRankVal[t] = (cb & IC2_CB_TORIC) != 0 ? blkV * 3f : blkV;
            cardDrawOwn[t] = w.CVals[cvo + 2] > 0f ? (vCards > 0f ? vCards : w.CVals[cvo + 2]) : 0f;

            if (!isHand[t]) continue;
            bool canPlay = cCanPlayArr[t];
            if (canPlay && (cb & IC2_CB_ATK) != 0) { estPlayAtkDmg += cDmgVal[t]; anyPlayAtk = true; }
            if (canPlay && !isEntr) sumPlayBlk += blkV;
            if (canPlay && (cb & IC2_CB_GAINS_BLK) != 0 && blkV > 0.5f) nPlayBlkCards += 1f;
            if (canPlay && ((cb & IC2_CB_HIGH_VAL) != 0 || blkV >= 12f || cDmgVal[t] >= 16f)) anyPlayHv = true;
            if (w.IdAffBound > 0 && raw[ro + w.CAff] == w.IdAffBound) anyBoundInHand = true;
            if ((cb & IC2_CB_REGRET) != 0) nRegret += 1f;
            if ((cb & IC2_CB_STACK) != 0) hasStackH = true;
            if (canPlay && cardDrawOwn[t] > 0.5f) anyPlayDraw = true;

            float noUnmovBlk = MathF.Max(0f, vBlkBase + dexAmt) * (hasFrail ? 0.75f : 1f);
            if (vHasBlkEx > 0.5f && noUnmovBlk >= 2f)
            {
                anyBlkVarInHand = true;
                if (vBlkEx >= 1.5f * noUnmovBlk) unmovArmedFromVar = true;
            }
            if (canPlay && (cb & IC2_CB_GAINS_BLK) != 0 && cBlkRankVal[t] > 0.5f && !isEntr && cBlkRankVal[t] > maxPlayBlk)
                maxPlayBlk = cBlkRankVal[t];
            if ((cb & IC2_CB_WITHER) != 0)
                witherDmgNow += vDmg > 0f ? vDmg : nextWitherDmg;
        }

        float hpLossMin = hasTurnRow ? turnHpMin : MathF.Max(0f, incEnemyDmg - playerBlk - sumPlayBlk);
        bool hasChains = chainsAmt > 0.5f || anyBoundInHand;
        bool unmovArmed = unmovableAmt > 0.5f && !hasNoBlk && (anyBlkVarInHand ? unmovArmedFromVar : (playerBlk <= 0.5f || cardsTurn < unmovableAmt));

        bool[] cBoundPlay = new bool[T], cBoundKills = new bool[T];
        float[] boundScore = new float[T];
        float boundPlayCnt = 0f, maxBoundScore = -1e9f, maxBoundBlk = -1e9f, hvBoundCnt = 0f, killBoundCnt = 0f;
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            bool isBound = w.IdAffBound > 0 && raw[t * W + w.CAff] == w.IdAffBound;
            if (!(isBound && cCanPlayArr[t] && hasChains)) continue;
            cBoundPlay[t] = true;
            boundPlayCnt += 1f;
            int cb = cBitsArr[t];
            bool kills = (cb & IC2_CB_ATK) != 0 && aliveFoeCnt > 0.5f && cDmgVal[t] >= minFoeEhp - 1e-3f;
            cBoundKills[t] = kills;
            bool isHv = (cb & IC2_CB_HIGH_VAL) != 0;
            float sc = (kills ? 40f : 0f) + (isHv ? 25f : 0f) + 1.5f * cBlkRankVal[t] * (hpLossNow > 0.5f ? 2f : 1f) + cDmgVal[t];
            boundScore[t] = sc;
            if (sc > maxBoundScore) maxBoundScore = sc;
            if (cBlkRankVal[t] > maxBoundBlk) maxBoundBlk = cBlkRankVal[t];
            if (isHv) hvBoundCnt += 1f;
            if (kills) killBoundCnt += 1f;
        }

        // Branch 1: Zone.HAND (16 dims)
        bool hasRegret = nRegret > 0.5f;
        float regretEotNow = nRegret * handCnt;
        bool stackSetup = hasStackH && discardCnt >= 7.5f && drawCnt <= 3.5f && !hasNoDraw;
        float stackScale = Math.Clamp(discardCnt / 15f, 0.5f, 2f);
        bool tsP1Killable = hasTsP1 && (tsP1Fc6Ko || estPlayAtkDmg >= tsP1Ehp - 1e-3f);
        float witherAfter = witherDmgNow + nextWitherDmg;
        bool isNonAtkTurn = incEnemyDmg <= 0.5f;
        bool bothCrabsKillable = crabPartnerActive && estPlayAtkDmg >= sumCrabEhp - 1e-3f;
        bool crabLowHpRisk = hpRatio < 0.40f || hpLossNow > 0.5f;
        bool amalgamKillable = amalgamAlive && (amalgamKillFlag || estPlayAtkDmg >= amalgamEhp - 1e-3f);
        bool amalgamUrgent = bothQa && (amalgamKillable || amalgamHits >= 2.5f || amalgamInc >= 25f);
        float noDrawF = hasNoDraw ? 0f : 1f;

        Span<float> hIn = stackalloc float[16];
        Span<float> hLn = stackalloc float[16];
        float[] hHid = new float[w.HandHid];
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cb = cBitsArr[t];
            bool canPlay = cCanPlayArr[t];
            bool isAtk = (cb & IC2_CB_ATK) != 0, isSkill = (cb & IC2_CB_SKILL) != 0, isPower = (cb & IC2_CB_POWER) != 0;
            bool isBasicSd = (cb & IC2_CB_BASIC_SD) != 0, gainsBlk = (cb & IC2_CB_GAINS_BLK) != 0, isHv = (cb & IC2_CB_HIGH_VAL) != 0;
            bool isStack = (cb & IC2_CB_STACK) != 0, isExhHand = (cb & IC2_CB_EXH_HAND) != 0, isEntr = (cb & IC2_CB_ENTRENCH) != 0;
            bool isToric = (cb & IC2_CB_TORIC) != 0, isAoeAtk = (cb & IC2_CB_AOE_ATK) != 0;
            float ecost = raw[ro + w.CEcost];
            bool isBound = w.IdAffBound > 0 && raw[ro + w.CAff] == w.IdAffBound;
            bool multiBound = cBoundPlay[t] && boundPlayCnt > 1.5f;

            float f0 = isBound ? (0.5f + 0.5f * Math.Clamp(boundPlayCnt / 3f, 0f, 1f)) : 0f;
            float f1 = (multiBound && boundScore[t] >= maxBoundScore - 1e-3f) ? 1f
                : ((cBoundPlay[t] && boundPlayCnt <= 1.5f && (isHv || cBoundKills[t])) ? 0.5f : 0f);
            float f2 = (multiBound && boundScore[t] < maxBoundScore - 1e-3f)
                ? -Math.Clamp((maxBoundScore - boundScore[t]) / 25f, 0.25f, 2f) : 0f;
            bool otherHvBound = (hvBoundCnt - ((cBoundPlay[t] && isHv) ? 1f : 0f)) > 0.5f;
            bool otherKillBound = (killBoundCnt - (cBoundKills[t] ? 1f : 0f)) > 0.5f;
            bool betterLocked = (otherHvBound && !isHv) || (otherKillBound && !cBoundKills[t]) || (hpLossNow > 0.5f && cBlkRankVal[t] < maxBoundBlk - 2.5f);
            float f3 = multiBound ? (betterLocked ? -1f : 1f) : 0f;

            float f4 = hasRegret ? Math.Clamp(regretEotNow / MathF.Max(1f, playerHp), 0f, 2f) : 0f;
            float projRegretAfter = nRegret * MathF.Max(0f, handCnt - 1f + cardDrawOwn[t] * noDrawF);
            bool pureDraw = cardDrawOwn[t] > 0.5f && !isExhHand && !hasNoDraw;
            float f5 = 0f;
            if (hasRegret)
            {
                if (isExhHand) f5 = 1f;
                else if (pureDraw && projRegretAfter >= playerHp - 0.5f) f5 = -1.5f;
                else if (pureDraw && projRegretAfter > regretEotNow + 0.5f && projRegretAfter >= 0.65f * playerHp) f5 = -0.75f;
                else if (!pureDraw && canPlay && regretEotNow >= playerHp - 0.5f) f5 = 0.5f;
            }

            bool trigReshuffle = cardDrawOwn[t] > 0.5f && cardDrawOwn[t] >= drawCnt - 0.5f;
            float f6 = 0f;
            if (stackSetup)
            {
                if (isStack && anyPlayDraw) f6 = stackScale;
                else if (!isStack && trigReshuffle) f6 = -stackScale;
                else if (!isStack && cardDrawOwn[t] > 0.5f) f6 = -0.35f * stackScale;
            }

            bool isUnmovBlk = gainsBlk && cBlkRankVal[t] > 0.5f && !isEntr;
            bool isBestBlk = canPlay && cBlkRankVal[t] >= maxPlayBlk - 0.5f && maxPlayBlk > 0.5f;
            bool isWeakBlk = canPlay && cBlkRankVal[t] < maxPlayBlk - 3.5f;
            float f7 = 0f, f8 = 0f;
            if (unmovArmed && isUnmovBlk)
            {
                f7 = isBestBlk ? Math.Clamp(cBlkRankVal[t] / 15f, 0.4f, 2f) : (isWeakBlk ? -1f : 0f);
                f8 = isBestBlk ? Math.Clamp(cBlkRankVal[t] / 25f, 0.2f, 2f) : (isWeakBlk ? Math.Clamp((cBlkRankVal[t] - maxPlayBlk) / 20f, -2f, -0.2f) : 0f);
            }

            bool singleKillsTsP1 = hasTsP1 && isAtk && cDmgVal[t] >= tsP1Ehp - 1e-3f;
            float f9 = 0f;
            if (hasTsP1)
            {
                if (tsP1Killable)
                {
                    if (canPlay && isAtk) f9 = singleKillsTsP1 ? 2f : 1.5f;
                    else if (canPlay && isSkill) f9 = -0.75f;
                }
                else
                {
                    if (canPlay && isAtk) f9 = Math.Clamp(cDmgVal[t] / MathF.Max(1f, tsP1Ehp), 0.2f, 1f);
                    else if (canPlay && isSkill) f9 = -(0.5f * Math.Clamp(tsP1Enrage / 3f, 0.5f, 2f));
                }
            }
            bool singleHitAtk = isAtk && cEffHits[t] <= 1.5f;
            float f10 = 0f;
            if (allFoesIntangible)
            {
                if (singleHitAtk) f10 = (ecost >= 0.5f && hpLossNow > 0.5f) ? -1.5f : -1f;
                else if (cBlkVal[t] > 0.5f || isPower) f10 = 1f;
            }
            float f11 = 0f;
            if (hasTsNemesis)
            {
                if (allFoesIntangible)
                {
                    if (cBlkVal[t] > 0.5f || isPower || isToric || isEntr) f11 = 0.75f;
                    else if (singleHitAtk && ecost >= 1.5f) f11 = -0.75f;
                }
                else if (isAtk) f11 = 0.75f;
            }

            float unblkWither = MathF.Max(0f, witherAfter - (playerBlk + cBlkVal[t]));
            bool witherBleeds = unblkWither > 0.5f;
            bool cKillsFoe = isAtk && aliveFoeCnt > 0.5f && cDmgVal[t] >= minFoeEhp - 1e-3f;
            float f12 = 0f, f13 = 0f;
            if (wpIsOne)
            {
                if (cKillsFoe && aliveFoeCnt <= 1.5f) f12 = 1f;
                else if (isNonAtkTurn && unblkWither >= playerHp - 0.5f && witherBleeds) f12 = -2f;
                else if (isNonAtkTurn && witherBleeds && cBlkVal[t] < nextWitherDmg) f12 = -1.5f;
                else if (isNonAtkTurn && isBasicSd) f12 = -0.75f;
                else if (witherBleeds && cBlkVal[t] <= 0.5f) f12 = -0.6f;
                f13 = Math.Clamp(unblkWither / MathF.Max(1f, playerHp), 0f, 2f);
            }

            bool atkTriggersCrab = isAtk && !isAoeAtk && cDmgVal[t] >= minCrabEhp - 1e-3f;
            float f14 = 0f;
            if (crabPartnerActive && !bothCrabsKillable)
            {
                if (atkTriggersCrab && crabLowHpRisk) f14 = -1.25f;
                else if (atkTriggersCrab) f14 = -0.5f;
                else if (crabLowHpRisk && cBlkVal[t] > 0.5f) f14 = 1f;
            }
            float f15 = 0f;
            if (amalgamUrgent)
            {
                if (canPlay && isAtk) f15 = Math.Clamp(0.5f + 0.5f * (cDmgVal[t] / MathF.Max(1f, amalgamEhp)), 0.5f, 1.5f);
            }
            else if (crabPartnerActive && canPlay && isAoeAtk) f15 = 0.75f;

            hIn[0] = f0; hIn[1] = f1; hIn[2] = f2; hIn[3] = f3;
            hIn[4] = f4; hIn[5] = f5; hIn[6] = f6; hIn[7] = f7;
            hIn[8] = f8; hIn[9] = f9; hIn[10] = f10; hIn[11] = f11;
            hIn[12] = f12; hIn[13] = f13; hIn[14] = f14; hIn[15] = f15;
            float absSum = 0f;
            for (int k = 0; k < 16; k++) absSum += MathF.Abs(hIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, w.HandInW, w.HandInB, hHid, 16, w.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, w.HandOutW, tmpD, w.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // Branch 2: Living Hittable Enemy Ent.CREATURE (8 dims)
        bool queenKillable = false;
        bool[] foeKillable = new bool[T];
        for (int t = 0; t < T; t++)
        {
            if (!isValidFoe[t]) continue;
            foeKillable[t] = foeKillFlag[t] || estPlayAtkDmg >= foeEhp[t] - 1e-3f;
            if (isQueenFoe[t] && foeKillable[t]) queenKillable = true;
        }
        Span<float> cIn = stackalloc float[8];
        Span<float> cLn = stackalloc float[8];
        float[] cHid = new float[w.CreHid];
        for (int t = 0; t < T; t++)
        {
            if (!isValidFoe[t]) continue;
            bool amalgHighThreat = isAmalgamFoe[t] && (foeMaxHits[t] >= 2.5f || foeInc[t] >= 25f);
            float c0 = 0f;
            if (bothQa && isAmalgamFoe[t]) c0 = queenKillable ? -0.5f : (amalgHighThreat ? 1.5f : 1f);
            else if (bothQa && isQueenFoe[t]) c0 = queenKillable ? 1.5f : (amalgamKillable ? -1.5f : -1f);

            float c1 = 0f;
            if (bothQa && isAmalgamFoe[t])
                c1 = (foeKillable[t] ? 1f : 0f) + 0.5f * Math.Clamp(foeInc[t] / 30f, 0f, 2f) + (foeMaxHits[t] >= 2.5f ? 0.5f : 0f);
            else if (bothQa && isQueenFoe[t] && amalgamKillable && !queenKillable) c1 = -1f;

            float c2 = isTsP1Foe[t] ? (((foeKillable[t] || fc6KoPhase[t]) ? 1f : 0f) + 0.5f * (1f - Math.Clamp(foeEhp[t] / 120f, 0f, 1f))) : 0f;
            float c3 = foeIntangible[t] ? -1f : 0f;
            bool crabHaz = foeTriggersCrab[t] && !bothCrabsKillable;
            float partnerEhp = MathF.Max(0f, sumCrabEhp - foeEhp[t]);
            float c4 = crabHaz ? ((hpRatio < 0.40f || (foeKillable[t] && partnerEhp > 60f)) ? -1.5f : -(0.5f + 0.5f * Math.Clamp(partnerEhp / 150f, 0f, 1f))) : 0f;
            float c5 = isQueenFoe[t] ? (hasChains ? 1f : 0.5f) : 0f;
            float c6 = isKdFoe[t] ? (1f + Math.Clamp(disintAmt / 10f, 0f, 1f)) : 0f;
            float c7 = Math.Clamp(foeInc[t] / MathF.Max(1f, playerHp), 0f, 2f)
                * ((foeKillable[t] && !foeIntangible[t]) ? 1f : 0.35f)
                * (crabHaz ? 0.25f : 1f);

            cIn[0] = c0; cIn[1] = c1; cIn[2] = c2; cIn[3] = c3;
            cIn[4] = c4; cIn[5] = c5; cIn[6] = c6; cIn[7] = c7;
            float absSum = 0f;
            for (int k = 0; k < 8; k++) absSum += MathF.Abs(cIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(cIn, cLn);
                LinearInto(cLn, w.CreInW, w.CreInB, cHid, 8, w.CreHid);
                GeluTanhInPlace(cHid);
                LinearNoBiasInto(cHid, w.CreOutW, tmpD, w.CreHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // Branch 3: Acting-Seat Combat Ent.POTION (8 dims)
        if (inCombat)
        {
            float bossElF = (isBoss || isElite) ? 1f : 0f;
            float lethalSurvUrg = MathF.Max(turnLethalUnav, (hpLossMin >= playerHp - 0.5f && hpLossMin > 0.5f) ? 1f : 0f);
            float highBleedUrg = Math.Clamp(bossElF * ((hpRatio < 0.55f ? 1f : 0f) + Math.Clamp(hpLossMin / MathF.Max(1f, playerHp), 0f, 1f)), 0f, 2f);
            float a3BossUrg = (isBoss && actIdx >= 1.5f ? 1f : 0f) * (0.5f + (hpRatio < 0.65f ? 0.5f : 0f) + (hpLossNow > 0.5f ? 0.5f : 0f));
            float urgGate = MathF.Max(MathF.Max(lethalSurvUrg * 1.5f, highBleedUrg), a3BossUrg);

            Span<float> pIn = stackalloc float[8];
            Span<float> pLn = stackalloc float[8];
            float[] pHid = new float[w.PotHid];
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntPotion) continue;
                int ro = t * W;
                if (raw[ro + w.PotZone] != ItemZoneOwned || raw[ro + w.PotSeat] != actSeat) continue;
                int potId = Math.Clamp((int)raw[ro + w.PotId], 0, w.NPotRows - 1);
                if (potId <= 0) continue;
                float potUsable = (raw[ro + w.PotFlags] & 1) != 0 ? 1f : 0f;
                int po = potId * 8, bo = t * 19;
                float potDmg = w.PotVals[po + 0], potIsAoe = w.PotVals[po + 1], potIsCgen = w.PotVals[po + 2], potIsVuln = w.PotVals[po + 3];
                float potIsSpeed = w.PotVals[po + 4], potIsDup = w.PotVals[po + 5], potIsAmber = w.PotVals[po + 6], potIsFairy = w.PotVals[po + 7];
                float pcDkill = btCtx[bo + 14], pcLen = btCtx[bo + 15], pcSl = btCtx[bo + 16], pcRl = btCtx[bo + 17], pcXt = btCtx[bo + 18];

                bool potDmgKills = potDmg > 0.5f && (
                    (aliveFoeCnt > 0.5f && potDmg >= minFoeEhp - 1e-3f)
                    || (aliveFoeCnt > 0.5f && minFoeEhp <= estPlayAtkDmg + potDmg + 1e-3f && minFoeEhp > estPlayAtkDmg + 0.5f)
                    || pcDkill > 0.5f || pcLen > 0.5f);
                float isV2Pot = (potDmg > 0.5f || potIsCgen > 0.5f || potIsVuln > 0.5f || potIsSpeed > 0.5f || potIsDup > 0.5f || potIsAmber > 0.5f || pcXt > 0.5f) ? 1f : 0f;

                pIn[0] = potUsable * (potDmg > 0.5f ? 1f : 0f) * ((potDmgKills ? 1.5f : 0f) + 0.5f * potIsAoe * (aliveFoeCnt >= 1.5f ? 1f : 0f) + 0.5f * urgGate) * (allFoesIntangible ? 0f : 1f);
                pIn[1] = potUsable * potIsCgen * MathF.Max(urgGate, 0.5f * bossElF * (round <= 4.5f ? 1f : 0f));
                pIn[2] = potUsable * potIsVuln * (allFoesVuln ? 0f : 1f) * ((anyPlayAtk ? 0.5f : 0f) + 0.5f * Math.Clamp(estPlayAtkDmg / 25f, 0f, 1.5f)) * MathF.Max(urgGate, bossElF);
                pIn[3] = potUsable * potIsSpeed * (0.5f * Math.Clamp(nPlayBlkCards / 2f, 0f, 1.5f) + 0.5f * Math.Clamp(hpLossNow / 15f, 0f, 1.5f)) * MathF.Max(urgGate, hpLossMin > 0.5f ? 1f : 0f);
                pIn[4] = potUsable * potIsDup * ((anyPlayHv ? 0.5f : 0f) + 0.5f * MathF.Max(urgGate, bossElF));
                pIn[5] = potUsable * MathF.Max(potIsAmber, pcXt) * (1f + (hpRatio < 0.65f ? 0.5f : 0f) + lethalSurvUrg + 0.5f * bossElF);
                pIn[6] = potUsable * (1f - potIsFairy) * MathF.Max(MathF.Max(pcSl, pcDkill), MathF.Max(lethalSurvUrg * MathF.Max(isV2Pot, pcRl > 0.5f ? 1f : 0f), potDmgKills ? 1f : 0f));
                pIn[7] = potUsable * (1f - potIsFairy) * isV2Pot * urgGate;

                float absSum = 0f;
                for (int k = 0; k < 8; k++) absSum += MathF.Abs(pIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(pIn, pLn);
                    LinearInto(pLn, w.PotInW, w.PotInB, pHid, 8, w.PotHid);
                    GeluTanhInPlace(pHid);
                    LinearNoBiasInto(pHid, w.PotOutW, tmpD, w.PotHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }

        // Branch 4: Non-Combat Ent.OPTION (REST) & Combat Zone.CHOICE (8 dims)
        bool hasDisintChoice = false, hasSurvBlkChoice = false;
        bool isParadoxOrDisc = (w.IdPrParadox > 0 && promptId == w.IdPrParadox)
            || (w.IdPrChoose > 0 && promptId == w.IdPrChoose)
            || kindSub == 12;
        if (inCombat && kind == KindCardSelect)
        {
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntCard) continue;
                int ro = t * W;
                if (raw[ro + w.CSeat] != actSeat || raw[ro + w.CZone] != ZoneChoice) continue;
                if ((cBitsArr[t] & IC2_CB_DISINT_CARD) != 0) hasDisintChoice = true;
            }
            if (isParadoxOrDisc && !hasDisintChoice)
            {
                for (int t = 0; t < T; t++)
                {
                    if (types[t] != EntCard) continue;
                    int ro = t * W;
                    if (raw[ro + w.CSeat] != actSeat || raw[ro + w.CZone] != ZoneChoice) continue;
                    if ((cBitsArr[t] & IC2_CB_SURV_BLK) != 0 || cBlkVal[t] >= 10f) hasSurvBlkChoice = true;
                }
            }
        }

        bool preBossFloor = (totalFloor >= 13.5f && totalFloor <= 16.5f)
            || (totalFloor >= 30.5f && totalFloor <= 34.5f)
            || (totalFloor >= 44.5f && totalFloor <= 47.5f)
            || (mapRows > 0.5f && curRow >= 0f && (mapRows - curRow) <= 3.5f);
        float hpLt60 = hpRatio < 0.60f ? 1f : 0f;
        float hpLt45 = hpRatio < 0.45f ? 1f : 0f;
        float hpDef60 = Math.Clamp((0.65f - hpRatio) / 0.35f, 0f, 1.5f);
        float preBossF = preBossFloor ? 1f : 0f;
        float a3PreBoss = totalFloor >= 44.5f ? 1f : 0f;
        bool heavyInc = hpLossNow >= 10f || (hpLossNow > 0.5f && hpRatio < 0.55f) || incEnemyDmg >= 20f;
        bool hasExistingDisint = disintAmt >= 1f;

        Span<float> oIn = stackalloc float[8];
        Span<float> oLn = stackalloc float[8];
        float[] oHid = new float[w.OptHid];
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            bool isRestOpt = tp == EntOption && !inCombat && kind == KindRest && raw[ro + w.OptKind] == 2;
            int restKey = isRestOpt ? (raw[ro + w.OptKey] - w.RestOptOff) : -1;
            bool isRestHeal = isRestOpt && w.IdRestHeal > 0 && restKey == w.IdRestHeal;
            bool isRestSmith = isRestOpt && w.IdRestSmith > 0 && restKey == w.IdRestSmith;
            bool isRestHs = isRestHeal || isRestSmith;

            bool isChoice = tp == EntCard && raw[ro + w.CSeat] == actSeat && raw[ro + w.CZone] == ZoneChoice && inCombat && kind == KindCardSelect;
            bool isKdChoice = isChoice && hasDisintChoice;
            bool isDiscChoice = isChoice && isParadoxOrDisc && !hasDisintChoice;

            if (!isRestHs && !isDiscChoice && !isKdChoice) continue;

            float restSign = isRestHeal ? 1f : (isRestSmith ? -1f : 0f);
            float o0 = restSign * (0.75f * hpLt60 + 0.75f * hpLt45) * (1f + 0.5f * preBossF);
            float o1 = restSign * preBossF * hpDef60 * (1f + 0.5f * a3PreBoss);
            float o2 = isRestHeal ? (1f - hpRatio) : (isRestSmith ? (hpRatio < 0.65f ? -(1f - hpRatio) : hpRatio - 0.65f) : 0f);

            int cb = isChoice ? cBitsArr[t] : 0;
            bool isImpUnm = (cb & IC2_CB_IMPERV_UNMOV) != 0;
            bool isPower = (cb & IC2_CB_POWER) != 0;
            bool isSurvBlk = (cb & IC2_CB_SURV_BLK) != 0 || cBlkVal[t] >= 10f;
            float o3 = 0f;
            if (isDiscChoice && heavyInc)
            {
                if (isImpUnm) o3 = 1.5f;
                else if (isSurvBlk) o3 = 1f;
                else if (isPower && !isImpUnm && hasSurvBlkChoice) o3 = -0.75f;
            }
            float o4 = 0f;
            if (isDiscChoice && hpLossNow > 0.5f)
            {
                o4 = (isImpUnm && isPower)
                    ? 0.75f * Math.Clamp(incEnemyDmg / MathF.Max(1f, hpLossNow), 0f, 1.5f)
                    : Math.Clamp(cBlkVal[t] / MathF.Max(1f, hpLossNow), 0f, 2f);
            }

            bool isDisintC = (cb & IC2_CB_DISINT_CARD) != 0;
            bool isKdAlt = (cb & IC2_CB_KD_ALT_CURSE) != 0;
            float vDisint = tokVars[t * 9 + 7];
            float newDisint = vDisint > 0.5f ? vDisint : 6f;
            float projDisint = disintAmt + newDisint;
            float o5 = 0f, o6 = 0f;
            if (isKdChoice && isDisintC)
            {
                if (hasExistingDisint && (projDisint >= 12f || hpRatio < 0.70f)) o5 = -1.5f;
                else if (hasExistingDisint) o5 = -1f;
                else if (hpRatio < 0.65f) o5 = -0.4f;
                o6 = Math.Clamp(projDisint / (MathF.Max(1f, playerHp) * 0.25f), 0f, 2f);
            }
            else if (isKdChoice && isKdAlt)
            {
                if (hasExistingDisint) o5 = 1f;
                o6 = -Math.Clamp(disintAmt / 10f, 0f, 1.5f);
            }

            float semAbs = MathF.Abs(o0) + MathF.Abs(o1) + MathF.Abs(o2) + MathF.Abs(o3) + MathF.Abs(o4) + MathF.Abs(o5) + MathF.Abs(o6);
            if (semAbs <= 0f) continue;

            oIn[0] = o0; oIn[1] = o1; oIn[2] = o2; oIn[3] = o3;
            oIn[4] = o4; oIn[5] = o5; oIn[6] = o6;
            oIn[7] = isRestHs ? 1f : (isKdChoice ? -1f : -0.5f);
            LayerNormNoAffine(oIn, oLn);
            LinearInto(oLn, w.OptInW, w.OptInB, oHid, 8, w.OptHid);
            GeluTanhInPlace(oHid);
            LinearNoBiasInto(oHid, w.OptOutW, tmpD, w.OptHid, d);
            AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
        }
    }
}
