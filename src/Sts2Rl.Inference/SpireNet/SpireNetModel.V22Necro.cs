using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class NecroControlV1Data
{
    public int NCardRows, NVarRows, NPromptRows;
    public int IdPwDoom, IdPwNeurosurge, IdPwArtifact, IdPwShroud, IdPwDevourLife, IdPwHaunt, IdPwReaperForm, IdPwLethality, IdPwPagestorm;
    public int IdPwEnrage, IdPwWithering, IdPwMinion, IdPwSicEm, IdPwOblivion, IdRelChemX, IdItAttack, IdItDeathblow;
    public int OstyModelVal, QueenModelVal, AmalgamModelVal;
    public int GInCombat, GRound, DecActSeat, DecPrompt;
    public int SSeat, SHp, SBlock, SEnergy;
    public int CZone, CSeat, CCnt, CId, CUpg, CEcost, CKw, CHflags;
    public int CrKind, CrSeat, CrModel, CrHp, CrMaxHp, CrBlock, CrAlive, CrHit;
    public int PwPid, PwAmt, InType, InHits, VVid, VShown, VFlags, VTgt;
    public int RSeat, RZone, RRid, RFlags;
    public bool HasTurn, HasTc6, HasFc6;
    public int TuInc, Tc6Unpow, Fc6Flo, Fc6Fhi;
    public int HandHid, CreHid, ChoiceHid;

    public required float[] CardStatic;    // [NCardRows * 16]
    public required byte[] CardRoles;      // [NCardRows * 13]
    public required float[] VarSlots;      // [NVarRows * 4]
    public required byte[] PromptIsRemove; // [NPromptRows]
    public required byte[] PromptIsRetrieve; // [NPromptRows]
    public required int[] InDmgSlots;      // [4]

    public required float[] HandInW, HandInB, HandOutW;
    public required float[] CreInW, CreInB, CreOutW;
    public required float[] ChoiceInW, ChoiceInB, ChoiceOutW;
}

internal sealed class NecroControlV2Data
{
    public int NCardRows, NVarRows;
    public int IdPwLethality, IdPwSlippery, IdPwIntangible, IdPwDisintegration, IdPwConstrict, IdPwSandpit;
    public int IdPwDoom, IdPwArtifact, IdPwReaperForm, IdPwShroud, IdRelChemX, IdItAttack, IdItDeathblow;
    public int OstyModelVal;
    public int GInCombat, GRound, DecActSeat;
    public int SSeat, SHp, SBlock, SEnergy, SAtksPlayed;
    public int CZone, CSeat, CCnt, CId, CUpg, CEcost, CCflags, CKw, CHflags;
    public int CrKind, CrSeat, CrModel, CrHp, CrMaxHp, CrBlock, CrAlive, CrHit;
    public int PwPid, PwAmt, InType, InHits, VVid, VShown, VFlags, VTgt;
    public int RSeat, RZone, RRid, RFlags;
    public bool HasTc6;
    public int Tc6Unpow;
    public int HandHid, CreHid;

    public required float[] CardStatic; // [NCardRows * 14]
    public required byte[] CardRoles;   // [NCardRows * 12]
    public required float[] VarSlots;   // [NVarRows * 6]
    public required int[] InDmgSlots;   // [4]

    public required float[] HandInW, HandInB, HandOutW;
    public required float[] CreInW, CreInB, CreOutW;
}

public sealed partial class SpireNetModel
{
    private const int NC_KW_ETHEREAL = 1 << 1;
    private const int NC_KW_UNPLAYABLE = 1 << 3;
    private const int NC_KW_RETAIN = 1 << 4;
    private const int NC_VAR_FLAG_ENCHANTMENT = 4;
    private const int NC_COST_FLAG_X = 1;
    private const int NC_CRE_KIND_PET = 2;

    private static NecroControlV1Data LoadNecroControlV1(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, int[]> decI32,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.GetProperty(k).GetBoolean();
        float[] T(string k) => tensors[k].Data;

        return new NecroControlV1Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            NVarRows = Gi(j, "n_var_rows"),
            NPromptRows = Gi(j, "n_prompt_rows"),
            IdPwDoom = Gi(j, "id_pw_doom"),
            IdPwNeurosurge = Gi(j, "id_pw_neurosurge"),
            IdPwArtifact = Gi(j, "id_pw_artifact"),
            IdPwShroud = Gi(j, "id_pw_shroud"),
            IdPwDevourLife = Gi(j, "id_pw_devour_life"),
            IdPwHaunt = Gi(j, "id_pw_haunt"),
            IdPwReaperForm = Gi(j, "id_pw_reaper_form"),
            IdPwLethality = Gi(j, "id_pw_lethality"),
            IdPwPagestorm = Gi(j, "id_pw_pagestorm"),
            IdPwEnrage = Gi(j, "id_pw_enrage"),
            IdPwWithering = Gi(j, "id_pw_withering"),
            IdPwMinion = Gi(j, "id_pw_minion"),
            IdPwSicEm = Gi(j, "id_pw_sic_em"),
            IdPwOblivion = Gi(j, "id_pw_oblivion"),
            IdRelChemX = Gi(j, "id_rel_chem_x"),
            IdItAttack = Gi(j, "id_it_attack"),
            IdItDeathblow = Gi(j, "id_it_deathblow"),
            OstyModelVal = Gi(j, "osty_model_val"),
            QueenModelVal = Gi(j, "queen_model_val"),
            AmalgamModelVal = Gi(j, "amalgam_model_val"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            DecActSeat = Gi(j, "dec_act_seat"),
            DecPrompt = Gi(j, "dec_prompt"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SBlock = Gi(j, "s_block"),
            SEnergy = Gi(j, "s_energy"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CCnt = Gi(j, "c_cnt"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CKw = Gi(j, "c_kw"),
            CHflags = Gi(j, "c_hflags"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrMaxHp = Gi(j, "cr_maxhp"),
            CrBlock = Gi(j, "cr_block"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            InType = Gi(j, "in_type"),
            InHits = Gi(j, "in_hits"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            RSeat = Gi(j, "r_seat"),
            RZone = Gi(j, "r_zone"),
            RRid = Gi(j, "r_rid"),
            RFlags = Gi(j, "r_flags"),
            HasTurn = Gb(j, "has_turn"),
            HasTc6 = Gb(j, "has_tc6"),
            HasFc6 = Gb(j, "has_fc6"),
            TuInc = Gi(j, "tu_inc"),
            Tc6Unpow = Gi(j, "tc6_unpow"),
            Fc6Flo = Gi(j, "fc6_flo"),
            Fc6Fhi = Gi(j, "fc6_fhi"),
            HandHid = tensors["necro_control_v1.hand_in.weight"].Shape[0],
            CreHid = tensors["necro_control_v1.cre_in.weight"].Shape[0],
            ChoiceHid = tensors["necro_control_v1.choice_in.weight"].Shape[0],
            CardStatic = decF32["nc1.card_static"],
            CardRoles = decU8["nc1.card_roles"],
            VarSlots = decF32["nc1.var_slots"],
            PromptIsRemove = decU8["nc1.prompt_is_remove"],
            PromptIsRetrieve = decU8["nc1.prompt_is_retrieve"],
            InDmgSlots = decI32["nc1.in_dmg_slots"],
            HandInW = T("necro_control_v1.hand_in.weight"),
            HandInB = T("necro_control_v1.hand_in.bias"),
            HandOutW = T("necro_control_v1.hand_out.weight"),
            CreInW = T("necro_control_v1.cre_in.weight"),
            CreInB = T("necro_control_v1.cre_in.bias"),
            CreOutW = T("necro_control_v1.cre_out.weight"),
            ChoiceInW = T("necro_control_v1.choice_in.weight"),
            ChoiceInB = T("necro_control_v1.choice_in.bias"),
            ChoiceOutW = T("necro_control_v1.choice_out.weight"),
        };
    }

    private static NecroControlV2Data LoadNecroControlV2(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, int[]> decI32,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.GetProperty(k).GetBoolean();
        float[] T(string k) => tensors[k].Data;

        return new NecroControlV2Data
        {
            NCardRows = Gi(j, "n_card_rows"),
            NVarRows = Gi(j, "n_var_rows"),
            IdPwLethality = Gi(j, "id_pw_lethality"),
            IdPwSlippery = Gi(j, "id_pw_slippery"),
            IdPwIntangible = Gi(j, "id_pw_intangible"),
            IdPwDisintegration = Gi(j, "id_pw_disintegration"),
            IdPwConstrict = Gi(j, "id_pw_constrict"),
            IdPwSandpit = Gi(j, "id_pw_sandpit"),
            IdPwDoom = Gi(j, "id_pw_doom"),
            IdPwArtifact = Gi(j, "id_pw_artifact"),
            IdPwReaperForm = Gi(j, "id_pw_reaper_form"),
            IdPwShroud = Gi(j, "id_pw_shroud"),
            IdRelChemX = Gi(j, "id_rel_chem_x"),
            IdItAttack = Gi(j, "id_it_attack"),
            IdItDeathblow = Gi(j, "id_it_deathblow"),
            OstyModelVal = Gi(j, "osty_model_val"),
            GInCombat = Gi(j, "g_in_combat"),
            GRound = Gi(j, "g_round"),
            DecActSeat = Gi(j, "dec_act_seat"),
            SSeat = Gi(j, "s_seat"),
            SHp = Gi(j, "s_hp"),
            SBlock = Gi(j, "s_block"),
            SEnergy = Gi(j, "s_energy"),
            SAtksPlayed = Gi(j, "s_atks_played"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CCnt = Gi(j, "c_cnt"),
            CId = Gi(j, "c_id"),
            CUpg = Gi(j, "c_upg"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CKw = Gi(j, "c_kw"),
            CHflags = Gi(j, "c_hflags"),
            CrKind = Gi(j, "cr_kind"),
            CrSeat = Gi(j, "cr_seat"),
            CrModel = Gi(j, "cr_model"),
            CrHp = Gi(j, "cr_hp"),
            CrMaxHp = Gi(j, "cr_maxhp"),
            CrBlock = Gi(j, "cr_block"),
            CrAlive = Gi(j, "cr_alive"),
            CrHit = Gi(j, "cr_hit"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            InType = Gi(j, "in_type"),
            InHits = Gi(j, "in_hits"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            RSeat = Gi(j, "r_seat"),
            RZone = Gi(j, "r_zone"),
            RRid = Gi(j, "r_rid"),
            RFlags = Gi(j, "r_flags"),
            HasTc6 = Gb(j, "has_tc6"),
            Tc6Unpow = Gi(j, "tc6_unpow"),
            HandHid = tensors["necro_control_v2.hand_in.weight"].Shape[0],
            CreHid = tensors["necro_control_v2.cre_in.weight"].Shape[0],
            CardStatic = decF32["nc2.card_static"],
            CardRoles = decU8["nc2.card_roles"],
            VarSlots = decF32["nc2.var_slots"],
            InDmgSlots = decI32["nc2.in_dmg_slots"],
            HandInW = T("necro_control_v2.hand_in.weight"),
            HandInB = T("necro_control_v2.hand_in.bias"),
            HandOutW = T("necro_control_v2.hand_out.weight"),
            CreInW = T("necro_control_v2.cre_in.weight"),
            CreInB = T("necro_control_v2.cre_in.bias"),
            CreOutW = T("necro_control_v2.cre_out.weight"),
        };
    }

    private void ApplyNecroControlV1PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, int a0, float[] tmpD)
    {
        NecroControlV1Data w = _necroControlV1!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        bool inCombat = false;
        float round = 0f;
        int actSeat = 0, promptId = 0;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                if (raw[ro + w.GInCombat] == 1) inCombat = true;
                round += MathF.Max(1f, raw[ro + w.GRound]);
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
                promptId += Math.Clamp((int)raw[ro + w.DecPrompt], 0, w.NPromptRows - 1);
            }
        }
        round = MathF.Max(1f, round);
        promptId = Math.Clamp(promptId, 0, w.NPromptRows - 1);
        float inCombatF = inCombat ? 1f : 0f;
        float nextWitherDmg = 3f * (1f + MathF.Floor(MathF.Max(0f, round - 1f) / 3f));
        float promptRem = w.PromptIsRemove[promptId] != 0 ? 1f : 0f;
        float promptRet = w.PromptIsRetrieve[promptId] != 0 ? 1f : 0f;

        float seatHp = 0f, seatBlk = 0f, seatEnergy = 0f;
        bool hasChemX = false;
        bool[] isActPlayer = new bool[T], isOstyPet = new bool[T], isOstyAliveTok = new bool[T], isLivingFoe = new bool[T];
        bool[] isQueen = new bool[T];
        bool queenAlive = false;
        float ostyHp = 0f, ostyMaxHp = 0f;
        bool ostyAlive = false;

        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat && raw[ro + w.SSeat] == actSeat)
            {
                seatHp += MathF.Max(0f, raw[ro + w.SHp]);
                seatBlk += MathF.Max(0f, raw[ro + w.SBlock]);
                seatEnergy += MathF.Max(0f, raw[ro + w.SEnergy]);
            }
            else if (tp == EntRelic && raw[ro + w.RZone] == ItemZoneOwned && raw[ro + w.RSeat] == actSeat
                     && (raw[ro + w.RFlags] & RelicFlagUsedUp) == 0 && w.IdRelChemX > 0 && raw[ro + w.RRid] == w.IdRelChemX)
            {
                hasChemX = true;
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + w.CrKind];
                int cs = raw[ro + w.CrSeat];
                int cm = raw[ro + w.CrModel];
                float hp = MathF.Max(0f, raw[ro + w.CrHp]);
                float mhp = MathF.Max(0f, raw[ro + w.CrMaxHp]);
                bool alive = raw[ro + w.CrAlive] == 1;
                bool hit = raw[ro + w.CrHit] == 1;

                if (ck == CreatureKindPlayer && cs == actSeat) isActPlayer[t] = true;
                else if (ck == NC_CRE_KIND_PET && cs == actSeat && (w.OstyModelVal <= 0 || cm == w.OstyModelVal))
                {
                    isOstyPet[t] = true;
                    if (alive && hp > 0f)
                    {
                        isOstyAliveTok[t] = true;
                        ostyAlive = true;
                        ostyHp += hp;
                        ostyMaxHp += mhp;
                    }
                }
                else if (ck == CreatureKindEnemy && alive && hit && hp > 0f)
                {
                    isLivingFoe[t] = true;
                    if (w.QueenModelVal > 0 && cm == w.QueenModelVal) { isQueen[t] = true; queenAlive = true; }
                }
            }
        }
        float seatHpSafe = MathF.Max(1f, seatHp);
        float effX = seatEnergy + (hasChemX ? 2f : 0f);
        float ostyAliveF = ostyAlive ? 1f : 0f;
        float ostyMissing = MathF.Max(0f, ostyMaxHp - ostyHp);

        bool[] isAmalgamEnrages = new bool[T];
        if (queenAlive && w.AmalgamModelVal > 0)
        {
            for (int t = 0; t < T; t++)
                if (isLivingFoe[t] && raw[t * W + w.CrModel] == w.AmalgamModelVal) isAmalgamEnrages[t] = true;
        }

        // 3. Powers, Intents, TURN, TURN_CALC6, FOE_CALC6 (scan kids k0..v0 and tokens 0..T)
        float pDoom = 0f, pNeuro = 0f, pArt = 0f, pShroud = 0f, pDevour = 0f, pHaunt = 0f, pReaper = 0f;
        float[] eDoom = new float[T], eArt = new float[T], eEnrage = new float[T], eSicEm = new float[T], eObliv = new float[T];
        float[] eWpRaw = new float[T], eInc = new float[T];
        Array.Fill(eWpRaw, 999f);
        float turnInc = 0f, tc6Unpow = 0f;
        bool[] fc6DoomLethal = new bool[T];
        int dmgCol = w.InDmgSlots[Math.Clamp(actSeat, 0, 3)];

        void AccumPowInt(int rStart, int rEnd)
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
                        if (pid == w.IdPwDoom) pDoom += amt;
                        if (pid == w.IdPwNeurosurge) pNeuro += amt;
                        if (pid == w.IdPwArtifact) pArt += amt;
                        if (pid == w.IdPwShroud) pShroud += amt;
                        if (pid == w.IdPwDevourLife) pDevour += amt;
                        if (pid == w.IdPwHaunt) pHaunt += amt;
                        if (pid == w.IdPwReaperForm) pReaper += amt;
                    }
                    if (isLivingFoe[own])
                    {
                        if (pid == w.IdPwDoom) eDoom[own] += amt;
                        if (pid == w.IdPwArtifact) eArt[own] += amt;
                        if (pid == w.IdPwEnrage) eEnrage[own] += amt;
                        if (pid == w.IdPwSicEm) eSicEm[own] += amt;
                        if (pid == w.IdPwOblivion) eObliv[own] += amt;
                        if (pid == w.IdPwWithering && amt > 0f && amt < eWpRaw[own]) eWpRaw[own] = amt;
                    }
                }
                else if (et == EntIntent && isLivingFoe[own])
                {
                    int it = raw[ro + w.InType];
                    float idmg = MathF.Max(0f, raw[ro + dmgCol]);
                    float ihits = MathF.Max(1f, raw[ro + w.InHits]);
                    if (idmg > 0f || (w.IdItAttack > 0 && it == w.IdItAttack) || (w.IdItDeathblow > 0 && it == w.IdItDeathblow))
                        eInc[own] += idmg * ihits;
                }
            }
        }
        if (v0 > k0) AccumPowInt(k0, v0);
        AccumPowInt(0, T);

        for (int r = k0; r < v0; r++)
        {
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int et = types[r], ro = r * W;
            if (w.HasTurn && et == EntTurn && isActPlayer[own]) turnInc += MathF.Max(0f, raw[ro + w.TuInc]);
            else if (w.HasTc6 && et == EntTurnCalc6 && isActPlayer[own]) tc6Unpow += MathF.Max(0f, raw[ro + w.Tc6Unpow]);
            else if (w.HasFc6 && et == EntFoeCalc6 && isLivingFoe[own])
            {
                int fl = (raw[ro + w.Fc6Flo] & 0x7FFF) | ((raw[ro + w.Fc6Fhi] & 0x7FFF) << 15);
                if ((fl & 2048) != 0) fc6DoomLethal[own] = true;
            }
        }

        // 4. Live Ent.VAR values per card token: [dmg, blk, summon, doom] via amax
        float[] cVar = new float[T * 4];
        void AccumVars(int rStart, int rEnd)
        {
            for (int r = rStart; r < rEnd; r++)
            {
                if (types[r] != EntVar) continue;
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T) continue;
                int ro = r * W;
                if ((raw[ro + w.VFlags] & NC_VAR_FLAG_ENCHANTMENT) != 0 || raw[ro + w.VTgt] >= 0) continue;
                int vid = Math.Clamp((int)raw[ro + w.VVid], 0, w.NVarRows - 1);
                float vsh = MathF.Max(0f, raw[ro + w.VShown]);
                int vo = vid * 4, co = own * 4;
                for (int k = 0; k < 4; k++)
                {
                    float val = w.VarSlots[vo + k] * vsh;
                    if (val > cVar[co + k]) cVar[co + k] = val;
                }
            }
        }
        if (a0 > v0) AccumVars(v0, a0);
        AccumVars(0, T);

        // 5. Card pass 1: piles & economy
        bool[] isHand = new bool[T], isChoice = new bool[T], isHandPlay = new bool[T];
        float soulsHand = 0f, soulsDraw = 0f, soulsDisc = 0f, soulsExh = 0f;
        bool hasSoulStorm = false, hasEthPayoffHand = false, anyUnplayEnergy = false;
        float ethHand = 0f, ethExh = 0f, witherEotDmg = 0f;
        float nPlayHand = 0f, nPlayOstyAtk = 0f;
        bool hasPlaySac = false, hasPlayBs = false, hasPlayOstyScaled = false;

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard || !inCombat) continue;
            int ro = t * W;
            if (raw[ro + w.CSeat] != actSeat) continue;
            int zone = raw[ro + w.CZone];
            float cnt = MathF.Max(1f, raw[ro + w.CCnt]);
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cso = cid * 16, cro = cid * 13;
            bool isSoul = w.CardRoles[cro + 1] != 0;
            bool isWither = w.CardRoles[cro + 0] != 0;
            bool isEth = (raw[ro + w.CKw] & NC_KW_ETHEREAL) != 0;

            if (zone == ZoneHand)
            {
                isHand[t] = true;
                bool canPlay = (raw[ro + w.CHflags] & 1) != 0;
                isHandPlay[t] = canPlay;
                if (isSoul) soulsHand += cnt;
                if (isEth) ethHand += cnt;
                if (w.CardRoles[cro + 3] != 0) hasSoulStorm = true;
                if (w.CardRoles[cro + 4] != 0) hasEthPayoffHand = true;
                float ecost = raw[ro + w.CEcost];
                if (!canPlay && ecost > seatEnergy && ecost >= 0f) anyUnplayEnergy = true;
                if (isWither)
                {
                    float ld = cVar[t * 4 + 0];
                    witherEotDmg += (ld > 0.5f ? ld : nextWitherDmg) * cnt;
                }
                if (canPlay)
                {
                    nPlayHand += 1f;
                    if (w.CardStatic[cso + 3] > 0.5f) nPlayOstyAtk += 1f;
                    if (w.CardStatic[cso + 1] > 0.5f) hasPlaySac = true;
                    if (w.CardStatic[cso + 2] > 0.5f) hasPlayBs = true;
                    if (w.CardStatic[cso + 4] > 0.5f) hasPlayOstyScaled = true;
                }
            }
            else if (zone == ZoneDraw)
            {
                if (isSoul) soulsDraw += cnt;
                if (w.CardRoles[cro + 3] != 0) hasSoulStorm = true;
            }
            else if (zone == ZoneDiscard)
            {
                if (isSoul) soulsDisc += cnt;
                if (w.CardRoles[cro + 3] != 0) hasSoulStorm = true;
            }
            else if (zone == ZoneExhaust)
            {
                if (isSoul) soulsExh += cnt;
                if (isEth) ethExh += cnt;
            }
            else if (zone == ZoneChoice)
            {
                isChoice[t] = true;
            }
        }
        float soulsTotal = soulsHand + soulsDraw + soulsDisc + soulsExh;
        float hasSoulStormF = hasSoulStorm ? 1f : 0f;
        float hasPlayKillerF = (hasPlaySac || hasPlayBs) ? 1f : 0f;

        // 6. Powered vs Unpowered/Wither Bypass Math
        float unpowInc = MathF.Max(tc6Unpow, witherEotDmg) * inCombatF;
        float intentPow = 0f;
        for (int t = 0; t < T; t++) if (isLivingFoe[t]) intentPow += eInc[t];
        float powInc = (intentPow > 0f ? intentPow : MathF.Max(0f, turnInc - unpowInc)) * inCombatF;
        float blkAfterUnpow = MathF.Max(0f, seatBlk - unpowInc);
        float unpowHpLoss = MathF.Max(0f, unpowInc - seatBlk);
        float powAfterBlk = MathF.Max(0f, powInc - blkAfterUnpow);
        float ostySoak = MathF.Min(ostyHp, powAfterBlk);
        float ostyExcess = MathF.Max(0f, powAfterBlk - ostyHp);
        float hpLossKeepOsty = unpowHpLoss + ostyExcess;
        float unpowHitsPlayer = unpowHpLoss > 0f ? 1f : 0f;

        // 7. Enemy Doom / Artifact / Boss Summaries
        float nFoes = 0f, nArtFoes = 0f, maxFoeDoom = 0f, minDoomGap = 1e9f, wpMin = 999f, foeEnrageSum = 0f;
        bool anyFoeDoomed = false, timesUpLethal = false;
        bool[] foeAlreadyDoomed = new bool[T], foeHasArt = new bool[T];
        for (int t = 0; t < T; t++)
        {
            if (!isLivingFoe[t]) continue;
            int ro = t * W;
            float hp = MathF.Max(0f, raw[ro + w.CrHp]);
            float blk = MathF.Max(0f, raw[ro + w.CrBlock]);
            nFoes += 1f;
            bool doomed = eDoom[t] > 0f && eDoom[t] >= hp;
            foeAlreadyDoomed[t] = doomed;
            if (doomed) anyFoeDoomed = true;
            bool art = eArt[t] > 0.5f;
            foeHasArt[t] = art;
            if (art) nArtFoes += 1f;
            if (eDoom[t] > maxFoeDoom) maxFoeDoom = eDoom[t];
            if (!doomed && !art)
            {
                float gap = MathF.Max(1f, hp - eDoom[t]);
                if (gap < minDoomGap) minDoomGap = gap;
            }
            if (eDoom[t] > 0f && eDoom[t] >= hp + blk) timesUpLethal = true;
            if (eWpRaw[t] < 900f && eWpRaw[t] < wpMin) wpMin = eWpRaw[t];
            foeEnrageSum += eEnrage[t];
        }
        bool allFoesArt = nFoes > 0.5f && nArtFoes >= nFoes - 0.5f;
        bool anyFoeArt = nArtFoes > 0.5f;
        bool hasWp = wpMin < 900f;
        float wpIsOne = (hasWp && wpMin <= 1.5f) ? 1f : 0f;
        float wpProx = hasWp ? Math.Clamp(7f - wpMin, 0f, 6f) / 6f : 0f;

        // 8. Precompute per-card Doom for hand sequencing & creature summary
        float[] cardDoom = new float[T];
        bool hasPlayDoom = false, hasUnarmedDd = false, hasPlayTimesUp = false;
        float maxPlayDoom = 0f;
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cso = cid * 16, cro = cid * 13;
            bool upg = raw[ro + w.CUpg] > 0;
            float liveDmg = cVar[t * 4 + 0], liveDoom = cVar[t * 4 + 3];
            float doomBase = upg ? w.CardStatic[cso + 10] : w.CardStatic[cso + 9];
            float noEscEst = doomBase + 5f * MathF.Floor(maxFoeDoom / 10f);
            float oblivEst = doomBase * MathF.Max(1f, nPlayHand - 1f);
            float blightEst = liveDmg > 0.5f ? liveDmg : (upg ? 10f : 8f);
            float reaperEst = (w.CardStatic[cso + 12] > 0.5f && pReaper > 0.5f) ? liveDmg * pReaper : 0f;

            float cd = w.CardRoles[cro + 8] != 0 ? (liveDoom > 0.5f ? liveDoom : noEscEst)
                : w.CardRoles[cro + 9] != 0 ? oblivEst
                : w.CardRoles[cro + 10] != 0 ? blightEst
                : (liveDoom > 0.5f ? liveDoom : doomBase);
            cd += reaperEst;
            cardDoom[t] = cd;

            if (isHandPlay[t])
            {
                if (cd > 0.5f) hasPlayDoom = true;
                if (cd > maxPlayDoom) maxPlayDoom = cd;
                bool glowGold = (raw[ro + w.CHflags] & 2) != 0;
                if (w.CardRoles[cro + 5] != 0 && !glowGold) hasUnarmedDd = true;
                if (w.CardRoles[cro + 6] != 0) hasPlayTimesUp = true;
            }
        }

        // Self-Doom countdown
        float pDoomRatio = Math.Clamp(pDoom / seatHpSafe, 0f, 2f);
        float pDoomMargin = MathF.Max(0f, seatHp - pDoom);
        float turnsToSelfDoom = pNeuro > 0.5f ? (pDoomMargin / MathF.Max(1f, pNeuro) + pArt) : ((pDoom > 0.5f && pDoom >= seatHp) ? 0f : 99f);
        float selfDoomUrg = (pNeuro > 0.5f || pDoom > 0.5f) ? Math.Clamp(1f / MathF.Max(1f, turnsToSelfDoom), 0f, 1f) : 0f;
        float neuroProjRisk = Math.Clamp((pDoom + 3f * (pNeuro + 3f)) / seatHpSafe, 0f, 2f);
        float shroudBlk = (!allFoesArt && pShroud > 0.5f) ? pShroud : 0f;

        // Branch 1: Zone.HAND (34 dims)
        Span<float> hIn = stackalloc float[34];
        Span<float> hLn = stackalloc float[34];
        float[] hHid = new float[w.HandHid];
        float ostyHpSym = Symlog(ostyHp), ostyMaxHpSym = Symlog(ostyMaxHp);
        float powIncSym = Symlog(powInc), unpowIncSym = Symlog(unpowInc), ostyExcSym = Symlog(ostyExcess);
        float unpowDefFrac = Math.Clamp(unpowHpLoss / seatHpSafe, 0f, 2f);
        float soulsTotSym = Symlog(soulsTotal);

        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cso = cid * 16, cro = cid * 13;
            bool upg = raw[ro + w.CUpg] > 0;
            bool canPlay = isHandPlay[t];
            bool glowGold = (raw[ro + w.CHflags] & 2) != 0;
            bool isEth = (raw[ro + w.CKw] & NC_KW_ETHEREAL) != 0;

            bool reqOsty = w.CardStatic[cso + 0] > 0.5f;
            bool isSac = w.CardStatic[cso + 1] > 0.5f;
            bool isBs = w.CardStatic[cso + 2] > 0.5f;
            bool isKiller = isSac || isBs;
            bool isOstyAtk = w.CardStatic[cso + 3] > 0.5f;
            bool isDirge = w.CardStatic[cso + 7] > 0.5f;
            bool isSoul = w.CardRoles[cro + 1] != 0;

            float liveBlk = cVar[t * 4 + 1], liveSum = cVar[t * 4 + 2];
            float sumBase = upg ? w.CardStatic[cso + 6] : w.CardStatic[cso + 5];
            float sumEach = liveSum > 0.5f ? liveSum : sumBase;
            float cardSumAmt = (isDirge ? sumEach * effX : sumEach) + (isSoul ? pDevour : 0f);
            float spurHeal = w.CardStatic[cso + 8] > 0.5f ? MathF.Min(w.CardStatic[cso + 8] + (upg ? 2f : 0f), ostyMissing) : 0f;
            bool isImmSum = cardSumAmt > 0.5f;

            float killBlkGain = (isSac ? (liveBlk > 0.5f ? liveBlk : 3f * ostyMaxHp)
                : isBs ? (liveBlk > 0.5f ? liveBlk : (upg ? 12f : 9f)) : 0f) * ostyAliveF;
            float hpLossKill = MathF.Max(0f, unpowInc + powInc - (seatBlk + killBlkGain));
            float killNetEhp = (hpLossKeepOsty - hpLossKill) * ((isKiller ? 1f : 0f) * ostyAliveF);
            float killNetEhpNorm = Math.Clamp(killNetEhp / seatHpSafe, -2f, 2f);

            float cd = cardDoom[t];
            bool isDoomApp = cd > 0.5f;
            float anyBlkGain = (isKiller ? killBlkGain : liveBlk) + (isDoomApp ? shroudBlk : 0f);
            float coversUnpow = unpowHpLoss > 0f ? Math.Clamp(MathF.Min(anyBlkGain, unpowHpLoss) / MathF.Max(1f, unpowHpLoss), 0f, 1f) : 0f;

            bool isDd = w.CardRoles[cro + 5] != 0, isTu = w.CardRoles[cro + 6] != 0, isEod = w.CardRoles[cro + 7] != 0, isNeuro = w.CardRoles[cro + 11] != 0;
            float pushDoomLethal = ((isDoomApp && cd >= minDoomGap) || (isEod && anyFoeDoomed) || (isTu && timesUpLethal)) ? 1f : 0f;
            float doomArtBlock = isDoomApp ? (allFoesArt ? 1f : (anyFoeArt ? 0.5f : 0f)) : 0f;
            float doomDdSeq = (isDoomApp && hasUnarmedDd && !allFoesArt) ? 1f
                : ((isDd && !glowGold && hasPlayDoom) ? -1f : ((isDd && glowGold) ? 0.5f : 0f));
            float doomTuSeq = (isDoomApp && hasPlayTimesUp && !allFoesArt) ? 1f : ((isTu && hasPlayDoom) ? -1f : 0f);
            float cardSelfDoom = isNeuro ? (pArt > 0.5f ? -0.5f : neuroProjRisk) : 0f;

            float soulSyn = isSoul ? Math.Clamp((1f + pHaunt / 7f + pDevour + hasSoulStormF) * 0.5f, 0f, 2f)
                : w.CardRoles[cro + 3] != 0 ? (soulsHand > 0.5f ? -0.5f : Math.Clamp((soulsExh + soulsHand) / 5f, 0f, 2f))
                : w.CardRoles[cro + 2] != 0 ? Math.Clamp((((pHaunt > 0.5f ? 1f : 0f) + (pDevour > 0.5f ? 1f : 0f) + hasSoulStormF) * 0.5f), 0f, 2f)
                : 0f;
            float ethSyn = w.CardRoles[cro + 4] != 0 ? Math.Clamp((ethExh + ethHand) / 6f, 0f, 2f)
                : (isEth && hasEthPayoffHand) ? 0.75f
                : w.CardRoles[cro + 12] != 0 ? (anyUnplayEnergy ? 1f : 0.4f) : 0f;

            float ostyHpDelta = isKiller ? -ostyHp : (cardSumAmt + spurHeal);
            float ostyAtkOrder = (isOstyAtk && ostyAlive && hasPlayKillerF > 0.5f) ? 1f
                : ((isKiller && ostyAlive && nPlayOstyAtk > 0.5f) ? -1f : 0f);
            float playF = canPlay ? 1f : 0f;

            hIn[0] = ostyAliveF;
            hIn[1] = ostyHpSym;
            hIn[2] = ostyMaxHpSym;
            hIn[3] = powIncSym;
            hIn[4] = unpowIncSym;
            hIn[5] = ostyExcSym;
            hIn[6] = unpowHitsPlayer;
            hIn[7] = unpowDefFrac;
            hIn[8] = reqOsty ? 1f : 0f;
            hIn[9] = (reqOsty && !ostyAlive) ? 1f : 0f;
            hIn[10] = (isKiller && ostyAlive) ? 1f : 0f;
            hIn[11] = Symlog(ostyHpDelta);
            hIn[12] = Symlog(killBlkGain);
            hIn[13] = killNetEhpNorm;
            hIn[14] = coversUnpow;
            hIn[15] = (isBs && ostyAlive && killNetEhp < -0.5f) ? 1f : 0f;
            hIn[16] = (isImmSum && !ostyAlive && (nPlayOstyAtk + hasPlayKillerF) > 0.5f) ? 1f : 0f;
            hIn[17] = (isImmSum ? 1f : 0f) * (hasPlaySac ? 1f : 0f) * Math.Clamp(3f * cardSumAmt / 30f, 0f, 2f);
            hIn[18] = (isImmSum && hasPlayOstyScaled) ? 1f : 0f;
            hIn[19] = ostyAtkOrder;
            hIn[20] = Symlog(cd);
            hIn[21] = pushDoomLethal;
            hIn[22] = doomArtBlock;
            hIn[23] = doomDdSeq;
            hIn[24] = doomTuSeq;
            hIn[25] = pDoomRatio;
            hIn[26] = selfDoomUrg;
            hIn[27] = cardSelfDoom;
            hIn[28] = soulSyn;
            hIn[29] = ethSyn;
            hIn[30] = soulsTotSym;
            hIn[31] = wpIsOne * Math.Clamp(nextWitherDmg / 12f, 0f, 2f) * playF;
            hIn[32] = wpProx * playF;
            hIn[33] = Math.Clamp(foeEnrageSum / 4f, 0f, 2f) * w.CardStatic[cso + 11] * playF;

            float absSum = 0f;
            for (int k = 0; k < 34; k++) absSum += MathF.Abs(hIn[k]);
            if (absSum > 0f)
            {
                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, w.HandInW, w.HandInB, hHid, 34, w.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, w.HandOutW, tmpD, w.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }
        }

        // Branch 2: Ent.CREATURE (16 dims)
        if (inCombat)
        {
            Span<float> cIn = stackalloc float[16];
            Span<float> cLn = stackalloc float[16];
            float[] cHid = new float[w.CreHid];
            float ostySoakRatio = Math.Clamp(ostySoak / MathF.Max(1f, powInc), 0f, 1f);
            for (int t = 0; t < T; t++)
            {
                if (!isOstyPet[t] && !isLivingFoe[t]) continue;
                int ro = t * W;
                float hp = MathF.Max(0f, raw[ro + w.CrHp]);
                float mhp = MathF.Max(0f, raw[ro + w.CrMaxHp]);
                float ostyF = isOstyPet[t] ? 1f : 0f;
                float foeF = isLivingFoe[t] ? 1f : 0f;
                float oaTok = isOstyAliveTok[t] ? 1f : 0f;

                cIn[0] = ostyF;
                cIn[1] = isOstyAliveTok[t] ? 1f : (isOstyPet[t] ? -1f : 0f);
                cIn[2] = Math.Clamp(hp / MathF.Max(1f, mhp), 0f, 1f) * oaTok;
                cIn[3] = Symlog(3f * mhp) * oaTok;
                cIn[4] = ostySoakRatio * oaTok;
                cIn[5] = unpowHitsPlayer * oaTok;
                cIn[6] = Symlog(eDoom[t]) * foeF;
                cIn[7] = (isLivingFoe[t] && eDoom[t] > 0f) ? Math.Clamp((hp - eDoom[t]) / MathF.Max(1f, hp), -1f, 1f) : foeF;
                cIn[8] = foeAlreadyDoomed[t] ? 1f : 0f;
                cIn[9] = (foeAlreadyDoomed[t] && eInc[t] > 0f) ? 1f : 0f;
                cIn[10] = Math.Clamp(eArt[t] / 3f, 0f, 2f) * foeF;
                cIn[11] = (((isLivingFoe[t] && !foeAlreadyDoomed[t] && !foeHasArt[t] && eDoom[t] + maxPlayDoom >= hp) || fc6DoomLethal[t]) ? 1f : 0f) * foeF;
                cIn[12] = isQueen[t] ? 1f : 0f;
                cIn[13] = isAmalgamEnrages[t] ? 1f : 0f;
                bool hasWpT = isLivingFoe[t] && eWpRaw[t] < 900f;
                cIn[14] = (eEnrage[t] > 0.5f ? Math.Clamp(eEnrage[t] / 4f, 0f, 2f) : (hasWpT ? -(Math.Clamp(7f - eWpRaw[t], 0f, 6f) / 6f) : 0f)) * foeF;
                cIn[15] = (eSicEm[t] > 0.5f ? 1f : (eObliv[t] > 0.5f ? 0.5f : 0f)) * foeF;

                float absSum = 0f;
                for (int k = 0; k < 16; k++) absSum += MathF.Abs(cIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(cIn, cLn);
                    LinearInto(cLn, w.CreInW, w.CreInB, cHid, 16, w.CreHid);
                    GeluTanhInPlace(cHid);
                    LinearNoBiasInto(cHid, w.CreOutW, tmpD, w.CreHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }

        // Branch 3: Combat Zone.CHOICE (14 dims)
        if (inCombat)
        {
            Span<float> chIn = stackalloc float[14];
            Span<float> chLn = stackalloc float[14];
            float[] chHid = new float[w.ChoiceHid];
            for (int t = 0; t < T; t++)
            {
                if (!isChoice[t]) continue;
                int ro = t * W;
                int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
                int cso = cid * 16, cro = cid * 13;
                bool upg = raw[ro + w.CUpg] > 0;
                float sumBase = upg ? w.CardStatic[cso + 6] : w.CardStatic[cso + 5];
                float doomBase = upg ? w.CardStatic[cso + 10] : w.CardStatic[cso + 9];

                float chWither = w.CardRoles[cro + 0] != 0 ? 1f : 0f;
                float chStatCurse = w.CardStatic[cso + 13];
                float chUnplay = (((raw[ro + w.CKw] & NC_KW_UNPLAYABLE) != 0) || raw[ro + w.CEcost] < 0) ? 1f : 0f;
                float chSoul = w.CardRoles[cro + 1] != 0 ? 1f : 0f;
                float chSummon = sumBase > 0.5f ? 1f : 0f;
                float chOstyAtkSac = w.CardStatic[cso + 0] > 0.5f ? (ostyAlive ? 1f : 0.5f) : 0f;
                float chDoom = (doomBase > 0.5f || w.CardRoles[cro + 10] != 0 || w.CardRoles[cro + 5] != 0 || w.CardRoles[cro + 6] != 0) ? 1f : 0f;
                float chBasic = w.CardStatic[cso + 14];
                float chEth = (raw[ro + w.CKw] & NC_KW_ETHEREAL) != 0 ? 1f : 0f;
                float chHighKeep = w.CardStatic[cso + 15];

                chIn[0] = chWither;
                chIn[1] = chStatCurse;
                chIn[2] = chUnplay;
                chIn[3] = chSoul;
                chIn[4] = chSummon;
                chIn[5] = chOstyAtkSac;
                chIn[6] = chDoom;
                chIn[7] = chBasic;
                chIn[8] = chEth;
                chIn[9] = chHighKeep;
                chIn[10] = promptRem;
                chIn[11] = promptRet;
                chIn[12] = promptRem * MathF.Max(MathF.Max(chWither, chStatCurse), 0.7f * chBasic);
                chIn[13] = promptRet * (1f - chStatCurse) * MathF.Max(MathF.Max(chSoul, chHighKeep), chSummon * (1f - ostyAliveF));

                float absSum = 0f;
                for (int k = 0; k < 14; k++) absSum += MathF.Abs(chIn[k]);
                if (absSum > 0f)
                {
                    LayerNormNoAffine(chIn, chLn);
                    LinearInto(chLn, w.ChoiceInW, w.ChoiceInB, chHid, 14, w.ChoiceHid);
                    GeluTanhInPlace(chHid);
                    LinearNoBiasInto(chHid, w.ChoiceOutW, tmpD, w.ChoiceHid, d);
                    AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
                }
            }
        }
    }

    private void ApplyNecroControlV2PostKid(SpireNetSample sample, float[] P_tok, int k0, int v0, int a0, float[] tmpD)
    {
        NecroControlV2Data w = _necroControlV2!;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        bool inCombat = false;
        float round = 0f;
        int actSeat = 0;
        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntGlobal)
            {
                if (raw[ro + w.GInCombat] == 1) inCombat = true;
                round += MathF.Max(1f, raw[ro + w.GRound]);
            }
            else if (tp == EntDecision)
            {
                actSeat += Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
            }
        }
        round = MathF.Max(1f, round);
        float inCombatF = inCombat ? 1f : 0f;
        float nextWitherDmg = 3f * (1f + MathF.Floor(MathF.Max(0f, round - 1f) / 3f));

        float seatHp = 0f, seatBlk = 0f, seatEnergy = 0f, seatAtksPlayed = 0f;
        bool hasChemX = false;
        bool[] isActPlayer = new bool[T], isLivingFoe = new bool[T];
        float ostyHp = 0f, ostyMaxHp = 0f;
        bool ostyAlive = false;

        for (int t = 0; t < T; t++)
        {
            int tp = types[t], ro = t * W;
            if (tp == EntSeat && raw[ro + w.SSeat] == actSeat)
            {
                seatHp += MathF.Max(0f, raw[ro + w.SHp]);
                seatBlk += MathF.Max(0f, raw[ro + w.SBlock]);
                seatEnergy += MathF.Max(0f, raw[ro + w.SEnergy]);
                seatAtksPlayed += MathF.Max(0f, raw[ro + w.SAtksPlayed]);
            }
            else if (tp == EntRelic && raw[ro + w.RZone] == ItemZoneOwned && raw[ro + w.RSeat] == actSeat
                     && (raw[ro + w.RFlags] & RelicFlagUsedUp) == 0 && w.IdRelChemX > 0 && raw[ro + w.RRid] == w.IdRelChemX)
            {
                hasChemX = true;
            }
            else if (tp == EntCreature)
            {
                int ck = raw[ro + w.CrKind], cs = raw[ro + w.CrSeat], cm = raw[ro + w.CrModel];
                float hp = MathF.Max(0f, raw[ro + w.CrHp]), mhp = MathF.Max(0f, raw[ro + w.CrMaxHp]);
                bool alive = raw[ro + w.CrAlive] == 1, hit = raw[ro + w.CrHit] == 1;
                if (ck == CreatureKindPlayer && cs == actSeat) isActPlayer[t] = true;
                else if (ck == NC_CRE_KIND_PET && cs == actSeat && (w.OstyModelVal <= 0 || cm == w.OstyModelVal) && alive && hp > 0f)
                {
                    ostyAlive = true; ostyHp += hp; ostyMaxHp += mhp;
                }
                else if (ck == CreatureKindEnemy && alive && hit && hp > 0f && inCombat) isLivingFoe[t] = true;
            }
        }
        float seatHpSafe = MathF.Max(1f, seatHp);
        float effX = seatEnergy + (hasChemX ? 2f : 0f);
        float ostyAliveF = ostyAlive ? 1f : 0f;

        // 3. Powers, Intents & TURN_CALC6
        float pLeth = 0f, pDisint = 0f, pConstr = 0f, pReaper = 0f, pShroud = 0f;
        float[] eSlip = new float[T], eIntang = new float[T], eDoom = new float[T], eArt = new float[T], eSpRaw = new float[T];
        float[] eAtkDmg = new float[T], eAtkHits = new float[T], eEnfeeb8 = new float[T], eEnfeeb11 = new float[T];
        Array.Fill(eSpRaw, 999f);
        int dmgCol = w.InDmgSlots[Math.Clamp(actSeat, 0, 3)];

        void AccumPowInt(int rStart, int rEnd)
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
                        if (pid == w.IdPwLethality) pLeth += amt;
                        if (pid == w.IdPwDisintegration) pDisint += amt;
                        if (pid == w.IdPwConstrict) pConstr += amt;
                        if (pid == w.IdPwReaperForm) pReaper += amt;
                        if (pid == w.IdPwShroud) pShroud += amt;
                    }
                    if (isLivingFoe[own])
                    {
                        if (pid == w.IdPwSlippery) eSlip[own] += amt;
                        if (pid == w.IdPwIntangible) eIntang[own] += amt;
                        if (pid == w.IdPwDoom) eDoom[own] += amt;
                        if (pid == w.IdPwArtifact) eArt[own] += amt;
                        if (pid == w.IdPwSandpit && amt > 0f && amt < eSpRaw[own]) eSpRaw[own] = amt;
                    }
                }
                else if (et == EntIntent && isLivingFoe[own])
                {
                    int it = raw[ro + w.InType];
                    float idmg = MathF.Max(0f, raw[ro + dmgCol]);
                    float ihits = MathF.Max(1f, raw[ro + w.InHits]);
                    if (idmg > 0f || (w.IdItAttack > 0 && it == w.IdItAttack) || (w.IdItDeathblow > 0 && it == w.IdItDeathblow))
                    {
                        eAtkDmg[own] += idmg * ihits;
                        eAtkHits[own] += ihits;
                        eEnfeeb8[own] += MathF.Min(idmg, 8f) * ihits;
                        eEnfeeb11[own] += MathF.Min(idmg, 11f) * ihits;
                    }
                }
            }
        }
        if (v0 > k0) AccumPowInt(k0, v0);
        AccumPowInt(0, T);

        float tc6Unpow = 0f;
        if (w.HasTc6)
        {
            for (int r = k0; r < v0; r++)
            {
                int own = rel[r * 3 + 0];
                if (own >= 0 && own < T && types[r] == EntTurnCalc6 && isActPlayer[own])
                    tc6Unpow += MathF.Max(0f, raw[r * W + w.Tc6Unpow]);
            }
        }

        // 4. Live Ent.VAR: [dmg, blk, hits, hploss, strloss, doom] via amax
        float[] cVar = new float[T * 6];
        void AccumVars(int rStart, int rEnd)
        {
            for (int r = rStart; r < rEnd; r++)
            {
                if (types[r] != EntVar) continue;
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T) continue;
                int ro = r * W;
                if ((raw[ro + w.VFlags] & NC_VAR_FLAG_ENCHANTMENT) != 0 || raw[ro + w.VTgt] >= 0) continue;
                int vid = Math.Clamp((int)raw[ro + w.VVid], 0, w.NVarRows - 1);
                float vsh = MathF.Max(0f, raw[ro + w.VShown]);
                int vo = vid * 6, co = own * 6;
                for (int k = 0; k < 6; k++)
                {
                    float val = w.VarSlots[vo + k] * vsh;
                    if (val > cVar[co + k]) cVar[co + k] = val;
                }
            }
        }
        if (a0 > v0) AccumVars(v0, a0);
        AccumVars(0, T);

        // 6. Enemy summaries
        float nFoes = 0f, nSlipFoes = 0f, nIntangFoes = 0f, nCappedFoes = 0f, nUncappedFoes = 0f, nArtFoes = 0f, nAtkFoes = 0f;
        float minSlipRaw = 999f, minCappedBlk = 999f, sandpitMinRaw = 999f;
        float sandpitFoeEhp = 0f, sandpitFoeDoom = 0f, sandpitFoeHp = 0f, totalFoeEhp = 0f, maxFoeDoom = 0f;
        float maxEnfeeb8 = 0f, maxEnfeeb11 = 0f, maxNonArtAtkHits = 0f, powInc = 0f;
        float maxFoeDoomGapNoArt = 0f, maxUncappedFoeHp = 0f;
        bool sandpitFoeHasArt = false, anyAtkNoArt = false, anyArtFoeNotDoomed = false;
        bool[] foeHasSlip = new bool[T], foeHasIntang = new bool[T], foeCapped = new bool[T], foeHasArt = new bool[T], foeAlreadyDoomed = new bool[T], foeAtkNoArt = new bool[T];

        for (int t = 0; t < T; t++)
        {
            if (!isLivingFoe[t]) continue;
            int ro = t * W;
            float hp = MathF.Max(0f, raw[ro + w.CrHp]), blk = MathF.Max(0f, raw[ro + w.CrBlock]);
            nFoes += 1f;
            bool slip = eSlip[t] > 0.5f, intang = eIntang[t] > 0.5f, capped = slip || intang, art = eArt[t] > 0.5f;
            foeHasSlip[t] = slip; foeHasIntang[t] = intang; foeCapped[t] = capped; foeHasArt[t] = art;
            if (slip) { nSlipFoes += 1f; if (eSlip[t] < minSlipRaw) minSlipRaw = eSlip[t]; }
            if (intang) nIntangFoes += 1f;
            if (capped) { nCappedFoes += 1f; if (blk < minCappedBlk) minCappedBlk = blk; }
            else { nUncappedFoes += 1f; if (hp > maxUncappedFoeHp) maxUncappedFoeHp = hp; }
            if (art) nArtFoes += 1f;

            if (eSpRaw[t] < 900f)
            {
                if (eSpRaw[t] < sandpitMinRaw) sandpitMinRaw = eSpRaw[t];
                if (hp + blk > sandpitFoeEhp) sandpitFoeEhp = hp + blk;
                if (eDoom[t] > sandpitFoeDoom) sandpitFoeDoom = eDoom[t];
                if (hp > sandpitFoeHp) sandpitFoeHp = hp;
                if (art) sandpitFoeHasArt = true;
            }
            totalFoeEhp += hp + blk;
            if (eDoom[t] > maxFoeDoom) maxFoeDoom = eDoom[t];
            bool doomed = eDoom[t] > 0f && eDoom[t] >= hp;
            foeAlreadyDoomed[t] = doomed;
            if (!art)
            {
                float gap = MathF.Max(0f, hp - eDoom[t]);
                if (gap > maxFoeDoomGapNoArt) maxFoeDoomGapNoArt = gap;
            }
            else if (!doomed) anyArtFoeNotDoomed = true;

            bool isAtk = eAtkHits[t] > 0.5f || eAtkDmg[t] > 0.5f;
            if (isAtk)
            {
                nAtkFoes += 1f;
                if (!art)
                {
                    foeAtkNoArt[t] = true; anyAtkNoArt = true;
                    if (eEnfeeb8[t] > maxEnfeeb8) maxEnfeeb8 = eEnfeeb8[t];
                    if (eEnfeeb11[t] > maxEnfeeb11) maxEnfeeb11 = eEnfeeb11[t];
                    if (eAtkHits[t] > maxNonArtAtkHits) maxNonArtAtkHits = eAtkHits[t];
                }
            }
            powInc += eAtkDmg[t];
        }
        bool anyFoeSlip = nSlipFoes > 0.5f, allFoesSlip = nFoes > 0.5f && nSlipFoes >= nFoes - 0.5f;
        bool anyFoeIntang = nIntangFoes > 0.5f, allFoesIntang = nFoes > 0.5f && nIntangFoes >= nFoes - 0.5f;
        bool allFoesCapped = nFoes > 0.5f && nCappedFoes >= nFoes - 0.5f;
        bool anyFoeArt = nArtFoes > 0.5f, allFoesArt = nFoes > 0.5f && nArtFoes >= nFoes - 0.5f;
        float minSlip = anyFoeSlip ? minSlipRaw : 0f;
        bool slipIsOne = anyFoeSlip && minSlipRaw <= 1.5f;
        float minCappedFoeBlk = nCappedFoes > 0.5f ? minCappedBlk : 0f;
        bool hasSandpit = sandpitMinRaw < 900f;
        float sandpitMin = hasSandpit ? sandpitMinRaw : 0f;
        bool sandpitIsOne = hasSandpit && sandpitMinRaw <= 1.5f;
        bool sandpitIsTwo = hasSandpit && sandpitMinRaw > 1.5f && sandpitMinRaw <= 2.5f;
        sandpitFoeEhp = MathF.Max(1f, sandpitFoeEhp);
        totalFoeEhp = MathF.Max(1f, totalFoeEhp);
        maxUncappedFoeHp = MathF.Max(1f, maxUncappedFoeHp);

        // 7. Card pass 1: damage, hits, Lethality, Strip, Unpowered, RHH/Flatten/Rattle
        bool lethArmed = inCombat && pLeth > 0.5f && seatAtksPlayed < 0.5f;
        float lethMult = lethArmed ? 1f + pLeth / 100f : 1f;
        float lethBonusShare = lethArmed ? pLeth / MathF.Max(1f, 100f + pLeth) : 0f;
        bool lethEff = lethArmed && !allFoesCapped;
        float aoeUncappedMult = MathF.Max(1f, nUncappedFoes);

        bool[] isHand = new bool[T], isHandPlay = new bool[T], playAtk = new bool[T], ostyWhiff = new bool[T];
        float[] cardPerHitDmg = new float[T], cardHits = new float[T], cardStDmg = new float[T], cardLethTotDmg = new float[T];
        float[] stripCost = new float[T], stripScore = new float[T];
        bool[] canStrip = new bool[T], isRhhTrig = new bool[T], isUnredFlatten = new bool[T];
        bool[] enfeebUse11 = new bool[T];

        float maxPlayLethDmg = 0f, minPlayLethDmg = 1e9f, nPlayAtk = 0f;
        float minStripScore = 1e9f, maxStripScore = -1f;
        float burnEot = 0f, infEot = 0f, witherEot = 0f, beckonEot = 0f;
        float nRhhInDisc = 0f, minRattleCost = 99f, bestPlayStDmg = 0f;
        bool hasPlayRhhHand = false, hasPlayRhhTrig = false, hasUnredFlatten = false, hasOtherOstyForFlatten = false;
        bool hasPlayBlight = false, hasPlayEnfeeb = false, hasPlayEnfeeb11 = false;

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard || !inCombat) continue;
            int ro = t * W;
            if (raw[ro + w.CSeat] != actSeat) continue;
            int zone = raw[ro + w.CZone];
            float cnt = MathF.Max(1f, raw[ro + w.CCnt]);
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cso = cid * 14, cro = cid * 12;

            if (zone == ZoneDiscard)
            {
                if (w.CardRoles[cro + 5] != 0) nRhhInDisc += cnt;
                continue;
            }
            if (zone != ZoneHand) continue;

            isHand[t] = true;
            bool upg = raw[ro + w.CUpg] > 0;
            float ecost = raw[ro + w.CEcost];
            bool costsX = (raw[ro + w.CCflags] & NC_COST_FLAG_X) != 0;
            bool hasRetain = (raw[ro + w.CKw] & NC_KW_RETAIN) != 0;
            bool canPlay = (raw[ro + w.CHflags] & 1) != 0;
            bool glowGold = (raw[ro + w.CHflags] & 2) != 0;
            isHandPlay[t] = canPlay;

            bool isAtk = w.CardStatic[cso + 0] > 0.5f;
            bool isAoe = w.CardStatic[cso + 2] > 0.5f;
            bool reqOsty = w.CardStatic[cso + 3] > 0.5f;
            bool isOstyAtk = w.CardStatic[cso + 4] > 0.5f;
            bool isXAtk = isAtk && (costsX || w.CardStatic[cso + 13] > 0.5f);
            bool whiff = reqOsty && !ostyAlive;
            ostyWhiff[t] = whiff;
            playAtk[t] = canPlay && isAtk;

            float liveDmg = cVar[t * 6 + 0], liveHits = cVar[t * 6 + 2], liveHpLoss = cVar[t * 6 + 3], liveStrLoss = cVar[t * 6 + 4];
            float dmgCat = upg ? w.CardStatic[cso + 8] : w.CardStatic[cso + 7];
            float rawPerHit = liveDmg > 0.5f ? liveDmg : (w.CardRoles[cro + 11] != 0 ? maxFoeDoom * lethMult : dmgCat * (isAtk ? lethMult : 1f));
            float perHit = (isAtk && !whiff) ? rawPerHit : 0f;
            float hits = (isAtk && !whiff) ? (isXAtk ? MathF.Max(0f, effX) : (liveHits > 0.5f ? liveHits : 1f)) : 0f;
            float stDmg = perHit * hits;
            float lethTot = allFoesCapped ? 0f : (isAoe ? stDmg * aoeUncappedMult : stDmg);

            cardPerHitDmg[t] = perHit; cardHits[t] = hits; cardStDmg[t] = stDmg; cardLethTotDmg[t] = lethTot;

            if (playAtk[t])
            {
                nPlayAtk += 1f;
                if (lethTot > maxPlayLethDmg) maxPlayLethDmg = lethTot;
                if (lethTot < minPlayLethDmg) minPlayLethDmg = lethTot;
                if (stDmg > bestPlayStDmg) bestPlayStDmg = stDmg;
                if (!whiff && perHit >= 1f && hits >= 0.5f)
                {
                    canStrip[t] = true;
                    float sc = (costsX || isXAtk) ? seatEnergy : MathF.Max(0f, ecost);
                    stripCost[t] = sc;
                    float score = MathF.Max(0f, perHit - 1f) + 4f * sc + (hasRetain ? 8f : 0f);
                    stripScore[t] = score;
                    if (score < minStripScore) minStripScore = score;
                    if (score > maxStripScore) maxStripScore = score;
                }
            }

            if (w.CardRoles[cro + 0] != 0) burnEot += (liveDmg > 0.5f ? liveDmg : 2f) * cnt;
            if (w.CardRoles[cro + 1] != 0) infEot += (liveDmg > 0.5f ? liveDmg : 3f) * cnt;
            if (w.CardRoles[cro + 2] != 0) witherEot += (liveDmg > 0.5f ? liveDmg : nextWitherDmg) * cnt;
            if (w.CardRoles[cro + 3] != 0) beckonEot += (liveHpLoss > 0.5f ? liveHpLoss : 6f) * cnt;

            bool rhhTr = canPlay && ((!costsX && ecost >= 1.5f) || (costsX && seatEnergy >= 1.5f));
            isRhhTrig[t] = rhhTr;
            if (rhhTr) hasPlayRhhTrig = true;
            if (canPlay && w.CardRoles[cro + 5] != 0 && ostyAlive) hasPlayRhhHand = true;
            bool unredFl = w.CardRoles[cro + 6] != 0 && ecost > 0.5f && !glowGold;
            isUnredFlatten[t] = unredFl;
            if (unredFl && ostyAlive) hasUnredFlatten = true;
            if (canPlay && isOstyAtk && w.CardRoles[cro + 6] == 0) hasOtherOstyForFlatten = true;
            if (canPlay && w.CardRoles[cro + 7] != 0)
            {
                float ec = MathF.Max(0f, ecost);
                if (ec < minRattleCost) minRattleCost = ec;
            }
            if (canPlay && w.CardRoles[cro + 9] != 0) hasPlayBlight = true;
            bool e11 = upg || liveStrLoss >= 10.5f;
            enfeebUse11[t] = e11;
            if (canPlay && w.CardRoles[cro + 8] != 0)
            {
                hasPlayEnfeeb = true;
                if (e11) hasPlayEnfeeb11 = true;
            }
        }
        bool hasLethSpread = lethEff && nPlayAtk >= 1.5f && maxPlayLethDmg >= 10f && (maxPlayLethDmg - minPlayLethDmg) >= 4f;
        bool hasCheaperStripper = (maxStripScore - minStripScore) > 3f;
        bool hasPlayRattle = minRattleCost < 50f && ostyAlive;
        bool hasOtherOstyForRattle = false;
        if (hasPlayRattle)
        {
            for (int t = 0; t < T; t++)
            {
                if (!isHandPlay[t]) continue;
                int ro = t * W, cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
                if (w.CardStatic[cid * 14 + 4] > 0.5f && w.CardRoles[cid * 12 + 7] == 0
                    && (MathF.Max(0f, raw[ro + w.CEcost]) + minRattleCost) <= seatEnergy + 0.01f)
                    hasOtherOstyForRattle = true;
            }
        }

        float explicitUnpow = pDisint + pConstr + burnEot + infEot + witherEot;
        float unpowBlockable = MathF.Max(tc6Unpow, explicitUnpow) * inCombatF;
        float unpowBlkLeak = MathF.Max(0f, unpowBlockable - seatBlk);
        float beckonUnblkEot = beckonEot * inCombatF;
        float totalUnpowHpLoss = unpowBlkLeak + beckonUnblkEot;
        float eotUnpowLethal = (inCombat && seatHp > 0f && totalUnpowHpLoss >= seatHp) ? 1f : 0f;
        float blkAfterUnpow = MathF.Max(0f, seatBlk - unpowBlockable);
        float powAfterBlk = MathF.Max(0f, powInc - blkAfterUnpow);
        float hpLossNow = totalUnpowHpLoss + MathF.Max(0f, powAfterBlk - ostyHp);

        float foeSlipNorm = allFoesSlip ? Math.Clamp(minSlip / 9f, 0f, 2f) : (anyFoeSlip ? 0.5f * Math.Clamp(minSlip / 9f, 0f, 2f) : 0f);
        float foeIntangAct = allFoesIntang ? 1f : (anyFoeIntang ? 0.5f : 0f);
        float sandpitUrg = sandpitIsOne ? 1f : (sandpitIsTwo ? 0.5f : (hasSandpit ? Math.Clamp(1f / MathF.Max(1f, sandpitMin), 0f, 0.35f) : 0f));
        float lethArmedNorm = lethArmed ? Math.Clamp(pLeth / 75f, 0f, 2f) : 0f;
        float unpowBlockableSym = Symlog(unpowBlockable);
        float unpowBlkLeakRatio = Math.Clamp(unpowBlkLeak / seatHpSafe, 0f, 2f);
        float beckonUnblkRatio = Math.Clamp(beckonUnblkEot / seatHpSafe, 0f, 2f);

        // Branch 1: Zone.HAND (28 dims)
        Span<float> hIn = stackalloc float[28];
        Span<float> hLn = stackalloc float[28];
        float[] hHid = new float[w.HandHid];
        for (int t = 0; t < T; t++)
        {
            if (!isHand[t]) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + w.CId], 0, w.NCardRows - 1);
            int cso = cid * 14, cro = cid * 12;
            bool upg = raw[ro + w.CUpg] > 0;
            bool canPlay = isHandPlay[t];
            bool hasRetain = (raw[ro + w.CKw] & NC_KW_RETAIN) != 0;
            bool costsX = (raw[ro + w.CCflags] & NC_COST_FLAG_X) != 0;
            float ecostPos = MathF.Max(0f, raw[ro + w.CEcost]);

            bool isAtk = w.CardStatic[cso + 0] > 0.5f;
            bool isSkill = w.CardStatic[cso + 1] > 0.5f;
            bool isOstyAtk = w.CardStatic[cso + 4] > 0.5f;
            bool isSac = w.CardStatic[cso + 5] > 0.5f;
            bool isBs = w.CardStatic[cso + 6] > 0.5f;
            bool isXAtk = isAtk && (costsX || w.CardStatic[cso + 13] > 0.5f);
            bool isBeckon = w.CardRoles[cro + 3] != 0, isFrantic = w.CardRoles[cro + 4] != 0;
            bool isRhh = w.CardRoles[cro + 5] != 0, isRattle = w.CardRoles[cro + 7] != 0;
            bool isEnfeeb = w.CardRoles[cro + 8] != 0, isBlight = w.CardRoles[cro + 9] != 0;
            bool isEod = w.CardRoles[cro + 10] != 0, isTimesUp = w.CardRoles[cro + 11] != 0;

            float liveBlk = cVar[t * 6 + 1], liveHpLoss = cVar[t * 6 + 3], liveDoom = cVar[t * 6 + 5];

            // #0..#3 Lethality
            float cardLethBonus = (playAtk[t] && lethEff) ? cardLethTotDmg[t] * lethBonusShare : 0f;
            float lethRelFrac = (playAtk[t] && lethEff && maxPlayLethDmg > 0.5f) ? Math.Clamp(cardLethTotDmg[t] / MathF.Max(1f, maxPlayLethDmg), 0f, 1f) : 0f;
            float lethMid = Math.Clamp((lethRelFrac - 0.675f) / 0.175f, -0.5f, 0.5f);
            float lethOrder = (playAtk[t] && hasLethSpread) ? (lethRelFrac >= 0.85f ? 1f : (lethRelFrac <= 0.50f ? -1f : lethMid)) : 0f;

            // #4..#9 Slippery / Intangible
            float singleWaste = MathF.Max(0f, cardPerHitDmg[t] - 1f);
            bool isCheapest = canStrip[t] && stripScore[t] <= minStripScore + 2f;
            bool isHeavySlip1 = canStrip[t] && stripScore[t] >= minStripScore + 6f && (cardHits[t] <= 1.5f || hasRetain || isXAtk);
            bool isCheapChip = canStrip[t] && (((stripCost[t] <= 1f && singleWaste <= 10f && !hasRetain) || (cardHits[t] >= 2f && !hasRetain)));
            bool isHeavyMulti = canStrip[t] && ((stripCost[t] >= 2f || hasRetain || singleWaste >= 12f) && (cardHits[t] <= 1.5f || hasRetain) && (hasCheaperStripper || hasRetain));
            float slipOrder = 0f;
            if (allFoesSlip && slipIsOne && hasCheaperStripper) slipOrder = isCheapest ? 1f : (isHeavySlip1 ? -1f : 0f);
            else if (allFoesSlip && !slipIsOne) slipOrder = isHeavyMulti ? -0.8f : (isCheapChip ? 0.6f : 0f);

            float capWasteMult = allFoesIntang ? 1.25f : (allFoesSlip ? ((hasRetain || stripCost[t] >= 2f) ? 1f : 0.6f) : 0f);
            float cappedWaste = (playAtk[t] && !ostyWhiff[t]) ? Math.Clamp(singleWaste / 25f, 0f, 2f) * capWasteMult : 0f;

            float effHitTotDmg = allFoesIntang ? Math.Clamp(cardPerHitDmg[t], 0f, 1f)
                : (MathF.Min(cardPerHitDmg[t], minCappedFoeBlk) + Math.Clamp(cardPerHitDmg[t] - minCappedFoeBlk, 0f, 1f));
            float cappedHits = allFoesIntang ? cardHits[t] : MathF.Min(cardHits[t], minSlip);
            float uncappedHits = MathF.Max(0f, cardHits[t] - cappedHits);
            float trueCappedTotDmg = cappedHits * effHitTotDmg + uncappedHits * cardPerHitDmg[t];
            float doomPerDmg = (isBlight ? 1f : 0f) + (isAtk ? pReaper : 0f);
            float cappedDoomDelta = allFoesCapped ? -Symlog(MathF.Max(0f, doomPerDmg * (cardStDmg[t] - trueCappedTotDmg))) : 0f;

            // #10..#19 Unpowered / Beckon / Sandpit
            float doomCat = upg ? w.CardStatic[cso + 12] : w.CardStatic[cso + 11];
            bool isDoomApp = doomCat > 0.5f || liveDoom > 0.5f || isBlight || (isAtk && !ostyWhiff[t] && pReaper > 0.5f);
            float shroudBlk = (isDoomApp && !allFoesArt && pShroud > 0.5f) ? pShroud : 0f;
            float sacBlk = liveBlk > 0.5f ? liveBlk : 3f * ostyMaxHp;
            float bsBlk = liveBlk > 0.5f ? liveBlk : (upg ? 12f : 9f);
            float regBlk = liveBlk > 0.5f ? liveBlk : (upg ? w.CardStatic[cso + 10] : w.CardStatic[cso + 9]);
            float cardBlkGain = (isSac ? sacBlk * ostyAliveF : (isBs ? bsBlk * ostyAliveF : regBlk)) + shroudBlk;
            float coversUnpow = (unpowBlkLeak > 0f && canPlay) ? Math.Clamp(MathF.Min(cardBlkGain, unpowBlkLeak) / MathF.Max(1f, unpowBlkLeak), 0f, 1f) : 0f;
            float beckonEach = liveHpLoss > 0.5f ? liveHpLoss : 6f;
            float beckonUrg = (canPlay && isBeckon) ? (eotUnpowLethal > 0.5f ? 2f : Math.Clamp(beckonEach / seatHpSafe * 4f, 0.5f, 1.5f)) : 0f;

            float eodDoom = liveDoom > 0.5f ? liveDoom : (upg ? 37f : 29f);
            bool eodKillsAll = isEod && nFoes > 0.5f && !anyArtFoeNotDoomed && eodDoom >= maxFoeDoomGapNoArt;
            bool eodKillsSandpit = isEod && hasSandpit && (sandpitFoeDoom + (sandpitFoeHasArt ? 0f : eodDoom)) >= sandpitFoeHp;
            bool isImmKill = playAtk[t] || (canPlay && isTimesUp) || (canPlay && eodKillsAll);
            bool isPureDoom = canPlay && isDoomApp && !isAtk && !isEod && !isTimesUp;
            float unpowLethalKillUrg = 0f;
            if (eotUnpowLethal > 0.5f)
            {
                if (isImmKill) unpowLethalKillUrg = (cardStDmg[t] >= totalFoeEhp || eodKillsAll) ? 1f : Math.Clamp(cardStDmg[t] / totalFoeEhp, 0.25f, 0.9f);
                else if (isPureDoom && coversUnpow < 0.05f) unpowLethalKillUrg = -0.75f;
            }
            float franticUrg = (canPlay && isFrantic && hasSandpit) ? (sandpitIsOne ? 2f : (sandpitIsTwo ? 1f : 0.35f)) : 0f;
            bool isPassBlkSkill = canPlay && isSkill && !isAtk && !isFrantic && !isEod && cardBlkGain > 0.5f;
            bool sp1DirectKill = (playAtk[t] && cardStDmg[t] >= sandpitFoeEhp) || (canPlay && isTimesUp && sandpitFoeDoom >= sandpitFoeEhp) || (canPlay && eodKillsSandpit);
            float sp1LethalOrder = 0f;
            if (sandpitIsOne)
            {
                if (sp1DirectKill) sp1LethalOrder = 1f;
                else if (playAtk[t] && !ostyWhiff[t] && cardStDmg[t] > 0.5f) sp1LethalOrder = Math.Clamp(cardStDmg[t] / sandpitFoeEhp, 0.35f, 0.95f);
                else if (isPureDoom) sp1LethalOrder = -1f;
                else if (isPassBlkSkill) sp1LethalOrder = -0.8f;
            }

            // #20..#23 RHH / Flatten / Rattle
            float rhhDiscTrig = isRhhTrig[t] ? Math.Clamp(nRhhInDisc, 0f, 2f) * (ostyAlive ? 1f : 0.5f) : 0f;
            float rhhOrder = (hasPlayRhhHand && hasPlayRhhTrig) ? ((canPlay && isRhh) ? 1f : (isRhhTrig[t] ? -1f : 0f)) : 0f;
            bool isOtherOstyFl = canPlay && isOstyAtk && w.CardRoles[cro + 6] == 0;
            float flOrder = (hasUnredFlatten && hasOtherOstyForFlatten) ? (isOtherOstyFl ? 1f : (isUnredFlatten[t] ? -1f : 0f)) : 0f;
            bool isOtherOstyRa = canPlay && isOstyAtk && !isRattle && (ecostPos + minRattleCost) <= seatEnergy + 0.01f;
            float raOrder = (hasPlayRattle && hasOtherOstyForRattle) ? (isOtherOstyRa ? 1f : ((canPlay && isRattle) ? -1f : 0f)) : 0f;

            // #24..#27 Enfeebling Touch
            float cardEnfeebSaved = isEnfeeb ? (enfeebUse11[t] ? maxEnfeeb11 : maxEnfeeb8) : 0f;
            float enfeeb0AtkWaste = isEnfeeb ? (nAtkFoes < 0.5f ? (anyFoeArt ? -0.75f : -1f) : (!anyAtkNoArt ? -0.5f : 0f)) : 0f;
            float enfeebSavedNorm = (isEnfeeb && anyAtkNoArt) ? Math.Clamp(cardEnfeebSaved / 20f, 0f, 2f) : 0f;
            float enfeebMhBonus = (isEnfeeb && maxNonArtAtkHits >= 1.5f) ? Math.Clamp((maxNonArtAtkHits - 1f) / 3f, 0f, 1.5f) : 0f;
            float enfeebSavesLethal = (canPlay && isEnfeeb && cardEnfeebSaved > 0.5f)
                ? ((hpLossNow >= seatHp && (hpLossNow - cardEnfeebSaved) < seatHp) ? 2f : Math.Clamp(cardEnfeebSaved / seatHpSafe * 3f, 0f, 1.5f))
                : 0f;

            hIn[0] = lethArmedNorm;
            hIn[1] = Symlog(cardLethBonus);
            hIn[2] = lethOrder;
            hIn[3] = lethRelFrac;
            hIn[4] = foeSlipNorm;
            hIn[5] = slipIsOne ? 1f : 0f;
            hIn[6] = foeIntangAct;
            hIn[7] = slipOrder;
            hIn[8] = cappedWaste;
            hIn[9] = cappedDoomDelta;
            hIn[10] = unpowBlockableSym;
            hIn[11] = unpowBlkLeakRatio;
            hIn[12] = beckonUnblkRatio;
            hIn[13] = eotUnpowLethal;
            hIn[14] = coversUnpow;
            hIn[15] = beckonUrg;
            hIn[16] = unpowLethalKillUrg;
            hIn[17] = sandpitUrg;
            hIn[18] = franticUrg;
            hIn[19] = sp1LethalOrder;
            hIn[20] = rhhDiscTrig;
            hIn[21] = rhhOrder;
            hIn[22] = flOrder;
            hIn[23] = raOrder;
            hIn[24] = enfeeb0AtkWaste;
            hIn[25] = enfeebSavedNorm;
            hIn[26] = enfeebMhBonus;
            hIn[27] = enfeebSavesLethal;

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

        // Branch 2: Living Hittable Enemy Ent.CREATURE (12 dims)
        float bestUnlethStDmg = bestPlayStDmg / MathF.Max(1f, lethMult);
        Span<float> cIn = stackalloc float[12];
        Span<float> cLn = stackalloc float[12];
        float[] cHid = new float[w.CreHid];
        for (int t = 0; t < T; t++)
        {
            if (!isLivingFoe[t]) continue;
            int ro = t * W;
            float hp = MathF.Max(0f, raw[ro + w.CrHp]), blk = MathF.Max(0f, raw[ro + w.CrBlock]);
            float ehp = hp + blk;
            bool hasSpT = eSpRaw[t] < 900f;
            float spT = hasSpT ? eSpRaw[t] : 0f;
            float creEnfeebSaved = hasPlayEnfeeb11 ? eEnfeeb11[t] : eEnfeeb8[t];

            cIn[0] = Math.Clamp(eSlip[t] / 9f, 0f, 2f);
            cIn[1] = (foeHasSlip[t] && eSlip[t] <= 1.5f) ? 1f : 0f;
            cIn[2] = foeHasIntang[t] ? 1f : 0f;
            cIn[3] = (foeCapped[t] && (pReaper > 0.5f || hasPlayBlight)) ? 1f : 0f;
            cIn[4] = hasSpT ? Math.Clamp(1f / MathF.Max(1f, spT), 0f, 1f) : 0f;
            cIn[5] = (hasSpT && spT <= 1.5f) ? 1f : 0f;
            cIn[6] = (hasSpT && spT <= 1.5f && eDoom[t] > 0.5f) ? (foeAlreadyDoomed[t] ? 1f : 0.5f) : 0f;
            cIn[7] = (foeAtkNoArt[t] && hasPlayEnfeeb) ? Math.Clamp(creEnfeebSaved / 20f, 0f, 2f) : 0f;
            cIn[8] = hasPlayEnfeeb ? ((foeAtkNoArt[t] && eAtkHits[t] >= 1.5f) ? Math.Clamp((eAtkHits[t] - 1f) / 3f, 0f, 1.5f) : (!foeAtkNoArt[t] ? -1f : 0f)) : 0f;
            cIn[9] = (lethArmed && bestPlayStDmg > 0.5f) ? (foeCapped[t] ? -1f : ((bestPlayStDmg >= ehp || hp >= 0.75f * maxUncappedFoeHp) ? 1f : 0.3f)) : 0f;
            cIn[10] = (!foeCapped[t] && lethArmed && bestPlayStDmg >= ehp && bestUnlethStDmg < ehp) ? 1f : 0f;
            cIn[11] = (!foeCapped[t] && (eotUnpowLethal > 0.5f || sandpitIsOne) && bestPlayStDmg >= ehp) ? 1f : 0f;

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
