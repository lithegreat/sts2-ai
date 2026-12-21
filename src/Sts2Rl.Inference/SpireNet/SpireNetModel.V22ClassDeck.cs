using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class ClassDeckMechData
{
    public bool HasPubV2;
    public int NCardRows, NPowerRows, NRelicRows, RefRelicOff;
    public int IdRelicTrader, IdRelicActive, IdSovBlade, IdSoul, IdVarDamage, IdVarHits;
    public int IdHistoryCourse, IdStoneCalendar, IdRunicPyramid, IdPaelsTears;
    public int IdPwParry, IdPwSeekingEdge, IdPwSwordSage, IdPwConqueror, IdPwFurnace;
    public int IdPwBlackHole, IdPwChildStars, IdPwArsenal, IdPwPillarCr, IdPwSealedThrone, IdPwGenesis;
    public int IdPwDoom, IdPwNoDraw, IdPwMotif, IdPwMythicForm, IdPwHiddenRoots, IdPwArchery;
    public int IdPwTune, IdPwViolentChord, IdPwAllIsWell, IdPwEnnui, IdPwEcstasy;
    public int OstyModelVal;
    public int GKind, GInCombat, DEventId, SHpLossCombat;
    public int CZone, CSeat, CCnt, CId, CEcost, CCflags, CKw, CReplay, CHflags;
    public int CrMaxHp, CrModel;
    public int RSeat, RZone, RId, RStatus, RCnt, RFlags;
    public int PwPid, PwAmt, VVid, VShown, VFlags, VTgt;
    public int RefCat, RefVocab, PcmRole, PcmCid, PcmEcost, PcmFlags;

    public required float[] CardTable;          // [NCardRows * 54]
    public required byte[] CardIsAttack;        // [NCardRows]
    public required float[] CardBaseCost;       // [NCardRows]
    public required float[] PowerTable;         // [NPowerRows * 11]
    public required float[] RelicTable;         // [NRelicRows * 6]
    public required float[] RelicCdThresh;      // [NRelicRows]
    public required float[] RelicTraderTable;   // [NRelicRows * 22]

    public required float[] LoseRelicEmbW;      // [NRelicRows * 16]
    public required float[] GainRelicEmbW;      // [NRelicRows * 16]
    public required float[] CardInW;            // [d * 56]
    public required float[] PowerInW;           // [d * 12]
    public required float[] RelicInW;           // [d * 12]
    public required float[] OptionInW;          // [d * 79]
    public required float[] GlobalInW;          // [d * 82]
    public required float[] GlobalPostW;        // [d * 82]
}

public sealed partial class SpireNetModel
{
    private const int KindEvent = 6;
    private const int RefCategoryRelic = 2;
    private const int EtherealKeywordBit = 1 << 1;

    private static ClassDeckMechData LoadClassDeckMech(
        JsonElement j,
        Dictionary<string, float[]> decF32,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        static int Gi(JsonElement e, string k) => e.GetProperty(k).GetInt32();
        static bool Gb(JsonElement e, string k) => e.TryGetProperty(k, out var v) && v.GetBoolean();
        float[] T(string k) => tensors[k].Data;
        return new ClassDeckMechData
        {
            HasPubV2 = Gb(j, "has_pub_v2"),
            NCardRows = Gi(j, "n_card_rows"),
            NPowerRows = Gi(j, "n_power_rows"),
            NRelicRows = Gi(j, "n_relic_rows"),
            RefRelicOff = Gi(j, "ref_relic_off"),
            IdRelicTrader = Gi(j, "id_relic_trader"),
            IdRelicActive = Gi(j, "id_relic_active"),
            IdSovBlade = Gi(j, "id_sov_blade"),
            IdSoul = Gi(j, "id_soul"),
            IdVarDamage = Gi(j, "id_var_damage"),
            IdVarHits = Gi(j, "id_var_hits"),
            IdHistoryCourse = Gi(j, "id_history_course"),
            IdStoneCalendar = Gi(j, "id_stone_calendar"),
            IdRunicPyramid = Gi(j, "id_runic_pyramid"),
            IdPaelsTears = Gi(j, "id_paels_tears"),
            IdPwParry = Gi(j, "id_pw_parry"),
            IdPwSeekingEdge = Gi(j, "id_pw_seeking_edge"),
            IdPwSwordSage = Gi(j, "id_pw_sword_sage"),
            IdPwConqueror = Gi(j, "id_pw_conqueror"),
            IdPwFurnace = Gi(j, "id_pw_furnace"),
            IdPwBlackHole = Gi(j, "id_pw_black_hole"),
            IdPwChildStars = Gi(j, "id_pw_child_stars"),
            IdPwArsenal = Gi(j, "id_pw_arsenal"),
            IdPwPillarCr = Gi(j, "id_pw_pillar_cr"),
            IdPwSealedThrone = Gi(j, "id_pw_sealed_throne"),
            IdPwGenesis = Gi(j, "id_pw_genesis"),
            IdPwDoom = Gi(j, "id_pw_doom"),
            IdPwNoDraw = Gi(j, "id_pw_no_draw"),
            IdPwMotif = Gi(j, "id_pw_motif"),
            IdPwMythicForm = Gi(j, "id_pw_mythic_form"),
            IdPwHiddenRoots = Gi(j, "id_pw_hidden_roots"),
            IdPwArchery = Gi(j, "id_pw_archery"),
            IdPwTune = Gi(j, "id_pw_tune"),
            IdPwViolentChord = Gi(j, "id_pw_violent_chord"),
            IdPwAllIsWell = Gi(j, "id_pw_all_is_well"),
            IdPwEnnui = Gi(j, "id_pw_ennui"),
            IdPwEcstasy = Gi(j, "id_pw_ecstasy"),
            OstyModelVal = Gi(j, "osty_model_val"),
            GKind = Gi(j, "g_kind"),
            GInCombat = Gi(j, "g_in_combat"),
            DEventId = Gi(j, "d_event_id"),
            SHpLossCombat = Gi(j, "s_hp_loss_combat"),
            CZone = Gi(j, "c_zone"),
            CSeat = Gi(j, "c_seat"),
            CCnt = Gi(j, "c_cnt"),
            CId = Gi(j, "c_id"),
            CEcost = Gi(j, "c_ecost"),
            CCflags = Gi(j, "c_cflags"),
            CKw = Gi(j, "c_kw"),
            CReplay = Gi(j, "c_replay"),
            CHflags = Gi(j, "c_hflags"),
            CrMaxHp = Gi(j, "cr_maxhp"),
            CrModel = Gi(j, "cr_model"),
            RSeat = Gi(j, "r_seat"),
            RZone = Gi(j, "r_zone"),
            RId = Gi(j, "r_id"),
            RStatus = Gi(j, "r_status"),
            RCnt = Gi(j, "r_cnt"),
            RFlags = Gi(j, "r_flags"),
            PwPid = Gi(j, "pw_pid"),
            PwAmt = Gi(j, "pw_amt"),
            VVid = Gi(j, "v_vid"),
            VShown = Gi(j, "v_shown"),
            VFlags = Gi(j, "v_flags"),
            VTgt = Gi(j, "v_tgt"),
            RefCat = Gi(j, "ref_cat"),
            RefVocab = Gi(j, "ref_vocab"),
            PcmRole = Gi(j, "pcm_role"),
            PcmCid = Gi(j, "pcm_cid"),
            PcmEcost = Gi(j, "pcm_ecost"),
            PcmFlags = Gi(j, "pcm_flags"),
            CardTable = decF32["cdm.card_table"],
            CardIsAttack = decU8["cdm.card_is_attack"],
            CardBaseCost = decF32["cdm.card_base_cost"],
            PowerTable = decF32["cdm.power_table"],
            RelicTable = decF32["cdm.relic_table"],
            RelicCdThresh = decF32["cdm.relic_cd_thresh"],
            RelicTraderTable = decF32["cdm.relic_trader_table"],
            LoseRelicEmbW = T("class_deck_mech.lose_relic_emb.weight"),
            GainRelicEmbW = T("class_deck_mech.gain_relic_emb.weight"),
            CardInW = T("class_deck_mech.card_in.weight"),
            PowerInW = T("class_deck_mech.power_in.weight"),
            RelicInW = T("class_deck_mech.relic_in.weight"),
            OptionInW = T("class_deck_mech.option_in.weight"),
            GlobalInW = T("class_deck_mech.global_in.weight"),
            GlobalPostW = T("class_deck_mech.global_post.weight"),
        };
    }

    private void ApplyClassDeckMech(
        SpireNetSample sample,
        MechSharedState sh,
        float[] H,
        float[] mechGlobalPre,
        float[] mechGlobalPost,
        float[] tmpD)
    {
        ClassDeckMechData cdm = _classDeckMech!;
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        bool inCombat = T > 0 && types[0] == EntGlobal && raw[cdm.GInCombat] > 0;
        bool isCombatKind = T > 0 && types[0] == EntGlobal && raw[cdm.GKind] == KindCombat;
        bool isEventKind = T > 0 && types[0] == EntGlobal && raw[cdm.GKind] == KindEvent;
        bool isRelicTrader = false;
        float hpLossCombat = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] == EntDecision && cdm.IdRelicTrader > 0 && raw[t * W + cdm.DEventId] == cdm.IdRelicTrader)
            {
                isRelicTrader = isEventKind;
            }
            if (types[t] == EntSeat && (raw[t * W + ms.SActs] & 1) != 0 && raw[t * W + ms.SSeat] == sh.ActSeatNum)
            {
                hpLossCombat += MathF.Max(0f, raw[t * W + cdm.SHpLossCombat]);
            }
        }

        // Relics: per-relic corrections (12 dims) + owned flags + owned mask for RelicTrader
        bool ownsHc = false, stoneCalArmed = false, ownsPyr = false, ownsTears = false;
        bool[] ownedRel = new bool[cdm.NRelicRows];
        bool[] usedUpRel = new bool[cdm.NRelicRows];
        bool[] tokIsOwnHc = new bool[T];
        float[] relFeat = new float[12];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntRelic) continue;
            int ro = t * W;
            int rid = Math.Clamp((int)raw[ro + cdm.RId], 0, cdm.NRelicRows - 1);
            int rStatus = raw[ro + cdm.RStatus];
            float rCnt = raw[ro + cdm.RCnt];
            bool isUsedUp = (raw[ro + cdm.RFlags] & RelicFlagUsedUp) != 0;
            bool isOwnAny = raw[ro + cdm.RZone] == ItemZoneOwned && raw[ro + cdm.RSeat] == sh.ActSeatNum;
            bool isOwn = sh.IsRelOwn[t];

            if (isOwnAny && rid > 0)
            {
                ownedRel[rid] = true;
                if (isUsedUp) usedUpRel[rid] = true;
            }

            bool isStoneCal = isOwn && cdm.IdStoneCalendar > 0 && rid == cdm.IdStoneCalendar;
            bool scArmed = isStoneCal && rStatus == cdm.IdRelicActive;
            bool scFalseT6 = isStoneCal && rCnt == 6f && rStatus != cdm.IdRelicActive;
            if (scArmed) stoneCalArmed = true;
            if (isOwn && cdm.IdHistoryCourse > 0 && rid == cdm.IdHistoryCourse) { ownsHc = true; tokIsOwnHc[t] = true; }
            if (isOwn && cdm.IdRunicPyramid > 0 && rid == cdm.IdRunicPyramid) ownsPyr = true;
            if (isOwn && cdm.IdPaelsTears > 0 && rid == cdm.IdPaelsTears) ownsTears = true;

            float cdTh = cdm.RelicCdThresh[rid];
            bool isCd = cdTh > 0.5f;
            bool ownCd = isOwnAny && isCd;
            int rtOff = rid * 6;
            for (int c = 0; c < 6; c++) relFeat[c] = cdm.RelicTable[rtOff + c];
            relFeat[6] = scArmed ? 1f : 0f;
            relFeat[7] = scFalseT6 ? 1f : 0f;
            relFeat[8] = isCd ? 1f : 0f;
            relFeat[9] = (ownCd && rCnt >= 0f) ? Math.Clamp(rCnt / MathF.Max(1f, cdTh), 0f, 1f) : 0f;
            relFeat[10] = (ownCd && rCnt == 1f) ? 1f : 0f;
            relFeat[11] = (ownCd && (rCnt <= 0f || isUsedUp)) ? 1f : 0f;
            LinearNoBiasInto(relFeat, cdm.RelicInW, tmpD, 12, d);
            AddInPlace(H.AsSpan(t * d, d), tmpD, d);
        }

        // RELIC_TRADER option features (79 dims = 47 static + 16 lose_emb + 16 gain_emb)
        if (isRelicTrader)
        {
            int[] optLoseRid = new int[T];
            int[] optGainRid = new int[T];
            bool[] optLoseUsed = new bool[T];
            for (int r = 0; r < N; r++)
            {
                if (types[r] != EntRef) continue;
                int own = rel[r * 3 + 0];
                if (own < 0 || own >= T || types[own] != EntOption) continue;
                int ro = r * W;
                if (raw[ro + cdm.RefCat] != RefCategoryRelic) continue;
                int rid = raw[ro + cdm.RefVocab] - cdm.RefRelicOff;
                if (rid <= 0 || rid >= cdm.NRelicRows) continue;
                if (ownedRel[rid])
                {
                    if (rid > optLoseRid[own]) optLoseRid[own] = rid;
                    if (usedUpRel[rid]) optLoseUsed[own] = true;
                }
                else
                {
                    if (rid > optGainRid[own]) optGainRid[own] = rid;
                }
            }

            float[] optFeat = new float[79];
            for (int t = 0; t < T; t++)
            {
                if (types[t] != EntOption) continue;
                int lRid = optLoseRid[t], gRid = optGainRid[t];
                bool hasL = lRid > 0, hasG = gRid > 0;
                if (!hasL && !hasG) continue;
                Array.Clear(optFeat, 0, 79);
                optFeat[0] = hasL ? 1f : 0f;
                optFeat[1] = hasG ? 1f : 0f;
                optFeat[2] = (hasL && optLoseUsed[t]) ? 1f : 0f;
                if (hasL)
                {
                    Array.Copy(cdm.RelicTraderTable, lRid * 22, optFeat, 3, 22);
                    Array.Copy(cdm.LoseRelicEmbW, lRid * 16, optFeat, 47, 16);
                }
                if (hasG)
                {
                    Array.Copy(cdm.RelicTraderTable, gRid * 22, optFeat, 25, 22);
                    Array.Copy(cdm.GainRelicEmbW, gRid * 16, optFeat, 63, 16);
                }
                LinearNoBiasInto(optFeat, cdm.OptionInW, tmpD, 79, d);
                AddInPlace(H.AsSpan(t * d, d), tmpD, d);
            }
        }

        // Powers: per-power corrections (12 dims) + 17 global power channels
        float[] pwG = new float[17];
        float[] pwFeat = new float[12];
        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntPower) continue;
            int ro = r * W;
            int pid = Math.Clamp((int)raw[ro + cdm.PwPid], 0, cdm.NPowerRows - 1);
            float amt = raw[ro + cdm.PwAmt];
            float amtPos = MathF.Max(0f, amt);
            int ptOff = pid * 11;
            for (int c = 0; c < 11; c++) pwFeat[c] = cdm.PowerTable[ptOff + c];
            pwFeat[11] = (cdm.PowerTable[ptOff + 0] > 0.5f && amt > 0f && amt <= 1f) ? 1f : 0f;
            LinearNoBiasInto(pwFeat, cdm.PowerInW, tmpD, 12, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);

            if (pid <= 0) continue;
            if (sh.PwOnP[r])
            {
                if (pid == cdm.IdPwParry) pwG[0] += amtPos;
                if (pid == cdm.IdPwSeekingEdge) pwG[1] += MathF.Max(1f, amtPos);
                if (pid == cdm.IdPwSwordSage) pwG[2] += amtPos;
                if (pid == cdm.IdPwFurnace) pwG[3] += amtPos;
                if (pid == cdm.IdPwDoom) pwG[5] += amtPos;
                if (pid == cdm.IdPwNoDraw) pwG[6] += 1f;
                if (pid == cdm.IdPwMotif) pwG[7] += amtPos;
                if (pid == cdm.IdPwMythicForm) pwG[8] += amtPos;
                if (pid == cdm.IdPwHiddenRoots) pwG[9] += amtPos;
                if (pid == cdm.IdPwArchery) pwG[10] += amtPos;
                if (pid == cdm.IdPwTune) pwG[11] += amtPos;
                if (pid == cdm.IdPwViolentChord) pwG[12] += amtPos;
                if (pid == cdm.IdPwAllIsWell) pwG[13] += amtPos;
                if (pid == cdm.IdPwEnnui) pwG[14] += amtPos;
                if (pid == cdm.IdPwEcstasy) pwG[15] += amtPos;
                if (pid == cdm.IdPwBlackHole || pid == cdm.IdPwChildStars || pid == cdm.IdPwArsenal
                    || pid == cdm.IdPwPillarCr || pid == cdm.IdPwSealedThrone || pid == cdm.IdPwGenesis)
                {
                    pwG[16] += MathF.Max(1f, amtPos);
                }
            }
            if (sh.PwOnE[r] && pid == cdm.IdPwConqueror) pwG[4] += MathF.Max(1f, amtPos);
        }

        // Osty pet alive/HP/MaxHP
        bool ostyAlive = false;
        float ostyHp = 0f, ostyMaxHp = 0f;
        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCreature) continue;
            int ro = t * W;
            if (raw[ro + ms.CrAlive] == 1 && raw[ro + ms.CrKind] == CreatureKindPet && raw[ro + ms.CrSeat] == sh.ActSeatNum
                && (cdm.OstyModelVal <= 0 || raw[ro + cdm.CrModel] == cdm.OstyModelVal))
            {
                ostyAlive = true;
                ostyHp += MathF.Max(0f, raw[ro + ms.CrHp]);
                ostyMaxHp += MathF.Max(0f, raw[ro + cdm.CrMaxHp]);
            }
        }

        // VARS for Sovereign Blade live Damage / HitCount
        float[] sbVarDmg = new float[T], sbVarHits = new float[T];
        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntVar) continue;
            int ro = r * W;
            if ((raw[ro + cdm.VFlags] & VarFlagEnchantment) != 0 || raw[ro + cdm.VTgt] >= 0) continue;
            int own = rel[r * 3 + 0];
            if (own < 0 || own >= T) continue;
            int vid = raw[ro + cdm.VVid];
            float shv = MathF.Max(0f, raw[ro + cdm.VShown]);
            if (vid > 0 && vid == cdm.IdVarDamage) sbVarDmg[own] += shv;
            if (vid > 0 && vid == cdm.IdVarHits) sbVarHits[own] += shv;
        }

        // History Course cached cost & hand max attack cost
        float seatEnergy = MathF.Max(0f, sh.Seat[SEnergy]);
        bool hcActive = isCombatKind && ownsHc;
        float handMaxAtkCost = -1f, hcCachedCost = -1f;
        if (hcActive)
        {
            for (int t = 0; t < T; t++)
            {
                if (!sh.CInHand[t]) continue;
                int ro = t * W;
                if ((raw[ro + cdm.CHflags] & HandFlagCanPlay) == 0) continue;
                int cid = Math.Clamp((int)raw[ro + cdm.CId], 0, cdm.NCardRows - 1);
                if (cdm.CardIsAttack[cid] == 0) continue;
                float effC = (raw[ro + cdm.CCflags] & CostFlagCostsX) != 0 ? seatEnergy : MathF.Max(0f, raw[ro + cdm.CEcost]);
                if (effC > handMaxAtkCost) handMaxAtkCost = effC;
            }
            if (cdm.HasPubV2)
            {
                for (int r = 0; r < N; r++)
                {
                    if (types[r] != EntPubCardMeta) continue;
                    int own = rel[r * 3 + 0];
                    if (own < 0 || own >= T || !tokIsOwnHc[own]) continue;
                    int ro = r * W;
                    if (raw[ro + cdm.PcmRole] != 1) continue; // HISTORY_COURSE_ATTACK
                    int pcid = Math.Clamp((int)raw[ro + cdm.PcmCid], 0, cdm.NCardRows - 1);
                    float ecRaw = raw[ro + cdm.PcmEcost];
                    float ecEff = (raw[ro + cdm.PcmFlags] & 1) != 0 ? seatEnergy : (ecRaw >= 0f ? ecRaw : cdm.CardBaseCost[pcid]);
                    if (ecEff > hcCachedCost) hcCachedCost = ecEff;
                }
            }
        }

        // Cards: 56 dims + deck density (48) + SB & Exhaust combat globals
        float[] deckAcc = new float[48];
        bool sbInHand = false, sbInDd = false;
        float sbAnyCnt = 0f, sbMaxDmg = 0f, sbMaxRep = 0f, soulsExh = 0f, ethExh = 0f;
        float[] cf = new float[56];

        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            int cid = Math.Clamp((int)raw[ro + cdm.CId], 0, cdm.NCardRows - 1);
            int csOff = cid * 54;
            int zone = raw[ro + cdm.CZone];
            float cnt = MathF.Max(1f, raw[ro + cdm.CCnt]);
            bool ownSeat = raw[ro + cdm.CSeat] == sh.ActSeatNum;

            bool isDeckCard = ownSeat && (inCombat ? (zone >= ZoneHand && zone <= ZonePlay) : zone == ZoneDeck);
            if (isDeckCard)
            {
                for (int c = 0; c < 47; c++) deckAcc[c] += cdm.CardTable[csOff + c] * cnt;
                deckAcc[47] += cnt;
            }
            if (ownSeat && inCombat && cdm.IdSovBlade > 0 && cid == cdm.IdSovBlade)
            {
                if (zone == ZoneHand) sbInHand = true;
                if (zone == ZoneDraw || zone == ZoneDiscard) sbInDd = true;
                if (zone == ZoneHand || zone == ZoneDraw || zone == ZoneDiscard || zone == ZonePlay)
                {
                    sbAnyCnt += cnt;
                    float sd = sbVarDmg[t] > 0.5f ? sbVarDmg[t] : 10f;
                    float sh2 = sbVarHits[t] > 0.5f ? sbVarHits[t] : 1f;
                    float sr = MathF.Max(0f, raw[ro + cdm.CReplay]);
                    float tot = sd * sh2 * (1f + sr);
                    if (tot > sbMaxDmg) sbMaxDmg = tot;
                    if (sr > sbMaxRep) sbMaxRep = sr;
                }
            }
            if (ownSeat && inCombat && zone == ZoneExhaust)
            {
                if (cdm.IdSoul > 0 && cid == cdm.IdSoul) soulsExh += cnt;
                if ((raw[ro + cdm.CKw] & EtherealKeywordBit) != 0 || cdm.CardTable[csOff + 21] > 0.5f) ethExh += cnt;
            }

            Array.Copy(cdm.CardTable, csOff, cf, 0, 54);
            bool hcPlayAtk = hcActive && sh.CInHand[t] && (raw[ro + cdm.CHflags] & HandFlagCanPlay) != 0 && cdm.CardIsAttack[cid] != 0;
            float effCost = hcPlayAtk
                ? ((raw[ro + cdm.CCflags] & CostFlagCostsX) != 0 ? seatEnergy : MathF.Max(0f, raw[ro + cdm.CEcost]))
                : 0f;
            cf[54] = (hcPlayAtk && handMaxAtkCost >= 0f && effCost < handMaxAtkCost) ? 1f : 0f;
            cf[55] = (hcPlayAtk && hcCachedCost >= 0f && effCost < hcCachedCost) ? 1f : 0f;
            LinearNoBiasInto(cf, cdm.CardInW, tmpD, 56, d);
            AddInPlace(H.AsSpan(t * d, d), tmpD, d);
        }

        // Global 82 dims (48 deck + 34 combat)
        float[] gf = new float[82];
        for (int c = 0; c < 48; c++) gf[c] = Symlog(deckAcc[c]);
        if (inCombat)
        {
            float pHp = MathF.Max(1f, sh.Seat[SHp]);
            float pDoom = pwG[5];
            gf[48] = sbInHand ? 1f : 0f;
            gf[49] = sbInDd ? 1f : 0f;
            gf[50] = Symlog(sbAnyCnt);
            gf[51] = Symlog(sbMaxDmg);
            gf[52] = Symlog(sbMaxRep);
            gf[53] = Symlog(pwG[0]);
            gf[54] = pwG[1] > 0.5f ? 1f : 0f;
            gf[55] = Symlog(pwG[2]);
            gf[56] = pwG[4] > 0.5f ? 1f : 0f;
            gf[57] = Symlog(pwG[3]);
            gf[58] = Symlog(soulsExh);
            gf[59] = Symlog(ethExh);
            gf[60] = Symlog(pDoom);
            gf[61] = Math.Clamp(pDoom / pHp, 0f, 2f);
            gf[62] = (pDoom > 0f && pDoom >= pHp) ? 1f : 0f;
            gf[63] = ostyAlive ? 1f : 0f;
            gf[64] = Symlog(ostyHp);
            gf[65] = Symlog(pwG[7]);
            gf[66] = Symlog(pwG[8]);
            gf[67] = Symlog(pwG[9]);
            gf[68] = Symlog(pwG[10]);
            gf[69] = Symlog(pwG[11]);
            gf[70] = Symlog(pwG[12]);
            gf[71] = Symlog(pwG[13]);
            gf[72] = Symlog(pwG[14]);
            gf[73] = Symlog(pwG[15]);
            gf[74] = Symlog(ostyMaxHp);
            gf[75] = Symlog(hpLossCombat);
            gf[76] = pwG[6] > 0.5f ? 1f : 0f;
            gf[77] = ownsHc ? 1f : 0f;
            gf[78] = stoneCalArmed ? 1f : 0f;
            gf[79] = ownsPyr ? 1f : 0f;
            gf[80] = ownsTears ? 1f : 0f;
            gf[81] = Symlog(pwG[16]);
        }

        LinearNoBiasInto(gf, cdm.GlobalInW, tmpD, 82, d);
        AddInPlace(mechGlobalPre, tmpD, d);
        LinearNoBiasInto(gf, cdm.GlobalPostW, tmpD, 82, d);
        AddInPlace(mechGlobalPost, tmpD, d);
    }
}
