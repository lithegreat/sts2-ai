using System;
using System.Collections.Generic;
using System.Text.Json;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class DrawTopSelectV1Data
{
    public const int CardVecDim = 26;
    public const int GlobDim = 52;
    public const int GlobHid = 64;
    public const int DrawDim = 12;
    public const int DrawHid = 32;
    public const int ChoiceDim = 54;
    public const int ChoiceHid = 64;
    public const int HandDim = 42;
    public const int HandHid = 64;
    public const int PromptCols = 6;
    public const int StaticCardCols = 38;

    public int NPromptRows, NCardRows;
    public int IdPileHand;
    public int IdPwLostLute, IdPwMotif, IdPwMayhem;
    public int IdPotDistilledChaos;
    public int IdVDmg, IdVCalcDmg, IdVBlk, IdVCalcBlk, IdVHits, IdVCalcHits, IdVCards;

    public int GKind, GKindSub, GInCombat;
    public int DecPromptKey, DecActSeat;
    public int SSeat, SEn;
    public int CrKind, CrSeat;
    public int PwPid, PwAmt;
    public int PotSeat, PotZone, PotPid, PotFlags;
    public int CZone, CSeat, CPos, CCnt, CId, CUpg, CEcost, CCflags, CKw, CEnch, CHflags, CUnplay, CSelCnt, CPile;
    public int VVid, VShown, VBase, VFlags, VTgt;

    public required float[] PromptTbl;       // [NPromptRows * 6]
    public required float[] CardTbl;         // [NCardRows * 38]

    public required float[] GlobInW, GlobInB, GlobInOutW, GlobPostOutW;
    public required float[] DrawInW, DrawInB, DrawTokOutW;
    public required float[] ChoiceInW, ChoiceInB, ChoiceTokOutW, ChoiceLogitOutW;
    public required float[] HandInW, HandInB, HandTokOutW, HandLogitOutW;
}

public sealed partial class SpireNetModel
{
    private const int DtsPkPos = 0;
    private const int DtsPkNeg = 1;
    private const int DtsPkPutTop = 3;
    private const int DtsPkPutTopHand = 4;
    private const int DtsPkDiscard = 5;

    private const int DtsKwExhaust = 1 << 0;
    private const int DtsKwEthereal = 1 << 1;
    private const int DtsKwInnate = 1 << 2;
    private const int DtsKwUnplayable = 1 << 3;
    private const int DtsKwRetain = 1 << 4;
    private const int DtsKwSly = 1 << 5;

    private const int ScIsAtk = 0;
    private const int ScIsSkl = 1;
    private const int ScIsPwr = 2;
    private const int ScIsStatus = 3;
    private const int ScIsCurse = 4;
    private const int ScIsTrash = 6;
    private const int ScIsUncommon = 7;
    private const int ScIsRareAncient = 8;
    private const int ScBaseDmgU0 = 9;
    private const int ScBaseDmgU1 = 10;
    private const int ScBaseBlkU0 = 11;
    private const int ScBaseBlkU1 = 12;
    private const int ScBaseHitsU0 = 13;
    private const int ScBaseHitsU1 = 14;
    private const int ScBaseDrawU0 = 15;
    private const int ScBaseDrawU1 = 16;
    private const int ScIsDrawCard = 17;
    private const int ScIsTarot = 18;
    private const int ScIsWah = 19;
    private const int ScIsCho = 20;
    private const int ScIsKi = 21;
    private const int ScIsShoot = 22;
    private const int ScIsOrbCard = 23;
    private const int ScIsExhaustU0 = 24;
    private const int ScIsExhaustU1 = 25;
    private const int ScIsRetainU0 = 26;
    private const int ScIsRetainU1 = 27;
    private const int ScIsInnateU0 = 28;
    private const int ScIsInnateU1 = 29;
    private const int ScIsSlyU0 = 30;
    private const int ScIsSlyU1 = 31;
    private const int ScIsEtherealOrTe = 32;
    private const int ScIsUnplayable = 33;
    private const int ScIsTopdeckPlay = 34;
    private const int ScIsAutoTopPlay = 35;
    private const int ScIsAutoTopSelf = 36;
    private const int ScQualityBase = 37;

    private static DrawTopSelectV1Data LoadDrawTopSelectV1(
        JsonElement el,
        Dictionary<string, float[]> decF32,
        Dictionary<string, (float[] Data, int[] Shape)> tensors)
    {
        int Gi(string k) => el.TryGetProperty(k, out var v) ? v.GetInt32() : 0;
        float[] Tw(string k) => tensors[$"draw_top_select_v1.{k}"].Data;
        return new DrawTopSelectV1Data
        {
            NPromptRows = Gi("n_prompt_rows"),
            NCardRows = Gi("n_card_rows"),
            IdPileHand = Gi("id_pile_hand"),
            IdPwLostLute = Gi("id_pw_lost_lute"),
            IdPwMotif = Gi("id_pw_motif"),
            IdPwMayhem = Gi("id_pw_mayhem"),
            IdPotDistilledChaos = Gi("id_pot_distilled_chaos"),
            IdVDmg = Gi("id_v_dmg"),
            IdVCalcDmg = Gi("id_v_calc_dmg"),
            IdVBlk = Gi("id_v_blk"),
            IdVCalcBlk = Gi("id_v_calc_blk"),
            IdVHits = Gi("id_v_hits"),
            IdVCalcHits = Gi("id_v_calc_hits"),
            IdVCards = Gi("id_v_cards"),
            GKind = Gi("g_kind"),
            GKindSub = Gi("g_kind_sub"),
            GInCombat = Gi("g_in_combat"),
            DecPromptKey = Gi("dec_prompt_key"),
            DecActSeat = Gi("dec_act_seat"),
            SSeat = Gi("s_seat"),
            SEn = Gi("s_en"),
            CrKind = Gi("cr_kind"),
            CrSeat = Gi("cr_seat"),
            PwPid = Gi("pw_pid"),
            PwAmt = Gi("pw_amt"),
            PotSeat = Gi("pot_seat"),
            PotZone = Gi("pot_zone"),
            PotPid = Gi("pot_pid"),
            PotFlags = Gi("pot_flags"),
            CZone = Gi("c_zone"),
            CSeat = Gi("c_seat"),
            CPos = Gi("c_pos"),
            CCnt = Gi("c_cnt"),
            CId = Gi("c_id"),
            CUpg = Gi("c_upg"),
            CEcost = Gi("c_ecost"),
            CCflags = Gi("c_cflags"),
            CKw = Gi("c_kw"),
            CEnch = Gi("c_ench"),
            CHflags = Gi("c_hflags"),
            CUnplay = Gi("c_unplay"),
            CSelCnt = Gi("c_sel_cnt"),
            CPile = Gi("c_pile"),
            VVid = Gi("v_vid"),
            VShown = Gi("v_shown"),
            VBase = Gi("v_base"),
            VFlags = Gi("v_flags"),
            VTgt = Gi("v_tgt"),
            PromptTbl = decF32["dts1.prompt_tbl"],
            CardTbl = decF32["dts1.card_tbl"],
            GlobInW = Tw("glob_in.weight"),
            GlobInB = Tw("glob_in.bias"),
            GlobInOutW = Tw("glob_in_out.weight"),
            GlobPostOutW = Tw("glob_post_out.weight"),
            DrawInW = Tw("draw_in.weight"),
            DrawInB = Tw("draw_in.bias"),
            DrawTokOutW = Tw("draw_tok_out.weight"),
            ChoiceInW = Tw("choice_in.weight"),
            ChoiceInB = Tw("choice_in.bias"),
            ChoiceTokOutW = Tw("choice_tok_out.weight"),
            ChoiceLogitOutW = Tw("choice_logit_out.weight"),
            HandInW = Tw("hand_in.weight"),
            HandInB = Tw("hand_in.bias"),
            HandTokOutW = Tw("hand_tok_out.weight"),
            HandLogitOutW = Tw("hand_logit_out.weight"),
        };
    }

    private void ApplyDrawTopSelectV1PostKid(
        SpireNetSample sample,
        float[] P_tok,
        int k0,
        int v0,
        int a0,
        ref float[]? dts1PostGlobal,
        ref float[]? dts1CardLogitTok,
        float[] tmpD)
    {
        DrawTopSelectV1Data w = _drawTopSelectV1!;
        int d = DModel;
        int T = sample.NTokens;
        int W = sample.Width;
        int[] types = sample.Types;
        short[] raw = sample.Raw;
        int[] rel = sample.Rel;

        // 1. GLOBAL & DECISION
        bool inCombat = false;
        bool isCsel = false;
        int kindSub = 0;
        int actSeat = 0;
        int pk = 0;
        int globTok = -1;

        for (int t = 0; t < T; t++)
        {
            int ty = types[t];
            int ro = t * W;
            if (ty == EntGlobal)
            {
                globTok = t;
                inCombat = raw[ro + w.GInCombat] > 0;
                isCsel = raw[ro + w.GKind] == KindCardSelect;
                kindSub = raw[ro + w.GKindSub] & 15;
            }
            else if (ty == EntDecision)
            {
                actSeat = Math.Clamp((int)raw[ro + w.DecActSeat], 0, 3);
                pk = Math.Clamp((int)raw[ro + w.DecPromptKey], 0, Math.Max(0, w.NPromptRows - 1));
            }
        }

        if (!inCombat && !isCsel)
        {
            return;
        }

        float isPosSel = 0f, isNegSel = 0f, isNeuSel = 0f, isPutTop = 0f, isPutTopHand = 0f, isDiscPrompt = 0f;
        if (isCsel)
        {
            int pOff = pk * DrawTopSelectV1Data.PromptCols;
            bool pkMissing = pk <= 1;
            if (pkMissing)
            {
                bool subNeg = kindSub is CardSelectSubHandDiscard or CardSelectSubDeckTransform or CardSelectSubDeckRemoval;
                bool subPos = kindSub is CardSelectSubHandUpgrade or CardSelectSubDeckUpgrade or CardSelectSubDeckEnchant;
                isPosSel = subPos ? 1f : 0f;
                isNegSel = subNeg ? 1f : 0f;
                isDiscPrompt = kindSub == CardSelectSubHandDiscard ? 1f : 0f;
            }
            else
            {
                isPosSel = w.PromptTbl[pOff + DtsPkPos];
                isNegSel = w.PromptTbl[pOff + DtsPkNeg];
                isDiscPrompt = w.PromptTbl[pOff + DtsPkDiscard];
            }
            isNeuSel = (isPosSel < 0.5f && isNegSel < 0.5f) ? 1f : 0f;
            isPutTop = w.PromptTbl[pOff + DtsPkPutTop];
            isPutTopHand = w.PromptTbl[pOff + DtsPkPutTopHand];
        }
        float polaritySign = isPosSel - isNegSel;

        // 2. Acting SEAT energy + acting player creature + Distilled Chaos potion
        float seatEn = 0f;
        bool[] isPlayerTok = new bool[T];
        bool potDchaos = false;

        for (int t = 0; t < T; t++)
        {
            int ty = types[t];
            int ro = t * W;
            if (ty == EntSeat && raw[ro + w.SSeat] == actSeat)
            {
                seatEn += MathF.Max(0f, raw[ro + w.SEn]);
            }
            else if (ty == EntCreature
                && raw[ro + w.CrKind] == CreatureKindPlayer
                && raw[ro + w.CrSeat] == actSeat)
            {
                isPlayerTok[t] = true;
            }
            else if (inCombat && ty == EntPotion
                && raw[ro + w.PotZone] == ItemZoneOwned
                && raw[ro + w.PotSeat] == actSeat
                && (raw[ro + w.PotFlags] & PotionFlagUsable) != 0
                && w.IdPotDistilledChaos > 0
                && raw[ro + w.PotPid] == w.IdPotDistilledChaos)
            {
                potDchaos = true;
            }
        }
        float hasZeroEn = (inCombat && seatEn < 0.5f) ? 1f : 0f;

        // 3. Powers on acting player creature (kids: k0..v0-1)
        bool hasLute = false, hasMotif = false, hasMayhem = false;
        if (inCombat)
        {
            for (int r = k0; r < v0; r++)
            {
                if (types[r] != EntPower) continue;
                int owner = rel[r * 3 + 0];
                if (owner < 0 || owner >= T || !isPlayerTok[owner]) continue;
                int ro = r * W;
                if (raw[ro + w.PwAmt] <= 0) continue;
                int pid = raw[ro + w.PwPid];
                if (w.IdPwLostLute > 0 && pid == w.IdPwLostLute) hasLute = true;
                if (w.IdPwMotif > 0 && pid == w.IdPwMotif) hasMotif = true;
                if (w.IdPwMayhem > 0 && pid == w.IdPwMayhem) hasMayhem = true;
            }
        }

        // 4. Card VAR values (vars: v0..a0-1)
        float[] varTok = new float[T * 4];
        for (int r = v0; r < a0; r++)
        {
            if (types[r] != EntVar) continue;
            int owner = rel[r * 3 + 0];
            if (owner < 0 || owner >= T) continue;
            int ro = r * W;
            if ((raw[ro + w.VFlags] & VarFlagEnchantment) != 0 || raw[ro + w.VTgt] >= 0) continue;
            int vid = raw[ro + w.VVid];
            float vShown = MathF.Max(0f, raw[ro + w.VShown]);
            float vBase = MathF.Max(0f, raw[ro + w.VBase]);
            float vEff = vShown > 0f ? vShown : vBase;
            int vOff = owner * 4;
            if ((w.IdVDmg > 0 && vid == w.IdVDmg) || (w.IdVCalcDmg > 0 && vid == w.IdVCalcDmg))
            {
                if (vEff > varTok[vOff + 0]) varTok[vOff + 0] = vEff;
            }
            if ((w.IdVBlk > 0 && vid == w.IdVBlk) || (w.IdVCalcBlk > 0 && vid == w.IdVCalcBlk))
            {
                if (vEff > varTok[vOff + 1]) varTok[vOff + 1] = vEff;
            }
            if ((w.IdVHits > 0 && vid == w.IdVHits) || (w.IdVCalcHits > 0 && vid == w.IdVCalcHits))
            {
                if (vEff > varTok[vOff + 2]) varTok[vOff + 2] = vEff;
            }
            if (w.IdVCards > 0 && vid == w.IdVCards)
            {
                if (vEff > varTok[vOff + 3]) varTok[vOff + 3] = vEff;
            }
        }

        // 5. Pass 1 over EntCard tokens: build 26-dim card_vec & aggregate draw/hand/choice stats
        float[] cardVecs = new float[T * DrawTopSelectV1Data.CardVecDim];
        float[] cardQuality = new float[T];
        byte[] cardRole = new byte[T]; // bit0=drawTop0, bit1=drawTop1, bit2=hand, bit3=choice, bit4=handStrongUnplay, bit5=isDraw, bit6=isMelody, bit7=isTopdeckPlay

        float[] top0Sum = new float[DrawTopSelectV1Data.CardVecDim];
        float top0Cnt = 0f, top0QSum = 0f, top0AutoSelfSum = 0f;
        float[] top1Sum = new float[8];
        float top1Cnt = 0f;

        float drawCnt = 0f, drawWeightedQ = 0f;
        float playableDrawCnt = 0f, playableMelodyCnt = 0f, playableAutoPlayCnt = 0f;
        float handStrongUnplayCnt = 0f, handCnt = 0f;

        float chCnt = 0f, chQSum = 0f;
        float chMaxQ = -1e4f, chMinQ = 1e4f;

        int maxCardId = Math.Max(0, w.NCardRows - 1);
        for (int t = 0; t < T; t++)
        {
            if (types[t] != EntCard) continue;
            int ro = t * W;
            int zone = raw[ro + w.CZone];
            int seat = raw[ro + w.CSeat];

            bool cInDraw = inCombat && zone == ZoneDraw && seat == actSeat;
            bool cInHand = inCombat && zone == ZoneHand && seat == actSeat;
            bool cInChoice = zone == ZoneChoice && (seat == actSeat || seat < 0);
            if (!cInDraw && !cInHand && !cInChoice) continue;

            int pos = raw[ro + w.CPos];
            bool cDrawTop0 = cInDraw && pos == 0;
            bool cDrawTop1 = cInDraw && pos == 1;

            float cCnt = MathF.Max(1f, raw[ro + w.CCnt]);
            int cId = Math.Clamp((int)raw[ro + w.CId], 0, maxCardId);
            bool cUpg = raw[ro + w.CUpg] > 0;
            float cEcostRaw = raw[ro + w.CEcost];
            int cCflags = raw[ro + w.CCflags];
            int cKw = raw[ro + w.CKw];
            bool cEnch = raw[ro + w.CEnch] > 0;
            int cHflags = raw[ro + w.CHflags];
            int cUnplayR = raw[ro + w.CUnplay];

            int csOff = cId * DrawTopSelectV1Data.StaticCardCols;
            float cIsAtk = w.CardTbl[csOff + ScIsAtk];
            float cIsSkl = w.CardTbl[csOff + ScIsSkl];
            float cIsPwr = w.CardTbl[csOff + ScIsPwr];
            float cIsStatus = w.CardTbl[csOff + ScIsStatus];
            float cIsCurse = w.CardTbl[csOff + ScIsCurse];
            float cIsTrash = w.CardTbl[csOff + ScIsTrash];
            bool cIsX = (cCflags & CostFlagCostsX) != 0;

            float cIsExhaust = ((cKw & DtsKwExhaust) != 0 || (cUpg ? w.CardTbl[csOff + ScIsExhaustU1] : w.CardTbl[csOff + ScIsExhaustU0]) > 0.5f) ? 1f : 0f;
            float cIsRetain = ((cKw & DtsKwRetain) != 0 || (cUpg ? w.CardTbl[csOff + ScIsRetainU1] : w.CardTbl[csOff + ScIsRetainU0]) > 0.5f) ? 1f : 0f;
            float cIsInnate = ((cKw & DtsKwInnate) != 0 || (cUpg ? w.CardTbl[csOff + ScIsInnateU1] : w.CardTbl[csOff + ScIsInnateU0]) > 0.5f) ? 1f : 0f;
            float cIsSly = ((cKw & DtsKwSly) != 0 || (cUpg ? w.CardTbl[csOff + ScIsSlyU1] : w.CardTbl[csOff + ScIsSlyU0]) > 0.5f) ? 1f : 0f;
            float cIsEthTe = ((cKw & DtsKwEthereal) != 0 || w.CardTbl[csOff + ScIsEtherealOrTe] > 0.5f) ? 1f : 0f;

            bool cIsUnplayable = (cKw & DtsKwUnplayable) != 0
                || w.CardTbl[csOff + ScIsUnplayable] > 0.5f
                || (cEcostRaw < 0f && !cIsX);
            float cEcostClamped = cIsX ? 1.5f : Math.Clamp(cEcostRaw, 0f, 6f);
            float cCostNorm = cEcostClamped * (1f / 3f);
            float cIs0Cost = (!cIsUnplayable && !cIsX && cEcostRaw >= -0.5f && cEcostRaw < 0.5f) ? 1f : 0f;

            bool cPlayableEn = !cIsUnplayable && (cIsX || cEcostRaw <= seatEn + 0.5f);
            bool cCanPlayHand = (cHflags & HandFlagCanPlay) != 0;
            float cPlayableNow = cInHand
                ? (cCanPlayHand ? 1f : 0f)
                : (inCombat && cPlayableEn && cUnplayR == 0 ? 1f : 0f);

            int vOff = t * 4;
            float catDmg = cUpg ? w.CardTbl[csOff + ScBaseDmgU1] : w.CardTbl[csOff + ScBaseDmgU0];
            float catBlk = cUpg ? w.CardTbl[csOff + ScBaseBlkU1] : w.CardTbl[csOff + ScBaseBlkU0];
            float catHits = MathF.Max(1f, cUpg ? w.CardTbl[csOff + ScBaseHitsU1] : w.CardTbl[csOff + ScBaseHitsU0]);
            float catDraw = cUpg ? w.CardTbl[csOff + ScBaseDrawU1] : w.CardTbl[csOff + ScBaseDrawU0];

            float cHits = MathF.Max(1f, varTok[vOff + 2] > 0f ? varTok[vOff + 2] : catHits);
            float cDmg = cIsAtk > 0.5f ? (varTok[vOff + 0] > 0f ? varTok[vOff + 0] : catDmg) * cHits : 0f;
            float cBlk = varTok[vOff + 1] > 0f ? varTok[vOff + 1] : catBlk;
            bool cIsDraw = w.CardTbl[csOff + ScIsDrawCard] > 0.5f;
            float cDrawN = cIsDraw ? (varTok[vOff + 3] > 0f ? varTok[vOff + 3] : catDraw) : 0f;

            float cDmgNorm = Symlog(cDmg) * (1f / 3f);
            float cBlkNorm = Symlog(cBlk) * (1f / 3f);
            float cDrawNorm = Math.Clamp(cDrawN, 0f, 5f) * (1f / 3f);
            float cUpgF = cUpg ? 1f : 0f;
            float cEnchF = cEnch ? 1f : 0f;

            float cRarQual = Math.Clamp(
                0.5f * w.CardTbl[csOff + ScIsUncommon]
                + 1.0f * w.CardTbl[csOff + ScIsRareAncient]
                + 0.25f * cUpgF
                + 0.25f * cEnchF,
                0f, 1.5f);

            float cQual = Math.Clamp(
                w.CardTbl[csOff + ScQualityBase]
                + 0.20f * cUpgF * (1f - cIsTrash)
                + 0.20f * cEnchF * (1f - cIsTrash)
                - 0.25f * (cIsUnplayable ? 1f : 0f) * (1f - cIsTrash),
                -1f, 2f);
            cardQuality[t] = cQual;

            int cvOff = t * DrawTopSelectV1Data.CardVecDim;
            cardVecs[cvOff + 0] = cIsAtk;
            cardVecs[cvOff + 1] = cIsSkl;
            cardVecs[cvOff + 2] = cIsPwr;
            cardVecs[cvOff + 3] = cIsStatus;
            cardVecs[cvOff + 4] = cIsCurse;
            cardVecs[cvOff + 5] = cCostNorm;
            cardVecs[cvOff + 6] = cIs0Cost;
            cardVecs[cvOff + 7] = cPlayableNow;
            cardVecs[cvOff + 8] = cDmgNorm;
            cardVecs[cvOff + 9] = cBlkNorm;
            cardVecs[cvOff + 10] = cDrawNorm;
            cardVecs[cvOff + 11] = cUpgF;
            cardVecs[cvOff + 12] = w.CardTbl[csOff + ScIsTarot];
            cardVecs[cvOff + 13] = w.CardTbl[csOff + ScIsWah];
            cardVecs[cvOff + 14] = w.CardTbl[csOff + ScIsCho];
            cardVecs[cvOff + 15] = w.CardTbl[csOff + ScIsKi];
            cardVecs[cvOff + 16] = w.CardTbl[csOff + ScIsShoot];
            cardVecs[cvOff + 17] = w.CardTbl[csOff + ScIsOrbCard];
            cardVecs[cvOff + 18] = cIsExhaust;
            cardVecs[cvOff + 19] = cIsRetain;
            cardVecs[cvOff + 20] = cIsInnate;
            cardVecs[cvOff + 21] = cIsTrash;
            cardVecs[cvOff + 22] = cRarQual;
            cardVecs[cvOff + 23] = cIsSly;
            cardVecs[cvOff + 24] = cIsEthTe;
            cardVecs[cvOff + 25] = cQual * 0.5f;

            byte role = 0;
            bool cIsMelody = (w.CardTbl[csOff + ScIsWah] + w.CardTbl[csOff + ScIsCho] + w.CardTbl[csOff + ScIsKi]) > 0.5f;
            if (cIsDraw) role |= 1 << 5;
            if (cIsMelody) role |= 1 << 6;
            if (w.CardTbl[csOff + ScIsTopdeckPlay] > 0.5f) role |= 1 << 7;

            if (cInDraw)
            {
                drawCnt += cCnt;
                drawWeightedQ += cQual * cCnt;
                if (cDrawTop0)
                {
                    role |= 1 << 0;
                    for (int k = 0; k < DrawTopSelectV1Data.CardVecDim; k++) top0Sum[k] += cardVecs[cvOff + k];
                    top0Cnt += 1f;
                    top0QSum += cQual;
                    top0AutoSelfSum += w.CardTbl[csOff + ScIsAutoTopSelf];
                }
                if (cDrawTop1)
                {
                    role |= 1 << 1;
                    top1Sum[0] += cIsAtk;
                    top1Sum[1] += cIsSkl;
                    top1Sum[2] += cIsPwr;
                    top1Sum[3] += MathF.Min(1f, cIsStatus + cIsCurse);
                    top1Sum[4] += cCostNorm;
                    top1Sum[5] += cPlayableNow;
                    top1Sum[6] += cIsTrash;
                    top1Sum[7] += cQual * 0.5f;
                    top1Cnt += 1f;
                }
            }
            if (cInHand)
            {
                role |= 1 << 2;
                handCnt += 1f;
                if (cCanPlayHand)
                {
                    if (cIsDraw) playableDrawCnt += 1f;
                    if (cIsMelody) playableMelodyCnt += 1f;
                    if (w.CardTbl[csOff + ScIsAutoTopPlay] > 0.5f) playableAutoPlayCnt += 1f;
                }
                else if (cIsTrash < 0.5f)
                {
                    role |= 1 << 4;
                    handStrongUnplayCnt += 1f;
                }
            }
            if (cInChoice)
            {
                role |= 1 << 3;
                chCnt += 1f;
                chQSum += cQual;
                if (cQual > chMaxQ) chMaxQ = cQual;
                if (cQual < chMinQ) chMinQ = cQual;
            }
            cardRole[t] = role;
        }

        // 6. Summaries
        float hasTop0 = top0Cnt > 0.5f ? 1f : 0f;
        float top0Inv = 1f / MathF.Max(1f, top0Cnt);
        float[] top0Vec = new float[DrawTopSelectV1Data.CardVecDim];
        for (int k = 0; k < DrawTopSelectV1Data.CardVecDim; k++) top0Vec[k] = top0Sum[k] * top0Inv;
        float top0Q = top0QSum * top0Inv;
        bool top0IsAutoSelf = top0AutoSelfSum > 0.5f;

        float hasTop1 = top1Cnt > 0.5f ? 1f : 0f;
        float top1Inv = 1f / MathF.Max(1f, top1Cnt);
        float[] top1Vec = new float[8];
        for (int k = 0; k < 8; k++) top1Vec[k] = top1Sum[k] * top1Inv;

        float avgDrawQ = drawWeightedQ / MathF.Max(1f, drawCnt);
        float hasDrawInHand = playableDrawCnt > 0.5f ? 1f : 0f;
        float hasMelodyInHand = playableMelodyCnt > 0.5f ? 1f : 0f;
        bool hasAutoPlayHand = playableAutoPlayCnt > 0.5f;

        float hasAutoTop = (hasLute || hasMotif || hasMayhem || potDchaos || hasAutoPlayHand || top0IsAutoSelf) ? 1f : 0f;
        float hasLuteF = hasLute ? 1f : 0f;

        float top0BeatsAvg = hasTop0 * Math.Clamp(top0Q - avgDrawQ, -1.5f, 1.5f);
        float top0IsTrash = top0Vec[21];
        float top0CostNorm = top0Vec[5];
        float top0Playable = top0Vec[7];
        float top0QHalf = top0Vec[25];

        float top0AutoVal = hasTop0 * hasAutoTop * (1f - top0IsTrash)
            * Math.Clamp(0.5f + top0CostNorm + top0QHalf, 0f, 2.5f);
        float top0DrawNowVal = hasTop0 * hasDrawInHand * top0Playable * (1f - top0IsTrash);

        // 7. Branch 1: Global DrawTop + SelectPolarity (52 dims -> glob_in_out on P_tok[glob], glob_post_out on h[glob])
        if (globTok >= 0)
        {
            Span<float> gIn = stackalloc float[DrawTopSelectV1Data.GlobDim];
            gIn[0] = hasTop0;
            for (int k = 0; k < DrawTopSelectV1Data.CardVecDim; k++) gIn[1 + k] = top0Vec[k];
            gIn[27] = hasTop1;
            for (int k = 0; k < 8; k++) gIn[28 + k] = top1Vec[k];
            gIn[36] = hasDrawInHand;
            gIn[37] = hasMelodyInHand;
            gIn[38] = hasAutoTop;
            gIn[39] = hasLuteF;
            gIn[40] = top0BeatsAvg;
            gIn[41] = top0AutoVal;
            gIn[42] = top0DrawNowVal;
            gIn[43] = hasZeroEn;
            gIn[44] = Symlog(drawCnt) * (1f / 3f);
            gIn[45] = isCsel ? 1f : 0f;
            gIn[46] = isPosSel;
            gIn[47] = isNegSel;
            gIn[48] = isNeuSel;
            gIn[49] = isPutTop;
            gIn[50] = isPutTopHand;
            gIn[51] = isPutTopHand * hasZeroEn;

            float gAbsSum = 0f;
            for (int k = 0; k < DrawTopSelectV1Data.GlobDim; k++) gAbsSum += MathF.Abs(gIn[k]);
            if (gAbsSum > 0f)
            {
                Span<float> gLn = stackalloc float[DrawTopSelectV1Data.GlobDim];
                Span<float> gHid = stackalloc float[DrawTopSelectV1Data.GlobHid];
                LayerNormNoAffine(gIn, gLn);
                LinearInto(gLn, w.GlobInW, w.GlobInB, gHid, DrawTopSelectV1Data.GlobDim, DrawTopSelectV1Data.GlobHid);
                GeluTanhInPlace(gHid);

                LinearNoBiasInto(gHid, w.GlobInOutW, tmpD, DrawTopSelectV1Data.GlobHid, d);
                AddInPlace(P_tok.AsSpan(globTok * d, d), tmpD, d);

                dts1PostGlobal ??= new float[d];
                LinearNoBiasInto(gHid, w.GlobPostOutW, tmpD, DrawTopSelectV1Data.GlobHid, d);
                AddInPlace(dts1PostGlobal, tmpD, d);
            }
        }

        // 8. Branches 1b (DRAW top0/1), 2 (CHOICE), 3 (HAND)
        float chMeanQ = chQSum / MathF.Max(1f, chCnt);
        float chMulti = chCnt >= 1.5f ? 1f : 0f;

        Span<float> dIn = stackalloc float[DrawTopSelectV1Data.DrawDim];
        Span<float> dLn = stackalloc float[DrawTopSelectV1Data.DrawDim];
        Span<float> dHid = stackalloc float[DrawTopSelectV1Data.DrawHid];

        Span<float> cIn = stackalloc float[DrawTopSelectV1Data.ChoiceDim];
        Span<float> cLn = stackalloc float[DrawTopSelectV1Data.ChoiceDim];
        Span<float> cHid = stackalloc float[DrawTopSelectV1Data.ChoiceHid];

        Span<float> hIn = stackalloc float[DrawTopSelectV1Data.HandDim];
        Span<float> hLn = stackalloc float[DrawTopSelectV1Data.HandDim];
        Span<float> hHid = stackalloc float[DrawTopSelectV1Data.HandHid];

        for (int t = 0; t < T; t++)
        {
            byte role = cardRole[t];
            if (role == 0) continue;

            int cvOff = t * DrawTopSelectV1Data.CardVecDim;
            float cQual = cardQuality[t];

            // Branch 1b: Zone.DRAW POS=0 / POS=1
            if ((role & 0x03) != 0)
            {
                dIn[0] = (role & (1 << 0)) != 0 ? 1f : 0f;
                dIn[1] = (role & (1 << 1)) != 0 ? 1f : 0f;
                dIn[2] = cardVecs[cvOff + 7];
                dIn[3] = cardVecs[cvOff + 21];
                dIn[4] = Math.Clamp(cQual - avgDrawQ, -1.5f, 1.5f);
                dIn[5] = hasDrawInHand;
                dIn[6] = hasAutoTop;
                dIn[7] = hasLuteF;
                dIn[8] = hasZeroEn;
                dIn[9] = cardVecs[cvOff + 5];
                dIn[10] = cardVecs[cvOff + 6];
                dIn[11] = cardVecs[cvOff + 25];

                LayerNormNoAffine(dIn, dLn);
                LinearInto(dLn, w.DrawInW, w.DrawInB, dHid, DrawTopSelectV1Data.DrawDim, DrawTopSelectV1Data.DrawHid);
                GeluTanhInPlace(dHid);
                LinearNoBiasInto(dHid, w.DrawTokOutW, tmpD, DrawTopSelectV1Data.DrawHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);
            }

            // Branch 2: Zone.CHOICE
            if ((role & (1 << 3)) != 0)
            {
                int ro = t * W;
                float cPlayableNow = cardVecs[cvOff + 7];
                float cIsTrash = cardVecs[cvOff + 21];
                float cIsSly = cardVecs[cvOff + 23];

                float choiceFromHand = (w.IdPileHand > 0 && raw[ro + w.CPile] == w.IdPileHand) ? 1f : 0f;
                float unplayGood = (inCombat ? 1f : 0f) * (1f - cPlayableNow) * (1f - cIsTrash);
                float candRelQ = Math.Clamp(cQual - chMeanQ, -1.5f, 1.5f) * chMulti;
                float candIsBest = (cQual >= chMaxQ - 1e-4f ? 1f : 0f) * chMulti;
                float candIsWorst = (cQual <= chMinQ + 1e-4f ? 1f : 0f) * chMulti;
                float signedRelQ = polaritySign * candRelQ;
                float signedTrash = polaritySign * (-cIsTrash);
                float topdeckHandSyn = isPutTopHand * (1f - cIsTrash) * (hasZeroEn + 0.5f * unplayGood + 0.5f * hasAutoTop);
                float discardSlySyn = isDiscPrompt * cIsSly;

                for (int k = 0; k < DrawTopSelectV1Data.CardVecDim; k++) cIn[k] = cardVecs[cvOff + k];
                cIn[26] = isPosSel;
                cIn[27] = isNegSel;
                cIn[28] = isNeuSel;
                cIn[29] = polaritySign;
                cIn[30] = isPutTop;
                cIn[31] = isPutTopHand;
                cIn[32] = isDiscPrompt;
                cIn[33] = choiceFromHand;
                cIn[34] = hasZeroEn;
                cIn[35] = cPlayableNow;
                cIn[36] = unplayGood;
                cIn[37] = candRelQ;
                cIn[38] = candIsBest;
                cIn[39] = candIsWorst;
                cIn[40] = signedRelQ;
                cIn[41] = signedTrash;
                cIn[42] = topdeckHandSyn;
                cIn[43] = discardSlySyn;
                cIn[44] = hasTop0;
                cIn[45] = top0IsTrash;
                cIn[46] = top0CostNorm;
                cIn[47] = top0Playable;
                cIn[48] = top0QHalf;
                cIn[49] = top0BeatsAvg;
                cIn[50] = hasAutoTop;
                cIn[51] = hasLuteF;
                cIn[52] = hasDrawInHand;
                cIn[53] = raw[ro + w.CSelCnt] > 0 ? 1f : 0f;

                LayerNormNoAffine(cIn, cLn);
                LinearInto(cLn, w.ChoiceInW, w.ChoiceInB, cHid, DrawTopSelectV1Data.ChoiceDim, DrawTopSelectV1Data.ChoiceHid);
                GeluTanhInPlace(cHid);
                LinearNoBiasInto(cHid, w.ChoiceTokOutW, tmpD, DrawTopSelectV1Data.ChoiceHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);

                dts1CardLogitTok ??= new float[T];
                dts1CardLogitTok[t] += Dot(cHid, w.ChoiceLogitOutW);
            }

            // Branch 3: Zone.HAND
            if ((role & (1 << 2)) != 0)
            {
                float cPlayableNow = cardVecs[cvOff + 7];
                float isStrongUnplay = (role & (1 << 4)) != 0 ? 1f : 0f;
                float isDraw = (role & (1 << 5)) != 0 ? 1f : 0f;
                float isMelody = (role & (1 << 6)) != 0 ? 1f : 0f;
                float isTopdeckPlay = (role & (1 << 7)) != 0 ? 1f : 0f;

                float otherStrongUnplayFrac = MathF.Max(0f, handStrongUnplayCnt - isStrongUnplay) / MathF.Max(1f, handCnt - 1f);
                float hIsTopdeckE0 = isTopdeckPlay * cPlayableNow * hasZeroEn;
                float hDrawGoodTop0 = isDraw * cPlayableNow * hasTop0 * (1f - top0IsTrash) * top0Playable;
                float hMelLuteGood = isMelody * cPlayableNow * hasLuteF * hasTop0 * (1f - top0IsTrash);
                float hMelLuteTrash = isMelody * cPlayableNow * hasLuteF * hasTop0 * top0IsTrash;

                for (int k = 0; k < DrawTopSelectV1Data.CardVecDim; k++) hIn[k] = cardVecs[cvOff + k];
                hIn[26] = hasTop0;
                hIn[27] = top0Vec[0];
                hIn[28] = top0Vec[1];
                hIn[29] = top0Vec[2];
                hIn[30] = top0IsTrash;
                hIn[31] = top0CostNorm;
                hIn[32] = top0Vec[6];
                hIn[33] = top0Playable;
                hIn[34] = top0QHalf;
                hIn[35] = top0BeatsAvg;
                hIn[36] = hasZeroEn;
                hIn[37] = hIsTopdeckE0;
                hIn[38] = hDrawGoodTop0;
                hIn[39] = hMelLuteGood;
                hIn[40] = hMelLuteTrash;
                hIn[41] = otherStrongUnplayFrac;

                LayerNormNoAffine(hIn, hLn);
                LinearInto(hLn, w.HandInW, w.HandInB, hHid, DrawTopSelectV1Data.HandDim, DrawTopSelectV1Data.HandHid);
                GeluTanhInPlace(hHid);
                LinearNoBiasInto(hHid, w.HandTokOutW, tmpD, DrawTopSelectV1Data.HandHid, d);
                AddInPlace(P_tok.AsSpan(t * d, d), tmpD, d);

                dts1CardLogitTok ??= new float[T];
                dts1CardLogitTok[t] += Dot(hHid, w.HandLogitOutW);
            }
        }
    }
}
