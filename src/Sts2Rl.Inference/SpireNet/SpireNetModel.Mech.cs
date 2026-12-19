using System;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;
using static Sts2Rl.Inference.TensorOps;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class MechSharedState
{
    public int ActSeatNum;
    public bool HasActSeat;
    public float[] Seat = new float[16];
    public float[] Turn = new float[4];
    public bool HasTurnRow;
    public bool[] IsRelOwn = Array.Empty<bool>();

    public byte[] TokRole = Array.Empty<byte>(); // [T]: 1 = act_player, 2 = enemy_alive
    public bool[] IsEnemyAlive = Array.Empty<bool>();
    public bool[] PwOnP = Array.Empty<bool>();
    public bool[] PwOnE = Array.Empty<bool>();
    public float[] Orb = new float[19];
    public bool[] CInHand = Array.Empty<bool>();
    public bool[] POwned = Array.Empty<bool>();
    public bool[] PUsable = Array.Empty<bool>();
}

public sealed partial class SpireNetModel
{
    // Seat summary indices matching relic_mech.py S_*
    private const int SHp = 0, SMaxHp = 1, SBlock = 2, SEnergy = 3, SHand = 4;
    private const int SCardsP = 5, SAtkP = 6, SGold = 7, SOrbCap = 8, SPotSlots = 9;
    private const int SStars = 10, SStarsG = 11, SArrAvail = 12, SMelody = 13, SDraw = 14, SExhaust = 15;
    private const int SlyKeywordBit = 1 << 5;
    private const int MapDpSteps = 16;

    private MechSharedState BuildMechShared(SpireNetSample sample)
    {
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        var sh = new MechSharedState
        {
            IsRelOwn = new bool[N],
            TokRole = new byte[T],
            IsEnemyAlive = new bool[N],
            PwOnP = new bool[N],
            PwOnE = new bool[N],
            CInHand = new bool[N],
            POwned = new bool[N],
            PUsable = new bool[N],
        };

        // 1. Primary acting seat (lowest seat id with acts & 1 != 0)
        int minSeat = 999;
        for (int r = 0; r < T; r++)
        {
            if (types[r] == EntSeat && (raw[r * W + ms.SActs] & 1) != 0)
            {
                int sid = raw[r * W + ms.SSeat];
                if (sid < minSeat) minSeat = sid;
            }
        }
        sh.HasActSeat = minSeat < 999;
        sh.ActSeatNum = sh.HasActSeat ? minSeat : 0;

        // 2. Acting-seat summary (16 cols)
        for (int r = 0; r < T; r++)
        {
            if (types[r] == EntSeat && (raw[r * W + ms.SActs] & 1) != 0 && raw[r * W + ms.SSeat] == sh.ActSeatNum)
            {
                int ro = r * W;
                for (int c = 0; c < ms.SeatCols.Length && c < 16; c++)
                {
                    sh.Seat[c] += raw[ro + ms.SeatCols[c]];
                }
            }
        }

        // 3. TURN calc summary (4 cols)
        if (ms.HasTurn && ms.TurnCols.Length >= 4)
        {
            for (int r = 0; r < N; r++)
            {
                if (types[r] == EntTurn)
                {
                    int r0 = rel[r * 3];
                    if (r0 >= 0 && r0 < T)
                    {
                        sh.HasTurnRow = true;
                        int ro = r * W;
                        for (int c = 0; c < 4; c++) sh.Turn[c] += raw[ro + ms.TurnCols[c]];
                    }
                }
            }
        }

        // 4. Owned relics, creature roles, cards, potions
        for (int r = 0; r < T; r++)
        {
            int ty = types[r];
            int ro = r * W;
            if (ty == EntRelic)
            {
                if (raw[ro + ms.RZone] == ItemZoneOwned
                    && raw[ro + ms.RSeat] == sh.ActSeatNum
                    && (raw[ro + ms.RFlags] & RelicFlagUsedUp) == 0)
                {
                    sh.IsRelOwn[r] = true;
                }
            }
            else if (ty == EntCreature)
            {
                int kind = raw[ro + ms.CrKind];
                bool alive = raw[ro + ms.CrAlive] == 1;
                if (kind == CreatureKindPlayer && raw[ro + ms.CrSeat] == sh.ActSeatNum)
                {
                    sh.TokRole[r] = 1;
                }
                else if (alive && kind == CreatureKindEnemy)
                {
                    sh.IsEnemyAlive[r] = true;
                    sh.TokRole[r] = 2;
                }
            }
            else if (ty == EntCard)
            {
                if (raw[ro + ms.CZone] == ZoneHand && raw[ro + ms.CSeat] == sh.ActSeatNum)
                {
                    sh.CInHand[r] = true;
                }
            }
            else if (ty == EntPotion)
            {
                if (raw[ro + ms.PtZone] == ItemZoneOwned && raw[ro + ms.PtSeat] == sh.ActSeatNum)
                {
                    sh.POwned[r] = true;
                    if ((raw[ro + ms.PtFlags] & PotionFlagUsable) != 0) sh.PUsable[r] = true;
                }
            }
        }

        // 5. Power masks
        for (int r = 0; r < N; r++)
        {
            if (types[r] == EntPower)
            {
                int r0 = rel[r * 3];
                if (r0 >= 0 && r0 < T)
                {
                    byte role = sh.TokRole[r0];
                    if (role == 1) sh.PwOnP[r] = true;
                    else if (role == 2) sh.PwOnE[r] = true;
                }
            }
        }

        // 6. Orbs summary (19 cols)
        if (ms.OrbTypeTbl != null)
        {
            int maxPos = -1;
            for (int r = 0; r < T; r++)
            {
                if (types[r] == EntOrb && raw[r * W + ms.OrbSeat] == sh.ActSeatNum)
                {
                    int pos = raw[r * W + ms.OrbPos];
                    if (pos > maxPos) maxPos = pos;
                }
            }
            for (int r = 0; r < T; r++)
            {
                if (types[r] == EntOrb && raw[r * W + ms.OrbSeat] == sh.ActSeatNum)
                {
                    int ro = r * W;
                    int oid = Math.Clamp((int)raw[ro + ms.OrbId], 0, ms.NOrbRows - 1);
                    int pos = raw[ro + ms.OrbPos];
                    float pas = MathF.Max(0f, raw[ro + ms.OrbPas]);
                    float evo = MathF.Max(0f, raw[ro + ms.OrbEvo]);
                    int oBase = oid * 5;
                    float tf = ms.OrbTypeTbl[oBase + 0];
                    float tl = ms.OrbTypeTbl[oBase + 1];
                    float td = ms.OrbTypeTbl[oBase + 2];
                    float tp = ms.OrbTypeTbl[oBase + 3];
                    float tg = ms.OrbTypeTbl[oBase + 4];

                    sh.Orb[0] += 1f;
                    sh.Orb[1] += tf; sh.Orb[2] += tl; sh.Orb[3] += td; sh.Orb[4] += tp; sh.Orb[5] += tg;
                    sh.Orb[6] += tf * pas;
                    sh.Orb[7] += tl * pas;
                    sh.Orb[8] += td * evo;
                    sh.Orb[9] += tg * pas;
                    if (pos == 0)
                    {
                        sh.Orb[10] += tf; sh.Orb[11] += tl; sh.Orb[12] += td; sh.Orb[13] += tp; sh.Orb[14] += tg;
                        sh.Orb[15] += evo;
                        sh.Orb[16] += td * evo;
                        sh.Orb[17] += tf * evo;
                    }
                    if (pos == maxPos && maxPos >= 0)
                    {
                        sh.Orb[18] += evo;
                    }
                }
            }
        }

        return sh;
    }

    private void ApplyRelicMech(
        SpireNetSample sample, MechSharedState sh,
        float[] H, float[] globalPre, float[] globalPost, float[] tmpD)
    {
        RelicMechData rm = _relicMech!;
        int N = sample.NRows;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;

        float[] gPool = new float[20];
        float[] gPoolV2 = new float[4];
        float[] relicFeat = new float[72];

        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntRelic) continue;
            int ro = r * W;
            int rid = Math.Clamp((int)raw[ro + rm.RRid], 0, rm.NRelicRows - 1);
            int cnt = raw[ro + rm.RCnt];
            int status = raw[ro + rm.RStatus];
            int zone = raw[ro + rm.RZone];
            int flags = raw[ro + rm.RFlags];

            int thresh = rm.RelicThresh[rid];
            bool isCd = rm.RelicCountdown[rid] != 0;
            bool isRepTurn = rm.IsRepTurn[rid] != 0;
            bool hasCnt = cnt >= 0;
            bool hasTh = thresh > 0;
            int thPos = Math.Max(1, thresh);
            bool hasBoth = hasCnt && hasTh;
            int cntEff = (isRepTurn && hasBoth) ? (cnt % thPos) : cnt;
            int rem = isCd ? Math.Max(0, cntEff) : Math.Max(0, thresh - cntEff);

            bool isScT7 = rm.V2 && rm.IdStoneCalendar > 0 && rid == rm.IdStoneCalendar
                && !hasCnt && rm.ActiveStatusId > 0 && status == rm.ActiveStatusId;
            if (isScT7) rem = 0;

            int cntIdx = hasCnt ? Math.Clamp(cnt, 0, 16) : 17;
            int remIdx = (hasBoth || isScT7) ? Math.Clamp(rem, 0, 10) + 1 : 0;
            bool isArmedB = (hasBoth && rem == 1) || isScT7;
            bool isPreArmedB = hasBoth && rem == 2;
            float ratio = (float)cntEff / thPos;
            float progress = isScT7 ? 1f
                : (hasBoth ? (isCd ? Math.Clamp(1f - ratio, 0f, 1f) : Math.Clamp(ratio, 0f, 2f)) : 0f);

            // Entity-level feature (72 dims): [32 mech | 16 cnt_emb | 16 rem_emb | 8 flags]
            Array.Copy(rm.RelicMechTbl, rid * 32, relicFeat, 0, 32);
            Array.Copy(rm.CntEmbW, cntIdx * 16, relicFeat, 32, 16);
            Array.Copy(rm.RemEmbW, remIdx * 16, relicFeat, 48, 16);
            relicFeat[64] = hasCnt ? 1f : 0f;
            relicFeat[65] = hasTh ? 1f : 0f;
            relicFeat[66] = isArmedB ? 1f : 0f;
            relicFeat[67] = isPreArmedB ? 1f : 0f;
            relicFeat[68] = progress;
            relicFeat[69] = status == rm.ActiveStatusId ? 1f : 0f;
            relicFeat[70] = (flags & 1) != 0 ? 1f : 0f;
            relicFeat[71] = zone == ItemZoneOwned ? 1f : 0f;

            LinearNoBiasInto(relicFeat, rm.RelicInW, tmpD, 72, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);

            if (sh.IsRelOwn[r])
            {
                float s0 = 1f, s1 = isArmedB ? 1f : 0f, s2 = isPreArmedB ? 1f : 0f;
                int gmOff = rid * 20;
                for (int c = 0; c < 20; c++)
                {
                    int si = rm.GScaleIdx[c];
                    float sc = si == 0 ? s0 : (si == 1 ? s1 : s2);
                    gPool[c] += rm.GMechTable[gmOff + c] * sc;
                }
                if (rm.V2)
                {
                    if (rm.IdBrilliantScarf > 0 && rid == rm.IdBrilliantScarf && (cnt == 5 || (rm.ActiveStatusId > 0 && status == rm.ActiveStatusId))) gPoolV2[0] += 1f;
                    if (rm.IdMetronome > 0 && rid == rm.IdMetronome && cnt == 6) gPoolV2[1] += 1f;
                    if (rm.IdJossPaper > 0 && rid == rm.IdJossPaper && hasCnt && (cnt % 5) == 4) gPoolV2[2] += 1f;
                    if (rm.IdGalacticDust > 0 && rid == rm.IdGalacticDust && hasCnt && (cnt % 10) == 9) gPoolV2[3] += 1f;
                }
            }
        }

        for (int c = 0; c < 20; c++) gPool[c] = Math.Clamp(gPool[c], 0f, 1f);
        float[] gFeat = new float[rm.GlobalInDim];
        Array.Copy(gPool, 0, gFeat, 0, 20);

        bool hs = sh.HasActSeat;
        float sp0 = (hs && (sh.Seat[SMaxHp] - sh.Seat[SHp]) >= 15f) ? 1f : 0f;
        float sp1 = (hs && sh.Seat[SEnergy] >= 1f) ? 1f : 0f;
        float sp2 = (hs && sh.Seat[SCardsP] == 3f) ? 1f : 0f;
        float sp3 = (hs && sh.Seat[SAtkP] == 0f) ? 1f : 0f;
        float sp4 = (hs && sh.Seat[SBlock] < 10f) ? 1f : 0f;
        float sp5 = (hs && sh.Seat[SHand] == 1f) ? 1f : 0f;
        float turnZeroInc = (sh.HasTurnRow && sh.Turn[0] <= 0f) ? 1f : 0f;
        float turnSafe = (sh.HasTurnRow && sh.Turn[3] <= 0f) ? 1f : 0f;

        float g0s1 = gPool[0] * sp1;
        float g14s2 = gPool[14] * sp2;
        gFeat[20] = gPool[3] * sp0;
        gFeat[21] = g0s1;
        gFeat[22] = g14s2;
        gFeat[23] = gPool[16] * sp3;
        gFeat[24] = gPool[18] * sp4;
        gFeat[25] = gPool[17] * sp5;
        gFeat[26] = g0s1 * turnZeroInc;
        gFeat[27] = g0s1 * turnSafe;
        gFeat[28] = g14s2 * turnSafe;
        if (rm.V2 && rm.GlobalInDim >= 33)
        {
            for (int c = 0; c < 4; c++) gFeat[29 + c] = Math.Clamp(gPoolV2[c], 0f, 1f);
        }

        LinearNoBiasInto(gFeat, rm.GlobalInW, tmpD, rm.GlobalInDim, d);
        AddInPlace(globalPre, tmpD, d);
        LinearNoBiasInto(gFeat, rm.GlobalPostW, tmpD, rm.GlobalInDim, d);
        AddInPlace(globalPost, tmpD, d);
    }

    private void ApplyClassMech(
        SpireNetSample sample, MechSharedState sh,
        float[] H, float[] globalPre, float[] globalPost, float[] tmpD)
    {
        ClassMechData cm = _classMech!;
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        float seatHp = MathF.Max(0f, sh.Seat[SHp]);
        float seatBlk = MathF.Max(0f, sh.Seat[SBlock]);
        float orbCap = MathF.Max(0f, sh.Seat[SOrbCap]);
        float potSlots = MathF.Max(0f, sh.Seat[SPotSlots]);
        float stars = MathF.Max(0f, sh.Seat[SStars]);
        float starsG = MathF.Max(0f, sh.Seat[SStarsG]);
        float arrAvailSeat = MathF.Max(0f, sh.Seat[SArrAvail]);
        int melodyBits = Math.Clamp(((int)MathF.Round(sh.Seat[SMelody])) & 7, 0, 7);

        float turnInc = sh.HasTurnRow ? MathF.Max(0f, sh.Turn[0]) : 0f;
        float turnEblk = sh.HasTurnRow ? MathF.Max(0f, sh.Turn[1]) : 0f;
        float turnEdmg = sh.HasTurnRow ? MathF.Max(0f, sh.Turn[2]) : 0f;
        float turnLossNow = sh.HasTurnRow ? MathF.Max(0f, sh.Turn[3]) : 0f;

        // 1. Powers & Vars -> doomByTok, cardVarBuf, player power stats
        float accB = 0f, strB = 0f, platingB = 0f;
        float[] doomByTok = new float[T];
        float[] cardVarBuf = new float[T * 4];
        float[] varFeat = new float[28];

        for (int r = 0; r < N; r++)
        {
            int ty = types[r];
            int ro = r * W;
            if (ty == EntPower)
            {
                int r0 = rel[r * 3];
                if (r0 < 0 || r0 >= T) continue;
                int pid = raw[ro + ms.PwPid];
                float amt = raw[ro + ms.PwAmt];
                if (cm.IdDoom > 0 && pid == cm.IdDoom) doomByTok[r0] += MathF.Max(0f, amt);
                if (sh.PwOnP[r])
                {
                    if (cm.IdAccuracy > 0 && pid == cm.IdAccuracy) accB += amt;
                    if (cm.IdStrength > 0 && pid == cm.IdStrength) strB += amt;
                    if (cm.IdPlating > 0 && pid == cm.IdPlating) platingB += MathF.Max(0f, amt);
                }
            }
            else if (ty == EntVar)
            {
                int vid = Math.Clamp((int)raw[ro + cm.VVid], 0, cm.NVarRows - 1);
                int vshown = raw[ro + cm.VShown];
                bool isEnch = (raw[ro + cm.VFlags] & VarFlagEnchantment) != 0;
                int vBkt = vshown < 0 ? 18 : (vshown > 16 ? 17 : Math.Clamp(vshown, 0, 16));

                Array.Copy(cm.VarValEmbW, vBkt * 16, varFeat, 0, 16);
                Array.Copy(cm.VarFlagsTbl, vid * 10, varFeat, 16, 10);
                varFeat[26] = vshown == 0 ? 1f : 0f;
                varFeat[27] = vshown > 0 ? 1f : 0f;
                LinearNoBiasInto(varFeat, cm.VarInW, tmpD, 28, d);
                AddInPlace(H.AsSpan(r * d, d), tmpD, d);

                int r0 = rel[r * 3];
                if (r0 >= 0 && r0 < T && !isEnch && raw[ro + cm.VTgt] < 0)
                {
                    float pos = MathF.Max(0f, vshown);
                    int vaOff = vid * 4;
                    int dstOff = r0 * 4;
                    for (int c = 0; c < 4; c++) cardVarBuf[dstOff + c] += cm.VarAggTbl[vaOff + c] * pos;
                }
            }
        }

        // Orichalcum end-of-turn block
        float oriB = 0f;
        for (int r = 0; r < T; r++)
        {
            if (!sh.IsRelOwn[r]) continue;
            int rid = raw[r * W + cm.RRid];
            if (cm.IdOrichalcum > 0 && rid == cm.IdOrichalcum) oriB += 6f;
            if (cm.IdFakeOrichalcum > 0 && rid == cm.IdFakeOrichalcum) oriB += 3f;
        }
        float oriActive = seatBlk <= 0f ? oriB : 0f;

        // 2. Creatures (Doom & Osty)
        float ostyAliveCount = 0f, ostyHpB = 0f, ostyRatioB = 0f, nDoomLethalB = 0f, sumDoomRatioB = 0f, sumEnemyEhpB = 0f;
        float[] crFeat = new float[12];
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntCreature) continue;
            int ro = r * W;
            int kind = raw[ro + ms.CrKind];
            bool alive = raw[ro + ms.CrAlive] == 1;
            bool hit = raw[ro + ms.CrHit] == 1;
            float hp = raw[ro + ms.CrHp];
            float maxHp = raw[ro + cm.CrMaxHp];
            float blk = MathF.Max(0f, raw[ro + ms.CrBlock]);
            float doom = doomByTok[r];
            bool hasHp = hp >= 0f;
            float hpPos = MathF.Max(1f, hp);
            bool hasDoom = doom > 0f && alive;
            bool doomLethal = hasDoom && hasHp && doom >= hp;
            float doomRatio = (hasDoom && hasHp) ? Math.Clamp(doom / hpPos, 0f, 2f) : 0f;
            float doomGap = (hasDoom && hasHp) ? MathF.Max(0f, hp - doom) : 0f;

            bool isEnemy = sh.IsEnemyAlive[r];
            bool isOsty = alive && kind == CreatureKindPet && raw[ro + ms.CrSeat] == sh.ActSeatNum
                && (cm.OstyModelVal <= 0 || raw[ro + cm.CrModel] == cm.OstyModelVal);
            float ostyHpRow = (isOsty && hasHp) ? hp : 0f;
            float ostyMaxRow = (isOsty && maxHp > 0f) ? maxHp : 1f;
            float ostyRatioRow = (isOsty && hasHp) ? Math.Clamp(ostyHpRow / ostyMaxRow, 0f, 2f) : 0f;
            float enemyEhpRow = (isEnemy && hasHp) ? (hp + blk) : 0f;
            bool enemyDoomLethal = isEnemy && doomLethal;

            crFeat[0] = hasDoom ? 1f : 0f;
            crFeat[1] = doomLethal ? 1f : 0f;
            crFeat[2] = doomRatio;
            crFeat[3] = Symlog(doom);
            crFeat[4] = Symlog(doomGap);
            crFeat[5] = isOsty ? 1f : 0f;
            crFeat[6] = Symlog(ostyHpRow);
            crFeat[7] = ostyRatioRow;
            crFeat[8] = (isEnemy && hit) ? 1f : 0f;
            crFeat[9] = Symlog(enemyEhpRow);
            crFeat[10] = (isEnemy && blk > 0f) ? 1f : 0f;
            crFeat[11] = enemyDoomLethal ? 1f : 0f;

            LinearNoBiasInto(crFeat, cm.CreatureInW, tmpD, 12, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);

            if (isOsty) ostyAliveCount += 1f;
            ostyHpB += ostyHpRow;
            ostyRatioB += ostyRatioRow;
            if (enemyDoomLethal) nDoomLethalB += 1f;
            if (isEnemy) sumDoomRatioB += doomRatio;
            sumEnemyEhpB += enemyEhpRow;
        }
        float ostyAliveB = ostyAliveCount > 0.5f ? 1f : 0f;
        ostyRatioB = Math.Clamp(ostyRatioB, 0f, 2f);

        // 3. Arrows
        float arrBuf0 = 0f, arrAway = 0f, arrDest = 0f;
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntArrow || raw[r * W + cm.ArrSeat] != sh.ActSeatNum) continue;
            int st = raw[r * W + cm.ArrStatus];
            if (cm.IdArrAvail > 0 && st == cm.IdArrAvail) arrBuf0 += 1f;
            if (cm.IdArrAway > 0 && st == cm.IdArrAway) arrAway += 1f;
            if (cm.IdArrDest > 0 && st == cm.IdArrDest) arrDest += 1f;
        }
        float arrAvail = MathF.Max(arrAvailSeat, arrBuf0);

        // 4. Cards & Potions
        float hasKtCount = 0f, ktShivsB = 0f, ktEstDmgB = 0f, hasSbCount = 0f, sbDmgB = 0f, nShootHandB = 0f;
        float[] cardFeat = new float[32];
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntCard) continue;
            int ro = r * W;
            int cid = Math.Clamp((int)raw[ro + cm.CId], 0, cm.NCardRows - 1);
            bool inHand = sh.CInHand[r];
            bool canPlay = inHand && (raw[ro + cm.CHFlags] & HandFlagCanPlay) != 0;
            float up = MathF.Max(0f, raw[ro + cm.CUp]);
            float cShivs = inHand ? cardVarBuf[r * 4 + 0] : 0f;
            float cDmg = inHand ? cardVarBuf[r * 4 + 1] : 0f;
            float cHits = cardVarBuf[r * 4 + 2] > 0.5f ? cardVarBuf[r * 4 + 2] : 1f;
            float cDynVal = inHand ? cardVarBuf[r * 4 + 3] : 0f;

            bool isKt = inHand && cm.IdKnifeTrap > 0 && cid == cm.IdKnifeTrap;
            bool isSb = inHand && cm.IdSovBlade > 0 && cid == cm.IdSovBlade;
            bool isShootPlay = canPlay && cm.CFoolShootTbl[cid] != 0;
            float replayMult = 1f + MathF.Max(0f, raw[ro + cm.CReplay]);
            float sbTotDmg = isSb ? cDmg * cHits * replayMult : 0f;
            float ktBase = up > 0.5f ? 6f : 4f;
            float ktEstDmg = isKt ? cShivs * MathF.Max(0f, ktBase + accB + strB) : 0f;

            Array.Copy(cm.CardMechTbl, cid * 24, cardFeat, 0, 24);
            cardFeat[24] = inHand ? 1f : 0f;
            cardFeat[25] = canPlay ? 1f : 0f;
            cardFeat[26] = Symlog(cShivs);
            cardFeat[27] = cShivs >= 3f ? 1f : 0f;
            cardFeat[28] = Symlog(sbTotDmg);
            cardFeat[29] = Symlog(ktEstDmg);
            cardFeat[30] = Symlog(cDynVal);
            cardFeat[31] = isShootPlay ? 1f : 0f;

            LinearNoBiasInto(cardFeat, cm.CardInW, tmpD, 32, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);

            if (inHand)
            {
                if (isKt) { hasKtCount += 1f; ktShivsB += cShivs; ktEstDmgB += ktEstDmg; }
                if (isSb) { hasSbCount += 1f; sbDmgB += sbTotDmg; }
                if (isShootPlay) nShootHandB += 1f;
            }
        }
        float hasKtB = hasKtCount > 0.5f ? 1f : 0f;
        float hasSbB = hasSbCount > 0.5f ? 1f : 0f;

        // Potions summary first (needed by potion live features)
        float nPotHeld = 0f, nPotUsable = 0f, potOfferCount = 0f;
        for (int r = 0; r < T; r++)
        {
            if (types[r] == EntPotion)
            {
                if (sh.POwned[r]) nPotHeld += 1f;
                if (sh.PUsable[r]) nPotUsable += 1f;
                if (raw[r * W + ms.PtZone] == ItemZoneOffer) potOfferCount += 1f;
            }
            else if (types[r] == EntOption && raw[r * W + cm.OptRefT] == TPotions)
            {
                potOfferCount += 1f;
            }
        }
        float hasPotOffer = potOfferCount > 0.5f ? 1f : 0f;
        float potFull = (potSlots > 0.5f && nPotHeld >= potSlots) ? 1f : 0f;

        float[] potFeat = new float[16];
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntPotion) continue;
            int pid = Math.Clamp((int)raw[r * W + cm.PtId], 0, cm.NPotionRows - 1);
            Array.Copy(cm.PotionMechTbl, pid * 12, potFeat, 0, 12);
            potFeat[12] = sh.POwned[r] ? 1f : 0f;
            potFeat[13] = sh.PUsable[r] ? 1f : 0f;
            potFeat[14] = potFull;
            potFeat[15] = hasPotOffer;
            LinearNoBiasInto(potFeat, cm.PotionInW, tmpD, 16, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);
        }

        // 5. Global 68-dim: 52 numeric + 8 arrow_emb + 8 melody_emb
        float nOrbs = sh.Orb[0], nFrost = sh.Orb[1], nLight = sh.Orb[2], nDark = sh.Orb[3], nPlas = sh.Orb[4], nGlass = sh.Orb[5];
        float frostPas = sh.Orb[6], lightPas = sh.Orb[7], darkEvo = sh.Orb[8];
        float frontFrost = sh.Orb[10], frontLight = sh.Orb[11], frontDark = sh.Orb[12], frontPlas = sh.Orb[13], frontEvo = sh.Orb[15];

        float freeOrbSlots = MathF.Max(0f, orbCap - nOrbs);
        float orbsFull = (orbCap > 0.5f && nOrbs >= orbCap) ? 1f : 0f;
        float frostInEblk = MathF.Max(0f, turnEblk - (platingB + oriActive));
        float extraFrost = MathF.Max(0f, frostPas - frostInEblk);
        float incAfterFrost = MathF.Max(0f, turnInc + turnEdmg - seatBlk - turnEblk - extraFrost);
        float frostCovers = (turnInc > 0f && frostPas > 0f && incAfterFrost <= 0f) ? 1f : 0f;
        float frostSavesLethal = (seatHp > 0f && turnLossNow >= seatHp && incAfterFrost < seatHp) ? 1f : 0f;

        float incAfterOsty = MathF.Max(0f, turnLossNow);
        float rawNoOsty = MathF.Max(0f, turnInc + turnEdmg - seatBlk - turnEblk);
        float ostyCovers = (ostyHpB > 0f && rawNoOsty > 0f && incAfterOsty <= 0f) ? 1f : 0f;
        float ostySavesLethal = (ostyHpB > 0f && seatHp > 0f && rawNoOsty >= seatHp && incAfterOsty < seatHp) ? 1f : 0f;

        float melWah = (melodyBits & 1);
        float melCho = ((melodyBits >> 1) & 1);
        float melKi = ((melodyBits >> 2) & 1);
        int arrIdx = Math.Clamp((int)MathF.Round(arrAvail), 0, 9);

        float[] gFeat = new float[68];
        gFeat[0] = nOrbs * 0.1f;
        gFeat[1] = orbCap * 0.1f;
        gFeat[2] = freeOrbSlots * 0.1f;
        gFeat[3] = orbsFull;
        gFeat[4] = nFrost * 0.2f;
        gFeat[5] = nLight * 0.2f;
        gFeat[6] = nDark * 0.2f;
        gFeat[7] = nPlas * 0.2f;
        gFeat[8] = nGlass * 0.2f;
        gFeat[9] = Symlog(frostPas);
        gFeat[10] = Math.Clamp(frostPas * 0.05f, 0f, 4f);
        gFeat[11] = Symlog(lightPas);
        gFeat[12] = Symlog(darkEvo);
        gFeat[13] = frontFrost;
        gFeat[14] = frontLight;
        gFeat[15] = frontDark;
        gFeat[16] = frontPlas;
        gFeat[17] = Symlog(frontEvo);
        gFeat[18] = Symlog(incAfterFrost);
        gFeat[19] = Math.Clamp(incAfterFrost / MathF.Max(1f, seatHp), 0f, 2f);
        gFeat[20] = frostCovers;
        gFeat[21] = frostSavesLethal;
        gFeat[22] = ostyAliveB;
        gFeat[23] = Symlog(ostyHpB);
        gFeat[24] = ostyRatioB;
        gFeat[25] = Symlog(incAfterOsty);
        gFeat[26] = ostyCovers;
        gFeat[27] = ostySavesLethal;
        gFeat[28] = Math.Clamp(nDoomLethalB, 0f, 5f) * 0.2f;
        gFeat[29] = Math.Clamp(sumDoomRatioB, 0f, 4f) * 0.25f;
        gFeat[30] = arrAvail > 0.5f ? 1f : 0f;
        gFeat[31] = arrAway * 0.2f;
        gFeat[32] = arrDest * 0.2f;
        gFeat[33] = melWah;
        gFeat[34] = melCho;
        gFeat[35] = melKi;
        gFeat[36] = (melWah + melCho + melKi) / 3f;
        gFeat[37] = nShootHandB > arrAvail ? 1f : 0f;
        gFeat[38] = Symlog(stars);
        gFeat[39] = stars >= 1f ? 1f : 0f;
        gFeat[40] = stars >= 3f ? 1f : 0f;
        gFeat[41] = Symlog(starsG);
        gFeat[42] = hasSbB;
        gFeat[43] = Symlog(sbDmgB);
        gFeat[44] = hasKtB;
        gFeat[45] = Symlog(ktShivsB);
        gFeat[46] = Symlog(ktEstDmgB);
        gFeat[47] = Math.Clamp(ktEstDmgB / MathF.Max(1f, sumEnemyEhpB), 0f, 2f);
        gFeat[48] = Math.Clamp(nPotHeld / MathF.Max(1f, potSlots), 0f, 2f);
        gFeat[49] = potFull;
        gFeat[50] = hasPotOffer;
        gFeat[51] = Math.Clamp(nPotUsable / 3f, 0f, 2f);
        Array.Copy(cm.ArrowEmbW, arrIdx * 8, gFeat, 52, 8);
        Array.Copy(cm.MelodyEmbW, melodyBits * 8, gFeat, 60, 8);

        LinearNoBiasInto(gFeat, cm.GlobalInW, tmpD, 68, d);
        AddInPlace(globalPre, tmpD, d);
        LinearNoBiasInto(gFeat, cm.GlobalPostW, tmpD, 68, d);
        AddInPlace(globalPost, tmpD, d);
    }

    private void ApplyTacticalMech(
        SpireNetSample sample, MechSharedState sh,
        float[] H, float[] globalPre, float[] globalPost, float[] tmpD)
    {
        TacticalMechData tm = _tacticalMech!;
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        int kindB = 0;
        for (int r = 0; r < T; r++)
        {
            if (types[r] == EntGlobal) kindB += raw[r * W + tm.GKind];
        }
        float isShopB = kindB == KindShop ? 1f : 0f;
        float isRestB = kindB == KindRest ? 1f : 0f;
        float isCardRewB = kindB == KindCardReward ? 1f : 0f;

        float seatHp = MathF.Max(0f, sh.Seat[SHp]);
        float seatBlk = MathF.Max(0f, sh.Seat[SBlock]);
        float seatGold = MathF.Max(0f, sh.Seat[SGold]);
        float orbCap = MathF.Max(0f, sh.Seat[SOrbCap]);
        float drawCnt = sh.Seat[SDraw];
        float exhaustCnt = MathF.Max(0f, sh.Seat[SExhaust]);

        // 1. Weakest hittable enemy & poison total
        float minEhp = 1e9f;
        float totEnemyPoison = 0f;
        for (int r = 0; r < T; r++)
        {
            if (!sh.IsEnemyAlive[r]) continue;
            int ro = r * W;
            totEnemyPoison += MathF.Max(0f, raw[ro + tm.CrPoison]);
            float hp = raw[ro + ms.CrHp];
            if (raw[ro + ms.CrHit] == 1 && hp > 0f && hp < minEhp) minEhp = hp;
        }
        bool hasEnemy = minEhp < 1e8f;
        int firstWeakTok = T + 1;
        float weakestEhpBlk = 1e9f;
        float darkTgtHp = 0f, darkTgtBlk = 0f;
        for (int r = 0; r < T; r++)
        {
            if (!sh.IsEnemyAlive[r]) continue;
            int ro = r * W;
            float hp = raw[ro + ms.CrHp];
            if (raw[ro + ms.CrHit] == 1 && hp > 0f && hp <= minEhp + 0.5f)
            {
                float blk = MathF.Max(0f, raw[ro + ms.CrBlock]);
                if (hp + blk < weakestEhpBlk) weakestEhpBlk = hp + blk;
                if (r < firstWeakTok)
                {
                    firstWeakTok = r;
                    darkTgtHp = hp;
                    darkTgtBlk = blk;
                }
            }
        }

        // 2. PowerMech (per-power 42-dim + 23 global flags + dark_orb_fix target powers)
        bool darkIntang = false, darkBuffer = false, darkSlippery = false;
        float darkHpCap = 1e9f;
        float[] pwG = new float[23];
        float[] pwFeat = new float[42];

        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntPower) continue;
            int r0 = rel[r * 3];
            if (r0 < 0 || r0 >= T) continue;
            int ro = r * W;
            int pid = Math.Clamp((int)raw[ro + ms.PwPid], 0, tm.NPowerRows - 1);
            int amt = raw[ro + ms.PwAmt];
            bool onP = sh.PwOnP[r];
            bool onE = sh.PwOnE[r];

            if (tm.DarkOrbFix && r0 == firstWeakTok)
            {
                if (amt > 0)
                {
                    if (tm.IdIntangible > 0 && pid == tm.IdIntangible) darkIntang = true;
                    if (tm.IdBuffer > 0 && pid == tm.IdBuffer) darkBuffer = true;
                    if (tm.IdSlippery > 0 && pid == tm.IdSlippery) darkSlippery = true;
                    if (tm.IdHardToKill > 0 && pid == tm.IdHardToKill && amt < darkHpCap) darkHpCap = amt;
                }
                if (amt >= 0 && tm.IdHardenedShell > 0 && pid == tm.IdHardenedShell && amt < darkHpCap)
                {
                    darkHpCap = amt;
                }
            }

            int pwBkt = amt < -4 ? 0 : (amt > 16 ? 22 : Math.Clamp(amt + 5, 1, 21));
            Array.Copy(tm.PowerMechTbl, pid * 20, pwFeat, 0, 20);
            pwFeat[20] = amt == 0 ? 1f : 0f;
            pwFeat[21] = amt == 1 ? 1f : 0f;
            pwFeat[22] = amt == 2 ? 1f : 0f;
            pwFeat[23] = amt < 0 ? 1f : 0f;
            pwFeat[24] = onP ? 1f : 0f;
            pwFeat[25] = onE ? 1f : 0f;
            Array.Copy(tm.PwAmtEmbW, pwBkt * 16, pwFeat, 26, 16);
            LinearNoBiasInto(pwFeat, tm.PowerInW, tmpD, 42, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);

            int pgOff = pid * 23;
            for (int c = 0; c < 23; c++)
            {
                int mi = tm.PwGMaskIdx[c];
                bool ok = mi switch
                {
                    0 => onP,
                    1 => onP && amt == 1,
                    2 => onE,
                    3 => onE && amt == 1,
                    4 => onE && amt <= 0,
                    _ => false
                };
                if (ok) pwG[c] += tm.PwGTable[pgOff + c];
            }
        }
        for (int c = 0; c < 23; c++) pwG[c] = Math.Clamp(pwG[c], 0f, 1f);

        // 3. ForecastMultiHitFix (8-dim per Ent.FORECAST + 6 global threat features)
        float[] fcG = new float[6];
        if (tm.HasForecast && tm.ForecastFixInW != null)
        {
            float expT1 = 0f, expT2 = 0f, maxT1 = 0f, multiT1 = 0f;
            float[] fcFeat = new float[8];
            for (int r = 0; r < N; r++)
            {
                if (types[r] != EntForecast) continue;
                int r0 = rel[r * 3];
                if (r0 < 0 || r0 >= T) continue;
                int ro = r * W;
                int dmgI = raw[ro + tm.FcDmg0];
                int hitsI = raw[ro + tm.FcHits];
                float prob = Math.Clamp((float)raw[ro + tm.FcProb], 0f, 10000f) * 1e-4f;
                int ah = raw[ro + tm.FcAhead];
                bool isAtk = dmgI >= 0;
                float tot = isAtk ? MathF.Max(0f, dmgI) * MathF.Max(1f, hitsI) : 0f;
                float exp = tot * prob;
                bool isMulti = isAtk && hitsI > 1;

                fcFeat[0] = Symlog(exp);
                fcFeat[1] = Symlog(tot);
                fcFeat[2] = prob;
                fcFeat[3] = isMulti ? 1f : 0f;
                fcFeat[4] = ah == 1 ? 1f : 0f;
                fcFeat[5] = ah == 2 ? 1f : 0f;
                fcFeat[6] = exp >= 15f ? 1f : 0f;
                fcFeat[7] = tot >= 25f ? 1f : 0f;
                LinearNoBiasInto(fcFeat, tm.ForecastFixInW, tmpD, 8, d);
                AddInPlace(H.AsSpan(r * d, d), tmpD, d);

                if (isAtk && ah == 1)
                {
                    expT1 += exp;
                    if (tot > maxT1) maxT1 = tot;
                    if (isMulti) multiT1 += 1f;
                }
                else if (isAtk && ah == 2)
                {
                    expT2 += exp;
                }
            }
            fcG[0] = Symlog(expT1);
            fcG[1] = Symlog(maxT1);
            fcG[2] = Symlog(expT2);
            fcG[3] = (seatHp > 0f && expT1 >= seatHp) ? 1f : 0f;
            fcG[4] = (seatHp > 0f && expT1 >= 0.5f * seatHp) ? 1f : 0f;
            fcG[5] = Math.Clamp(multiT1, 0f, 4f) * 0.25f;
        }

        // 4. Exact 16-Step Map DAG Path DP
        float[] mapG = new float[4];
        bool anyMapNode = false;
        for (int r = 0; r < T; r++) if (types[r] == EntMapNode) { anyMapNode = true; break; }
        if (anyMapNode)
        {
            const float Big = 32f;
            bool[] isMn = new bool[T];
            bool[] isReach = new bool[T];
            bool[] isCurr = new bool[T];
            bool hasCurrAny = false;
            float[] base6 = new float[T * 6]; // [elite, rest, shop, unk, quest, fight]

            for (int r = 0; r < T; r++)
            {
                if (types[r] != EntMapNode) continue;
                isMn[r] = true;
                int ro = r * W;
                int pt = Math.Clamp((int)raw[ro + tm.MnType], 0, tm.NMpRows - 1);
                int st = raw[ro + tm.MnState];
                int fl = raw[ro + tm.MnFlags];
                int mpOff = pt * 5;
                base6[r * 6 + 0] = tm.MpTypeTbl[mpOff + 0];
                base6[r * 6 + 1] = tm.MpTypeTbl[mpOff + 1];
                base6[r * 6 + 2] = tm.MpTypeTbl[mpOff + 2];
                base6[r * 6 + 3] = tm.MpTypeTbl[mpOff + 3];
                base6[r * 6 + 4] = (fl & MapNodeFlagQuest) != 0 ? 1f : 0f;
                base6[r * 6 + 5] = tm.MpTypeTbl[mpOff + 4];
                if (st == MapNodeStateReachable) isReach[r] = true;
                if (st == MapNodeStateCurrent) { isCurr[r] = true; hasCurrAny = true; }
            }

            bool[] hasOut = new bool[T];
            bool[] dirFromCurr = new bool[T];
            int ne = sample.NEdges;
            for (int ei = 0; ei < ne; ei++)
            {
                if (sample.Edges[ei * 3 + 2] != 0) continue;
                int u = sample.Edges[ei * 3 + 0];
                int v = sample.Edges[ei * 3 + 1];
                if (u >= 0 && u < T && v >= 0 && v < T)
                {
                    hasOut[u] = true;
                    if (isCurr[u]) dirFromCurr[v] = true;
                }
            }

            float[] dp = new float[T * 12];
            float[] nxt = new float[T * 12];
            for (int r = 0; r < T; r++)
            {
                if (!isMn[r]) continue;
                int dOff = r * 12;
                int bOff = r * 6;
                for (int c = 0; c < 6; c++) dp[dOff + c] = base6[bOff + c];
                dp[dOff + 6] = base6[bOff + 1]; // rest
                dp[dOff + 7] = Big - base6[bOff + 0];
                dp[dOff + 8] = base6[bOff + 0] > 0.5f ? Big : 0f;
                dp[dOff + 9] = base6[bOff + 1] > 0.5f ? Big : 0f;
                dp[dOff + 10] = base6[bOff + 2] > 0.5f ? Big : 0f;
                dp[dOff + 11] = base6[bOff + 4] > 0.5f ? Big : 0f;
            }

            for (int step = 0; step < MapDpSteps; step++)
            {
                Array.Clear(nxt, 0, nxt.Length);
                for (int ei = 0; ei < ne; ei++)
                {
                    if (sample.Edges[ei * 3 + 2] != 0) continue;
                    int u = sample.Edges[ei * 3 + 0];
                    int v = sample.Edges[ei * 3 + 1];
                    if (u < 0 || u >= T || v < 0 || v >= T) continue;
                    int uOff = u * 12, vOff = v * 12;
                    for (int c = 0; c < 12; c++)
                    {
                        if (dp[vOff + c] > nxt[uOff + c]) nxt[uOff + c] = dp[vOff + c];
                    }
                }
                for (int r = 0; r < T; r++)
                {
                    int dOff = r * 12;
                    if (!isMn[r])
                    {
                        for (int c = 0; c < 12; c++) dp[dOff + c] = 0f;
                        continue;
                    }
                    int bOff = r * 6;
                    float el = base6[bOff + 0], re = base6[bOff + 1], sh0 = base6[bOff + 2], qu = base6[bOff + 4];
                    for (int c = 0; c < 6; c++) dp[dOff + c] = Math.Clamp(base6[bOff + c] + nxt[dOff + c], 0f, Big);
                    dp[dOff + 6] = Math.Clamp(re + (el > 0.5f ? 0f : nxt[dOff + 6]), 0f, 1f);
                    dp[dOff + 7] = Math.Clamp(hasOut[r] ? (-el + nxt[dOff + 7]) : (Big - el), -Big, Big);
                    dp[dOff + 8] = Math.Clamp(nxt[dOff + 8] - 1f, el > 0.5f ? Big : 0f, Big);
                    dp[dOff + 9] = Math.Clamp(nxt[dOff + 9] - 1f, re > 0.5f ? Big : 0f, Big);
                    dp[dOff + 10] = Math.Clamp(nxt[dOff + 10] - 1f, sh0 > 0.5f ? Big : 0f, Big);
                    dp[dOff + 11] = Math.Clamp(nxt[dOff + 11] - 1f, qu > 0.5f ? Big : 0f, Big);
                }
            }

            float[] mpFeat = new float[16];
            for (int r = 0; r < T; r++)
            {
                if (!isMn[r]) continue;
                int dOff = r * 12;
                float minEl = Big - dp[dOff + 7];
                float dEl = Big - dp[dOff + 8], dRe = Big - dp[dOff + 9], dSh = Big - dp[dOff + 10], dQu = Big - dp[dOff + 11];
                bool dElOk = dEl < Big - 0.5f, dReOk = dRe < Big - 0.5f, dShOk = dSh < Big - 0.5f, dQuOk = dQu < Big - 0.5f;
                bool needsFlight = isReach[r] && hasCurrAny && !dirFromCurr[r];

                mpFeat[0] = Math.Clamp(dp[dOff + 0] * 0.25f, 0f, 2f);
                mpFeat[1] = Math.Clamp(minEl * 0.25f, 0f, 2f);
                mpFeat[2] = Math.Clamp(dp[dOff + 1] * 0.25f, 0f, 2f);
                mpFeat[3] = Math.Clamp(dp[dOff + 2] * 0.25f, 0f, 2f);
                mpFeat[4] = Math.Clamp(dp[dOff + 3] * 0.15f, 0f, 2f);
                mpFeat[5] = Math.Clamp(dp[dOff + 4] * 0.5f, 0f, 2f);
                mpFeat[6] = Math.Clamp(dp[dOff + 5] * 0.1f, 0f, 2f);
                mpFeat[7] = dElOk ? dEl * 0.1f : 0f;
                mpFeat[8] = dElOk ? 1f : 0f;
                mpFeat[9] = dReOk ? dRe * 0.1f : 0f;
                mpFeat[10] = dReOk ? 1f : 0f;
                mpFeat[11] = dShOk ? dSh * 0.1f : 0f;
                mpFeat[12] = dQuOk ? dQu * 0.1f : 0f;
                mpFeat[13] = dQuOk ? 1f : 0f;
                mpFeat[14] = dp[dOff + 6];
                mpFeat[15] = needsFlight ? 1f : 0f;

                LinearNoBiasInto(mpFeat, tm.MapDpInW, tmpD, 16, d);
                AddInPlace(H.AsSpan(r * d, d), tmpD, d);

                if (isReach[r])
                {
                    if (mpFeat[0] > mapG[0]) mapG[0] = mpFeat[0];
                    if (mpFeat[2] > mapG[1]) mapG[1] = mpFeat[2];
                    if (mpFeat[13] > mapG[2]) mapG[2] = mpFeat[13];
                    if (mpFeat[15] > mapG[3]) mapG[3] = mpFeat[15];
                }
            }
        }

        // 5. Relic flags, Foul Potion, Options (Event + Shop), Orbs, Hand Sly/Shiv
        float[] relFlagsB = new float[4];
        for (int r = 0; r < T; r++)
        {
            if (!sh.IsRelOwn[r]) continue;
            int ro = r * W;
            int rid = Math.Clamp((int)raw[ro + tm.RRid], 0, tm.NRelicRows - 1);
            int rfOff = rid * 4;
            relFlagsB[0] += tm.RelFlagTbl[rfOff + 0];
            relFlagsB[1] += tm.RelFlagTbl[rfOff + 1] * (raw[ro + tm.RCnt] == 1 ? 1f : 0f);
            relFlagsB[2] += tm.RelFlagTbl[rfOff + 2];
            relFlagsB[3] += tm.RelFlagTbl[rfOff + 3];
        }
        for (int c = 0; c < 4; c++) relFlagsB[c] = Math.Clamp(relFlagsB[c], 0f, 1f);
        float mawBank = relFlagsB[0], paelsWing = relFlagsB[1], goldCables = relFlagsB[2], restBonus = relFlagsB[3];

        float foulUsable = 0f;
        for (int r = 0; r < T; r++)
        {
            if (sh.PUsable[r] && tm.IdFoulPotion > 0 && raw[r * W + tm.PtId] == tm.IdFoulPotion)
            {
                foulUsable = 1f;
                break;
            }
        }

        float[] optFeat = new float[28];
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntOption) continue;
            int ro = r * W;
            int okind = raw[ro + tm.OptKind];
            int ofl = raw[ro + tm.OptFlags];
            float price = raw[ro + tm.OptPrice];

            Array.Clear(optFeat, 0, 28);
            if (okind == OptionKindEventOption)
            {
                int evId = Math.Clamp(raw[ro + tm.OptKey] - tm.EventOptOff, 0, tm.NEventOptRows - 1);
                Array.Copy(tm.EventOptMechTbl, evId * 20, optFeat, 0, 20);
            }
            if (okind == OptionKindShopEntry && price >= 0f)
            {
                float remGold = MathF.Max(0f, seatGold - price);
                bool canAff = seatGold >= price && (ofl & OptionFlagStocked) != 0;
                optFeat[20] = 1f;
                optFeat[21] = canAff ? 1f : 0f;
                optFeat[22] = canAff ? Symlog(remGold) : 0f;
                optFeat[23] = Math.Clamp(price / MathF.Max(1f, seatGold), 0f, 2f);
                optFeat[24] = (canAff && remGold >= 75f) ? 1f : 0f;
                optFeat[25] = (ofl & OptionFlagOnSale) != 0 ? 1f : 0f;
                optFeat[26] = mawBank;
                optFeat[27] = foulUsable;
            }
            LinearNoBiasInto(optFeat, tm.OptionInW, tmpD, 28, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);
        }

        float nOrbsB = sh.Orb[1] + sh.Orb[2] + sh.Orb[3] + sh.Orb[4] + sh.Orb[5];
        bool orbsFullB = orbCap > 0.5f && nOrbsB >= orbCap;
        float glassPas = sh.Orb[9];
        float frontIsGlass = Math.Clamp(sh.Orb[14], 0f, 1f);
        float frontDarkEvo = sh.Orb[16];
        float darkKillsWeakest;
        if (tm.DarkOrbFix)
        {
            float darkDmg = darkIntang ? MathF.Min(frontDarkEvo, 1f) : frontDarkEvo;
            float darkUnblk = MathF.Max(0f, darkDmg - darkTgtBlk);
            float darkHpLost = MathF.Min(darkUnblk, darkHpCap);
            if (darkSlippery) darkHpLost = MathF.Min(darkHpLost, 1f);
            if (darkBuffer) darkHpLost = 0f;
            darkKillsWeakest = (hasEnemy && frontDarkEvo > 0f && darkHpLost >= darkTgtHp) ? 1f : 0f;
        }
        else
        {
            darkKillsWeakest = (hasEnemy && frontDarkEvo > 0f && frontDarkEvo >= weakestEhpBlk) ? 1f : 0f;
        }
        float uniqueOrbTypes = 0f;
        for (int c = 1; c <= 5; c++) if (sh.Orb[c] > 0.5f) uniqueOrbTypes += 1f;
        float overflowEvoBlk = orbsFullB ? sh.Orb[17] : 0f;
        float overflowEvoEng = (orbsFullB && sh.Orb[13] > 0.5f) ? 1f : 0f;

        float slyInHand = 0f, nShivsHand = 0f;
        for (int r = 0; r < T; r++)
        {
            if (!sh.CInHand[r]) continue;
            int ro = r * W;
            if ((raw[ro + tm.CKw] & SlyKeywordBit) != 0) slyInHand = 1f;
            if (tm.IdShiv > 0 && raw[ro + tm.CId] == tm.IdShiv) nShivsHand += 1f;
        }

        float[] gFeat = new float[48];
        Array.Copy(pwG, 0, gFeat, 0, 23);
        gFeat[23] = Symlog(totEnemyPoison);
        Array.Copy(fcG, 0, gFeat, 24, 6);
        Array.Copy(mapG, 0, gFeat, 30, 4);
        gFeat[34] = Symlog(glassPas);
        gFeat[35] = frontIsGlass;
        gFeat[36] = darkKillsWeakest;
        gFeat[37] = Symlog(sh.Orb[18]);
        gFeat[38] = uniqueOrbTypes * 0.2f;
        gFeat[39] = Symlog(overflowEvoBlk);
        gFeat[40] = overflowEvoEng;
        gFeat[41] = goldCables;
        gFeat[42] = slyInHand;
        gFeat[43] = drawCnt == 0f ? 1f : 0f;
        gFeat[44] = Math.Clamp(nShivsHand, 0f, 10f) * 0.1f;
        gFeat[45] = Symlog(seatBlk);
        gFeat[46] = Symlog(exhaustCnt);
        gFeat[47] = Math.Clamp(
            isShopB * mawBank + isShopB * foulUsable + isCardRewB * paelsWing + isRestB * restBonus,
            0f, 2f);

        LinearNoBiasInto(gFeat, tm.GlobalInW, tmpD, 48, d);
        AddInPlace(globalPre, tmpD, d);
        LinearNoBiasInto(gFeat, tm.GlobalPostW, tmpD, 48, d);
        AddInPlace(globalPost, tmpD, d);
    }

    private void ApplyFoolMech(
        SpireNetSample sample, MechSharedState sh,
        float[] H, float[] globalPre, float[] globalPost, float[] tmpD)
    {
        FoolMechData fm = _foolMech!;
        MechSharedMeta ms = _mechShared!;
        int N = sample.NRows;
        int T = sample.NTokens;
        int W = sample.Width;
        int d = DModel;
        short[] raw = sample.Raw;
        int[] types = sample.Types;
        int[] rel = sample.Rel;

        bool inCombat = false;
        float arrAvailCnt = 0f;
        for (int r = 0; r < T; r++)
        {
            if (types[r] == EntGlobal && raw[r * W + fm.GInCombat] > 0) inCombat = true;
            if (types[r] == EntArrow && raw[r * W + fm.ArrSeat] == sh.ActSeatNum
                && fm.IdArrAvail > 0 && raw[r * W + fm.ArrStatus] == fm.IdArrAvail) arrAvailCnt += 1f;
        }
        float arrAvailB = MathF.Max(MathF.Max(0f, sh.Seat[SArrAvail]), arrAvailCnt);

        // Player Fool powers + enemy Impaled/DislikeYou
        float aimB = 0f, stretchB = 0f, quietusB = 0f, honingB = 0f, serratedB = 0f;
        float expArrB = 0f, kiVerseB = 0f, lullSongB = 0f, yahB = 0f, extraTurnB = 0f;
        int[] impMinHit = new int[T];
        Array.Fill(impMinHit, 999);
        float[] dlyCount = new float[T];

        for (int r = 0; r < N; r++)
        {
            if (types[r] != EntPower) continue;
            int r0 = rel[r * 3];
            if (r0 < 0 || r0 >= T) continue;
            int ro = r * W;
            int pid = raw[ro + ms.PwPid];
            int amtI = raw[ro + ms.PwAmt];
            float amt = MathF.Max(0f, amtI);

            if (sh.PwOnP[r])
            {
                if (fm.IdAim > 0 && pid == fm.IdAim) aimB += amt;
                if (fm.IdStretch > 0 && pid == fm.IdStretch) stretchB += amt;
                if (fm.IdQuietus > 0 && pid == fm.IdQuietus) quietusB += amt;
                if (fm.IdHoning > 0 && pid == fm.IdHoning) honingB += amt;
                if (fm.IdSerrated > 0 && pid == fm.IdSerrated) serratedB += amt;
                if (fm.IdExplosiveArr > 0 && pid == fm.IdExplosiveArr) expArrB += amt;
                if (fm.IdKiVerse > 0 && pid == fm.IdKiVerse) kiVerseB += amt;
                if ((fm.IdLullaby > 0 && pid == fm.IdLullaby) || (fm.IdSongPath > 0 && pid == fm.IdSongPath)) lullSongB += amt;
                if (fm.IdYah > 0 && pid == fm.IdYah) yahB += amt;
                if (fm.IdExtraTurn > 0 && pid == fm.IdExtraTurn) extraTurnB += amt;
            }
            if (sh.PwOnE[r])
            {
                int r1 = rel[r * 3 + 1];
                bool appOk = r1 < 0 || r1 >= T || sh.TokRole[r1] == 1;
                if (fm.IdImpaled > 0 && pid == fm.IdImpaled && appOk)
                {
                    int h = Math.Max(0, amtI);
                    if (h < impMinHit[r0]) impMinHit[r0] = h;
                }
                if (fm.IdDislikeYou > 0 && pid == fm.IdDislikeYou && amt > 0f) dlyCount[r0] += 1f;
            }
        }

        // Creature 6-dim features + impaled counts
        float nImpaledEnemies = 0f, impHit1Count = 0f;
        float[] crFeat = new float[6];
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntCreature || !sh.IsEnemyAlive[r] || !inCombat) continue;
            int hc = impMinHit[r];
            bool isImp = hc < 999;
            crFeat[0] = isImp ? 1f : 0f;
            crFeat[1] = (isImp && hc == 1) ? 1f : 0f;
            crFeat[2] = (isImp && hc == 2) ? 1f : 0f;
            crFeat[3] = (isImp && hc == 3) ? 1f : 0f;
            crFeat[4] = (isImp && serratedB > 0f) ? 1f : 0f;
            crFeat[5] = dlyCount[r] > 0.5f ? 1f : 0f;
            LinearNoBiasInto(crFeat, fm.CreatureInW, tmpD, 6, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);

            if (isImp) nImpaledEnemies += 1f;
            if (isImp && hc == 1) impHit1Count += 1f;
        }

        // Pass 1 over cards: deck density (12) + hand aggregates
        float[] deckSum = new float[12];
        float trueShootPlayB = 0f, dislodgePlayB = 0f, nSadnessHandB = 0f, sadPayoffPlayB = 0f, nJoyHandB = 0f;
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntCard) continue;
            int ro = r * W;
            int cid = Math.Clamp((int)raw[ro + fm.CId], 0, fm.NCardRows - 1);
            int cOff = cid * 23;
            int zone = raw[ro + fm.CZone];
            float cnt = MathF.Max(1f, raw[ro + fm.CCnt]);
            bool ownSeat = raw[ro + fm.CSeat] == sh.ActSeatNum;
            bool isDeck = ownSeat && (inCombat ? (zone >= ZoneHand && zone <= ZonePlay) : zone == ZoneDeck);
            if (isDeck)
            {
                for (int k = 0; k < 12; k++) deckSum[k] += fm.FoolCardTbl[cOff + fm.DeckColsIdx[k]] * cnt;
            }
            if (sh.CInHand[r] && inCombat)
            {
                bool canPlay = (raw[ro + fm.CHFlags] & HandFlagCanPlay) != 0;
                if (canPlay && fm.FoolCardTbl[cOff + 0] > 0.5f) trueShootPlayB += 1f;   // F_TRUE_SHOOT
                if (canPlay && fm.FoolCardTbl[cOff + 6] > 0.5f) dislodgePlayB += 1f;    // F_DISLODGE
                if (fm.FoolCardTbl[cOff + 16] > 0.5f) nSadnessHandB += cnt;             // F_IS_SADNESS
                if (canPlay && fm.FoolCardTbl[cOff + 12] > 0.5f) sadPayoffPlayB += 1f;  // F_SADNESS_PAYOFF
                if (fm.IdJoy > 0 && cid == fm.IdJoy) nJoyHandB += 1f;
            }
        }

        // Pass 2 over cards: 27-dim per card token
        float[] cardFeat = new float[27];
        for (int r = 0; r < T; r++)
        {
            if (types[r] != EntCard) continue;
            int ro = r * W;
            int cid = Math.Clamp((int)raw[ro + fm.CId], 0, fm.NCardRows - 1);
            int cOff = cid * 23;
            Array.Copy(fm.FoolCardTbl, cOff, cardFeat, 0, 23);
            bool inHand = sh.CInHand[r] && inCombat;
            bool canPlay = inHand && (raw[ro + fm.CHFlags] & HandFlagCanPlay) != 0;
            bool isTrueShoot = canPlay && fm.FoolCardTbl[cOff + 0] > 0.5f;
            bool isDisOrImp = canPlay && (fm.FoolCardTbl[cOff + 6] > 0.5f || fm.FoolCardTbl[cOff + 7] > 0.5f);
            bool isSadPay = canPlay && fm.FoolCardTbl[cOff + 12] > 0.5f;

            cardFeat[23] = isTrueShoot ? 1f : 0f;
            cardFeat[24] = (isTrueShoot && (aimB > 0f || quietusB > 0f)) ? 1f : 0f;
            cardFeat[25] = (isDisOrImp && nImpaledEnemies > 0.5f) ? 1f : 0f;
            cardFeat[26] = (isSadPay && nSadnessHandB > 0.5f) ? 1f : 0f;
            LinearNoBiasInto(cardFeat, fm.CardInW, tmpD, 27, d);
            AddInPlace(H.AsSpan(r * d, d), tmpD, d);
        }

        // Global 32-dim: 12 deck density + 20 live combat
        float[] gFeat = new float[32];
        for (int k = 0; k < 12; k++) gFeat[k] = Symlog(deckSum[k]);
        if (inCombat)
        {
            gFeat[12] = trueShootPlayB * 0.25f;
            gFeat[13] = trueShootPlayB > arrAvailB ? 1f : 0f;
            gFeat[14] = Symlog(aimB);
            gFeat[15] = (aimB > 0f && trueShootPlayB > 0.5f) ? 1f : 0f;
            gFeat[16] = Symlog(stretchB);
            gFeat[17] = stretchB > 0f ? 1f : 0f;
            gFeat[18] = quietusB > 0f ? 1f : 0f;
            gFeat[19] = Symlog(honingB);
            gFeat[20] = Symlog(serratedB);
            gFeat[21] = Symlog(expArrB);
            gFeat[22] = kiVerseB > 0f ? 1f : 0f;
            gFeat[23] = lullSongB > 0f ? 1f : 0f;
            gFeat[24] = nImpaledEnemies * 0.25f;
            gFeat[25] = impHit1Count > 0.5f ? 1f : 0f;
            gFeat[26] = (dislodgePlayB > 0.5f && nImpaledEnemies > 0.5f) ? 1f : 0f;
            gFeat[27] = yahB > 0f ? 1f : 0f;
            gFeat[28] = Symlog(nSadnessHandB);
            gFeat[29] = (sadPayoffPlayB > 0.5f && nSadnessHandB > 0.5f) ? 1f : 0f;
            gFeat[30] = nJoyHandB > 0.5f ? 1f : 0f;
            gFeat[31] = extraTurnB > 0f ? 1f : 0f;
        }

        LinearNoBiasInto(gFeat, fm.GlobalInW, tmpD, 32, d);
        AddInPlace(globalPre, tmpD, d);
        LinearNoBiasInto(gFeat, fm.GlobalPostW, tmpD, 32, d);
        AddInPlace(globalPost, tmpD, d);
    }
}
