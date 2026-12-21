using System;
using System.Collections.Generic;
using static Sts2Rl.Inference.SpireNet.SpireNetSchema;

namespace Sts2Rl.Inference.SpireNet;

internal sealed class SpireNetSample
{
    public required int[] Types { get; init; }       // [N]
    public required short[] Raw { get; init; }       // [N * Width]
    public required int[] Rel { get; init; }         // [N * 3], -1 = none
    public required int[] Edges { get; init; }       // [2 * nEdges * 3] = (owner, other, dir)
    public required int[] Cond { get; init; }        // [6] = asc, n_seats, char0..3
    public int Width { get; init; }
    public int NTokens { get; init; }
    public int NKids { get; init; }
    public int NVars { get; init; }
    public int NActions { get; init; }
    public int NEdges => Edges.Length / 3;
    public int NRows => Types.Length;
}

/// <summary>
/// Single-frame (B=1) exact port of spire/tokenize.py Tokenizer._encode (pooled, rf=795 with forecast/calc/route_summary).
/// </summary>
internal static class SpireNetTokenizer
{
    public static SpireNetSample Encode(SpireNetFrame frame, SpireNetModel model)
    {
        SpireNetLayoutMeta L = model.Layout;
        int width = L.Width;

        // Effective row counts per table (0..31) + virtual AHEAD slot (32)
        int[] effCounts = new int[TotalTablesWithCalc6 + 1];
        for (int t = 0; t < TotalTablesWithCalc6; t++)
        {
            effCounts[t] = frame.RowCounts[t];
        }
        if (!model.ForecastEnabled) effCounts[TForecast] = 0;
        if (!model.CalcEnabled)
        {
            effCounts[TTurn] = 0;
            effCounts[TFoe] = 0;
            effCounts[TRoute] = 0;
        }
        if (!model.StructuredObsEnabled)
        {
            effCounts[TStructRef] = 0;
        }
        if (!model.PublicInputsV2Enabled)
        {
            for (int t = TPubRun; t <= TPubParentMenu; t++) effCounts[t] = 0;
        }
        if (!model.Calc5InputsEnabled)
        {
            effCounts[TPotCalc] = 0;
            effCounts[TCardXCalc] = 0;
            effCounts[TFoeCalc5] = 0;
        }
        if (!model.Calc6InputsEnabled)
        {
            effCounts[TFoeCalc6] = 0;
            effCounts[TTurnCalc6] = 0;
        }

        // 1. Compute AHEAD 30-slot row from ROUTE + MAP_NODES *before* the combat DROP rule.
        int[]? aheadRow = model.RouteSummaryEnabled ? ComputeAheadSlots(frame, L.PtIds) : null;

        // 2. DROP rule: map_tokens == "no_combat" drops MAP_NODES, MAP_EDGES, ROUTE, PUB_MAP_NODE_ODDS when IN_COMBAT=1 && KIND!=MAP.
        if (model.DropMapInCombat && frame.InCombat && frame.Kind != KindMap)
        {
            effCounts[TMapNodes] = 0;
            effCounts[TMapEdges] = 0;
            effCounts[TRoute] = 0;
            effCounts[TPubMapNodeOdds] = 0;
        }

        effCounts[AheadTableSlot] = model.RouteSummaryEnabled ? 1 : 0;

        // 3. Build segment bases (sample-relative row indices) matching _SEG_TABS_C6 / _PV2 / _SR / _AH.
        int[] bt = new int[TotalTablesWithCalc6 + 1];
        Array.Fill(bt, -1);

        int cursor = 2; // 0 = GLOBAL, 1 = DECISION
        for (int i = 0; i < TokTables.Length; i++)
        {
            int t = TokTables[i];
            bt[t] = cursor;
            cursor += effCounts[t];
        }
        int nTokens = cursor;

        int[] kidTables =
        {
            TPowers, TIntents, TRefs, TForecast, TTurn, TFoe, TRoute, AheadTableSlot,
            TStructRef, TPubRun, TPubCardMeta, TPubFoePassive, TPubCardRowExtra, TPubMapNodeOdds, TPubParentMenu,
            TPotCalc, TCardXCalc, TFoeCalc5, TFoeCalc6, TTurnCalc6
        };
        int[] kidEnts =
        {
            EntPower, EntIntent, EntRef, EntForecast, EntTurn, EntFoe, EntRoute, EntAhead,
            EntStructRef, EntPubRun, EntPubCardMeta, EntPubFoePassive, EntPubCardRowExtra, EntPubMapNodeOdds, EntPubParentMenu,
            EntPotCalc, EntCardXCalc, EntFoeCalc5, EntFoeCalc6, EntTurnCalc6
        };
        for (int i = 0; i < kidTables.Length; i++)
        {
            int t = kidTables[i];
            bt[t] = cursor;
            cursor += effCounts[t];
        }
        int nKids = cursor - nTokens;

        int v0 = cursor;
        int nVars = effCounts[TVars];
        cursor += nVars;

        int a0 = cursor;
        int nActions = effCounts[TActions];
        cursor += nActions;

        int totalRows = cursor;
        int[] types = new int[totalRows];
        short[] raw = new short[totalRows * width];
        int[] rel = new int[totalRows * 3];
        Array.Fill(rel, -1);

        // Helper: resolve (table, row) reference to entity index (-1 if none)
        int ResolveRef(int table, int row)
        {
            if (table < 0 || table >= BaseTables || row < 0 || row >= effCounts[table]) return -1;
            int b = bt[table];
            return b >= 0 ? b + row : -1;
        }

        // Helper: saturate int32 to int16 and store into raw[entityRow, slot]
        static short Sat16(int v) => (short)Math.Clamp(v, short.MinValue, short.MaxValue);

        void CopySlotColsFromGlobal(int entRow, int entType)
        {
            int[] cols = L.SlotCols[entType];
            int rowBase = entRow * width;
            for (int j = 0; j < cols.Length; j++)
            {
                raw[rowBase + j] = Sat16(frame.GetGlobal(cols[j]));
            }
        }

        void CopySlotColsFromTable(int entRow, int entType, int table, int tRow)
        {
            int[] cols = L.SlotCols[entType];
            int rowBase = entRow * width;
            int srcBase = frame.TableWordOff[table] + tRow * NCols[table];
            int[] words = frame.Words;
            for (int j = 0; j < cols.Length; j++)
            {
                raw[rowBase + j] = Sat16(words[srcBase + cols[j]]);
            }
        }

        // 4. GLOBAL (row 0) & DECISION (row 1)
        types[0] = EntGlobal;
        CopySlotColsFromGlobal(0, EntGlobal);
        int kindSubSlot = L.DerivedSlots[EntGlobal]["kind_sub"];
        int kindVal = frame.GetGlobal(GKind);
        int subVal = Math.Clamp(frame.GetGlobal(GKindSub), 0, 15);
        raw[0 * width + kindSubSlot] = Sat16(kindVal * 16 + subVal);
        if (L.DerivedSlots[EntGlobal].TryGetValue("act_dominion", out int actDomSlot))
        {
            raw[0 * width + actDomSlot] = Sat16(frame.GetGlobal(GActDominion));
        }
        if (L.DerivedSlots[EntGlobal].TryGetValue("act_dominion_flags", out int actDomFlSlot))
        {
            raw[0 * width + actDomFlSlot] = Sat16(frame.GetGlobal(GActDominionFlags));
        }
        if (L.DerivedSlots[EntGlobal].TryGetValue("sel_enchant_id", out int selEnchIdSlot))
        {
            raw[0 * width + selEnchIdSlot] = Sat16(frame.GetGlobal(GSelEnchantId));
        }
        if (L.DerivedSlots[EntGlobal].TryGetValue("sel_enchant_amount", out int selEnchAmtSlot))
        {
            raw[0 * width + selEnchAmtSlot] = Sat16(frame.GetGlobal(GSelEnchantAmount));
        }

        types[1] = EntDecision;
        CopySlotColsFromGlobal(1, EntDecision);
        int promptSlot = L.DerivedSlots[EntDecision]["prompt_source"];
        int pCat = frame.GetGlobal(GPromptSourceCat);
        int pSid = frame.GetGlobal(GPromptSourceId);
        int pVal = (pCat > 0 && pCat < L.RefOff.Length && L.RefRows[pCat] > 0 && pSid > 0)
            ? L.RefOff[pCat] + pSid
            : 0;
        raw[1 * width + promptSlot] = Sat16(pVal);

        // Precompute which seats have >= 1 legal action
        int nSeats = effCounts[TSeats];
        bool[] seatHasAct = new bool[nSeats];
        for (int ai = 0; ai < nActions; ai++)
        {
            int s = frame.GetCell(TActions, ai, ActionColSeat);
            if (s >= 0 && s < nSeats) seatHasAct[s] = true;
        }

        // Precompute per-target VARS -> first matching ACTION index
        int[] varAct = new int[nVars];
        Array.Fill(varAct, -1);
        if (nVars > 0 && nActions > 0)
        {
            var actKeyToFirst = new Dictionary<long, int>(nActions);
            for (int ai = 0; ai < nActions; ai++)
            {
                int st = frame.GetCell(TActions, ai, ActionColSrcTable);
                int tg = frame.GetCell(TActions, ai, ActionColTgtRow);
                if (st >= 0 && tg >= 0)
                {
                    int sr = frame.GetCell(TActions, ai, ActionColSrcRow);
                    long key = (((long)st * 4096L) + sr) * 64L + tg;
                    actKeyToFirst.TryAdd(key, ai);
                }
            }
            for (int vi = 0; vi < nVars; vi++)
            {
                int vt = frame.GetCell(TVars, vi, VarColTargetRow);
                if (vt >= 0)
                {
                    int ot = frame.GetCell(TVars, vi, VarColOwnerTable);
                    int orow = frame.GetCell(TVars, vi, VarColOwnerRow);
                    long key = (((long)ot * 4096L) + orow) * 64L + vt;
                    if (actKeyToFirst.TryGetValue(key, out int matchedAct))
                    {
                        varAct[vi] = matchedAct;
                    }
                }
            }
        }

        int btCre = bt[TCreatures];
        int btSeat = bt[TSeats];
        int btCards = bt[TCards];
        int btNodes = bt[TMapNodes];
        int nCre = effCounts[TCreatures];

        // 5. Fill Token tables (SEATS..CELLS)
        int[] tokEnts = { EntSeat, EntCard, EntCreature, EntRelic, EntPotion, EntOrb, EntArrow, EntMapNode, EntOption, EntCell };
        for (int ti = 0; ti < TokTables.Length; ti++)
        {
            int t = TokTables[ti];
            int e = tokEnts[ti];
            int n = effCounts[t];
            int baseRow = bt[t];
            for (int i = 0; i < n; i++)
            {
                int r = baseRow + i;
                types[r] = e;
                CopySlotColsFromTable(r, e, t, i);
                int rBase = r * width;

                switch (t)
                {
                    case TSeats:
                    {
                        int actsSlot = L.DerivedSlots[EntSeat]["acts"];
                        int actsVal = seatHasAct[i] ? 1 : 0;
                        if (model.CoopFeatures)
                        {
                            int seatId = frame.GetCell(TSeats, i, SeatColSeat);
                            actsVal |= (frame.GetGlobal(GSeatScreen0 + seatId) << 1)
                                     | (frame.GetGlobal(GSeatStatus0 + seatId) << 5);
                        }
                        raw[rBase + actsSlot] = Sat16(actsVal);
                        int crow = frame.GetCell(TSeats, i, SeatColCreatureRow);
                        rel[r * 3 + 1] = crow >= 0 ? btCre + crow : -1;
                        break;
                    }
                    case TCards:
                    {
                        int ds = L.DerivedSlots[EntCard]["static"];
                        int dp = L.DerivedSlots[EntCard]["pile"];
                        int dg = L.DerivedSlots[EntCard]["group"];
                        int zone = frame.GetCell(TCards, i, CardColZone);
                        int aux = frame.GetCell(TCards, i, CardColAux);
                        int cid = frame.GetCell(TCards, i, CardColCardId);
                        int up = Math.Clamp(frame.GetCell(TCards, i, CardColUpgrade), 0, L.StaticCardLevels - 1);
                        raw[rBase + ds] = Sat16((cid >= 0 && cid < L.StaticCardRows)
                            ? L.StaticCardOff + cid * L.StaticCardLevels + up
                            : 0);
                        raw[rBase + dp] = Sat16(zone == ZoneChoice ? aux : 0);
                        raw[rBase + dg] = Sat16(zone == ZoneOffer ? aux : -1);
                        int lr = frame.GetCell(TCards, i, CardColLinkRow);
                        rel[r * 3 + 1] = lr >= 0 ? btCards + lr : -1;
                        break;
                    }
                    case TCreatures:
                    {
                        int dm = L.DerivedSlots[EntCreature]["model"];
                        int dms = L.DerivedSlots[EntCreature]["static"];
                        int dl = L.DerivedSlots[EntCreature]["poison_lethal"];
                        int cKind = frame.GetCell(TCreatures, i, CreatureColKind);
                        int mid = frame.GetCell(TCreatures, i, CreatureColModelId);
                        int hp = frame.GetCell(TCreatures, i, CreatureColHp);
                        int poison = frame.GetCell(TCreatures, i, CreatureColPoison);
                        bool lethal = poison > 0 && poison >= hp && hp > 0;
                        bool mOk = cKind != CreatureKindPlayer && mid >= 0 && mid < L.StaticMonsterRows;
                        raw[rBase + dms] = Sat16(mOk ? L.StaticMonsterOff + mid : 0);
                        raw[rBase + dm] = Sat16(ResolvePoly(L.CreatureOff, L.CreatureRows, cKind, mid));
                        raw[rBase + dl] = lethal ? (short)1 : (short)0;
                        break;
                    }
                    case TRelics:
                    {
                        int dr = L.DerivedSlots[EntRelic]["static"];
                        int rid = frame.GetCell(TRelics, i, RelicColRelicId);
                        raw[rBase + dr] = Sat16((rid >= 0 && rid < L.StaticRelicRows) ? L.StaticRelicOff + rid : 0);
                        break;
                    }
                    case TPotions:
                    {
                        int dp = L.DerivedSlots[EntPotion]["static"];
                        int pid = frame.GetCell(TPotions, i, PotionColPotionId);
                        raw[rBase + dp] = Sat16((pid >= 0 && pid < L.StaticPotionRows) ? L.StaticPotionOff + pid : 0);
                        break;
                    }
                    case TMapNodes:
                    {
                        int dd = L.DerivedSlots[EntMapNode]["drow"];
                        raw[rBase + dd] = Sat16(frame.GetCell(TMapNodes, i, MapNodeColRow) - frame.GetGlobal(GCurRow));
                        break;
                    }
                    case TOptions:
                    {
                        int dk = L.DerivedSlots[EntOption]["key"];
                        int okind = frame.GetCell(TOptions, i, OptionColKind);
                        int okey = frame.GetCell(TOptions, i, OptionColKeyId);
                        raw[rBase + dk] = Sat16(ResolvePoly(L.OptKeyOff, L.OptKeyRows, okind, okey));
                        rel[r * 3 + 1] = ResolveRef(
                            frame.GetCell(TOptions, i, OptionColRefTable),
                            frame.GetCell(TOptions, i, OptionColRefRow));
                        if (model.CoopFeatures && L.DerivedSlots[EntOption].TryGetValue("vote_count", out int dv))
                        {
                            int votes = (frame.GetCell(TOptions, i, OptionColFlags) >> 7) & 15;
                            int pop = (votes & 1) + ((votes >> 1) & 1) + ((votes >> 2) & 1) + ((votes >> 3) & 1);
                            raw[rBase + dv] = (short)pop;
                        }
                        break;
                    }
                }
            }
        }

        // 6. Fill Kid tables (POWERS, INTENTS, REFS, FORECAST, TURN, FOE, ROUTE, AHEAD)
        for (int ki = 0; ki < kidTables.Length; ki++)
        {
            int t = kidTables[ki];
            int e = kidEnts[ki];
            int n = effCounts[t];
            int baseRow = bt[t];
            for (int i = 0; i < n; i++)
            {
                int r = baseRow + i;
                types[r] = e;
                int rBase = r * width;

                if (t == AheadTableSlot)
                {
                    int[] cols = L.SlotCols[EntAhead];
                    for (int j = 0; j < cols.Length; j++)
                    {
                        raw[rBase + j] = Sat16(aheadRow![cols[j]]);
                    }
                    rel[r * 3 + 0] = 0; // GLOBAL token
                    continue;
                }

                CopySlotColsFromTable(r, e, t, i);
                switch (t)
                {
                    case TPowers:
                    {
                        int dps = L.DerivedSlots[EntPower]["static"];
                        int dak = L.DerivedSlots[EntPower]["applier_kind"];
                        int pwid = frame.GetCell(TPowers, i, PowerColPowerId);
                        int owner = frame.GetCell(TPowers, i, PowerColOwnerRow);
                        int app = frame.GetCell(TPowers, i, PowerColApplierRow);
                        bool hasApp = app >= 0;
                        int appKind = 0;
                        if (hasApp && nCre > 0)
                        {
                            int cIdx = Math.Clamp(app, 0, nCre - 1);
                            appKind = frame.GetCell(TCreatures, cIdx, CreatureColKind);
                        }
                        raw[rBase + dps] = Sat16((pwid >= 0 && pwid < L.StaticPowerRows) ? L.StaticPowerOff + pwid : 0);
                        raw[rBase + dak] = Sat16(hasApp ? appKind : 0);
                        rel[r * 3 + 0] = btCre + owner;
                        rel[r * 3 + 1] = hasApp ? btCre + app : -1;
                        break;
                    }
                    case TIntents:
                        rel[r * 3 + 0] = btCre + frame.GetCell(TIntents, i, IntentColOwnerRow);
                        break;
                    case TRefs:
                    {
                        int dv = L.DerivedSlots[EntRef]["vocab"];
                        raw[rBase + dv] = Sat16(ResolvePoly(
                            L.RefOff, L.RefRows,
                            frame.GetCell(TRefs, i, RefColCategory),
                            frame.GetCell(TRefs, i, RefColVocabId)));
                        rel[r * 3 + 0] = ResolveRef(
                            frame.GetCell(TRefs, i, RefColOwnerTable),
                            frame.GetCell(TRefs, i, RefColOwnerRow));
                        rel[r * 3 + 1] = ResolveRef(
                            frame.GetCell(TRefs, i, RefColEntTable),
                            frame.GetCell(TRefs, i, RefColEntRow));
                        break;
                    }
                    case TForecast:
                        rel[r * 3 + 0] = btCre + frame.GetCell(TForecast, i, ForecastColOwnerRow);
                        break;
                    case TTurn:
                        rel[r * 3 + 0] = btCre + frame.GetCell(TTurn, i, TurnColOwnerRow);
                        break;
                    case TFoe:
                        rel[r * 3 + 0] = btCre + frame.GetCell(TFoe, i, FoeColOwnerRow);
                        break;
                    case TRoute:
                        rel[r * 3 + 0] = btNodes + frame.GetCell(TRoute, i, RouteColOwnerRow);
                        break;
                    case TStructRef:
                        rel[r * 3 + 0] = ResolveRef(
                            frame.GetCell(TStructRef, i, StructRefColOwnerTable),
                            frame.GetCell(TStructRef, i, StructRefColOwnerRow));
                        break;
                    case TPubRun:
                        rel[r * 3 + 0] = 0; // GLOBAL token
                        break;
                    case TPubCardMeta:
                        rel[r * 3 + 0] = ResolveRef(
                            frame.GetCell(TPubCardMeta, i, PubCardMetaColOwnerTable),
                            frame.GetCell(TPubCardMeta, i, PubCardMetaColOwnerRow));
                        break;
                    case TPubFoePassive:
                    {
                        int orow = frame.GetCell(TPubFoePassive, i, PubFoePassiveColOwnerRow);
                        rel[r * 3 + 0] = orow >= 0 && orow < nCre ? btCre + orow : -1;
                        break;
                    }
                    case TPubCardRowExtra:
                    {
                        int orow = frame.GetCell(TPubCardRowExtra, i, PubCardRowExtraColOwnerCardRow);
                        rel[r * 3 + 0] = orow >= 0 && orow < effCounts[TCards] ? btCards + orow : -1;
                        break;
                    }
                    case TPubMapNodeOdds:
                    {
                        int orow = frame.GetCell(TPubMapNodeOdds, i, PubMapNodeOddsColOwnerMapNodeRow);
                        rel[r * 3 + 0] = orow >= 0 && orow < effCounts[TMapNodes] ? btNodes + orow : -1;
                        break;
                    }
                    case TPubParentMenu:
                        rel[r * 3 + 0] = 0; // GLOBAL token
                        break;
                    case TPotCalc:
                    {
                        int opr = frame.GetCell(TPotCalc, i, PotCalcColOwnerPotionRow);
                        int btr = frame.GetCell(TPotCalc, i, PotCalcColBestTargetRow);
                        int fl = frame.GetCell(TPotCalc, i, PotCalcColFlags);
                        int dLo = L.DerivedSlots[EntPotCalc]["flags_lo"];
                        int dHi = L.DerivedSlots[EntPotCalc]["flags_hi"];
                        raw[rBase + dLo] = Sat16(fl & 0x7FFF);
                        raw[rBase + dHi] = Sat16((fl >> 15) & 0x7FFF);
                        rel[r * 3 + 0] = opr >= 0 && opr < effCounts[TPotions] ? bt[TPotions] + opr : -1;
                        rel[r * 3 + 1] = btr >= 0 && btr < nCre ? btCre + btr : -1;
                        break;
                    }
                    case TCardXCalc:
                    {
                        int ocr = frame.GetCell(TCardXCalc, i, CardXCalcColOwnerCardRow);
                        int bfr = frame.GetCell(TCardXCalc, i, CardXCalcColBestFoeRow);
                        rel[r * 3 + 0] = ocr >= 0 && ocr < effCounts[TCards] ? btCards + ocr : -1;
                        rel[r * 3 + 1] = bfr >= 0 && bfr < nCre ? btCre + bfr : -1;
                        break;
                    }
                    case TFoeCalc5:
                    {
                        int orow = frame.GetCell(TFoeCalc5, i, FoeCalc5ColOwnerRow);
                        rel[r * 3 + 0] = orow >= 0 && orow < nCre ? btCre + orow : -1;
                        break;
                    }
                    case TFoeCalc6:
                    {
                        int orow = frame.GetCell(TFoeCalc6, i, FoeCalc6ColOwnerRow);
                        int fl = frame.GetCell(TFoeCalc6, i, FoeCalc6ColFlags);
                        int dLo = L.DerivedSlots[EntFoeCalc6]["flags_lo"];
                        int dHi = L.DerivedSlots[EntFoeCalc6]["flags_hi"];
                        raw[rBase + dLo] = Sat16(fl & 0x7FFF);
                        raw[rBase + dHi] = Sat16((fl >> 15) & 0x7FFF);
                        rel[r * 3 + 0] = orow >= 0 && orow < nCre ? btCre + orow : -1;
                        break;
                    }
                    case TTurnCalc6:
                    {
                        int orow = frame.GetCell(TTurnCalc6, i, TurnCalc6ColOwnerRow);
                        rel[r * 3 + 0] = orow >= 0 && orow < nCre ? btCre + orow : -1;
                        break;
                    }
                }
            }
        }

        // 7. Fill VARS
        for (int i = 0; i < nVars; i++)
        {
            int r = v0 + i;
            types[r] = EntVar;
            CopySlotColsFromTable(r, EntVar, TVars, i);
            int ownerT = frame.GetCell(TVars, i, VarColOwnerTable);
            int own = ResolveRef(ownerT, frame.GetCell(TVars, i, VarColOwnerRow));
            rel[r * 3 + 0] = varAct[i] >= 0 ? a0 + varAct[i] : own;
            if (model.StructuredObsEnabled && varAct[i] < 0 && ownerT == TCards)
            {
                int vt = frame.GetCell(TVars, i, VarColTargetRow);
                if (vt >= 0 && vt < nCre)
                {
                    rel[r * 3 + 1] = btCre + vt;
                }
            }
        }

        // 8. Fill ACTIONS
        int nOpts = effCounts[TOptions];
        for (int i = 0; i < nActions; i++)
        {
            int r = a0 + i;
            types[r] = EntAction;
            CopySlotColsFromTable(r, EntAction, TActions, i);

            int srcT = frame.GetCell(TActions, i, ActionColSrcTable);
            int srcR = frame.GetCell(TActions, i, ActionColSrcRow);
            int tgtR = frame.GetCell(TActions, i, ActionColTgtRow);
            int seat = frame.GetCell(TActions, i, ActionColSeat);

            rel[r * 3 + 0] = ResolveRef(srcT, srcR);
            rel[r * 3 + 1] = tgtR >= 0 ? btCre + tgtR : -1;
            rel[r * 3 + 2] = seat >= 0 && seat < nSeats ? btSeat + seat : -1;

            if (model.MendTarget && srcT == TOptions && srcR >= 0 && srcR < nOpts)
            {
                int oKind = frame.GetCell(TOptions, srcR, OptionColKind);
                int oKey = frame.GetCell(TOptions, srcR, OptionColKeyId);
                if (oKind == OptionKindRestOption && oKey == L.MendKey)
                {
                    int targetSeat = frame.GetCell(TActions, i, ActionColAux);
                    if (targetSeat >= 0 && targetSeat < nSeats)
                    {
                        rel[r * 3 + 1] = btSeat + targetSeat;
                    }
                }
            }
        }

        // 9. MAP_EDGES: out-edges then in-edges
        int nEdges = effCounts[TMapEdges];
        int[] edges = new int[2 * nEdges * 3];
        for (int i = 0; i < nEdges; i++)
        {
            int from = btNodes + frame.GetCell(TMapEdges, i, MapEdgeColFrom);
            int to = btNodes + frame.GetCell(TMapEdges, i, MapEdgeColTo);
            int outOff = i * 3;
            edges[outOff + 0] = from;
            edges[outOff + 1] = to;
            edges[outOff + 2] = 0;

            int inOff = (nEdges + i) * 3;
            edges[inOff + 0] = to;
            edges[inOff + 1] = from;
            edges[inOff + 2] = 1;
        }

        // 10. Conditioning vector [asc, n_seats, char0..3]
        int[] cond = new int[6];
        cond[0] = frame.GetGlobal(GAscension);
        cond[1] = frame.GetGlobal(GNSeats);
        int seatLimit = Math.Min(4, nSeats);
        for (int s = 0; s < seatLimit; s++)
        {
            cond[2 + s] = frame.GetCell(TSeats, s, SeatColCharId);
        }

        return new SpireNetSample
        {
            Types = types,
            Raw = raw,
            Rel = rel,
            Edges = edges,
            Cond = cond,
            Width = width,
            NTokens = nTokens,
            NKids = nKids,
            NVars = nVars,
            NActions = nActions,
        };
    }

    private static int ResolvePoly(int[] off, int[] rows, int disc, int id)
    {
        if (disc < 0 || disc >= off.Length) return 0;
        int r = rows[disc];
        return (r > 0 && id > 0 && id < r) ? off[disc] + id : 0;
    }

    private static int[] ComputeAheadSlots(SpireNetFrame frame, int[] ptIds)
    {
        int[] outSlots = new int[AheadSlots];
        for (int i = 8; i < 29; i++) outSlots[i] = -1;

        int nRoute = frame.RowCounts[TRoute];
        if (nRoute <= 0) return outSlots;

        outSlots[0] = nRoute;
        int nNodes = frame.RowCounts[TMapNodes];
        int minToBoss = int.MaxValue;
        int[] minPair = new int[AheadPairCols.Length];
        int[] maxPair = new int[AheadPairCols.Length];
        bool[] anyNegPair = new bool[AheadPairCols.Length];
        Array.Fill(minPair, int.MaxValue);
        Array.Fill(maxPair, int.MinValue);

        for (int r = 0; r < nRoute; r++)
        {
            int owner = frame.GetCell(TRoute, r, RouteColOwnerRow);
            if (owner >= 0 && owner < nNodes)
            {
                int pt = frame.GetCell(TMapNodes, owner, MapNodeColPointType);
                int fl = frame.GetCell(TMapNodes, owner, MapNodeColFlags);
                for (int k = 0; k < ptIds.Length && k < 6; k++)
                {
                    if (pt == ptIds[k]) outSlots[1 + k]++;
                }
                if ((fl & MapNodeFlagBossMask) != 0) outSlots[7]++;
                if ((fl & MapNodeFlagQuest) != 0) outSlots[29]++;
            }

            int toBoss = frame.GetCell(TRoute, r, RouteColRowsToBoss);
            if (toBoss >= 0 && toBoss < minToBoss) minToBoss = toBoss;

            for (int k = 0; k < AheadPairCols.Length; k++)
            {
                int v = frame.GetCell(TRoute, r, AheadPairCols[k]);
                if (v >= 0 && v < minPair[k]) minPair[k] = v;
                if (v > maxPair[k]) maxPair[k] = v;
                if (v == -1) anyNegPair[k] = true;
            }
        }

        outSlots[8] = minToBoss == int.MaxValue ? -1 : minToBoss;
        for (int k = 0; k < AheadPairCols.Length; k++)
        {
            outSlots[9 + 2 * k] = minPair[k] == int.MaxValue ? -1 : minPair[k];
            outSlots[10 + 2 * k] = anyNegPair[k] ? -1 : maxPair[k];
        }
        return outSlots;
    }
}
