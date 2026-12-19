using System;
using System.Buffers.Binary;

namespace Sts2Rl.Inference.SpireNet;

/// <summary>
/// Wire-protocol constants and zero-copy binary frame parser for SpireHost.Obs frames
/// (base 16 tables + optional FORECAST + TURN/FOE/ROUTE trailer tables for reset_flags=795).
/// Pure managed C# with zero System.IO.File or native dependencies.
/// </summary>
public static class SpireNetSchema
{
    public const int FrameMagic = 0x424F5053; // "SPOB"
    public const int HeaderLen = 16;
    public const int GlobalLen = 64;
    public const int GlobalWordOffset = 16;   // 64 bytes / 4
    public const int DirWordOffset = 80;      // 320 bytes / 4
    public const int DirStride = 5;
    public const int DataWordOffset = 160;    // 640 bytes / 4
    public const int BaseTables = 16;
    public const int TotalTablesWithCalc = 20;
    public const int AheadTableSlot = 20;
    public const int AheadSlots = 30;
    public const float SymlogClip = 8.0f;

    // Header word indices (H)
    public const int HMagic = 0;
    public const int HVocabHash = 3;
    public const int HCatalogHash = 4;
    public const int HStepId = 6;
    public const int HFrameBytes = 7;
    public const int HNTables = 8;
    public const int HGlobalLen = 9;
    public const int HNActions = 12;

    // Global word indices (G)
    public const int GKind = 0;
    public const int GKindSub = 1;
    public const int GNSeats = 2;
    public const int GAscension = 6;
    public const int GTotalFloor = 11;
    public const int GCurRow = 13;
    public const int GInCombat = 19;
    public const int GPromptSourceCat = 25;
    public const int GPromptSourceId = 26;
    public const int GSeatScreen0 = 52;
    public const int GSeatStatus0 = 56;

    // Table indices
    public const int TSeats = 0;
    public const int TCards = 1;
    public const int TVars = 2;
    public const int TCreatures = 3;
    public const int TPowers = 4;
    public const int TIntents = 5;
    public const int TRelics = 6;
    public const int TPotions = 7;
    public const int TOrbs = 8;
    public const int TArrows = 9;
    public const int TMapNodes = 10;
    public const int TMapEdges = 11;
    public const int TOptions = 12;
    public const int TRefs = 13;
    public const int TCells = 14;
    public const int TActions = 15;
    public const int TForecast = 16;
    public const int TTurn = 17;
    public const int TFoe = 18;
    public const int TRoute = 19;

    public static readonly int[] NCols20 =
    {
        32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7, // base 0..15
        17,                                                   // FORECAST 16
        11, 5, 12                                             // TURN 17, FOE 18, ROUTE 19
    };

    // Kind & Zone & Enum constants
    public const int KindMap = 1;
    public const int ZoneChoice = 7;
    public const int ZoneOffer = 8;
    public const int CreatureKindPlayer = 1;
    public const int OptionKindRestOption = 2;
    public const int MapNodeFlagQuest = 1;
    public const int MapNodeFlagBossMask = 2 | 4; // BOSS | SECOND_BOSS

    // Entity type ids (Ent 0..24)
    public const int EntPad = 0;
    public const int EntGlobal = 1;
    public const int EntDecision = 2;
    public const int EntSeat = 3;
    public const int EntCard = 4;
    public const int EntCreature = 5;
    public const int EntRelic = 6;
    public const int EntPotion = 7;
    public const int EntOrb = 8;
    public const int EntArrow = 9;
    public const int EntMapNode = 10;
    public const int EntOption = 11;
    public const int EntCell = 12;
    public const int EntPower = 13;
    public const int EntIntent = 14;
    public const int EntRef = 15;
    public const int EntVar = 16;
    public const int EntEdgeOut = 17;
    public const int EntEdgeIn = 18;
    public const int EntAction = 19;
    public const int EntForecast = 20;
    public const int EntTurn = 21;
    public const int EntFoe = 22;
    public const int EntRoute = 23;
    public const int EntAhead = 24;

    // FeatureDecoder modes
    public const int ModeLin = 0;
    public const int ModeSym = 1;
    public const int ModeBit = 2;
    public const int ModeEq = 3;
    public const int ModeMiss = 4;
    public const int ModeRatio = 5;
    public const int ModeSymDiff = 6;
    public const int ModeSymProd = 7;

    // Column indices used by derived slots & relations
    public const int SeatColSeat = 0;
    public const int SeatColCharId = 1;
    public const int SeatColCreatureRow = 2;

    public const int CardColZone = 0;
    public const int CardColCardId = 4;
    public const int CardColUpgrade = 5;
    public const int CardColLinkRow = 22;
    public const int CardColAux = 23;

    public const int CreatureColKind = 0;
    public const int CreatureColModelId = 3;
    public const int CreatureColHp = 4;
    public const int CreatureColPoison = 15;

    public const int RelicColRelicId = 3;
    public const int PotionColPotionId = 3;

    public const int MapNodeColRow = 0;
    public const int MapNodeColPointType = 2;
    public const int MapNodeColFlags = 5;

    public const int MapEdgeColFrom = 0;
    public const int MapEdgeColTo = 1;

    public const int OptionColKind = 0;
    public const int OptionColKeyId = 3;
    public const int OptionColFlags = 4;
    public const int OptionColRefTable = 7;
    public const int OptionColRefRow = 8;

    public const int PowerColOwnerRow = 0;
    public const int PowerColPowerId = 1;
    public const int PowerColApplierRow = 5;

    public const int IntentColOwnerRow = 0;

    public const int RefColOwnerTable = 0;
    public const int RefColOwnerRow = 1;
    public const int RefColCategory = 2;
    public const int RefColVocabId = 3;
    public const int RefColEntTable = 4;
    public const int RefColEntRow = 5;

    public const int VarColOwnerTable = 0;
    public const int VarColOwnerRow = 1;
    public const int VarColTargetRow = 2;

    public const int ActionColVerb = 0;
    public const int ActionColSeat = 1;
    public const int ActionColSrcTable = 2;
    public const int ActionColSrcRow = 3;
    public const int ActionColTgtRow = 4;
    public const int ActionColAux = 5;

    public const int ForecastColOwnerRow = 0;
    public const int TurnColOwnerRow = 0;
    public const int FoeColOwnerRow = 0;
    public const int RouteColOwnerRow = 0;
    public const int RouteColRowsToBoss = 1;

    public static readonly int[] AheadPairCols = { 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };

    public static readonly int[] TokTables =
    {
        TSeats, TCards, TCreatures, TRelics, TPotions, TOrbs, TArrows, TMapNodes, TOptions, TCells
    };
}

/// <summary>
/// Parsed single binary OBS frame view over int32 words (base 16 tables + optional trailer tables).
/// </summary>
public sealed class SpireNetFrame
{
    public int[] Words { get; }
    public int[] RowCounts { get; }     // length 20 (tables 0..19)
    public int[] TableWordOff { get; }  // length 20 (word offset of row 0 in Words)
    public int VocabHash { get; }
    public int CatalogHash { get; }
    public int StepId { get; }
    public int NTablesHeader { get; }
    public int NActions => RowCounts[SpireNetSchema.TActions];
    public bool InCombat => Words[SpireNetSchema.GlobalWordOffset + SpireNetSchema.GInCombat] == 1;
    public int Kind => Words[SpireNetSchema.GlobalWordOffset + SpireNetSchema.GKind];
    public int TotalFloor => Words[SpireNetSchema.GlobalWordOffset + SpireNetSchema.GTotalFloor];

    private SpireNetFrame(int[] words, int[] rowCounts, int[] tableWordOff)
    {
        Words = words;
        RowCounts = rowCounts;
        TableWordOff = tableWordOff;
        VocabHash = words[SpireNetSchema.HVocabHash];
        CatalogHash = words[SpireNetSchema.HCatalogHash];
        StepId = words[SpireNetSchema.HStepId];
        NTablesHeader = words[SpireNetSchema.HNTables];
    }

    public static SpireNetFrame Parse(ReadOnlySpan<byte> payload)
    {
        if (payload.Length < SpireNetSchema.DataWordOffset * 4 || (payload.Length & 3) != 0)
        {
            throw new InvalidOperationException($"Invalid SpireHost frame byte length: {payload.Length}");
        }

        int nWords = payload.Length >> 2;
        int[] words = new int[nWords];
        for (int i = 0; i < nWords; i++)
        {
            words[i] = BinaryPrimitives.ReadInt32LittleEndian(payload.Slice(i * 4, 4));
        }

        if (words[SpireNetSchema.HMagic] != SpireNetSchema.FrameMagic)
        {
            throw new InvalidOperationException($"Invalid SpireHost frame magic: 0x{words[SpireNetSchema.HMagic]:X8}");
        }

        int[] counts = new int[SpireNetSchema.TotalTablesWithCalc];
        int[] offsets = new int[SpireNetSchema.TotalTablesWithCalc];

        int dataEndWord = SpireNetSchema.DataWordOffset;
        for (int t = 0; t < SpireNetSchema.BaseTables; t++)
        {
            int dirBase = SpireNetSchema.DirWordOffset + t * SpireNetSchema.DirStride;
            int rows = words[dirBase + 1];
            int cols = words[dirBase + 2];
            int byteOff = words[dirBase + 3];
            counts[t] = rows;
            offsets[t] = byteOff >> 2;
            dataEndWord += rows * cols;
        }

        // Walk chained trailer directory entries (FORECAST=16, TURN=17, FOE=18, ROUTE=19, etc.)
        int cursor = dataEndWord;
        int nTablesHdr = words[SpireNetSchema.HNTables];
        int remaining = Math.Max(0, nTablesHdr - SpireNetSchema.BaseTables);
        while (remaining > 0 && cursor + SpireNetSchema.DirStride <= nWords)
        {
            int tid = words[cursor];
            int rows = words[cursor + 1];
            int cols = words[cursor + 2];
            int byteOff = words[cursor + 3];
            int wordOff = byteOff >> 2;
            if (tid >= SpireNetSchema.BaseTables && tid < SpireNetSchema.TotalTablesWithCalc)
            {
                counts[tid] = rows;
                offsets[tid] = wordOff;
            }
            cursor = wordOff + rows * cols;
            remaining--;
        }

        return new SpireNetFrame(words, counts, offsets);
    }

    public int GetGlobal(int col) => Words[SpireNetSchema.GlobalWordOffset + col];

    public int GetCell(int table, int row, int col)
        => Words[TableWordOff[table] + row * SpireNetSchema.NCols20[table] + col];
}
