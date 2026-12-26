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
    public const int TotalTablesWithPubV2 = 27; // 0..19 + STRUCT_REF(20) + PUB_V2(21..26)
    public const int TotalTablesWithCalc6 = 32; // 0..26 + CALC5(27..29) + CALC6(30..31)
    public const int AheadTableSlot = 32;       // virtual table slot for AHEAD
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
    public const int GSelEnchantId = 60;
    public const int GSelEnchantAmount = 61;
    public const int GActDominion = 62;
    public const int GActDominionFlags = 63;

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
    public const int TStructRef = 20;
    public const int TPubRun = 21;
    public const int TPubCardMeta = 22;
    public const int TPubFoePassive = 23;
    public const int TPubCardRowExtra = 24;
    public const int TPubMapNodeOdds = 25;
    public const int TPubParentMenu = 26;
    public const int TPotCalc = 27;
    public const int TCardXCalc = 28;
    public const int TFoeCalc5 = 29;
    public const int TFoeCalc6 = 30;
    public const int TTurnCalc6 = 31;

    public static readonly int[] NCols =
    {
        32, 25, 8, 16, 10, 10, 9, 7, 5, 3, 6, 2, 14, 6, 6, 7, // base 0..15
        17,                                                   // FORECAST 16
        11, 5, 12,                                            // TURN 17, FOE 18, ROUTE 19
        7,                                                    // STRUCT_REF 20
        12, 13, 5, 6, 7, 8,                                   // PUB_V2 21..26
        17, 8, 11,                                            // CALC5 27..29 (POT_CALC, CARD_X_CALC, FOE_CALC5)
        14, 20                                                // CALC6 30..31 (FOE_CALC6, TURN_CALC6)
    };

    // Kind & Zone & Enum constants
    public const int KindMap = 1;
    public const int KindCardSelect = 3;
    public const int KindCardReward = 5;
    public const int KindShop = 7;
    public const int KindRest = 8;
    public const int KindCrystal = 12;
    public const int CardSelectSubHandDiscard = 5;
    public const int CardSelectSubHandUpgrade = 6;
    public const int CardSelectSubDeckUpgrade = 7;
    public const int CardSelectSubDeckTransform = 8;
    public const int CardSelectSubDeckEnchant = 9;
    public const int CardSelectSubDeckRemoval = 10;
    public const int CostFlagCostsX = 1;
    public const int VerbCrystalClick = 15;
    public const int CardXSentinelEnergyX = -2;
    public const int CardXSentinelStarX = -3;
    public const int ZoneHand = 1;
    public const int ZoneDraw = 2;
    public const int ZoneDiscard = 3;
    public const int ZonePlay = 5;
    public const int ZoneDeck = 6;
    public const int ZoneChoice = 7;
    public const int ZoneOffer = 8;
    public const int CreatureKindPlayer = 1;
    public const int CreatureKindPet = 2;
    public const int CreatureKindEnemy = 3;
    public const int OptionKindEventOption = 1;
    public const int OptionKindRestOption = 2;
    public const int OptionKindShopEntry = 4;
    public const int ItemZoneOwned = 1;
    public const int ItemZoneOffer = 2;
    public const int RelicFlagUsedUp = 1;
    public const int RelicFlagTriggerArmed = 8;
    public const int PotionFlagUsable = 1;
    public const int HandFlagCanPlay = 1;
    public const int OptionFlagOnSale = 4;
    public const int OptionFlagStocked = 8;
    public const int MapNodeStateReachable = 1;
    public const int MapNodeStateCurrent = 3;
    public const int VarFlagEnchantment = 4;
    public const int MapNodeFlagQuest = 1;
    public const int MapNodeFlagBossMask = 2 | 4; // BOSS | SECOND_BOSS

    // Entity type ids (Ent 0..31)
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
    public const int EntStructRef = 25;
    public const int EntPubRun = 26;
    public const int EntPubCardMeta = 27;
    public const int EntPubFoePassive = 28;
    public const int EntPubCardRowExtra = 29;
    public const int EntPubMapNodeOdds = 30;
    public const int EntPubParentMenu = 31;
    public const int EntPotCalc = 32;
    public const int EntCardXCalc = 33;
    public const int EntFoeCalc5 = 34;
    public const int EntFoeCalc6 = 35;
    public const int EntTurnCalc6 = 36;

    // StructRef, PubV2 & Calc5/Calc6 owner column indices
    public const int StructRefColOwnerTable = 0;
    public const int StructRefColOwnerRow = 1;
    public const int PubCardMetaColOwnerTable = 0;
    public const int PubCardMetaColOwnerRow = 1;
    public const int PubFoePassiveColOwnerRow = 0;
    public const int PubCardRowExtraColOwnerCardRow = 0;
    public const int PubMapNodeOddsColOwnerMapNodeRow = 0;
    public const int PotCalcColOwnerPotionRow = 0;
    public const int PotCalcColBestTargetRow = 1;
    public const int PotCalcColFlags = 16;
    public const int CardXCalcColOwnerCardRow = 0;
    public const int CardXCalcColBestFoeRow = 5;
    public const int FoeCalc5ColOwnerRow = 0;
    public const int FoeCalc6ColOwnerRow = 0;
    public const int FoeCalc6ColFlags = 13;
    public const int TurnCalc6ColOwnerRow = 0;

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
    public int[] RowCounts { get; }     // length 27 (tables 0..26)
    public int[] TableWordOff { get; }  // length 27 (word offset of row 0 in Words)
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

        int[] counts = new int[SpireNetSchema.TotalTablesWithCalc6];
        int[] offsets = new int[SpireNetSchema.TotalTablesWithCalc6];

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

        // Walk chained trailer directory entries (FORECAST=16..PUB_V2=26..CALC5=27..29..CALC6=30..31)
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
            if (tid >= SpireNetSchema.BaseTables && tid < SpireNetSchema.TotalTablesWithCalc6)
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
        => Words[TableWordOff[table] + row * SpireNetSchema.NCols[table] + col];
}
