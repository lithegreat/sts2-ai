using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;

namespace Sts2Rl.Inference.SpireNet;

public sealed class SpireNetPrediction
{
    public required float[] Logits { get; init; }
    public required float[] Probabilities { get; init; }
    public required int BestAction { get; init; }
    public required float Value { get; init; }
    public required float WinProbability { get; init; }
    public required float PredictedRemainingFloors { get; init; }
    public required float PredictedPostHpRatio { get; init; }
}

internal sealed class SpireNetLayoutMeta
{
    public int NTypes { get; init; }
    public int Width { get; init; }
    public int NWide { get; init; }
    public int NIdSlots { get; init; }
    public int NNum { get; init; }
    public int FcLo { get; init; }
    public int FcHi { get; init; }
    public int CcLo { get; init; }
    public int CcHi { get; init; }
    public int AhLo { get; init; }
    public int AhHi { get; init; }
    public int LegacyInputWidth { get; init; }
    public int SeatScreenSlot { get; init; }
    public int MendKey { get; init; }
    public int[] PtIds { get; init; } = Array.Empty<int>();
    public int[] IntentMissingColumns { get; init; } = Array.Empty<int>();
    public int[][] SlotCols { get; init; } = Array.Empty<int[]>();
    public Dictionary<string, int>[] DerivedSlots { get; init; } = Array.Empty<Dictionary<string, int>>();

    public int StaticCardOff { get; init; }
    public int StaticCardRows { get; init; }
    public int StaticCardLevels { get; init; }
    public int StaticMonsterOff { get; init; }
    public int StaticMonsterRows { get; init; }
    public int StaticRelicOff { get; init; }
    public int StaticRelicRows { get; init; }
    public int StaticPotionOff { get; init; }
    public int StaticPotionRows { get; init; }
    public int StaticPowerOff { get; init; }
    public int StaticPowerRows { get; init; }

    public int[] CreatureOff { get; init; } = Array.Empty<int>();
    public int[] CreatureRows { get; init; } = Array.Empty<int>();
    public int[] OptKeyOff { get; init; } = Array.Empty<int>();
    public int[] OptKeyRows { get; init; } = Array.Empty<int>();
    public int[] RefOff { get; init; } = Array.Empty<int>();
    public int[] RefRows { get; init; } = Array.Empty<int>();
}

internal sealed class SpireNetDecoderTables
{
    public required int[] IdSlot { get; init; }
    public required int[] IdAdd { get; init; }
    public required int[] IdMax { get; init; }
    public required int[] IdOff { get; init; }
    public required int[] NumSrc { get; init; }
    public required int[] NumSrc2 { get; init; }
    public required int[] NumMode { get; init; }
    public required int[] NumArg { get; init; }
    public required float[] NumScale { get; init; }
    public required byte[] NumNull { get; init; }
    public required int[] NumWCol { get; init; }
}

/// <summary>
/// Pure-.NET 9 SIMD runtime for MIT-licensed SpireNet (SNM1 binary format, rf=795 base architecture).
/// Zero System.IO.File, zero Python, zero native/PInvoke dependencies.
/// </summary>
public sealed partial class SpireNetModel
{
    private const uint SnmMagic = 0x314D4E53; // "SNM1"
    private const uint SnmVersion = 1;

    public string Character { get; }
    public string RunName { get; }
    public int VocabHash { get; }
    public int CatalogHash { get; }
    public int ResetFlags { get; }
    public float FloorsScale { get; }
    // False: win probability and remaining floors are NaN on frames with more than one seat.
    public bool MultiSeatOutcomeHeads { get; }

    public int DModel { get; }
    public int NLayers { get; }
    public int NHeads { get; }
    public int HeadDim { get; }
    public int DFf { get; }
    public int DId { get; }
    public int DCond { get; }
    public bool SeatSymmetry { get; }
    public int ValueBins { get; }

    public bool ForecastEnabled { get; }
    public bool CalcEnabled { get; }
    public bool RouteSummaryEnabled { get; }
    public bool DropMapInCombat { get; }
    public bool CoopFeatures { get; }
    public bool MendTarget { get; }
    public bool StructuredObsEnabled { get; }
    public bool PublicInputsV2Enabled { get; }
    public bool Calc5InputsEnabled { get; }
    public bool Calc6InputsEnabled { get; }
    public int PlanSlots { get; }

    internal SpireNetLayoutMeta Layout { get; }
    internal SpireNetDecoderTables Decoder { get; }

    private readonly MechSharedMeta? _mechShared;
    private readonly RelicMechData? _relicMech;
    private readonly ClassMechData? _classMech;
    private readonly TacticalMechData? _tacticalMech;
    private readonly FoolMechData? _foolMech;
    private readonly StructuredObsData? _structuredObs;
    private readonly PublicInputsV2Data? _pubV2;
    private readonly Calc5InputsData? _calc5;
    private readonly Calc6InputsData? _calc6;
    private readonly OrbControlV1Data? _orbControlV1;
    private readonly DefectDetailV1Data? _defectDetailV1;
    private readonly FoolControlV1Data? _foolControlV1;
    private readonly IroncladControlV1Data? _ironcladControlV1;
    private readonly IroncladControlV2Data? _ironcladControlV2;
    private readonly SilentControlV1Data? _silentControlV1;
    private readonly SilentControlV2Data? _silentControlV2;
    private readonly CoopControlV1Data? _coopControlV1;
    private readonly CoopControlV2Data? _coopControlV2;
    private readonly RegentControlV1Data? _regentControlV1;
    private readonly NecroControlV1Data? _necroControlV1;
    private readonly NecroControlV2Data? _necroControlV2;
    private readonly CrystalMechData? _crystalMech;
    private readonly CrystalMechV2Data? _crystalMechV2;
    private readonly PileForecastV1Data? _pileForecastV1;
    private readonly CombatTacticalV2Data? _combatTacticalV2;
    private readonly ClassDeckMechData? _classDeckMech;
    private readonly MacroObsV1Data? _macroObsV1;
    private readonly DrawTopSelectV1Data? _drawTopSelectV1;
    private readonly float[]? _planCondEmbW;
    private readonly float[]? _planGlobalEmbW;
    private readonly float[]? _planPostEmbW;

    private sealed class BlockWeights
    {
        public required WeightMatrix FilmW;
        public required float[] FilmB;
        public required WeightMatrix QkvW;
        public required float[] QkvB;
        public required WeightMatrix ProjW;
        public required float[] ProjB;
        public required WeightMatrix Ff1W;
        public required float[] Ff1B;
        public required WeightMatrix Ff2W;
        public required float[] Ff2B;
    }

    private readonly float[] _mergedIdTable; // (n_rows, d_id)
    private readonly int _mergedIdRows;
    private readonly float[] _typeEmbW;      // (n_types, d_model)
    private readonly float[] _inProjW;       // (d_model, d_id + fc_lo)
    private readonly float[] _inProjB;       // (d_model)
    private readonly int _inProjInDim;
    private readonly float[]? _multiseatIntentMissing; // (d_model, 4)
    private readonly float[]? _coopScreenW;  // (16, d_model)
    private readonly float[]? _forecastInW;  // (d_model, fc_hi - fc_lo)
    private readonly float _forecastGate;
    private readonly float[]? _calcInW;      // (d_model, cc_hi - cc_lo)
    private readonly float[]? _calcGate;     // (3)
    private readonly float[]? _aheadInW;     // (d_model, ah_hi - ah_lo)
    private readonly float _aheadGate;
    private readonly float _mendTargetGate;
    private readonly bool _hasMendTargetGate;

    private readonly float[] _linkOwnW;
    private readonly float[] _linkRelW;
    private readonly float[] _phiVar0W, _phiVar0B, _phiVar2W, _phiVar2B;
    private readonly float[] _phiKid0W, _phiKid0B, _phiKid2W, _phiKid2B;
    private readonly float[] _inNormW, _inNormB;

    private readonly float[] _condAscW, _condSeatsW, _condCharW;
    private readonly int _condCharRows;
    private readonly float[] _condMlp0W, _condMlp0B, _condMlp2W, _condMlp2B;

    private readonly BlockWeights[] _blocks;
    private readonly float[] _outNormW, _outNormB;

    private readonly float[] _actRefsW, _actCtxW;
    private readonly float[] _actScore1W, _actScore1B, _actScore3W;

    private readonly float[]? _value0W, _value0B, _value2W, _value2B;
    private readonly float[]? _valDist0W, _valDist0B, _valDist2W, _valDist2B, _valCenters;
    private readonly float[] _aux0W, _aux0B, _aux2W, _aux2B;

    private SpireNetModel(
        JsonElement meta,
        SpireNetLayoutMeta layout,
        SpireNetDecoderTables decoder,
        Dictionary<string, float[]> decF32,
        Dictionary<string, int[]> decI32,
        Dictionary<string, byte[]> decU8,
        Dictionary<string, (float[] Data, int[] Shape)> tensors,
        Dictionary<string, WeightMatrix> int8Tensors)
    {
        Character = meta.TryGetProperty("character", out var ch) ? ch.GetString() ?? "" : "";
        RunName = meta.TryGetProperty("run", out var rn) ? rn.GetString() ?? "" : "";
        VocabHash = meta.GetProperty("vocab_hash").GetInt32();
        CatalogHash = meta.GetProperty("catalog_hash").GetInt32();
        ResetFlags = meta.GetProperty("reset_flags").GetInt32();
        FloorsScale = meta.TryGetProperty("floors_scale", out var fs) ? fs.GetSingle() : 50f;
        MultiSeatOutcomeHeads = !meta.TryGetProperty("multiseat_outcome_heads", out var mh) || mh.GetBoolean();

        JsonElement mc = meta.GetProperty("model_config");
        DModel = mc.GetProperty("d_model").GetInt32();
        NLayers = mc.GetProperty("n_layers").GetInt32();
        NHeads = mc.GetProperty("n_heads").GetInt32();
        HeadDim = DModel / NHeads;
        DFf = mc.GetProperty("d_ff").GetInt32();
        DId = mc.GetProperty("d_id").GetInt32();
        DCond = mc.GetProperty("d_cond").GetInt32();
        SeatSymmetry = mc.TryGetProperty("seat_symmetry", out var ss) && ss.GetBoolean();
        ValueBins = mc.TryGetProperty("value_bins", out var vb) ? vb.GetInt32() : 0;
        PlanSlots = mc.TryGetProperty("plan_slots", out var ps) ? ps.GetInt32() : 0;

        JsonElement tc = meta.GetProperty("tokenizer_config");
        ForecastEnabled = tc.TryGetProperty("forecast", out var fc) && fc.GetBoolean();
        CalcEnabled = tc.TryGetProperty("calc", out var cc) && cc.GetBoolean();
        RouteSummaryEnabled = tc.TryGetProperty("route_summary", out var rs) && rs.GetBoolean();
        DropMapInCombat = tc.TryGetProperty("map_tokens", out var mt) && mt.GetString() == "no_combat";
        CoopFeatures = tc.TryGetProperty("coop_features", out var cf) && cf.GetBoolean();
        MendTarget = tc.TryGetProperty("mend_target", out var mend) && mend.GetBoolean();
        StructuredObsEnabled = tc.TryGetProperty("structured_obs", out var soFlag) && soFlag.GetBoolean();
        PublicInputsV2Enabled = tc.TryGetProperty("public_inputs_v2", out var pv2Flag) && pv2Flag.GetBoolean();
        Calc5InputsEnabled = tc.TryGetProperty("calc5_inputs", out var c5Flag) && c5Flag.GetBoolean();
        Calc6InputsEnabled = tc.TryGetProperty("calc6_inputs", out var c6Flag) && c6Flag.GetBoolean();

        Layout = layout;
        Decoder = decoder;

        if (meta.TryGetProperty("mech", out var mechEl) && mechEl.ValueKind == JsonValueKind.Object)
        {
            _mechShared = SpireNetMechParser.ParseShared(mechEl, decF32);
            _relicMech = SpireNetMechParser.ParseRelicMech(mechEl, decF32, decI32, decU8, tensors);
            _classMech = SpireNetMechParser.ParseClassMech(mechEl, decF32, decU8, tensors);
            _tacticalMech = SpireNetMechParser.ParseTacticalMech(mechEl, decF32, decI32, tensors);
            _foolMech = SpireNetMechParser.ParseFoolMech(mechEl, decF32, tensors);
            _structuredObs = SpireNetMechParser.ParseStructuredObs(mechEl, tensors);
            _pubV2 = SpireNetMechParser.ParsePublicInputsV2(mechEl, tensors);
            if (mechEl.TryGetProperty("calc5_inputs", out var c5El)) _calc5 = LoadCalc5Inputs(c5El, tensors, DModel);
            if (mechEl.TryGetProperty("calc6_inputs", out var c6El)) _calc6 = LoadCalc6Inputs(c6El, tensors, DModel);
            if (mechEl.TryGetProperty("orb_control_v1", out var oc1El)) _orbControlV1 = LoadOrbControlV1(oc1El, decU8, tensors);
            if (mechEl.TryGetProperty("defect_detail_v1", out var dd1El)) _defectDetailV1 = LoadDefectDetailV1(dd1El, decF32, tensors);
            if (mechEl.TryGetProperty("fool_control_v1", out var fc1El)) _foolControlV1 = LoadFoolControlV1(fc1El, decF32, tensors);
            if (mechEl.TryGetProperty("ironclad_control_v1", out var ic1El)) _ironcladControlV1 = LoadIroncladControlV1(ic1El, decF32, decI32, decU8, tensors);
            if (mechEl.TryGetProperty("ironclad_control_v2", out var ic2El)) _ironcladControlV2 = LoadIroncladControlV2(ic2El, decF32, decI32, decU8, tensors);
            if (mechEl.TryGetProperty("silent_control_v1", out var sc1El)) _silentControlV1 = LoadSilentControlV1(sc1El, decF32, tensors);
            if (mechEl.TryGetProperty("silent_control_v2", out var sc2El)) _silentControlV2 = LoadSilentControlV2(sc2El, decF32, tensors);
            if (mechEl.TryGetProperty("regent_control_v1", out var rc1El)) _regentControlV1 = LoadRegentControlV1(rc1El, decF32, decU8, tensors);
            if (mechEl.TryGetProperty("necro_control_v1", out var nc1El)) _necroControlV1 = LoadNecroControlV1(nc1El, decF32, decI32, decU8, tensors);
            if (mechEl.TryGetProperty("necro_control_v2", out var nc2El)) _necroControlV2 = LoadNecroControlV2(nc2El, decF32, decI32, decU8, tensors);
            if (mechEl.TryGetProperty("crystal_mech", out var cm1El)) _crystalMech = LoadCrystalMech(cm1El, tensors);
            if (mechEl.TryGetProperty("crystal_mech_v2", out var cm2El)) _crystalMechV2 = LoadCrystalMechV2(cm2El, tensors);
            if (mechEl.TryGetProperty("pile_forecast_v1", out var pf1El)) _pileForecastV1 = LoadPileForecastV1(pf1El, decF32, tensors);
            if (mechEl.TryGetProperty("combat_tactical_v2", out var ct2El)) _combatTacticalV2 = LoadCombatTacticalV2(ct2El, decF32, tensors);
            if (mechEl.TryGetProperty("class_deck_mech", out var cdmEl)) _classDeckMech = LoadClassDeckMech(cdmEl, decF32, decU8, tensors);
            if (mechEl.TryGetProperty("macro_obs_v1", out var mo1El)) _macroObsV1 = LoadMacroObsV1(mo1El, decF32, tensors);
            if (mechEl.TryGetProperty("coop_control_v1", out var cc1El)) _coopControlV1 = LoadCoopControlV1(cc1El, decF32, tensors);
            if (mechEl.TryGetProperty("coop_control_v2", out var cc2El)) _coopControlV2 = LoadCoopControlV2(cc2El, decF32, tensors);
            if (mechEl.TryGetProperty("draw_top_select_v1", out var dts1El)) _drawTopSelectV1 = LoadDrawTopSelectV1(dts1El, decF32, tensors);
        }

        float[] Req(string name) => tensors.TryGetValue(name, out var t)
            ? t.Data
            : throw new InvalidDataException($"Missing tensor '{name}' in .snm file.");
        float[]? Opt(string name) => tensors.TryGetValue(name, out var t) ? t.Data : null;
        WeightMatrix ReqMat(string name) => int8Tensors.TryGetValue(name, out var wm)
            ? wm
            : new WeightMatrix(Req(name));

        var idEntry = tensors["merged_id_table"];
        _mergedIdTable = idEntry.Data;
        _mergedIdRows = idEntry.Shape[0];

        _typeEmbW = Req("type_emb.weight");
        var inProjEntry = tensors["in_proj.weight"];
        _inProjW = inProjEntry.Data;
        _inProjInDim = inProjEntry.Shape[1];
        _inProjB = Req("in_proj.bias");

        _multiseatIntentMissing = Opt("multiseat_intent_missing");
        _coopScreenW = Opt("coop_screen.weight");
        _forecastInW = Opt("forecast_in.weight");
        _forecastGate = Opt("forecast_gate") is { Length: > 0 } fg ? fg[0] : 0f;
        _calcInW = Opt("calc_in.weight");
        _calcGate = Opt("calc_gate");
        _aheadInW = Opt("ahead_in.weight");
        _aheadGate = Opt("ahead_gate") is { Length: > 0 } ag ? ag[0] : 0f;
        if (Opt("mend_target_gate") is { Length: > 0 } mg)
        {
            _mendTargetGate = mg[0];
            _hasMendTargetGate = true;
        }

        _linkOwnW = Req("link_own.weight");
        _linkRelW = Req("link_rel.weight");
        _phiVar0W = Req("phi_var.1.0.weight");
        _phiVar0B = Req("phi_var.1.0.bias");
        _phiVar2W = Req("phi_var.1.2.weight");
        _phiVar2B = Req("phi_var.1.2.bias");
        _phiKid0W = Req("phi_kid.1.0.weight");
        _phiKid0B = Req("phi_kid.1.0.bias");
        _phiKid2W = Req("phi_kid.1.2.weight");
        _phiKid2B = Req("phi_kid.1.2.bias");
        _inNormW = Req("in_norm.weight");
        _inNormB = Req("in_norm.bias");

        _condAscW = Req("cond_asc.weight");
        _condSeatsW = Req("cond_seats.weight");
        var ccEntry = tensors["cond_char.weight"];
        _condCharW = ccEntry.Data;
        _condCharRows = ccEntry.Shape[0];
        _condMlp0W = Req("cond_mlp.0.weight");
        _condMlp0B = Req("cond_mlp.0.bias");
        _condMlp2W = Req("cond_mlp.2.weight");
        _condMlp2B = Req("cond_mlp.2.bias");

        _blocks = new BlockWeights[NLayers];
        for (int i = 0; i < NLayers; i++)
        {
            _blocks[i] = new BlockWeights
            {
                FilmW = ReqMat($"blocks.{i}.film.weight"),
                FilmB = Req($"blocks.{i}.film.bias"),
                QkvW = ReqMat($"blocks.{i}.qkv.weight"),
                QkvB = Req($"blocks.{i}.qkv.bias"),
                ProjW = ReqMat($"blocks.{i}.proj.weight"),
                ProjB = Req($"blocks.{i}.proj.bias"),
                Ff1W = ReqMat($"blocks.{i}.ff1.weight"),
                Ff1B = Req($"blocks.{i}.ff1.bias"),
                Ff2W = ReqMat($"blocks.{i}.ff2.weight"),
                Ff2B = Req($"blocks.{i}.ff2.bias"),
            };
        }

        _outNormW = Req("out_norm.weight");
        _outNormB = Req("out_norm.bias");

        _actRefsW = Req("act_refs.weight");
        _actCtxW = Req("act_ctx.weight");
        _actScore1W = Req("act_score.1.weight");
        _actScore1B = Req("act_score.1.bias");
        _actScore3W = Req("act_score.3.weight");

        if (ValueBins > 0)
        {
            _valDist0W = Req("val_dist.1.0.weight");
            _valDist0B = Req("val_dist.1.0.bias");
            _valDist2W = Req("val_dist.1.2.weight");
            _valDist2B = Req("val_dist.1.2.bias");
            _valCenters = Req("val_centers");
        }
        else
        {
            _value0W = Req("value_head.1.0.weight");
            _value0B = Req("value_head.1.0.bias");
            _value2W = Req("value_head.1.2.weight");
            _value2B = Req("value_head.1.2.bias");
        }

        _aux0W = Req("aux_head.1.0.weight");
        _aux0B = Req("aux_head.1.0.bias");
        _aux2W = Req("aux_head.1.2.weight");
        _aux2B = Req("aux_head.1.2.bias");

        _planCondEmbW = Opt("plan_cond_emb.weight");
        _planGlobalEmbW = Opt("plan_global_emb.weight");
        _planPostEmbW = Opt("plan_post_emb.weight");
    }

    public static SpireNetModel LoadFromBytes(byte[] bytes)
    {
        ArgumentNullException.ThrowIfNull(bytes);
        return LoadFromMemory(bytes);
    }

    public static SpireNetModel LoadFromStream(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (stream is MemoryStream ms && ms.TryGetBuffer(out ArraySegment<byte> seg))
        {
            return LoadFromMemory(seg.AsMemory((int)ms.Position));
        }
        using var copy = new MemoryStream();
        stream.CopyTo(copy);
        return LoadFromMemory(copy.GetBuffer().AsMemory(0, (int)copy.Length));
    }

    private readonly record struct DeferredTensor(string Name, byte Dtype, int[] Shape, int Numel, int Offset);

    private static uint ReadU32(ReadOnlySpan<byte> buf, ref int pos)
    {
        uint v = BinaryPrimitives.ReadUInt32LittleEndian(buf.Slice(pos, 4));
        pos += 4;
        return v;
    }

    private static ushort ReadU16(ReadOnlySpan<byte> buf, ref int pos)
    {
        ushort v = BinaryPrimitives.ReadUInt16LittleEndian(buf.Slice(pos, 2));
        pos += 2;
        return v;
    }

    private static SpireNetModel LoadFromMemory(ReadOnlyMemory<byte> memory)
    {
        ReadOnlySpan<byte> buf = memory.Span;
        int pos = 0;

        uint magic = ReadU32(buf, ref pos);
        if (magic != SnmMagic) throw new InvalidDataException($"Invalid .snm magic: 0x{magic:X8}");
        uint version = ReadU32(buf, ref pos);
        if (version != SnmVersion) throw new InvalidDataException($"Unsupported .snm version: {version}");

        int metaLen = (int)ReadU32(buf, ref pos);
        using JsonDocument doc = JsonDocument.Parse(memory.Slice(pos, metaLen));
        pos += metaLen;
        JsonElement meta = doc.RootElement;
        SpireNetLayoutMeta layout = ParseLayoutMeta(meta.GetProperty("layout"));

        uint decCount = ReadU32(buf, ref pos);
        var decInt = new Dictionary<string, int[]>(StringComparer.Ordinal);
        var decF32 = new Dictionary<string, float[]>(StringComparer.Ordinal);
        var decU8 = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        for (uint i = 0; i < decCount; i++)
        {
            ushort nameLen = ReadU16(buf, ref pos);
            byte dtype = buf[pos++];
            byte ndim = buf[pos++];
            string name = Encoding.UTF8.GetString(buf.Slice(pos, nameLen));
            pos += nameLen;
            int numel = 1;
            for (int d = 0; d < ndim; d++) numel *= (int)ReadU32(buf, ref pos);

            if (dtype == 0) // f32
            {
                float[] arr = new float[numel];
                MemoryMarshal.Cast<byte, float>(buf.Slice(pos, numel * 4)).CopyTo(arr);
                pos += numel * 4;
                decF32[name] = arr;
            }
            else if (dtype == 1) // i32
            {
                int[] arr = new int[numel];
                MemoryMarshal.Cast<byte, int>(buf.Slice(pos, numel * 4)).CopyTo(arr);
                pos += numel * 4;
                decInt[name] = arr;
            }
            else if (dtype == 2) // u8
            {
                decU8[name] = buf.Slice(pos, numel).ToArray();
                pos += numel;
            }
            else
            {
                throw new InvalidDataException($"Unknown decoder table dtype {dtype} for '{name}'.");
            }
        }

        var decoder = new SpireNetDecoderTables
        {
            IdSlot = decInt["id_slot"],
            IdAdd = decInt["id_add"],
            IdMax = decInt["id_max"],
            IdOff = decInt["id_off"],
            NumSrc = decInt["num_src"],
            NumSrc2 = decInt["num_src2"],
            NumMode = decInt["num_mode"],
            NumArg = decInt["num_arg"],
            NumScale = decF32["num_scale"],
            NumNull = decU8["num_null"],
            NumWCol = decInt["num_wcol"],
        };

        uint tensorCount = ReadU32(buf, ref pos);
        var entries = new DeferredTensor[tensorCount];
        for (uint i = 0; i < tensorCount; i++)
        {
            ushort nameLen = ReadU16(buf, ref pos);
            byte dtype = buf[pos++];
            byte ndim = buf[pos++];
            string name = Encoding.UTF8.GetString(buf.Slice(pos, nameLen));
            pos += nameLen;
            int[] shape = new int[ndim];
            long numel = 1;
            for (int d = 0; d < ndim; d++)
            {
                int dim = (int)ReadU32(buf, ref pos);
                shape[d] = dim;
                numel *= dim;
            }

            int byteLen = dtype switch
            {
                0 => checked((int)(numel * 4)),
                1 => checked((int)(numel * 2)),
                2 => checked(shape[0] * 2 + (int)numel),
                _ => throw new InvalidDataException($"Unknown weight dtype {dtype} for '{name}'."),
            };
            entries[i] = new DeferredTensor(name, dtype, shape, checked((int)numel), pos);
            pos += byteLen;
        }

        var decoded = new float[tensorCount][];
        var decodedInt8 = new WeightMatrix[tensorCount];
        Parallel.For(0, (int)tensorCount, ParallelOpts, i =>
        {
            DeferredTensor entry = entries[i];
            ReadOnlySpan<byte> src = memory.Span;
            if (entry.Dtype == 2 && KeepResidentInt8(entry.Name))
            {
                int rows = entry.Shape[0];
                ReadOnlySpan<Half> scalesHalf = MemoryMarshal.Cast<byte, Half>(src.Slice(entry.Offset, rows * 2));
                float[] scales = new float[rows];
                for (int r = 0; r < rows; r++) scales[r] = (float)scalesHalf[r];
                sbyte[] q = new sbyte[entry.Numel];
                MemoryMarshal.Cast<byte, sbyte>(src.Slice(entry.Offset + rows * 2, entry.Numel)).CopyTo(q);
                decodedInt8[i] = new WeightMatrix(q, scales);
                return;
            }

            float[] data = new float[entry.Numel];
            if (entry.Dtype == 0) // fp32
            {
                MemoryMarshal.Cast<byte, float>(src.Slice(entry.Offset, entry.Numel * 4)).CopyTo(data);
            }
            else if (entry.Dtype == 1) // fp16
            {
                ReadOnlySpan<Half> halves = MemoryMarshal.Cast<byte, Half>(src.Slice(entry.Offset, entry.Numel * 2));
                for (int k = 0; k < halves.Length; k++) data[k] = (float)halves[k];
            }
            else // int8, one fp16 scale per row
            {
                int rows = entry.Shape[0];
                int cols = entry.Numel / rows;
                ReadOnlySpan<Half> scales = MemoryMarshal.Cast<byte, Half>(src.Slice(entry.Offset, rows * 2));
                ReadOnlySpan<sbyte> q = MemoryMarshal.Cast<byte, sbyte>(src.Slice(entry.Offset + rows * 2, entry.Numel));
                DequantizeInt8Rows(scales, q, data, rows, cols);
            }
            decoded[i] = data;
        });

        var tensors = new Dictionary<string, (float[] Data, int[] Shape)>((int)tensorCount, StringComparer.Ordinal);
        var int8Tensors = new Dictionary<string, WeightMatrix>(StringComparer.Ordinal);
        for (int i = 0; i < entries.Length; i++)
        {
            if (decodedInt8[i].IsInt8)
            {
                int8Tensors[entries[i].Name] = decodedInt8[i];
            }
            else
            {
                tensors[entries[i].Name] = (decoded[i], entries[i].Shape);
            }
        }

        return new SpireNetModel(meta, layout, decoder, decF32, decInt, decU8, tensors, int8Tensors);
    }

    private static bool KeepResidentInt8(string name)
    {
        if (!name.StartsWith("blocks.", StringComparison.Ordinal)) return false;
        return name.EndsWith(".film.weight", StringComparison.Ordinal)
            || name.EndsWith(".qkv.weight", StringComparison.Ordinal)
            || name.EndsWith(".proj.weight", StringComparison.Ordinal)
            || name.EndsWith(".ff1.weight", StringComparison.Ordinal)
            || name.EndsWith(".ff2.weight", StringComparison.Ordinal);
    }

    private static void DequantizeInt8Rows(
        ReadOnlySpan<Half> scales, ReadOnlySpan<sbyte> q, Span<float> dst, int rows, int cols)
    {
        int sbLen = Vector<sbyte>.Count;
        int fLen = Vector<float>.Count;
        bool useSimd = Vector.IsHardwareAccelerated && cols >= sbLen;
        int limit = cols - sbLen;
        for (int r = 0; r < rows; r++)
        {
            float scale = (float)scales[r];
            int rowOff = r * cols;
            int c = 0;
            if (useSimd)
            {
                var vScale = new Vector<float>(scale);
                for (; c <= limit; c += sbLen)
                {
                    int baseIdx = rowOff + c;
                    var vsb = new Vector<sbyte>(q.Slice(baseIdx, sbLen));
                    Vector.Widen(vsb, out Vector<short> s0, out Vector<short> s1);
                    Vector.Widen(s0, out Vector<int> i0, out Vector<int> i1);
                    Vector.Widen(s1, out Vector<int> i2, out Vector<int> i3);
                    (Vector.ConvertToSingle(i0) * vScale).CopyTo(dst.Slice(baseIdx, fLen));
                    (Vector.ConvertToSingle(i1) * vScale).CopyTo(dst.Slice(baseIdx + fLen, fLen));
                    (Vector.ConvertToSingle(i2) * vScale).CopyTo(dst.Slice(baseIdx + 2 * fLen, fLen));
                    (Vector.ConvertToSingle(i3) * vScale).CopyTo(dst.Slice(baseIdx + 3 * fLen, fLen));
                }
            }
            for (; c < cols; c++)
            {
                dst[rowOff + c] = q[rowOff + c] * scale;
            }
        }
    }

    private static SpireNetLayoutMeta ParseLayoutMeta(JsonElement l)
    {
        int nTypes = l.GetProperty("n_types").GetInt32();
        int nEntAll = l.TryGetProperty("n_ent_all", out var nea) ? nea.GetInt32() : nTypes;
        var slotCols = new int[nEntAll][];
        var derivedSlots = new Dictionary<string, int>[nEntAll];
        JsonElement scObj = l.GetProperty("slot_cols");
        JsonElement dsObj = l.GetProperty("derived_slot");
        for (int e = 0; e < nEntAll; e++)
        {
            string key = e.ToString();
            slotCols[e] = scObj.TryGetProperty(key, out var arr) ? ReadIntArray(arr) : Array.Empty<int>();
            var d = new Dictionary<string, int>(StringComparer.Ordinal);
            if (dsObj.TryGetProperty(key, out var dobj))
            {
                foreach (JsonProperty p in dobj.EnumerateObject())
                {
                    d[p.Name] = p.Value.GetInt32();
                }
            }
            derivedSlots[e] = d;
        }

        JsonElement st = l.GetProperty("static");
        static (int off, int rows, int lv) ReadStatic(JsonElement parent, string name)
        {
            if (!parent.TryGetProperty(name, out var e)) return (0, 0, 1);
            return (e.GetProperty("off").GetInt32(), e.GetProperty("rows").GetInt32(), e.GetProperty("levels").GetInt32());
        }

        var (cOff, cRows, cLv) = ReadStatic(st, "card");
        var (mOff, mRows, _) = ReadStatic(st, "monster");
        var (rOff, rRows, _) = ReadStatic(st, "relic");
        var (pOff, pRows, _) = ReadStatic(st, "potion");
        var (pwOff, pwRows, _) = ReadStatic(st, "power");

        return new SpireNetLayoutMeta
        {
            NTypes = nTypes,
            Width = l.GetProperty("width").GetInt32(),
            NWide = l.GetProperty("n_wide").GetInt32(),
            NIdSlots = l.GetProperty("n_id_slots").GetInt32(),
            NNum = l.GetProperty("n_num").GetInt32(),
            FcLo = l.GetProperty("fc_lo").GetInt32(),
            FcHi = l.GetProperty("fc_hi").GetInt32(),
            CcLo = l.GetProperty("cc_lo").GetInt32(),
            CcHi = l.GetProperty("cc_hi").GetInt32(),
            AhLo = l.GetProperty("ah_lo").GetInt32(),
            AhHi = l.GetProperty("ah_hi").GetInt32(),
            LegacyInputWidth = l.GetProperty("legacy_input_width").GetInt32(),
            SeatScreenSlot = l.GetProperty("seat_screen_slot").GetInt32(),
            MendKey = l.GetProperty("mend_key").GetInt32(),
            PtIds = ReadIntArray(l.GetProperty("pt_ids")),
            IntentMissingColumns = ReadIntArray(l.GetProperty("intent_missing_columns")),
            SlotCols = slotCols,
            DerivedSlots = derivedSlots,
            StaticCardOff = cOff,
            StaticCardRows = cRows,
            StaticCardLevels = cLv,
            StaticMonsterOff = mOff,
            StaticMonsterRows = mRows,
            StaticRelicOff = rOff,
            StaticRelicRows = rRows,
            StaticPotionOff = pOff,
            StaticPotionRows = pRows,
            StaticPowerOff = pwOff,
            StaticPowerRows = pwRows,
            CreatureOff = ReadIntArray(l.GetProperty("creature_off")),
            CreatureRows = ReadIntArray(l.GetProperty("creature_rows")),
            OptKeyOff = ReadIntArray(l.GetProperty("opt_key_off")),
            OptKeyRows = ReadIntArray(l.GetProperty("opt_key_rows")),
            RefOff = ReadIntArray(l.GetProperty("ref_off")),
            RefRows = ReadIntArray(l.GetProperty("ref_rows")),
        };
    }

    private static int[] ReadIntArray(JsonElement arr)
    {
        int len = arr.GetArrayLength();
        int[] res = new int[len];
        int i = 0;
        foreach (JsonElement item in arr.EnumerateArray())
        {
            res[i++] = item.GetInt32();
        }
        return res;
    }
}
