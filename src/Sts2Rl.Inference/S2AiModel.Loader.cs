using System;
using System.Collections.Generic;
using System.IO;
using System.Text;

namespace Sts2Rl.Inference;

public sealed partial class S2AiModel
{
    private const uint Magic = 0x49413253; // "S2AI" little-endian
    private const uint MinFormatVersion = 1;
    private const uint MaxFormatVersion = 3;

    private sealed class BlockWeights
    {
        public required float[] Norm1W, Norm1B;
        public required float[] QkvW, QkvB;
        public required float[] OutProjW, OutProjB;
        public required float[] Norm2W, Norm2B;
        public required float[] FfnUpW, FfnUpB;
        public required float[] FfnDownW, FfnDownB;
        public float[]? FilmW, FilmB;
    }

    private S2AiModel(int[] cfg, Dictionary<string, float[]> tensors)
    {
        DModel = cfg[0]; NLayers = cfg[1]; NHeads = cfg[2]; HeadDim = DModel / NHeads;
        FfnDim = cfg[3]; PointerDim = cfg[4]; FeatureDim = cfg[5]; VocabSize = cfg[6];
        NTokenTypes = cfg[7]; NOwnerSlots = cfg[8]; NSlotIds = cfg[9]; NSubtypeIds = cfg[10];

        _pointerScale = 1f / MathF.Sqrt(PointerDim);
        _attnScale = 1f / MathF.Sqrt(HeadDim);

        float[] Get(string name) => tensors.TryGetValue(name, out float[]? arr)
            ? arr : throw new InvalidDataException($"Missing tensor '{name}' in .s2m file.");

        _featureProjW = Get("feature_proj.weight"); _featureProjB = Get("feature_proj.bias");
        _entityEmbW = Get("entity_embedding.weight");
        _secondaryProjW = Get("secondary_proj.weight"); _tertiaryProjW = Get("tertiary_proj.weight");
        _typeEmbW = Get("type_embedding.weight"); _ownerEmbW = Get("owner_embedding.weight");
        _slotEmbW = Get("slot_embedding.weight"); _subtypeEmbW = Get("subtype_embedding.weight");

        if (tensors.TryGetValue("deck_mech_table", out _deckMechTable) &&
            tensors.TryGetValue("deck_mech_proj.weight", out _deckMechProjW) &&
            tensors.TryGetValue("relic_counter_emb.weight", out _relicCounterEmbW) &&
            tensors.TryGetValue("relic_global_proj.weight", out _relicGlobalProjW) &&
            tensors.TryGetValue("power_amt_emb.weight", out _powerAmtEmbW))
        {
            _deckMechDim = _deckMechTable.Length / Math.Max(VocabSize, 1);
            HasDeckRelicMech = true;
        }

        if (tensors.TryGetValue("child_pool.0.weight", out _childNormW) &&
            tensors.TryGetValue("child_pool.0.bias", out _childNormB) &&
            tensors.TryGetValue("child_pool.1.weight", out _childFc1W) &&
            tensors.TryGetValue("child_pool.1.bias", out _childFc1B) &&
            tensors.TryGetValue("child_pool.3.weight", out _childFc2W) &&
            tensors.TryGetValue("child_pool.3.bias", out _childFc2B))
        {
            HasOwnerPooling = true;
        }

        if (tensors.TryGetValue("cond_char_proj.weight", out _condCharW) &&
            tensors.TryGetValue("cond_char_proj.bias", out _condCharB) &&
            tensors.TryGetValue("cond_scalar_proj.weight", out _condScalarW) &&
            tensors.TryGetValue("cond_scalar_proj.bias", out _condScalarB) &&
            tensors.TryGetValue("cond_mlp.1.weight", out _condMlpW) &&
            tensors.TryGetValue("cond_mlp.1.bias", out _condMlpB))
        {
            DCond = _condCharB.Length;
            HasFilm = true;
        }

        _blocks = new BlockWeights[NLayers];
        for (int i = 0; i < NLayers; i++)
        {
            string p = $"blocks.{i}";
            tensors.TryGetValue($"{p}.film.weight", out float[]? fw);
            tensors.TryGetValue($"{p}.film.bias", out float[]? fb);
            _blocks[i] = new BlockWeights
            {
                Norm1W = Get($"{p}.norm1.weight"), Norm1B = Get($"{p}.norm1.bias"),
                QkvW = Get($"{p}.qkv.weight"), QkvB = Get($"{p}.qkv.bias"),
                OutProjW = Get($"{p}.out_proj.weight"), OutProjB = Get($"{p}.out_proj.bias"),
                Norm2W = Get($"{p}.norm2.weight"), Norm2B = Get($"{p}.norm2.bias"),
                FfnUpW = Get($"{p}.ffn.up.weight"), FfnUpB = Get($"{p}.ffn.up.bias"),
                FfnDownW = Get($"{p}.ffn.down.weight"), FfnDownB = Get($"{p}.ffn.down.bias"),
                FilmW = fw, FilmB = fb,
            };
        }

        _finalNormW = Get("final_norm.weight"); _finalNormB = Get("final_norm.bias");
        _ctxLinearW = Get("context_proj.0.weight"); _ctxLinearB = Get("context_proj.0.bias");
        _ctxNormW = Get("context_proj.2.weight"); _ctxNormB = Get("context_proj.2.bias");
        _valueW = Get("value_head.weight"); _valueB = Get("value_head.bias");
        tensors.TryGetValue("value_bin_centers", out _valueBinCenters);

        if (tensors.TryGetValue("win_prob_head.weight", out _winProbW) &&
            tensors.TryGetValue("win_prob_head.bias", out _winProbB) &&
            tensors.TryGetValue("post_hp_head.weight", out _postHpW) &&
            tensors.TryGetValue("post_hp_head.bias", out _postHpB) &&
            tensors.TryGetValue("rem_floors_head.weight", out _remFloorsW) &&
            tensors.TryGetValue("rem_floors_head.bias", out _remFloorsB))
        {
            HasAuxHeads = true;
        }

        _endTurnW = Get("end_turn_head.weight"); _endTurnB = Get("end_turn_head.bias");
        _noTargetKeyW = Get("no_target_key.weight"); _noTargetKeyB = Get("no_target_key.bias");
        _enemyTargetKeyW = Get("enemy_target_key.weight"); _enemyTargetKeyB = Get("enemy_target_key.bias");
        _allyTargetKeyW = Get("ally_target_key.weight"); _allyTargetKeyB = Get("ally_target_key.bias");
        _cardQueryW = Get("card_query.weight"); _cardQueryB = Get("card_query.bias");
        _cardBiasW = Get("card_bias.weight"); _cardBiasB = Get("card_bias.bias");
        _potionQueryW = Get("potion_query.weight"); _potionQueryB = Get("potion_query.bias");
        _potionBiasW = Get("potion_bias.weight"); _potionBiasB = Get("potion_bias.bias");
        _discardPotionW = Get("discard_potion_head.weight"); _discardPotionB = Get("discard_potion_head.bias");
        _optionHeadW = Get("option_head.weight"); _optionHeadB = Get("option_head.bias");

        if (tensors.TryGetValue("ctx_pointer_key.weight", out _ctxPointerKeyW) &&
            tensors.TryGetValue("ctx_pointer_key.bias", out _ctxPointerKeyB) &&
            tensors.TryGetValue("option_add_q.weight", out _optionAddQW) &&
            tensors.TryGetValue("option_add_q.bias", out _optionAddQB) &&
            tensors.TryGetValue("pointer_add_score.weight", out _pointerAddScoreW))
        {
            HasAdditivePointer = true;
        }
    }

    public static S2AiModel LoadFromBytes(byte[] bytes)
    {
        ArgumentNullException.ThrowIfNull(bytes);
        using var ms = new MemoryStream(bytes, writable: false);
        return LoadFromStream(ms);
    }

    public static S2AiModel LoadFromStream(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);

        uint magic = br.ReadUInt32();
        if (magic != Magic) throw new InvalidDataException($"Invalid .s2m magic: 0x{magic:X8}");
        uint version = br.ReadUInt32();
        if (version < MinFormatVersion || version > MaxFormatVersion)
            throw new InvalidDataException($"Unsupported .s2m version: {version}");

        int[] cfg = new int[11];
        for (int i = 0; i < 11; i++) cfg[i] = (int)br.ReadUInt32();
        uint dtypeCode = br.ReadUInt32(); // 0=fp32, 1=fp16
        uint tensorCount = br.ReadUInt32();

        var tensors = new Dictionary<string, float[]>((int)tensorCount, StringComparer.Ordinal);
        for (uint t = 0; t < tensorCount; t++)
        {
            ushort nameLen = br.ReadUInt16();
            byte ndim = br.ReadByte();
            string name = Encoding.UTF8.GetString(br.ReadBytes(nameLen));
            long numel = 1;
            for (int d = 0; d < ndim; d++) numel *= br.ReadUInt32();

            float[] data = new float[numel];
            if (dtypeCode == 1)
            {
                byte[] raw = br.ReadBytes((int)(numel * 2));
                for (int i = 0; i < numel; i++) data[i] = (float)BitConverter.ToHalf(raw, i * 2);
            }
            else if (dtypeCode == 0)
            {
                byte[] raw = br.ReadBytes((int)(numel * 4));
                Buffer.BlockCopy(raw, 0, data, 0, raw.Length);
            }
            else
            {
                throw new InvalidDataException($"Unknown dtype code: {dtypeCode}");
            }
            tensors[name] = data;
        }
        return new S2AiModel(cfg, tensors);
    }
}
