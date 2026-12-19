using System;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

/// <summary>
/// Shared binary packing for zero-copy native FeatureSequence streaming and compact 64-bit FNV-1a
/// state fingerprints, used identically by Sts2Rl.Bridge and Sts2Rl.HeadlessHost.
/// </summary>
public static class NativeFeaturePayload
{
    private const int PointerBytes = 212; // (10 + 12 + 12 + 8 + 64) * sizeof(short)

    public static int PackFastFeaturesInto(FeatureSequence seq, byte actIndex, ref byte[] buf)
    {
        int n = seq.TokenCount;
        int totalBytes = 4 + n * FeatureSequence.FeatureDim * 4 + n * 4 + n * 6 + PointerBytes;
        if (buf.Length < totalBytes)
            buf = new byte[Math.Max(totalBytes, buf.Length * 2)];

        int offset = 0;
        buf[offset++] = (byte)(n & 0xFF);
        buf[offset++] = (byte)((n >> 8) & 0xFF);
        buf[offset++] = actIndex;
        buf[offset++] = 0;

        int featByteLen = n * FeatureSequence.FeatureDim * 4;
        Buffer.BlockCopy(seq.TokenFeatures, 0, buf, offset, featByteLen);
        offset += featByteLen;

        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.TokenTypes[i];
        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.OwnerIds[i];
        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.SlotIds[i];
        for (int i = 0; i < n; i++) buf[offset++] = (byte)seq.SubtypeIds[i];

        WriteU16Array(buf, ref offset, seq.PrimaryIds, n);
        WriteU16Array(buf, ref offset, seq.SecondaryIds, n);
        WriteU16Array(buf, ref offset, seq.TertiaryIds, n);
        WriteI16Array(buf, ref offset, seq.HandTokenIndices);
        WriteI16Array(buf, ref offset, seq.PotionTokenIndices);
        WriteI16Array(buf, ref offset, seq.EnemyTokenIndices);
        WriteI16Array(buf, ref offset, seq.AllyTokenIndices);
        WriteI16Array(buf, ref offset, seq.OptionTokenIndices);
        return offset;
    }

    public static byte[] PackFastFeatures(FeatureSequence seq, byte actIndex)
    {
        int n = seq.TokenCount;
        byte[] buf = new byte[4 + n * FeatureSequence.FeatureDim * 4 + n * 4 + n * 6 + PointerBytes];
        PackFastFeaturesInto(seq, actIndex, ref buf);
        return buf;
    }

    public static void ComputeCompactObsHashInto(
        ScreenKind screenKind,
        RunOutcome outcome,
        int hp,
        int gold,
        int totalFloor,
        int aliveEnemies,
        int totalEnemyHp,
        ReadOnlySpan<byte> maskBytes,
        ReadOnlySpan<byte> featBytes,
        Span<byte> dest8)
    {
        const ulong prime = 1099511628211UL;
        static ulong Mix(ulong acc, ulong v) => (acc ^ v) * prime;

        ulong h = 14695981039346656037UL;
        h = Mix(h, (ulong)(uint)screenKind);
        h = Mix(h, (ulong)(uint)outcome);
        h = Mix(h, (ulong)(uint)hp);
        h = Mix(h, (ulong)(uint)gold);
        h = Mix(h, (ulong)(uint)totalFloor);
        h = Mix(h, (ulong)(uint)aliveEnemies);
        h = Mix(h, (ulong)(uint)totalEnemyHp);
        for (int i = 0; i < maskBytes.Length; i++) h = (h ^ maskBytes[i]) * prime;
        for (int i = 0; i < featBytes.Length; i++) h = (h ^ featBytes[i]) * prime;
        BitConverter.TryWriteBytes(dest8, h);
    }

    private static void WriteU16Array(byte[] buf, ref int offset, int[] src, int n)
    {
        for (int i = 0; i < n; i++)
        {
            ushort v = (ushort)src[i];
            buf[offset++] = (byte)(v & 0xFF);
            buf[offset++] = (byte)((v >> 8) & 0xFF);
        }
    }

    private static void WriteI16Array(byte[] buf, ref int offset, int[] src)
    {
        for (int i = 0; i < src.Length; i++)
        {
            short v = (short)src[i];
            buf[offset++] = (byte)(v & 0xFF);
            buf[offset++] = (byte)((v >> 8) & 0xFF);
        }
    }
}
