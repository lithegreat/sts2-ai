using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Sts2Rl.Inference;

internal readonly struct WeightMatrix
{
    public readonly float[]? FloatData;
    public readonly sbyte[]? Int8Data;
    public readonly float[]? RowScales;
    public bool IsInt8 => Int8Data != null;

    public WeightMatrix(float[] floatData)
    {
        FloatData = floatData;
        Int8Data = null;
        RowScales = null;
    }

    public WeightMatrix(sbyte[] int8Data, float[] rowScales)
    {
        FloatData = null;
        Int8Data = int8Data;
        RowScales = rowScales;
    }
}

internal static class TensorOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-Math.Clamp(x, -40f, 40f)));

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length, i = 0;
        float sum = 0f;
        if (Fma.IsSupported && Vector256.IsHardwareAccelerated && len >= 8)
        {
            ref float aRef = ref MemoryMarshal.GetReference(a);
            ref float bRef = ref MemoryMarshal.GetReference(b);
            Vector256<float> acc0 = Vector256<float>.Zero;
            Vector256<float> acc1 = Vector256<float>.Zero;
            int limit16 = len - 16;
            for (; i <= limit16; i += 16)
            {
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRef, (nuint)i), Vector256.LoadUnsafe(ref bRef, (nuint)i), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRef, (nuint)(i + 8)), Vector256.LoadUnsafe(ref bRef, (nuint)(i + 8)), acc1);
            }
            if (i <= len - 8)
            {
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRef, (nuint)i), Vector256.LoadUnsafe(ref bRef, (nuint)i), acc0);
                i += 8;
            }
            sum = Vector256.Sum(acc0 + acc1);
        }
        else
        {
            int vecLen = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated && len >= vecLen)
            {
                Vector<float> acc = Vector<float>.Zero;
                int limit = len - vecLen;
                for (; i <= limit; i += vecLen)
                    acc += new Vector<float>(a.Slice(i, vecLen)) * new Vector<float>(b.Slice(i, vecLen));
                sum = Vector.Sum(acc);
            }
        }
        for (; i < len; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static void Axpy(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int len = dst.Length, i = 0;
        if (Fma.IsSupported && Vector256.IsHardwareAccelerated && len >= 8)
        {
            ref float dRef = ref MemoryMarshal.GetReference(dst);
            ref float sRef = ref MemoryMarshal.GetReference(src);
            var vScale = Vector256.Create(scale);
            int limit = len - 8;
            for (; i <= limit; i += 8)
            {
                nuint ui = (nuint)i;
                Vector256<float> res = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref sRef, ui), vScale, Vector256.LoadUnsafe(ref dRef, ui));
                res.StoreUnsafe(ref dRef, ui);
            }
        }
        else
        {
            int vecLen = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated && len >= vecLen)
            {
                var vScale = new Vector<float>(scale);
                int limit = len - vecLen;
                for (; i <= limit; i += vecLen)
                {
                    var d = new Vector<float>(dst.Slice(i, vecLen));
                    var s = new Vector<float>(src.Slice(i, vecLen));
                    (d + s * vScale).CopyTo(dst.Slice(i, vecLen));
                }
            }
        }
        for (; i < len; i++) dst[i] += src[i] * scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddInPlace(Span<float> dst, ReadOnlySpan<float> src, int len)
    {
        int i = 0, vecLen = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            int limit = len - vecLen;
            for (; i <= limit; i += vecLen)
            {
                var d = new Vector<float>(dst.Slice(i, vecLen));
                var s = new Vector<float>(src.Slice(i, vecLen));
                (d + s).CopyTo(dst.Slice(i, vecLen));
            }
        }
        for (; i < len; i++) dst[i] += src[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void AddRow(float[] table, int rowIdx, Span<float> dst, int width)
        => AddInPlace(dst, table.AsSpan(rowIdx * width, width), width);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void ApplyFilm(Span<float> dst, ReadOnlySpan<float> scale, ReadOnlySpan<float> shift, int len)
    {
        int i = 0, vecLen = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var ones = Vector<float>.One;
            int limit = len - vecLen;
            for (; i <= limit; i += vecLen)
            {
                var d = new Vector<float>(dst.Slice(i, vecLen));
                var s = new Vector<float>(scale.Slice(i, vecLen));
                var b = new Vector<float>(shift.Slice(i, vecLen));
                (d * (ones + s) + b).CopyTo(dst.Slice(i, vecLen));
            }
        }
        for (; i < len; i++) dst[i] = dst[i] * (1f + scale[i]) + shift[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float AdditivePointerTerm(
        ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> ctxKey,
        ReadOnlySpan<float> scoreW, float[] buf)
    {
        for (int i = 0; i < q.Length; i++) buf[i] = q[i] + k[i] + ctxKey[i];
        GeluInPlace(buf);
        return Dot(buf, scoreW);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearInto(
        ReadOnlySpan<float> x, float[] weight, float[] bias, Span<float> dst, int inDim, int outDim)
    {
        ReadOnlySpan<float> wSpan = weight;
        int o = 0;
        if (Fma.IsSupported && Vector256.IsHardwareAccelerated && inDim >= 8)
        {
            ref float xRef = ref MemoryMarshal.GetReference(x);
            ref float wBase = ref MemoryMarshal.GetReference(wSpan);
            int limitK = inDim - 8;
            int limitO = outDim - 3;
            for (; o < limitO; o += 4)
            {
                ref float w0 = ref Unsafe.Add(ref wBase, (nuint)(o * inDim));
                ref float w1 = ref Unsafe.Add(ref wBase, (nuint)((o + 1) * inDim));
                ref float w2 = ref Unsafe.Add(ref wBase, (nuint)((o + 2) * inDim));
                ref float w3 = ref Unsafe.Add(ref wBase, (nuint)((o + 3) * inDim));
                Vector256<float> acc0 = Vector256<float>.Zero, acc1 = Vector256<float>.Zero;
                Vector256<float> acc2 = Vector256<float>.Zero, acc3 = Vector256<float>.Zero;
                int k = 0;
                for (; k <= limitK; k += 8)
                {
                    nuint uk = (nuint)k;
                    Vector256<float> xv = Vector256.LoadUnsafe(ref xRef, uk);
                    acc0 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w0, uk), acc0);
                    acc1 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w1, uk), acc1);
                    acc2 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w2, uk), acc2);
                    acc3 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w3, uk), acc3);
                }
                float s0 = Vector256.Sum(acc0), s1 = Vector256.Sum(acc1), s2 = Vector256.Sum(acc2), s3 = Vector256.Sum(acc3);
                for (; k < inDim; k++)
                {
                    nuint uk = (nuint)k;
                    float xk = Unsafe.Add(ref xRef, uk);
                    s0 += xk * Unsafe.Add(ref w0, uk);
                    s1 += xk * Unsafe.Add(ref w1, uk);
                    s2 += xk * Unsafe.Add(ref w2, uk);
                    s3 += xk * Unsafe.Add(ref w3, uk);
                }
                dst[o] = s0 + bias[o];
                dst[o + 1] = s1 + bias[o + 1];
                dst[o + 2] = s2 + bias[o + 2];
                dst[o + 3] = s3 + bias[o + 3];
            }
        }
        else
        {
            int vecLen = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated && inDim >= vecLen)
            {
                int limitK = inDim - vecLen;
                int limitO = outDim - 3;
                for (; o < limitO; o += 4)
                {
                    ReadOnlySpan<float> w0 = wSpan.Slice(o * inDim, inDim);
                    ReadOnlySpan<float> w1 = wSpan.Slice((o + 1) * inDim, inDim);
                    ReadOnlySpan<float> w2 = wSpan.Slice((o + 2) * inDim, inDim);
                    ReadOnlySpan<float> w3 = wSpan.Slice((o + 3) * inDim, inDim);
                    Vector<float> acc0 = Vector<float>.Zero, acc1 = Vector<float>.Zero;
                    Vector<float> acc2 = Vector<float>.Zero, acc3 = Vector<float>.Zero;
                    int k = 0;
                    for (; k <= limitK; k += vecLen)
                    {
                        var xv = new Vector<float>(x.Slice(k, vecLen));
                        acc0 += xv * new Vector<float>(w0.Slice(k, vecLen));
                        acc1 += xv * new Vector<float>(w1.Slice(k, vecLen));
                        acc2 += xv * new Vector<float>(w2.Slice(k, vecLen));
                        acc3 += xv * new Vector<float>(w3.Slice(k, vecLen));
                    }
                    float s0 = Vector.Sum(acc0), s1 = Vector.Sum(acc1), s2 = Vector.Sum(acc2), s3 = Vector.Sum(acc3);
                    for (; k < inDim; k++)
                    {
                        float xk = x[k];
                        s0 += xk * w0[k]; s1 += xk * w1[k]; s2 += xk * w2[k]; s3 += xk * w3[k];
                    }
                    dst[o] = s0 + bias[o];
                    dst[o + 1] = s1 + bias[o + 1];
                    dst[o + 2] = s2 + bias[o + 2];
                    dst[o + 3] = s3 + bias[o + 3];
                }
            }
        }
        for (; o < outDim; o++) dst[o] = Dot(x, wSpan.Slice(o * inDim, inDim)) + bias[o];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearNoBiasInto(
        ReadOnlySpan<float> x, float[] weight, Span<float> dst, int inDim, int outDim)
    {
        ReadOnlySpan<float> wSpan = weight;
        int o = 0;
        if (Fma.IsSupported && Vector256.IsHardwareAccelerated && inDim >= 8)
        {
            ref float xRef = ref MemoryMarshal.GetReference(x);
            ref float wBase = ref MemoryMarshal.GetReference(wSpan);
            int limitK = inDim - 8;
            int limitO = outDim - 3;
            for (; o < limitO; o += 4)
            {
                ref float w0 = ref Unsafe.Add(ref wBase, (nuint)(o * inDim));
                ref float w1 = ref Unsafe.Add(ref wBase, (nuint)((o + 1) * inDim));
                ref float w2 = ref Unsafe.Add(ref wBase, (nuint)((o + 2) * inDim));
                ref float w3 = ref Unsafe.Add(ref wBase, (nuint)((o + 3) * inDim));
                Vector256<float> acc0 = Vector256<float>.Zero, acc1 = Vector256<float>.Zero;
                Vector256<float> acc2 = Vector256<float>.Zero, acc3 = Vector256<float>.Zero;
                int k = 0;
                for (; k <= limitK; k += 8)
                {
                    nuint uk = (nuint)k;
                    Vector256<float> xv = Vector256.LoadUnsafe(ref xRef, uk);
                    acc0 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w0, uk), acc0);
                    acc1 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w1, uk), acc1);
                    acc2 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w2, uk), acc2);
                    acc3 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w3, uk), acc3);
                }
                float s0 = Vector256.Sum(acc0), s1 = Vector256.Sum(acc1), s2 = Vector256.Sum(acc2), s3 = Vector256.Sum(acc3);
                for (; k < inDim; k++)
                {
                    nuint uk = (nuint)k;
                    float xk = Unsafe.Add(ref xRef, uk);
                    s0 += xk * Unsafe.Add(ref w0, uk);
                    s1 += xk * Unsafe.Add(ref w1, uk);
                    s2 += xk * Unsafe.Add(ref w2, uk);
                    s3 += xk * Unsafe.Add(ref w3, uk);
                }
                dst[o] = s0;
                dst[o + 1] = s1;
                dst[o + 2] = s2;
                dst[o + 3] = s3;
            }
        }
        else
        {
            int vecLen = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated && inDim >= vecLen)
            {
                int limitK = inDim - vecLen;
                int limitO = outDim - 3;
                for (; o < limitO; o += 4)
                {
                    ReadOnlySpan<float> w0 = wSpan.Slice(o * inDim, inDim);
                    ReadOnlySpan<float> w1 = wSpan.Slice((o + 1) * inDim, inDim);
                    ReadOnlySpan<float> w2 = wSpan.Slice((o + 2) * inDim, inDim);
                    ReadOnlySpan<float> w3 = wSpan.Slice((o + 3) * inDim, inDim);
                    Vector<float> acc0 = Vector<float>.Zero, acc1 = Vector<float>.Zero;
                    Vector<float> acc2 = Vector<float>.Zero, acc3 = Vector<float>.Zero;
                    int k = 0;
                    for (; k <= limitK; k += vecLen)
                    {
                        var xv = new Vector<float>(x.Slice(k, vecLen));
                        acc0 += xv * new Vector<float>(w0.Slice(k, vecLen));
                        acc1 += xv * new Vector<float>(w1.Slice(k, vecLen));
                        acc2 += xv * new Vector<float>(w2.Slice(k, vecLen));
                        acc3 += xv * new Vector<float>(w3.Slice(k, vecLen));
                    }
                    float s0 = Vector.Sum(acc0), s1 = Vector.Sum(acc1), s2 = Vector.Sum(acc2), s3 = Vector.Sum(acc3);
                    for (; k < inDim; k++)
                    {
                        float xk = x[k];
                        s0 += xk * w0[k]; s1 += xk * w1[k]; s2 += xk * w2[k]; s3 += xk * w3[k];
                    }
                    dst[o] = s0;
                    dst[o + 1] = s1;
                    dst[o + 2] = s2;
                    dst[o + 3] = s3;
                }
            }
        }
        for (; o < outDim; o++) dst[o] = Dot(x, wSpan.Slice(o * inDim, inDim));
    }

    /// <summary>
    /// Tiled 3-output x 4-token SIMD GEMM for rows [oStart, oEnd) of W:
    /// Y[m, o] = (addToOutput ? Y[m, o] : 0) + dot(X[m, 0..inDim], W[o, 0..inDim]) + (hasBias ? bias[o] : 0).
    /// Outer loop over W keeps 3 weight rows resident in L1 while streaming all M tokens, cutting W bandwidth by ~M x.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearBatchRange(
        ReadOnlySpan<float> x, int xStride,
        ReadOnlySpan<float> weight,
        ReadOnlySpan<float> bias,
        Span<float> y, int yStride,
        int nTokens, int inDim,
        int oStart, int oEnd,
        bool addToOutput)
    {
        bool hasBias = !bias.IsEmpty;
        int o = oStart;

        if (Fma.IsSupported && Vector256.IsHardwareAccelerated && inDim >= 8)
        {
            ref float xBase = ref MemoryMarshal.GetReference(x);
            ref float wBase = ref MemoryMarshal.GetReference(weight);
            ref float yBase = ref MemoryMarshal.GetReference(y);
            int limitO3 = oEnd - 2;
            int limitM4 = nTokens - 3;
            int limitK8 = inDim - 8;

            for (; o < limitO3; o += 3)
            {
                ref float w0 = ref Unsafe.Add(ref wBase, (nuint)(o * inDim));
                ref float w1 = ref Unsafe.Add(ref wBase, (nuint)((o + 1) * inDim));
                ref float w2 = ref Unsafe.Add(ref wBase, (nuint)((o + 2) * inDim));
                float b0 = hasBias ? bias[o] : 0f;
                float b1 = hasBias ? bias[o + 1] : 0f;
                float b2 = hasBias ? bias[o + 2] : 0f;

                int m = 0;
                for (; m < limitM4; m += 4)
                {
                    ref float x0 = ref Unsafe.Add(ref xBase, (nuint)(m * xStride));
                    ref float x1 = ref Unsafe.Add(ref xBase, (nuint)((m + 1) * xStride));
                    ref float x2 = ref Unsafe.Add(ref xBase, (nuint)((m + 2) * xStride));
                    ref float x3 = ref Unsafe.Add(ref xBase, (nuint)((m + 3) * xStride));

                    Vector256<float> a00 = Vector256<float>.Zero, a01 = Vector256<float>.Zero, a02 = Vector256<float>.Zero;
                    Vector256<float> a10 = Vector256<float>.Zero, a11 = Vector256<float>.Zero, a12 = Vector256<float>.Zero;
                    Vector256<float> a20 = Vector256<float>.Zero, a21 = Vector256<float>.Zero, a22 = Vector256<float>.Zero;
                    Vector256<float> a30 = Vector256<float>.Zero, a31 = Vector256<float>.Zero, a32 = Vector256<float>.Zero;

                    int k = 0;
                    for (; k <= limitK8; k += 8)
                    {
                        nuint uk = (nuint)k;
                        Vector256<float> wv0 = Vector256.LoadUnsafe(ref w0, uk);
                        Vector256<float> wv1 = Vector256.LoadUnsafe(ref w1, uk);
                        Vector256<float> wv2 = Vector256.LoadUnsafe(ref w2, uk);

                        Vector256<float> xv0 = Vector256.LoadUnsafe(ref x0, uk);
                        a00 = Fma.MultiplyAdd(xv0, wv0, a00);
                        a01 = Fma.MultiplyAdd(xv0, wv1, a01);
                        a02 = Fma.MultiplyAdd(xv0, wv2, a02);

                        Vector256<float> xv1 = Vector256.LoadUnsafe(ref x1, uk);
                        a10 = Fma.MultiplyAdd(xv1, wv0, a10);
                        a11 = Fma.MultiplyAdd(xv1, wv1, a11);
                        a12 = Fma.MultiplyAdd(xv1, wv2, a12);

                        Vector256<float> xv2 = Vector256.LoadUnsafe(ref x2, uk);
                        a20 = Fma.MultiplyAdd(xv2, wv0, a20);
                        a21 = Fma.MultiplyAdd(xv2, wv1, a21);
                        a22 = Fma.MultiplyAdd(xv2, wv2, a22);

                        Vector256<float> xv3 = Vector256.LoadUnsafe(ref x3, uk);
                        a30 = Fma.MultiplyAdd(xv3, wv0, a30);
                        a31 = Fma.MultiplyAdd(xv3, wv1, a31);
                        a32 = Fma.MultiplyAdd(xv3, wv2, a32);
                    }

                    float s00 = Vector256.Sum(a00), s01 = Vector256.Sum(a01), s02 = Vector256.Sum(a02);
                    float s10 = Vector256.Sum(a10), s11 = Vector256.Sum(a11), s12 = Vector256.Sum(a12);
                    float s20 = Vector256.Sum(a20), s21 = Vector256.Sum(a21), s22 = Vector256.Sum(a22);
                    float s30 = Vector256.Sum(a30), s31 = Vector256.Sum(a31), s32 = Vector256.Sum(a32);

                    for (; k < inDim; k++)
                    {
                        nuint uk = (nuint)k;
                        float wk0 = Unsafe.Add(ref w0, uk), wk1 = Unsafe.Add(ref w1, uk), wk2 = Unsafe.Add(ref w2, uk);
                        float xk0 = Unsafe.Add(ref x0, uk); s00 += xk0 * wk0; s01 += xk0 * wk1; s02 += xk0 * wk2;
                        float xk1 = Unsafe.Add(ref x1, uk); s10 += xk1 * wk0; s11 += xk1 * wk1; s12 += xk1 * wk2;
                        float xk2 = Unsafe.Add(ref x2, uk); s20 += xk2 * wk0; s21 += xk2 * wk1; s22 += xk2 * wk2;
                        float xk3 = Unsafe.Add(ref x3, uk); s30 += xk3 * wk0; s31 += xk3 * wk1; s32 += xk3 * wk2;
                    }

                    ref float y0 = ref Unsafe.Add(ref yBase, (nuint)(m * yStride + o));
                    ref float y1 = ref Unsafe.Add(ref yBase, (nuint)((m + 1) * yStride + o));
                    ref float y2 = ref Unsafe.Add(ref yBase, (nuint)((m + 2) * yStride + o));
                    ref float y3 = ref Unsafe.Add(ref yBase, (nuint)((m + 3) * yStride + o));
                    if (addToOutput)
                    {
                        y0 += s00 + b0; Unsafe.Add(ref y0, 1) += s01 + b1; Unsafe.Add(ref y0, 2) += s02 + b2;
                        y1 += s10 + b0; Unsafe.Add(ref y1, 1) += s11 + b1; Unsafe.Add(ref y1, 2) += s12 + b2;
                        y2 += s20 + b0; Unsafe.Add(ref y2, 1) += s21 + b1; Unsafe.Add(ref y2, 2) += s22 + b2;
                        y3 += s30 + b0; Unsafe.Add(ref y3, 1) += s31 + b1; Unsafe.Add(ref y3, 2) += s32 + b2;
                    }
                    else
                    {
                        y0 = s00 + b0; Unsafe.Add(ref y0, 1) = s01 + b1; Unsafe.Add(ref y0, 2) = s02 + b2;
                        y1 = s10 + b0; Unsafe.Add(ref y1, 1) = s11 + b1; Unsafe.Add(ref y1, 2) = s12 + b2;
                        y2 = s20 + b0; Unsafe.Add(ref y2, 1) = s21 + b1; Unsafe.Add(ref y2, 2) = s22 + b2;
                        y3 = s30 + b0; Unsafe.Add(ref y3, 1) = s31 + b1; Unsafe.Add(ref y3, 2) = s32 + b2;
                    }
                }

                for (; m < nTokens; m++)
                {
                    ref float xm = ref Unsafe.Add(ref xBase, (nuint)(m * xStride));
                    Vector256<float> a0 = Vector256<float>.Zero, a1 = Vector256<float>.Zero, a2 = Vector256<float>.Zero;
                    int k = 0;
                    for (; k <= limitK8; k += 8)
                    {
                        nuint uk = (nuint)k;
                        Vector256<float> xv = Vector256.LoadUnsafe(ref xm, uk);
                        a0 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w0, uk), a0);
                        a1 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w1, uk), a1);
                        a2 = Fma.MultiplyAdd(xv, Vector256.LoadUnsafe(ref w2, uk), a2);
                    }
                    float s0 = Vector256.Sum(a0), s1 = Vector256.Sum(a1), s2 = Vector256.Sum(a2);
                    for (; k < inDim; k++)
                    {
                        nuint uk = (nuint)k;
                        float xk = Unsafe.Add(ref xm, uk);
                        s0 += xk * Unsafe.Add(ref w0, uk);
                        s1 += xk * Unsafe.Add(ref w1, uk);
                        s2 += xk * Unsafe.Add(ref w2, uk);
                    }
                    ref float ym = ref Unsafe.Add(ref yBase, (nuint)(m * yStride + o));
                    if (addToOutput)
                    {
                        ym += s0 + b0; Unsafe.Add(ref ym, 1) += s1 + b1; Unsafe.Add(ref ym, 2) += s2 + b2;
                    }
                    else
                    {
                        ym = s0 + b0; Unsafe.Add(ref ym, 1) = s1 + b1; Unsafe.Add(ref ym, 2) = s2 + b2;
                    }
                }
            }
        }
        else
        {
        int vecLen = Vector<float>.Count;
        bool useSimd = Vector.IsHardwareAccelerated && inDim >= vecLen;
        int vecCount = inDim / vecLen;
        int tailStart = vecCount * vecLen;

        if (useSimd)
        {
            int limitO3 = oEnd - 2;
            int limitM4 = nTokens - 3;

            for (; o < limitO3; o += 3)
            {
                ReadOnlySpan<float> w0 = weight.Slice(o * inDim, inDim);
                ReadOnlySpan<float> w1 = weight.Slice((o + 1) * inDim, inDim);
                ReadOnlySpan<float> w2 = weight.Slice((o + 2) * inDim, inDim);
                ReadOnlySpan<Vector<float>> wv0Span = MemoryMarshal.Cast<float, Vector<float>>(w0);
                ReadOnlySpan<Vector<float>> wv1Span = MemoryMarshal.Cast<float, Vector<float>>(w1);
                ReadOnlySpan<Vector<float>> wv2Span = MemoryMarshal.Cast<float, Vector<float>>(w2);
                float b0 = hasBias ? bias[o] : 0f;
                float b1 = hasBias ? bias[o + 1] : 0f;
                float b2 = hasBias ? bias[o + 2] : 0f;

                int m = 0;
                for (; m < limitM4; m += 4)
                {
                    ReadOnlySpan<float> x0 = x.Slice(m * xStride, inDim);
                    ReadOnlySpan<float> x1 = x.Slice((m + 1) * xStride, inDim);
                    ReadOnlySpan<float> x2 = x.Slice((m + 2) * xStride, inDim);
                    ReadOnlySpan<float> x3 = x.Slice((m + 3) * xStride, inDim);
                    ReadOnlySpan<Vector<float>> xv0Span = MemoryMarshal.Cast<float, Vector<float>>(x0);
                    ReadOnlySpan<Vector<float>> xv1Span = MemoryMarshal.Cast<float, Vector<float>>(x1);
                    ReadOnlySpan<Vector<float>> xv2Span = MemoryMarshal.Cast<float, Vector<float>>(x2);
                    ReadOnlySpan<Vector<float>> xv3Span = MemoryMarshal.Cast<float, Vector<float>>(x3);

                    Vector<float> a00 = Vector<float>.Zero, a01 = Vector<float>.Zero, a02 = Vector<float>.Zero;
                    Vector<float> a10 = Vector<float>.Zero, a11 = Vector<float>.Zero, a12 = Vector<float>.Zero;
                    Vector<float> a20 = Vector<float>.Zero, a21 = Vector<float>.Zero, a22 = Vector<float>.Zero;
                    Vector<float> a30 = Vector<float>.Zero, a31 = Vector<float>.Zero, a32 = Vector<float>.Zero;

                    for (int kv = 0; kv < vecCount; kv++)
                    {
                        Vector<float> wv0 = wv0Span[kv];
                        Vector<float> wv1 = wv1Span[kv];
                        Vector<float> wv2 = wv2Span[kv];

                        Vector<float> xv0 = xv0Span[kv];
                        a00 += xv0 * wv0; a01 += xv0 * wv1; a02 += xv0 * wv2;

                        Vector<float> xv1 = xv1Span[kv];
                        a10 += xv1 * wv0; a11 += xv1 * wv1; a12 += xv1 * wv2;

                        Vector<float> xv2 = xv2Span[kv];
                        a20 += xv2 * wv0; a21 += xv2 * wv1; a22 += xv2 * wv2;

                        Vector<float> xv3 = xv3Span[kv];
                        a30 += xv3 * wv0; a31 += xv3 * wv1; a32 += xv3 * wv2;
                    }

                    float s00 = Vector.Sum(a00), s01 = Vector.Sum(a01), s02 = Vector.Sum(a02);
                    float s10 = Vector.Sum(a10), s11 = Vector.Sum(a11), s12 = Vector.Sum(a12);
                    float s20 = Vector.Sum(a20), s21 = Vector.Sum(a21), s22 = Vector.Sum(a22);
                    float s30 = Vector.Sum(a30), s31 = Vector.Sum(a31), s32 = Vector.Sum(a32);

                    for (int k = tailStart; k < inDim; k++)
                    {
                        float wk0 = w0[k], wk1 = w1[k], wk2 = w2[k];
                        float xk0 = x0[k]; s00 += xk0 * wk0; s01 += xk0 * wk1; s02 += xk0 * wk2;
                        float xk1 = x1[k]; s10 += xk1 * wk0; s11 += xk1 * wk1; s12 += xk1 * wk2;
                        float xk2 = x2[k]; s20 += xk2 * wk0; s21 += xk2 * wk1; s22 += xk2 * wk2;
                        float xk3 = x3[k]; s30 += xk3 * wk0; s31 += xk3 * wk1; s32 += xk3 * wk2;
                    }

                    int y0 = m * yStride + o;
                    int y1 = (m + 1) * yStride + o;
                    int y2 = (m + 2) * yStride + o;
                    int y3 = (m + 3) * yStride + o;
                    if (addToOutput)
                    {
                        y[y0] += s00 + b0; y[y0 + 1] += s01 + b1; y[y0 + 2] += s02 + b2;
                        y[y1] += s10 + b0; y[y1 + 1] += s11 + b1; y[y1 + 2] += s12 + b2;
                        y[y2] += s20 + b0; y[y2 + 1] += s21 + b1; y[y2 + 2] += s22 + b2;
                        y[y3] += s30 + b0; y[y3 + 1] += s31 + b1; y[y3 + 2] += s32 + b2;
                    }
                    else
                    {
                        y[y0] = s00 + b0; y[y0 + 1] = s01 + b1; y[y0 + 2] = s02 + b2;
                        y[y1] = s10 + b0; y[y1 + 1] = s11 + b1; y[y1 + 2] = s12 + b2;
                        y[y2] = s20 + b0; y[y2 + 1] = s21 + b1; y[y2 + 2] = s22 + b2;
                        y[y3] = s30 + b0; y[y3 + 1] = s31 + b1; y[y3 + 2] = s32 + b2;
                    }
                }

                for (; m < nTokens; m++)
                {
                    ReadOnlySpan<float> xm = x.Slice(m * xStride, inDim);
                    ReadOnlySpan<Vector<float>> xvmSpan = MemoryMarshal.Cast<float, Vector<float>>(xm);
                    Vector<float> a0 = Vector<float>.Zero, a1 = Vector<float>.Zero, a2 = Vector<float>.Zero;
                    for (int kv = 0; kv < vecCount; kv++)
                    {
                        Vector<float> xv = xvmSpan[kv];
                        a0 += xv * wv0Span[kv];
                        a1 += xv * wv1Span[kv];
                        a2 += xv * wv2Span[kv];
                    }
                    float s0 = Vector.Sum(a0), s1 = Vector.Sum(a1), s2 = Vector.Sum(a2);
                    for (int k = tailStart; k < inDim; k++)
                    {
                        float xk = xm[k];
                        s0 += xk * w0[k]; s1 += xk * w1[k]; s2 += xk * w2[k];
                    }
                    int ym = m * yStride + o;
                    if (addToOutput)
                    {
                        y[ym] += s0 + b0; y[ym + 1] += s1 + b1; y[ym + 2] += s2 + b2;
                    }
                    else
                    {
                        y[ym] = s0 + b0; y[ym + 1] = s1 + b1; y[ym + 2] = s2 + b2;
                    }
                }
            }
        }
        }

        for (; o < oEnd; o++)
        {
            ReadOnlySpan<float> wo = weight.Slice(o * inDim, inDim);
            float bo = hasBias ? bias[o] : 0f;
            for (int m = 0; m < nTokens; m++)
            {
                float val = Dot(x.Slice(m * xStride, inDim), wo) + bo;
                int ym = m * yStride + o;
                if (addToOutput) y[ym] += val;
                else y[ym] = val;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> LoadInt8AsFloat256(ref sbyte src, nuint offset)
    {
        long bits = Unsafe.ReadUnaligned<long>(ref Unsafe.As<sbyte, byte>(ref Unsafe.Add(ref src, offset)));
        return Avx.ConvertToVector256Single(
            Avx2.ConvertToVector256Int32(Vector128.CreateScalarUnsafe(bits).AsSByte()));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static float DotInt8(ReadOnlySpan<float> a, ReadOnlySpan<sbyte> b)
    {
        int len = a.Length, i = 0;
        float sum = 0f;
        if (Avx2.IsSupported && Fma.IsSupported && Vector256.IsHardwareAccelerated && len >= 8)
        {
            ref float aRef = ref MemoryMarshal.GetReference(a);
            ref sbyte bRef = ref MemoryMarshal.GetReference(b);
            Vector256<float> acc0 = Vector256<float>.Zero;
            Vector256<float> acc1 = Vector256<float>.Zero;
            int limit16 = len - 16;
            for (; i <= limit16; i += 16)
            {
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRef, (nuint)i), LoadInt8AsFloat256(ref bRef, (nuint)i), acc0);
                acc1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRef, (nuint)(i + 8)), LoadInt8AsFloat256(ref bRef, (nuint)(i + 8)), acc1);
            }
            if (i <= len - 8)
            {
                acc0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref aRef, (nuint)i), LoadInt8AsFloat256(ref bRef, (nuint)i), acc0);
                i += 8;
            }
            sum = Vector256.Sum(acc0 + acc1);
        }
        else
        {
            int sbLen = Vector<sbyte>.Count;
            int fLen = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated && len >= sbLen)
            {
                Vector<float> acc = Vector<float>.Zero;
                int limit = len - sbLen;
                for (; i <= limit; i += sbLen)
                {
                    var vsb = new Vector<sbyte>(b.Slice(i, sbLen));
                    Vector.Widen(vsb, out Vector<short> s0, out Vector<short> s1);
                    Vector.Widen(s0, out Vector<int> i0, out Vector<int> i1);
                    Vector.Widen(s1, out Vector<int> i2, out Vector<int> i3);
                    acc += new Vector<float>(a.Slice(i, fLen)) * Vector.ConvertToSingle(i0);
                    acc += new Vector<float>(a.Slice(i + fLen, fLen)) * Vector.ConvertToSingle(i1);
                    acc += new Vector<float>(a.Slice(i + 2 * fLen, fLen)) * Vector.ConvertToSingle(i2);
                    acc += new Vector<float>(a.Slice(i + 3 * fLen, fLen)) * Vector.ConvertToSingle(i3);
                }
                sum = Vector.Sum(acc);
            }
        }
        for (; i < len; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearInto(
        ReadOnlySpan<float> x, in WeightMatrix weight, float[] bias, Span<float> dst, int inDim, int outDim)
    {
        if (!weight.IsInt8)
        {
            LinearInto(x, weight.FloatData!, bias, dst, inDim, outDim);
            return;
        }
        LinearIntoInt8(x, weight.Int8Data!, weight.RowScales!, bias, dst, inDim, outDim);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearIntoInt8(
        ReadOnlySpan<float> x, ReadOnlySpan<sbyte> qWeight, ReadOnlySpan<float> rowScales,
        ReadOnlySpan<float> bias, Span<float> dst, int inDim, int outDim)
    {
        int o = 0;
        if (Avx2.IsSupported && Fma.IsSupported && Vector256.IsHardwareAccelerated && inDim >= 8)
        {
            ref float xRef = ref MemoryMarshal.GetReference(x);
            ref sbyte wBase = ref MemoryMarshal.GetReference(qWeight);
            int limitK = inDim - 8;
            int limitO = outDim - 3;
            for (; o < limitO; o += 4)
            {
                ref sbyte w0 = ref Unsafe.Add(ref wBase, (nuint)(o * inDim));
                ref sbyte w1 = ref Unsafe.Add(ref wBase, (nuint)((o + 1) * inDim));
                ref sbyte w2 = ref Unsafe.Add(ref wBase, (nuint)((o + 2) * inDim));
                ref sbyte w3 = ref Unsafe.Add(ref wBase, (nuint)((o + 3) * inDim));
                Vector256<float> acc0 = Vector256<float>.Zero, acc1 = Vector256<float>.Zero;
                Vector256<float> acc2 = Vector256<float>.Zero, acc3 = Vector256<float>.Zero;
                int k = 0;
                for (; k <= limitK; k += 8)
                {
                    nuint uk = (nuint)k;
                    Vector256<float> xv = Vector256.LoadUnsafe(ref xRef, uk);
                    acc0 = Fma.MultiplyAdd(xv, LoadInt8AsFloat256(ref w0, uk), acc0);
                    acc1 = Fma.MultiplyAdd(xv, LoadInt8AsFloat256(ref w1, uk), acc1);
                    acc2 = Fma.MultiplyAdd(xv, LoadInt8AsFloat256(ref w2, uk), acc2);
                    acc3 = Fma.MultiplyAdd(xv, LoadInt8AsFloat256(ref w3, uk), acc3);
                }
                float s0 = Vector256.Sum(acc0), s1 = Vector256.Sum(acc1), s2 = Vector256.Sum(acc2), s3 = Vector256.Sum(acc3);
                for (; k < inDim; k++)
                {
                    nuint uk = (nuint)k;
                    float xk = Unsafe.Add(ref xRef, uk);
                    s0 += xk * Unsafe.Add(ref w0, uk);
                    s1 += xk * Unsafe.Add(ref w1, uk);
                    s2 += xk * Unsafe.Add(ref w2, uk);
                    s3 += xk * Unsafe.Add(ref w3, uk);
                }
                dst[o] = s0 * rowScales[o] + bias[o];
                dst[o + 1] = s1 * rowScales[o + 1] + bias[o + 1];
                dst[o + 2] = s2 * rowScales[o + 2] + bias[o + 2];
                dst[o + 3] = s3 * rowScales[o + 3] + bias[o + 3];
            }
        }
        for (; o < outDim; o++)
        {
            dst[o] = DotInt8(x, qWeight.Slice(o * inDim, inDim)) * rowScales[o] + bias[o];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearBatchRange(
        ReadOnlySpan<float> x, int xStride,
        in WeightMatrix weight,
        ReadOnlySpan<float> bias,
        Span<float> y, int yStride,
        int nTokens, int inDim,
        int oStart, int oEnd,
        bool addToOutput)
    {
        if (!weight.IsInt8)
        {
            LinearBatchRange(x, xStride, weight.FloatData!, bias, y, yStride, nTokens, inDim, oStart, oEnd, addToOutput);
            return;
        }
        LinearBatchRangeInt8(x, xStride, weight.Int8Data!, weight.RowScales!, bias, y, yStride, nTokens, inDim, oStart, oEnd, addToOutput);
    }

    /// <summary>
    /// W8A32 tiled 3-output x 4-token SIMD GEMM for symmetric per-row int8 weights:
    /// Y[m, o] = (addToOutput ? Y[m, o] : 0) + rowScales[o] * dot(X[m, 0..inDim], Q[o, 0..inDim]) + bias[o].
    /// Unpacks each 8-byte int8 weight slice once in registers and reuses it across 4 tokens,
    /// cutting weight memory traffic by 4x with zero extra quantization error.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LinearBatchRangeInt8(
        ReadOnlySpan<float> x, int xStride,
        ReadOnlySpan<sbyte> qWeight,
        ReadOnlySpan<float> rowScales,
        ReadOnlySpan<float> bias,
        Span<float> y, int yStride,
        int nTokens, int inDim,
        int oStart, int oEnd,
        bool addToOutput)
    {
        bool hasBias = !bias.IsEmpty;
        int o = oStart;

        if (Avx2.IsSupported && Fma.IsSupported && Vector256.IsHardwareAccelerated && inDim >= 8)
        {
            ref float xBase = ref MemoryMarshal.GetReference(x);
            ref sbyte wBase = ref MemoryMarshal.GetReference(qWeight);
            ref float yBase = ref MemoryMarshal.GetReference(y);
            int limitO3 = oEnd - 2;
            int limitM4 = nTokens - 3;
            int limitK8 = inDim - 8;

            for (; o < limitO3; o += 3)
            {
                ref sbyte w0 = ref Unsafe.Add(ref wBase, (nuint)(o * inDim));
                ref sbyte w1 = ref Unsafe.Add(ref wBase, (nuint)((o + 1) * inDim));
                ref sbyte w2 = ref Unsafe.Add(ref wBase, (nuint)((o + 2) * inDim));
                float sc0 = rowScales[o], sc1 = rowScales[o + 1], sc2 = rowScales[o + 2];
                float b0 = hasBias ? bias[o] : 0f;
                float b1 = hasBias ? bias[o + 1] : 0f;
                float b2 = hasBias ? bias[o + 2] : 0f;

                int m = 0;
                for (; m < limitM4; m += 4)
                {
                    ref float x0 = ref Unsafe.Add(ref xBase, (nuint)(m * xStride));
                    ref float x1 = ref Unsafe.Add(ref xBase, (nuint)((m + 1) * xStride));
                    ref float x2 = ref Unsafe.Add(ref xBase, (nuint)((m + 2) * xStride));
                    ref float x3 = ref Unsafe.Add(ref xBase, (nuint)((m + 3) * xStride));

                    Vector256<float> a00 = Vector256<float>.Zero, a01 = Vector256<float>.Zero, a02 = Vector256<float>.Zero;
                    Vector256<float> a10 = Vector256<float>.Zero, a11 = Vector256<float>.Zero, a12 = Vector256<float>.Zero;
                    Vector256<float> a20 = Vector256<float>.Zero, a21 = Vector256<float>.Zero, a22 = Vector256<float>.Zero;
                    Vector256<float> a30 = Vector256<float>.Zero, a31 = Vector256<float>.Zero, a32 = Vector256<float>.Zero;

                    int k = 0;
                    for (; k <= limitK8; k += 8)
                    {
                        nuint uk = (nuint)k;
                        Vector256<float> wv0 = LoadInt8AsFloat256(ref w0, uk);
                        Vector256<float> wv1 = LoadInt8AsFloat256(ref w1, uk);
                        Vector256<float> wv2 = LoadInt8AsFloat256(ref w2, uk);

                        Vector256<float> xv0 = Vector256.LoadUnsafe(ref x0, uk);
                        a00 = Fma.MultiplyAdd(xv0, wv0, a00);
                        a01 = Fma.MultiplyAdd(xv0, wv1, a01);
                        a02 = Fma.MultiplyAdd(xv0, wv2, a02);

                        Vector256<float> xv1 = Vector256.LoadUnsafe(ref x1, uk);
                        a10 = Fma.MultiplyAdd(xv1, wv0, a10);
                        a11 = Fma.MultiplyAdd(xv1, wv1, a11);
                        a12 = Fma.MultiplyAdd(xv1, wv2, a12);

                        Vector256<float> xv2 = Vector256.LoadUnsafe(ref x2, uk);
                        a20 = Fma.MultiplyAdd(xv2, wv0, a20);
                        a21 = Fma.MultiplyAdd(xv2, wv1, a21);
                        a22 = Fma.MultiplyAdd(xv2, wv2, a22);

                        Vector256<float> xv3 = Vector256.LoadUnsafe(ref x3, uk);
                        a30 = Fma.MultiplyAdd(xv3, wv0, a30);
                        a31 = Fma.MultiplyAdd(xv3, wv1, a31);
                        a32 = Fma.MultiplyAdd(xv3, wv2, a32);
                    }

                    float s00 = Vector256.Sum(a00), s01 = Vector256.Sum(a01), s02 = Vector256.Sum(a02);
                    float s10 = Vector256.Sum(a10), s11 = Vector256.Sum(a11), s12 = Vector256.Sum(a12);
                    float s20 = Vector256.Sum(a20), s21 = Vector256.Sum(a21), s22 = Vector256.Sum(a22);
                    float s30 = Vector256.Sum(a30), s31 = Vector256.Sum(a31), s32 = Vector256.Sum(a32);

                    for (; k < inDim; k++)
                    {
                        nuint uk = (nuint)k;
                        float wk0 = Unsafe.Add(ref w0, uk), wk1 = Unsafe.Add(ref w1, uk), wk2 = Unsafe.Add(ref w2, uk);
                        float xk0 = Unsafe.Add(ref x0, uk); s00 += xk0 * wk0; s01 += xk0 * wk1; s02 += xk0 * wk2;
                        float xk1 = Unsafe.Add(ref x1, uk); s10 += xk1 * wk0; s11 += xk1 * wk1; s12 += xk1 * wk2;
                        float xk2 = Unsafe.Add(ref x2, uk); s20 += xk2 * wk0; s21 += xk2 * wk1; s22 += xk2 * wk2;
                        float xk3 = Unsafe.Add(ref x3, uk); s30 += xk3 * wk0; s31 += xk3 * wk1; s32 += xk3 * wk2;
                    }

                    ref float y0 = ref Unsafe.Add(ref yBase, (nuint)(m * yStride + o));
                    ref float y1 = ref Unsafe.Add(ref yBase, (nuint)((m + 1) * yStride + o));
                    ref float y2 = ref Unsafe.Add(ref yBase, (nuint)((m + 2) * yStride + o));
                    ref float y3 = ref Unsafe.Add(ref yBase, (nuint)((m + 3) * yStride + o));
                    if (addToOutput)
                    {
                        y0 += s00 * sc0 + b0; Unsafe.Add(ref y0, 1) += s01 * sc1 + b1; Unsafe.Add(ref y0, 2) += s02 * sc2 + b2;
                        y1 += s10 * sc0 + b0; Unsafe.Add(ref y1, 1) += s11 * sc1 + b1; Unsafe.Add(ref y1, 2) += s12 * sc2 + b2;
                        y2 += s20 * sc0 + b0; Unsafe.Add(ref y2, 1) += s21 * sc1 + b1; Unsafe.Add(ref y2, 2) += s22 * sc2 + b2;
                        y3 += s30 * sc0 + b0; Unsafe.Add(ref y3, 1) += s31 * sc1 + b1; Unsafe.Add(ref y3, 2) += s32 * sc2 + b2;
                    }
                    else
                    {
                        y0 = s00 * sc0 + b0; Unsafe.Add(ref y0, 1) = s01 * sc1 + b1; Unsafe.Add(ref y0, 2) = s02 * sc2 + b2;
                        y1 = s10 * sc0 + b0; Unsafe.Add(ref y1, 1) = s11 * sc1 + b1; Unsafe.Add(ref y1, 2) = s12 * sc2 + b2;
                        y2 = s20 * sc0 + b0; Unsafe.Add(ref y2, 1) = s21 * sc1 + b1; Unsafe.Add(ref y2, 2) = s22 * sc2 + b2;
                        y3 = s30 * sc0 + b0; Unsafe.Add(ref y3, 1) = s31 * sc1 + b1; Unsafe.Add(ref y3, 2) = s32 * sc2 + b2;
                    }
                }

                for (; m < nTokens; m++)
                {
                    ref float xm = ref Unsafe.Add(ref xBase, (nuint)(m * xStride));
                    Vector256<float> a0 = Vector256<float>.Zero, a1 = Vector256<float>.Zero, a2 = Vector256<float>.Zero;
                    int k = 0;
                    for (; k <= limitK8; k += 8)
                    {
                        nuint uk = (nuint)k;
                        Vector256<float> xv = Vector256.LoadUnsafe(ref xm, uk);
                        a0 = Fma.MultiplyAdd(xv, LoadInt8AsFloat256(ref w0, uk), a0);
                        a1 = Fma.MultiplyAdd(xv, LoadInt8AsFloat256(ref w1, uk), a1);
                        a2 = Fma.MultiplyAdd(xv, LoadInt8AsFloat256(ref w2, uk), a2);
                    }
                    float s0 = Vector256.Sum(a0), s1 = Vector256.Sum(a1), s2 = Vector256.Sum(a2);
                    for (; k < inDim; k++)
                    {
                        nuint uk = (nuint)k;
                        float xk = Unsafe.Add(ref xm, uk);
                        s0 += xk * Unsafe.Add(ref w0, uk);
                        s1 += xk * Unsafe.Add(ref w1, uk);
                        s2 += xk * Unsafe.Add(ref w2, uk);
                    }
                    ref float ym = ref Unsafe.Add(ref yBase, (nuint)(m * yStride + o));
                    if (addToOutput)
                    {
                        ym += s0 * sc0 + b0; Unsafe.Add(ref ym, 1) += s1 * sc1 + b1; Unsafe.Add(ref ym, 2) += s2 * sc2 + b2;
                    }
                    else
                    {
                        ym = s0 * sc0 + b0; Unsafe.Add(ref ym, 1) = s1 * sc1 + b1; Unsafe.Add(ref ym, 2) = s2 * sc2 + b2;
                    }
                }
            }
        }
        else
        {
            int sbLen = Vector<sbyte>.Count;
            int fLen = Vector<float>.Count;
            if (Vector.IsHardwareAccelerated && inDim >= sbLen)
            {
                int limitO3 = oEnd - 2;
                int limitM4 = nTokens - 3;
                int limitK = inDim - sbLen;

                for (; o < limitO3; o += 3)
                {
                    ReadOnlySpan<sbyte> w0 = qWeight.Slice(o * inDim, inDim);
                    ReadOnlySpan<sbyte> w1 = qWeight.Slice((o + 1) * inDim, inDim);
                    ReadOnlySpan<sbyte> w2 = qWeight.Slice((o + 2) * inDim, inDim);
                    float sc0 = rowScales[o], sc1 = rowScales[o + 1], sc2 = rowScales[o + 2];
                    float b0 = hasBias ? bias[o] : 0f;
                    float b1 = hasBias ? bias[o + 1] : 0f;
                    float b2 = hasBias ? bias[o + 2] : 0f;

                    int m = 0;
                    for (; m < limitM4; m += 4)
                    {
                        ReadOnlySpan<float> x0 = x.Slice(m * xStride, inDim);
                        ReadOnlySpan<float> x1 = x.Slice((m + 1) * xStride, inDim);
                        ReadOnlySpan<float> x2 = x.Slice((m + 2) * xStride, inDim);
                        ReadOnlySpan<float> x3 = x.Slice((m + 3) * xStride, inDim);

                        Vector<float> a00 = Vector<float>.Zero, a01 = Vector<float>.Zero, a02 = Vector<float>.Zero;
                        Vector<float> a10 = Vector<float>.Zero, a11 = Vector<float>.Zero, a12 = Vector<float>.Zero;
                        Vector<float> a20 = Vector<float>.Zero, a21 = Vector<float>.Zero, a22 = Vector<float>.Zero;
                        Vector<float> a30 = Vector<float>.Zero, a31 = Vector<float>.Zero, a32 = Vector<float>.Zero;

                        int k = 0;
                        for (; k <= limitK; k += sbLen)
                        {
                            Vector.Widen(new Vector<sbyte>(w0.Slice(k, sbLen)), out Vector<short> w0s0, out Vector<short> w0s1);
                            Vector.Widen(w0s0, out Vector<int> w0i0, out Vector<int> w0i1);
                            Vector.Widen(w0s1, out Vector<int> w0i2, out Vector<int> w0i3);

                            Vector.Widen(new Vector<sbyte>(w1.Slice(k, sbLen)), out Vector<short> w1s0, out Vector<short> w1s1);
                            Vector.Widen(w1s0, out Vector<int> w1i0, out Vector<int> w1i1);
                            Vector.Widen(w1s1, out Vector<int> w1i2, out Vector<int> w1i3);

                            Vector.Widen(new Vector<sbyte>(w2.Slice(k, sbLen)), out Vector<short> w2s0, out Vector<short> w2s1);
                            Vector.Widen(w2s0, out Vector<int> w2i0, out Vector<int> w2i1);
                            Vector.Widen(w2s1, out Vector<int> w2i2, out Vector<int> w2i3);

                            // Sub-chunk 0..3
                            int k0 = k, k1 = k + fLen, k2 = k + 2 * fLen, k3 = k + 3 * fLen;
                            Vector<float> f00 = Vector.ConvertToSingle(w0i0), f10 = Vector.ConvertToSingle(w1i0), f20 = Vector.ConvertToSingle(w2i0);
                            Vector<float> xv = new Vector<float>(x0.Slice(k0, fLen)); a00 += xv * f00; a01 += xv * f10; a02 += xv * f20;
                            xv = new Vector<float>(x1.Slice(k0, fLen)); a10 += xv * f00; a11 += xv * f10; a12 += xv * f20;
                            xv = new Vector<float>(x2.Slice(k0, fLen)); a20 += xv * f00; a21 += xv * f10; a22 += xv * f20;
                            xv = new Vector<float>(x3.Slice(k0, fLen)); a30 += xv * f00; a31 += xv * f10; a32 += xv * f20;

                            Vector<float> f01 = Vector.ConvertToSingle(w0i1), f11 = Vector.ConvertToSingle(w1i1), f21 = Vector.ConvertToSingle(w2i1);
                            xv = new Vector<float>(x0.Slice(k1, fLen)); a00 += xv * f01; a01 += xv * f11; a02 += xv * f21;
                            xv = new Vector<float>(x1.Slice(k1, fLen)); a10 += xv * f01; a11 += xv * f11; a12 += xv * f21;
                            xv = new Vector<float>(x2.Slice(k1, fLen)); a20 += xv * f01; a21 += xv * f11; a22 += xv * f21;
                            xv = new Vector<float>(x3.Slice(k1, fLen)); a30 += xv * f01; a31 += xv * f11; a32 += xv * f21;

                            Vector<float> f02 = Vector.ConvertToSingle(w0i2), f12 = Vector.ConvertToSingle(w1i2), f22 = Vector.ConvertToSingle(w2i2);
                            xv = new Vector<float>(x0.Slice(k2, fLen)); a00 += xv * f02; a01 += xv * f12; a02 += xv * f22;
                            xv = new Vector<float>(x1.Slice(k2, fLen)); a10 += xv * f02; a11 += xv * f12; a12 += xv * f22;
                            xv = new Vector<float>(x2.Slice(k2, fLen)); a20 += xv * f02; a21 += xv * f12; a22 += xv * f22;
                            xv = new Vector<float>(x3.Slice(k2, fLen)); a30 += xv * f02; a31 += xv * f12; a32 += xv * f22;

                            Vector<float> f03 = Vector.ConvertToSingle(w0i3), f13 = Vector.ConvertToSingle(w1i3), f23 = Vector.ConvertToSingle(w2i3);
                            xv = new Vector<float>(x0.Slice(k3, fLen)); a00 += xv * f03; a01 += xv * f13; a02 += xv * f23;
                            xv = new Vector<float>(x1.Slice(k3, fLen)); a10 += xv * f03; a11 += xv * f13; a12 += xv * f23;
                            xv = new Vector<float>(x2.Slice(k3, fLen)); a20 += xv * f03; a21 += xv * f13; a22 += xv * f23;
                            xv = new Vector<float>(x3.Slice(k3, fLen)); a30 += xv * f03; a31 += xv * f13; a32 += xv * f23;
                        }

                        float s00 = Vector.Sum(a00), s01 = Vector.Sum(a01), s02 = Vector.Sum(a02);
                        float s10 = Vector.Sum(a10), s11 = Vector.Sum(a11), s12 = Vector.Sum(a12);
                        float s20 = Vector.Sum(a20), s21 = Vector.Sum(a21), s22 = Vector.Sum(a22);
                        float s30 = Vector.Sum(a30), s31 = Vector.Sum(a31), s32 = Vector.Sum(a32);

                        for (; k < inDim; k++)
                        {
                            float wk0 = w0[k], wk1 = w1[k], wk2 = w2[k];
                            float xk0 = x0[k]; s00 += xk0 * wk0; s01 += xk0 * wk1; s02 += xk0 * wk2;
                            float xk1 = x1[k]; s10 += xk1 * wk0; s11 += xk1 * wk1; s12 += xk1 * wk2;
                            float xk2 = x2[k]; s20 += xk2 * wk0; s21 += xk2 * wk1; s22 += xk2 * wk2;
                            float xk3 = x3[k]; s30 += xk3 * wk0; s31 += xk3 * wk1; s32 += xk3 * wk2;
                        }

                        int y0 = m * yStride + o;
                        int y1 = (m + 1) * yStride + o;
                        int y2 = (m + 2) * yStride + o;
                        int y3 = (m + 3) * yStride + o;
                        if (addToOutput)
                        {
                            y[y0] += s00 * sc0 + b0; y[y0 + 1] += s01 * sc1 + b1; y[y0 + 2] += s02 * sc2 + b2;
                            y[y1] += s10 * sc0 + b0; y[y1 + 1] += s11 * sc1 + b1; y[y1 + 2] += s12 * sc2 + b2;
                            y[y2] += s20 * sc0 + b0; y[y2 + 1] += s21 * sc1 + b1; y[y2 + 2] += s22 * sc2 + b2;
                            y[y3] += s30 * sc0 + b0; y[y3 + 1] += s31 * sc1 + b1; y[y3 + 2] += s32 * sc2 + b2;
                        }
                        else
                        {
                            y[y0] = s00 * sc0 + b0; y[y0 + 1] = s01 * sc1 + b1; y[y0 + 2] = s02 * sc2 + b2;
                            y[y1] = s10 * sc0 + b0; y[y1 + 1] = s11 * sc1 + b1; y[y1 + 2] = s12 * sc2 + b2;
                            y[y2] = s20 * sc0 + b0; y[y2 + 1] = s21 * sc1 + b1; y[y2 + 2] = s22 * sc2 + b2;
                            y[y3] = s30 * sc0 + b0; y[y3 + 1] = s31 * sc1 + b1; y[y3 + 2] = s32 * sc2 + b2;
                        }
                    }

                    for (; m < nTokens; m++)
                    {
                        ReadOnlySpan<float> xm = x.Slice(m * xStride, inDim);
                        float s0 = DotInt8(xm, w0) * sc0 + b0;
                        float s1 = DotInt8(xm, w1) * sc1 + b1;
                        float s2 = DotInt8(xm, w2) * sc2 + b2;
                        int ym = m * yStride + o;
                        if (addToOutput)
                        {
                            y[ym] += s0; y[ym + 1] += s1; y[ym + 2] += s2;
                        }
                        else
                        {
                            y[ym] = s0; y[ym + 1] = s1; y[ym + 2] = s2;
                        }
                    }
                }
            }
        }

        for (; o < oEnd; o++)
        {
            ReadOnlySpan<sbyte> wo = qWeight.Slice(o * inDim, inDim);
            float sco = rowScales[o];
            float bo = hasBias ? bias[o] : 0f;
            for (int m = 0; m < nTokens; m++)
            {
                float val = DotInt8(x.Slice(m * xStride, inDim), wo) * sco + bo;
                int ym = m * yStride + o;
                if (addToOutput) y[ym] += val;
                else y[ym] = val;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LayerNorm(ReadOnlySpan<float> src, float[] weight, float[] bias, Span<float> dst)
    {
        int n = src.Length;
        int i = 0;
        int vecLen = Vector<float>.Count;
        float sum = 0f;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            Vector<float> acc = Vector<float>.Zero;
            for (; i <= limit; i += vecLen) acc += new Vector<float>(src.Slice(i, vecLen));
            sum = Vector.Sum(acc);
        }
        for (; i < n; i++) sum += src[i];
        float mean = sum / n;

        i = 0;
        float varSum = 0f;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            var vMean = new Vector<float>(mean);
            Vector<float> vVar = Vector<float>.Zero;
            for (; i <= limit; i += vecLen)
            {
                var diff = new Vector<float>(src.Slice(i, vecLen)) - vMean;
                vVar += diff * diff;
            }
            varSum = Vector.Sum(vVar);
        }
        for (; i < n; i++) { float d = src[i] - mean; varSum += d * d; }
        float invStd = 1f / MathF.Sqrt(varSum / n + 1e-5f);

        i = 0;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            var vMean = new Vector<float>(mean);
            var vInvStd = new Vector<float>(invStd);
            ReadOnlySpan<float> wSpan = weight;
            ReadOnlySpan<float> bSpan = bias;
            for (; i <= limit; i += vecLen)
            {
                var v = (new Vector<float>(src.Slice(i, vecLen)) - vMean) * vInvStd;
                (v * new Vector<float>(wSpan.Slice(i, vecLen)) + new Vector<float>(bSpan.Slice(i, vecLen))).CopyTo(dst.Slice(i, vecLen));
            }
        }
        for (; i < n; i++) dst[i] = (src[i] - mean) * invStd * weight[i] + bias[i];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void LayerNormNoAffine(ReadOnlySpan<float> src, Span<float> dst)
    {
        int n = src.Length;
        int i = 0;
        int vecLen = Vector<float>.Count;
        float sum = 0f;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            Vector<float> acc = Vector<float>.Zero;
            for (; i <= limit; i += vecLen) acc += new Vector<float>(src.Slice(i, vecLen));
            sum = Vector.Sum(acc);
        }
        for (; i < n; i++) sum += src[i];
        float mean = sum / n;

        i = 0;
        float varSum = 0f;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            var vMean = new Vector<float>(mean);
            Vector<float> vVar = Vector<float>.Zero;
            for (; i <= limit; i += vecLen)
            {
                var diff = new Vector<float>(src.Slice(i, vecLen)) - vMean;
                vVar += diff * diff;
            }
            varSum = Vector.Sum(vVar);
        }
        for (; i < n; i++) { float d = src[i] - mean; varSum += d * d; }
        float invStd = 1f / MathF.Sqrt(varSum / n + 1e-5f);

        i = 0;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            var vMean = new Vector<float>(mean);
            var vInvStd = new Vector<float>(invStd);
            for (; i <= limit; i += vecLen)
            {
                ((new Vector<float>(src.Slice(i, vecLen)) - vMean) * vInvStd).CopyTo(dst.Slice(i, vecLen));
            }
        }
        for (; i < n; i++) dst[i] = (src[i] - mean) * invStd;
    }

    // Fast SIMD exp(x) for x <= 0 via IEEE-754 range reduction x = n*ln2 + r (max abs error < 5e-7).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<float> FastExpNonPositive(Vector<float> x)
    {
        var clamped = Vector.Max(x, new Vector<float>(-87.0f));
        var n = Vector.Floor(clamped * new Vector<float>(1.4426950408889634f) + new Vector<float>(0.5f));
        var r = (clamped - n * new Vector<float>(0.693145751953125f)) - n * new Vector<float>(1.4286068203094172e-6f);
        var p = new Vector<float>(0.008333334f) * r + new Vector<float>(0.041666668f);
        p = p * r + new Vector<float>(0.16666667f);
        p = p * r + new Vector<float>(0.5f);
        p = p * r + Vector<float>.One;
        p = p * r + Vector<float>.One;
        var ni = Vector.ConvertToInt32(n);
        var pow2 = Vector.AsVectorSingle(Vector.ShiftLeft(ni + new Vector<int>(127), 23));
        return p * pow2;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void GeluTanhInPlace(Span<float> x)
    {
        const float Sqrt2OverPi = 0.7978845608028654f;
        int len = x.Length;
        int i = 0;
        int vecLen = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            int limit = len - vecLen;
            var vC = new Vector<float>(Sqrt2OverPi);
            var vK = new Vector<float>(0.044715f);
            var vNegTwo = new Vector<float>(-2.0f);
            var vZero = Vector<float>.Zero;
            var vOne = Vector<float>.One;
            for (; i <= limit; i += vecLen)
            {
                var v = new Vector<float>(x.Slice(i, vecLen));
                var z = vC * (v + vK * v * v * v);
                var e = FastExpNonPositive(vNegTwo * Vector.Abs(z));
                var num = Vector.ConditionalSelect(Vector.GreaterThanOrEqual(z, vZero), vOne, e);
                (v * num / (vOne + e)).CopyTo(x.Slice(i, vecLen));
            }
        }
        for (; i < len; i++)
        {
            float v = x[i];
            float inner = Sqrt2OverPi * (v + 0.044715f * v * v * v);
            x[i] = 0.5f * v * (1f + MathF.Tanh(inner));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SoftmaxInPlace(Span<float> scores)
    {
        int n = scores.Length;
        if (n == 0) return;

        int i = 0;
        int vecLen = Vector<float>.Count;
        float maxS = float.NegativeInfinity;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            var vMax = new Vector<float>(float.NegativeInfinity);
            for (; i <= limit; i += vecLen) vMax = Vector.Max(vMax, new Vector<float>(scores.Slice(i, vecLen)));
            for (int lane = 0; lane < vecLen; lane++)
            {
                if (vMax[lane] > maxS) maxS = vMax[lane];
            }
        }
        for (; i < n; i++)
        {
            if (scores[i] > maxS) maxS = scores[i];
        }

        i = 0;
        float sumExp = 0f;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            var vMax = new Vector<float>(maxS);
            var vSum = Vector<float>.Zero;
            for (; i <= limit; i += vecLen)
            {
                var ex = FastExpNonPositive(new Vector<float>(scores.Slice(i, vecLen)) - vMax);
                ex.CopyTo(scores.Slice(i, vecLen));
                vSum += ex;
            }
            sumExp = Vector.Sum(vSum);
        }
        for (; i < n; i++)
        {
            float ex = MathF.Exp(scores[i] - maxS);
            scores[i] = ex;
            sumExp += ex;
        }

        float invSum = 1f / sumExp;
        i = 0;
        if (Vector.IsHardwareAccelerated && n >= vecLen)
        {
            int limit = n - vecLen;
            var vInv = new Vector<float>(invSum);
            for (; i <= limit; i += vecLen)
            {
                (new Vector<float>(scores.Slice(i, vecLen)) * vInv).CopyTo(scores.Slice(i, vecLen));
            }
        }
        for (; i < n; i++) scores[i] *= invSum;
    }

    public static void GeluInPlace(Span<float> x)
    {
        const float InvSqrt2 = 0.70710678118654752440f;
        for (int i = 0; i < x.Length; i++)
        {
            float v = x[i];
            x[i] = 0.5f * v * (1f + ErfApprox(v * InvSqrt2));
        }
    }

    // Abramowitz & Stegun 7.1.26 erf approximation (max error < 1.5e-7, matches PyTorch exact GELU).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ErfApprox(float x)
    {
        float sign = x < 0f ? -1f : 1f;
        float ax = MathF.Abs(x);
        float t = 1f / (1f + 0.3275911f * ax);
        float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
        return sign * (1f - poly * MathF.Exp(-ax * ax));
    }
}
