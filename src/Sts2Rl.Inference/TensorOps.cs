using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Sts2Rl.Inference;

internal static class TensorOps
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-Math.Clamp(x, -40f, 40f)));

    [MethodImpl(MethodImplOptions.AggressiveInlining | MethodImplOptions.AggressiveOptimization)]
    public static float Dot(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        int len = a.Length, i = 0;
        float sum = 0f;
        int vecLen = Vector<float>.Count;
        if (Vector.IsHardwareAccelerated && len >= vecLen)
        {
            Vector<float> acc = Vector<float>.Zero;
            int limit = len - vecLen;
            for (; i <= limit; i += vecLen)
                acc += new Vector<float>(a.Slice(i, vecLen)) * new Vector<float>(b.Slice(i, vecLen));
            sum = Vector.Sum(acc);
        }
        for (; i < len; i++) sum += a[i] * b[i];
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Axpy(Span<float> dst, ReadOnlySpan<float> src, float scale)
    {
        int len = dst.Length, i = 0;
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
        int vecLen = Vector<float>.Count;
        int o = 0;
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
        for (; o < outDim; o++) dst[o] = Dot(x, wSpan.Slice(o * inDim, inDim)) + bias[o];
    }

    public static void LinearNoBiasInto(
        ReadOnlySpan<float> x, float[] weight, Span<float> dst, int inDim, int outDim)
    {
        ReadOnlySpan<float> wSpan = weight;
        for (int o = 0; o < outDim; o++) dst[o] = Dot(x, wSpan.Slice(o * inDim, inDim));
    }

    public static void LayerNorm(ReadOnlySpan<float> src, float[] weight, float[] bias, Span<float> dst)
    {
        int n = src.Length;
        float mean = 0f;
        for (int i = 0; i < n; i++) mean += src[i];
        mean /= n;

        float varSum = 0f;
        for (int i = 0; i < n; i++) { float d = src[i] - mean; varSum += d * d; }
        float invStd = 1f / MathF.Sqrt(varSum / n + 1e-5f);
        for (int i = 0; i < n; i++) dst[i] = (src[i] - mean) * invStd * weight[i] + bias[i];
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
