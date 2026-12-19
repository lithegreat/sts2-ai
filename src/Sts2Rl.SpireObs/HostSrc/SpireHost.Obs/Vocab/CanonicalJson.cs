using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace SpireHost.Obs.Vocab;

/// <summary>
/// A tiny JSON object model with a writer that reproduces Python's
/// <c>json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")</c> byte for byte
/// (schema-errata-v1 E-11: this is the definition of "canonical JSON"; the hash is SHA-256 of these bytes, first 4
/// bytes read as little-endian int32 = py/spire/vocab.canonical_hash).
///
/// Values: <see cref="JObj"/> (keys sorted by code point, i.e. ordinal), <see cref="List{T}"/> of object?,
/// string, long/int, double (finite, written in Python repr form), bool, null.
/// </summary>
public sealed class JObj : SortedDictionary<string, object?>
{
    public JObj() : base(StringComparer.Ordinal)
    {
    }
}

public static class CanonicalJson
{
    public static byte[] Serialize(object? value)
    {
        StringBuilder sb = new StringBuilder(1 << 16);
        Write(sb, value, indent: -1, depth: 0);
        return new UTF8Encoding(false).GetBytes(sb.ToString());
    }

    /// <summary>Human-readable form (sorted keys, 1-space indent); parses to the same object, so it hashes the same.</summary>
    public static string Pretty(object? value)
    {
        StringBuilder sb = new StringBuilder(1 << 16);
        Write(sb, value, indent: 1, depth: 0);
        sb.Append('\n');
        return sb.ToString();
    }

    public static int Hash(object? value)
    {
        byte[] digest = ComputeSha256(Serialize(value));
        return BitConverter.ToInt32(digest, 0); // little-endian on every supported platform
    }

    // Pure managed SHA-256 (FIPS 180-4) so Sts2Rl.SpireObs stays free of System.Security.Cryptography TypeRefs.
    private static readonly uint[] Sha256K =
    {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    private static byte[] ComputeSha256(byte[] data)
    {
        uint h0 = 0x6a09e667u, h1 = 0xbb67ae85u, h2 = 0x3c6ef372u, h3 = 0xa54ff53au;
        uint h4 = 0x510e527fu, h5 = 0x9b05688cu, h6 = 0x1f83d9abu, h7 = 0x5be0cd19u;
        ulong bitLen = (ulong)data.Length * 8UL;
        int paddedLen = ((data.Length + 9 + 63) / 64) * 64;
        byte[] msg = new byte[paddedLen];
        Buffer.BlockCopy(data, 0, msg, 0, data.Length);
        msg[data.Length] = 0x80;
        for (int i = 0; i < 8; i++) msg[paddedLen - 1 - i] = (byte)(bitLen >> (8 * i));

        uint[] w = new uint[64];
        for (int off = 0; off < paddedLen; off += 64)
        {
            for (int i = 0; i < 16; i++)
            {
                int p = off + i * 4;
                w[i] = ((uint)msg[p] << 24) | ((uint)msg[p + 1] << 16) | ((uint)msg[p + 2] << 8) | msg[p + 3];
            }
            for (int i = 16; i < 64; i++)
            {
                uint s0 = Ror(w[i - 15], 7) ^ Ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
                uint s1 = Ror(w[i - 2], 17) ^ Ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16] + s0 + w[i - 7] + s1;
            }
            uint a = h0, b = h1, c = h2, d = h3, e = h4, f = h5, g = h6, h = h7;
            for (int i = 0; i < 64; i++)
            {
                uint s1 = Ror(e, 6) ^ Ror(e, 11) ^ Ror(e, 25);
                uint ch = (e & f) ^ ((~e) & g);
                uint temp1 = h + s1 + ch + Sha256K[i] + w[i];
                uint s0 = Ror(a, 2) ^ Ror(a, 13) ^ Ror(a, 22);
                uint maj = (a & b) ^ (a & c) ^ (b & c);
                uint temp2 = s0 + maj;
                h = g; g = f; f = e; e = d + temp1;
                d = c; c = b; b = a; a = temp1 + temp2;
            }
            h0 += a; h1 += b; h2 += c; h3 += d; h4 += e; h5 += f; h6 += g; h7 += h;
        }

        byte[] res = new byte[32];
        uint[] hs = { h0, h1, h2, h3, h4, h5, h6, h7 };
        for (int i = 0; i < 8; i++)
        {
            res[i * 4 + 0] = (byte)(hs[i] >> 24);
            res[i * 4 + 1] = (byte)(hs[i] >> 16);
            res[i * 4 + 2] = (byte)(hs[i] >> 8);
            res[i * 4 + 3] = (byte)hs[i];
        }
        return res;
    }

    private static uint Ror(uint v, int n) => (v >> n) | (v << (32 - n));

    private static void Newline(StringBuilder sb, int indent, int depth)
    {
        if (indent < 0)
        {
            return;
        }
        sb.Append('\n');
        sb.Append(' ', indent * depth);
    }

    private static void Write(StringBuilder sb, object? v, int indent, int depth)
    {
        switch (v)
        {
            case null:
                sb.Append("null");
                return;
            case bool b:
                sb.Append(b ? "true" : "false");
                return;
            case string s:
                WriteString(sb, s);
                return;
            case int i:
                sb.Append(i.ToString(CultureInfo.InvariantCulture));
                return;
            case long l:
                sb.Append(l.ToString(CultureInfo.InvariantCulture));
                return;
            case double d:
                sb.Append(FormatDouble(d));
                return;
            case JObj o:
            {
                if (o.Count == 0)
                {
                    sb.Append("{}");
                    return;
                }
                sb.Append('{');
                bool first = true;
                foreach (KeyValuePair<string, object?> kv in o)
                {
                    if (!first)
                    {
                        sb.Append(',');
                    }
                    first = false;
                    Newline(sb, indent, depth + 1);
                    WriteString(sb, kv.Key);
                    sb.Append(indent < 0 ? ":" : ": ");
                    Write(sb, kv.Value, indent, depth + 1);
                }
                Newline(sb, indent, depth);
                sb.Append('}');
                return;
            }
            case List<object?> list:
            {
                if (list.Count == 0)
                {
                    sb.Append("[]");
                    return;
                }
                sb.Append('[');
                for (int k = 0; k < list.Count; k++)
                {
                    if (k > 0)
                    {
                        sb.Append(',');
                    }
                    Newline(sb, indent, depth + 1);
                    Write(sb, list[k], indent, depth + 1);
                }
                Newline(sb, indent, depth);
                sb.Append(']');
                return;
            }
            default:
                throw new ArgumentException("CanonicalJson: unsupported value type " + v.GetType());
        }
    }

    /// <summary>Python repr of a finite float (shortest round trip, with ".0" for integral values; no exponent form here).</summary>
    public static string FormatDouble(double d)
    {
        if (double.IsNaN(d) || double.IsInfinity(d))
        {
            throw new ArgumentException("non-finite double in canonical JSON");
        }
        string s = d.ToString("R", CultureInfo.InvariantCulture);
        if (s.Contains('E') || s.Contains('e'))
        {
            throw new ArgumentException("double needs exponent form in canonical JSON: " + s);
        }
        if (!s.Contains('.'))
        {
            s += ".0";
        }
        return s;
    }

    private static void WriteString(StringBuilder sb, string s)
    {
        sb.Append('"');
        foreach (char c in s)
        {
            switch (c)
            {
                case '"':
                    sb.Append("\\\"");
                    break;
                case '\\':
                    sb.Append("\\\\");
                    break;
                case '\n':
                    sb.Append("\\n");
                    break;
                case '\r':
                    sb.Append("\\r");
                    break;
                case '\t':
                    sb.Append("\\t");
                    break;
                case '\b':
                    sb.Append("\\b");
                    break;
                case '\f':
                    sb.Append("\\f");
                    break;
                default:
                    if (c < 0x20)
                    {
                        sb.Append("\\u").Append(((int)c).ToString("x4", CultureInfo.InvariantCulture));
                    }
                    else
                    {
                        sb.Append(c);
                    }
                    break;
            }
        }
        sb.Append('"');
    }

    // ---------------------------------------------------------------------------------------------- parsing

    public static object? Parse(string text)
    {
        using JsonDocument doc = JsonDocument.Parse(text, new JsonDocumentOptions { MaxDepth = 256 });
        return Convert(doc.RootElement);
    }

    private static object? Convert(JsonElement e)
    {
        switch (e.ValueKind)
        {
            case JsonValueKind.Object:
            {
                JObj o = new JObj();
                foreach (JsonProperty p in e.EnumerateObject())
                {
                    o[p.Name] = Convert(p.Value);
                }
                return o;
            }
            case JsonValueKind.Array:
            {
                List<object?> l = new List<object?>();
                foreach (JsonElement x in e.EnumerateArray())
                {
                    l.Add(Convert(x));
                }
                return l;
            }
            case JsonValueKind.String:
                return e.GetString();
            case JsonValueKind.Number:
                if (e.TryGetInt64(out long l64))
                {
                    return l64;
                }
                return e.GetDouble();
            case JsonValueKind.True:
                return true;
            case JsonValueKind.False:
                return false;
            default:
                return null;
        }
    }
}
