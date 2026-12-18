using System.Text;
using System.Text.Json;

namespace Sts2Rl.Contracts.Vocab;

public sealed class VocabTable
{
    public const ushort NoneId = 0;
    public const ushort UnknownId = 1;

    private readonly string[] _entries;
    private readonly Dictionary<string, ushort> _keyToId;

    private VocabTable(int version, string sourceSha256, string[] entries)
    {
        VocabVersion = version;
        SourceAssemblySha256 = sourceSha256;
        _entries = entries;
        _keyToId = new Dictionary<string, ushort>(entries.Length, StringComparer.Ordinal);
        for (var i = 0; i < entries.Length; i++)
        {
            if (!_keyToId.TryAdd(entries[i], (ushort)i))
            {
                throw new InvalidOperationException($"Duplicate vocab entry: {entries[i]}");
            }
        }
    }

    public int VocabVersion { get; }
    public string SourceAssemblySha256 { get; }
    public int VocabSize => _entries.Length;
    public IReadOnlyList<string> Entries => _entries;

    public ushort GetId(string? key)
    {
        if (string.IsNullOrWhiteSpace(key))
        {
            return NoneId;
        }

        return _keyToId.TryGetValue(key, out var id) ? id : UnknownId;
    }

    public ushort GetModelId(string category, string entry)
    {
        if (string.IsNullOrWhiteSpace(category) || string.IsNullOrWhiteSpace(entry))
        {
            return NoneId;
        }

        return GetId($"{category}.{entry}");
    }

    public string GetKey(ushort id)
    {
        return id < _entries.Length ? _entries[id] : _entries[UnknownId];
    }

    public bool ContainsKey(string key) => _keyToId.ContainsKey(key);

    public static VocabTable LoadFromFile(string path)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        var json = File.ReadAllText(path, Encoding.UTF8);
        return LoadFromJson(json);
    }

    public static VocabTable LoadFromJson(string json)
    {
        using var document = JsonDocument.Parse(json);
        var root = document.RootElement;
        var version = root.GetProperty("vocab_version").GetInt32();
        var sha = root.TryGetProperty("source_assembly_sha256", out var shaProp)
            ? shaProp.GetString() ?? string.Empty
            : string.Empty;

        var entriesElement = root.GetProperty("entries");
        var entries = new string[entriesElement.GetArrayLength()];
        var index = 0;
        foreach (var item in entriesElement.EnumerateArray())
        {
            entries[index++] = item.GetString()
                ?? throw new InvalidOperationException("Vocab entry cannot be null.");
        }

        if (entries.Length < 2 || entries[NoneId] != "NONE" || entries[UnknownId] != "UNKNOWN")
        {
            throw new InvalidOperationException("Vocab must reserve index 0=NONE and 1=UNKNOWN.");
        }

        if (entries.Length > ushort.MaxValue)
        {
            throw new InvalidOperationException("Vocab size exceeds u16 range.");
        }

        // Verify strict Ordinal sorting for entries[2..].
        for (var i = 3; i < entries.Length; i++)
        {
            if (string.Compare(entries[i - 1], entries[i], StringComparison.Ordinal) >= 0)
            {
                throw new InvalidOperationException(
                    $"Vocab entries are not strictly Ordinal-sorted at index {i}: '{entries[i - 1]}' >= '{entries[i]}'");
            }
        }

        return new VocabTable(version, sha, entries);
    }
}
