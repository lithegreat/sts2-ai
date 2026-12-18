using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Sts2Rl.VocabExporter;

internal static class Program
{
    private static readonly HashSet<string> ExcludedModelCategories = new(StringComparer.Ordinal)
    {
        "ACHIEVEMENT",
        "BADGE",
        "CARD_POOL",
        "POTION_POOL",
        "RELIC_POOL"
    };

    private static readonly string[] CardSelectContexts =
    [
        "CARD_SELECT_CONTEXT.FROM_DECK",
        "CARD_SELECT_CONTEXT.FROM_DISCARD",
        "CARD_SELECT_CONTEXT.FROM_DRAW",
        "CARD_SELECT_CONTEXT.FROM_EXHAUST",
        "CARD_SELECT_CONTEXT.FROM_HAND",
        "CARD_SELECT_CONTEXT.GENERIC",
        "CARD_SELECT_CONTEXT.TO_ABSORB",
        "CARD_SELECT_CONTEXT.TO_DISCARD",
        "CARD_SELECT_CONTEXT.TO_ENCHANT",
        "CARD_SELECT_CONTEXT.TO_EXHAUST",
        "CARD_SELECT_CONTEXT.TO_REMOVE",
        "CARD_SELECT_CONTEXT.TO_TRANSFORM",
        "CARD_SELECT_CONTEXT.TO_UPGRADE"
    ];

    private static readonly string[] ScreenContexts =
    [
        "SCREEN_CONTEXT.COMBAT",
        "SCREEN_CONTEXT.MAP",
        "SCREEN_CONTEXT.REST_SITE",
        "SCREEN_CONTEXT.REWARD",
        "SCREEN_CONTEXT.SHOP",
        "SCREEN_CONTEXT.TREASURE"
    ];

    private static int Main(string[] args)
    {
        string workspace = ResolveWorkspace();
        string gameDataDir = args.Length > 0
            ? Path.GetFullPath(args[0])
            : Path.Combine(workspace, "runtime", "game", "data_sts2_windows_x86_64");
        string outputPath = args.Length > 1
            ? Path.GetFullPath(args[1])
            : Path.Combine(workspace, "schemas", "vocab_v1.json");

        string sts2DllPath = Path.Combine(gameDataDir, "sts2.dll");
        if (!File.Exists(sts2DllPath))
        {
            Console.Error.WriteLine($"sts2.dll not found at: {sts2DllPath}");
            return 1;
        }

        string sha256 = ComputeSha256(sts2DllPath);

        var alc = new GameDataLoadContext(gameDataDir);
        Assembly sts2Asm = alc.LoadFromAssemblyPath(sts2DllPath);

        Type subtypesType = sts2Asm.GetType("MegaCrit.Sts2.Core.Models.AbstractModelSubtypes", throwOnError: true)!;
        Type modelDbType = sts2Asm.GetType("MegaCrit.Sts2.Core.Models.ModelDb", throwOnError: true)!;
        Type stringHelperType = sts2Asm.GetType("MegaCrit.Sts2.Core.Helpers.StringHelper", throwOnError: true)!;
        Type restOptionBase = sts2Asm.GetType("MegaCrit.Sts2.Core.Entities.RestSite.RestSiteOption", throwOnError: true)!;

        PropertyInfo allProp = subtypesType.GetProperty("All", BindingFlags.Public | BindingFlags.Static)!;
        MethodInfo getIdMethod = modelDbType.GetMethod("GetId", BindingFlags.Public | BindingFlags.Static, [typeof(Type)])!;
        MethodInfo slugifyMethod = stringHelperType.GetMethod("Slugify", BindingFlags.Public | BindingFlags.Static, [typeof(string)])!;

        var allModelTypes = (IEnumerable<Type>)allProp.GetValue(null)!;
        var allCategoryCounts = new SortedDictionary<string, int>(StringComparer.Ordinal);
        var keys = new HashSet<string>(StringComparer.Ordinal);
        int skippedMocks = 0;
        int skippedCategories = 0;

        foreach (Type modelType in allModelTypes)
        {
            if (modelType.IsAbstract)
            {
                continue;
            }

            string ns = modelType.Namespace ?? string.Empty;
            if (ns.Contains(".Mocks", StringComparison.Ordinal) ||
                ns.EndsWith(".Mock", StringComparison.Ordinal) ||
                modelType.Name.StartsWith("Mock", StringComparison.Ordinal))
            {
                skippedMocks++;
                continue;
            }

            object modelId = getIdMethod.Invoke(null, [modelType])!;
            string category = (string)modelId.GetType().GetProperty("Category")!.GetValue(modelId)!;
            string entry = (string)modelId.GetType().GetProperty("Entry")!.GetValue(modelId)!;

            allCategoryCounts.TryGetValue(category, out int count);
            allCategoryCounts[category] = count + 1;

            if (ExcludedModelCategories.Contains(category))
            {
                skippedCategories++;
                continue;
            }

            keys.Add($"{category}.{entry}");
        }

        // Rest site options (not subclasses of AbstractModel).
        foreach (Type t in sts2Asm.GetTypes())
        {
            if (!t.IsAbstract && restOptionBase.IsAssignableFrom(t))
            {
                string slug = (string)slugifyMethod.Invoke(null, [t.Name])!;
                keys.Add($"REST_SITE_OPTION.{slug}");
            }
        }

        foreach (string ctx in CardSelectContexts)
        {
            keys.Add(ctx);
        }

        foreach (string ctx in ScreenContexts)
        {
            keys.Add(ctx);
        }

        var sortedKeys = keys.OrderBy(k => k, StringComparer.Ordinal).ToList();
        var entries = new List<string>(sortedKeys.Count + 2)
        {
            "NONE",
            "UNKNOWN"
        };
        entries.AddRange(sortedKeys);

        if (entries.Count > ushort.MaxValue)
        {
            throw new InvalidOperationException($"Vocab size {entries.Count} exceeds u16 limit.");
        }

        var includedCategoryCounts = new SortedDictionary<string, int>(StringComparer.Ordinal);
        foreach (string k in sortedKeys)
        {
            int dot = k.IndexOf('.');
            string cat = dot > 0 ? k[..dot] : k;
            includedCategoryCounts.TryGetValue(cat, out int c);
            includedCategoryCounts[cat] = c + 1;
        }

        var payload = new
        {
            name = "sts2rl.vocab",
            vocab_version = 1,
            sort_order = "StringComparison.Ordinal",
            source_assembly_sha256 = sha256,
            none_id = 0,
            unknown_id = 1,
            vocab_size = entries.Count,
            category_counts = includedCategoryCounts,
            entries
        };

        Directory.CreateDirectory(Path.GetDirectoryName(outputPath)!);
        var jsonOptions = new JsonSerializerOptions { WriteIndented = true };
        string json = JsonSerializer.Serialize(payload, jsonOptions).Replace("\r\n", "\n") + "\n";
        File.WriteAllText(outputPath, json, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

        Console.WriteLine($"Exported vocab_v1 to {outputPath}");
        Console.WriteLine($"sts2.dll SHA-256: {sha256}");
        Console.WriteLine($"Total vocab_size: {entries.Count} (skippedMocks={skippedMocks}, skippedCategories={skippedCategories})");
        Console.WriteLine("Discovered model categories:");
        foreach (var kv in allCategoryCounts)
        {
            string status = ExcludedModelCategories.Contains(kv.Key) ? "excluded" : "included";
            Console.WriteLine($"  {kv.Key,-20} {kv.Value,4}  ({status})");
        }

        Console.WriteLine("Included vocab category counts:");
        foreach (var kv in includedCategoryCounts)
        {
            Console.WriteLine($"  {kv.Key,-20} {kv.Value,4}");
        }

        return 0;
    }

    private static string ResolveWorkspace()
    {
        string dir = Directory.GetCurrentDirectory();
        while (!string.IsNullOrEmpty(dir))
        {
            if (File.Exists(Path.Combine(dir, "global.json")) && Directory.Exists(Path.Combine(dir, "schemas")))
            {
                return dir;
            }
            dir = Path.GetDirectoryName(dir) ?? string.Empty;
        }
        return Directory.GetCurrentDirectory();
    }

    private static string ComputeSha256(string path)
    {
        using FileStream fs = File.OpenRead(path);
        byte[] hash = SHA256.HashData(fs);
        return Convert.ToHexString(hash);
    }

    private sealed class GameDataLoadContext : AssemblyLoadContext
    {
        private readonly string _gameDataDir;

        public GameDataLoadContext(string gameDataDir) : base(isCollectible: false)
        {
            _gameDataDir = gameDataDir;
        }

        protected override Assembly? Load(AssemblyName assemblyName)
        {
            if (string.IsNullOrEmpty(assemblyName.Name))
            {
                return null;
            }
            string candidate = Path.Combine(_gameDataDir, assemblyName.Name + ".dll");
            return File.Exists(candidate) ? LoadFromAssemblyPath(candidate) : null;
        }
    }
}
