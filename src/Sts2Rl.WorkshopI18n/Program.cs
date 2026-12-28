using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Steamworks;

namespace Sts2Rl.WorkshopI18n;

internal sealed class LocaleMetadata
{
    [JsonPropertyName("title")]
    public string Title { get; set; } = "";

    [JsonPropertyName("descriptionFile")]
    public string DescriptionFile { get; set; } = "";

    [JsonPropertyName("changeNote")]
    public string? ChangeNote { get; set; }
}

internal static class Program
{
    private const uint DefaultAppId = 2868840; // Slay the Spire 2
    private const int SteamMaxTitleBytes = 128;
    private const int SteamMaxDescriptionBytes = 8000;
    private static readonly TimeSpan SubmitTimeout = TimeSpan.FromSeconds(60);

    private static readonly HashSet<string> ValidSteamLanguages = new(StringComparer.Ordinal)
    {
        "arabic", "bulgarian", "schinese", "tchinese", "czech", "danish", "dutch",
        "english", "finnish", "french", "german", "greek", "hungarian", "indonesian",
        "italian", "japanese", "koreana", "norwegian", "polish", "portuguese",
        "brazilian", "romanian", "russian", "spanish", "latam", "swedish", "thai",
        "turkish", "ukrainian", "vietnamese"
    };

    private static int Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;

        string? i18nDir = null;
        string? modIdFile = null;
        ulong? itemIdArg = null;
        uint appId = DefaultAppId;
        string? languagesArg = null;
        string? changeNoteOverride = null;
        bool noChangeNote = false;
        string? version = null;
        bool dryRun = false;

        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--i18n-dir":
                    i18nDir = RequireNext(args, ref i, "--i18n-dir");
                    break;
                case "--mod-id-file":
                    modIdFile = RequireNext(args, ref i, "--mod-id-file");
                    break;
                case "--item-id":
                    itemIdArg = ulong.Parse(RequireNext(args, ref i, "--item-id"));
                    break;
                case "--app-id":
                    appId = uint.Parse(RequireNext(args, ref i, "--app-id"));
                    break;
                case "--languages":
                    languagesArg = RequireNext(args, ref i, "--languages");
                    break;
                case "--change-note":
                    changeNoteOverride = RequireNext(args, ref i, "--change-note");
                    break;
                case "--no-change-note":
                    noChangeNote = true;
                    break;
                case "--version":
                    version = RequireNext(args, ref i, "--version");
                    break;
                case "--dry-run":
                    dryRun = true;
                    break;
                case "-h":
                case "--help":
                    PrintUsage();
                    return 0;
                default:
                    Console.Error.WriteLine($"Unknown argument: {args[i]}");
                    PrintUsage();
                    return 2;
            }
        }

        string repoRoot = FindRepoRoot();
        i18nDir ??= Path.Combine(repoRoot, "src", "Sts2Rl.PlayerMod", "workshop", "i18n");
        modIdFile ??= Path.Combine(repoRoot, "dist", "Sts2AiAutoPlay_Workshop", "mod_id.txt");

        string metadataPath = Path.Combine(i18nDir, "metadata.json");
        if (!File.Exists(metadataPath))
        {
            Console.Error.WriteLine($"metadata.json not found: {metadataPath}");
            return 1;
        }

        var metadata = JsonSerializer.Deserialize<Dictionary<string, LocaleMetadata>>(
            File.ReadAllText(metadataPath, Encoding.UTF8));
        if (metadata == null || metadata.Count == 0)
        {
            Console.Error.WriteLine($"No locale entries found in {metadataPath}");
            return 1;
        }

        List<string> selectedLanguages;
        if (!string.IsNullOrWhiteSpace(languagesArg))
        {
            selectedLanguages = languagesArg
                .Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Distinct(StringComparer.Ordinal)
                .ToList();
        }
        else
        {
            // Submit English first so Steam's default fallback language is always up to date.
            selectedLanguages = metadata.Keys
                .OrderBy(k => k == "english" ? 0 : 1)
                .ThenBy(k => k, StringComparer.Ordinal)
                .ToList();
        }

        var prepared = new List<(string Lang, string Title, string Description, string ChangeNote)>();
        bool hasErrors = false;
        foreach (string lang in selectedLanguages)
        {
            if (!ValidSteamLanguages.Contains(lang))
            {
                Console.Error.WriteLine($"[ERROR] Invalid Steam API language code: '{lang}'");
                hasErrors = true;
                continue;
            }
            if (!metadata.TryGetValue(lang, out LocaleMetadata? entry) || entry == null)
            {
                Console.Error.WriteLine($"[ERROR] Language '{lang}' not found in metadata.json");
                hasErrors = true;
                continue;
            }
            string descPath = Path.Combine(i18nDir, entry.DescriptionFile);
            if (!File.Exists(descPath))
            {
                Console.Error.WriteLine($"[ERROR] Missing description file for '{lang}': {descPath}");
                hasErrors = true;
                continue;
            }
            string title = entry.Title.Trim();
            string desc = File.ReadAllText(descPath, Encoding.UTF8).Replace("\r\n", "\n").TrimEnd();
            int titleBytes = Encoding.UTF8.GetByteCount(title);
            int descBytes = Encoding.UTF8.GetByteCount(desc);
            if (string.IsNullOrEmpty(title) || titleBytes > SteamMaxTitleBytes)
            {
                Console.Error.WriteLine($"[ERROR] '{lang}' title byte length {titleBytes} out of range (1..{SteamMaxTitleBytes})");
                hasErrors = true;
                continue;
            }
            if (string.IsNullOrEmpty(desc) || descBytes > SteamMaxDescriptionBytes)
            {
                Console.Error.WriteLine($"[ERROR] '{lang}' description byte length {descBytes} out of range (1..{SteamMaxDescriptionBytes})");
                hasErrors = true;
                continue;
            }
            string changeNote = "";
            if (!noChangeNote)
            {
                changeNote = !string.IsNullOrWhiteSpace(changeNoteOverride)
                    ? changeNoteOverride
                    : (entry.ChangeNote ?? "");
                if (version != null && changeNote.Split('\n')[0].Trim() != $"v{version}")
                {
                    changeNote = $"v{version}\n{changeNote}".TrimEnd();
                }
            }
            prepared.Add((lang, title, desc, changeNote));
            Console.WriteLine($"[OK] {lang,-10} title={titleBytes,3}B  desc={descBytes,4}B  \"{title}\"");
        }

        if (hasErrors)
        {
            return 1;
        }

        ulong itemId;
        if (itemIdArg.HasValue)
        {
            itemId = itemIdArg.Value;
        }
        else if (File.Exists(modIdFile))
        {
            string rawId = File.ReadAllText(modIdFile, Encoding.UTF8).Trim();
            if (!ulong.TryParse(rawId, out itemId) || itemId == 0)
            {
                Console.Error.WriteLine($"[ERROR] Invalid Workshop item ID in {modIdFile}: '{rawId}'");
                return 1;
            }
        }
        else if (dryRun)
        {
            itemId = 0;
        }
        else
        {
            Console.Error.WriteLine($"[ERROR] Workshop mod_id.txt not found ({modIdFile}). Pass --item-id <id>.");
            return 1;
        }

        if (dryRun)
        {
            Console.WriteLine($"Dry run passed for {prepared.Count} language(s) (appId={appId}, itemId={itemId}).");
            return 0;
        }

        // Write steam_appid.txt only inside our own tool output directory (never the game folder).
        string appIdPath = Path.Combine(AppContext.BaseDirectory, "steam_appid.txt");
        File.WriteAllText(appIdPath, appId.ToString(), Encoding.ASCII);

        if (!SteamAPI.Init())
        {
            Console.Error.WriteLine("[ERROR] SteamAPI.Init() failed. Make sure Steam client is running and logged in.");
            return 1;
        }

        try
        {
            var app = new AppId_t(appId);
            var publishedFileId = new PublishedFileId_t(itemId);
            int failures = 0;

            foreach (var (lang, title, desc, changeNote) in prepared)
            {
                Console.Write($"Uploading '{lang}' ({itemId})... ");
                bool ok = SubmitSingleLanguage(app, publishedFileId, lang, title, desc, changeNote, out string status);
                Console.WriteLine(status);
                if (!ok)
                {
                    failures++;
                }
            }

            return failures == 0 ? 0 : 1;
        }
        finally
        {
            SteamAPI.Shutdown();
        }
    }

    private static bool SubmitSingleLanguage(
        AppId_t appId,
        PublishedFileId_t itemId,
        string lang,
        string title,
        string desc,
        string changeNote,
        out string status)
    {
        UGCUpdateHandle_t handle = SteamUGC.StartItemUpdate(appId, itemId);
        if (handle == UGCUpdateHandle_t.Invalid)
        {
            status = "FAILED (StartItemUpdate returned Invalid)";
            return false;
        }

        if (!SteamUGC.SetItemUpdateLanguage(handle, lang))
        {
            status = "FAILED (SetItemUpdateLanguage returned false)";
            return false;
        }
        if (!SteamUGC.SetItemTitle(handle, title))
        {
            status = "FAILED (SetItemTitle returned false)";
            return false;
        }
        if (!SteamUGC.SetItemDescription(handle, desc))
        {
            status = "FAILED (SetItemDescription returned false)";
            return false;
        }

        SteamAPICall_t apiCall = SteamUGC.SubmitItemUpdate(handle, changeNote);
        if (apiCall == SteamAPICall_t.Invalid)
        {
            status = "FAILED (SubmitItemUpdate returned Invalid)";
            return false;
        }

        bool done = false;
        SubmitItemUpdateResult_t result = default;
        bool ioFailure = false;
        using var callResult = CallResult<SubmitItemUpdateResult_t>.Create((res, failed) =>
        {
            result = res;
            ioFailure = failed;
            done = true;
        });
        callResult.Set(apiCall);

        var sw = Stopwatch.StartNew();
        while (!done && sw.Elapsed < SubmitTimeout)
        {
            SteamAPI.RunCallbacks();
            Thread.Sleep(50);
        }

        if (!done)
        {
            status = $"TIMEOUT after {SubmitTimeout.TotalSeconds:0}s";
            return false;
        }
        if (ioFailure)
        {
            status = "FAILED (Steam I/O failure)";
            return false;
        }
        if (result.m_eResult != EResult.k_EResultOK)
        {
            status = $"FAILED ({result.m_eResult})";
            return false;
        }

        status = result.m_bUserNeedsToAcceptWorkshopLegalAgreement
            ? "OK (WARN: user must accept Steam Workshop Legal Agreement)"
            : $"OK ({sw.Elapsed.TotalSeconds:0.1}s)";
        return true;
    }

    private static string RequireNext(string[] args, ref int i, string flag)
    {
        if (i + 1 >= args.Length)
        {
            throw new ArgumentException($"Missing value for {flag}");
        }
        i++;
        return args[i];
    }

    private static string FindRepoRoot()
    {
        string dir = Directory.GetCurrentDirectory();
        while (!string.IsNullOrEmpty(dir))
        {
            if (File.Exists(Path.Combine(dir, "global.json")) && Directory.Exists(Path.Combine(dir, "src")))
            {
                return dir;
            }
            string? parent = Directory.GetParent(dir)?.FullName;
            if (parent == dir) break;
            dir = parent ?? "";
        }
        return Directory.GetCurrentDirectory();
    }

    private static void PrintUsage()
    {
        Console.WriteLine(
            "Usage: Sts2Rl.WorkshopI18n [options]\n" +
            "  --i18n-dir <path>        Directory containing metadata.json & description.<lang>.txt\n" +
            "  --mod-id-file <path>     Path to Workshop mod_id.txt (default: dist\\Sts2AiAutoPlay_Workshop\\mod_id.txt)\n" +
            "  --item-id <id>           Explicit Steam Workshop PublishedFileId\n" +
            "  --app-id <id>            Steam AppID (default: 2868840)\n" +
            "  --languages <l1,l2,...>  Comma-separated Steam API language codes to sync\n" +
            "  --change-note <text>     Override changeNote for submitted updates\n" +
            "  --no-change-note         Submit an empty changeNote (ignores metadata.json and --version)\n" +
            "  --version <x.y.z>        Mod version, added as the first line of each changeNote\n" +
            "  --dry-run                Validate metadata & UTF-8 byte limits without calling Steam");
    }
}
