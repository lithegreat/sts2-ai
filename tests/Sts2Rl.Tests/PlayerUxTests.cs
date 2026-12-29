using System.Reflection;
using System.Text.Json;
using System.Text.RegularExpressions;
using Sts2Rl.Inference;
using Sts2Rl.Inference.SpireNet;

namespace Sts2Rl.Tests;

internal static partial class Program
{
    private static void SpireNetCycleGuardTest()
    {
        // SpireNetCycleGuard regression: polled Reward -> Open CardReward -> CardReward -> Skip -> Reward.
        var spireGuard = new SpireNetCycleGuard();
        var room = new SpireNetRoomKey(1, 0, 6, 3, 2, 1);
        const ulong hReward = 0x1111_2222UL;
        const ulong hCardReward = 0x3333_4444UL;
        // Repeated polls before dispatch must NOT trigger a false cycle ban.
        Assert(spireGuard.Observe(hReward, room, false, 4, 2).Length == 0, "Initial Reward poll must have no bans.");
        Assert(spireGuard.Observe(hReward, room, false, 4, 2).Length == 0, "Repeated Reward poll must not false-ban.");
        spireGuard.RecordDispatched(hReward, 0, false, 4); // action 0 = open CardReward
        // Untransitioned poll on same frame before screen opens must NOT trigger a false ban.
        Assert(spireGuard.Observe(hReward, room, false, 4, 2).Length == 0, "Untransitioned poll must not false-ban.");
        // CardReward opens -> AI chooses Skip (action 3).
        Assert(spireGuard.Observe(hCardReward, room, false, 5, 4).Length == 0, "CardReward open must have no bans.");
        spireGuard.RecordDispatched(hCardReward, 3, false, 5); // action 3 = Skip
        // Returns to Reward screen -> action 0 (open CardReward) MUST be banned!
        int[] bansAfterSkip = spireGuard.Observe(hReward, room, false, 4, 2);
        Assert(bansAfterSkip.Length == 1 && bansAfterSkip[0] == 0,
            "SpireNetCycleGuard must ban re-opening skipped CardReward on first bounce back to Reward.");
        // Safety invariant: extraBans trying to ban all legal actions must always leave at least 1 legal action.
        int[] safeBans = spireGuard.Observe(hReward, room, false, 4, 2, new[] { 0, 1 });
        Assert(safeBans.Length == 1 && safeBans[0] == 0,
            "SpireNetCycleGuard must never ban all legal actions.");
        int[] previewSafeBans = SpireNetCycleGuard.FilterExtraBans(new[] { 0, 1 }, 2);
        Assert(previewSafeBans.Length == 1 && previewSafeBans[0] == 0,
            "FilterExtraBans must keep at least 1 legal action for preview frames.");
    }

    private static void PlayerFailureCircuitBreakerTest()
    {
        var breaker = new FailureCircuitBreaker(maxConsecutiveFailures: 5);
        for (int i = 1; i <= 4; i++)
        {
            Assert(!breaker.RecordFailure($"err {i}"), $"Failure {i}/5 must not trip circuit breaker yet.");
        }
        Assert(breaker.RecordFailure("err 5") && breaker.IsTripped, "5th consecutive failure must trip circuit breaker.");
        breaker.RecordSuccess();
        Assert(!breaker.IsTripped && breaker.ConsecutiveFailures == 0, "Success must reset circuit breaker.");
    }

    private static void CharacterModelResolverTest()
    {
        var snmFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "models/IRONCLAD.snm",
            "models/SILENT.snm",
            "spirenet.snm"
        };
        var (snmIcPath, snmIcTag) = CharacterModelResolver.ResolveSnm(snmFiles.Contains, "CHARACTER.IRONCLAD");
        Assert(string.Equals(snmIcPath, "models/IRONCLAD.snm", StringComparison.OrdinalIgnoreCase) && snmIcTag == "IRONCLAD.snm",
            "Per-character .snm model must be selected first.");
        var (snmSiPath, snmSiTag) = CharacterModelResolver.ResolveSnm(snmFiles.Contains, "CHARACTER.THE_SILENT");
        Assert(string.Equals(snmSiPath, "models/SILENT.snm", StringComparison.OrdinalIgnoreCase) && snmSiTag == "SILENT.snm",
            "Prefixed CHARACTER.THE_SILENT key must resolve to SILENT.snm.");
        var (snmFbPath, snmFbTag) = CharacterModelResolver.ResolveSnm(snmFiles.Contains, "DEFECT");
        Assert(string.Equals(snmFbPath, "spirenet.snm", StringComparison.OrdinalIgnoreCase) && snmFbTag == "spirenet.snm",
            "Missing per-character .snm must fall back to spirenet.snm.");

        // Co-op .snm priority: COOP_<CHAR>.snm -> COOP.snm -> standard solo <CHAR>.snm.
        var coopFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "models/COOP.snm",
            "models/COOP_SILENT.snm",
            "models/IRONCLAD.snm"
        };
        var (coopSiPath, _) = CharacterModelResolver.ResolveCoopSnm(coopFiles.Contains, "SILENT");
        Assert(string.Equals(coopSiPath, "models/COOP_SILENT.snm", StringComparison.OrdinalIgnoreCase),
            "Per-character COOP_<CHAR>.snm must take top priority in multiplayer.");
        var (coopIcPath, _) = CharacterModelResolver.ResolveCoopSnm(coopFiles.Contains, "IRONCLAD");
        Assert(string.Equals(coopIcPath, "models/COOP.snm", StringComparison.OrdinalIgnoreCase),
            "Universal COOP.snm must take priority over solo IRONCLAD.snm in multiplayer.");
        var soloOnlyFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase) { "models/IRONCLAD.snm" };
        var (coopFallbackPath, _) = CharacterModelResolver.ResolveCoopSnm(soloOnlyFiles.Contains, "IRONCLAD");
        Assert(string.Equals(coopFallbackPath, "models/IRONCLAD.snm", StringComparison.OrdinalIgnoreCase),
            "Multiplayer must fall back to solo character .snm when COOP.snm is absent.");
        Assert(CharacterModelResolver.HasCharacterModel(coopFiles.Contains, "IRONCLAD")
            && !CharacterModelResolver.HasCharacterModel(coopFiles.Contains, "CTHULHUMIKO"),
            "Universal COOP.snm must not make a modded character count as supported.");

        // Party-size-specific COOP_2P.snm routing (2P -> COOP_2P.snm, 3P/4P -> COOP.snm).
        var sizedCoopFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "models/COOP_2P.snm",
            "models/COOP.snm",
            "models/IRONCLAD.snm"
        };
        var (p2Path, p2Tag) = CharacterModelResolver.ResolveCoopSnm(sizedCoopFiles.Contains, "IRONCLAD", playerCount: 2);
        Assert(string.Equals(p2Path, "models/COOP_2P.snm", StringComparison.OrdinalIgnoreCase) && p2Tag == "COOP_2P.snm",
            "2-player co-op must prefer dedicated COOP_2P.snm when present.");
        var (p3Path, _) = CharacterModelResolver.ResolveCoopSnm(sizedCoopFiles.Contains, "IRONCLAD", playerCount: 3);
        Assert(string.Equals(p3Path, "models/COOP.snm", StringComparison.OrdinalIgnoreCase),
            "3-player co-op must fall back cleanly to universal COOP.snm when COOP_3P.snm is absent.");
        var (p4Path, _) = CharacterModelResolver.ResolveCoopSnm(sizedCoopFiles.Contains, "IRONCLAD", playerCount: 4);
        Assert(string.Equals(p4Path, "models/COOP.snm", StringComparison.OrdinalIgnoreCase),
            "4-player co-op must use universal COOP.snm even when COOP_2P.snm is present.");
    }

    private static void HudGeometryAndPreferencesTest()
    {
        // 1. Default top-right placement & drag clamping within viewport bounds.
        var (defX, defY) = HudGeometry.ComputeDefaultPosition(1920f, 1080f, 344f, 420f, margin: 14f);
        Assert(MathF.Abs(defX - (1920f - 344f - 14f)) < 0.01f && MathF.Abs(defY - 14f) < 0.01f,
            "Default HUD position must anchor to top-right with margin.");

        var (clampedLowX, clampedLowY) = HudGeometry.ClampPosition(-200f, -50f, 1920f, 1080f, 344f, 420f, margin: 8f);
        Assert(MathF.Abs(clampedLowX - 8f) < 0.01f && MathF.Abs(clampedLowY - 8f) < 0.01f,
            "Negative drag coordinates must clamp to viewport top-left margin.");

        var (clampedHighX, clampedHighY) = HudGeometry.ClampPosition(2500f, 1400f, 1920f, 1080f, 344f, 420f, margin: 8f);
        Assert(MathF.Abs(clampedHighX - (1920f - 344f - 8f)) < 0.01f
            && MathF.Abs(clampedHighY - (1080f - 420f - 8f)) < 0.01f,
            "Out-of-bounds drag coordinates must clamp to keep HUD fully inside viewport.");

        var (nanX, nanY) = HudGeometry.ClampPosition(float.NaN, float.PositiveInfinity, 1280f, 720f, 344f, 300f, margin: 8f);
        Assert(float.IsFinite(nanX) && float.IsFinite(nanY) && nanX >= 8f && nanY >= 8f,
            "Non-finite positions must sanitize cleanly.");

        // 2. Floating badge near top edge flips inside anchor instead of clipping off-screen.
        var (bx, by) = HudGeometry.ClampBadgePosition(100f, 6f, 54f, 24f, 1920f, 1080f, margin: 4f);
        Assert(bx >= 4f && by >= 4f && by > 6f,
            "Floating badge near top viewport edge must flip below top edge.");

        // 2b. Vertically stacked option badges place to the left, vertically centered, avoiding overlap with the row above.
        var (lx, ly) = HudGeometry.ClampBadgePosition(
            anchorX: 700f, anchorY: 500f, anchorWidth: 500f, anchorHeight: 64f,
            badgeWidth: 54f, badgeHeight: 24f, viewportWidth: 1920f, viewportHeight: 1080f,
            placement: BadgePlacement.LeftCenter, margin: 4f);
        Assert(MathF.Abs(lx - (700f - 54f - 6f)) < 0.01f && MathF.Abs(ly - 520f) < 0.01f,
            "LeftCenter badge must sit to the left of the option, vertically centered.");

        // 2c. LeftCenter badge without left margin falls back inside the right edge, still vertically centered.
        var (fx, fy) = HudGeometry.ClampBadgePosition(
            anchorX: 10f, anchorY: 500f, anchorWidth: 500f, anchorHeight: 64f,
            badgeWidth: 54f, badgeHeight: 24f, viewportWidth: 1920f, viewportHeight: 1080f,
            placement: BadgePlacement.LeftCenter, margin: 4f);
        Assert(MathF.Abs(fx - (10f + 500f - 54f - 8f)) < 0.01f && MathF.Abs(fy - 520f) < 0.01f,
            "LeftCenter badge without room on the left must fall back inside the right edge, vertically centered.");
        (float ux, float uy) = HudGeometry.ClampBadgePosition(
            560f, 255f, 250f, 200f, 90f, 40f, 1920f, 1080f, BadgePlacement.Below);
        Assert(MathF.Abs(ux - 640f) < 0.01f && MathF.Abs(uy - 457f) < 0.01f, "Below badge must be centered under the anchor.");

        // 3. Pure JSON preferences round-trip & corruption resilience (ModStorage compatible).
        var saved = new HudPreferences
        {
            HasCustomPosition = true,
            PosX = 412.5f,
            PosY = 96.25f,
            Collapsed = true,
            Compact = true,
            Style = HudStyle.Classic,
            OpacityLevel = 7, // normalizes mod 4 -> 3
            ShowFloatingBadges = false,
            DelayPresetIndex = -1 // normalizes wrap-around -> last preset (2.50s)
        };
        string json = HudPreferencesCodec.Serialize(saved);
        HudPreferences loaded = HudPreferencesCodec.Deserialize(json);
        Assert(loaded.HasCustomPosition
            && MathF.Abs(loaded.PosX - 412.5f) < 0.01f
            && MathF.Abs(loaded.PosY - 96.25f) < 0.01f
            && loaded.Collapsed
            && loaded.Compact
            && loaded.Style == HudStyle.Classic
            && loaded.OpacityLevel == 3
            && !loaded.ShowFloatingBadges
            && loaded.DelayPresetIndex == HudPreferences.DelayPresets.Length - 1
            && MathF.Abs(HudPreferences.GetDelaySeconds(loaded.DelayPresetIndex) - 2.50f) < 0.001f,
            "Loaded HUD preferences must round-trip accurately with style, normalized opacity & delay preset.");

        HudPreferences fresh = HudPreferencesCodec.Deserialize(null);
        Assert(fresh.Style == HudStyle.Spire,
            "Fresh users with no saved settings must default to Spire HUD style.");

        HudPreferences fallback = HudPreferencesCodec.Deserialize("{ invalid json");
        Assert(!fallback.HasCustomPosition
            && !fallback.Collapsed
            && !fallback.Compact
            && fallback.Style == HudStyle.Spire
            && fallback.ShowFloatingBadges
            && fallback.OpacityLevel == 0
            && fallback.DelayPresetIndex == HudPreferences.DefaultDelayPresetIndex,
            "Corrupted HUD preferences JSON must fall back safely to defaults.");
        Assert(HudPreferencesCodec.Deserialize("{\"ShowFloatingBadges\":false}").ShowWinRateBadges == false,
            "Tags switched off before the switch was split must stay off.");
        Assert(HudPreferencesCodec.Deserialize("{\"HasCustomPosition\":true,\"PosX\":120}").Style == HudStyle.Classic
            && HudPreferencesCodec.Deserialize("{}").Style == HudStyle.Classic,
            "Existing users with pre-style settings files must stay on Classic HUD style after updating.");
        Assert(HudPreferencesCodec.Deserialize("{\"Style\":0}").Style == HudStyle.Spire
            && HudPreferencesCodec.Deserialize("{\"Style\":99}").Style == HudStyle.Spire
            && HudPreferencesCodec.Deserialize("{\"Style\":-3}").Style == HudStyle.Spire,
            "Explicit Spire or out-of-range HUD style values must sanitize to Spire.");

        Assert(HudPreferencesCodec.Deserialize("{}").RecommendationCount == 5
            && HudPreferencesCodec.Deserialize("{\"RecommendationCount\":0}").RecommendationCount == 1
            && HudPreferencesCodec.Deserialize("{\"RecommendationCount\":99}").RecommendationCount == 10,
            "Saved suggestion counts must default for old settings and stay within range.");
        Assert(HudPreferences.ResizeRecommendationCount(5, shown: 3, steps: -1) == 2
            && HudPreferences.ResizeRecommendationCount(5, shown: 3, steps: 1) == 5
            && HudPreferences.ResizeRecommendationCount(5, shown: 3, steps: 0) == 5
            && HudPreferences.ResizeRecommendationCount(5, shown: 5, steps: 20) == 10
            && HudPreferences.ResizeRecommendationCount(5, shown: 5, steps: -20) == 1,
            "Dragging an edge must change the visible rows without lowering the limit while growing.");
        HudPreferences compact = HudPreferencesCodec.Deserialize("{\"Compact\":true,\"RecommendationCount\":7}");
        Assert(compact.ActiveRecommendationCount == 1, "Compact mode must show the top row only until dragged.");
        compact.ActiveRecommendationCount = 3;
        HudPreferences restored = HudPreferencesCodec.Deserialize(HudPreferencesCodec.Serialize(compact));
        Assert(restored.CompactRecommendationCount == 3 && restored.RecommendationCount == 7,
            "Each mode must keep its own suggestion count.");
    }

    private static void HudLocalizationTest()
    {
        Assert(HudStrings.NormalizeLanguageCode("zh_TW") == "zht"
            && HudStrings.NormalizeLanguageCode("zh_CN") == "zhs"
            && HudStrings.NormalizeLanguageCode("en-US") == "eng"
            && HudStrings.NormalizeLanguageCode("deu") == "deu"
            && HudStrings.NormalizeLanguageCode("spa") == "esp"
            && HudStrings.NormalizeLanguageCode(null) == "eng",
            "Game language codes and OS locales must map to HUD table names.");

        var partial = new HudStrings("{\"Title\":\"T\"}", new HudStrings("{\"Title\":\"E\",\"StepButton\":\"Step\"}"));
        Assert(partial.Title == "T" && partial.StepButton == "Step", "Missing HUD entries must fall back to English.");

        string dir = Path.Combine(AppContext.BaseDirectory, "i18n");
        var english = new HudStrings(File.ReadAllText(Path.Combine(dir, "eng.json")));
        const BindingFlags members = BindingFlags.Public | BindingFlags.Instance;
        foreach (PropertyInfo property in typeof(HudStrings).GetProperties(members))
        {
            Assert((string)property.GetValue(english)! != property.Name, $"eng.json is missing {property.Name}.");
        }
        foreach (MethodInfo method in typeof(HudStrings).GetMethods(members | BindingFlags.DeclaredOnly))
        {
            if (method.IsSpecialName)
            {
                continue;
            }
            ParameterInfo[] parameters = method.GetParameters();
            Type first = parameters[0].ParameterType;
            object[] variants = first.IsEnum ? Enum.GetValues(first).Cast<object>().ToArray()
                : first == typeof(bool) ? new object[] { false, true }
                : new object[] { first == typeof(string) ? "x" : Convert.ChangeType(1, first) };
            foreach (object variant in variants)
            {
                object[] args = parameters
                    .Select(p => p.ParameterType == typeof(string) ? "x" : Convert.ChangeType(1, p.ParameterType.IsEnum ? typeof(int) : p.ParameterType))
                    .ToArray();
                args[0] = variant;
                Assert(!((string)method.Invoke(english, args)!).StartsWith(method.Name, StringComparison.Ordinal),
                    $"eng.json is missing {method.Name}({variant}).");
            }
        }

        static Dictionary<string, string> Placeholders(string path) =>
            JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(path))!.ToDictionary(
                pair => pair.Key,
                pair => string.Join(",", Regex.Matches(pair.Value, @"\{(\d+)").Select(m => m.Groups[1].Value).Order()));

        Dictionary<string, string> expected = Placeholders(Path.Combine(dir, "eng.json"));
        foreach (string file in Directory.GetFiles(dir, "*.json"))
        {
            Dictionary<string, string> actual = Placeholders(file);
            Assert(actual.Count == expected.Count
                && expected.All(pair => actual.GetValueOrDefault(pair.Key) == pair.Value),
                $"{Path.GetFileName(file)} must define the same keys and placeholders as eng.json.");
        }

        // Every fixed word the action list asks for must exist in the tables.
        foreach (Match m in Regex.Matches(File.ReadAllText(Path.Combine(dir, "Labels.cs")), @"\bL\(""(\w+)"""))
        {
            Assert(expected.ContainsKey("Label." + m.Groups[1].Value), $"eng.json is missing Label.{m.Groups[1].Value}.");
        }
    }

    private static void SaveLoadAndMultiplayerResyncTest()
    {
        var guard = new SaveLoadGuard();
        object run1 = new();
        object run2 = new();
        object combat1 = new();
        object combat2 = new();
        object room1 = new();
        object room2 = new();

        // 1. Initial steady co-op frame produces no SL event.
        var s0 = new SaveLoadSnapshot(run1, 1, combat1, 3, room1, TotalFloor: 12, PlayerCount: 4, LocalNetId: 1001,
            IsRealMultiplayer: true, IsNetConnected: true, IsNetGameLoading: false, IsCleaningUp: false);
        Assert(guard.Observe(s0, nowMs: 1000) == SaveLoadEvent.None, "Initial frame must not trigger SL event.");
        Assert(!guard.IsInSettleGrace(1000), "Initial steady frame must not be in settle grace.");

        // 2. Teammate initiates SL: net enters IsGameLoading -> TransitionWait, then reloads new RunState.
        var sLoading = s0 with { IsNetGameLoading = true };
        Assert(guard.Observe(sLoading, nowMs: 2000) == SaveLoadEvent.TransitionWait,
            "Co-op IsGameLoading=true must trigger TransitionWait.");
        var sReloaded = s0 with { RunToken = run2, Episode = 2, CombatToken = combat2, CombatRound = 1, RoomToken = room2 };
        Assert(guard.Observe(sReloaded, nowMs: 3000) == SaveLoadEvent.RunReloaded,
            "Returning from co-op loading with new RunState must trigger RunReloaded.");
        Assert(guard.IsInSettleGrace(3500) && !guard.IsInSettleGrace(4300),
            "RunReloaded must activate post-SL settle grace window (~1200ms).");

        // 3. Atomic RunState swap without passing through menu/loading frame, followed by caller bumping Episode + SyncSnapshot.
        object run3 = new();
        Assert(guard.Observe(sReloaded with { RunToken = run3, Episode = 3 }, nowMs: 5000) == SaveLoadEvent.RunReloaded,
            "Atomic RunState replacement must trigger RunReloaded.");
        var sAfterReset = sReloaded with { RunToken = run3, Episode = 4 };
        guard.SyncSnapshot(sAfterReset);
        Assert(guard.Observe(sAfterReset, nowMs: 5016) == SaveLoadEvent.None,
            "SyncSnapshot after caller Episode bump must prevent self-triggering RunReloaded loop.");

        // 4. In-place combat restart (same RunState & floor, new CombatState or rewound RoundNumber).
        var sInCombat = sAfterReset with { CombatToken = combat2, CombatRound = 4 };
        Assert(guard.Observe(sInCombat, nowMs: 7000) == SaveLoadEvent.None, "Advancing round in same combat is normal.");
        Assert(guard.Observe(sInCombat with { CombatRound = 1 }, nowMs: 8000) == SaveLoadEvent.CombatReloaded,
            "Rewinding CombatRound must trigger CombatReloaded.");
        object combat3 = new();
        Assert(guard.Observe(sInCombat with { CombatToken = combat3, CombatRound = 1 }, nowMs: 9500) == SaveLoadEvent.CombatReloaded,
            "Replacing CombatState instance in-place must trigger CombatReloaded.");

        // 5. Floor rewind on same RunState.
        Assert(guard.Observe(sInCombat with { CombatToken = combat3, CombatRound = 1, TotalFloor = 10 }, nowMs: 11000) == SaveLoadEvent.FloorRewound,
            "Decreasing TotalFloor must trigger FloorRewound.");

        // 6. Auto-mode restore on SL after transient failure circuit-breaker pause (and cleared on manual mode switch).
        guard.RecordAutoPause(previousAutoMode: 3); // AutoFullRun
        Assert(guard.TryConsumeAutoRestore(currentMode: 1, advisorMode: 1, out int restored) && restored == 3,
            "SL reload must auto-restore auto mode that was transiently paused by circuit breaker.");
        Assert(!guard.TryConsumeAutoRestore(currentMode: 1, advisorMode: 1, out _),
            "Auto-restore must only fire once per circuit-breaker pause.");
        guard.RecordAutoPause(previousAutoMode: 2); // AutoCombat
        guard.ClearSavedAutoPause(); // User manually switched mode
        Assert(!guard.TryConsumeAutoRestore(currentMode: 1, advisorMode: 1, out _),
            "Manual mode change must clear saved auto-restore so user choice is never overridden.");

        // 7. Strict async-inference generation check.
        Assert(SaveLoadGuard.IsStateGenerationUnchanged(run3, run3, 3, 3, combat3, combat3, room2, room2, 10, 10),
            "Identical generation must pass check.");
        Assert(!SaveLoadGuard.IsStateGenerationUnchanged(run3, run2, 3, 3, combat3, combat3, room2, room2, 10, 10),
            "Changed RunState during async inference must fail generation check.");
        Assert(!SaveLoadGuard.IsStateGenerationUnchanged(run3, run3, 3, 3, combat3, combat1, room2, room2, 10, 10),
            "Changed CombatState during async inference must fail generation check.");
    }

    private static void WinRateDeltaTest()
    {
        var delta = new WinRateDelta();
        delta.Observe(0.50f, state: 1);
        Assert(float.IsNaN(delta.Points), "The first evaluation has nothing to compare with.");
        delta.Observe(0.623f, state: 2);
        delta.Observe(0.623f, state: 2);
        delta.Observe(float.NaN, state: 3);
        Assert(MathF.Abs(delta.Points - 12.3f) < 0.01f, "Re-evaluating the same state must keep the change.");
        delta.Observe(0.62304f, state: 4);
        Assert(float.IsNaN(delta.Points), "A step that leaves the shown win rate unchanged shows no change.");
        delta.Observe(0.60f, state: 5);
        Assert(MathF.Abs(delta.Points + 2.3f) < 0.01f, "A drop must be negative.");
        delta.Observe(0.603f, state: 6);
        Assert(float.IsFinite(delta.PointsAtLeast(0.3f)) && float.IsNaN(delta.PointsAtLeast(0.5f)),
            "Only changes reaching the threshold are shown, including an exact match.");
        delta.Reset();
        delta.Observe(0.10f, state: 5);
        Assert(float.IsNaN(delta.Points), "Reset must forget the baseline.");

        // Reroll forecast: best of two draws from {-1 (p=0.5), +3 (p=0.5)}, skipping allowed.
        Assert(MathF.Abs(WinRateDelta.ExpectedBest([-1f, 3f], [1f, 1f], 2, floor: 0f) - 2.25f) < 1e-4f,
            "Skipping bounds each draw at no change.");
        Assert(MathF.Abs(WinRateDelta.ExpectedBest([-1f, 3f, float.NaN], [1f, 1f, 1f], 2) - 2f) < 1e-4f,
            "Without skipping the losses count, and unevaluated cards are left out.");
        Assert(MathF.Abs(WinRateDelta.ExpectedBest([1f, 5f], [3f, 1f], 1) - 2f) < 1e-4f,
            "Draws follow the odds.");
    }

    private static void PredictionCacheTest()
    {
        var cache = new SpireNetPredictionCache();
        var model = new object();
        var pred = new SpireNetPrediction
        {
            Logits = [0f],
            Probabilities = [1f],
            BestAction = 0,
            Value = 0f,
            WinProbability = 0f,
            PredictedRemainingFloors = 0f,
            PredictedPostHpRatio = 0f,
        };
        cache.Store(model, 0xABCUL, [2], pred, 12.5);

        Assert(cache.TryGet(model, 0xABCUL, [2], out var hit, out double ms) && ReferenceEquals(hit, pred) && ms == 12.5,
            "Unchanged frame must reuse the stored prediction.");
        Assert(!cache.TryGet(model, 0xABDUL, [2], out _, out _), "Changed frame must re-infer.");
        Assert(!cache.TryGet(model, 0xABCUL, [2, 3], out _, out _), "Changed bans must re-infer.");
        Assert(!cache.TryGet(new object(), 0xABCUL, [2], out _, out _), "Switched model must re-infer.");
    }

    private static void CoopYieldGuardTest()
    {
        Assert(CoopYieldGuard.DefaultTimeoutMs == 10000, "Default Co-op Yield timeout must be 10s.");
        var guard = new CoopYieldGuard(minTeammateProb: 0.20f, endTurnYieldMinProb: 0.25f, leadRatio: 1.15f, timeoutMs: CoopYieldGuard.DefaultTimeoutMs);

        // Actions: [0]=Local Strike (seat 0), [1]=Local EndTurn (seat 0), [2]=Ally Bash/Vulnerable (seat 1)
        int[] seats = { 0, 0, 1 };
        bool[] isEndTurn = { false, true, false };
        bool[] isYieldable = { false, false, true };

        // 1. Model strongly prefers Ally Bash (0.62) over Local Strike (0.30) -> yield & renormalize local probs.
        float[] probsYield = { 0.30f, 0.08f, 0.62f };
        CoopYieldDecision r1 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xAAA1UL, turnKey: 1, nowMs: 1000);
        Assert(r1.ShouldYield && r1.TeammateActionIndex == 2 && r1.TeammateSeat == 1,
            "Strong ally lead must trigger Co-op Yield.");
        Assert(r1.LocalBestAction == 0 && r1.LocalProbabilities[2] == 0f && MathF.Abs(r1.LocalProbabilities[0] + r1.LocalProbabilities[1] - 1f) < 1e-4f,
            "Local recommendation probabilities must exclude ally actions and sum to 1.");

        // 2. Still waiting at +3000ms (remaining 7000ms).
        CoopYieldDecision r2 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xAAA1UL, turnKey: 1, nowMs: 4000);
        Assert(r2.ShouldYield && r2.RemainingWaitMs == 7000, "Must keep waiting until 10s timeout expires.");

        // 3. Timeout expires at +10000ms -> release AI to play local card and remember timed-out state hash.
        CoopYieldDecision r3 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xAAA1UL, turnKey: 1, nowMs: 11000);
        Assert(!r3.ShouldYield && r3.TimedOut && r3.LocalBestAction == 0,
            "Must release auto-play after 10s timeout so AFK teammate never deadlocks.");
        CoopYieldDecision r4 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xAAA1UL, turnKey: 1, nowMs: 11300);
        Assert(!r4.ShouldYield && r4.TimedOut, "Must not re-enter yield loop for an already timed-out state.");

        // 4. Premature EndTurn guard: local best is EndTurn (0.45), active ally has playable card (0.35) -> yield!
        float[] probsEndTurn = { 0.20f, 0.45f, 0.35f };
        CoopYieldDecision r5 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsEndTurn, stateHash: 0xBBB2UL, turnKey: 1, nowMs: 12000);
        Assert(r5.ShouldYield && r5.LocalBestAction == 1 && r5.TeammateActionIndex == 2,
            "Must yield before local EndTurn when an active ally still has high-priority playable buff/support.");

        // 5. Local best leads cleanly (0.70 vs ally 0.25) -> do NOT yield, play immediately.
        float[] probsLocalLead = { 0.70f, 0.05f, 0.25f };
        CoopYieldDecision r6 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsLocalLead, stateHash: 0xCCC3UL, turnKey: 1, nowMs: 13000);
        Assert(!r6.ShouldYield && r6.LocalBestAction == 0, "Must play immediately when local card leads.");

        // 6. Disabling yield via Guard toggle immediately bypasses yield while still filtering local actions.
        CoopYieldDecision r7 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xDDD4UL, turnKey: 2, nowMs: 14000, yieldEnabled: false);
        Assert(!r7.ShouldYield && r7.LocalBestAction == 0 && r7.LocalProbabilities[2] == 0f,
            "Disabling yield must never pause auto-play while still keeping actions local-only.");

        // 7. Any teammate choosing cards in combat (card/potion like Survivor or relic/power hook like Toolbox)
        //    triggers 10s skippable choice wait (TeammateActionIndex == -1) and times out cleanly after 10s.
        int[] localOnlySeats = { 0, 0 };
        bool[] localOnlyEndTurn = { false, true };
        bool[] localOnlyYieldable = { false, false };
        float[] localOnlyProbs = { 0.85f, 0.15f };
        CoopYieldDecision r8 = guard.Evaluate(0, localOnlySeats, localOnlyEndTurn, localOnlyYieldable, localOnlyProbs,
            stateHash: 0xEEE5UL, turnKey: 3, nowMs: 20000, yieldEnabled: true, choosingTeammateSeat: 1);
        Assert(r8.ShouldYield && r8.TeammateSeat == 1 && r8.TeammateActionIndex == -1 && r8.RemainingWaitMs == 10000 && r8.LocalBestAction == 0,
            "Teammate card choice must trigger 10s Co-op Yield wait with choice sentinel (-1).");
        CoopYieldDecision r9 = guard.Evaluate(0, localOnlySeats, localOnlyEndTurn, localOnlyYieldable, localOnlyProbs,
            stateHash: 0xEEE5UL, turnKey: 3, nowMs: 30000, yieldEnabled: true, choosingTeammateSeat: 1);
        Assert(!r9.ShouldYield && r9.TimedOut && r9.LocalBestAction == 0,
            "Teammate card choice yield must release after 10s timeout.");
    }

    private static void PotionDiscardGuardTest()
    {
        PotionSlotAction[] twoDiscards =
        {
            new(ActionIndex: 1, SlotIndex: 0, PotionId: "POTION_SHAPED_ROCK"),
            new(ActionIndex: 2, SlotIndex: 1, PotionId: "POTION_SHAPED_ROCK"),
        };

        // 1. Reward: full belt + unclaimed procurable potion reward -> MUST allow discard (issue #2 item 1).
        var rewFullWithPotion = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Reward,
            BeltFull = true,
            HasUnclaimedProcurablePotionReward = true,
            DiscardActions = twoDiscards,
        });
        Assert(rewFullWithPotion.Count == 0, "Full belt with unclaimed potion reward must allow discarding.");

        // 2. Reward: full belt + NO potion reward -> ban all discards.
        var rewFullNoPotion = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Reward,
            BeltFull = true,
            HasUnclaimedProcurablePotionReward = false,
            DiscardActions = twoDiscards,
        });
        Assert(rewFullNoPotion.Count == 2, "Full belt without potion reward must ban discarding.");

        // 3. Reward: NOT full belt + potion reward -> ban all discards (issue #2 item 2).
        var rewNotFullWithPotion = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Reward,
            BeltFull = false,
            HasUnclaimedProcurablePotionReward = true,
            DiscardActions = twoDiscards,
        });
        Assert(rewNotFullWithPotion.Count == 2, "Open potion slot on Reward screen must ban discarding.");

        // 4. Reward: full belt + potion reward + SOZU -> ban all discards.
        var rewSozu = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Reward,
            BeltFull = true,
            OwnedRelicIds = new[] { "SOZU" },
            HasUnclaimedProcurablePotionReward = true,
            DiscardActions = twoDiscards,
        });
        Assert(rewSozu.Count == 2, "Sozu must ban discarding on Reward screen.");

        // 5. Shop: full belt + NO affordable potion -> ban all discards (issue #2 item 2).
        var shopNoPotion = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Shop,
            BeltFull = true,
            ShopHasAffordableProcurablePotion = false,
            DiscardActions = twoDiscards,
        });
        Assert(shopNoPotion.Count == 2, "Shop without affordable potion must ban discarding.");

        // 6. Shop: full belt + affordable potion + slot 1 bought in this shop visit -> ban ONLY slot 1.
        var tracker = new ShopPotionPurchaseTracker();
        tracker.Sync(PotionDiscardScene.Shop, totalFloor: 8, gold: 200, new Dictionary<int, string> { [0] = "FIRE_POTION" });
        tracker.RecordPendingPurchase(new Dictionary<int, string> { [0] = "FIRE_POTION" }, "BLOCK_POTION");
        tracker.Sync(PotionDiscardScene.Shop, totalFloor: 8, gold: 150, new Dictionary<int, string> { [0] = "FIRE_POTION", [1] = "BLOCK_POTION" });
        var shopBoughtSlot = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Shop,
            BeltFull = true,
            ShopHasAffordableProcurablePotion = true,
            ShopBoughtSlots = tracker.BoughtSlots,
            DiscardActions = new[]
            {
                new PotionSlotAction(1, 0, "FIRE_POTION"),
                new PotionSlotAction(2, 1, "BLOCK_POTION"),
            },
        });
        Assert(shopBoughtSlot.Count == 1 && shopBoughtSlot[0] == 2,
            "Shop must allow discarding old slot 0 to swap while banning freshly bought slot 1.");
        tracker.Sync(PotionDiscardScene.Map, totalFloor: 8, gold: 150, new Dictionary<int, string> { [0] = "FIRE_POTION", [1] = "BLOCK_POTION" });
        Assert(tracker.BoughtSlots.Count == 0, "Leaving shop to Map must clear shop-bought slot tracking.");

        // 6b. Failed AI purchase must not leave _hasPendingBuy stuck and block later manual purchase detection.
        tracker.Sync(PotionDiscardScene.Shop, totalFloor: 9, gold: 200, new Dictionary<int, string> { [0] = "FIRE_POTION" });
        tracker.RecordPendingPurchase(new Dictionary<int, string> { [0] = "FIRE_POTION" }, "BLOCK_POTION");
        tracker.Sync(PotionDiscardScene.Shop, totalFloor: 9, gold: 200, new Dictionary<int, string> { [0] = "FIRE_POTION" });
        tracker.Sync(PotionDiscardScene.Shop, totalFloor: 9, gold: 200, new Dictionary<int, string>());
        tracker.Sync(PotionDiscardScene.Shop, totalFloor: 9, gold: 150, new Dictionary<int, string> { [0] = "SWIFT_POTION" });
        Assert(tracker.BoughtSlots.Contains(0),
            "Failed pending purchase must clear on quiet shop sync so subsequent manual purchase into slot 0 is tracked.");

        // 7. Event: full belt + no potion option -> ban; full belt + potion option -> allow; THE_ARCHITECT -> always ban.
        var evNoPot = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Event,
            BeltFull = true,
            EventId = "BIG_FISH",
            EventHasPotionOption = false,
            DiscardActions = twoDiscards,
        });
        Assert(evNoPot.Count == 2, "Event without potion-granting option must ban discarding.");
        var evWithPot = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Event,
            BeltFull = true,
            EventId = "WELLSPRING",
            EventHasPotionOption = true,
            DiscardActions = twoDiscards,
        });
        Assert(evWithPot.Count == 0, "Full belt on event with potion option must allow discarding.");
        var evArch = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Event,
            BeltFull = true,
            OwnedRelicIds = new[] { "DELICATE_FROND" },
            EventId = "THE_ARCHITECT",
            EventHasPotionOption = true,
            DiscardActions = twoDiscards,
        });
        Assert(evArch.Count == 2, "Post-victory THE_ARCHITECT event must always ban discarding.");

        // 8. Relic exemptions & Entropic Brew discard-before-drink exemption.
        Assert(PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Combat,
            BeltFull = false,
            OwnedRelicIds = new[] { "BELT_BUCKLE" },
            DiscardActions = twoDiscards,
        }).Count == 0, "Belt Buckle must exempt combat potion discarding.");
        Assert(PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Map,
            BeltFull = false,
            OwnedRelicIds = new[] { "DELICATE_FROND" },
            DiscardActions = twoDiscards,
        }).Count == 0, "Delicate Frond must exempt non-combat potion discarding.");
        Assert(PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Map,
            BeltFull = false,
            OwnedRelicIds = new[] { "PETRIFIED_TOAD" },
            DiscardActions = twoDiscards,
        }).Count == 2, "Petrified Toad must NOT exempt non-combat discarding when belt is not full.");
        var entropicBans = PotionDiscardGuard.GetBannedActionIndices(new PotionDiscardContext
        {
            Scene = PotionDiscardScene.Combat,
            BeltFull = false,
            DiscardActions = new[]
            {
                new PotionSlotAction(1, 0, "ENTROPIC_BREW"),
                new PotionSlotAction(2, 1, "FOUL_POTION"),
            },
            UseActions = new[]
            {
                new PotionSlotAction(3, 0, "ENTROPIC_BREW"),
            },
        });
        Assert(entropicBans.Count == 1 && entropicBans[0] == 1,
            "Usable lone Entropic Brew must allow discarding other potions while banning discarding itself.");
    }

    private static void UxGuardRulesTest()
    {
        // 1. BOWLER_HAT / DRAGON_FRUIT must ban GoldReward until relic is claimed (unless ECTOPLASM is owned).
        RewardActionInfo[] rewardsWithBowlerHat =
        {
            new(0, RewardActionKind.Gold),
            new(1, RewardActionKind.Relic, "BOWLER_HAT"),
            new(2, RewardActionKind.Card),
            new(3, RewardActionKind.SpecialCard),
        };
        List<int> bansNoEcto = UxGuardRules.GetRewardOrderingBans(rewardsWithBowlerHat, Array.Empty<string>(), prioritizeFreeRewards: true);
        Assert(bansNoEcto.Contains(0) && bansNoEcto.Contains(2) && bansNoEcto.Contains(3) && !bansNoEcto.Contains(1),
            "Reward screen with Bowler Hat must ban Gold, Card, and SpecialCard rewards until Bowler Hat is claimed.");

        List<int> bansWithEcto = UxGuardRules.GetRewardOrderingBans(rewardsWithBowlerHat, new[] { "ECTOPLASM" }, prioritizeFreeRewards: true);
        Assert(!bansWithEcto.Contains(0) && bansWithEcto.Contains(2) && bansWithEcto.Contains(3),
            "Owning Ectoplasm must not ban GoldReward while still prioritizing free rewards over cards.");

        // 2. Unsafe event option (Trial.DoubleDown) banned when alternatives exist, never banned if sole option.
        List<int> evBans = UxGuardRules.GetUnsafeEventOptionBans(new[]
        {
            new EventOptionActionInfo(0, "TRIAL.pages.REJECT.options.DOUBLE_DOWN"),
            new EventOptionActionInfo(1, "TRIAL.pages.REJECT.options.ACCEPT"),
        });
        Assert(evBans.Count == 1 && evBans[0] == 0, "Trial.DoubleDown must be banned when another option exists.");
        Assert(UxGuardRules.GetUnsafeEventOptionBans(new[] { new EventOptionActionInfo(0, "TRIAL.pages.REJECT.options.DOUBLE_DOWN") }).Count == 0,
            "Unsafe event guard must never ban the sole remaining option.");

        // 3. Dolly's Mirror anti-Curse duplication ban.
        List<int> mirrorBans = UxGuardRules.GetDollysMirrorCurseBans(
            UxGuardRules.DollysMirrorPromptKey,
            new[]
            {
                new CardSelectCandidateInfo(0, IsCurse: true),
                new CardSelectCandidateInfo(1, IsCurse: false),
            });
        Assert(mirrorBans.Count == 1 && mirrorBans[0] == 0, "Dolly's Mirror must ban duplicating a Curse when a non-Curse exists.");
        List<int> allCurseBans = UxGuardRules.GetDollysMirrorCurseBans(
            UxGuardRules.DollysMirrorPromptKey,
            new[]
            {
                new CardSelectCandidateInfo(0, IsCurse: true),
                new CardSelectCandidateInfo(1, IsCurse: true),
            });
        Assert(allCurseBans.Count == 0, "Dolly's Mirror must not ban all options if every candidate is a Curse.");

        // 4. Fiddle x Gambling Chip 0-discard protection.
        FiddleChipCandidateInfo[] plainHand =
        {
            new(0, "STRIKE_SILENT", HasSly: false),
            new(1, "DEFEND_SILENT", HasSly: false),
        };
        List<int> fiddleBans = UxGuardRules.GetFiddleGamblingChipBans(
            UxGuardRules.GamblingChipPromptKey, new[] { "FIDDLE" }, hasConfirmAction: true, plainHand);
        Assert(fiddleBans.Count == 2, "Fiddle + Gambling Chip without discard synergy must ban selecting cards.");
        Assert(UxGuardRules.GetFiddleGamblingChipBans(
            UxGuardRules.GamblingChipPromptKey, new[] { "FIDDLE", "TINGSHA" }, hasConfirmAction: true, plainHand).Count == 0,
            "Tingsha must exempt Fiddle + Gambling Chip.");
        Assert(UxGuardRules.GetFiddleGamblingChipBans(
            UxGuardRules.GamblingChipPromptKey, new[] { "FIDDLE" }, hasConfirmAction: true,
            new[] { new FiddleChipCandidateInfo(0, "REFLEX", HasSly: false), new FiddleChipCandidateInfo(1, "STRIKE_SILENT", HasSly: false) }).Count == 0,
            "Reflex in hand must exempt Fiddle + Gambling Chip.");
        Assert(UxGuardRules.GetFiddleGamblingChipBans(
            UxGuardRules.GamblingChipPromptKey, new[] { "FIDDLE" }, hasConfirmAction: true,
            new[] { new FiddleChipCandidateInfo(0, "SOME_SLY_CARD", HasSly: true) }).Count == 0,
            "Sly card in hand must exempt Fiddle + Gambling Chip.");

        // 5. Safe Poison Lethal instant EndTurn + hazard blocks.
        var safePoison = new PoisonLethalContext
        {
            EndTurnActionIndex = 2,
            Enemies = new[] { new EnemyPoisonSnapshot(Alive: true, Hp: 15, PoisonNextTurn: 18) },
        };
        Assert(UxGuardRules.IsSafePoisonLethal(safePoison), "Clean lethal poison must trigger safe poison lethal.");
        Assert(!UxGuardRules.IsSafePoisonLethal(new PoisonLethalContext
        {
            EndTurnActionIndex = 2,
            Enemies = new[] { new EnemyPoisonSnapshot(Alive: true, Hp: 15, PoisonNextTurn: 18) },
            AllEnemyPowerIds = new[] { "REVIVE_POWER" },
        }), "Enemy revive/hazard power must block poison lethal shortcut.");
        Assert(!UxGuardRules.IsSafePoisonLethal(new PoisonLethalContext
        {
            EndTurnActionIndex = 2,
            Enemies = new[] { new EnemyPoisonSnapshot(Alive: true, Hp: 15, PoisonNextTurn: 18) },
            AlivePlayerPowerIds = new[] { "THE_GAMBIT_POWER" },
        }), "Player hazard power (The Gambit) must block poison lethal shortcut.");
        Assert(!UxGuardRules.IsSafePoisonLethal(new PoisonLethalContext
        {
            EndTurnActionIndex = 2,
            Enemies = new[] { new EnemyPoisonSnapshot(Alive: true, Hp: 15, PoisonNextTurn: 18) },
            PlayerRelicIds = new[] { "PEN_NIB" },
        }), "Cross-combat counter relic (Pen Nib) must block poison lethal shortcut.");
        Assert(!UxGuardRules.IsSafePoisonLethal(new PoisonLethalContext
        {
            EndTurnActionIndex = 2,
            Enemies = new[] { new EnemyPoisonSnapshot(Alive: true, Hp: 15, PoisonNextTurn: 18) },
            DrawCardIds = new[] { "HAND_OF_GREED" },
        }), "Meta-scaling card in draw pile (Hand of Greed) must block poison lethal shortcut.");
        var basePred = new SpireNetPrediction
        {
            Logits = new[] { 3f, 1f, 0.5f },
            Probabilities = new[] { 0.8f, 0.12f, 0.08f },
            BestAction = 0,
            Value = 1.2f,
            WinProbability = 0.9f,
            PredictedRemainingFloors = 20f,
            PredictedPostHpRatio = 0.85f,
        };
        SpireNetPrediction overridden = UxGuardRules.ApplyPoisonLethalOverride(basePred, endTurnIndex: 2);
        Assert(overridden.BestAction == 2 && overridden.Probabilities[2] == 1f && overridden.Probabilities[0] == 0f,
            "ApplyPoisonLethalOverride must promote EndTurn to best action.");

        // 6. Card-reward mutating relic change detection.
        var beforeMut = UxGuardRules.CountMutatingRelics(new[] { "LANTERN" });
        var afterSame = UxGuardRules.CountMutatingRelics(new[] { "LANTERN", "VAJRA" });
        var afterEgg = UxGuardRules.CountMutatingRelics(new[] { "LANTERN", "MOLTEN_EGG" });
        Assert(!UxGuardRules.HasNewMutatingRelic(beforeMut, afterSame), "Non-mutating relic must not invalidate cached CardReward offers.");
        Assert(UxGuardRules.HasNewMutatingRelic(beforeMut, afterEgg), "Acquiring Molten Egg must invalidate cached CardReward offers.");
    }

    private static void ActionQueueActivityClassifierTest()
    {
        const ulong me = 100UL;
        const ulong ally1 = 200UL;
        const ulong ally2 = 300UL;
        ReadOnlySpan<TrackedQueueFront> emptyQueues = ReadOnlySpan<TrackedQueueFront>.Empty;

        // 1. Stale CurrentlyRunningAction left behind after PauseForPlayerChoice / CombatEnded Cancel must NOT lock in/out of combat.
        var staleAllyCanceled = new TrackedActionSnapshot(ally1, TrackedActionState.Canceled, TrackedActionType.CombatPlayPhaseOnly);
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: false, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: staleAllyCanceled, queueFronts: emptyQueues) == CoopActionActivity.Quiet,
            "Stale canceled teammate CurrentlyRunningAction with idle executor must classify as Quiet out of combat.");
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: staleAllyCanceled, queueFronts: emptyQueues) == CoopActionActivity.Quiet,
            "Stale canceled teammate CurrentlyRunningAction with idle executor must classify as Quiet in combat.");
        var staleLocalCanceled = new TrackedActionSnapshot(me, TrackedActionState.Canceled, TrackedActionType.CombatPlayPhaseOnly);
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: false, localNetId: me, inCombat: false, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: staleLocalCanceled, queueFronts: emptyQueues) == CoopActionActivity.Quiet,
            "Stale canceled local CurrentlyRunningAction with idle executor must classify as Quiet.");

        // 2. Any remote teammate paused in GatheringPlayerChoice (card/potion like Survivor or relic/power hook like Toolbox)
        //    classifies as Quiet so CoopYieldGuard handles it with its 10s skippable greyed preview wait.
        var staleAllyChoice = new TrackedActionSnapshot(ally1, TrackedActionState.GatheringPlayerChoice, TrackedActionType.CombatPlayPhaseOnly);
        TrackedQueueFront[] allyChoosing =
        {
            new(me, false, TrackedActionState.None, TrackedActionType.None),
            new(ally1, false, TrackedActionState.GatheringPlayerChoice, TrackedActionType.CombatPlayPhaseOnly),
            new(ally2, false, TrackedActionState.None, TrackedActionType.None),
        };
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: staleAllyChoice, queueFronts: allyChoosing) == CoopActionActivity.Quiet,
            "Remote teammate choosing cards in combat (e.g. Survivor) must stay Quiet so CoopYieldGuard handles 10s skippable preview.");
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: false, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: staleAllyChoice, queueFronts: allyChoosing) == CoopActionActivity.Quiet,
            "Stale combat GatheringPlayerChoice after combat ends (inCombat=false) must classify as Quiet.");
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: false, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: staleAllyChoice, queueFronts: emptyQueues) == CoopActionActivity.Quiet,
            "Stale CurrentlyRunningAction after CombatEnded clears queues must classify as Quiet.");
        TrackedQueueFront[] allyHookChoosing =
        {
            new(me, false, TrackedActionState.None, TrackedActionType.None),
            new(ally1, false, TrackedActionState.GatheringPlayerChoice, TrackedActionType.Combat, FrontIsHookAction: true),
        };
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: null, queueFronts: allyHookChoosing) == CoopActionActivity.Quiet,
            "Remote teammate relic/power hook choice (GenericHookGameAction) must stay Quiet so CoopYieldGuard handles 10s skippable preview.");

        // 3. Local player paused on GatheringPlayerChoice MUST still report LocalBusy.
        TrackedQueueFront[] localChoosing =
        {
            new(me, false, TrackedActionState.GatheringPlayerChoice, TrackedActionType.CombatPlayPhaseOnly),
            new(ally1, false, TrackedActionState.None, TrackedActionType.None),
        };
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: null, queueFronts: localChoosing) == CoopActionActivity.LocalBusy,
            "Local player paused in GatheringPlayerChoice must remain LocalBusy.");

        // 4. Actively executing or immediately runnable teammate action must report TeammateBusy (preview).
        var allyExec = new TrackedActionSnapshot(ally1, TrackedActionState.Executing, TrackedActionType.CombatPlayPhaseOnly);
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: true, currentAction: allyExec, queueFronts: emptyQueues) == CoopActionActivity.TeammateBusy,
            "Actively executing teammate action must report TeammateBusy.");

        TrackedQueueFront[] allyQueuedRunnable =
        {
            new(me, false, TrackedActionState.None, TrackedActionType.None),
            new(ally2, false, TrackedActionState.ReadyToResumeExecuting, TrackedActionType.CombatPlayPhaseOnly),
        };
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: null, queueFronts: allyQueuedRunnable) == CoopActionActivity.TeammateBusy,
            "Runnable teammate action at front of queue must report TeammateBusy.");

        // 5. LocalBusy takes priority over TeammateBusy when local player also has a queued action.
        TrackedQueueFront[] bothQueued =
        {
            new(me, false, TrackedActionState.WaitingForExecution, TrackedActionType.CombatPlayPhaseOnly),
            new(ally1, false, TrackedActionState.Executing, TrackedActionType.CombatPlayPhaseOnly),
        };
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: true, currentAction: allyExec, queueFronts: bothQueued) == CoopActionActivity.LocalBusy,
            "Local queued action must take priority over TeammateBusy.");

        // 6. Executor mid-transition (IsRunning == true, current == null or non-Executing) reports LocalBusy.
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: true, currentAction: null, queueFronts: emptyQueues) == CoopActionActivity.LocalBusy,
            "Running executor between actions must report LocalBusy.");

        // 7. Non-runnable teammate actions (mismatched combat mode, paused queue, held hook) must not cause TeammateBusy.
        TrackedQueueFront[] allyNonRunnable =
        {
            new(ally1, false, TrackedActionState.WaitingForExecution, TrackedActionType.NonCombat),
            new(ally2, true, TrackedActionState.WaitingForExecution, TrackedActionType.CombatPlayPhaseOnly),
        };
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: false,
                executorIsRunning: false, currentAction: null, queueFronts: allyNonRunnable) == CoopActionActivity.Quiet,
            "Non-runnable teammate actions in combat must not trigger TeammateBusy.");

        TrackedQueueFront[] allyHeldHook =
        {
            new(ally1, false, TrackedActionState.WaitingForExecution, TrackedActionType.Combat, FrontIsHookAction: true),
        };
        Assert(ActionQueueActivityClassifier.Classify(
                isMultiplayer: true, localNetId: me, inCombat: true, isHoldingHookActions: true,
                executorIsRunning: false, currentAction: null, queueFronts: allyHeldHook) == CoopActionActivity.Quiet,
            "Held teammate hook action must not trigger TeammateBusy.");

        // 8. SelectionPrompt liveness: prune remote prompts, ended/swapped combat prompts, and canceled/finished context actions.
        Assert(ActionQueueActivityClassifier.IsPromptAlive(
                isTaskOpen: true, isLocalPlayer: true, sameCombatState: true,
                contextActionState: TrackedActionState.GatheringPlayerChoice),
            "Live local prompt in active combat must stay alive.");
        Assert(ActionQueueActivityClassifier.IsPromptAlive(
                isTaskOpen: true, isLocalPlayer: true, sameCombatState: true,
                contextActionState: null),
            "Live out-of-combat local prompt without action context must stay alive.");
        Assert(!ActionQueueActivityClassifier.IsPromptAlive(
                isTaskOpen: true, isLocalPlayer: false, sameCombatState: true,
                contextActionState: TrackedActionState.GatheringPlayerChoice),
            "Remote teammate prompt must be pruned.");
        Assert(!ActionQueueActivityClassifier.IsPromptAlive(
                isTaskOpen: true, isLocalPlayer: true, sameCombatState: false,
                contextActionState: TrackedActionState.GatheringPlayerChoice),
            "Local prompt from an ended/reloaded combat must be pruned.");
        Assert(!ActionQueueActivityClassifier.IsPromptAlive(
                isTaskOpen: true, isLocalPlayer: true, sameCombatState: true,
                contextActionState: TrackedActionState.Canceled),
            "Local prompt whose GameAction was Canceled (e.g. CombatEnded mid-SignalPlayerChoiceEnded) must be pruned.");
        Assert(!ActionQueueActivityClassifier.IsPromptAlive(
                isTaskOpen: true, isLocalPlayer: true, sameCombatState: true,
                contextActionState: TrackedActionState.Finished),
            "Local prompt whose GameAction already Finished must be pruned.");

        // 9. Co-op shared vote wait guard: once local seat has voted, suppress auto vote clicks (no map ping spam or A/B reselection),
        //    while still allowing unvoted initial vote, non-vote actions (e.g. potions on map), singleplayer, and manual step.
        Assert(ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote(
                isMultiplayer: true, isVoteAction: true, localSeatHasVoted: true, manualStepRequested: false),
            "Auto-play must wait quietly once the local seat has voted on a co-op map/event/treasure screen.");
        Assert(!ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote(
                isMultiplayer: true, isVoteAction: true, localSeatHasVoted: false, manualStepRequested: false),
            "Auto-play must cast the initial co-op vote when the local seat has not voted yet.");
        Assert(!ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote(
                isMultiplayer: true, isVoteAction: false, localSeatHasVoted: true, manualStepRequested: false),
            "Non-vote actions (e.g. out-of-combat potion use on map) must remain allowed after voting.");
        Assert(!ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote(
                isMultiplayer: true, isVoteAction: true, localSeatHasVoted: true, manualStepRequested: true),
            "Manual step (F7 / HUD click) must still allow changing or repeating a vote.");
        Assert(!ActionQueueActivityClassifier.ShouldWaitAfterLocalCoopVote(
                isMultiplayer: false, isVoteAction: true, localSeatHasVoted: true, manualStepRequested: false),
            "Singleplayer must never be suppressed by co-op vote wait guard.");
    }

    private static void ResidentInt8WeightMatrixTest()
    {
        var rng = new Random(42);
        var cases = new (int Tokens, int InDim, int OutDim, int OStart, int OEnd, bool WithBias, bool AddToOut)[]
        {
            (1, 7, 5, 0, 5, true, false),
            (7, 19, 11, 0, 11, true, false),
            (7, 19, 11, 2, 9, false, true),
            (12, 64, 32, 0, 32, true, false),
            (13, 384, 48, 7, 43, true, true),
        };

        foreach (var (nTokens, inDim, outDim, oStart, oEnd, withBias, addToOut) in cases)
        {
            float[] x = new float[nTokens * inDim];
            for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

            sbyte[] q = new sbyte[outDim * inDim];
            float[] scales = new float[outDim];
            float[] deq = new float[outDim * inDim];
            float[] bias = new float[outDim];
            for (int o = 0; o < outDim; o++)
            {
                scales[o] = (float)(0.005 + rng.NextDouble() * 0.05);
                bias[o] = (float)(rng.NextDouble() * 2.0 - 1.0);
                for (int k = 0; k < inDim; k++)
                {
                    sbyte qv = (sbyte)rng.Next(-127, 128);
                    q[o * inDim + k] = qv;
                    deq[o * inDim + k] = qv * scales[o];
                }
            }

            var wmInt8 = new WeightMatrix(q, scales);
            var wmFp32 = new WeightMatrix(deq);

            // 1. LinearInto (matrix-vector) parity
            float[] refVec = new float[outDim];
            float[] gotVec = new float[outDim];
            float[] gotFp32Vec = new float[outDim];
            TensorOps.LinearInto(x.AsSpan(0, inDim), deq, bias, refVec, inDim, outDim);
            TensorOps.LinearInto(x.AsSpan(0, inDim), wmInt8, bias, gotVec, inDim, outDim);
            TensorOps.LinearInto(x.AsSpan(0, inDim), wmFp32, bias, gotFp32Vec, inDim, outDim);
            for (int o = 0; o < outDim; o++)
            {
                float diff = MathF.Abs(refVec[o] - gotVec[o]);
                Assert(diff < 1e-4f, $"LinearInto int8 mismatch at ({inDim},{outDim})[{o}]: ref={refVec[o]} got={gotVec[o]} diff={diff}");
                Assert(MathF.Abs(refVec[o] - gotFp32Vec[o]) == 0f, "LinearInto WeightMatrix(float[]) must match float[] path exactly.");
            }

            // 2. LinearBatchRange parity (with oStart..oEnd slice, addToOutput, bias/no-bias)
            float[] refY = new float[nTokens * outDim];
            float[] gotY = new float[nTokens * outDim];
            for (int i = 0; i < refY.Length; i++)
            {
                float init = (float)(rng.NextDouble() * 2.0 - 1.0);
                refY[i] = init;
                gotY[i] = init;
            }
            ReadOnlySpan<float> biasSpan = withBias ? bias : ReadOnlySpan<float>.Empty;
            TensorOps.LinearBatchRange(x, inDim, deq, biasSpan, refY, outDim, nTokens, inDim, oStart, oEnd, addToOut);
            TensorOps.LinearBatchRange(x, inDim, wmInt8, biasSpan, gotY, outDim, nTokens, inDim, oStart, oEnd, addToOut);
            for (int i = 0; i < refY.Length; i++)
            {
                float diff = MathF.Abs(refY[i] - gotY[i]);
                Assert(diff < 1e-4f, $"LinearBatchRange int8 mismatch at ({nTokens},{inDim},{outDim})[{i}]: ref={refY[i]} got={gotY[i]} diff={diff}");
            }
        }
    }
}
