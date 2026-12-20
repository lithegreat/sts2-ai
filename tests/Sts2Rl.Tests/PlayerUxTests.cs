using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Text.Json;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Seeding;
using Sts2Rl.Contracts.Vocab;
using Sts2Rl.Inference;

namespace Sts2Rl.Tests;

internal static partial class Program
{
    private static void PlayerUxGuardRules()
    {
        // 1. Pointless potion discard in combat must be blocked while keeping legal alternatives.
        var combatObs = FixtureFactory.CreateVisibleBase();
        var combatMask = ActionSpace.BuildActionMask(combatObs);
        int discardAct = ActionSpace.DiscardPotion(0);
        int endTurnAct = ActionSpace.EndTurnOrConfirm;
        Assert(combatMask[discardAct] && combatMask[endTurnAct], "Combat fixture should allow discard and end turn.");

        var rawProbs = new float[ActionSpace.ActionCount];
        rawProbs[discardAct] = 0.80f;
        rawProbs[endTurnAct] = 0.20f;
        var raw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = rawProbs,
            Value = 0.5f,
            BestAction = discardAct
        };
        var guarded = PlayerUxGuard.Apply(combatObs, raw, combatMask);
        Assert(guarded.WasOverridden && guarded.BestAction == endTurnAct && guarded.Probabilities[discardAct] == 0f,
            "UXGuard must block pointless potion discard in combat.");

        // 2. On NRewardsScreen (has Proceed/CardReward), claim free Relic/Gold before CardReward or Proceed.
        var rewardObs = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.Reward, TotalFloor = 3 },
            Player = new PlayerState { CharacterId = 2, Hp = 60, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardReward, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.RelicReward, EntityId = 42, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 }
                ]
            }
        };
        var rewardMask = ActionSpace.BuildActionMask(rewardObs);
        int cardOpt = ActionSpace.SelectOption(0);
        int relicOpt = ActionSpace.SelectOption(1);
        int proceedOpt = ActionSpace.SelectOption(2);
        var rewardProbs = new float[ActionSpace.ActionCount];
        rewardProbs[cardOpt] = 0.50f;
        rewardProbs[proceedOpt] = 0.35f;
        rewardProbs[relicOpt] = 0.15f;
        var rewardRaw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = rewardProbs,
            Value = 1.0f,
            BestAction = cardOpt
        };
        var rewardGuarded = PlayerUxGuard.Apply(rewardObs, rewardRaw, rewardMask);
        Assert(rewardGuarded.WasOverridden && rewardGuarded.BestAction == relicOpt,
            "UXGuard must prioritize free Relic/Gold over CardReward and Proceed on reward lists.");

        // 3. On standalone Boss/Relic choice screen (only RelicReward + Skip), Skip stays legal.
        var relicChoiceObs = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.Reward, TotalFloor = 17 },
            Player = new PlayerState { CharacterId = 2, Hp = 60, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.RelicReward, EntityId = 42, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.Skip, Enabled = 1 }
                ]
            }
        };
        var relicChoiceMask = ActionSpace.BuildActionMask(relicChoiceObs);
        int skipOpt = ActionSpace.SelectOption(1);
        var relicChoiceProbs = new float[ActionSpace.ActionCount];
        relicChoiceProbs[ActionSpace.SelectOption(0)] = 0.25f;
        relicChoiceProbs[skipOpt] = 0.75f;
        var relicChoiceRaw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = relicChoiceProbs,
            Value = 0.0f,
            BestAction = skipOpt
        };
        var relicChoiceGuarded = PlayerUxGuard.Apply(relicChoiceObs, relicChoiceRaw, relicChoiceMask);
        Assert(!relicChoiceGuarded.WasOverridden && relicChoiceGuarded.BestAction == skipOpt,
            "Standalone relic selection screen must keep Skip legal.");

        // 4. Full potion slots on Reward screen with PotionReward must allow DiscardPotion.
        var swapObs = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.Reward, TotalFloor = 5 },
            Player = new PlayerState
            {
                CharacterId = 2,
                Hp = 60,
                MaxHp = 80,
                PotionSlots =
                [
                    new PotionToken { PotionId = 10, Discardable = 1 },
                    new PotionToken { PotionId = 11, Discardable = 1 }
                ]
            },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.PotionReward, EntityId = 12, Enabled = 0 },
                    new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 }
                ]
            }
        };
        var swapMask = ActionSpace.BuildActionMask(swapObs);
        var swapProbs = new float[ActionSpace.ActionCount];
        swapProbs[ActionSpace.DiscardPotion(0)] = 0.90f;
        swapProbs[ActionSpace.SelectOption(1)] = 0.10f;
        var swapRaw = new InferenceResult
        {
            Logits = new float[ActionSpace.ActionCount],
            Probabilities = swapProbs,
            Value = 0.0f,
            BestAction = ActionSpace.DiscardPotion(0)
        };
        var swapGuarded = PlayerUxGuard.Apply(swapObs, swapRaw, swapMask);
        Assert(!swapGuarded.WasOverridden && swapGuarded.BestAction == ActionSpace.DiscardPotion(0),
            "UXGuard must allow discarding a potion when slots are full and a potion is offered.");
    }

    private static void PlayerActionDeduplicatorTest()
    {
        var dedup = new ActionDeduplicator(cooldownMs: 1500, cycleWindow: 6);
        var stateA = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.CardSelect, TotalFloor = 4, SelectMin = 2, SelectMax = 2, SelectedCount = 0 },
            Player = new PlayerState { CharacterId = 2, Hp = 70, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 1 }
                ]
            }
        };

        dedup.ObserveState(stateA, out ulong hashA);
        int act0 = ActionSpace.SelectOption(0);
        Assert(!dedup.ShouldSuppressDuplicate(hashA, act0, 100), "First dispatch must not be suppressed.");
        dedup.RecordDispatched(hashA, act0, 100);
        Assert(dedup.ShouldSuppressDuplicate(hashA, act0, 500), "Duplicate dispatch on identical untransitioned frame must be suppressed.");
        Assert(!dedup.ShouldSuppressDuplicate(hashA, act0, 1700), "Suppression must expire after cooldown.");

        // Legitimate second selection of identical card advances SelectedCount -> different hash, immediately allowed.
        var stateB = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.CardSelect, TotalFloor = 4, SelectMin = 2, SelectMax = 2, SelectedCount = 1 },
            Player = new PlayerState { CharacterId = 2, Hp = 70, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 0 },
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 1 }
                ]
            }
        };
        dedup.RecordDispatched(hashA, act0, 2000);
        bool advanced = dedup.ObserveState(stateB, out ulong hashB);
        Assert(advanced && hashB != hashA, "Incrementing SelectedCount must produce a distinct state signature.");
        Assert(!dedup.ShouldSuppressDuplicate(hashB, ActionSpace.SelectOption(1), 2050),
            "Progressed state must allow immediate next selection.");

        // Simulate A -> B -> A loop (including cross-screen Reward -> CardSelect -> Reward)
        // and verify cycle-ban on A's loop-entry action so we proceed instead of bouncing back and forth.
        int act1 = ActionSpace.SelectOption(1);
        dedup.RecordDispatched(hashB, act1, 2100);
        dedup.ObserveState(stateA, out ulong hashA2);
        Assert(hashA2 == hashA, "Returning to identical state must match original hash.");
        var bannedFromA = dedup.GetCycleBannedActions(hashA);
        Assert(bannedFromA != null && bannedFromA.Contains(act0),
            "Returning to a previously seen non-combat state must ban the action that left A and looped back.");

        // Cross-screen ping-pong: Reward (open card reward) -> CardSelect (skip) -> Reward must ban open-card-reward.
        dedup.Reset();
        var rewardState = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.Reward, TotalFloor = 6 },
            Player = new PlayerState { CharacterId = 2, Hp = 60, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardReward, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.Proceed, Enabled = 1 }
                ]
            }
        };
        var cardRewardState = new ObservationSnapshot
        {
            Summary = new SummaryState { ScreenKind = ScreenKind.CardSelect, TotalFloor = 6 },
            Player = new PlayerState { CharacterId = 2, Hp = 60, MaxHp = 80 },
            Choices = new ChoiceState
            {
                Options =
                [
                    new OptionToken { OptionKind = OptionKind.CardSelectChoice, EntityId = 10, Enabled = 1 },
                    new OptionToken { OptionKind = OptionKind.Skip, Enabled = 1 }
                ]
            }
        };
        int openCardAct = ActionSpace.SelectOption(0);
        int skipCardAct = ActionSpace.SelectOption(1);
        dedup.ObserveState(rewardState, out ulong rewHash);
        dedup.RecordDispatched(rewHash, openCardAct, 3000);
        dedup.ObserveState(cardRewardState, out ulong crHash);
        dedup.RecordDispatched(crHash, skipCardAct, 3200);
        dedup.ObserveState(rewardState, out ulong rewHashBack);
        Assert(rewHashBack == rewHash, "Returned reward frame must match original reward hash.");
        var bannedOnReward = dedup.GetCycleBannedActions(rewHash);
        Assert(bannedOnReward != null && bannedOnReward.Contains(openCardAct),
            "Cross-screen Reward -> CardReward -> Skip -> Reward loop must ban re-opening the skipped CardReward.");

        // SpireNetCycleGuard regression: polled Reward -> Open CardReward -> CardReward -> Skip -> Reward.
        var spireGuard = new Sts2Rl.Inference.SpireNet.SpireNetCycleGuard();
        var room = new Sts2Rl.Inference.SpireNet.SpireNetRoomKey(1, 0, 6, 3, 2, 1);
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
        var files = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "model.s2m",
            "models/IRONCLAD.s2m",
            "models/SILENT.s2m"
        };

        var (icPath, icTag) = CharacterModelResolver.Resolve(files.Contains, "IRONCLAD");
        Assert(string.Equals(icPath, "models/IRONCLAD.s2m", StringComparison.OrdinalIgnoreCase) && icTag == "IRONCLAD.s2m",
            "Exact per-character model must be selected first.");

        var (siPath, siTag) = CharacterModelResolver.Resolve(files.Contains, "CHARACTER.THE_SILENT");
        Assert(string.Equals(siPath, "models/SILENT.s2m", StringComparison.OrdinalIgnoreCase) && siTag == "SILENT.s2m",
            "Prefixed CHARACTER.THE_SILENT key must resolve to SILENT.s2m.");

        var (fbPath, fbTag) = CharacterModelResolver.Resolve(files.Contains, "DEFECT");
        Assert(string.Equals(fbPath, "model.s2m", StringComparison.OrdinalIgnoreCase) && fbTag == "model.s2m",
            "Missing character-specific model must fall back to model.s2m.");

        var snmFiles = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "models/IRONCLAD.snm",
            "spirenet.snm"
        };
        var (snmIcPath, snmIcTag) = CharacterModelResolver.ResolveSnm(snmFiles.Contains, "CHARACTER.IRONCLAD");
        Assert(string.Equals(snmIcPath, "models/IRONCLAD.snm", StringComparison.OrdinalIgnoreCase) && snmIcTag == "IRONCLAD.snm",
            "Per-character .snm model must be selected first.");
        var (snmFbPath, snmFbTag) = CharacterModelResolver.ResolveSnm(snmFiles.Contains, "SILENT");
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

        // 3. Pure JSON preferences round-trip & corruption resilience (ModStorage compatible).
        var saved = new HudPreferences
        {
            HasCustomPosition = true,
            PosX = 412.5f,
            PosY = 96.25f,
            Collapsed = true,
            OpacityLevel = 5, // normalizes mod 3 -> 2
            ShowFloatingBadges = false,
            DelayPresetIndex = -1 // normalizes wrap-around -> last preset (2.50s)
        };
        string json = HudPreferencesCodec.Serialize(saved);
        HudPreferences loaded = HudPreferencesCodec.Deserialize(json);
        Assert(loaded.HasCustomPosition
            && MathF.Abs(loaded.PosX - 412.5f) < 0.01f
            && MathF.Abs(loaded.PosY - 96.25f) < 0.01f
            && loaded.Collapsed
            && loaded.OpacityLevel == 2
            && !loaded.ShowFloatingBadges
            && loaded.DelayPresetIndex == HudPreferences.DelayPresets.Length - 1
            && MathF.Abs(HudPreferences.GetDelaySeconds(loaded.DelayPresetIndex) - 2.50f) < 0.001f,
            "Loaded HUD preferences must round-trip accurately with normalized opacity & delay preset.");

        HudPreferences fallback = HudPreferencesCodec.Deserialize("{ invalid json");
        Assert(!fallback.HasCustomPosition
            && !fallback.Collapsed
            && fallback.ShowFloatingBadges
            && fallback.OpacityLevel == 0
            && fallback.DelayPresetIndex == HudPreferences.DefaultDelayPresetIndex,
            "Corrupted HUD preferences JSON must fall back safely to defaults.");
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

    private static void CoopYieldGuardTest()
    {
        var guard = new CoopYieldGuard(minTeammateProb: 0.20f, endTurnYieldMinProb: 0.25f, leadRatio: 1.15f, timeoutMs: 6500);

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

        // 2. Still waiting at +3000ms (remaining 3500ms).
        CoopYieldDecision r2 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xAAA1UL, turnKey: 1, nowMs: 4000);
        Assert(r2.ShouldYield && r2.RemainingWaitMs == 3500, "Must keep waiting until timeout expires.");

        // 3. Timeout expires at +6500ms -> release AI to play local card and remember timed-out state hash.
        CoopYieldDecision r3 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xAAA1UL, turnKey: 1, nowMs: 7500);
        Assert(!r3.ShouldYield && r3.TimedOut && r3.LocalBestAction == 0,
            "Must release auto-play after timeout so AFK teammate never deadlocks.");
        CoopYieldDecision r4 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xAAA1UL, turnKey: 1, nowMs: 7800);
        Assert(!r4.ShouldYield && r4.TimedOut, "Must not re-enter yield loop for an already timed-out state.");

        // 4. Premature EndTurn guard: local best is EndTurn (0.45), active ally has playable card (0.35) -> yield!
        float[] probsEndTurn = { 0.20f, 0.45f, 0.35f };
        CoopYieldDecision r5 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsEndTurn, stateHash: 0xBBB2UL, turnKey: 1, nowMs: 9000);
        Assert(r5.ShouldYield && r5.LocalBestAction == 1 && r5.TeammateActionIndex == 2,
            "Must yield before local EndTurn when an active ally still has high-priority playable buff/support.");

        // 5. Local best leads cleanly (0.70 vs ally 0.25) -> do NOT yield, play immediately.
        float[] probsLocalLead = { 0.70f, 0.05f, 0.25f };
        CoopYieldDecision r6 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsLocalLead, stateHash: 0xCCC3UL, turnKey: 1, nowMs: 10000);
        Assert(!r6.ShouldYield && r6.LocalBestAction == 0, "Must play immediately when local card leads.");

        // 6. Disabling yield via Guard toggle immediately bypasses yield while still filtering local actions.
        CoopYieldDecision r7 = guard.Evaluate(0, seats, isEndTurn, isYieldable, probsYield, stateHash: 0xDDD4UL, turnKey: 2, nowMs: 11000, yieldEnabled: false);
        Assert(!r7.ShouldYield && r7.LocalBestAction == 0 && r7.LocalProbabilities[2] == 0f,
            "Disabling yield must never pause auto-play while still keeping actions local-only.");
    }

    private static MapNodeToken Node(byte col, byte row, MapNodeKind kind, byte visited) => new()
    {
        Col = col,
        Row = row,
        Kind = kind,
        Visited = visited
    };

}
