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

        // Simulate A -> B -> A loop and verify cycle-ban on B's returning action.
        int act1 = ActionSpace.SelectOption(1);
        dedup.RecordDispatched(hashB, act1, 2100);
        dedup.ObserveState(stateA, out ulong hashA2);
        Assert(hashA2 == hashA, "Returning to identical state must match original hash.");
        var bannedFromB = dedup.GetCycleBannedActions(hashB);
        Assert(bannedFromB != null && bannedFromB.Contains(act1),
            "Returning to a previously seen non-combat state must ban the cycling action.");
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
        string tempDir = Path.Combine(Path.GetTempPath(), $"sts2rl_model_test_{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string modelsDir = Path.Combine(tempDir, "models");
            Directory.CreateDirectory(modelsDir);
            string defaultModel = Path.Combine(tempDir, "model.s2m");
            string ironcladModel = Path.Combine(modelsDir, "IRONCLAD.s2m");
            string silentModel = Path.Combine(modelsDir, "SILENT.s2m");
            File.WriteAllBytes(defaultModel, [1]);
            File.WriteAllBytes(ironcladModel, [2]);
            File.WriteAllBytes(silentModel, [3]);

            var (icPath, icTag) = CharacterModelResolver.Resolve(tempDir, "IRONCLAD");
            Assert(string.Equals(icPath, ironcladModel, StringComparison.OrdinalIgnoreCase) && icTag == "IRONCLAD.s2m",
                "Exact per-character model must be selected first.");

            var (siPath, siTag) = CharacterModelResolver.Resolve(tempDir, "CHARACTER.THE_SILENT");
            Assert(string.Equals(siPath, silentModel, StringComparison.OrdinalIgnoreCase) && siTag == "SILENT.s2m",
                "Prefixed CHARACTER.THE_SILENT key must resolve to SILENT.s2m.");

            var (fbPath, fbTag) = CharacterModelResolver.Resolve(tempDir, "DEFECT");
            Assert(string.Equals(fbPath, defaultModel, StringComparison.OrdinalIgnoreCase) && fbTag == "model.s2m",
                "Missing character-specific model must fall back to model.s2m.");
        }
        finally
        {
            if (Directory.Exists(tempDir))
            {
                Directory.Delete(tempDir, recursive: true);
            }
        }
    }

    private static MapNodeToken Node(byte col, byte row, MapNodeKind kind, byte visited) => new()
    {
        Col = col,
        Row = row,
        Kind = kind,
        Visited = visited
    };

}
