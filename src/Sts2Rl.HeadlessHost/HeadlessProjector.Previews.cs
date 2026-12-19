using System;
using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Runs.History;
using SpireHost.Driver;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.Contracts.Vocab;

using Sts2Rl.SharedProjection;

namespace Sts2Rl.HeadlessHost;

internal sealed partial class HeadlessProjector
{
    private static (int PassiveDamage, byte PassiveLethal) ComputeEnemyPassiveDamage(Creature enemy)
    {
        int poison = Math.Max(0, enemy.GetPowerAmount<PoisonPower>());
        int doom = Math.Max(0, enemy.GetPowerAmount<DoomPower>());
        int passiveDmg = poison;
        bool lethal = enemy.CurrentHp > 0 && (poison >= enemy.CurrentHp || doom >= enemy.CurrentHp);
        return (passiveDmg, lethal ? (byte)1 : (byte)0);
    }

    private struct ForecastCandidate
    {
        public MoveState Move;
        public double Prob;
    }

    /// <summary>
    /// Strict fair-play read-only walk of the monster's public move graph (mirrors SpireHost ObsEncoder.Forecast):
    /// enumerates positive-weight random branches without touching RNG or mutating state, and returns zeros
    /// whenever the current displayed intent is Hidden/Unknown.
    /// </summary>
    private static (int ForecastDamage, byte ForecastAttackPct, byte ForecastBuffPct, byte ForecastDebuffPct)
        ComputeEnemyPatternForecast(Creature enemy, CombatState combatState)
    {
        try
        {
            MonsterModel? monster = enemy.Monster;
            MonsterMoveStateMachine? m = monster?.MoveStateMachine;
            MoveState? s0 = monster?.NextMove;
            if (monster == null || m == null || s0 == null)
            {
                return (0, 0, 0, 0);
            }
            IReadOnlyList<AbstractIntent> shown = s0.Intents;
            for (int i = 0; i < shown.Count; i++)
            {
                if (shown[i] is HiddenIntent || shown[i].IntentType is IntentType.Hidden or IntentType.Unknown)
                {
                    return (0, 0, 0, 0);
                }
            }

            bool perf0 = !(monster.SpawnedThisTurn && combatState.CurrentSide == CombatSide.Enemy);
            bool first0 = m._performedFirstMove || perf0;
            bool canLeave = !s0.MustPerformOnceBeforeTransitioning || perf0;

            var cands = new List<ForecastCandidate>(4);
            if (!canLeave || !first0)
            {
                cands.Add(new ForecastCandidate { Move = s0, Prob = 1.0 });
            }
            else
            {
                string? followId = s0.FollowUpState?.Id ?? s0.FollowUpStateId;
                if (followId == null)
                {
                    return (0, 0, 0, 0);
                }
                var logCopy = new List<MonsterState>(m.StateLog);
                WalkForecastGraph(m, followId, logCopy, 1.0, 0, cands);
            }

            if (cands.Count == 0)
            {
                return (0, 0, 0, 0);
            }

            double totalProb = 0.0;
            for (int i = 0; i < cands.Count; i++) totalProb += cands[i].Prob;
            if (totalProb <= 1e-9)
            {
                return (0, 0, 0, 0);
            }

            double expDmg = 0.0;
            double atkProb = 0.0;
            double buffProb = 0.0;
            double debuffProb = 0.0;

            for (int i = 0; i < cands.Count; i++)
            {
                double p = cands[i].Prob / totalProb;
                IReadOnlyList<AbstractIntent> intents = cands[i].Move.Intents;
                int moveDmg = 0;
                bool hasAtk = false, hasBuff = false, hasDebuff = false;
                for (int k = 0; k < intents.Count; k++)
                {
                    AbstractIntent intent = intents[k];
                    switch (intent.IntentType)
                    {
                        case IntentType.Attack:
                        case IntentType.DeathBlow:
                            hasAtk = true;
                            if (intent is AttackIntent ai)
                            {
                                int single = Math.Max(0, ai.GetSingleDamage(combatState.Allies, enemy));
                                int reps = Math.Max(1, ai.Repeats);
                                moveDmg += single * reps;
                            }
                            break;
                        case IntentType.Defend:
                        case IntentType.Buff:
                        case IntentType.Heal:
                            hasBuff = true;
                            break;
                        case IntentType.Debuff:
                        case IntentType.CardDebuff:
                        case IntentType.StatusCard:
                        case IntentType.Summon:
                            hasDebuff = true;
                            break;
                    }
                }
                expDmg += p * moveDmg;
                if (hasAtk) atkProb += p;
                if (hasBuff) buffProb += p;
                if (hasDebuff) debuffProb += p;
            }

            return (
                Math.Max(0, (int)Math.Round(expDmg)),
                (byte)Math.Clamp((int)Math.Round(atkProb * 100.0), 0, 100),
                (byte)Math.Clamp((int)Math.Round(buffProb * 100.0), 0, 100),
                (byte)Math.Clamp((int)Math.Round(debuffProb * 100.0), 0, 100)
            );
        }
        catch
        {
            return (0, 0, 0, 0);
        }
    }

    private static void WalkForecastGraph(
        MonsterMoveStateMachine m,
        string id,
        List<MonsterState> log,
        double p,
        int depth,
        List<ForecastCandidate> into)
    {
        if (depth >= 16 || p <= 1e-9) return;
        if (!string.IsNullOrEmpty(id) && !m.States.ContainsKey(id)) return;
        MonsterState state = string.IsNullOrEmpty(id) ? m._initialState : m.States[id];
        switch (state)
        {
            case MoveState move:
                for (int i = 0; i < into.Count; i++)
                {
                    if (ReferenceEquals(into[i].Move, move))
                    {
                        into[i] = new ForecastCandidate { Move = move, Prob = into[i].Prob + p };
                        return;
                    }
                }
                into.Add(new ForecastCandidate { Move = move, Prob = p });
                return;
            case ConditionalBranchState cond:
                foreach (ConditionalBranchState.ConditionalBranch b in cond.States)
                {
                    if (b.Evaluate() > 0f)
                    {
                        WalkForecastGraph(m, b.id, log, p, depth + 1, into);
                        return;
                    }
                }
                return;
            case RandomBranchState rnd:
            {
                List<RandomBranchState.StateWeight> branches = rnd.States;
                if (branches.Count == 0) return;
                double sum = 0.0;
                for (int i = 0; i < branches.Count; i++)
                {
                    sum += EvaluateForecastWeight(m, branches[i], log);
                }
                if (sum <= 0.0)
                {
                    WalkForecastGraph(m, branches[0].stateId, log, p, depth + 1, into);
                    return;
                }
                for (int i = 0; i < branches.Count; i++)
                {
                    float w = EvaluateForecastWeight(m, branches[i], log);
                    if (w > 0f)
                    {
                        WalkForecastGraph(m, branches[i].stateId, log, p * (w / sum), depth + 1, into);
                    }
                }
                return;
            }
        }
    }

    private static float EvaluateForecastWeight(MonsterMoveStateMachine m, RandomBranchState.StateWeight sw, List<MonsterState> log)
    {
        float mult = 1f;
        if (sw.repeatType.Equals(MoveRepeatType.UseOnlyOnce))
        {
            if (m.States.TryGetValue(sw.stateId, out MonsterState? item) && log.Contains(item))
            {
                mult = 0f;
            }
        }
        else if (!sw.repeatType.Equals(MoveRepeatType.CanRepeatForever))
        {
            int maxTimes = sw.repeatType.Equals(MoveRepeatType.CannotRepeat) ? 1 : sw.maxTimes;
            mult = log.Count < maxTimes ? 1f : 0f;
            int idx = 0;
            while (log.Count >= maxTimes && idx < maxTimes && log.Count - idx > 0)
            {
                if (!m.States.TryGetValue(sw.stateId, out MonsterState? st) || log[log.Count - 1 - idx] != st)
                {
                    mult = 1f;
                    break;
                }
                idx++;
            }
        }
        if (sw.cooldown > 0)
        {
            int seen = 0;
            for (int i = log.Count - 1; i >= 0 && seen < sw.cooldown; i--)
            {
                if (!log[i].IsMove) continue;
                if (log[i].Id == sw.stateId) return 0f;
                seen++;
            }
        }
        return mult * sw.GetWeight();
    }

    private static List<HandTargetPreview> ComputeHandTargetPreviews(
        PlayerCombatState pcs,
        List<CardToken> handTokens,
        List<Creature> enemies)
    {
        var previews = new List<HandTargetPreview>();
        int handCount = Math.Min(pcs.Hand.Cards.Count, Math.Min(handTokens.Count, ObservationLimits.MaxHandCards));
        int enemyCount = Math.Min(enemies.Count, ObservationLimits.MaxEnemies);
        if (handCount == 0 || enemyCount == 0) return previews;

        for (int hi = 0; hi < handCount; hi++)
        {
            if (handTokens[hi].Playable != 1) continue;
            CardModel card = pcs.Hand.Cards[hi];
            if (!card.DynamicVars.TryGetValue("Damage", out DynamicVar? dmgVar)) continue;
            int hits = 1;
            if (card.DynamicVars.TryGetValue("Repeat", out DynamicVar? repVar))
            {
                hits = Math.Max(1, (int)repVar.PreviewValue);
            }
            decimal saved = dmgVar.PreviewValue;
            try
            {
                for (int ei = 0; ei < enemyCount; ei++)
                {
                    if (previews.Count >= ObservationLimits.MaxTargetPreviews) break;
                    Creature enemy = enemies[ei];
                    if (enemy.CurrentHp <= 0) continue;
                    card.UpdateDynamicVarPreview(CardPreviewMode.Normal, enemy, card.DynamicVars);
                    int perHit = Math.Max(0, (int)dmgVar.PreviewValue);
                    int totalDmg = perHit * hits;
                    if (totalDmg <= 0) continue;
                    int effHp = enemy.CurrentHp + Math.Max(0, enemy.Block);
                    previews.Add(new HandTargetPreview
                    {
                        HandSlot = (byte)hi,
                        EnemySlot = (byte)ei,
                        Damage = totalDmg,
                        Lethal = totalDmg >= effHp ? (byte)1 : (byte)0
                    });
                }
            }
            catch
            {
                // Keep projection resilient on exotic dynamic cards.
            }
            finally
            {
                dmgVar.PreviewValue = saved;
            }
        }
        return previews;
    }

    private static (sbyte CostDelta, short DamageDelta, short BlockDelta) ComputeUpgradePreviewDeltas(CardModel card)
    {
        if (!card.IsUpgradable || card.CardScope == null) return (0, 0, 0);
        try
        {
            int curCost = card.EnergyCost.CostsX ? 0 : card.EnergyCost.GetAmountToSpend();
            int curDmg = card.DynamicVars.TryGetValue("Damage", out DynamicVar? cd) ? (int)cd.BaseValue : 0;
            int curBlk = card.DynamicVars.TryGetValue("Block", out DynamicVar? cb) ? (int)cb.BaseValue : 0;
            CardModel clone = card.CardScope.CloneCard(card);
            clone.UpgradeInternal();
            int upgCost = clone.EnergyCost.CostsX ? 0 : clone.EnergyCost.GetAmountToSpend();
            int upgDmg = clone.DynamicVars.TryGetValue("Damage", out DynamicVar? ud) ? (int)ud.BaseValue : 0;
            int upgBlk = clone.DynamicVars.TryGetValue("Block", out DynamicVar? ub) ? (int)ub.BaseValue : 0;
            return (
                (sbyte)Math.Clamp(upgCost - curCost, sbyte.MinValue, sbyte.MaxValue),
                (short)Math.Clamp(upgDmg - curDmg, short.MinValue, short.MaxValue),
                (short)Math.Clamp(upgBlk - curBlk, short.MinValue, short.MaxValue)
            );
        }
        catch
        {
            return (0, 0, 0);
        }
    }

}
