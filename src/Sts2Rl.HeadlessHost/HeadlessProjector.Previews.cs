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
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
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
