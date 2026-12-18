using System;
using System.Collections.Generic;
using Godot;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using Sts2Rl.Contracts.Observation;
using Sts2Rl.GameCore;

namespace Sts2AiAutoPlay;

public readonly record struct AnchorRecommendation(Control Anchor, float Probability, bool IsTop, string Label);

/// <summary>
/// Maps canonical protocol v2 action IDs (0..538) to human-readable labels and
/// on-screen Godot UI controls for the AI Advisor probability overlay.
/// </summary>
public static class ActionFormatter
{
    public static string FormatAction(ProjectedDecisionState state, int actionId)
    {
        if (actionId == ActionSpace.EndTurnOrConfirm)
        {
            return state.Snapshot.Summary.ScreenKind == ScreenKind.Combat
                ? "End Turn"
                : "Confirm";
        }

        if (actionId >= ActionSpace.PlayCardStart &&
            actionId < ActionSpace.PlayCardStart + ActionSpace.PlayCardSpan)
        {
            int offset = actionId - ActionSpace.PlayCardStart;
            int handSlot = offset / ActionSpace.TargetSlots;
            int targetSlot = offset % ActionSpace.TargetSlots;
            string cardName = handSlot < state.HandCards.Count
                ? FormatCardName(state.HandCards[handSlot])
                : $"Card#{handSlot}";
            string target = FormatTarget(state, targetSlot);
            return string.IsNullOrEmpty(target) ? $"Play {cardName}" : $"Play {cardName} -> {target}";
        }

        if (actionId >= ActionSpace.UsePotionStart &&
            actionId < ActionSpace.UsePotionStart + ActionSpace.UsePotionSpan)
        {
            int offset = actionId - ActionSpace.UsePotionStart;
            int potionSlot = offset / ActionSpace.TargetSlots;
            int targetSlot = offset % ActionSpace.TargetSlots;
            PotionModel? potion = potionSlot < state.PotionSlots.Count ? state.PotionSlots[potionSlot] : null;
            string pName = LocalizedTextHelper.FormatPotion(potion, $"Potion#{potionSlot}");
            string target = FormatTarget(state, targetSlot);
            return string.IsNullOrEmpty(target) ? $"Use {pName}" : $"Use {pName} -> {target}";
        }

        if (actionId >= ActionSpace.DiscardPotionStart &&
            actionId < ActionSpace.DiscardPotionStart + ActionSpace.DiscardPotionSpan)
        {
            int potionSlot = actionId - ActionSpace.DiscardPotionStart;
            PotionModel? potion = potionSlot < state.PotionSlots.Count ? state.PotionSlots[potionSlot] : null;
            return $"Discard {LocalizedTextHelper.FormatPotion(potion, $"Potion#{potionSlot}")}";
        }

        if (actionId >= ActionSpace.SelectOptionStart &&
            actionId < ActionSpace.SelectOptionStart + ActionSpace.SelectOptionSpan)
        {
            int optSlot = actionId - ActionSpace.SelectOptionStart;
            return optSlot < state.Options.Count
                ? state.Options[optSlot].Label
                : $"Option#{optSlot}";
        }

        return $"Action#{actionId}";
    }

    public static List<AnchorRecommendation> CollectAnchorBadges(
        ProjectedDecisionState state,
        float[] probabilities,
        int bestAction)
    {
        var badges = new List<AnchorRecommendation>();

        // 1. Aggregate probabilities per OptionBinding.UiAnchor (Map, Rewards, Shop, Events, Rest, CardSelect).
        int bestOptionSlot = (bestAction >= ActionSpace.SelectOptionStart &&
            bestAction < ActionSpace.SelectOptionStart + ActionSpace.SelectOptionSpan)
            ? bestAction - ActionSpace.SelectOptionStart
            : -1;

        for (int i = 0; i < state.Options.Count && i < ActionSpace.SelectOptionSlots; i++)
        {
            float prob = probabilities[ActionSpace.SelectOption(i)];
            if (prob < 0.01f)
            {
                continue;
            }
            Control? anchor = state.Options[i].UiAnchor;
            if (anchor == null || !GodotObject.IsInstanceValid(anchor) || !anchor.IsVisibleInTree())
            {
                continue;
            }
            badges.Add(new AnchorRecommendation(anchor, prob, i == bestOptionSlot, state.Options[i].Label));
        }

        // 2. Aggregate PlayCard probabilities per hand card holder in combat.
        NPlayerHand? hand = NPlayerHand.Instance;
        if (state.Snapshot.Summary.ScreenKind == ScreenKind.Combat &&
            hand != null && GodotObject.IsInstanceValid(hand))
        {
            int bestHandSlot = (bestAction >= ActionSpace.PlayCardStart &&
                bestAction < ActionSpace.PlayCardStart + ActionSpace.PlayCardSpan)
                ? (bestAction - ActionSpace.PlayCardStart) / ActionSpace.TargetSlots
                : -1;

            var cardToHolder = new Dictionary<CardModel, NHandCardHolder>();
            foreach (NHandCardHolder holder in hand.ActiveHolders)
            {
                if (holder.CardModel != null && GodotObject.IsInstanceValid(holder) && holder.IsVisibleInTree())
                {
                    cardToHolder[holder.CardModel] = holder;
                }
            }

            for (int hi = 0; hi < state.HandCards.Count && hi < ActionSpace.HandSlots; hi++)
            {
                float cardProb = 0f;
                int baseAction = ActionSpace.PlayCardStart + hi * ActionSpace.TargetSlots;
                for (int t = 0; t < ActionSpace.TargetSlots; t++)
                {
                    cardProb += probabilities[baseAction + t];
                }
                if (cardProb < 0.01f)
                {
                    continue;
                }
                if (cardToHolder.TryGetValue(state.HandCards[hi], out NHandCardHolder? holder))
                {
                    badges.Add(new AnchorRecommendation(
                        holder,
                        cardProb,
                        hi == bestHandSlot,
                        FormatCardName(state.HandCards[hi])));
                }
            }
        }

        return badges;
    }

    private static string FormatCardName(CardModel card)
    {
        return LocalizedTextHelper.FormatCard(card, card.Id.Entry);
    }

    private static string FormatTarget(ProjectedDecisionState state, int targetSlot)
    {
        if (targetSlot == 0)
        {
            return string.Empty;
        }
        if (targetSlot >= ActionSpace.EnemyTargetStart &&
            targetSlot < ActionSpace.AllyTargetStart)
        {
            int enemyIdx = targetSlot - ActionSpace.EnemyTargetStart;
            if (enemyIdx < state.Enemies.Count)
            {
                Creature enemy = state.Enemies[enemyIdx];
                return LocalizedTextHelper.FormatMonster(enemy.Monster, $"Enemy#{enemyIdx + 1}");
            }
            return $"Enemy#{enemyIdx + 1}";
        }
        int allyIdx = targetSlot - ActionSpace.AllyTargetStart;
        if (allyIdx >= 0 && allyIdx < state.Allies.Count)
        {
            Creature ally = state.Allies[allyIdx];
            return ally.Player != null
                ? $"Ally:{LocalizedTextHelper.FormatCharacter(ally.Player.Character, ally.Player.Character.Id.Entry)}"
                : LocalizedTextHelper.FormatMonster(ally.Monster, $"Ally#{allyIdx + 1}");
        }
        return $"Target#{targetSlot}";
    }
}
