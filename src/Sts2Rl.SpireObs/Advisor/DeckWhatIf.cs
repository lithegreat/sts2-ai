using System.Collections.Generic;
using System.Linq;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;

namespace SpireAdvisor.Advisor;

public enum DeckChangeKind
{
    Add,
    Remove,
    Upgrade,
}

/// <summary>What one offered action would do to the local deck.</summary>
public sealed record DeckChange(int ActionId, DeckChangeKind Kind, CardModel Card, int Cost)
{
    public string CardKey { get; } = DeckWhatIf.KeyOf(Card);

    /// <summary>Changes with equal keys produce the same frame, so one evaluation covers them.</summary>
    public string Key => $"{Kind}:{Cost}:{CardKey}";
}

/// <summary>
/// Frames for "what if I take this" on card rewards, shop cards, card removal and upgrades, where the resulting
/// deck is already visible on screen. Only the deck and gold differ from the real frame; game state is untouched.
/// </summary>
public static class DeckWhatIf
{
    public static List<DeckChange> Collect(Decision d, int localSeat)
    {
        var changes = new List<DeckChange>();
        // The deck is not part of combat observations.
        if (CombatManager.Instance?.IsInProgress == true)
        {
            return changes;
        }
        for (int i = 0; i < d.Actions.Count; i++)
        {
            LegalAction action = d.Actions[i];
            if (action.Seat == localSeat && Describe(d, action, i) is DeckChange change)
            {
                changes.Add(change);
            }
        }
        return changes;
    }

    /// <summary>
    /// The map decision for the run as it stands, built from any non-combat screen. It has no pending choice, so
    /// evaluations of it are comparable before and after a choice.
    /// </summary>
    public static Decision NeutralDecision(RunState run, Player player, int localSeat, RunContext episode)
    {
        var decision = new Decision();
        var context = new MapContext();
        if (!RoomDecisions.Map(run, context, decision, localSeat))
        {
            // After an act boss nothing is travelable until the next act. Offer the boss node, so that the boss
            // reward screens still get a frame.
            MapPoint boss = run.Map.BossMapPoint;
            context.Travelable.Add(boss);
            decision.Reset(DecisionKind.Map, null, actingSeat: localSeat, context: context);
            decision.Add(Verb.Travel, localSeat, GameRef.OfMapPoint(boss));
        }
        RoomDecisions.ExtendPotions(run, player, decision, localSeat);
        decision.Episode = episode;
        decision.Seal(allowAbandon: false);
        return decision;
    }

    /// <summary>Card identity as far as the model sees it.</summary>
    public static string KeyOf(CardModel c) =>
        $"{c.Id.Entry}+{c.CurrentUpgradeLevel}:{c.Enchantment?.Id.Entry}{c.Enchantment?.Amount}:{c.Affliction?.Id.Entry}";

    /// <summary>Encodes the current decision as if <paramref name="change"/> had happened; null if it no longer applies.</summary>
    public static byte[]? Encode(FrameSource source, Decision d, DeckChange change, Player player, int episodeId, int stepId)
    {
        List<CardModel> deck = player.Deck.Cards.ToList();
        CardModel? upgraded = null;
        ICardScope? scope = change.Card.CardScope;
        using (PreviewCloneGuard.Enter(d))
        {
            try
            {
                switch (change.Kind)
                {
                    case DeckChangeKind.Add:
                        deck.Add(change.Card);
                        break;
                    case DeckChangeKind.Remove:
                        if (!deck.Remove(change.Card))
                        {
                            return null;
                        }
                        break;
                    case DeckChangeKind.Upgrade:
                        int index = deck.IndexOf(change.Card);
                        if (index < 0 || scope == null)
                        {
                            return null;
                        }
                        upgraded = scope.CloneCard(change.Card);
                        upgraded.UpgradeInternal();
                        // Without this the clone still counts as "just upgraded", unlike the card after smithing.
                        upgraded.FinalizeUpgradeInternal();
                        deck[index] = upgraded;
                        break;
                }
                // A shop removal also counts towards the next removal price.
                int removals = change.Kind == DeckChangeKind.Remove && change.Cost > 0 ? 1 : 0;
                source.Encoder.WhatIf = new HypotheticalDeck(player, deck, player.Gold - change.Cost);
                player.ExtraFields.CardShopRemovalsUsed += removals;
                try
                {
                    return source.Encode(d, episodeId, stepId, 0);
                }
                finally
                {
                    player.ExtraFields.CardShopRemovalsUsed -= removals;
                }
            }
            finally
            {
                source.Encoder.WhatIf = null;
                if (upgraded != null)
                {
                    scope!.RemoveCard(upgraded);
                }
            }
        }
    }

    private static DeckChange? Describe(Decision d, LegalAction action, int actionId)
    {
        switch (d.Kind)
        {
            case DecisionKind.CardReward when action.Source.Object is CardModel card:
                return new DeckChange(actionId, DeckChangeKind.Add, card, 0);
            case DecisionKind.Shop when action.Source.Object is MerchantCardEntry { CreationResult: not null } entry:
                return new DeckChange(actionId, DeckChangeKind.Add, entry.CreationResult.Card, entry.Cost);
            case DecisionKind.CardSelect when action.Verb == Verb.SelectCard && d.Context is CardSelectContext sel:
                DeckChangeKind? kind = sel.Kind switch
                {
                    CardSelectKind.DeckRemoval => DeckChangeKind.Remove,
                    CardSelectKind.DeckUpgrade => DeckChangeKind.Upgrade,
                    _ => null,
                };
                int option = action.Source.Index;
                // Only the shop's removal service costs gold.
                int cost = kind == DeckChangeKind.Remove && sel.Player.RunState.CurrentRoom is MerchantRoom
                    ? new MerchantCardRemovalEntry(sel.Player).Cost
                    : 0;
                return kind != null && option >= 0 && option < sel.Options.Count
                    ? new DeckChange(actionId, kind.Value, sel.Options[option], cost)
                    : null;
            default:
                return null;
        }
    }
}
