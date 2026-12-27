using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Potions;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Advisor;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireHost.Driver;

namespace Sts2Rl.SpireObs;

/// <summary>
/// <paramref name="Card"/> is the card <paramref name="Control"/> showed when collected (grids reuse their holders).
/// <paramref name="Target"/> marks a creature the held card or potion can be aimed at.
/// <paramref name="Discard"/> marks a control where the recommendation is to discard a potion.
/// </summary>
public readonly record struct SpireUiAnchor(
    Control Control, float Probability, bool IsTop, bool PreferLeft = false, WinForecast? Forecast = null,
    CardModel? Card = null, bool Below = false, bool Target = false, bool Discard = false);

/// <summary>
/// A card, potion or Mend aimed at a creature; <paramref name="Source"/> is its CardModel, PotionModel or,
/// for Mend, <see cref="MendRestSiteOption"/>'s type.
/// </summary>
public readonly record struct TargetedAction(
    object Source, Creature Target, float Probability, WinForecast? Forecast);

/// <summary>
/// Resolves on-screen Godot UI Controls for SpireNet Decision actions so the HUD can project
/// floating probability badges directly onto cards, map nodes, rewards, shop items, and buttons.
/// </summary>
public static class SpireUiAnchors
{
    public static List<SpireUiAnchor> Collect(Decision d, float[] probabilities, int bestAction, int localSeat = -1,
        IReadOnlyDictionary<int, WinForecast>? forecast = null)
    {
        var byControl = new Dictionary<Control, (float Prob, bool IsTop, bool PreferLeft, WinForecast? Forecast)>();
        var discards = new HashSet<Control>();
        // Scene-tree searches shared by all actions of this decision.
        var searches = new Dictionary<(Node, Type), object>();
        int n = Math.Min(d.Actions.Count, probabilities.Length);
        for (int i = 0; i < n; i++)
        {
            float p = probabilities[i];
            LegalAction act = d.Actions[i];
            if (localSeat >= 0 && act.Seat != localSeat) continue;
            WinForecast? predicted = forecast != null && forecast.TryGetValue(i, out WinForecast found) ? found : null;
            bool alwaysShow = i == bestAction
                || predicted != null
                || act.Verb is Verb.EndTurn or Verb.Proceed or Verb.Skip or Verb.ConfirmSelection or Verb.UsePotion
                || act.Source.Kind == RefKind.CardRewardAlt;
            if (p < 0.01f && !alwaysShow) continue;

            IReadOnlyList<Control?> controls;
            try
            {
                // The potion's icon carries the use probability; discarding shows in the popup, and on the
                // icon only when it is the recommendation.
                controls = act.Verb == Verb.UsePotion ? new[] { FindPotionButton(act) ?? FindPotionIcon(act) }
                    : act.Verb == Verb.DiscardPotion
                    ? new[] { FindPotionButton(act) ?? (i == bestAction ? FindPotionIcon(act) : null) }
                    : d.Kind == DecisionKind.CardSelect && act.Verb == Verb.SelectCard
                    ? FindSelectionCards(d, act, searches)
                    : new[] { FindControlForAction(d, act, searches) };
            }
            catch
            {
                continue;
            }

            bool isTop = i == bestAction;
            // Left of the potion popup's buttons: they are stacked, so a badge underneath would cover the other one.
            bool preferLeft = act.Verb is Verb.UsePotion or Verb.DiscardPotion || ShouldPlaceBadgeLeft(d.Kind, act);
            foreach (Control? ctrl in controls)
            {
                if (ctrl == null || !GodotObject.IsInstanceValid(ctrl) || !ctrl.IsVisibleInTree())
                {
                    continue;
                }
                if (act.Verb == Verb.DiscardPotion)
                {
                    discards.Add(ctrl);
                    // Replaces the use probability on the potion's icon (use actions sort first).
                    byControl.Remove(ctrl);
                }
                if (byControl.TryGetValue(ctrl, out var existing))
                {
                    // Actions sharing one control (e.g. a closed shop's merchant) only show a forecast they agree on.
                    byControl[ctrl] = (existing.Prob + p, existing.IsTop || isTop, existing.PreferLeft || preferLeft,
                        existing.Forecast.Equals(predicted) ? predicted : null);
                }
                else
                {
                    byControl[ctrl] = (p, isTop, preferLeft, predicted);
                }
            }
        }

        var result = new List<SpireUiAnchor>(byControl.Count);
        foreach (var kv in byControl)
        {
            // Rest site buttons have the player's figures above them and potion icons have each other beside them,
            // so these badges go underneath.
            result.Add(new SpireUiAnchor(kv.Key, kv.Value.Prob, kv.Value.IsTop, kv.Value.PreferLeft, kv.Value.Forecast,
                HolderOf(kv.Key)?.CardModel, Below: kv.Key is NRestSiteButton or NPotionHolder,
                Discard: discards.Contains(kv.Key)));
        }
        return result;
    }

    /// <summary>
    /// The local player's targeted card and potion actions, copied out because the scanner reuses
    /// <paramref name="d"/> on its next scan.
    /// </summary>
    public static List<TargetedAction> CollectTargeted(Decision d, float[] probabilities, int localSeat = -1,
        IReadOnlyDictionary<int, WinForecast>? forecast = null)
    {
        var result = new List<TargetedAction>();
        IReadOnlyList<Player>? players = d.Episode?.Run?.Players ?? RunManager.Instance?.DebugOnlyGetState()?.Players;
        int n = Math.Min(d.Actions.Count, probabilities.Length);
        for (int i = 0; i < n; i++)
        {
            LegalAction act = d.Actions[i];
            if (localSeat >= 0 && act.Seat != localSeat) continue;
            Creature? target = act.Target.Kind == RefKind.Creature ? act.Target.Creature : null;
            object? source = act.Verb switch
            {
                Verb.PlayCard => act.Source.Object as CardModel,
                Verb.UsePotion when act.Source.Object is Player owner && act.Source.Index < owner.PotionSlots.Count
                    => owner.PotionSlots[act.Source.Index],
                _ => null
            };
            // Mend names its teammate by seat.
            if (d.Kind == DecisionKind.Rest && act.Source.Object is MendRestSiteOption
                && players != null && act.Aux >= 0 && act.Aux < players.Count)
            {
                source = typeof(MendRestSiteOption);
                target = players[act.Aux].Creature;
            }
            if (source != null && target != null)
            {
                WinForecast? predicted = forecast != null && forecast.TryGetValue(i, out WinForecast found) ? found : null;
                result.Add(new TargetedAction(source, target, probabilities[i], predicted));
            }
        }
        return result;
    }

    /// <summary>
    /// The card the local player has picked up, or what they are choosing a target for: a potion or Mend.
    /// </summary>
    public static object? HeldModel()
    {
        var tracker = RunManager.Instance?.HoveredModelTracker;
        if (tracker == null) return null;
        // NTargetManager.Instance throws outside a run scene.
        bool targeting = NRun.Instance?.GlobalUi?.TargetManager?.IsInSelection == true;
        if (targeting && tracker._localSelectedPotion is { } potion) return potion;
        if (tracker._localSelectedCard is { } card) return card;
        // Otherwise the only targeting at a rest site is choosing whom to Mend.
        return targeting && NRestSiteRoom.Instance != null ? typeof(MendRestSiteOption) : null;
    }

    /// <summary>One anchor on every creature <paramref name="held"/> can be aimed at; the likeliest is the top one.</summary>
    public static List<SpireUiAnchor> ForTargets(IReadOnlyList<TargetedAction> actions, object held)
    {
        var result = new List<SpireUiAnchor>();
        float best = actions.Where(a => a.Source == held).Select(a => a.Probability).DefaultIfEmpty().Max();
        bool topTaken = false;
        foreach (TargetedAction a in actions)
        {
            if (a.Source != held) continue;
            Control? hitbox = held is Type ? RestCharacterHitbox(a.Target.Player)
                : NCombatRoom.Instance?.GetCreatureNode(a.Target)?.Hitbox;
            if (hitbox == null || !GodotObject.IsInstanceValid(hitbox)) continue;
            bool isTop = !topTaken && best > 0f && a.Probability >= best;
            topTaken |= isTop;
            result.Add(new SpireUiAnchor(hitbox, a.Probability, isTop, Forecast: a.Forecast, Target: true));
        }
        return result;
    }

    private static Control? RestCharacterHitbox(Player? player)
    {
        NRestSiteRoom? rr = NRestSiteRoom.Instance;
        if (player == null || rr == null || !GodotObject.IsInstanceValid(rr)) return null;
        NRestSiteCharacter? character = rr.GetCharacterForPlayer(player)
            ?? rr.characterAnims.FirstOrDefault(c => GodotObject.IsInstanceValid(c) && c.Player == player);
        return character?.Hitbox;
    }

    /// <summary>
    /// The anchor's current rectangle and the top of the area it is seen in. False once its control is gone,
    /// hidden, scrolled out of view, or reused for another card.
    /// </summary>
    public static bool TryLocate(in SpireUiAnchor anchor, Rect2 viewport, out Rect2 rect, out float areaTop)
    {
        rect = default;
        areaTop = viewport.Position.Y;
        Control control = anchor.Control;
        if (!GodotObject.IsInstanceValid(control) || !control.IsVisibleInTree()
            || (anchor.Card != null && HolderOf(control)?.CardModel != anchor.Card))
        {
            return false;
        }

        rect = control.GetGlobalRect();
        // The game's hover tips open under the potion belt; its badges would cover them.
        if (control is NPotionHolder && control.GetParent() is Control belt
            && belt.GetGlobalRect().HasPoint(belt.GetGlobalMousePosition()))
        {
            return false;
        }
        // The option's name hangs below a rest site button; the badge must clear it too.
        if (control is NRestSiteButton && control.GetNodeOrNull<Control>("%Label") is { } name)
        {
            rect = rect.Merge(new Rect2(name.GlobalPosition, name.GetMinimumSize()));
        }
        Rect2 area = viewport;
        bool scrolls = false;
        for (Node? node = control.GetParent(); node != null; node = node.GetParent())
        {
            // The card grid scrolls its rows without clipping them; other lists clip.
            if (node is Control parent && (parent is NCardGrid || parent.ClipContents))
            {
                area = area.Intersection(parent.GetGlobalRect());
                scrolls = true;
            }
        }
        areaTop = area.Position.Y;
        // Inside a list half a card may be cut off, so require its middle; elsewhere any part on screen will do.
        return scrolls ? area.HasPoint(rect.GetCenter()) : area.Intersects(rect);
    }

    private static NCardHolder? HolderOf(Node control)
    {
        for (Node? node = control; node != null; node = node.GetParent())
        {
            if (node is NCardHolder holder)
            {
                return holder;
            }
        }
        return null;
    }

    // Copies of a card share one action, so every copy gets the badge.
    private static List<Control?> FindSelectionCards(Decision d, LegalAction a, Dictionary<(Node, Type), object> searches)
    {
        var controls = new List<Control?>();
        CardSelectContext? sel = d.Context as CardSelectContext;
        var instances = new List<CardModel>();
        CardSelectBuilder? builder = Assist.CurrentSelection;
        if (builder != null && sel != null)
        {
            foreach (CardModel c in builder.Raw)
            {
                if (builder.OrdinalOf(c) == a.Source.Index && !sel.Picked.Contains(c))
                {
                    instances.Add(c);
                }
            }
        }
        else if (a.Source.Object is CardModel directCard)
        {
            instances.Add(directCard);
        }
        if (instances.Count == 0)
        {
            return controls;
        }

        if (sel != null && IsHandSelection(sel.Kind))
        {
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && GodotObject.IsInstanceValid(hand))
            {
                controls.AddRange(hand.ActiveHolders
                    .Where(h => GodotObject.IsInstanceValid(h) && h.CardNode?.Model is CardModel cm && instances.Contains(cm))
                    .Select(h => h.Hitbox));
            }
        }
        else if (NOverlayStack.Instance?.Peek() is Node screen && GodotObject.IsInstanceValid(screen))
        {
            controls.AddRange(Find<NCardHolder>(screen, searches)
                .Where(h => GodotObject.IsInstanceValid(h) && h.CardModel != null && instances.Contains(h.CardModel)
                    && h.IsVisibleInTree())
                .Select(h => h.Hitbox));
        }
        return controls;
    }

    // A potion's use and discard buttons are in the popup of its slot, so their badges show while that is open.
    internal static Control? FindPotionButton(LegalAction a)
    {
        var holders = NRun.Instance?.GlobalUi?.TopBar?.PotionContainer?.Holders;
        int slot = a.Source.Index;
        if (holders == null || slot >= holders.Count)
        {
            return null;
        }
        NPotionPopup? popup = holders[slot]._popup;
        if (popup == null || !GodotObject.IsInstanceValid(popup) || popup.IsMarkedForRemoval)
        {
            return null;
        }
        return a.Verb == Verb.DiscardPotion ? popup._discardButton : popup._useButton;
    }

    // The potion's icon in the top bar. None while a potion popup is open, which the icons' badges would cover.
    private static Control? FindPotionIcon(LegalAction a)
    {
        var holders = NRun.Instance?.GlobalUi?.TopBar?.PotionContainer?.Holders;
        int slot = a.Source.Index;
        if (holders == null || slot >= holders.Count || !holders[slot].HasPotion
            || holders.Any(h => h._popup is { } popup && GodotObject.IsInstanceValid(popup) && !popup.IsMarkedForRemoval))
        {
            return null;
        }
        return holders[slot];
    }

    private static bool IsHandSelection(CardSelectKind kind) =>
        kind is CardSelectKind.Hand or CardSelectKind.HandDiscard or CardSelectKind.HandUpgrade;

    private static bool ShouldPlaceBadgeLeft(DecisionKind kind, LegalAction action)
    {
        return kind switch
        {
            DecisionKind.Event => true,
            DecisionKind.Reward => action.Verb != Verb.Proceed,
            _ => false
        };
    }

    private static List<T> Find<T>(Node root, Dictionary<(Node, Type), object> searches) where T : Node
    {
        if (!searches.TryGetValue((root, typeof(T)), out object? found))
        {
            searches[(root, typeof(T))] = found = Assist.FindAll<T>(root);
        }
        return (List<T>)found;
    }

    private static Control? FindControlForAction(Decision d, LegalAction a, Dictionary<(Node, Type), object> searches)
    {
        switch (d.Kind)
        {
            case DecisionKind.Combat:
            {
                if (a.Verb == Verb.PlayCard && a.Source.Object is CardModel card)
                {
                    NPlayerHand? hand = NPlayerHand.Instance;
                    if (hand != null && GodotObject.IsInstanceValid(hand))
                    {
                        // Dragging reparents a card out of CardHolderContainer into _holdersAwaitingQueue,
                        // so ActiveHolders omits it; GetCardHolder covers both resting and dragged cards.
                        NCardHolder? holder = (NCardHolder?)hand.ActiveHolders
                            .FirstOrDefault(h => GodotObject.IsInstanceValid(h) && h.CardNode?.Model == card)
                            ?? hand.GetCardHolder(card);
                        if (holder != null && GodotObject.IsInstanceValid(holder) && !holder.IsQueuedForDeletion())
                        {
                            return holder.Hitbox;
                        }
                    }
                }
                else if (a.Verb == Verb.EndTurn)
                {
                    NCombatRoom? room = NCombatRoom.Instance;
                    if (room != null && GodotObject.IsInstanceValid(room))
                    {
                        return room.Ui?.EndTurnButton;
                    }
                }
                break;
            }
            case DecisionKind.Map:
            {
                if (a.Source.Object is MapPoint mp && NMapScreen.Instance is NMapScreen ms && GodotObject.IsInstanceValid(ms))
                {
                    return Find<NMapPoint>(ms, searches)
                        .FirstOrDefault(p => GodotObject.IsInstanceValid(p) && p.Point?.coord == mp.coord);
                }
                break;
            }
            case DecisionKind.Reward:
            {
                IOverlayScreen? top = NOverlayStack.Instance?.Peek();
                if (top is NRewardsScreen rs && GodotObject.IsInstanceValid(rs))
                {
                    if (a.Verb == Verb.Proceed) return rs._proceedButton;
                    if (a.Source.Object != null)
                    {
                        return Find<NRewardButton>(rs, searches)
                            .FirstOrDefault(b => GodotObject.IsInstanceValid(b) && ReferenceEquals(b.Reward, a.Source.Object));
                    }
                }
                break;
            }
            case DecisionKind.CardReward:
            {
                IOverlayScreen? top = NOverlayStack.Instance?.Peek();
                if (top is NCardRewardSelectionScreen crs && GodotObject.IsInstanceValid(crs))
                {
                    if (a.Source.Object is CardModel card)
                    {
                        return Find<NCardHolder>(crs, searches)
                            .FirstOrDefault(h => GodotObject.IsInstanceValid(h) && h.CardModel == card)
                            ?.Hitbox;
                    }
                    if (a.Source.Object is CardRewardAlternative alt && crs._extraOptions != null)
                    {
                        int k = -1;
                        for (int i = 0; i < crs._extraOptions.Count; i++)
                        {
                            if (ReferenceEquals(crs._extraOptions[i], alt))
                            {
                                k = i;
                                break;
                            }
                        }
                        if (k >= 0 && crs._rewardAlternativesContainer != null && GodotObject.IsInstanceValid(crs._rewardAlternativesContainer))
                        {
                            var btns = Find<NCardRewardAlternativeButton>(crs._rewardAlternativesContainer, searches)
                                .Where(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion())
                                .ToList();
                            if (k < btns.Count)
                            {
                                return btns[k];
                            }
                        }
                    }
                }
                break;
            }
            case DecisionKind.CardSelect:
            {
                if (a.Verb is Verb.ConfirmSelection or Verb.Skip)
                {
                    if (d.Context is CardSelectContext sel && IsHandSelection(sel.Kind))
                    {
                        NPlayerHand? hand = NPlayerHand.Instance;
                        if (hand != null && GodotObject.IsInstanceValid(hand))
                        {
                            return hand._selectModeConfirmButton;
                        }
                        break;
                    }
                    IOverlayScreen? top = NOverlayStack.Instance?.Peek();
                    if (top is NChooseACardSelectionScreen choose && GodotObject.IsInstanceValid(choose) && a.Verb == Verb.Skip)
                    {
                        return choose._skipButton;
                    }
                    if (top is Node screen && GodotObject.IsInstanceValid(screen))
                    {
                        return Find<NConfirmButton>(screen, searches)
                            .FirstOrDefault(btn => GodotObject.IsInstanceValid(btn) && btn.IsVisibleInTree());
                    }
                }
                break;
            }
            case DecisionKind.Event:
            {
                NEventRoom? ev = NRun.Instance != null && GodotObject.IsInstanceValid(NRun.Instance)
                    ? NRun.Instance.EventRoom
                    : null;
                if (ev != null && GodotObject.IsInstanceValid(ev) && ev.Layout != null && GodotObject.IsInstanceValid(ev.Layout))
                {
                    return ev.Layout.OptionButtons
                        .FirstOrDefault(b => GodotObject.IsInstanceValid(b)
                            && (a.Verb == Verb.Proceed ? b.IsVisibleInTree() : a.Source.Object != null && ReferenceEquals(b.Option, a.Source.Object)));
                }
                break;
            }
            case DecisionKind.Rest:
            {
                NRestSiteRoom? rr = NRestSiteRoom.Instance;
                if (rr != null && GodotObject.IsInstanceValid(rr))
                {
                    if (a.Verb == Verb.Proceed) return rr.ProceedButton;
                    return Find<NRestSiteButton>(rr, searches)
                        .FirstOrDefault(b => GodotObject.IsInstanceValid(b) && ReferenceEquals(b.Option, a.Source.Object));
                }
                break;
            }
            case DecisionKind.Shop:
            {
                NMerchantRoom? mr = NRun.Instance != null && GodotObject.IsInstanceValid(NRun.Instance)
                    ? NRun.Instance.MerchantRoom
                    : null;
                if (mr != null && GodotObject.IsInstanceValid(mr))
                {
                    if (a.Verb == Verb.Proceed) return mr.Inventory?.IsOpen == true ? mr.Inventory._backButton : mr.ProceedButton;
                    if (mr.Inventory?.IsOpen == true)
                    {
                        return Find<NMerchantSlot>(mr.Inventory, searches)
                            .FirstOrDefault(s => GodotObject.IsInstanceValid(s) && ReferenceEquals(s.Entry, a.Source.Object))
                            ?.Hitbox;
                    }
                    return mr.MerchantButton;
                }
                break;
            }
            case DecisionKind.Treasure:
            {
                NTreasureRoom? tr = NRun.Instance != null && GodotObject.IsInstanceValid(NRun.Instance)
                    ? NRun.Instance.TreasureRoom
                    : null;
                if (tr != null && GodotObject.IsInstanceValid(tr))
                {
                    if (a.Verb == Verb.OpenChest) return tr._chestButton;
                    if (a.Verb is Verb.Proceed or Verb.Skip) return tr.ProceedButton;
                    if (a.Verb == Verb.ChooseOption)
                    {
                        var holders = tr._relicCollection?.HoldersInUse;
                        if (holders != null && a.Source.Index >= 0 && a.Source.Index < holders.Count)
                        {
                            // The relic drawn is a scaled child offset from its holder's own rectangle.
                            return holders[a.Source.Index]?.Relic?.Icon;
                        }
                    }
                }
                break;
            }
            case DecisionKind.Bundle:
            {
                IOverlayScreen? top = NOverlayStack.Instance?.Peek();
                if (top is NChooseABundleSelectionScreen bs && GodotObject.IsInstanceValid(bs))
                {
                    if (a.Verb == Verb.Skip) return bs._skipButton;
                    if (a.Verb == Verb.ChooseOption && bs._bundleRow != null && GodotObject.IsInstanceValid(bs._bundleRow))
                    {
                        int idx = a.Source.Index;
                        if (idx >= 0 && idx < bs._bundleRow.GetChildCount() && bs._bundleRow.GetChild(idx) is NCardBundle c)
                        {
                            return c.Hitbox;
                        }
                    }
                }
                break;
            }
        }
        return null;
    }
}
