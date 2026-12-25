using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireHost.Driver;

namespace Sts2Rl.SpireObs;

public readonly record struct SpireUiAnchor(
    Control Control, float Probability, bool IsTop, bool PreferLeft = false, float Forecast = float.NaN);

/// <summary>
/// Resolves on-screen Godot UI Controls for SpireNet Decision actions so the HUD can project
/// floating probability badges directly onto cards, map nodes, rewards, shop items, and buttons.
/// </summary>
public static class SpireUiAnchors
{
    public static List<SpireUiAnchor> Collect(Decision d, float[] probabilities, int bestAction, int localSeat = -1,
        IReadOnlyDictionary<int, float>? forecast = null)
    {
        var byControl = new Dictionary<Control, (float Prob, bool IsTop, bool PreferLeft, float Forecast)>();
        // Scene-tree searches shared by all actions of this decision.
        var searches = new Dictionary<(Node, Type), object>();
        int n = Math.Min(d.Actions.Count, probabilities.Length);
        for (int i = 0; i < n; i++)
        {
            float p = probabilities[i];
            LegalAction act = d.Actions[i];
            if (localSeat >= 0 && act.Seat != localSeat) continue;
            float predicted = forecast != null && forecast.TryGetValue(i, out float delta) ? delta : float.NaN;
            bool alwaysShow = i == bestAction
                || float.IsFinite(predicted)
                || act.Verb is Verb.EndTurn or Verb.Proceed or Verb.Skip or Verb.ConfirmSelection
                || act.Source.Kind == RefKind.CardRewardAlt;
            if (p < 0.01f && !alwaysShow) continue;

            Control? ctrl;
            try
            {
                ctrl = FindControlForAction(d, act, searches);
            }
            catch
            {
                continue;
            }
            if (ctrl == null || !GodotObject.IsInstanceValid(ctrl) || !ctrl.IsVisibleInTree())
            {
                continue;
            }

            bool isTop = i == bestAction;
            bool preferLeft = ShouldPlaceBadgeLeft(d.Kind, act);
            if (byControl.TryGetValue(ctrl, out var existing))
            {
                // Actions sharing one control (e.g. a closed shop's merchant) only show a forecast they agree on.
                byControl[ctrl] = (existing.Prob + p, existing.IsTop || isTop, existing.PreferLeft || preferLeft,
                    existing.Forecast.Equals(predicted) ? predicted : float.NaN);
            }
            else
            {
                byControl[ctrl] = (p, isTop, preferLeft, predicted);
            }
        }

        var result = new List<SpireUiAnchor>(byControl.Count);
        foreach (var kv in byControl)
        {
            result.Add(new SpireUiAnchor(kv.Key, kv.Value.Prob, kv.Value.IsTop, kv.Value.PreferLeft, kv.Value.Forecast));
        }
        return result;
    }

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
                        return hand.ActiveHolders
                            .FirstOrDefault(h => GodotObject.IsInstanceValid(h) && h.CardNode?.Model == card)
                            ?.Hitbox;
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
                CardSelectContext? sel = d.Context as CardSelectContext;
                bool handMode = sel != null && sel.Kind is CardSelectKind.Hand or CardSelectKind.HandDiscard or CardSelectKind.HandUpgrade;
                if (a.Verb == Verb.SelectCard)
                {
                    var instances = new List<CardModel>();
                    CardSelectBuilder? b = Assist.CurrentSelection;
                    if (b != null && sel != null)
                    {
                        foreach (CardModel c in b.Raw)
                        {
                            if (b.OrdinalOf(c) == a.Source.Index && !sel.Picked.Contains(c))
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
                        break;
                    }

                    if (handMode)
                    {
                        NPlayerHand? hand = NPlayerHand.Instance;
                        if (hand != null && GodotObject.IsInstanceValid(hand))
                        {
                            return hand.ActiveHolders
                                .FirstOrDefault(h => GodotObject.IsInstanceValid(h)
                                    && h.CardNode?.Model is CardModel cm
                                    && instances.Contains(cm))
                                ?.Hitbox;
                        }
                        break;
                    }

                    IOverlayScreen? top = NOverlayStack.Instance?.Peek();
                    if (top is Node screen && GodotObject.IsInstanceValid(screen))
                    {
                        return Find<NCardHolder>(screen, searches)
                            .FirstOrDefault(h => GodotObject.IsInstanceValid(h)
                                && h.CardModel != null
                                && instances.Contains(h.CardModel)
                                && h.IsVisibleInTree())
                            ?.Hitbox;
                    }
                }
                else if (a.Verb is Verb.ConfirmSelection or Verb.Skip)
                {
                    if (handMode)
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
                            return holders[a.Source.Index];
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
                        if (idx >= 0 && idx < bs._bundleRow.GetChildCount() && bs._bundleRow.GetChild(idx) is Control c)
                        {
                            return c;
                        }
                    }
                }
                break;
            }
        }
        return null;
    }
}
