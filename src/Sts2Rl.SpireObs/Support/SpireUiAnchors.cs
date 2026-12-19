using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using SpireAdvisor.Game;
using SpireHost.Driver;

namespace Sts2Rl.SpireObs;

public readonly record struct SpireUiAnchor(Control Control, float Probability, bool IsTop);

/// <summary>
/// Resolves on-screen Godot UI Controls for SpireNet Decision actions so the HUD can project
/// floating probability badges directly onto cards, map nodes, rewards, shop items, and buttons.
/// </summary>
public static class SpireUiAnchors
{
    public static List<SpireUiAnchor> Collect(Decision d, float[] probabilities, int bestAction)
    {
        var byControl = new Dictionary<Control, (float Prob, bool IsTop)>();
        int n = Math.Min(d.Actions.Count, probabilities.Length);
        for (int i = 0; i < n; i++)
        {
            float p = probabilities[i];
            if (p < 0.01f) continue;

            Control? ctrl;
            try
            {
                ctrl = FindControlForAction(d, d.Actions[i]);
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
            if (byControl.TryGetValue(ctrl, out var existing))
            {
                byControl[ctrl] = (existing.Prob + p, existing.IsTop || isTop);
            }
            else
            {
                byControl[ctrl] = (p, isTop);
            }
        }

        var result = new List<SpireUiAnchor>(byControl.Count);
        foreach (var kv in byControl)
        {
            result.Add(new SpireUiAnchor(kv.Key, kv.Value.Prob, kv.Value.IsTop));
        }
        return result;
    }

    private static Control? FindControlForAction(Decision d, LegalAction a)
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
                    return Assist.FindAll<NMapPoint>(ms)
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
                        return Assist.FindAll<NRewardButton>(rs)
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
                        return Assist.FindAll<NCardHolder>(crs)
                            .FirstOrDefault(h => GodotObject.IsInstanceValid(h) && h.CardModel == card)
                            ?.Hitbox;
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
                    return Assist.FindAll<NRestSiteButton>(rr)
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
                        return Assist.FindAll<NMerchantSlot>(mr.Inventory)
                            .FirstOrDefault(s => GodotObject.IsInstanceValid(s) && ReferenceEquals(s.Entry, a.Source.Object))
                            ?.Hitbox;
                    }
                    return mr.MerchantButton;
                }
                break;
            }
        }
        return null;
    }
}
