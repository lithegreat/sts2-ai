using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;

namespace SpireAdvisor.Decisions;

/// <summary>
/// One readable line per legal action, with the game's own localized names (what the player sees on screen) and the
/// advisor's fixed words from <see cref="Translate"/>.
/// </summary>
public static class Labels
{
    /// <summary>Maps a fixed-word key to a format string in the player's language; the mod plugs in its HUD tables.</summary>
    public static Func<string, string> Translate = key => key;

    /// <summary>
    /// Formats a model name with its training step (<c>vXXXXXX</c>) and optional protocol tag without duplicating
    /// an embedded step already present in the filename.
    /// </summary>
    public static string FormatModelVersion(string modelName, int version, string? protocolTag = null)
    {
        if (string.IsNullOrWhiteSpace(modelName))
        {
            return "";
        }
        string clean = modelName.Trim();
        string verTag = version > 0 ? $"v{version}" : "";
        bool hasVer = !string.IsNullOrEmpty(verTag)
            && clean.Contains(verTag, StringComparison.OrdinalIgnoreCase);
        string core = !string.IsNullOrEmpty(verTag) && !hasVer
            ? $"{clean} · {verTag}"
            : clean;
        return !string.IsNullOrEmpty(protocolTag) ? $"{core} [{protocolTag}]" : core;
    }

    /// <summary>
    /// Smart middle-ellipsis for very long checkpoint identifiers that ALWAYS preserves the leading character/mode
    /// prefix and the trailing <c>vXXXXXX</c> step suffix.
    /// </summary>
    public static string MiddleEllipsis(string text, int maxChars)
    {
        if (string.IsNullOrEmpty(text) || maxChars < 12 || text.Length <= maxChars)
        {
            return text;
        }
        int keepTail = Math.Min(20, (maxChars - 1) / 2);
        int keepHead = Math.Max(6, maxChars - 1 - keepTail);
        return text.Substring(0, keepHead) + "…" + text.Substring(text.Length - keepTail);
    }

    private static string L(string key, params object[] args)
    {
        string format = Translate(key);
        return args.Length == 0 ? format : string.Format(format, args);
    }

    public static string Kind(DecisionKind k) => k switch
    {
        DecisionKind.Map => L("KindMap"),
        DecisionKind.Combat => L("KindCombat"),
        DecisionKind.CardSelect => L("KindCardSelect"),
        DecisionKind.Reward => L("KindReward"),
        DecisionKind.CardReward => L("KindCardReward"),
        DecisionKind.Event => L("KindEvent"),
        DecisionKind.Shop => L("KindShop"),
        DecisionKind.Rest => L("KindRest"),
        DecisionKind.Treasure => L("KindTreasure"),
        DecisionKind.Confirm => L("KindConfirm"),
        DecisionKind.Bundle => L("KindBundle"),
        DecisionKind.Crystal => L("KindCrystal"),
        _ => k.ToString(),
    };

    public static string Of(Decision d, int index)
    {
        LegalAction a = d.Actions[index];
        switch (a.Verb)
        {
            case Verb.EndTurn:
                return L("EndTurn");
            case Verb.PlayCard:
                return L("Play", Card(a.Source.Card)) + Target(d, a);
            case Verb.UsePotion:
            {
                PotionModel? p = PotionAt(a);
                return L("UsePotion", p == null ? "?" : Text(p.Title)) + Target(d, a);
            }
            case Verb.DiscardPotion:
            {
                PotionModel? p = PotionAt(a);
                return L("DiscardPotion", p == null ? "?" : Text(p.Title));
            }
            case Verb.Travel:
            {
                MapPoint mp = a.Source.MapPoint;
                return L("Travel", Side(d, mp), PointType(mp.PointType), mp.coord.row + 1);
            }
            case Verb.SelectCard:
            {
                CardSelectContext? sc = d.Context as CardSelectContext;
                string label = Select(sc?.Kind, Card(a.Source.Card));
                if (sc?.OptionCounts != null)
                {
                    int idx = a.Source.Index;
                    int total = idx >= 0 && idx < sc.OptionCounts.Count ? sc.OptionCounts[idx] : 1;
                    int taken = sc.OptionPicked != null && idx >= 0 && idx < sc.OptionPicked.Length ? sc.OptionPicked[idx] : 0;
                    int rem = Math.Max(1, total - taken);
                    if (rem > 1)
                    {
                        return label + L("CardsLeft", rem);
                    }
                }
                return label;
            }
            case Verb.ConfirmSelection:
                return L("ConfirmSelection");
            case Verb.Cancel:
                return L("Cancel");
            case Verb.Skip:
                return d.Kind switch
                {
                    DecisionKind.CardSelect => L("SkipSelect"),
                    DecisionKind.Treasure => L("SkipRelic"),
                    DecisionKind.Bundle => L("SkipBundle"),
                    _ => L("Skip"),
                };
            case Verb.PickOfferCard:
                return L("TakeOffer", Card(a.Source.Card));
            case Verb.Proceed:
                return d.Kind switch
                {
                    DecisionKind.Shop => L("LeaveShop"),
                    DecisionKind.Rest => L("LeaveRest"),
                    DecisionKind.Reward => L("ProceedRewards"),
                    _ => L("Proceed"),
                };
            case Verb.OpenChest:
                return L("OpenChest");
            case Verb.CrystalClick:
            {
                var cell = (MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereCell)a.Source.Object!;
                bool big = a.Aux == (int)MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent.CrystalSphereMinigame.CrystalSphereToolType.Big;
                return big ? L("DivineBig", cell.Y + 1, cell.X + 1) : L("DivineSmall", cell.Y + 1, cell.X + 1);
            }
            case Verb.ChooseOption:
                return Option(d, a);
            default:
                return a.Verb.ToString();
        }
    }

    private static string Option(Decision d, LegalAction a)
    {
        switch (a.Source.Kind)
        {
            case RefKind.Reward:
                return L("TakeReward", Reward(a.Source.Reward));
            case RefKind.CardRewardAlt:
            {
                CardRewardAlternative alt = a.Source.CardRewardAlt;
                return alt.OptionId == "Skip" ? L("SkipCardReward") : alt.OptionId == "REROLL" ? L("Reroll") : Text(alt.Title);
            }
            case RefKind.ShopEntry:
                return L("Buy", ShopEntry(a.Source.ShopEntry));
            case RefKind.RestOption:
            {
                RestSiteOption o = a.Source.RestOption;
                if (o is MendRestSiteOption)
                {
                    string targetName = MendTargetName(d, a.Aux);
                    return string.IsNullOrEmpty(targetName) ? Text(o.Title) : Text(o.Title) + " -> " + targetName;
                }
                return o.OptionId switch
                {
                    "HEAL" => L("Heal"),
                    "SMITH" => L("Smith"),
                    _ => Text(o.Title),
                };
            }
            case RefKind.EventOption:
            {
                EventOption o = a.Source.EventOption;
                string title = Text(o.Title);
                return L("EventOption", a.Source.Index + 1, title.Length > 0 ? title : o.TextKey);
            }
            case RefKind.TreasureRelic:
                return L("TakeRelic", Text(a.Source.Relic.Title));
            case RefKind.Bundle:
            {
                IReadOnlyList<CardModel> cards = (IReadOnlyList<CardModel>)a.Source.Object!;
                List<string> names = new List<string>(cards.Count);
                foreach (CardModel c in cards)
                {
                    names.Add(Card(c));
                }
                return L("Bundle", a.Source.Index + 1, string.Join(", ", names));
            }
            case RefKind.ConfirmChoice:
                return a.Source.Index == 1 ? L("Yes") : L("No");
            default:
                return a.Source.ToString();
        }
    }

    private static string MendTargetName(Decision d, int targetSeat)
    {
        IReadOnlyList<Player>? players = d.Episode?.Run?.Players ?? RunManager.Instance?.DebugOnlyGetState()?.Players;
        if (players == null || targetSeat < 0 || targetSeat >= players.Count)
        {
            return targetSeat >= 0 ? $"P{targetSeat + 1}" : "";
        }
        Player target = players[targetSeat];
        string name = target.Creature?.Name ?? "";
        if (!string.IsNullOrEmpty(name))
        {
            return name;
        }
        string title = Text(target.Character?.Title);
        return !string.IsNullOrEmpty(title) ? title : $"P{targetSeat + 1}";
    }

    private static string Select(CardSelectKind? kind, string card) => kind switch
    {
        CardSelectKind.HandUpgrade or CardSelectKind.DeckUpgrade => L("SelectUpgrade", card),
        CardSelectKind.DeckTransform => L("SelectTransform", card),
        CardSelectKind.DeckEnchant => L("SelectEnchant", card),
        CardSelectKind.DeckRemoval => L("SelectRemove", card),
        CardSelectKind.HandDiscard => L("SelectDiscard", card),
        _ => L("SelectPick", card),
    };

    public static string Card(CardModel? c)
    {
        if (c == null)
        {
            return "?";
        }
        try
        {
            return string.IsNullOrEmpty(c.Title) ? c.Id.Entry : c.Title;
        }
        catch
        {
            return c.Id?.Entry ?? "?";
        }
    }

    private static string Target(Decision d, LegalAction a)
    {
        if (a.Target.IsNone)
        {
            return "";
        }
        Creature c = a.Target.Creature;
        if (c.IsPlayer)
        {
            // "Self" is relative to whoever plays the card or potion; co-op allies go by name.
            Player actor = a.Verb == Verb.UsePotion ? a.Source.PotionOwner : a.Source.Card.Owner;
            return c == actor.Creature ? L("TargetSelf") : " -> " + c.Name;
        }
        string name = c.Name;
        int same = 0, mine = 0;
        if (d.Context is CombatContext cc)
        {
            for (int i = cc.AllyCount; i < cc.Creatures.Count; i++)
            {
                if (cc.Creatures[i].Name == name)
                {
                    same++;
                    if (ReferenceEquals(cc.Creatures[i], c))
                    {
                        mine = same;
                    }
                }
            }
        }
        return " -> " + name + (same > 1 ? " #" + mine : "");
    }

    private static PotionModel? PotionAt(LegalAction a)
    {
        Player owner = a.Source.PotionOwner;
        int slot = a.Source.Index;
        return slot < owner.PotionSlots.Count ? owner.PotionSlots[slot] : null;
    }

    /// <summary>Where the node lies among this decision's choices, left to right as the map shows them.</summary>
    private static string Side(Decision d, MapPoint mp)
    {
        if (d.Context is not MapContext mc || mc.Travelable.Count <= 1)
        {
            return L("SideOnly");
        }
        int n = mc.Travelable.Count, k = 0;
        for (int i = 0; i < n; i++)
        {
            if (mc.Travelable[i].coord.col < mp.coord.col)
            {
                k++;
            }
        }
        if (n == 2)
        {
            return k == 0 ? L("SideLeft") : L("SideRight");
        }
        if (n == 3)
        {
            return k == 0 ? L("SideLeft") : k == 1 ? L("SideMiddle") : L("SideRight");
        }
        return L("SideNth", k + 1);
    }

    private static string PointType(MapPointType t) => t switch
    {
        MapPointType.Unknown => L("PointUnknown"),
        MapPointType.Shop => L("PointShop"),
        MapPointType.Treasure => L("PointTreasure"),
        MapPointType.RestSite => L("PointRest"),
        MapPointType.Monster => L("PointMonster"),
        MapPointType.Elite => L("PointElite"),
        MapPointType.Boss => L("PointBoss"),
        MapPointType.Ancient => L("PointAncient"),
        _ => t.ToString(),
    };

    private static string Reward(Reward r) => r switch
    {
        GoldReward g => L("Gold", g.Amount),
        PotionReward p when p.Potion != null => L("Potion", Text(p.Potion.Title)),
        RelicReward rr when rr.Relic != null => L("Relic", Text(rr.Relic.Title)),
        CardReward => L("CardReward"),
        SpecialCardReward s when s._card != null => Card(s._card),
        CardRemovalReward => L("CardRemoval"),
        CardUpgradeReward => L("CardUpgrade"),
        _ => r.GetType().Name,
    };

    private static string ShopEntry(MerchantEntry e)
    {
        string what = e switch
        {
            MerchantCardEntry ce when ce.CreationResult != null => Card(ce.CreationResult.Card),
            MerchantRelicEntry re when re.Model != null => Text(re.Model.Title),
            MerchantPotionEntry pe when pe.Model != null => Text(pe.Model.Title),
            MerchantCardRemovalEntry => L("CardRemoval"),
            _ => e.GetType().Name,
        };
        return L("Price", what, e.Cost);
    }

    private static string Text(LocString? s)
    {
        if (s == null || s.IsEmpty)
        {
            return "";
        }
        string t;
        try
        {
            t = s.GetFormattedText();
        }
        catch
        {
            try
            {
                t = s.GetRawText() ?? s.LocEntryKey ?? "";
            }
            catch
            {
                t = s.LocEntryKey ?? "";
            }
        }
        if (string.IsNullOrEmpty(t))
        {
            return "";
        }
        // strip the game's rich-text tags ([gold]...[/gold] and the like)
        System.Text.StringBuilder sb = new System.Text.StringBuilder(t.Length);
        int depth = 0;
        foreach (char ch in t)
        {
            if (ch == '[')
            {
                depth++;
                continue;
            }
            if (ch == ']' && depth > 0)
            {
                depth--;
                continue;
            }
            if (depth == 0)
            {
                sb.Append(ch);
            }
        }
        return sb.ToString().Trim();
    }
}
