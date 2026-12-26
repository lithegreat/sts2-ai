using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Factories;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Odds;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using Sts2Rl.SpireObs;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;

namespace SpireAdvisor.Advisor;

/// <summary>One way the run could look after a choice. Changes with equal keys produce the same frame.</summary>
public sealed record WhatIfChange(string Key)
{
    public IReadOnlyList<CardModel> Add { get; init; } = Array.Empty<CardModel>();
    public CardModel? Remove { get; init; }
    public CardModel? Upgrade { get; init; }
    public CardModel? Enchant { get; init; }
    public EnchantmentModel? Enchantment { get; init; }
    public int EnchantAmount { get; init; }
    /// <summary>Upgrades of the cards in <see cref="Add"/> that still have to be created.</summary>
    public int AddUpgrades { get; init; }
    public int? DiscardSlot { get; init; }
    public CardModel? AlsoRemove { get; init; }
    /// <summary>Deck cards that get a copy.</summary>
    public IReadOnlyList<CardModel> Copy { get; init; } = Array.Empty<CardModel>();
    /// <summary>Deck cards replaced by a card of another kind, keeping their upgrades.</summary>
    public IReadOnlyList<(CardModel Card, CardModel Into)> Become { get; init; } = Array.Empty<(CardModel, CardModel)>();
    /// <summary>A relic the player owns that changes: into <see cref="Into"/>, or as <see cref="Adjust"/> does.</summary>
    public RelicModel? OwnedRelic { get; init; }
    public RelicModel? Into { get; init; }
    public Action<RelicModel>? Adjust { get; init; }
    public int MaxHpGain { get; init; }
    public RelicModel? Relic { get; init; }
    public PotionModel? Potion { get; init; }
    public int Heal { get; init; }
    public int Cost { get; init; }
}

/// <summary>Whether the shown change is what taking the option gives, or depends on what is then picked or drawn.</summary>
public enum ForecastKind
{
    Exact,
    /// <summary>With the best card picked (smithing, removal).</summary>
    Best,
    /// <summary>Average over the cards a reroll or a transform may give.</summary>
    Expected,
    /// <summary>Skip or leave: the run stays as it is, which the other changes are measured against.</summary>
    Baseline,
    /// <summary>Discarding a potion; named so it is not read as the value of drinking it.</summary>
    Discard,
}

/// <summary>Win rate change of an option, in percentage points.</summary>
public readonly record struct WinForecast(float Points, ForecastKind Kind);

/// <summary>
/// What an offered action leads to. No outcomes: nothing changes (skip). Otherwise the player gets the best of the
/// outcomes, or, when <see cref="Odds"/> is set (reroll, transform), the best of <see cref="Draws"/> random ones.
/// </summary>
public sealed record ActionForecast(int ActionId, IReadOnlyList<WhatIfChange> Outcomes)
{
    public IReadOnlyList<float>? Odds { get; init; }
    public int Draws { get; init; }
    public bool CanSkip { get; init; }
    /// <summary>
    /// A change made whatever the outcome; its effect is added to the outcomes'. A transform is scored as losing the
    /// card plus gaining a random one, which needs far fewer frames than every pair and differs by about 0.3 points.
    /// </summary>
    public WhatIfChange? Always { get; init; }

    public ForecastKind Kind =>
        Odds != null ? ForecastKind.Expected
        : Outcomes.Count > 1 ? ForecastKind.Best
        : Outcomes.Count == 1 && Outcomes[0].DiscardSlot != null && Outcomes[0].Potion == null ? ForecastKind.Discard
        : ForecastKind.Exact;
}

/// <summary>
/// Frames for "what if I take this" on rewards, the shop, treasure, ancient relics, rest sites, card removal,
/// upgrades, enchantments and transforms, and for discarding a potion. Only what the screen shows (or, for rerolls
/// and transforms, the public card pool) is added to the frame; game state is left as it was.
/// </summary>
public static class DeckWhatIf
{
    public static List<ActionForecast> Collect(Decision d, RunState run, Player player, int localSeat)
    {
        var forecasts = new List<ActionForecast>();
        bool combat = CombatManager.Instance?.IsInProgress == true;
        var declines = new List<int>();
        bool comparable = false;
        for (int i = 0; i < d.Actions.Count; i++)
        {
            LegalAction action = d.Actions[i];
            if (action.Seat != localSeat)
            {
                continue;
            }
            // In combat only discarding is forecast (the deck is not part of combat observations), and only while its
            // button is open, or every card played would evaluate it again.
            if (combat && (action.Verb != Verb.DiscardPotion || SpireUiAnchors.FindPotionButton(action) == null))
            {
                continue;
            }
            if (Declines(d, action))
            {
                declines.Add(i);
            }
            else if (Describe(d, i, player, run) is ActionForecast forecast)
            {
                forecasts.Add(forecast);
                comparable |= action.Verb != Verb.DiscardPotion || forecast.Kind != ForecastKind.Discard;
            }
        }
        // "Leaving it" is only worth showing next to something to compare it with; holding a potion is not that.
        if (comparable)
        {
            forecasts.AddRange(declines.Select(i => new ActionForecast(i, Array.Empty<WhatIfChange>())));
        }
        return forecasts;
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
    public static byte[]? Encode(FrameSource source, Decision d, WhatIfChange change, Player player, int episodeId, int stepId)
    {
        List<CardModel> deck = player.Deck.Cards.ToList();
        List<RelicModel> relics = player.Relics.ToList();
        List<PotionModel?> potions = player.PotionSlots.ToList();
        var temporary = new List<(ICardScope Scope, CardModel Card)>();
        using (PreviewCloneGuard.Enter(d))
        {
            try
            {
                foreach (CardModel card in change.Add)
                {
                    // A card from the pool (reroll) needs an owned instance.
                    deck.Add(card.IsMutable ? card : CreateOwned(card, change.AddUpgrades));
                }
                if (change.Remove != null && !deck.Remove(change.Remove))
                {
                    return null;
                }
                if (change.AlsoRemove != null && !deck.Remove(change.AlsoRemove))
                {
                    return null;
                }
                foreach (CardModel original in change.Copy)
                {
                    ICardScope? scope = original.CardScope;
                    if (scope == null)
                    {
                        return null;
                    }
                    CardModel copy = scope.CloneCard(original);
                    temporary.Add((scope, copy));
                    deck.Add(copy);
                }
                foreach ((CardModel card, CardModel into) in change.Become)
                {
                    if (!deck.Remove(card))
                    {
                        return null;
                    }
                    deck.Add(CreateOwned(into, card.CurrentUpgradeLevel));
                }
                if (change.Upgrade != null)
                {
                    int index = deck.IndexOf(change.Upgrade);
                    ICardScope? scope = change.Upgrade.CardScope;
                    if (index < 0 || scope == null)
                    {
                        return null;
                    }
                    CardModel upgraded = scope.CloneCard(change.Upgrade);
                    temporary.Add((scope, upgraded));
                    upgraded.UpgradeInternal();
                    // Without this the clone still counts as "just upgraded", unlike the card after smithing.
                    upgraded.FinalizeUpgradeInternal();
                    deck[index] = upgraded;
                }
                if (change.Enchant != null)
                {
                    int index = deck.IndexOf(change.Enchant);
                    ICardScope? scope = change.Enchant.CardScope;
                    if (index < 0 || scope == null || change.Enchantment?.CanEnchant(change.Enchant) != true)
                    {
                        return null;
                    }
                    CardModel enchanted = scope.CloneCard(change.Enchant);
                    temporary.Add((scope, enchanted));
                    // As CardCmd.Enchant does, without its history entry.
                    if (enchanted.Enchantment == null)
                    {
                        EnchantmentModel enchantment = change.Enchantment.CanonicalInstance.ToMutable();
                        enchanted.EnchantInternal(enchantment, change.EnchantAmount);
                        enchantment.ModifyCard();
                    }
                    else
                    {
                        enchanted.Enchantment.Amount += change.EnchantAmount;
                        enchanted.Enchantment.RecalculateValues();
                        enchanted.DynamicVars.RecalculateForUpgradeOrEnchant();
                    }
                    enchanted.FinalizeUpgradeInternal();
                    deck[index] = enchanted;
                }
                Decision screen = d;
                if (change.DiscardSlot is int discard)
                {
                    if (discard >= potions.Count || potions[discard] == null)
                    {
                        return null;
                    }
                    potions[discard] = null;
                    screen = WithoutPotion(d, player, discard);
                }
                if (change.Relic != null)
                {
                    RelicModel relic = change.Relic.IsMutable ? (RelicModel)change.Relic.MutableClone() : change.Relic.ToMutable();
                    relic.Owner = player;
                    relics.Add(relic);
                }
                if (change.OwnedRelic != null)
                {
                    int index = relics.IndexOf(change.OwnedRelic);
                    if (index < 0)
                    {
                        return null;
                    }
                    RelicModel relic = change.Into?.ToMutable() ?? (RelicModel)change.OwnedRelic.MutableClone();
                    relic.Owner = player;
                    change.Adjust?.Invoke(relic);
                    relics[index] = relic;
                }
                if (change.Potion != null)
                {
                    int slot = potions.IndexOf(null);
                    if (slot < 0)
                    {
                        return null;
                    }
                    PotionModel potion = change.Potion.IsMutable ? (PotionModel)change.Potion.MutableClone() : change.Potion.ToMutable();
                    potion.Owner = player;
                    potions[slot] = potion;
                }
                // A shop removal also counts towards the next removal price.
                int removals = change.Remove != null && change.Cost > 0 ? 1 : 0;
                int maxHp = player.Creature.MaxHp + change.MaxHpGain;
                int hp = Math.Min(maxHp, player.Creature.CurrentHp + change.Heal + change.MaxHpGain);
                source.Encoder.WhatIf =
                    new HypotheticalPlayer(player, deck, player.Gold - change.Cost, hp, maxHp, relics, potions);
                player.ExtraFields.CardShopRemovalsUsed += removals;
                try
                {
                    return source.Encode(screen, episodeId, stepId, 0);
                }
                finally
                {
                    player.ExtraFields.CardShopRemovalsUsed -= removals;
                }
            }
            finally
            {
                source.Encoder.WhatIf = null;
                foreach ((ICardScope scope, CardModel card) in temporary)
                {
                    scope.RemoveCard(card);
                }
            }
        }

        // An owned instance of a card, removed again with the other temporaries.
        CardModel CreateOwned(CardModel canonical, int upgrades)
        {
            CardModel created = player.RunState.CreateCard(canonical, player);
            temporary.Add((player.RunState, created));
            for (int i = 0; i < upgrades && created.IsUpgradable; i++)
            {
                created.UpgradeInternal();
                created.FinalizeUpgradeInternal();
            }
            return created;
        }
    }

    // A discarded potion can no longer be used or discarded either.
    private static Decision WithoutPotion(Decision d, Player player, int slot)
    {
        var decision = new Decision(d.Kind, null, d.ActingSeat, d.SubKind, d.Context);
        foreach (LegalAction action in d.Actions)
        {
            if (action.Source.Kind != RefKind.PotionSlot || action.Source.Index != slot
                || action.Source.PotionOwner != player)
            {
                decision.Add(action);
            }
        }
        decision.Episode = d.Episode;
        decision.Seal(allowAbandon: false);
        return decision;
    }

    private static bool Declines(Decision d, LegalAction action) =>
        action.Verb == Verb.Skip
        || (action.Verb == Verb.Proceed && d.Kind is DecisionKind.Shop or DecisionKind.Reward or DecisionKind.Treasure)
        || (action.Source.Object is CardRewardAlternative alt && alt.OptionId.Equals("Skip", StringComparison.OrdinalIgnoreCase));

    private static ActionForecast? Describe(Decision d, int actionId, Player player, RunState run)
    {
        LegalAction action = d.Actions[actionId];
        object? source = action.Source.Object;
        if (source is CardRewardAlternative { OptionId: "REROLL" } && d.Context is CardRewardContext reward)
        {
            return Reroll(actionId, reward, player, run);
        }
        if (action.Verb == Verb.DiscardPotion)
        {
            int slot = action.Source.Index;
            return action.Source.PotionOwner == player
                ? DescribePotionDiscard(d, actionId, slot, player, run)
                : null;
        }
        if (action.Verb == Verb.SelectCard && source is CardModel selected
            && d.Context is CardSelectContext { Kind: CardSelectKind.DeckTransform } transform)
        {
            return Transform(actionId, selected, transform.CardToTransformation);
        }
        IReadOnlyList<WhatIfChange>? outcomes = (d.Kind, source) switch
        {
            (DecisionKind.CardReward, CardModel card) => [AddCard(card, 0)],
            (DecisionKind.Reward, RelicReward { Relic: { } relic }) => GainRelic(relic, 0),
            (DecisionKind.Reward, PotionReward { Potion: { } potion }) => [GainPotion(potion, 0)],
            (DecisionKind.Reward, SpecialCardReward { _card: { } card }) => [AddCard(card, 0)],
            (DecisionKind.Reward, CardRemovalReward) => Removals(player, 0),
            (DecisionKind.Reward, CardUpgradeReward) => Upgrades(player),
            (DecisionKind.Shop, MerchantCardEntry { CreationResult: { } result } entry) => [AddCard(result.Card, entry.Cost)],
            (DecisionKind.Shop, MerchantRelicEntry { Model: { } relic } entry) => GainRelic(relic, entry.Cost),
            (DecisionKind.Shop, MerchantPotionEntry { Model: { } potion } entry) => [GainPotion(potion, entry.Cost)],
            (DecisionKind.Shop, MerchantCardRemovalEntry entry) => Removals(player, entry.Cost),
            (DecisionKind.Treasure, RelicModel relic) => GainRelic(relic, 0),
            // Ancient options hand out their relic; other events may show a relic they take away.
            (DecisionKind.Event, EventOption { Relic: { } relic }) when d.Context is EventContext { IsAncient: true } =>
                GainRelic(relic, 0),
            (DecisionKind.Rest, SmithRestSiteOption) => Upgrades(player),
            (DecisionKind.Rest, HealRestSiteOption) => [Heal(player)],
            (DecisionKind.Rest, RestSiteOption rest) => Campfire(rest, player),
            (DecisionKind.Bundle, IReadOnlyList<CardModel> cards) =>
                [new WhatIfChange("Bundle:" + string.Join(",", cards.Select(KeyOf))) { Add = cards }],
            (DecisionKind.CardSelect, _) => SelectionChange(d, action) is WhatIfChange change ? [change] : null,
            _ => null,
        };
        return outcomes is { Count: > 0 } ? new ActionForecast(actionId, outcomes) : null;
    }

    private static ActionForecast DescribePotionDiscard(Decision d, int actionId, int slot, Player player, RunState run)
    {
        if (!player.HasOpenPotionSlots)
        {
            List<WhatIfChange>? swaps = null;
            if (d.Kind == DecisionKind.Reward && d.Context is RewardContext rc && rc.Set != null)
            {
                List<Reward> rewards = rc.Set.Rewards;
                for (int i = 0; i < rewards.Count; i++)
                {
                    Reward r = rewards[i];
                    if (r.SuccessfullySelected || r is LinkedRewardSet || r.ParentRewardSet != null)
                    {
                        continue;
                    }
                    if (r is PotionReward { Potion: { } potion }
                        && Hook.ShouldProcurePotion(run, player.Creature.CombatState, potion, player))
                    {
                        swaps ??= new List<WhatIfChange>();
                        swaps.Add(new WhatIfChange($"Swap:{slot}:{potion.Id.Entry}:0")
                        {
                            DiscardSlot = slot,
                            Potion = potion,
                            Cost = 0,
                        });
                    }
                }
            }
            else if (d.Kind == DecisionKind.Shop && d.Context is ShopContext sc && sc.Inventory != null)
            {
                List<MerchantEntry> entries = sc.Inventory.AllEntries;
                for (int i = 0; i < entries.Count; i++)
                {
                    if (entries[i] is MerchantPotionEntry { IsStocked: true, EnoughGold: true, Model: { } potion } pe
                        && Hook.ShouldProcurePotion(run, player.Creature.CombatState, potion, player))
                    {
                        swaps ??= new List<WhatIfChange>();
                        swaps.Add(new WhatIfChange($"Swap:{slot}:{potion.Id.Entry}:{pe.Cost}")
                        {
                            DiscardSlot = slot,
                            Potion = potion,
                            Cost = pe.Cost,
                        });
                    }
                }
            }

            if (swaps is { Count: > 0 })
            {
                return new ActionForecast(actionId, swaps);
            }
        }

        return new ActionForecast(actionId, [new WhatIfChange($"Discard:{slot}") { DiscardSlot = slot }]);
    }

    private static WhatIfChange? SelectionChange(Decision d, LegalAction action)
    {
        if (action.Verb != Verb.SelectCard || d.Context is not CardSelectContext sel)
        {
            return null;
        }
        int option = action.Source.Index;
        if (option < 0 || option >= sel.Options.Count)
        {
            return null;
        }
        return sel.Kind switch
        {
            // Only the shop's removal service costs gold.
            CardSelectKind.DeckRemoval => RemoveCard(sel.Options[option],
                sel.Player.RunState.CurrentRoom is MerchantRoom ? new MerchantCardRemovalEntry(sel.Player).Cost : 0),
            CardSelectKind.DeckUpgrade => UpgradeCard(sel.Options[option]),
            CardSelectKind.DeckEnchant when sel.Enchantment != null =>
                EnchantCard(sel.Options[option], sel.Enchantment, sel.EnchantmentAmount),
            _ => null,
        };
    }

    // A transform gives a uniformly random card of the pool, unless the screen names the replacement.
    private static ActionForecast? Transform(int actionId, CardModel card, Func<CardModel, CardTransformation>? factory)
    {
        if (!card.IsTransformable)
        {
            return null;
        }
        CardTransformation transformation = factory?.Invoke(card) ?? new CardTransformation(card);
        if (transformation.Replacement is { } replacement)
        {
            return new ActionForecast(actionId, [ReplaceCard(card, replacement)]);
        }
        // A restricted random pool: the game offers none on a selection screen.
        if (transformation.ReplacementOptions != null)
        {
            return null;
        }
        List<WhatIfChange> outcomes = CardFactory.GetDefaultTransformationOptions(card, false)
            .Select(c => AddCard(c, 0)).ToList();
        return outcomes.Count == 0 ? null : new ActionForecast(actionId, outcomes)
        {
            Odds = Enumerable.Repeat(1f, outcomes.Count).ToArray(),
            Draws = 1,
            Always = RemoveCard(card, 0),
        };
    }

    // The reroll's cards are not known yet, so they are drawn from the public card pool with the base rarity odds;
    // the current rarity offset is hidden and left out.
    private static ActionForecast? Reroll(int actionId, CardRewardContext context, Player player, RunState run)
    {
        var options = context.Reward.RerollOptions;
        bool uniform = options.RarityOdds == CardRarityOddsType.Uniform;
        List<CardModel> pool = options.GetPossibleCards(player)
            .Where(c => c.IsAllowedInRun(run) && (uniform
                ? c.Rarity is not (CardRarity.Basic or CardRarity.Ancient)
                : c.Rarity is CardRarity.Common or CardRarity.Uncommon or CardRarity.Rare))
            .ToList();
        if (pool.Count == 0)
        {
            return null;
        }
        Dictionary<CardRarity, int> counts = pool.GroupBy(c => c.Rarity).ToDictionary(g => g.Key, g => g.Count());
        float[] odds = pool
            .Select(c => uniform ? 1f : CardRarityOdds.GetBaseOdds(options.RarityOdds, c.Rarity) / counts[c.Rarity])
            .ToArray();
        return new ActionForecast(actionId, pool.Select(c => AddCard(c, 0)).ToList())
        {
            Odds = odds,
            Draws = context.Options.Count,
            CanSkip = context.Reward.CanSkip,
        };
    }

    // The rest site options that relics and cards add. Digging gives a random relic and gets none.
    private static IReadOnlyList<WhatIfChange>? Campfire(RestSiteOption option, Player player)
    {
        switch (option)
        {
            case LiftRestSiteOption when player.GetRelic<Girya>() is { } girya:
                return [new("Lift") { OwnedRelic = girya, Adjust = r => ((Girya)r).TimesLifted++ }];
            case KindleRestSiteOption when player.GetRelic<PumpkinCandle>() is { } candle:
                return
                [
                    new("Kindle")
                    {
                        OwnedRelic = candle,
                        Adjust = r => ((PumpkinCandle)r).KindleCount += PumpkinCandle.kindleAmount,
                    },
                ];
            case RestoreRestSiteOption when player.GetRelic<Wuppy>() is { } wuppy:
                return [new("Restore") { OwnedRelic = wuppy, Adjust = r => ((Wuppy)r).CurrentHp = ((Wuppy)r).MaxHp }];
            case CloneRestSiteOption:
                return [new("Clone") { Copy = player.Deck.Cards.Where(c => c.Enchantment is Clone).ToList() }];
            case HatchRestSiteOption:
                return [new("Hatch") { Relic = ModelDb.Relic<Byrdpip>(), Become = Becoming<ByrdonisEgg, ByrdSwoop>(player) }];
            case EvolveRestSiteOption when player.GetRelic<Byrdpip>() is { } pip:
                return
                [
                    new("Evolve")
                    {
                        OwnedRelic = pip,
                        Into = ModelDb.Relic<Byrdine>(),
                        Become = Becoming<ByrdSwoop, GodByrd>(player),
                    },
                ];
            case CookRestSiteOption:
                return Cooking(player);
            default:
                return null;
        }
    }

    private static List<(CardModel, CardModel)> Becoming<TFrom, TInto>(Player player) where TInto : CardModel =>
        player.Deck.Cards.Where(c => c is TFrom).Select(c => (c, (CardModel)ModelDb.Card<TInto>())).ToList();

    // Cooking removes two cards and raises max HP; one outcome for each distinct pair.
    private static List<WhatIfChange> Cooking(Player player)
    {
        List<CardModel> cards = player.Deck.Cards.Where(c => c.IsRemovable).ToList();
        string[] keys = cards.Select(KeyOf).ToArray();
        var pairs = new Dictionary<(string, string), WhatIfChange>();
        for (int i = 0; i < cards.Count; i++)
        {
            for (int j = i + 1; j < cards.Count; j++)
            {
                (string, string) pair = string.CompareOrdinal(keys[i], keys[j]) <= 0 ? (keys[i], keys[j]) : (keys[j], keys[i]);
                if (!pairs.ContainsKey(pair))
                {
                    pairs.Add(pair, new WhatIfChange($"Cook:{pair.Item1}+{pair.Item2}")
                    {
                        Remove = cards[i],
                        AlsoRemove = cards[j],
                        MaxHpGain = CookRestSiteOption._maxHpGain,
                    });
                }
            }
        }
        return pairs.Values.ToList();
    }

    private static WhatIfChange AddCard(CardModel card, int cost) =>
        new($"Add:{cost}:{KeyOf(card)}") { Add = [card], Cost = cost };

    private static WhatIfChange RemoveCard(CardModel card, int cost) =>
        new($"Remove:{cost}:{KeyOf(card)}") { Remove = card, Cost = cost };

    private static WhatIfChange UpgradeCard(CardModel card) => new($"Upgrade:{KeyOf(card)}") { Upgrade = card };

    private static WhatIfChange EnchantCard(CardModel card, EnchantmentModel enchantment, int amount) =>
        new($"Enchant:{enchantment.Id.Entry}{amount}:{KeyOf(card)}")
        {
            Enchant = card,
            Enchantment = enchantment,
            EnchantAmount = amount,
        };

    private static WhatIfChange ReplaceCard(CardModel card, CardModel replacement) =>
        new($"Transform:{KeyOf(card)}>{KeyOf(replacement)}")
        {
            Remove = card,
            // A preview instance has no owner; Encode creates an owned one.
            Add = [replacement.IsMutable ? replacement.CanonicalInstance : replacement],
            AddUpgrades = replacement.CurrentUpgradeLevel,
        };

    // Offered relics stay the same instances while their screen is open, and may carry per-instance state. What a
    // relic does when picked up (add or upgrade cards, max HP, gold, ...) cannot be previewed, so those get none.
    private static WhatIfChange[] GainRelic(RelicModel relic, int cost) =>
        relic.GetType().GetMethod(nameof(RelicModel.AfterObtained), Type.EmptyTypes)!.DeclaringType != typeof(RelicModel)
            ? []
            : [new($"Relic:{cost}:{relic.Id.Entry}:{RuntimeHelpers.GetHashCode(relic)}") { Relic = relic, Cost = cost }];

    private static WhatIfChange GainPotion(PotionModel potion, int cost) =>
        new($"Potion:{cost}:{potion.Id.Entry}") { Potion = potion, Cost = cost };

    private static WhatIfChange Heal(Player player)
    {
        int amount = (int)HealRestSiteOption.GetHealAmount(player);
        return new($"Heal:{amount}") { Heal = amount };
    }

    private static List<WhatIfChange> Removals(Player player, int cost) =>
        player.Deck.Cards.Where(c => c.IsRemovable).DistinctBy(KeyOf).Select(c => RemoveCard(c, cost)).ToList();

    private static List<WhatIfChange> Upgrades(Player player) =>
        player.Deck.Cards.Where(c => c.IsUpgradable).DistinctBy(KeyOf).Select(UpgradeCard).ToList();
}
