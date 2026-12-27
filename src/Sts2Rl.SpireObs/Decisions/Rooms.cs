using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Combat;
using Sts2Rl.Inference;

namespace SpireAdvisor.Decisions;

// The legal-action enumeration of every non-CARD_SELECT decision kind, single seat, ported from SpireHost:
// each method cites its source. The enumeration reads game state only; what the host keeps as
// its own bookkeeping (rest successes, treasure page, reward set, card reward screen) is read from the real UI or the
// run's public history instead.

public static class CombatDecision
{
    private static readonly HookCache s_hooks = new HookCache();

    /// <summary>SpireHost.Driver.Combat/CombatHandler.cs Enumerate (singleplayer &amp; multiplayer co-op local seat): Ready, or the engine-wide reason.</summary>
    public static NotReady Enumerate(
        CombatManager cm,
        RunManager rm,
        RunState run,
        Player localPlayer,
        int localSeat,
        CombatContext info,
        Decision d,
        bool includeTeammateActions,
        out bool hasTeammateActions,
        out bool teammatesBusy,
        out int choosingTeammateSeat)
    {
        hasTeammateActions = false;
        teammatesBusy = false;
        choosingTeammateSeat = -1;
        NotReady engine = CombatReadiness.Engine(cm, rm, out CombatState? state);
        // Teammates' actions actively executing show as a non-interactive preview;
        // teammates choosing cards (GatheringPlayerChoice) stay non-blocking so CoopYieldGuard handles them
        // with its 10s skippable greyed preview wait.
        if (engine is NotReady.ExecutorRunning or NotReady.QueueNotEmpty)
        {
            CoopActionActivity activity = Scanner.ClassifyActionActivity(rm, run, localPlayer);
            if (activity == CoopActionActivity.LocalBusy)
            {
                return engine;
            }
            teammatesBusy = activity == CoopActionActivity.TeammateBusy;
        }
        else if (engine != NotReady.Ready)
        {
            return engine;
        }
        if (state == null)
        {
            return NotReady.NoCombat;
        }
        info.State = state;
        List<Creature> allies = state._allies;
        List<Creature> enemies = state._enemies;
        info.Creatures.Clear();
        info.Hittable.Clear();
        info.AllyCount = allies.Count;
        for (int i = 0; i < allies.Count; i++)
        {
            info.Creatures.Add(allies[i]);
            info.Hittable.Add(0);
        }
        for (int i = 0; i < enemies.Count; i++)
        {
            info.Creatures.Add(enemies[i]);
            info.Hittable.Add(0);
        }
        s_hooks.Begin(state);
        try
        {
            // Populate SeatSlot for every seat in the run so ObsEncoder has valid CombatSeatInfo for teammates.
            int nSeats = run.Players.Count;
            CombatSeatInfo? mySeat = null;
            List<CombatSeatInfo>? activeTeammates = includeTeammateActions && !teammatesBusy && nSeats > 1
                ? new List<CombatSeatInfo>(nSeats - 1)
                : null;
            for (int s = 0; s < nSeats; s++)
            {
                Player p = run.Players[s];
                CombatSeatInfo slot = info.SeatSlot(s, p);
                NotReady seatWhy = CombatReadiness.Seat(cm, rm, p, s == localSeat);
                slot.State = seatWhy;
                slot.ReadyToEndTurn = seatWhy == NotReady.ReadyToEndTurn;
                if (s == localSeat)
                {
                    mySeat = slot;
                }
                else
                {
                    if (choosingTeammateSeat < 0
                        && !teammatesBusy
                        && p.Creature.IsAlive
                        && Scanner.IsSeatGatheringChoice(rm, p.NetId))
                    {
                        choosingTeammateSeat = s;
                    }
                    if (activeTeammates != null && seatWhy == NotReady.Ready && p.Creature.IsAlive)
                    {
                        activeTeammates.Add(slot);
                    }
                }
            }
            if (mySeat == null)
            {
                mySeat = info.SeatSlot(localSeat, localPlayer);
                NotReady seatWhy = CombatReadiness.Seat(cm, rm, localPlayer, true);
                mySeat.State = seatWhy;
                mySeat.ReadyToEndTurn = seatWhy == NotReady.ReadyToEndTurn;
            }
            if (mySeat.State != NotReady.Ready)
            {
                return mySeat.State;
            }
            EnumerateSeat(rm, info, mySeat, d, includeDiscardAndEndTurn: true);

            // Read-only enumeration of active teammates' playable cards and potions so the co-op policy
            // can evaluate whether an ally should play a buff/debuff/support card first (Co-op Yield).
            if (activeTeammates != null)
            {
                int beforeCount = d.Actions.Count;
                for (int t = 0; t < activeTeammates.Count; t++)
                {
                    EnumerateSeat(rm, info, activeTeammates[t], d, includeDiscardAndEndTurn: false);
                }
                if (d.Actions.Count > beforeCount)
                {
                    hasTeammateActions = true;
                    d.ActingSeat = -1;
                }
            }
        }
        finally
        {
            s_hooks.End();
        }
        return NotReady.Ready;
    }

    private static void EnumerateSeat(RunManager rm, CombatContext info, CombatSeatInfo seat, Decision d, bool includeDiscardAndEndTurn)
    {
        int s = seat.Seat;
        Player player = seat.Player;
        Creature self = player.Creature;
        List<Creature> creatures = info.Creatures;
        int allyCount = info.AllyCount;
        IReadOnlyList<CardModel> hand = player.PlayerCombatState!.Hand.Cards;
        for (int i = 0; i < hand.Count; i++)
        {
            CardModel card = hand[i];
            bool playable = s_hooks.CanPlay(card, out UnplayableReason reason, out AbstractModel? preventer);
            seat.HandPlayable.Add(playable);
            seat.HandReason.Add(reason);
            seat.HandPreventer.Add(preventer);
            if (!playable)
            {
                continue;
            }
            GameRef source = GameRef.OfCard(card, i);
            switch (card.TargetType)
            {
                case TargetType.AnyEnemy:
                    for (int c = allyCount; c < creatures.Count; c++)
                    {
                        Creature target = creatures[c];
                        if (card.IsValidTarget(target) && IsHittable(info, c))
                        {
                            d.Add(Verb.PlayCard, s, source, GameRef.OfCreature(target, c));
                        }
                    }
                    break;
                case TargetType.AnyAlly:
                    for (int c = 0; c < allyCount; c++)
                    {
                        Creature target = creatures[c];
                        if (target.IsPlayer && !ReferenceEquals(target, self) && card.IsValidTarget(target) && IsHittable(info, c))
                        {
                            d.Add(Verb.PlayCard, s, source, GameRef.OfCreature(target, c));
                        }
                    }
                    break;
                default:
                    if (card.IsValidTarget(null))
                    {
                        d.Add(Verb.PlayCard, s, source);
                    }
                    break;
            }
        }
        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        bool beltOpen = player.CanUseOrRemovePotions && !rm.IsPotionUseLocked;
        for (int i = 0; i < slots.Count; i++)
        {
            PotionModel? potion = slots[i];
            bool usable = false;
            bool discardable = false;
            if (potion != null && beltOpen && !potion.IsQueued)
            {
                discardable = true;
                GameRef slot = GameRef.OfPotionSlot(player, i);
                if (includeDiscardAndEndTurn)
                {
                    d.Add(Verb.DiscardPotion, s, slot);
                }
                PotionUsage usage = potion.Usage;
                if ((usage == PotionUsage.CombatOnly || usage == PotionUsage.AnyTime) && potion.PassesCustomUsabilityCheck)
                {
                    int before = d.Actions.Count;
                    AddPotionUses(info, d, s, player, potion, slot);
                    usable = d.Actions.Count > before;
                }
            }
            seat.PotionUsable.Add(usable);
            seat.PotionDiscardable.Add(discardable);
        }
        if (includeDiscardAndEndTurn)
        {
            d.Add(Verb.EndTurn, s);
        }
    }

    private static void AddPotionUses(CombatContext info, Decision d, int s, Player player, PotionModel potion, GameRef slot)
    {
        Creature self = player.Creature;
        List<Creature> creatures = info.Creatures;
        int allyCount = info.AllyCount;
        switch (potion.TargetType)
        {
            case TargetType.AnyEnemy:
                for (int c = allyCount; c < creatures.Count; c++)
                {
                    Creature target = creatures[c];
                    if (potion.IsValidTarget(target) && IsHittable(info, c))
                    {
                        d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(target, c));
                    }
                }
                break;
            case TargetType.AnyPlayer:
                if (potion.CanThrowAtAlly())
                {
                    for (int c = 0; c < allyCount; c++)
                    {
                        Creature target = creatures[c];
                        if (target.IsPlayer && potion.IsValidTarget(target))
                        {
                            d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(target, c));
                        }
                    }
                }
                else if (potion.IsValidTarget(self))
                {
                    d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(self, IndexOf(creatures, self)));
                }
                break;
            case TargetType.Self:
                if (potion.IsValidTarget(self))
                {
                    d.Add(Verb.UsePotion, s, slot, GameRef.OfCreature(self, IndexOf(creatures, self)));
                }
                break;
            case TargetType.AnyAlly:
            case TargetType.TargetedNoCreature:
                break;
            default:
                if (potion.IsValidTarget(null))
                {
                    d.Add(Verb.UsePotion, s, slot);
                }
                break;
        }
    }

    private static bool IsHittable(CombatContext info, int index)
    {
        byte v = info.Hittable[index];
        if (v == 0)
        {
            v = s_hooks.IsHittable(info.Creatures[index]) ? (byte)1 : (byte)2;
            info.Hittable[index] = v;
        }
        return v == 1;
    }

    private static int IndexOf(List<Creature> creatures, Creature creature)
    {
        for (int i = 0; i < creatures.Count; i++)
        {
            if (ReferenceEquals(creatures[i], creature))
            {
                return i;
            }
        }
        return -1;
    }
}

public static class RoomDecisions
{
    /// <summary>SpireHost.Driver/MapHandler.cs Step (singleplayer &amp; multiplayer local seat). False when nothing is travelable.</summary>
    public static bool Map(RunState run, MapContext context, Decision d, int seat = 0)
    {
        ActMap map = run.Map;
        List<MapPoint> travelable = context.Travelable;
        travelable.Clear();
        context.Map = map;
        context.SeatVotes.Clear();
        if (!Hook.ShouldProceedToNextMapPoint(run))
        {
            return false;
        }
        IReadOnlyList<MapCoord> visited = run.VisitedMapCoords;
        if (visited.Count == 0)
        {
            travelable.Add(map.StartingMapPoint);
        }
        else
        {
            MapCoord last = visited[visited.Count - 1];
            if (map.SecondBossMapPoint != null && last == map.BossMapPoint.coord)
            {
                travelable.Add(map.SecondBossMapPoint);
            }
            else if (last.row == map.GetRowCount() - 1)
            {
                travelable.Add(map.BossMapPoint);
            }
            else
            {
                MapPoint? point = map.GetPoint(last);
                if (point == null)
                {
                    travelable.Add(map.StartingMapPoint);
                }
                else
                {
                    foreach (MapPoint next in MapTravel.GetTravelablePointsFrom(run, point))
                    {
                        travelable.Add(next);
                    }
                }
            }
        }
        if (travelable.Count == 0)
        {
            return false;
        }
        travelable.Sort(static (a, b) => a.coord.row != b.coord.row ? a.coord.row.CompareTo(b.coord.row) : a.coord.col.CompareTo(b.coord.col));
        if (run.Players.Count > 1 && RunManager.Instance?.MapSelectionSynchronizer is { } mapSync)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                MapPoint? voted = null;
                try
                {
                    var mv = mapSync.GetVote(run.Players[s]);
                    if (mv.HasValue)
                    {
                        voted = map.GetPoint(mv.Value.coord);
                    }
                }
                catch { }
                context.SeatVotes.Add(voted);
            }
        }
        d.Reset(DecisionKind.Map, null, actingSeat: seat, context: context);
        for (int i = 0; i < travelable.Count; i++)
        {
            d.Add(Verb.Travel, seat, GameRef.OfMapPoint(travelable[i]));
        }
        return true;
    }

    /// <summary>SpireHost.Driver.Rooms/Rewards.cs RewardFrame.Build (the set and terminal flag of the open NRewardsScreen).</summary>
    public static void Reward(RunState run, RewardsSet set, RewardContext context, Decision d, int seat = 0)
    {
        Player player = set.Player;
        d.Reset(DecisionKind.Reward, null, actingSeat: seat, context: context);
        List<Reward> rewards = set.Rewards;
        bool anyUntaken = false;
        for (int i = 0; i < rewards.Count; i++)
        {
            Reward r = rewards[i];
            if (r.SuccessfullySelected)
            {
                continue;
            }
            anyUntaken = true;
            if (r is LinkedRewardSet || r.ParentRewardSet != null)
            {
                // BaseLib and other content mods may add CustomLinkedRewardSet; skip gracefully instead of crashing the reward screen.
                continue;
            }
            if (!IsTakeEffective(r, player, run))
            {
                continue;
            }
            d.Add(Verb.ChooseOption, seat, GameRef.OfReward(r, i), flags: r is GoldReward ? ActionFlags.AutoGold : ActionFlags.None);
        }
        bool skipDisallowed = set.DisallowSkipping && anyUntaken;
        if (!skipDisallowed && Hook.ShouldProceedToNextMapPoint(run))
        {
            d.Add(Verb.Proceed, seat);
        }
    }

    /// <summary>Rewards.cs RewardFrame.IsTakeEffective.</summary>
    public static bool IsTakeEffective(Reward r, Player player, RunState run)
    {
        switch (r)
        {
            case PotionReward pr:
                return !(!player.HasOpenPotionSlots && pr.Potion != null && Hook.ShouldProcurePotion(run, player.Creature.CombatState, pr.Potion, player));
            case CardUpgradeReward:
                return AnyDeckCard(player, upgradable: true);
            case CardRemovalReward:
                return AnyDeckCard(player, upgradable: false);
            default:
                return true;
        }
    }

    public static bool AnyDeckCard(Player player, bool upgradable)
    {
        IReadOnlyList<CardModel> deck = player.Deck.Cards;
        for (int i = 0; i < deck.Count; i++)
        {
            if (upgradable ? deck[i].IsUpgradable : deck[i].IsRemovable)
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Rewards.cs CardRewardSelector.GetSelectedCardReward: one holder per card, one button per alternative. The open
    /// NCardRewardSelectionScreen holds the cards and the alternatives it shows (RefreshOptions regenerates them after a
    /// reroll, so a REROLL that is no longer generated is not among them - the host filters the same).
    /// </summary>
    public static void CardReward(CardReward reward, IReadOnlyList<CardCreationResult> options, IReadOnlyList<CardRewardAlternative> shown,
        CardRewardContext context, List<CardRewardAlternative> exposed, Decision d, int seat = 0)
    {
        exposed.Clear();
        for (int k = 0; k < shown.Count; k++)
        {
            CardRewardAlternative alt = shown[k];
            if (alt.OptionId == "REROLL" && !reward.CanReroll)
            {
                continue;
            }
            exposed.Add(alt);
        }
        context.Reward = reward;
        context.Options = options;
        context.Alternatives = exposed;
        d.Reset(DecisionKind.CardReward, null, actingSeat: seat, context: context);
        for (int i = 0; i < options.Count; i++)
        {
            d.Add(Verb.PickOfferCard, seat, GameRef.OfCard(options[i].Card, i));
        }
        for (int k = 0; k < exposed.Count; k++)
        {
            d.Add(Verb.ChooseOption, seat, GameRef.OfCardRewardAlt(exposed[k], k));
        }
    }

    /// <summary>SpireHost.Driver.Rooms/Shop.cs ShopHandler.Step. Null = not askable now (LordsParasol running, purchase in flight).</summary>
    public static string? Shop(Player player, RunState run, MerchantInventory inventory, ShopContext context, Decision d, int seat = 0)
    {
        IReadOnlyList<RelicModel> relics = player.Relics;
        for (int i = 0; i < relics.Count; i++)
        {
            if (relics[i] is LordsParasol parasol && parasol.LastPurchaseEverythingTask is System.Threading.Tasks.Task t && !t.IsCompleted)
            {
                return "LordsParasol";
            }
        }
        if (inventory._purchaseInFlight)
        {
            return "purchase";
        }
        context.Inventory = inventory;
        context.FakeMerchant = false;
        d.Reset(DecisionKind.Shop, null, actingSeat: seat, context: context);
        List<MerchantEntry> entries = inventory.AllEntries;
        for (int i = 0; i < entries.Count; i++)
        {
            MerchantEntry e = entries[i];
            if (IsPurchasable(e, player, run))
            {
                d.Add(Verb.ChooseOption, seat, GameRef.OfShopEntry(e, i));
            }
        }
        d.Add(Verb.Proceed, seat);
        return null;
    }

    private static bool IsPurchasable(MerchantEntry e, Player player, RunState run)
    {
        if (!e.IsStocked || !e.EnoughGold)
        {
            return false;
        }
        switch (e)
        {
            case MerchantPotionEntry pe:
                return pe.Model != null && player.HasOpenPotionSlots && Hook.ShouldProcurePotion(run, player.Creature.CombatState, pe.Model, player);
            case MerchantCardRemovalEntry:
                return AnyDeckCard(player, upgradable: false);
            default:
                return true;
        }
    }

    /// <summary>SpireHost.Driver.Events/EventRoomHandler.cs ShopStep (FakeMerchant before its fight).</summary>
    public static void FakeMerchantShop(FakeMerchant fm, ShopContext context, Decision d, int seat = 0)
    {
        MerchantInventory inventory = fm.Inventory ?? throw new InvalidOperationException("FakeMerchant has no inventory");
        context.Inventory = inventory;
        context.FakeMerchant = true;
        d.Reset(DecisionKind.Shop, null, actingSeat: seat, context: context);
        List<MerchantEntry> entries = inventory.AllEntries;
        for (int i = 0; i < entries.Count; i++)
        {
            MerchantEntry e = entries[i];
            if (e.IsStocked && e.EnoughGold)
            {
                d.Add(Verb.ChooseOption, seat, GameRef.OfShopEntry(e, i));
            }
        }
        d.Add(Verb.Proceed, seat);
    }

    /// <summary>
    /// SpireHost.Driver.Rooms/Rest.cs RestHandler.Step. Successes = the successful choices of this
    /// visit, which RestSiteSynchronizer.ChooseOption records in the run history entry of this map point (:192).
    /// </summary>
    public static bool Rest(RunState run, Player player, RestContext context, Decision d, int seat = 0)
    {
        IReadOnlyList<RestSiteOption> options = RunManager.Instance.RestSiteSynchronizer.GetOptionsForPlayer(player);
        int successes = run.CurrentMapPointHistoryEntry?.GetEntry(player.NetId).RestSiteChoices.Count ?? 0;
        context.Options = options;
        context.Successes = successes;
        d.Reset(DecisionKind.Rest, null, actingSeat: seat, context: context);
        for (int i = 0; i < options.Count; i++)
        {
            if (!options[i].IsEnabled)
            {
                continue;
            }
            if (options[i] is MendRestSiteOption)
            {
                // One action per teammate seat, matching SpireHost.Driver.Rooms/Rest.cs (aux = target seat).
                for (int t = 0; t < run.Players.Count; t++)
                {
                    if (t != seat)
                    {
                        d.Add(Verb.ChooseOption, seat, GameRef.OfRestOption(options[i], i), aux: t);
                    }
                }
                continue;
            }
            d.Add(Verb.ChooseOption, seat, GameRef.OfRestOption(options[i], i));
        }
        if (successes > 0 || options.Count == 0)
        {
            d.Add(Verb.Proceed, seat);
        }
        return d.Actions.Count > 0;
    }

    /// <summary>SpireHost.Driver.Events/EventRoomHandler.cs Step (not a FakeMerchant shop).</summary>
    public static bool Event(EventModel ev, Player owner, EventContext context, Decision d, int seat = 0)
    {
        context.BeginPage(ev);
        context.SeatVotes.Clear();
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run != null && run.Players.Count > 1 && ev.IsShared && RunManager.Instance?.EventSynchronizer is { } evSync)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                int v = -1;
                try
                {
                    uint? pv = evSync.GetPlayerVote(run.Players[s]);
                    if (pv.HasValue)
                    {
                        v = (int)pv.Value;
                    }
                }
                catch { }
                context.SeatVotes.Add(v);
            }
        }
        d.Reset(DecisionKind.Event, null, actingSeat: seat, context: context);
        if (ev.IsFinished)
        {
            context.AddSynthesizedProceed();
            d.Add(Verb.Proceed, seat);
            return true;
        }
        IReadOnlyList<EventOption> options = ev.CurrentOptions;
        for (int i = 0; i < options.Count; i++)
        {
            EventOption o = options[i];
            bool willKill = o.WillKillPlayer?.Invoke(owner) ?? false;
            EventOptionInfo view = context.AddOption(o, i, willKill);
            if (o.IsLocked)
            {
                continue;
            }
            if (o.WasChosen && o.DisableOnChosen)
            {
                continue;
            }
            view.Legal = true;
            d.Add(Verb.ChooseOption, seat, GameRef.OfEventOption(o, i));
        }
        return d.Actions.Count > 0;
    }

    /// <summary>SpireHost.Driver.Events/Frames.cs CrystalFrame.Build.</summary>
    public static void Crystal(CrystalSphereMinigame m, CrystalContext context, Decision d, int seat = 0)
    {
        context.Minigame = m;
        context.FillPublicView();
        d.Reset(DecisionKind.Crystal, null, actingSeat: seat, context: context);
        CrystalSphereCell[,] cells = m.cells;
        int w = cells.GetLength(0);
        int h = cells.GetLength(1);
        for (int y = 0; y < h; y++)
        {
            for (int x = 0; x < w; x++)
            {
                CrystalSphereCell c = cells[x, y];
                if (!c.IsHidden)
                {
                    continue;
                }
                GameRef cell = GameRef.OfCrystalCell(c, y * w + x);
                d.Add(Verb.CrystalClick, seat, cell, aux: (int)CrystalSphereMinigame.CrystalSphereToolType.Small);
                d.Add(Verb.CrystalClick, seat, cell, aux: (int)CrystalSphereMinigame.CrystalSphereToolType.Big);
            }
        }
    }

    /// <summary>SpireHost.Driver.Events/Frames.cs BundleFrame.Build.</summary>
    public static void Bundle(Player player, IReadOnlyList<IReadOnlyList<CardModel>> bundles, bool canSkip, BundleContext context, Decision d, int seat = 0)
    {
        context.Player = player;
        context.Bundles = bundles;
        context.CanSkip = canSkip;
        d.Reset(DecisionKind.Bundle, null, actingSeat: seat, context: context);
        for (int i = 0; i < bundles.Count; i++)
        {
            d.Add(Verb.ChooseOption, seat, GameRef.OfBundle(bundles[i], i));
        }
        if (canSkip)
        {
            d.Add(Verb.Skip, seat);
        }
    }

    /// <summary>SpireHost.Driver.Rooms/Treasure.cs TreasureHandler.Step, the three pages.</summary>
    public static void Treasure(TreasureRoom room, TreasurePhase page, IReadOnlyList<RelicModel> relics, bool finished, TreasureContext context, Decision d, int seat = 0)
    {
        context.Room = room;
        context.Finished = finished;
        context.SeatVotes.Clear();
        context.Relics = page == TreasurePhase.Relic && !finished ? relics : Array.Empty<RelicModel>();
        d.Reset(DecisionKind.Treasure, null, actingSeat: seat, subKind: (int)page, context: context);
        if (page == TreasurePhase.Chest)
        {
            d.Add(Verb.OpenChest, seat);
            return;
        }
        if (finished)
        {
            d.Add(Verb.Proceed, seat);
            return;
        }
        for (int i = 0; i < relics.Count; i++)
        {
            d.Add(Verb.ChooseOption, seat, GameRef.OfTreasureRelic(relics[i], i));
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        bool multi = run != null && run.Players.Count > 1;
        if (multi && RunManager.Instance?.TreasureRoomRelicSynchronizer is { } trSync)
        {
            for (int s = 0; s < run!.Players.Count; s++)
            {
                int v = -1;
                try
                {
                    var pv = trSync.GetPlayerVote(run.Players[s]);
                    if (pv != null && pv.voteReceived && pv.index.HasValue)
                    {
                        v = pv.index.Value;
                    }
                }
                catch { }
                context.SeatVotes.Add(v);
            }
        }
        else if (!multi)
        {
            d.Add(Verb.Skip, seat);
        }
    }

    /// <summary>
    /// SpireHost.Driver.Rooms/Potions.cs OutOfCombatPotions.Extend: out-of-combat use / discard on MAP / SHOP / REST /
    /// EVENT / REWARD / TREASURE frames (never on nested selection frames).
    /// </summary>
    public static void ExtendPotions(RunState run, Player player, Decision d, int seat = 0)
    {
        if (CombatManager.Instance.IsInProgress || run.IsGameOver || RunManager.Instance.IsPotionUseLocked)
        {
            return;
        }
        if (player.Creature.IsDead || !player.CanUseOrRemovePotions)
        {
            return;
        }
        IReadOnlyList<PotionModel?> slots = player.PotionSlots;
        for (int i = 0; i < slots.Count; i++)
        {
            PotionModel? p = slots[i];
            if (p == null || p.IsQueued || p.HasBeenRemovedFromState)
            {
                continue;
            }
            d.Add(Verb.DiscardPotion, seat, GameRef.OfPotionSlot(player, i), payload: p);
            if (TryUiUse(p, player, run, d.Kind, out Creature? target))
            {
                d.Add(Verb.UsePotion, seat, GameRef.OfPotionSlot(player, i), payload: target);
            }
        }
    }

    public static bool TryUiUse(PotionModel p, Player owner, RunState run, DecisionKind kind, out Creature? target)
    {
        target = null;
        // Vanilla FoulPotion.PassesCustomUsabilityCheck flips false whenever NMerchantInventory.IsOpen == true
        // (e.g., after buying any item in a shop) and wrongly returns true on MAP over a MerchantRoom.
        // Match SpireHost (RoomsPatches.cs / EventPatches.cs): legal throughout Shop frames in MerchantRoom
        // or pre-fight FakeMerchant; Assist.cs automatically closes the shop rug before throwing.
        bool customOk = p is FoulPotion
            ? kind == DecisionKind.Shop && (
                  run.CurrentRoom is MerchantRoom
                  || (run.CurrentRoom is EventRoom er && er.LocalMutableEvent is FakeMerchant fm && !fm.StartedFight))
            : p.PassesCustomUsabilityCheck;
        if (p.Usage != PotionUsage.AnyTime || !customOk)
        {
            return false;
        }
        TargetType tt = p.TargetType;
        Creature self = owner.Creature;
        if (tt == TargetType.AnyEnemy || p.CanThrowAtAlly())
        {
            return false;
        }
        Creature? uiTarget = tt == TargetType.Self ? self : null;
        Creature? enqueued = uiTarget ?? (p.IsValidTarget(self) ? self : null);
        Creature? atExecution = enqueued != null ? enqueued.Player!.Creature : (tt != TargetType.TargetedNoCreature ? self : null);
        if (!p.IsValidTarget(atExecution))
        {
            return false;
        }
        target = uiTarget;
        return true;
    }
}
