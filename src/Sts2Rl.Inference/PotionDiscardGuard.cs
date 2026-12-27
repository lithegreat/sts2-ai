using System;
using System.Collections.Generic;

namespace Sts2Rl.Inference;

public enum PotionDiscardScene
{
    Other = 0,
    Combat = 1,
    Map = 2,
    Rest = 3,
    Reward = 4,
    Shop = 5,
    Event = 6,
}

public readonly record struct PotionSlotAction(int ActionIndex, int SlotIndex, string PotionId);

public sealed class PotionDiscardContext
{
    public PotionDiscardScene Scene { get; init; }
    public bool BeltFull { get; init; }
    public bool HasSozu { get; init; }
    public IReadOnlyCollection<string> OwnedRelicIds { get; init; } = Array.Empty<string>();
    public bool HasUnclaimedProcurablePotionReward { get; init; }
    public bool ShopHasAffordableProcurablePotion { get; init; }
    public IReadOnlyCollection<int>? ShopBoughtSlots { get; init; }
    public string? EventId { get; init; }
    public bool EventIsFinished { get; init; }
    public bool EventHasPotionOption { get; init; }
    public IReadOnlyList<PotionSlotAction> DiscardActions { get; init; } = Array.Empty<PotionSlotAction>();
    public IReadOnlyList<PotionSlotAction> UseActions { get; init; } = Array.Empty<PotionSlotAction>();
}

/// <summary>
/// Tracks potion slots acquired during the current Shop visit so the AI never buys a potion
/// and immediately discards it on the same shop screen (mirrors SpireAdvisor v1.9.0 ux_guard.py).
/// </summary>
public sealed class ShopPotionPurchaseTracker
{
    private readonly Dictionary<int, string> _boughtSlots = new();
    private readonly Dictionary<int, string> _lastShopOwned = new();
    private bool _inShop;
    private int _lastFloor = int.MinValue;
    private int _lastShopGold = int.MinValue;

    private bool _hasPendingBuy;
    private readonly Dictionary<int, string> _pendingPreSlots = new();
    private string _pendingBuyPotionId = string.Empty;

    public IReadOnlyCollection<int> BoughtSlots => _boughtSlots.Keys;

    public void Reset()
    {
        _boughtSlots.Clear();
        _lastShopOwned.Clear();
        _inShop = false;
        _lastFloor = int.MinValue;
        _lastShopGold = int.MinValue;
        ClearPendingBuy();
    }

    public void RecordPendingPurchase(IReadOnlyDictionary<int, string> preOwnedBySlot, string potionId)
    {
        _pendingPreSlots.Clear();
        foreach (var kv in preOwnedBySlot)
        {
            _pendingPreSlots[kv.Key] = kv.Value;
        }
        _pendingBuyPotionId = potionId ?? string.Empty;
        _hasPendingBuy = true;
    }

    public void Sync(PotionDiscardScene scene, int totalFloor, int gold, IReadOnlyDictionary<int, string> ownedBySlot)
    {
        if (scene == PotionDiscardScene.Map || (_lastFloor != int.MinValue && totalFloor != _lastFloor))
        {
            _boughtSlots.Clear();
            _lastShopOwned.Clear();
            _inShop = false;
            _lastShopGold = int.MinValue;
            ClearPendingBuy();
            _lastFloor = totalFloor;
            return;
        }

        _lastFloor = totalFloor;
        if (scene != PotionDiscardScene.Shop)
        {
            return;
        }

        if (_hasPendingBuy)
        {
            var newSlots = new List<(int Slot, string Pid)>();
            foreach (var kv in ownedBySlot)
            {
                if (!_pendingPreSlots.ContainsKey(kv.Key))
                {
                    newSlots.Add((kv.Key, kv.Value));
                }
            }
            if (newSlots.Count > 0)
            {
                bool matchedAny = false;
                if (!string.IsNullOrEmpty(_pendingBuyPotionId))
                {
                    for (int i = 0; i < newSlots.Count; i++)
                    {
                        if (string.Equals(newSlots[i].Pid, _pendingBuyPotionId, StringComparison.OrdinalIgnoreCase))
                        {
                            _boughtSlots[newSlots[i].Slot] = newSlots[i].Pid;
                            matchedAny = true;
                        }
                    }
                }
                if (!matchedAny)
                {
                    for (int i = 0; i < newSlots.Count; i++)
                    {
                        _boughtSlots[newSlots[i].Slot] = newSlots[i].Pid;
                    }
                }
            }
            else if (_inShop && gold < _lastShopGold)
            {
                foreach (var kv in ownedBySlot)
                {
                    if (!_lastShopOwned.TryGetValue(kv.Key, out string? prev)
                        || !string.Equals(prev, kv.Value, StringComparison.OrdinalIgnoreCase))
                    {
                        _boughtSlots[kv.Key] = kv.Value;
                    }
                }
            }
            // By the time Sync runs on a quiet shop decision, the pending purchase has either settled or failed.
            ClearPendingBuy();
        }
        else if (_inShop && gold < _lastShopGold)
        {
            // Also detect manual potion purchases made by the player in Advisor mode on the same shop visit.
            foreach (var kv in ownedBySlot)
            {
                if (!_lastShopOwned.TryGetValue(kv.Key, out string? prev)
                    || !string.Equals(prev, kv.Value, StringComparison.OrdinalIgnoreCase))
                {
                    _boughtSlots[kv.Key] = kv.Value;
                }
            }
        }

        if (_boughtSlots.Count > 0)
        {
            List<int>? stale = null;
            foreach (var kv in _boughtSlots)
            {
                if (!ownedBySlot.TryGetValue(kv.Key, out string? cur)
                    || !string.Equals(cur, kv.Value, StringComparison.OrdinalIgnoreCase))
                {
                    stale ??= new List<int>();
                    stale.Add(kv.Key);
                }
            }
            if (stale != null)
            {
                for (int i = 0; i < stale.Count; i++)
                {
                    _boughtSlots.Remove(stale[i]);
                }
            }
        }

        _lastShopOwned.Clear();
        foreach (var kv in ownedBySlot)
        {
            _lastShopOwned[kv.Key] = kv.Value;
        }
        _lastShopGold = gold;
        _inShop = true;
    }

    private void ClearPendingBuy()
    {
        _hasPendingBuy = false;
        _pendingPreSlots.Clear();
        _pendingBuyPotionId = string.Empty;
    }
}

/// <summary>
/// Pure managed potion-discard UX guard aligned with SpireAdvisor v1.9.0 (ux_guard.py / cycle.py).
/// Only uses public player-visible information; zero hidden state.
/// </summary>
public static class PotionDiscardGuard
{
    public const string EntropicBrewId = "ENTROPIC_BREW";

    public static HashSet<string> NoPotionProcureRelics => UxGuardTables.NoPotionProcureRelics;
    public static HashSet<string> ExemptCombatRelics => UxGuardTables.ExemptCombatRelics;
    public static HashSet<string> ExemptNonCombatRelics => UxGuardTables.ExemptNonCombatRelics;
    public static HashSet<string> ExemptNonCombatFullRelics => UxGuardTables.ExemptNonCombatFullRelics;
    public static HashSet<string> PostVictoryEvents => UxGuardTables.PostVictoryEvents;
    public static HashSet<string> EventPotionOptionKeys => UxGuardTables.EventPotionOptionKeys;
    public static HashSet<string> PotionGrantingRelics => UxGuardTables.PotionGrantingRelics;

    public static bool HasNoPotionProcureRelic(IReadOnlyCollection<string> ownedRelicIds)
    {
        foreach (string id in ownedRelicIds)
        {
            if (NoPotionProcureRelics.Contains(id))
            {
                return true;
            }
        }
        return false;
    }

    public static bool HasExemptRelic(IReadOnlyCollection<string> ownedRelicIds, PotionDiscardScene scene, bool beltFull)
    {
        bool inCombat = scene == PotionDiscardScene.Combat;
        foreach (string id in ownedRelicIds)
        {
            if (inCombat)
            {
                if (ExemptCombatRelics.Contains(id))
                {
                    return true;
                }
            }
            else
            {
                if (ExemptNonCombatRelics.Contains(id))
                {
                    return true;
                }
                if (beltFull && ExemptNonCombatFullRelics.Contains(id))
                {
                    return true;
                }
            }
        }
        return false;
    }

    public static List<int> GetBannedActionIndices(PotionDiscardContext ctx)
    {
        var bans = new List<int>();
        if (ctx.DiscardActions.Count == 0)
        {
            return bans;
        }

        bool hasSozu = ctx.HasSozu || HasNoPotionProcureRelic(ctx.OwnedRelicIds);
        bool isPostVictoryEvent = ctx.Scene == PotionDiscardScene.Event
            && !string.IsNullOrEmpty(ctx.EventId)
            && PostVictoryEvents.Contains(ctx.EventId);

        if (isPostVictoryEvent)
        {
            for (int i = 0; i < ctx.DiscardActions.Count; i++)
            {
                bans.Add(ctx.DiscardActions[i].ActionIndex);
            }
            return bans;
        }

        bool hasExemptRelic = HasExemptRelic(ctx.OwnedRelicIds, ctx.Scene, ctx.BeltFull);
        if (hasExemptRelic && ctx.Scene != PotionDiscardScene.Shop)
        {
            return bans;
        }

        // ENTROPIC_BREW discard-before-drink exemption: discarding another potion before drinking a usable
        // EntropicBrew yields an extra random potion even when the belt is not full. Never discard a lone
        // EntropicBrew itself under this exemption.
        HashSet<int>? entropicExemptActions = null;
        if (!hasSozu && ctx.UseActions.Count > 0)
        {
            HashSet<int>? usableEntropicSlots = null;
            for (int i = 0; i < ctx.UseActions.Count; i++)
            {
                if (string.Equals(ctx.UseActions[i].PotionId, EntropicBrewId, StringComparison.OrdinalIgnoreCase))
                {
                    usableEntropicSlots ??= new HashSet<int>();
                    usableEntropicSlots.Add(ctx.UseActions[i].SlotIndex);
                }
            }
            if (usableEntropicSlots != null && usableEntropicSlots.Count > 0)
            {
                entropicExemptActions = new HashSet<int>();
                if (usableEntropicSlots.Count >= 2)
                {
                    for (int i = 0; i < ctx.DiscardActions.Count; i++)
                    {
                        entropicExemptActions.Add(ctx.DiscardActions[i].ActionIndex);
                    }
                }
                else
                {
                    for (int i = 0; i < ctx.DiscardActions.Count; i++)
                    {
                        PotionSlotAction da = ctx.DiscardActions[i];
                        if (!usableEntropicSlots.Contains(da.SlotIndex))
                        {
                            entropicExemptActions.Add(da.ActionIndex);
                        }
                    }
                }
            }
        }

        bool IsEntropicExempt(int actionIndex) => entropicExemptActions != null && entropicExemptActions.Contains(actionIndex);

        switch (ctx.Scene)
        {
            case PotionDiscardScene.Reward:
                if (ctx.BeltFull && !hasSozu && ctx.HasUnclaimedProcurablePotionReward)
                {
                    return bans;
                }
                break;

            case PotionDiscardScene.Shop:
            {
                bool canBuyPotion = ctx.BeltFull && !hasSozu && ctx.ShopHasAffordableProcurablePotion;
                HashSet<int>? boughtSet = ctx.ShopBoughtSlots is { Count: > 0 }
                    ? (ctx.ShopBoughtSlots as HashSet<int> ?? new HashSet<int>(ctx.ShopBoughtSlots))
                    : null;
                for (int i = 0; i < ctx.DiscardActions.Count; i++)
                {
                    PotionSlotAction da = ctx.DiscardActions[i];
                    if (boughtSet != null && boughtSet.Contains(da.SlotIndex))
                    {
                        bans.Add(da.ActionIndex);
                    }
                    else if (!hasExemptRelic && !canBuyPotion && !IsEntropicExempt(da.ActionIndex))
                    {
                        bans.Add(da.ActionIndex);
                    }
                }
                return bans;
            }

            case PotionDiscardScene.Event:
                if (!ctx.EventIsFinished && ctx.BeltFull && !hasSozu && ctx.EventHasPotionOption)
                {
                    return bans;
                }
                break;

            // Combat, Map, Rest, Treasure, Other: never allow discarding unless exempted above.
            default:
                break;
        }

        for (int i = 0; i < ctx.DiscardActions.Count; i++)
        {
            int actIdx = ctx.DiscardActions[i].ActionIndex;
            if (!IsEntropicExempt(actIdx))
            {
                bans.Add(actIdx);
            }
        }
        return bans;
    }
}
