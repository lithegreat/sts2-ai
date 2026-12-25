using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Entities.Players;
using SpireAdvisor.Advisor;
using SpireHost.Driver;

namespace Sts2AiAutoPlay;

/// <summary>
/// Predicted win rate per offered deck change on the current screen, filled one evaluation per tick. After the
/// player takes one, the prediction is logged next to the win rate that actually followed.
/// </summary>
internal sealed class WhatIfForecast
{
    private ulong _state;
    private List<DeckChange> _changes = new();
    private Dictionary<string, float> _winByKey = new(StringComparer.Ordinal);
    private Snapshot? _toVerify;

    private sealed record Snapshot(
        int Floor,
        float Win,
        List<string> Deck,
        List<DeckChange> Changes,
        Dictionary<string, float> WinByKey);

    /// <summary>Starts over when the screen changed; otherwise keeps what was already evaluated.</summary>
    public void Begin(ulong state, Decision decision, int localSeat)
    {
        if (state == _state)
        {
            return;
        }
        _state = state;
        _changes = DeckWhatIf.Collect(decision, localSeat);
        _winByKey = new Dictionary<string, float>(StringComparer.Ordinal);
    }

    public DeckChange? Next() => _changes.FirstOrDefault(c => !_winByKey.ContainsKey(c.Key));

    /// <summary>NaN marks a change that could not be evaluated, so it is not retried.</summary>
    public void Store(DeckChange change, float winProbability) => _winByKey[change.Key] = winProbability;

    /// <summary>Action id to predicted win rate change in percentage points; null when nothing applies.</summary>
    public Dictionary<int, float>? Deltas(float baselineWin)
    {
        Dictionary<int, float>? deltas = null;
        foreach (DeckChange change in _changes)
        {
            if (_winByKey.TryGetValue(change.Key, out float win) && float.IsFinite(win) && float.IsFinite(baselineWin))
            {
                (deltas ??= new())[change.ActionId] = MathF.Round(win * 100f, 1) - MathF.Round(baselineWin * 100f, 1);
            }
        }
        return deltas;
    }

    public void Verify(Player player, int floor, float win)
    {
        if (!float.IsFinite(win))
        {
            return;
        }
        if (_toVerify is Snapshot before)
        {
            if (before.Floor != floor)
            {
                _toVerify = null;
            }
            else
            {
                Report(before, DeckKeys(player), win);
            }
        }
        if (_changes.Count > 0)
        {
            _toVerify = new Snapshot(floor, win, DeckKeys(player), _changes, _winByKey);
        }
    }

    public void Reset()
    {
        _state = 0;
        _changes = new();
        _winByKey = new(StringComparer.Ordinal);
        _toVerify = null;
    }

    private static List<string> DeckKeys(Player player) => player.Deck.Cards.Select(DeckWhatIf.KeyOf).ToList();

    private void Report(Snapshot before, List<string> now, float win)
    {
        List<string> added = new(now);
        List<string> removed = new();
        foreach (string key in before.Deck)
        {
            if (!added.Remove(key))
            {
                removed.Add(key);
            }
        }
        if (added.Count == 0 && removed.Count == 0)
        {
            return;
        }
        _toVerify = null;

        DeckChange? taken = before.Changes.FirstOrDefault(c => c.Kind switch
        {
            DeckChangeKind.Add => removed.Count == 0 && added.Count == 1 && added[0] == c.CardKey,
            DeckChangeKind.Remove => added.Count == 0 && removed.Count == 1 && removed[0] == c.CardKey,
            _ => added.Count == 1 && removed.Count == 1 && removed[0] == c.CardKey,
        });
        if (taken != null && before.WinByKey.TryGetValue(taken.Key, out float predicted) && float.IsFinite(predicted))
        {
            GD.Print($"[Sts2AiAutoPlay] What-if check: {taken.Kind} {taken.CardKey} " +
                $"predicted {(predicted - before.Win) * 100f:+0.0;-0.0;0.0} actual {(win - before.Win) * 100f:+0.0;-0.0;0.0}");
        }
    }
}
