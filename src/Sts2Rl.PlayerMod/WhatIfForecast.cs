using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using MegaCrit.Sts2.Core.Entities.Players;
using SpireAdvisor.Advisor;
using SpireHost.Driver;
using Sts2Rl.Inference;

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
    private Dictionary<string, float> _shownByKey = new(StringComparer.Ordinal);
    private float[] _probabilities = [];
    private Snapshot? _toVerify;

    private sealed record Snapshot(
        int Floor,
        float Win,
        List<string> Deck,
        List<DeckChange> Changes,
        Dictionary<string, float> WinByKey,
        Dictionary<string, float> ShownByKey);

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
        _shownByKey = new Dictionary<string, float>(StringComparer.Ordinal);
        _probabilities = [];
    }

    /// <summary>The next change to evaluate, likeliest first.</summary>
    public DeckChange? Next() => _changes.Where(c => !_winByKey.ContainsKey(c.Key)).MaxBy(Probability);

    /// <summary>NaN marks a change that could not be evaluated, so it is not retried.</summary>
    public void Store(DeckChange change, float winProbability) => _winByKey[change.Key] = winProbability;

    /// <summary>
    /// Action id to predicted win rate change in percentage points; null until the likely choices are evaluated.
    /// </summary>
    public Dictionary<int, float>? Deltas(float[] probabilities, float currentWin)
    {
        _probabilities = probabilities;
        if (_changes.Count == 0 || !float.IsFinite(currentWin))
        {
            return null;
        }

        var weights = new float[_changes.Count];
        var wins = new float[_changes.Count];
        for (int i = 0; i < _changes.Count; i++)
        {
            weights[i] = Probability(_changes[i]);
            bool done = _winByKey.TryGetValue(_changes[i].Key, out float win);
            wins[i] = !done ? float.NaN : float.IsFinite(win) ? win : currentWin;
        }
        float expected = WinRateDelta.ExpectedWin(weights, wins, currentWin);
        if (!float.IsFinite(expected))
        {
            return null;
        }

        var deltas = new Dictionary<int, float>();
        foreach (DeckChange change in _changes)
        {
            if (_winByKey.TryGetValue(change.Key, out float win) && float.IsFinite(win))
            {
                float delta = MathF.Round((win - expected) * 100f, 1);
                deltas[change.ActionId] = delta;
                _shownByKey[change.Key] = delta;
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
            _toVerify = new Snapshot(floor, win, DeckKeys(player), _changes, _winByKey, _shownByKey);
        }
    }

    public void Reset()
    {
        _state = 0;
        _changes = new();
        _winByKey = new(StringComparer.Ordinal);
        _shownByKey = new(StringComparer.Ordinal);
        _probabilities = [];
        _toVerify = null;
    }

    private float Probability(DeckChange change) =>
        change.ActionId < _probabilities.Length ? _probabilities[change.ActionId] : 0f;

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
        if (taken != null && before.ShownByKey.TryGetValue(taken.Key, out float shown)
            && before.WinByKey.TryGetValue(taken.Key, out float raw))
        {
            GD.Print($"[Sts2AiAutoPlay] What-if check: {taken.Kind} {taken.CardKey} " +
                $"predicted {shown:+0.0;-0.0;0.0} (uncorrected {(raw - before.Win) * 100f:+0.0;-0.0;0.0}) " +
                $"actual {(win - before.Win) * 100f:+0.0;-0.0;0.0}");
        }
    }
}
