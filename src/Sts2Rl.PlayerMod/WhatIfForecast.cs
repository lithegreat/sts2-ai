using System;
using System.Collections.Generic;
using System.Linq;
using SpireAdvisor.Advisor;
using SpireHost.Driver;
using Sts2Rl.Inference;

namespace Sts2AiAutoPlay;

/// <summary>
/// Estimated worth of each offered deck change on the current screen, filled one evaluation per tick. Optional
/// picks (card reward, shop) are compared with not picking: the win rate with the card minus the current one.
/// A card must be chosen for an upgrade or removal, so those are compared with the policy-weighted average option.
/// </summary>
internal sealed class WhatIfForecast
{
    private ulong _state;
    private List<DeckChange> _changes = new();
    private Dictionary<string, float> _winByKey = new(StringComparer.Ordinal);
    private float[] _probabilities = [];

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
        _probabilities = [];
    }

    /// <summary>The next change to evaluate, likeliest first.</summary>
    public DeckChange? Next() => _changes.Where(c => !_winByKey.ContainsKey(c.Key)).MaxBy(Probability);

    /// <summary>NaN marks a change that could not be evaluated, so it is not retried.</summary>
    public void Store(DeckChange change, float winProbability) => _winByKey[change.Key] = winProbability;

    /// <summary>Action id to percentage points above or below the reference; null when there is nothing to show.</summary>
    public Dictionary<int, float>? Deltas(float[] probabilities, float currentWin)
    {
        _probabilities = probabilities;
        if (_changes.Count == 0 || !float.IsFinite(currentWin))
        {
            return null;
        }

        bool mustChoose = _changes[0].Kind != DeckChangeKind.Add;
        float reference = mustChoose ? AverageWin() : MathF.Round(currentWin * 100f, 1) / 100f;
        if (!float.IsFinite(reference))
        {
            return null;
        }

        Dictionary<int, float>? deltas = null;
        foreach (DeckChange change in _changes)
        {
            if (_winByKey.TryGetValue(change.Key, out float win) && float.IsFinite(win))
            {
                // Optional picks use the shown (rounded) win rates, so the delta matches the number on screen.
                float shown = mustChoose ? win : MathF.Round(win * 100f, 1) / 100f;
                (deltas ??= new())[change.ActionId] = MathF.Round((shown - reference) * 100f, 1);
            }
        }
        return deltas;
    }

    public void Reset()
    {
        _state = 0;
        _changes = new();
        _winByKey = new(StringComparer.Ordinal);
        _probabilities = [];
    }

    private float AverageWin()
    {
        var weights = new float[_changes.Count];
        var wins = new float[_changes.Count];
        for (int i = 0; i < _changes.Count; i++)
        {
            bool done = _winByKey.TryGetValue(_changes[i].Key, out float win);
            wins[i] = done ? win : float.NaN;
            // A failed evaluation is left out rather than waited for.
            weights[i] = done && !float.IsFinite(win) ? 0f : Probability(_changes[i]);
        }
        return WinRateDelta.WeightedAverage(weights, wins);
    }

    private float Probability(DeckChange change) =>
        change.ActionId < _probabilities.Length ? _probabilities[change.ActionId] : 0f;
}
