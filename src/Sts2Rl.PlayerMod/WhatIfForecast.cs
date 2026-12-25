using System;
using System.Collections.Generic;
using System.Linq;
using SpireAdvisor.Advisor;
using SpireHost.Driver;

namespace Sts2AiAutoPlay;

/// <summary>
/// For each offered deck change on the current screen, the win rate with it minus the win rate with the choice
/// still open and the deck unchanged, i.e. its worth compared with not making it. Filled one evaluation per tick.
/// </summary>
internal sealed class WhatIfForecast
{
    private ulong _state;
    private List<DeckChange> _changes = new();
    private Dictionary<string, float> _winByKey = new(StringComparer.Ordinal);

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

    public void Reset()
    {
        _state = 0;
        _changes = new();
        _winByKey = new(StringComparer.Ordinal);
    }
}
