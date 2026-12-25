using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Advisor;
using SpireHost.Driver;
using Sts2Rl.Inference.SpireNet;

namespace Sts2AiAutoPlay;

/// <summary>
/// Validation only, nothing is shown: evaluates deck choices on the neutral map frame and, after one is taken,
/// logs the predicted next to the actual win rate change. One evaluation at a time, in the background.
/// </summary>
internal sealed class NeutralForecastCheck
{
    private string _screen = string.Empty;
    private List<DeckChange> _changes = new();
    private readonly Dictionary<string, float> _wins = new(StringComparer.Ordinal);
    private List<string> _deck = new();
    private int _floor;
    private float _current = float.NaN;
    private Job? _pending;
    private int _failedFloor = -1;

    /// <summary>A running evaluation; <paramref name="Change"/> is null for the deck as it is.</summary>
    private sealed record Job(Task<float> Win, DeckChange? Change, List<string>? DeckAfter);

    public void Tick(FrameSource source, SpireNetModel model, Decision screen, RunState run, Player player,
        int localSeat, int episodeId, int stepId)
    {
        if (run.TotalFloor == _failedFloor || _pending is { Win.IsCompleted: false })
        {
            return;
        }
        try
        {
            Collect();
            Start(source, model, screen, run, player, localSeat, episodeId, stepId);
        }
        catch (Exception ex)
        {
            // Give up until the next floor rather than failing again every tick.
            GD.PrintErr($"[Sts2AiAutoPlay] Neutral check failed: {ex.Message}");
            Reset();
            _failedFloor = run.TotalFloor;
        }
    }

    public void Reset()
    {
        _screen = string.Empty;
        _changes = new();
        _wins.Clear();
        _deck = new();
        _current = float.NaN;
        _pending = null;
        _failedFloor = -1;
    }

    private void Collect()
    {
        if (_pending is not Job job)
        {
            return;
        }
        _pending = null;
        float win = job.Win.GetAwaiter().GetResult();
        if (job.DeckAfter != null)
        {
            Report(job.DeckAfter, win);
            Reset();
        }
        else if (job.Change != null)
        {
            _wins[job.Change.Key] = win;
        }
        else
        {
            _current = win;
        }
    }

    private void Start(FrameSource source, SpireNetModel model, Decision screen, RunState run, Player player,
        int localSeat, int episodeId, int stepId)
    {
        if (CombatManager.Instance?.IsInProgress == true || screen.Episode == null)
        {
            return;
        }
        if (run.TotalFloor != _floor)
        {
            Reset();
        }

        List<string> deck = player.Deck.Cards.Select(DeckWhatIf.KeyOf).ToList();
        bool taken = _changes.Count > 0 && float.IsFinite(_current) && !deck.SequenceEqual(_deck);
        DeckChange? change = null;
        if (!taken)
        {
            List<DeckChange> offered = DeckWhatIf.Collect(screen, localSeat);
            if (offered.Count == 0)
            {
                return;
            }
            string key = string.Join('|', offered.Select(c => c.Key)) + $"@{run.TotalFloor}:{player.Gold}:{deck.Count}";
            if (key != _screen)
            {
                Reset();
                _screen = key;
                _changes = offered;
                _deck = deck;
                _floor = run.TotalFloor;
            }
            if (float.IsFinite(_current))
            {
                change = _changes.FirstOrDefault(c => !_wins.ContainsKey(c.Key));
                if (change == null)
                {
                    return;
                }
            }
        }

        Decision? neutral = DeckWhatIf.NeutralDecision(run, player, localSeat, screen.Episode);
        if (neutral == null)
        {
            return;
        }
        byte[]? frame = change == null
            ? source.Encode(neutral, episodeId, stepId, 0)
            : DeckWhatIf.Encode(source, neutral, change, player, episodeId, stepId);
        if (frame == null)
        {
            _wins[change!.Key] = float.NaN;
            return;
        }
        Task<float> win = Task.Run(() => model.Predict(SpireNetFrame.Parse(frame)).WinProbability);
        _pending = new Job(win, change, taken ? deck : null);
    }

    private void Report(List<string> now, float win)
    {
        List<string> added = new(now);
        List<string> removed = new();
        foreach (string key in _deck)
        {
            if (!added.Remove(key))
            {
                removed.Add(key);
            }
        }
        DeckChange? change = _changes.FirstOrDefault(c => c.Kind switch
        {
            DeckChangeKind.Add => removed.Count == 0 && added.Count == 1 && added[0] == c.CardKey,
            DeckChangeKind.Remove => added.Count == 0 && removed.Count == 1 && removed[0] == c.CardKey,
            _ => added.Count == 1 && removed.Count == 1 && removed[0] == c.CardKey,
        });
        if (change == null)
        {
            return;
        }
        string predicted = _wins.TryGetValue(change.Key, out float with)
            ? $"{(with - _current) * 100f:+0.0;-0.0;0.0}"
            : "n/a";
        string options = string.Join(", ", _changes
            .Where(c => _wins.ContainsKey(c.Key))
            .Select(c => $"{c.CardKey} {(_wins[c.Key] - _current) * 100f:+0.0;-0.0;0.0}")
            .Distinct());
        GD.Print($"[Sts2AiAutoPlay] Neutral check: {change.Kind} {change.CardKey} current {_current * 100f:0.0} " +
            $"predicted {predicted} actual {(win - _current) * 100f:+0.0;-0.0;0.0} | options: {options}");
    }
}
