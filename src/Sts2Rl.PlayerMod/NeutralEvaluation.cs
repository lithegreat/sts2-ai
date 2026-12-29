using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Advisor;
using SpireHost.Driver;
using Sts2Rl.Inference;
using Sts2Rl.Inference.SpireNet;

namespace Sts2AiAutoPlay;

/// <summary>
/// Figures for non-combat screens, evaluated on the map decision, which has no pending choice. The win rate
/// therefore leaves out choices still to be made, and adding an option's "~" number to it gives the win rate shown
/// after taking it, unless something else changes too. Runs in the background; options are evaluated a few at a time.
/// </summary>
internal sealed class NeutralEvaluation
{
    /// <summary><paramref name="Current"/> is null until the run as it is now has been evaluated.</summary>
    /// <param name="ForecastOnly">In combat: the screen's own figures stand, only the forecasts are added.</param>
    public readonly record struct View(SpireNetPrediction? Current, ulong State, Dictionary<int, WinForecast>? Forecast,
        bool ForecastOnly = false);

    // Encoding happens on the main thread; a reroll or a removal needs dozens of frames.
    private const int BatchSize = 4;

    private SpireNetModel? _model;
    private (ulong State, SpireNetPrediction? Pred)? _current;
    private (ulong State, Task<SpireNetPrediction> Task)? _currentJob;
    private ulong _optionState;
    private readonly Dictionary<string, float> _wins = new(StringComparer.Ordinal);
    private (string[] Keys, Task<float[]> Task)? _optionJob;
    private CancellationTokenSource? _optionCts;
    private string _lastError = string.Empty;

    private (ulong State, DecisionKind Kind, int ActionCount) _cachedForecastKey;
    private List<ActionForecast>? _cachedForecasts;
    private bool _allOptionsResolved;
    private (ulong State, DecisionKind Kind, int ActionCount, int WinCount, SpireNetPrediction? Current) _cachedDeltasKey;
    private Dictionary<int, WinForecast>? _cachedDeltas;

    public bool HasPendingWork => _currentJob != null || _optionJob != null;

    /// <summary>
    /// Null in combat with nothing to forecast, where the screen's own evaluation applies, or if the evaluation failed.
    /// </summary>
    public View? Tick(FrameSource source, SpireNetModel model, Decision screen, RunState run, Player player,
        int localSeat, int episodeId, int stepId, bool collectForecasts = true)
    {
        bool combat = CombatManager.Instance?.IsInProgress == true;
        if ((combat && screen.Kind != DecisionKind.Combat) || screen.Episode == null)
        {
            return null;
        }
        try
        {
            if (!ReferenceEquals(model, _model))
            {
                Reset();
                _model = model;
            }
            if (combat)
            {
                if (!collectForecasts)
                {
                    return null;
                }
                List<ActionForecast> combatForecasts = DeckWhatIf.Collect(screen, run, player, localSeat);
                if (combatForecasts.Count == 0)
                {
                    return null;
                }
            }
            // Outside combat choices are compared on the map decision, in combat on the combat screen itself.
            Decision neutral = combat ? screen : DeckWhatIf.NeutralDecision(run, player, localSeat, screen.Episode);
            byte[] frame = source.Encode(neutral, episodeId, stepId, 0);
            ulong state = FrameSource.ContentHash(frame);

            if (_currentJob is { Task.IsCompleted: true } done)
            {
                _currentJob = null;
                if (done.Task.IsCompletedSuccessfully)
                {
                    _current = (done.State, done.Task.Result);
                }
                else
                {
                    // Remember the failed state so the same screen does not re-dispatch failing inference every tick.
                    _current = (done.State, null);
                    LogFailure(done.Task.Exception?.GetBaseException() ?? new TaskCanceledException(done.Task));
                }
            }
            if (_current?.State != state && _currentJob == null)
            {
                _currentJob = (state, Task.Run(() => model.Predict(SpireNetFrame.Parse(frame))));
            }
            SpireNetPrediction? current = _current?.State == state ? _current.Value.Pred : null;

            if (state != _optionState)
            {
                CancelOptionJob();
                _optionState = state;
                _wins.Clear();
                _cachedForecasts = null;
                _allOptionsResolved = false;
                _cachedDeltas = null;
            }
            if (_optionJob is { Task.IsCompleted: true } option)
            {
                _optionJob = null;
                if (option.Task.IsCanceled)
                {
                    // Superseded by a screen transition; leave cached wins untouched.
                }
                else
                {
                    if (!option.Task.IsCompletedSuccessfully)
                    {
                        LogFailure(option.Task.Exception?.GetBaseException() ?? new TaskCanceledException(option.Task));
                    }
                    for (int i = 0; i < option.Keys.Length; i++)
                    {
                        _wins[option.Keys[i]] = option.Task.IsCompletedSuccessfully ? option.Task.Result[i] : float.NaN;
                    }
                }
            }

            // Without a win probability there is nothing to compare, and skip What-If work when hidden.
            if (!collectForecasts || (current != null && !float.IsFinite(current.WinProbability)))
            {
                return new View(current, state, null, combat);
            }

            var forecastKey = (state, screen.Kind, screen.Actions.Count);
            List<ActionForecast> forecasts;
            if (!combat && _cachedForecasts != null && _cachedForecastKey == forecastKey)
            {
                forecasts = _cachedForecasts;
            }
            else
            {
                forecasts = DeckWhatIf.Collect(screen, run, player, localSeat);
                _cachedForecastKey = forecastKey;
                _cachedForecasts = forecasts;
                _allOptionsResolved = false;
                _cachedDeltas = null;
            }

            if (_optionJob == null && !_allOptionsResolved)
            {
                var keys = new List<string>(BatchSize);
                var frames = new List<byte[]>(BatchSize);
                // Small sets first: offered items show at once, whole card pools and pairs take a few seconds.
                foreach (WhatIfChange change in forecasts.OrderBy(f => f.Outcomes.Count).SelectMany(Changes))
                {
                    if (_wins.ContainsKey(change.Key) || keys.Contains(change.Key))
                    {
                        continue;
                    }
                    byte[]? with = null;
                    try
                    {
                        with = DeckWhatIf.Encode(source, neutral, change, player, episodeId, stepId);
                    }
                    catch (Exception ex)
                    {
                        LogFailure(ex);
                    }
                    if (with == null)
                    {
                        _wins[change.Key] = float.NaN;
                        continue;
                    }
                    keys.Add(change.Key);
                    frames.Add(with);
                    if (keys.Count == BatchSize)
                    {
                        break;
                    }
                }
                if (keys.Count > 0)
                {
                    CancelOptionJob();
                    var cts = new CancellationTokenSource();
                    CancellationToken ct = cts.Token;
                    _optionCts = cts;
                    _optionJob = (keys.ToArray(), Task.Run(() =>
                    {
                        float[] results = new float[frames.Count];
                        for (int i = 0; i < frames.Count; i++)
                        {
                            ct.ThrowIfCancellationRequested();
                            results[i] = model.Predict(SpireNetFrame.Parse(frames[i])).WinProbability;
                        }
                        return results;
                    }, ct));
                }
                else
                {
                    _allOptionsResolved = true;
                }
            }

            var deltasKey = (state, screen.Kind, screen.Actions.Count, _wins.Count, current);
            if (_cachedDeltasKey != deltasKey)
            {
                _cachedDeltasKey = deltasKey;
                _cachedDeltas = Deltas(forecasts, current);
            }
            return new View(current, state, _cachedDeltas, combat);
        }
        catch (Exception ex)
        {
            LogFailure(ex);
            return null;
        }
    }

    private void LogFailure(Exception ex)
    {
        if (ex.Message != _lastError)
        {
            _lastError = ex.Message;
            GD.PrintErr($"[Sts2AiAutoPlay] Neutral evaluation failed: {ex}");
        }
    }

    private static IEnumerable<WhatIfChange> Changes(ActionForecast forecast) =>
        forecast.Always is { } always ? forecast.Outcomes.Prepend(always) : forecast.Outcomes;

    private void CancelOptionJob()
    {
        if (_optionCts != null)
        {
            try { _optionCts.Cancel(); } catch { }
            _optionCts.Dispose();
            _optionCts = null;
        }
        _optionJob = null;
    }

    public void Reset()
    {
        CancelOptionJob();
        _model = null;
        _current = null;
        _currentJob = null;
        _optionState = 0;
        _wins.Clear();
        _cachedForecasts = null;
        _allOptionsResolved = false;
        _cachedDeltas = null;
    }

    // Rounded win rates on both sides, so the number on screen plus the delta is the one shown afterwards.
    private Dictionary<int, WinForecast>? Deltas(List<ActionForecast> forecasts, SpireNetPrediction? current)
    {
        if (current == null)
        {
            return null;
        }
        float now = MathF.Round(current.WinProbability * 100f, 1);
        Dictionary<int, WinForecast>? deltas = null;
        foreach (ActionForecast forecast in forecasts)
        {
            // Waits for every outcome, so that a best or average is not shown half done.
            if (forecast.Outcomes.Count == 0 || !Changes(forecast).All(c => _wins.ContainsKey(c.Key)))
            {
                continue;
            }
            float Point(WhatIfChange c) => MathF.Round(_wins[c.Key] * 100f, 1) - now;
            float[] points = forecast.Outcomes.Select(Point).ToArray();
            float delta = forecast.Odds != null
                ? WinRateDelta.ExpectedBest(points, forecast.Odds, forecast.Draws,
                    forecast.CanSkip ? 0f : float.NegativeInfinity)
                : points.Where(float.IsFinite).DefaultIfEmpty(float.NaN).Max();
            if (forecast.Always is { } always)
            {
                delta += Point(always);
            }
            if (float.IsFinite(delta))
            {
                (deltas ??= new())[forecast.ActionId] = new WinForecast(delta, forecast.Kind);
            }
        }
        if (deltas != null)
        {
            foreach (ActionForecast skip in forecasts.Where(f => f.Outcomes.Count == 0))
            {
                deltas[skip.ActionId] = new WinForecast(0f, ForecastKind.Baseline);
            }
        }
        return deltas;
    }
}
