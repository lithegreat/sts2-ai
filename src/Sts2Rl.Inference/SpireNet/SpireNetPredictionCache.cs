using System.Diagnostics.CodeAnalysis;

namespace Sts2Rl.Inference.SpireNet;

/// <summary>
/// Remembers the last prediction so an unchanged screen is not re-inferred on every HUD tick.
/// The forward pass is deterministic in (model, frame content, banned actions).
/// </summary>
public sealed class SpireNetPredictionCache
{
    private object? _model;
    private ulong _frameHash;
    private int[] _bannedActions = [];
    private SpireNetPrediction? _prediction;
    private double _inferMs;

    public bool TryGet(
        object model,
        ulong frameHash,
        ReadOnlySpan<int> bannedActions,
        [NotNullWhen(true)] out SpireNetPrediction? prediction,
        out double inferMs)
    {
        bool hit = ReferenceEquals(model, _model)
            && frameHash == _frameHash
            && bannedActions.SequenceEqual(_bannedActions);
        prediction = hit ? _prediction : null;
        inferMs = hit ? _inferMs : 0;
        return prediction != null;
    }

    public void Store(object model, ulong frameHash, ReadOnlySpan<int> bannedActions, SpireNetPrediction prediction, double inferMs)
    {
        _model = model;
        _frameHash = frameHash;
        _bannedActions = bannedActions.ToArray();
        _prediction = prediction;
        _inferMs = inferMs;
    }
}
