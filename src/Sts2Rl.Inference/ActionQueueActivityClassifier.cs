namespace Sts2Rl.Inference;

public enum CoopActionActivity
{
    /// <summary>No runnable or actively executing action is blocking the local player.</summary>
    Quiet,

    /// <summary>The local player has an executing, runnable, or choice-paused action, or the executor is mid-transition.</summary>
    LocalBusy,

    /// <summary>Only remote teammates have actively executing or immediately runnable queued actions.</summary>
    TeammateBusy,
}

public enum TrackedActionState
{
    None,
    WaitingForExecution,
    Executing,
    GatheringPlayerChoice,
    ReadyToResumeExecuting,
    Finished,
    Canceled,
}

public enum TrackedActionType
{
    None,
    Combat,
    CombatPlayPhaseOnly,
    NonCombat,
    Any,
}

public readonly record struct TrackedActionSnapshot(
    ulong OwnerId,
    TrackedActionState State,
    TrackedActionType ActionType,
    bool IsHookAction = false);

public readonly record struct TrackedQueueFront(
    ulong OwnerId,
    bool IsPaused,
    TrackedActionState FrontState,
    TrackedActionType FrontActionType,
    bool FrontIsHookAction = false);

/// <summary>
/// Pure-.NET classifier for STS2's ActionExecutor and ActionQueueSet state in singleplayer and co-op.
/// Guards against two engine quirks observed in multiplayer:
/// 1) ActionExecutor.CurrentlyRunningAction is not cleared when an action pauses for player choice
///    (GatheringPlayerChoice) or is later canceled on CombatEnded(), leaving a stale non-null reference
///    even after ActionExecutor.IsRunning becomes false.
/// 2) ActionQueueSet.GetReadyAction() skips queues whose front action is GatheringPlayerChoice so other
///    players can keep acting freely while a human teammate thinks on a card selection screen.
/// </summary>
public static class ActionQueueActivityClassifier
{
    public static bool IsRunnableNow(
        TrackedActionType actionType,
        bool inCombat,
        bool queuePaused,
        bool isHoldingHookActions,
        bool isHookAction)
    {
        if (inCombat && actionType == TrackedActionType.NonCombat)
        {
            return false;
        }
        if (!inCombat && actionType is TrackedActionType.Combat or TrackedActionType.CombatPlayPhaseOnly)
        {
            return false;
        }
        if (queuePaused && actionType == TrackedActionType.CombatPlayPhaseOnly)
        {
            return false;
        }
        if (isHoldingHookActions && isHookAction)
        {
            return false;
        }
        return true;
    }

    public static CoopActionActivity Classify(
        bool isMultiplayer,
        ulong localNetId,
        bool inCombat,
        bool isHoldingHookActions,
        bool executorIsRunning,
        TrackedActionSnapshot? currentAction,
        ReadOnlySpan<TrackedQueueFront> queueFronts)
    {
        bool teammateBusy = false;

        if (executorIsRunning)
        {
            if (currentAction is { State: TrackedActionState.Executing } cur)
            {
                if (!isMultiplayer || cur.OwnerId == localNetId)
                {
                    return CoopActionActivity.LocalBusy;
                }
                teammateBusy = true;
            }
            else
            {
                // Executor loop is mid-transition (e.g. awaiting CheckWinCondition between actions).
                return CoopActionActivity.LocalBusy;
            }
        }

        for (int i = 0; i < queueFronts.Length; i++)
        {
            TrackedQueueFront q = queueFronts[i];
            if (q.FrontState is TrackedActionState.None or TrackedActionState.Canceled or TrackedActionState.Finished)
            {
                continue;
            }

            bool isLocal = !isMultiplayer || q.OwnerId == localNetId;
            if (q.FrontState == TrackedActionState.GatheringPlayerChoice)
            {
                if (isLocal)
                {
                    return CoopActionActivity.LocalBusy;
                }
                continue;
            }

            if (q.FrontState == TrackedActionState.Executing)
            {
                if (isLocal)
                {
                    return CoopActionActivity.LocalBusy;
                }
                teammateBusy = true;
                continue;
            }

            if (IsRunnableNow(q.FrontActionType, inCombat, q.IsPaused, isHoldingHookActions, q.FrontIsHookAction))
            {
                if (isLocal)
                {
                    return CoopActionActivity.LocalBusy;
                }
                teammateBusy = true;
            }
        }

        return teammateBusy ? CoopActionActivity.TeammateBusy : CoopActionActivity.Quiet;
    }
}
