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
/// Guards against engine quirks observed in multiplayer:
/// 1) ActionExecutor.CurrentlyRunningAction is not cleared when an action pauses for player choice
///    (GatheringPlayerChoice) or is later canceled on CombatEnded(), leaving a stale non-null reference
///    even after ActionExecutor.IsRunning becomes false.
/// 2) While a teammate's live queued action is paused in GatheringPlayerChoice (e.g. Survivor discard in combat),
///    the local player sees a provisional "Teammate is acting" preview until the choice finishes or combat ends
///    (which cancels/removes the queued combat action and flips inCombat to false).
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
                if (IsRunnableNow(q.FrontActionType, inCombat, q.IsPaused, isHoldingHookActions, q.FrontIsHookAction))
                {
                    teammateBusy = true;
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

    /// <summary>
    /// Determines whether a captured CardSelectCmd SelectionPrompt is still live for the local player.
    /// Guards against STS2's engine quirks in co-op where:
    /// - remote WaitForRemoteChoice tasks never complete if combat/room ends while a teammate's screen is open;
    /// - local GameAction.Cancel() on CombatEnded does not cancel WaitForActionToResumeExecutingAfterPlayerChoice(),
    ///   leaving the local CardSelectCmd Task permanently incomplete after the UI has already closed.
    /// </summary>
    public static bool IsPromptAlive(
        bool isTaskOpen,
        bool isLocalPlayer,
        bool sameCombatState,
        TrackedActionState? contextActionState)
    {
        if (!isTaskOpen || !isLocalPlayer || !sameCombatState)
        {
            return false;
        }
        if (contextActionState is TrackedActionState.Canceled or TrackedActionState.Finished)
        {
            return false;
        }
        return true;
    }

    /// <summary>
    /// Returns true when auto-play should wait quietly on a multiplayer shared vote screen (Map, Shared Event,
    /// or Treasure Relic picking) because the local player has already cast a vote and the upcoming action is
    /// a vote click. Prevents both map-ping spam on the same node and A/B vote oscillation (reselecting) caused
    /// by the local seat's own vote flag entering the observation, while never overriding a human player's
    /// manual vote. Always returns false for singleplayer, non-vote actions (e.g. out-of-combat potions),
    /// unvoted seats, or explicit manual step requests.
    /// </summary>
    public static bool ShouldWaitAfterLocalCoopVote(
        bool isMultiplayer,
        bool isVoteAction,
        bool localSeatHasVoted,
        bool manualStepRequested)
    {
        return isMultiplayer
            && isVoteAction
            && localSeatHasVoted
            && !manualStepRequested;
    }
}
