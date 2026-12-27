using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Actions;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Game;
using SpireHost.Driver;
using Sts2Rl.Inference;

namespace SpireAdvisor.Decisions;

public enum ScanState
{
    /// <summary>No run, game over, main menu.</summary>
    NoRun,

    /// <summary>A run with more than one player: not supported.</summary>
    Multiplayer,

    /// <summary>The game is busy (animation, enemy turn, room change, an action executing): no decision point.</summary>
    Busy,

    /// <summary>A decision point the host would advance without asking the policy (one action, or a gold reward).</summary>
    Auto,

    /// <summary>A decision point the policy is asked at.</summary>
    Ask,
}

public sealed class ScanResult
{
    public ScanState State;
    public string Note = "";
    public Decision Decision = null!;

    /// <summary>Auto: the index of the action the host applies.</summary>
    public int AutoIndex = -1;

    public CardSelectBuilder? Selection;

    /// <summary>Auto: a click the real UI needs and the host does not have (it is not counted as a host auto step).</summary>
    public bool UiOnly;

    /// <summary>Map peek: player pressed M to view the map while an uncompleted room/reward UI sits underneath.</summary>
    public bool MapPeek;

    /// <summary>Local player seat index (0..3) and total players in run (1 for solo, 2..4 for co-op).</summary>
    public int LocalSeat;
    public int PlayerCount = 1;

    /// <summary>True when active teammates' playable cards/potions were included read-only for Co-op Yield scoring.</summary>
    public bool HasTeammateActions;

    /// <summary>Seat index of a teammate currently choosing cards in combat (GatheringPlayerChoice), or -1.</summary>
    public int ChoosingTeammateSeat = -1;

    /// <summary>
    /// Co-op: built while a teammate's action or choice is still resolving. Shown as provisional, never acted on.
    /// </summary>
    public bool Preview;
}

/// <summary>
/// Finds the decision point the real client is at and builds the host's Decision for it (single seat), in the host's
/// priority order (DRIVER-API.md 5.2): an open selection prompt first, then the map, the reward screen, the combat,
/// the room. The central rules of RunDriver.Ask are applied (frame extensions, abandon filter, canonical sort, auto
/// gold, auto single). Main thread only.
/// </summary>
public sealed class Scanner
{
    private readonly Decision _d = new Decision();
    private readonly MapContext _map = new MapContext();
    private readonly CombatContext _combat = new CombatContext();
    private readonly RewardContext _reward = new RewardContext();
    private readonly CardRewardContext _cardReward = new CardRewardContext();
    private readonly List<CardRewardAlternative> _exposed = new List<CardRewardAlternative>(4);
    private readonly ShopContext _shop = new ShopContext();
    private readonly RestContext _rest = new RestContext();
    private readonly TreasureContext _treasure = new TreasureContext();
    private readonly EventContext _event = new EventContext();
    private readonly CrystalContext _crystal = new CrystalContext();
    private readonly BundleContext _bundle = new BundleContext();
    private readonly ConfirmContext _confirm = new ConfirmContext();
    private readonly ScanResult _result = new ScanResult();
    private readonly SpireAdvisor.Advisor.FrameSource _frames;

    private CardSelectBuilder? _selection;
    private RunState? _run;
    private CombatState? _lastCombat;
    private int _lastCombatRound = -1;

    public RunContext? Context { get; private set; }

    public readonly EpisodeCounters Counters = new EpisodeCounters();

    /// <summary>Changes whenever a new run is attached (the frame header's episode id).</summary>
    public int Episode { get; private set; }

    public Scanner(SpireAdvisor.Advisor.FrameSource frames)
    {
        _frames = frames;
        _result.Decision = _d;
    }

    private static readonly Dictionary<Type, bool> s_modifiesGoldCache = new Dictionary<Type, bool>();

    private static bool RelicModifiesGoldGained(RelicModel relic)
    {
        Type t = relic.GetType();
        if (s_modifiesGoldCache.TryGetValue(t, out bool cached))
        {
            return cached;
        }
        System.Reflection.MethodInfo? m1 = t.GetMethod(nameof(AbstractModel.ModifyGoldGained));
        System.Reflection.MethodInfo? m2 = t.GetMethod(nameof(AbstractModel.AfterGoldGained));
        bool modifies = (m1 != null && m1.DeclaringType != typeof(AbstractModel) && m1.DeclaringType != typeof(RelicModel))
            || (m2 != null && m2.DeclaringType != typeof(AbstractModel) && m2.DeclaringType != typeof(RelicModel));
        s_modifiesGoldCache[t] = modifies;
        return modifies;
    }

    private bool DeferAutoGoldFor(Decision d)
    {
        if (d.Kind != DecisionKind.Reward)
        {
            return false;
        }
        // Issue #5: if acting player owns Ectoplasm (blocks all gold gain), no need to defer AutoGold.
        RunState? run = d.Episode?.Run;
        if (run != null && d.ActingSeat >= 0 && d.ActingSeat < run.Players.Count)
        {
            IReadOnlyList<RelicModel> rels = run.Players[d.ActingSeat].Relics;
            for (int r = 0; r < rels.Count; r++)
            {
                if (string.Equals(rels[r].Id.Entry, "ECTOPLASM", StringComparison.OrdinalIgnoreCase))
                {
                    return false;
                }
            }
        }
        List<LegalAction> actions = d.Actions;
        for (int i = 0; i < actions.Count; i++)
        {
            GameRef src = actions[i].Source;
            if (src.Kind == RefKind.Reward && src.Reward is RelicReward rr && rr.Relic != null && RelicModifiesGoldGained(rr.Relic))
            {
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Clears all per-run and per-combat cached instrumentation state on Save &amp; Load (singleplayer or co-op teammate SL).
    /// Safe to call even when the game reloads the exact same floor or restarts the current combat in-place.
    /// </summary>
    public void ResetForSaveLoad(RunState? run = null)
    {
        _selection = null;
        _lastCombat = null;
        _lastCombatRound = -1;
        Context?.DrawKnowledge.Clear();
        DrawKnowledgeTracker.ResetTransientState();
        SpireObsBridge.ClearIntentTracker();
        AsyncActivityTracker.Clear();
        SelectionCapture.PruneForRun(run);
        if (run != null && ReferenceEquals(run, _run))
        {
            // Bump Episode so room/cycle guards treat the reloaded floor as a fresh epoch.
            Episode++;
            Context = new RunContext(run, Counters);
        }
        else if (run == null)
        {
            _run = null;
            Context = null;
        }
    }

    public RunContext? EnsureRunContext(bool fromHook = false)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null)
        {
            return null;
        }
        if (!ReferenceEquals(run, _run))
        {
            _run = run;
            Context = new RunContext(run, Counters);
            Episode++;
            _selection = null;
            _lastCombat = null;
            _lastCombatRound = -1;
            SelectionCapture.PruneForRun(run);
            AsyncActivityTracker.Clear();
            SpireObsBridge.ClearIntentTracker();
            if (!fromHook)
            {
                DrawKnowledgeTracker.ResetTransientState();
            }
        }
        return Context;
    }

    public ScanResult Scan(bool includeTeammateActions = false)
    {
        ScanResult r = _result;
        r.AutoIndex = -1;
        r.Selection = null;
        r.UiOnly = false;
        r.MapPeek = false;
        r.HasTeammateActions = false;
        r.ChoosingTeammateSeat = -1;
        r.Preview = false;
        r.Note = "";
        RunManager rm = RunManager.Instance;
        if (rm == null || rm.IsCleaningUp)
        {
            ResetForSaveLoad(null);
            r.State = ScanState.NoRun;
            r.Note = "cleanup";
            return r;
        }
        RunState? run = rm.DebugOnlyGetState();
        if (run == null || NRun.Instance == null)
        {
            if (run == null)
            {
                ResetForSaveLoad(null);
            }
            else
            {
                EnsureRunContext();
            }
            r.State = ScanState.NoRun;
            return r;
        }
        EnsureRunContext();
        // In real multiplayer co-op, pause cleanly while a teammate/host is triggering SL or syncing the save.
        if (rm.NetService != null
            && !rm.IsSingleplayerOrFakeMultiplayer
            && (!rm.NetService.IsConnected || rm.NetService.IsGameLoading))
        {
            r.State = ScanState.Busy;
            r.Note = "save/load sync";
            return r;
        }
        if (rm.HasRunEnded || NOverlayStack.Instance?.Peek() is NGameOverScreen)
        {
            r.State = ScanState.NoRun;
            r.Note = "game over";
            return r;
        }
        // Detect in-place combat restart / combat SL (new CombatState instance or rewound RoundNumber).
        CombatState? activeCombat = CombatManager.Instance?.IsInProgress == true
            ? CombatManager.Instance.DebugOnlyGetState()
            : null;
        if (activeCombat != null)
        {
            if (_lastCombat != null && (!ReferenceEquals(activeCombat, _lastCombat) || activeCombat.RoundNumber < _lastCombatRound))
            {
                Context?.DrawKnowledge.Clear();
                DrawKnowledgeTracker.ResetTransientState();
                SpireObsBridge.ClearIntentTracker();
                AsyncActivityTracker.Clear();
                SelectionCapture.PruneForRun(run);
            }
            _lastCombat = activeCombat;
            _lastCombatRound = activeCombat.RoundNumber;
        }
        else
        {
            _lastCombat = null;
            _lastCombatRound = -1;
        }
        if (run.IsGameOver)
        {
            // Guard against transient HP==0 frames during Fairy in a Bottle / Lizard Tail revivals.
            r.State = ScanState.Busy;
            r.Note = "reviving";
            return r;
        }
        if (!TryResolveLocalSeat(run, out Player me, out int localSeat))
        {
            r.State = ScanState.Busy;
            r.Note = "no local player";
            return r;
        }
        r.LocalSeat = localSeat;
        r.PlayerCount = run.Players.Count;
        r.State = ScanState.Busy;
        if (rm.IsChangingRooms || (NMapScreen.Instance?.IsTraveling ?? false))
        {
            r.Note = "room change";
            return r;
        }
        bool built;
        var openModal = NModalContainer.Instance?.OpenModal;
        if (openModal != null)
        {
            if (openModal is NAbandonRunConfirmPopup abandon
                && GodotObject.IsInstanceValid(abandon)
                && abandon._mainMenuNode == null
                && abandon._verticalPopup != null
                && GodotObject.IsInstanceValid(abandon._verticalPopup)
                && NCapstoneContainer.Instance?.InUse != true
                && !rm.IsPaused)
            {
                WinHistory.Fill(run, Counters);
                EventModel? activeEvent = run.CurrentRoom is EventRoom ? rm.EventSynchronizer.GetEventForPlayer(me) : null;
                _confirm.Key = ConfirmKeys.AbandonRun;
                _confirm.SourceModel = activeEvent;
                _d.Reset(DecisionKind.Confirm, null, actingSeat: localSeat, context: _confirm);
                _d.Add(Verb.ChooseOption, localSeat, GameRef.OfConfirm(false));
                _d.Add(Verb.ChooseOption, localSeat, GameRef.OfConfirm(true), flags: ActionFlags.Abandon);
                built = true;
            }
            else
            {
                r.Note = "popup";
                return r;
            }
        }
        else
        {
            if (NCapstoneContainer.Instance?.InUse == true || rm.IsPaused)
            {
                r.Note = "paused";
                return r;
            }
            WinHistory.Fill(run, Counters);
            built = BuildDecision(rm, run, me, localSeat, includeTeammateActions, r);
        }
        if (!built)
        {
            return r;
        }
        Decision d = _d;
        d.Episode = Context!;
        if (d.Kind is DecisionKind.Map or DecisionKind.Shop or DecisionKind.Rest or DecisionKind.Event or DecisionKind.Reward or DecisionKind.Treasure)
        {
            RoomDecisions.ExtendPotions(run, me, d, localSeat);
        }
        d.Seal(allowAbandon: false);
        if (d.Actions.Count == 0)
        {
            r.Note = "no legal action";
            return r;
        }
        if (!DeferAutoGoldFor(d))
        {
            for (int i = 0; i < d.Actions.Count; i++)
            {
                if ((d.Actions[i].Flags & ActionFlags.AutoGold) != 0)
                {
                    r.State = ScanState.Auto;
                    r.AutoIndex = i;
                    return r;
                }
            }
        }
        if (d.Actions.Count == 1 && !r.HasTeammateActions && r.ChoosingTeammateSeat < 0)
        {
            r.State = ScanState.Auto;
            r.AutoIndex = 0;
            r.UiOnly |= d.Kind == DecisionKind.CardSelect && _selection != null && _selection.UiConfirmOnly;
            r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
            return r;
        }
        r.State = ScanState.Ask;
        r.Selection = d.Kind == DecisionKind.CardSelect ? _selection : null;
        return r;
    }

    private static TrackedActionState MapActionState(GameActionState state) => state switch
    {
        GameActionState.WaitingForExecution => TrackedActionState.WaitingForExecution,
        GameActionState.Executing => TrackedActionState.Executing,
        GameActionState.GatheringPlayerChoice => TrackedActionState.GatheringPlayerChoice,
        GameActionState.ReadyToResumeExecuting => TrackedActionState.ReadyToResumeExecuting,
        GameActionState.Finished => TrackedActionState.Finished,
        GameActionState.Canceled => TrackedActionState.Canceled,
        _ => TrackedActionState.None,
    };

    private static TrackedActionType MapActionType(GameActionType type) => type switch
    {
        GameActionType.Combat => TrackedActionType.Combat,
        GameActionType.CombatPlayPhaseOnly => TrackedActionType.CombatPlayPhaseOnly,
        GameActionType.NonCombat => TrackedActionType.NonCombat,
        GameActionType.Any => TrackedActionType.Any,
        _ => TrackedActionType.None,
    };

    /// <summary>
    /// Classifies ActionExecutor + ActionQueueSet activity for singleplayer and co-op, ignoring stale
    /// CurrentlyRunningAction references when the executor is idle and letting the local player act
    /// freely while remote teammates are paused in GatheringPlayerChoice.
    /// </summary>
    internal static CoopActionActivity ClassifyActionActivity(RunManager rm, RunState run, Player me)
    {
        var executor = rm.ActionExecutor;
        var queueSet = rm.ActionQueueSet;
        GameAction? cur = executor.CurrentlyRunningAction;
        TrackedActionSnapshot? curSnap = cur != null
            ? new TrackedActionSnapshot(cur.OwnerId, MapActionState(cur.State), MapActionType(cur.ActionType), cur is GenericHookGameAction)
            : null;

        var queues = queueSet._actionQueues;
        int n = queues.Count;
        Span<TrackedQueueFront> fronts = n <= 8
            ? stackalloc TrackedQueueFront[n]
            : new TrackedQueueFront[n];
        for (int i = 0; i < n; i++)
        {
            var q = queues[i];
            GameAction? front = null;
            for (int j = 0; j < q.actions.Count; j++)
            {
                GameAction a = q.actions[j];
                if (a.State != GameActionState.Canceled && a.State != GameActionState.Finished)
                {
                    front = a;
                    break;
                }
            }
            fronts[i] = front != null
                ? new TrackedQueueFront(q.ownerId, q.isPaused, MapActionState(front.State), MapActionType(front.ActionType), front is GenericHookGameAction)
                : new TrackedQueueFront(q.ownerId, q.isPaused, TrackedActionState.None, TrackedActionType.None, false);
        }

        return ActionQueueActivityClassifier.Classify(
            isMultiplayer: run.Players.Count >= 2,
            localNetId: me.NetId,
            inCombat: queueSet._isInCombat,
            isHoldingHookActions: queueSet._isHoldingHookActions,
            executorIsRunning: executor.IsRunning,
            currentAction: curSnap,
            queueFronts: fronts);
    }

    // Quiet, or busy only because a teammate's action is actively executing / runnable right now (preview).
    private static bool QuietForLocal(RunManager rm, RunState run, Player me, ScanResult r)
    {
        CoopActionActivity activity = ClassifyActionActivity(rm, run, me);
        if (activity == CoopActionActivity.LocalBusy)
        {
            return false;
        }
        if (activity == CoopActionActivity.TeammateBusy)
        {
            r.Preview = true;
        }
        return true;
    }

    internal static bool IsSeatGatheringChoice(RunManager rm, ulong ownerId)
    {
        var queueSet = rm.ActionQueueSet;
        if (!queueSet._isInCombat)
        {
            return false;
        }
        var queues = queueSet._actionQueues;
        for (int i = 0; i < queues.Count; i++)
        {
            var q = queues[i];
            if (q.ownerId != ownerId)
            {
                continue;
            }
            for (int j = 0; j < q.actions.Count; j++)
            {
                GameAction a = q.actions[j];
                if (a.State != GameActionState.Canceled && a.State != GameActionState.Finished)
                {
                    return a.State == GameActionState.GatheringPlayerChoice;
                }
            }
            return false;
        }
        return false;
    }

    private static bool IsLocalEventOptionRunning(EventSynchronizer sync, EventModel localModel)
    {
        var states = sync._playerEvents;
        for (int i = 0; i < states.Count; i++)
        {
            if (ReferenceEquals(states[i].eventModel, localModel))
            {
                Task? t = states[i].lastOptionTask;
                return t != null && !t.IsCompleted;
            }
        }
        return false;
    }

    private static bool TryResolveLocalSeat(RunState run, out Player me, out int localSeat)
    {
        IReadOnlyList<Player> players = run.Players;
        if (players.Count == 0)
        {
            me = null!;
            localSeat = 0;
            return false;
        }
        if (LocalContext.NetId.HasValue)
        {
            ulong netId = LocalContext.NetId.Value;
            for (int i = 0; i < players.Count; i++)
            {
                if (players[i].NetId == netId)
                {
                    me = players[i];
                    localSeat = i;
                    return true;
                }
            }
        }
        me = players[0];
        localSeat = 0;
        return true;
    }

    private bool BuildDecision(RunManager rm, RunState run, Player me, int localSeat, bool includeTeammateActions, ScanResult r)
    {
        IOverlayScreen? top = NOverlayStack.Instance?.Peek();

        // P1: a selection prompt the game is waiting for (CARD_SELECT), or a nested selection screen.
        SelectionPrompt? prompt = SelectionCapture.TopFor(me);
        if (prompt != null)
        {
            IReadOnlyCollection<CardModel>? selected = OpenSelection(prompt, top);
            if (selected == null)
            {
                r.Note = "selection screen opening";
                return false;
            }
            if (prompt.Kind == CardSelectKind.ChooseACard && top is NChooseACardSelectionScreen choose)
            {
                ulong nowTicks = Time.GetTicksMsec();
                if (choose._screenComplete || choose._openedTicks == 0 || nowTicks < choose._openedTicks || nowTicks - choose._openedTicks <= 350)
                {
                    r.Note = "card select";
                    return false;
                }
            }
            if (_selection == null || !ReferenceEquals(_selection.Prompt, prompt))
            {
                _selection = new CardSelectBuilder(prompt, Context!, _frames.ClassProvider, localSeat);
            }
            _selection.Build(_d, selected, localSeat);
            return true;
        }
        _selection = null;
        switch (top)
        {
            case NCardRewardSelectionScreen crs:
                return CardRewardDecision(crs, top, localSeat, r);
            case NChooseABundleSelectionScreen bs:
                if (bs._completionSource == null || bs._completionSource.Task.IsCompleted || !QuietForLocal(rm, run, me, r))
                {
                    r.Note = "bundle";
                    return false;
                }
                RoomDecisions.Bundle(me, bs._bundles, bs._canSkip, _bundle, _d, localSeat);
                return true;
            case NCrystalSphereScreen cs when cs._entity.DivinationCount > 0:
                if (!QuietForLocal(rm, run, me, r))
                {
                    r.Note = "crystal sphere";
                    return false;
                }
                RoomDecisions.Crystal(cs._entity, _crystal, _d, localSeat);
                return true;
        }

        // the map (it opens on top of a finished terminal reward screen, or when player presses M to peek)
        NMapScreen? map = NMapScreen.Instance;
        if (map != null && map.IsOpen && map.IsTravelEnabled)
        {
            if (!QuietForLocal(rm, run, me, r))
            {
                r.Note = "busy";
                return false;
            }
            r.MapPeek = top is NRewardsScreen mapRw && !rm.RewardsSetSynchronizer.IsRewardsSetCompleted(mapRw._rewardsSet);
            return RoomDecisions.Map(run, _map, _d, localSeat);
        }

        if (top is NRewardsScreen rw)
        {
            RewardsSet set = rw._rewardsSet;
            bool completed = rm.RewardsSetSynchronizer.IsRewardsSetCompleted(set);
            if ((completed && !rw._isTerminal) || !QuietForLocal(rm, run, me, r) || AsyncActivityTracker.HasPendingRewardInSet(set))
            {
                r.Note = "rewards";
                return false;
            }
            _reward.Set = set;
            _reward.Terminal = rw._isTerminal;
            RoomDecisions.Reward(run, set, _reward, _d, localSeat);
            return true;
        }

        // Unknown overlay screen (or finished Crystal Sphere still animating before Proceed enables):
        // do NOT fall through to P2/P3 behind the overlay.
        if (top is NCrystalSphereScreen csDone)
        {
            if (csDone._proceedButton == null || !GodotObject.IsInstanceValid(csDone._proceedButton) || !csDone._proceedButton.IsEnabled)
            {
                r.Note = "crystal sphere";
                return false;
            }
        }
        else if (top != null)
        {
            r.Note = "overlay";
            return false;
        }

        // P2: combat
        CombatManager cm = CombatManager.Instance;
        if (cm.IsInProgress)
        {
            NotReady why = CombatDecision.Enumerate(
                cm,
                rm,
                run,
                me,
                localSeat,
                _combat,
                _d.Reset(DecisionKind.Combat, null, actingSeat: localSeat, context: _combat),
                includeTeammateActions && !r.Preview,
                out bool hasTeammateActions,
                out bool teammatesBusy,
                out int choosingTeammateSeat);
            if (why != NotReady.Ready)
            {
                r.Note = why.ToString();
                return false;
            }
            r.HasTeammateActions = hasTeammateActions;
            r.ChoosingTeammateSeat = choosingTeammateSeat;
            r.Preview |= teammatesBusy;
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && hand.IsInCardSelection)
            {
                r.Note = "hand selection";
                return false;
            }
            return true;
        }

        // P3: the room
        if (!QuietForLocal(rm, run, me, r))
        {
            r.Note = "busy";
            return false;
        }
        NRun nrun = NRun.Instance!;
        NEventRoom? ev = nrun.EventRoom;
        if (ev != null && run.CurrentRoom is EventRoom)
        {
            EventModel model = rm.EventSynchronizer.GetEventForPlayer(me);
            if (IsLocalEventOptionRunning(rm.EventSynchronizer, model))
            {
                r.Note = "event option running";
                return false;
            }
            if (model is FakeMerchant fm && !fm.StartedFight)
            {
                if (fm.Inventory == null || fm.Inventory._purchaseInFlight)
                {
                    r.Note = "fake merchant";
                    return false;
                }
                RoomDecisions.FakeMerchantShop(fm, _shop, _d, localSeat);
                return true;
            }
            if (ev.CustomEventNode == null && ev.Layout != null && !ev.Layout.OptionButtons.Any())
            {
                r.Note = "event loading";
                return false;
            }
            if (!RoomDecisions.Event(model, me, _event, _d, localSeat))
            {
                r.Note = "event";
                return false;
            }
            if (top is not NCrystalSphereScreen && ev.CustomEventNode == null && ev.Layout != null)
            {
                bool dialogueClickable = ev.Layout is MegaCrit.Sts2.Core.Nodes.Events.NAncientEventLayout anc
                    && anc._dialogueHitbox is MegaCrit.Sts2.Core.Nodes.GodotExtensions.NClickableControl hit
                    && hit.Visible && hit.IsEnabled;
                if (!dialogueClickable)
                {
                    bool anyClickable = false;
                    foreach (var btn in ev.Layout.OptionButtons)
                    {
                        if (btn.Option == null || btn.IsQueuedForDeletion() || !Assist.Clickable(btn))
                        {
                            continue;
                        }
                        for (int i = 0; i < _d.Actions.Count; i++)
                        {
                            LegalAction act = _d.Actions[i];
                            if (act.Verb == Verb.Proceed || ReferenceEquals(btn.Option, act.Source.EventOption))
                            {
                                anyClickable = true;
                                break;
                            }
                        }
                        if (anyClickable)
                        {
                            break;
                        }
                    }
                    if (!anyClickable)
                    {
                        r.Note = "event animating";
                        return false;
                    }
                }
            }
            return true;
        }
        NRestSiteRoom? rest = nrun.RestSiteRoom;
        if (rest != null && run.CurrentRoom is RestSiteRoom)
        {
            if (rest._roomExiting || NTargetManager.Instance?.IsInSelection == true)
            {
                r.Note = "rest";
                return false;
            }
            List<NRestSiteButton> restButtons = Assist.FindAll<NRestSiteButton>(rest);
            if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b._executingOption))
            {
                r.Note = "rest";
                return false;
            }
            if (!RoomDecisions.Rest(run, me, _rest, _d, localSeat))
            {
                r.Note = "rest";
                return false;
            }
            bool anyEnabled = false;
            for (int i = 0; i < _d.Actions.Count; i++)
            {
                LegalAction act = _d.Actions[i];
                if (act.Verb == Verb.Proceed)
                {
                    if (rest.ProceedButton != null && GodotObject.IsInstanceValid(rest.ProceedButton) && rest.ProceedButton.IsEnabled)
                    {
                        anyEnabled = true;
                        break;
                    }
                }
                else if (act.Verb == Verb.ChooseOption)
                {
                    if (restButtons.Exists(b => GodotObject.IsInstanceValid(b) && !b.IsQueuedForDeletion() && b.IsEnabled && ReferenceEquals(b.Option, act.Source.RestOption)))
                    {
                        anyEnabled = true;
                        break;
                    }
                }
            }
            if (!anyEnabled)
            {
                r.Note = "rest";
                return false;
            }
            return true;
        }
        NMerchantRoom? merchant = nrun.MerchantRoom;
        if (merchant != null && run.CurrentRoom is MerchantRoom)
        {
            string? wait = RoomDecisions.Shop(me, run, rm.MerchantSynchronizer.GetInventoryFor(me), _shop, _d, localSeat);
            if (wait != null)
            {
                r.Note = wait;
                return false;
            }
            return true;
        }
        NTreasureRoom? treasure = nrun.TreasureRoom;
        if (treasure != null && run.CurrentRoom is TreasureRoom troom)
        {
            return TreasureDecision(rm, treasure, troom, localSeat, r);
        }
        r.Note = "no decision";
        return false;
    }

    private bool CardRewardDecision(NCardRewardSelectionScreen screen, IOverlayScreen top, int localSeat, ScanResult r)
    {
        if (screen._completionSource == null || screen._completionSource.Task.IsCompleted)
        {
            r.Note = "card reward";
            return false;
        }
        CardReward? reward = null;
        if (NOverlayStack.Instance!._overlays is { } overlays)
        {
            foreach (IOverlayScreen o in overlays)
            {
                if (o is NRewardsScreen rs)
                {
                    foreach (Reward x in rs._rewardsSet.Rewards)
                    {
                        if (x is CardReward cr && ReferenceEquals(cr._currentlyShownScreen, screen))
                        {
                            reward = cr;
                        }
                    }
                }
            }
        }
        if (reward == null)
        {
            r.Note = "card reward without its reward";
            return false;
        }
        RoomDecisions.CardReward(reward, screen._options, screen._extraOptions, _cardReward, _exposed, _d, localSeat);
        return true;
    }

    private bool TreasureDecision(RunManager rm, NTreasureRoom node, TreasureRoom room, int localSeat, ScanResult r)
    {
        IReadOnlyList<RelicModel>? relics = rm.TreasureRoomRelicSynchronizer.CurrentRelics;
        if (node._isRelicCollectionOpen)
        {
            if (relics == null || relics.Count == 0)
            {
                r.Note = "relic picking";
                return false;
            }
            var holders = node._relicCollection?.HoldersInUse;
            if (holders == null || holders.Count < relics.Count)
            {
                r.Note = "relic animating";
                return false;
            }
            bool anyClickable = false;
            for (int i = 0; i < relics.Count; i++)
            {
                if (Assist.Clickable(holders[i]))
                {
                    anyClickable = true;
                    break;
                }
            }
            if (!anyClickable)
            {
                r.Note = "relic animating";
                return false;
            }
            RoomDecisions.Treasure(room, TreasurePhase.Relic, relics, false, _treasure, _d, localSeat);
            return true;
        }
        if (node._proceedButtonState == NTreasureRoom.ProceedButtonState.Proceed)
        {
            if (AsyncActivityTracker.HasPendingRelicObtain())
            {
                r.Note = "relic obtain";
                return false;
            }
            if (!Assist.Clickable(node.ProceedButton))
            {
                r.Note = "treasure proceed";
                return false;
            }
            RoomDecisions.Treasure(room, TreasurePhase.Relic, Array.Empty<RelicModel>(), true, _treasure, _d, localSeat);
            return true;
        }
        if (node._chestButton.IsEnabled)
        {
            RoomDecisions.Treasure(room, TreasurePhase.Chest, Array.Empty<RelicModel>(), false, _treasure, _d, localSeat);
            return true;
        }
        r.Note = "chest opening";
        return false;
    }

    /// <summary>
    /// The current selection of the screen that shows this prompt, or null while that screen is not open yet
    /// (hand prompts: NPlayerHand in selection mode; the others: their overlay on top of the stack).
    /// </summary>
    private static IReadOnlyCollection<CardModel>? OpenSelection(SelectionPrompt p, IOverlayScreen? top)
    {
        switch (p.Kind)
        {
            case CardSelectKind.Hand:
            case CardSelectKind.HandDiscard:
            case CardSelectKind.HandUpgrade:
            {
                NPlayerHand? hand = NPlayerHand.Instance;
                return hand != null && hand.IsInCardSelection ? hand._selectedCards : null;
            }
            case CardSelectKind.ChooseACard:
                return top is NChooseACardSelectionScreen ? Array.Empty<CardModel>() : null;
            default:
                return top switch
                {
                    NSimpleCardSelectScreen s => s._selectedCards,
                    NCombatPileCardSelectScreen s => s._selectedCards,
                    NDeckUpgradeSelectScreen s => s._selectedCards,
                    NDeckTransformSelectScreen s => s._selectedCards,
                    NDeckEnchantSelectScreen s => s._selectedCards,
                    NDeckCardSelectScreen s => s._selectedCards,
                    _ => null,
                };
        }
    }
}
