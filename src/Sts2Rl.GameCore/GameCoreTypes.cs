using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Godot;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.GameCore;

/// <summary>
/// Binds one projected OptionToken slot to its live execution callback and optional
/// Godot Control anchor (used by AI Advisor mode to draw probability overlays).
/// </summary>
public sealed class OptionBinding
{
    public required OptionToken Token { get; init; }
    public required string Label { get; init; }
    public Control? UiAnchor { get; init; }
    public Func<Task>? ExecuteAsync { get; init; }
}

/// <summary>
/// Complete decision-point projection for the local player (singleplayer or multiplayer co-op).
/// </summary>
public sealed class ProjectedDecisionState
{
    public required ObservationSnapshot Snapshot { get; init; }
    public required bool[] AuthoritativeActionMask { get; init; }
    public required Player LocalPlayer { get; init; }
    public required IReadOnlyList<CardModel> HandCards { get; init; }
    public required IReadOnlyList<PotionModel?> PotionSlots { get; init; }
    public required IReadOnlyList<Creature> Enemies { get; init; }
    public required IReadOnlyList<Creature> Allies { get; init; }
    public required IReadOnlyList<OptionBinding> Options { get; init; }
    public Func<Task>? ConfirmActionAsync { get; init; }
    public bool IsDecisionReady { get; init; }
    public bool IsRunOver { get; init; }
    public RunOutcome Outcome { get; init; }

    // Telemetry for training reward shaping (kept strictly outside ObservationSnapshot).
    public int LocalPlayerHp { get; init; }
    public int LocalPlayerMaxHp { get; init; }
    public int LocalPlayerGold { get; init; }
    public int TotalFloor { get; init; }
    public int AliveEnemies { get; init; }
    public int TotalEnemyHp { get; init; }
    public int DeckSize { get; init; }
    public int UpgradedCardCount { get; init; }
    public int RelicCount { get; init; }
    public int PotionCount { get; init; }
    public bool HasUnclaimedFreeReward { get; init; }
}
