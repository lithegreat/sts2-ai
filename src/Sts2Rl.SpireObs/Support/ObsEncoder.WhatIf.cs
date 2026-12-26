using System.Collections.Generic;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;

namespace SpireHost.Obs.Encoding;

/// <summary>A player's deck, gold, HP, relics and potion belt as they would be after a choice the UI offers (HUD what-if).</summary>
public sealed record HypotheticalPlayer(
    Player Player,
    IReadOnlyList<CardModel> Cards,
    int Gold,
    int Hp,
    int MaxHp,
    IReadOnlyList<RelicModel> Relics,
    IReadOnlyList<PotionModel?> PotionSlots);

public sealed partial class ObsEncoder
{
    /// <summary>Set only while encoding a what-if frame; null for real frames.</summary>
    public HypotheticalPlayer? WhatIf;

    private IReadOnlyList<CardModel> DeckOf(Player p) => WhatIf?.Player == p ? WhatIf.Cards : p.Deck.Cards;
}
