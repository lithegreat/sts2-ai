using System.Text;

namespace Sts2Rl.Contracts.Observation;

public static class ObservationEncoder
{
    public const ushort ProtocolVersion = 4;
    public const ushort HeaderFlags = 0;
    public const int HeaderFieldsBytes = 8;
    public const int LengthPrefixBytes = 4;
    public const int MaxPayloadBytes = 65536;

    private static readonly byte[] MagicBytes = [(byte)'S', (byte)'2', (byte)'R', (byte)'L'];

    public static byte[] Encode(ObservationSnapshot snapshot)
    {
        var canonical = ObservationCanonicalizer.Normalize(snapshot);

        using var payloadStream = new MemoryStream();
        using (var writer = new BinaryWriter(payloadStream, Encoding.UTF8, leaveOpen: true))
        {
            WritePayload(writer, canonical);
        }

        var payload = payloadStream.ToArray();
        if (payload.Length > MaxPayloadBytes)
        {
            throw new ObservationFormatException("Encoded payload exceeds maximum length.");
        }

        using var frameStream = new MemoryStream(HeaderFieldsBytes + LengthPrefixBytes + payload.Length);
        using (var writer = new BinaryWriter(frameStream, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write(MagicBytes);
            writer.Write(ProtocolVersion);
            writer.Write(HeaderFlags);
            writer.Write((uint)payload.Length);
            writer.Write(payload);
        }

        return frameStream.ToArray();
    }

    private static void WritePayload(BinaryWriter w, ObservationSnapshot s)
    {
        // Section 1: summary.
        w.Write((byte)s.Summary.ScreenKind);
        w.Write(s.Summary.ActIndex);
        w.Write(s.Summary.AscensionLevel);
        w.Write((byte)s.Summary.RunOutcome);
        w.Write(s.Summary.ActFloor);
        w.Write(s.Summary.TotalFloor);
        w.Write(s.Summary.ContextId);
        w.Write(s.Summary.SelectMin);
        w.Write(s.Summary.SelectMax);
        w.Write(s.Summary.SelectedCount);
        w.Write(s.Summary.PlayerCount);
        w.Write(s.Summary.BossEncounterId);
        w.Write(s.Summary.SecondBossEncounterId);
        w.Write(s.Summary.ShopRemovalCount);
        w.Write(s.Summary.ShopRemovalPrice);
        w.Write(s.Summary.ActCombatsDone);
        w.Write(s.Summary.ActElitesDone);
        w.Write(s.Summary.LastEliteId);
        w.Write(s.Summary.HistoryRoomSteps);
        w.Write(s.Summary.HistoryLastAction);
        w.Write(s.Summary.HistoryDeclinedRewards);

        // Section 2: player.
        w.Write(s.Player.CharacterId);
        w.Write(s.Player.Hp);
        w.Write(s.Player.MaxHp);
        w.Write(s.Player.Block);
        w.Write(s.Player.Energy);
        w.Write(s.Player.MaxEnergy);
        w.Write(s.Player.Stars);
        w.Write(s.Player.OrbSlots);
        w.Write(s.Player.ArrowSlots);
        w.Write(s.Player.AvailableArrows);
        w.Write(s.Player.Gold);

        w.Write((ushort)s.Player.PotionSlots.Count);
        foreach (var slot in s.Player.PotionSlots)
        {
            w.Write(slot.PotionId);
            w.Write((byte)slot.TargetKind);
            w.Write(slot.Usable);
            w.Write(slot.Discardable);
        }

        w.Write((ushort)s.Player.Powers.Count);
        foreach (var power in s.Player.Powers)
        {
            WritePower(w, power);
        }

        w.Write((ushort)s.Player.Relics.Count);
        foreach (var relic in s.Player.Relics)
        {
            w.Write(relic.RelicId);
            w.Write(relic.StackCount);
            w.Write(relic.Counter);
            w.Write(relic.UsedUp);
            w.Write(relic.TriggerArmed);
        }

        w.Write((ushort)s.Player.Orbs.Count);
        foreach (var orb in s.Player.Orbs)
        {
            w.Write(orb.OrbId);
            w.Write(orb.PassiveValue);
            w.Write(orb.EvokeValue);
        }

        w.Write((ushort)s.Player.MasterDeck.Count);
        foreach (var card in s.Player.MasterDeck)
        {
            WriteCard(w, card);
        }

        // Section 3: combat.
        w.Write(s.Combat.TurnNumber);
        w.Write(s.Combat.RoundNumber);

        w.Write((ushort)s.Combat.Hand.Count);
        foreach (var card in s.Combat.Hand)
        {
            WriteCard(w, card);
        }

        w.Write((ushort)s.Combat.DrawPile.Count);
        foreach (var entry in s.Combat.DrawPile)
        {
            w.Write(entry.CardId);
            w.Write(entry.UpgradeLevel);
            w.Write(entry.Count);
        }

        w.Write((ushort)s.Combat.DiscardPile.Count);
        foreach (var card in s.Combat.DiscardPile)
        {
            WriteCard(w, card);
        }

        w.Write((ushort)s.Combat.ExhaustPile.Count);
        foreach (var card in s.Combat.ExhaustPile)
        {
            WriteCard(w, card);
        }

        w.Write((ushort)s.Combat.Allies.Count);
        foreach (var ally in s.Combat.Allies)
        {
            w.Write(ally.MonsterId);
            w.Write(ally.IsPlayer);
            w.Write(ally.Hp);
            w.Write(ally.MaxHp);
            w.Write(ally.Block);

            w.Write((ushort)ally.Powers.Count);
            foreach (var power in ally.Powers)
            {
                WritePower(w, power);
            }
        }

        w.Write((ushort)s.Combat.Enemies.Count);
        foreach (var enemy in s.Combat.Enemies)
        {
            w.Write(enemy.MonsterId);
            w.Write(enemy.Hp);
            w.Write(enemy.MaxHp);
            w.Write(enemy.Block);

            w.Write((ushort)enemy.Powers.Count);
            foreach (var power in enemy.Powers)
            {
                WritePower(w, power);
            }

            w.Write((byte)enemy.VisibleIntent.Kind);
            w.Write(enemy.VisibleIntent.Damage);
            w.Write(enemy.VisibleIntent.Hits);
            w.Write(enemy.VisibleIntent.Block);
            w.Write(enemy.VisibleIntent.IntentFlags);
            w.Write(enemy.PassiveTurnDamage);
            w.Write(enemy.PassiveLethal);
            w.Write(enemy.ForecastDamage);
            w.Write(enemy.ForecastAttackPct);
            w.Write(enemy.ForecastBuffPct);
            w.Write(enemy.ForecastDebuffPct);
        }

        w.Write((ushort)s.Combat.TargetPreviews.Count);
        foreach (var tp in s.Combat.TargetPreviews)
        {
            w.Write(tp.HandSlot);
            w.Write(tp.EnemySlot);
            w.Write(tp.Damage);
            w.Write(tp.Lethal);
        }

        // Section 4: map.
        w.Write((ushort)s.Map.Nodes.Count);
        foreach (var node in s.Map.Nodes)
        {
            w.Write(node.Col);
            w.Write(node.Row);
            w.Write((byte)node.Kind);
            w.Write(node.Visited);
        }

        w.Write((ushort)s.Map.Edges.Count);
        foreach (var edge in s.Map.Edges)
        {
            w.Write(edge.FromLocal);
            w.Write(edge.ToLocal);
        }

        w.Write(s.Map.CurrentNode);

        // Section 5: choices.
        w.Write((ushort)s.Choices.Options.Count);
        foreach (var option in s.Choices.Options)
        {
            w.Write((byte)option.OptionKind);
            w.Write(option.EntityId);
            w.Write(option.UpgradeLevel);
            w.Write(option.Price);
            w.Write(option.Enabled);
            w.Write(option.Amount);
            w.Write(option.Selected);
            w.Write(option.EnchantmentId);
            w.Write(option.OptionFlags);
            w.Write(option.PreviewCostDelta);
            w.Write(option.PreviewDamageDelta);
            w.Write(option.PreviewBlockDelta);
        }
        w.Write((byte)s.Choices.ParentScreenKind);
        w.Write((ushort)s.Choices.ParentItemIds.Count);
        foreach (var pid in s.Choices.ParentItemIds)
        {
            w.Write(pid);
        }
    }

    private static void WritePower(BinaryWriter w, PowerToken power)
    {
        w.Write(power.PowerId);
        w.Write(power.Amount);
        w.Write(power.DisplayAmount);
    }

    private static void WriteCard(BinaryWriter w, CardToken card)
    {
        w.Write(card.CardId);
        w.Write(card.UpgradeLevel);
        w.Write((byte)card.CostKind);
        w.Write(card.Cost);
        w.Write((byte)card.TargetKind);
        w.Write(card.Playable);
        w.Write(card.PreviewDamage);
        w.Write(card.PreviewBlock);
        w.Write(card.PreviewHits);
        w.Write(card.Flags);
        w.Write(card.EnchantmentId);
        w.Write(card.AfflictionId);
    }
}
