namespace Sts2Rl.Contracts.Observation;

public static partial class ObservationCanonicalizer
{
    private static (MapState Map, ushort[] OldToNew) CloneMap(MapState source)
    {
        if (source.Nodes is null || source.Edges is null)
            throw new ObservationFormatException("Map lists are required.");
        if (source.Nodes.Count > ObservationLimits.MaxMapNodes || source.Edges.Count > ObservationLimits.MaxMapEdges)
            throw new ObservationFormatException("Map exceeds limits.");

        var cloned = new List<MapNodeToken>(source.Nodes.Count);
        var coordinates = new HashSet<(byte Col, byte Row)>();
        foreach (var node in source.Nodes)
        {
            if (node is null) throw new ObservationFormatException("Map node is null.");
            if (!coordinates.Add((node.Col, node.Row)))
                throw new ObservationFormatException("Duplicate map node coordinates.");
            cloned.Add(new MapNodeToken
            {
                Col = node.Col,
                Row = node.Row,
                Kind = RequireEnum(node.Kind, "map.node.kind"),
                Visited = RequireBool(node.Visited, "map.node.visited")
            });
        }

        var order = Enumerable.Range(0, cloned.Count)
            .OrderBy(i => (cloned[i].Row, cloned[i].Col, (byte)cloned[i].Kind, cloned[i].Visited))
            .ToArray();

        var oldToNew = new ushort[cloned.Count];
        var nodes = new List<MapNodeToken>(cloned.Count);
        for (var newIndex = 0; newIndex < order.Length; newIndex++)
        {
            oldToNew[order[newIndex]] = (ushort)newIndex;
            nodes.Add(cloned[order[newIndex]]);
        }

        var edgeSet = new HashSet<(ushort From, ushort To)>();
        foreach (var edge in source.Edges)
        {
            if (edge is null) throw new ObservationFormatException("Map edge is null.");
            if (edge.FromLocal >= cloned.Count || edge.ToLocal >= cloned.Count)
                throw new ObservationFormatException("Map edge references an invalid local node.");
            edgeSet.Add((oldToNew[edge.FromLocal], oldToNew[edge.ToLocal]));
        }

        ushort currentNode = source.CurrentNode == ObservationLimits.NoMapNode
            ? ObservationLimits.NoMapNode
            : source.CurrentNode < cloned.Count
                ? oldToNew[source.CurrentNode]
                : throw new ObservationFormatException("Current map node is out of range.");

        return (new MapState
        {
            Nodes = nodes,
            Edges = edgeSet.OrderBy(e => e.From).ThenBy(e => e.To).Select(e => new MapEdge { FromLocal = e.From, ToLocal = e.To }).ToList(),
            CurrentNode = currentNode
        }, oldToNew);
    }

    private static ChoiceState CloneChoices(ChoiceState source, ushort[] mapOldToNew)
    {
        if (source.Options is null) throw new ObservationFormatException("Choice options are required.");
        RequireLimit(source.Options.Count, ObservationLimits.MaxChoices, "Too many choice options.");

        var options = source.Options.Select(o =>
        {
            if (o is null) throw new ObservationFormatException("Choice option is null.");
            var kind = RequireEnum(o.OptionKind, "choices.option_kind");
            var amount = o.Amount;
            if (kind == OptionKind.MapChoice && mapOldToNew.Length > 0)
            {
                if (amount < 0 || amount >= mapOldToNew.Length)
                    throw new ObservationFormatException("MapChoice option references an invalid map node.");
                amount = mapOldToNew[amount];
            }
            return new OptionToken
            {
                OptionKind = kind,
                EntityId = o.EntityId,
                UpgradeLevel = o.UpgradeLevel,
                Price = o.Price,
                Enabled = RequireBool(o.Enabled, "choices.enabled"),
                Amount = amount,
                Selected = RequireBool(o.Selected, "choices.selected"),
                EnchantmentId = o.EnchantmentId,
                OptionFlags = o.OptionFlags,
                PreviewCostDelta = o.PreviewCostDelta,
                PreviewDamageDelta = o.PreviewDamageDelta,
                PreviewBlockDelta = o.PreviewBlockDelta
            };
        }).ToList();

        var parentItems = source.ParentItemIds is null ? new List<ushort>() : source.ParentItemIds.ToList();
        RequireLimit(parentItems.Count, ObservationLimits.MaxParentItems, "Too many parent item ids.");
        parentItems.Sort();

        return new ChoiceState
        {
            Options = options,
            ParentScreenKind = RequireEnum(source.ParentScreenKind, "choices.parent_screen_kind"),
            ParentItemIds = parentItems
        };
    }

    private static PotionToken ClonePotion(PotionToken? source)
    {
        if (source is null) throw new ObservationFormatException("Potion slot is null.");
        var targetKind = RequireEnum(source.TargetKind, "player.potion.target_kind");
        var usable = RequireBool(source.Usable, "player.potion.usable");
        var discardable = RequireBool(source.Discardable, "player.potion.discardable");
        return source.PotionId == 0
            ? new PotionToken { PotionId = 0, TargetKind = CardTargetKind.None, Usable = 0, Discardable = 0 }
            : new PotionToken { PotionId = source.PotionId, TargetKind = targetKind, Usable = usable, Discardable = discardable };
    }

    private static OrbToken CloneOrb(OrbToken? source)
    {
        if (source is null) throw new ObservationFormatException("Orb is null.");
        return new OrbToken { OrbId = source.OrbId, PassiveValue = source.PassiveValue, EvokeValue = source.EvokeValue };
    }

    private static PowerToken ClonePower(PowerToken? source, string path)
    {
        if (source is null) throw new ObservationFormatException($"{path} is null.");
        return new PowerToken { PowerId = source.PowerId, Amount = source.Amount, DisplayAmount = source.DisplayAmount };
    }

    private static RelicToken CloneRelic(RelicToken? source)
    {
        if (source is null) throw new ObservationFormatException("Relic is null.");
        return new RelicToken
        {
            RelicId = source.RelicId,
            StackCount = source.StackCount,
            Counter = source.Counter,
            UsedUp = RequireBool(source.UsedUp, "relic.used_up"),
            TriggerArmed = RequireBool(source.TriggerArmed, "relic.trigger_armed")
        };
    }

    private static CardToken CloneCard(CardToken? source, string path)
    {
        if (source is null) throw new ObservationFormatException($"{path} card is null.");
        return new CardToken
        {
            CardId = source.CardId,
            UpgradeLevel = source.UpgradeLevel,
            CostKind = RequireEnum(source.CostKind, $"{path}.cost_kind"),
            Cost = source.Cost,
            TargetKind = RequireEnum(source.TargetKind, $"{path}.target_kind"),
            Playable = RequireBool(source.Playable, $"{path}.playable"),
            PreviewDamage = source.PreviewDamage,
            PreviewBlock = source.PreviewBlock,
            PreviewHits = source.PreviewHits,
            Flags = source.Flags,
            EnchantmentId = source.EnchantmentId,
            AfflictionId = source.AfflictionId
        };
    }

    private static void RequireLimit(int count, int max, string message)
    {
        if (count > max) throw new ObservationFormatException(message);
    }

    private static T RequireEnum<T>(T value, string path) where T : struct, Enum
        => Enum.IsDefined(value) ? value : throw new ObservationFormatException($"{path} has an unknown enum value.");

    private static byte RequireBool(byte value, string path)
        => value <= 1 ? value : throw new ObservationFormatException($"{path} must be 0 or 1.");

    private static int ComparePowers(PowerToken a, PowerToken b)
        => (a.PowerId, a.Amount, a.DisplayAmount).CompareTo((b.PowerId, b.Amount, b.DisplayAmount));

    private static int CompareRelics(RelicToken a, RelicToken b)
        => (a.RelicId, a.StackCount, a.Counter, a.UsedUp, a.TriggerArmed).CompareTo((b.RelicId, b.StackCount, b.Counter, b.UsedUp, b.TriggerArmed));

    private static int CompareCards(CardToken a, CardToken b)
    {
        int c = (a.CardId, a.UpgradeLevel, (byte)a.CostKind, a.Cost, (byte)a.TargetKind, a.Playable)
            .CompareTo((b.CardId, b.UpgradeLevel, (byte)b.CostKind, b.Cost, (byte)b.TargetKind, b.Playable));
        return c != 0 ? c : (a.PreviewDamage, a.PreviewBlock, a.PreviewHits, a.Flags, a.EnchantmentId, a.AfflictionId)
            .CompareTo((b.PreviewDamage, b.PreviewBlock, b.PreviewHits, b.Flags, b.EnchantmentId, b.AfflictionId));
    }
}
