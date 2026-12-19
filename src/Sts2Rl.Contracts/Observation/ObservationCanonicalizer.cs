namespace Sts2Rl.Contracts.Observation;

public static class ObservationCanonicalizer
{
    public static ObservationSnapshot Normalize(ObservationSnapshot source)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (source.Summary is null || source.Player is null || source.Combat is null ||
            source.Map is null || source.Choices is null)
        {
            throw new ObservationFormatException("Observation sections are required.");
        }

        var (map, oldToNew) = CloneMap(source.Map);

        return new ObservationSnapshot
        {
            Summary = CloneSummary(source.Summary),
            Player = ClonePlayer(source.Player),
            Combat = CloneCombat(source.Combat),
            Map = map,
            Choices = CloneChoices(source.Choices, oldToNew)
        };
    }

    private static SummaryState CloneSummary(SummaryState source) => new()
    {
        ScreenKind = RequireEnum(source.ScreenKind, "summary.screen_kind"),
        ActIndex = source.ActIndex,
        AscensionLevel = source.AscensionLevel,
        RunOutcome = RequireEnum(source.RunOutcome, "summary.run_outcome"),
        ActFloor = source.ActFloor,
        TotalFloor = source.TotalFloor,
        ContextId = source.ContextId,
        SelectMin = source.SelectMin,
        SelectMax = source.SelectMax,
        SelectedCount = source.SelectedCount,
        PlayerCount = source.PlayerCount,
        BossEncounterId = source.BossEncounterId,
        SecondBossEncounterId = source.SecondBossEncounterId,
        ShopRemovalCount = source.ShopRemovalCount,
        ShopRemovalPrice = source.ShopRemovalPrice,
        ActCombatsDone = source.ActCombatsDone,
        ActElitesDone = source.ActElitesDone,
        LastEliteId = source.LastEliteId,
        HistoryRoomSteps = source.HistoryRoomSteps,
        HistoryLastAction = source.HistoryLastAction,
        HistoryDeclinedRewards = source.HistoryDeclinedRewards
    };

    private static PlayerState ClonePlayer(PlayerState source)
    {
        if (source.PotionSlots is null || source.Powers is null || source.Relics is null ||
            source.Orbs is null || source.MasterDeck is null)
        {
            throw new ObservationFormatException("Player lists are required.");
        }

        if (source.PotionSlots.Count > ObservationLimits.MaxPotions)
        {
            throw new ObservationFormatException("Too many potion slots.");
        }

        if (source.Powers.Count > ObservationLimits.MaxPowers)
        {
            throw new ObservationFormatException("Too many player powers.");
        }

        if (source.Relics.Count > ObservationLimits.MaxRelics)
        {
            throw new ObservationFormatException("Too many relics.");
        }

        if (source.Orbs.Count > ObservationLimits.MaxOrbs)
        {
            throw new ObservationFormatException("Too many orbs.");
        }

        if (source.MasterDeck.Count > ObservationLimits.MaxPileCards)
        {
            throw new ObservationFormatException("Master deck exceeds card limit.");
        }

        var potions = source.PotionSlots.Select(ClonePotion).ToList();

        var powers = source.Powers.Select(p => ClonePower(p, "player.power")).ToList();
        powers.Sort(ComparePowers);

        var relics = source.Relics.Select(CloneRelic).ToList();
        relics.Sort(CompareRelics);

        var orbs = source.Orbs.Select(CloneOrb).ToList();

        var masterDeck = source.MasterDeck.Select(c => CloneCard(c, "player.master_deck")).ToList();
        masterDeck.Sort(CompareCards);

        return new PlayerState
        {
            CharacterId = source.CharacterId,
            Hp = source.Hp,
            MaxHp = source.MaxHp,
            Block = source.Block,
            Energy = source.Energy,
            MaxEnergy = source.MaxEnergy,
            Stars = source.Stars,
            OrbSlots = source.OrbSlots,
            ArrowSlots = source.ArrowSlots,
            AvailableArrows = source.AvailableArrows,
            Gold = source.Gold,
            PotionSlots = potions,
            Powers = powers,
            Relics = relics,
            Orbs = orbs,
            MasterDeck = masterDeck
        };
    }

    private static CombatView CloneCombat(CombatView source)
    {
        if (source.Hand is null || source.DrawPile is null || source.DiscardPile is null ||
            source.ExhaustPile is null || source.Allies is null || source.Enemies is null)
        {
            throw new ObservationFormatException("Combat lists are required.");
        }

        if (source.Hand.Count > ObservationLimits.MaxHandCards)
        {
            throw new ObservationFormatException("Too many hand cards.");
        }

        if (source.DiscardPile.Count > ObservationLimits.MaxPileCards ||
            source.ExhaustPile.Count > ObservationLimits.MaxPileCards)
        {
            throw new ObservationFormatException("Pile exceeds card limit.");
        }

        if (source.Allies.Count > ObservationLimits.MaxAllies)
        {
            throw new ObservationFormatException("Too many allies.");
        }

        if (source.Enemies.Count > ObservationLimits.MaxEnemies)
        {
            throw new ObservationFormatException("Too many enemies.");
        }

        // Hand keeps the current UI order.
        var hand = source.Hand.Select(c => CloneCard(c, "combat.hand")).ToList();

        // Discard and exhaust piles are visible in full and sorted canonically.
        var discard = source.DiscardPile.Select(c => CloneCard(c, "combat.discard")).ToList();
        discard.Sort(CompareCards);

        var exhaust = source.ExhaustPile.Select(c => CloneCard(c, "combat.exhaust")).ToList();
        exhaust.Sort(CompareCards);

        var allies = source.Allies.Select(CloneAlly).ToList();
        var enemies = source.Enemies.Select(CloneEnemy).ToList();
        var targetPreviews = CloneTargetPreviews(source.TargetPreviews);

        return new CombatView
        {
            TurnNumber = source.TurnNumber,
            RoundNumber = source.RoundNumber,
            Hand = hand,
            DrawPile = CanonicalizeDrawPile(source.DrawPile),
            DiscardPile = discard,
            ExhaustPile = exhaust,
            Allies = allies,
            Enemies = enemies,
            TargetPreviews = targetPreviews
        };
    }

    private static List<HandTargetPreview> CloneTargetPreviews(List<HandTargetPreview>? source)
    {
        if (source is null || source.Count == 0) return new List<HandTargetPreview>();
        if (source.Count > ObservationLimits.MaxTargetPreviews)
        {
            throw new ObservationFormatException("Too many target previews.");
        }
        var list = source.Select(tp =>
        {
            if (tp is null) throw new ObservationFormatException("Target preview is null.");
            if (tp.HandSlot >= ObservationLimits.MaxHandCards || tp.EnemySlot >= ObservationLimits.MaxEnemies)
            {
                throw new ObservationFormatException("Target preview slot out of range.");
            }
            return new HandTargetPreview
            {
                HandSlot = tp.HandSlot,
                EnemySlot = tp.EnemySlot,
                Damage = tp.Damage,
                Lethal = RequireBool(tp.Lethal, "combat.target_preview.lethal")
            };
        }).ToList();
        list.Sort((a, b) =>
        {
            int c = a.HandSlot.CompareTo(b.HandSlot);
            if (c != 0) return c;
            c = a.EnemySlot.CompareTo(b.EnemySlot);
            if (c != 0) return c;
            c = a.Damage.CompareTo(b.Damage);
            return c != 0 ? c : a.Lethal.CompareTo(b.Lethal);
        });
        return list;
    }

    private static List<DrawPileEntry> CanonicalizeDrawPile(List<DrawPileEntry> source)
    {
        if (source.Count > ObservationLimits.MaxDrawEntries)
        {
            throw new ObservationFormatException("Too many draw pile entries.");
        }

        var counts = new Dictionary<(ushort CardId, byte UpgradeLevel), int>();
        long total = 0;
        foreach (var entry in source)
        {
            if (entry is null)
            {
                throw new ObservationFormatException("Draw pile entry is null.");
            }

            if (entry.Count == 0)
            {
                throw new ObservationFormatException("Draw pile entry count must be positive.");
            }

            total += entry.Count;
            if (total > ObservationLimits.MaxDrawCards)
            {
                throw new ObservationFormatException("Draw pile card count exceeds limit.");
            }

            var key = (entry.CardId, entry.UpgradeLevel);
            counts.TryGetValue(key, out var current);
            var next = current + entry.Count;
            if (next > ushort.MaxValue)
            {
                throw new ObservationFormatException("Draw pile entry count overflows u16.");
            }

            counts[key] = next;
        }

        if (counts.Count > ObservationLimits.MaxDrawEntries)
        {
            throw new ObservationFormatException("Canonical draw pile entries exceed limit.");
        }

        return counts
            .OrderBy(kv => kv.Key.CardId)
            .ThenBy(kv => kv.Key.UpgradeLevel)
            .Select(kv => new DrawPileEntry
            {
                CardId = kv.Key.CardId,
                UpgradeLevel = kv.Key.UpgradeLevel,
                Count = (ushort)kv.Value
            })
            .ToList();
    }

    private static AllyToken CloneAlly(AllyToken source)
    {
        if (source is null)
        {
            throw new ObservationFormatException("Ally is null.");
        }

        if (source.Powers is null)
        {
            throw new ObservationFormatException("Ally powers are required.");
        }

        if (source.Powers.Count > ObservationLimits.MaxPowers)
        {
            throw new ObservationFormatException("Too many ally powers.");
        }

        var powers = source.Powers.Select(p => ClonePower(p, "ally.power")).ToList();
        powers.Sort(ComparePowers);

        return new AllyToken
        {
            MonsterId = source.MonsterId,
            IsPlayer = RequireBool(source.IsPlayer, "ally.is_player"),
            Hp = source.Hp,
            MaxHp = source.MaxHp,
            Block = source.Block,
            Powers = powers
        };
    }

    private static EnemyToken CloneEnemy(EnemyToken source)
    {
        if (source is null)
        {
            throw new ObservationFormatException("Enemy is null.");
        }

        if (source.Powers is null || source.VisibleIntent is null)
        {
            throw new ObservationFormatException("Enemy powers and visible intent are required.");
        }

        if (source.Powers.Count > ObservationLimits.MaxPowers)
        {
            throw new ObservationFormatException("Too many enemy powers.");
        }

        var powers = source.Powers.Select(p => ClonePower(p, "enemy.power")).ToList();
        powers.Sort(ComparePowers);

        var intent = source.VisibleIntent;
        var kind = RequireEnum(intent.Kind, "enemy.visible_intent.kind");
        return new EnemyToken
        {
            MonsterId = source.MonsterId,
            Hp = source.Hp,
            MaxHp = source.MaxHp,
            Block = source.Block,
            Powers = powers,
            VisibleIntent = kind == VisibleIntentKind.Unknown
                ? new VisibleIntent { Kind = kind, Damage = 0, Hits = 0, Block = 0, IntentFlags = 0 }
                : new VisibleIntent
                {
                    Kind = kind,
                    Damage = intent.Damage,
                    Hits = intent.Hits,
                    Block = intent.Block,
                    IntentFlags = (ushort)((intent.IntentFlags & 0x0FFEu) | (1u << (int)kind))
                },
            PassiveTurnDamage = source.PassiveTurnDamage,
            PassiveLethal = RequireBool(source.PassiveLethal, "enemy.passive_lethal")
        };
    }

    private static (MapState Map, ushort[] OldToNew) CloneMap(MapState source)
    {
        if (source.Nodes is null || source.Edges is null)
        {
            throw new ObservationFormatException("Map lists are required.");
        }

        if (source.Nodes.Count > ObservationLimits.MaxMapNodes ||
            source.Edges.Count > ObservationLimits.MaxMapEdges)
        {
            throw new ObservationFormatException("Map exceeds limits.");
        }

        var oldNodes = source.Nodes;
        var cloned = new List<MapNodeToken>(oldNodes.Count);
        var coordinates = new HashSet<(byte Col, byte Row)>();
        foreach (var node in oldNodes)
        {
            if (node is null)
            {
                throw new ObservationFormatException("Map node is null.");
            }

            var kind = RequireEnum(node.Kind, "map.node.kind");
            var visited = RequireBool(node.Visited, "map.node.visited");
            if (!coordinates.Add((node.Col, node.Row)))
            {
                throw new ObservationFormatException("Duplicate map node coordinates.");
            }

            cloned.Add(new MapNodeToken
            {
                Col = node.Col,
                Row = node.Row,
                Kind = kind,
                Visited = visited
            });
        }

        var order = Enumerable.Range(0, cloned.Count)
            .OrderBy(i => cloned[i].Row)
            .ThenBy(i => cloned[i].Col)
            .ThenBy(i => (byte)cloned[i].Kind)
            .ThenBy(i => cloned[i].Visited)
            .ToArray();

        var oldToNew = new ushort[cloned.Count];
        var nodes = new List<MapNodeToken>(cloned.Count);
        for (var newIndex = 0; newIndex < order.Length; newIndex++)
        {
            var oldIndex = order[newIndex];
            oldToNew[oldIndex] = (ushort)newIndex;
            nodes.Add(cloned[oldIndex]);
        }

        var edgeSet = new HashSet<(ushort From, ushort To)>();
        foreach (var edge in source.Edges)
        {
            if (edge is null)
            {
                throw new ObservationFormatException("Map edge is null.");
            }

            if (edge.FromLocal >= cloned.Count || edge.ToLocal >= cloned.Count)
            {
                throw new ObservationFormatException("Map edge references an invalid local node.");
            }

            edgeSet.Add((oldToNew[edge.FromLocal], oldToNew[edge.ToLocal]));
        }

        var edges = edgeSet
            .OrderBy(e => e.From)
            .ThenBy(e => e.To)
            .Select(e => new MapEdge { FromLocal = e.From, ToLocal = e.To })
            .ToList();

        ushort currentNode;
        if (source.CurrentNode == ObservationLimits.NoMapNode)
        {
            currentNode = ObservationLimits.NoMapNode;
        }
        else
        {
            if (source.CurrentNode >= cloned.Count)
            {
                throw new ObservationFormatException("Current map node is out of range.");
            }

            currentNode = oldToNew[source.CurrentNode];
        }

        return (new MapState
        {
            Nodes = nodes,
            Edges = edges,
            CurrentNode = currentNode
        }, oldToNew);
    }

    private static ChoiceState CloneChoices(ChoiceState source, ushort[] mapOldToNew)
    {
        if (source.Options is null)
        {
            throw new ObservationFormatException("Choice options are required.");
        }

        if (source.Options.Count > ObservationLimits.MaxChoices)
        {
            throw new ObservationFormatException("Too many choice options.");
        }

        var options = source.Options.Select(o =>
        {
            if (o is null)
            {
                throw new ObservationFormatException("Choice option is null.");
            }

            var kind = RequireEnum(o.OptionKind, "choices.option_kind");
            var amount = o.Amount;
            if (kind == OptionKind.MapChoice && mapOldToNew.Length > 0)
            {
                if (amount < 0 || amount >= mapOldToNew.Length)
                {
                    throw new ObservationFormatException("MapChoice option references an invalid map node.");
                }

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

        var parentScreen = RequireEnum(source.ParentScreenKind, "choices.parent_screen_kind");
        var parentItems = source.ParentItemIds is null
            ? new List<ushort>()
            : source.ParentItemIds.ToList();
        if (parentItems.Count > ObservationLimits.MaxParentItems)
        {
            throw new ObservationFormatException("Too many parent item ids.");
        }
        parentItems.Sort();

        return new ChoiceState
        {
            Options = options,
            ParentScreenKind = parentScreen,
            ParentItemIds = parentItems
        };
    }

    private static PotionToken ClonePotion(PotionToken? source)
    {
        if (source is null)
        {
            throw new ObservationFormatException("Potion slot is null.");
        }

        var targetKind = RequireEnum(source.TargetKind, "player.potion.target_kind");
        var usable = RequireBool(source.Usable, "player.potion.usable");
        var discardable = RequireBool(source.Discardable, "player.potion.discardable");
        if (source.PotionId == 0)
        {
            return new PotionToken
            {
                PotionId = 0,
                TargetKind = CardTargetKind.None,
                Usable = 0,
                Discardable = 0
            };
        }

        return new PotionToken
        {
            PotionId = source.PotionId,
            TargetKind = targetKind,
            Usable = usable,
            Discardable = discardable
        };
    }

    private static OrbToken CloneOrb(OrbToken? source)
    {
        if (source is null)
        {
            throw new ObservationFormatException("Orb is null.");
        }

        return new OrbToken
        {
            OrbId = source.OrbId,
            PassiveValue = source.PassiveValue,
            EvokeValue = source.EvokeValue
        };
    }

    private static PowerToken ClonePower(PowerToken? source, string path)
    {
        if (source is null)
        {
            throw new ObservationFormatException($"{path} is null.");
        }

        return new PowerToken
        {
            PowerId = source.PowerId,
            Amount = source.Amount,
            DisplayAmount = source.DisplayAmount
        };
    }

    private static RelicToken CloneRelic(RelicToken? source)
    {
        if (source is null)
        {
            throw new ObservationFormatException("Relic is null.");
        }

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
        if (source is null)
        {
            throw new ObservationFormatException($"{path} card is null.");
        }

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

    private static T RequireEnum<T>(T value, string path) where T : struct, Enum
    {
        if (!Enum.IsDefined(value))
        {
            throw new ObservationFormatException($"{path} has an unknown enum value.");
        }

        return value;
    }

    private static byte RequireBool(byte value, string path)
    {
        if (value > 1)
        {
            throw new ObservationFormatException($"{path} must be 0 or 1.");
        }

        return value;
    }

    private static int ComparePowers(PowerToken a, PowerToken b)
    {
        var c = a.PowerId.CompareTo(b.PowerId);
        if (c != 0) return c;
        c = a.Amount.CompareTo(b.Amount);
        return c != 0 ? c : a.DisplayAmount.CompareTo(b.DisplayAmount);
    }

    private static int CompareRelics(RelicToken a, RelicToken b)
    {
        var c = a.RelicId.CompareTo(b.RelicId);
        if (c != 0) return c;
        c = a.StackCount.CompareTo(b.StackCount);
        if (c != 0) return c;
        c = a.Counter.CompareTo(b.Counter);
        if (c != 0) return c;
        c = a.UsedUp.CompareTo(b.UsedUp);
        return c != 0 ? c : a.TriggerArmed.CompareTo(b.TriggerArmed);
    }

    private static int CompareCards(CardToken a, CardToken b)
    {
        var c = a.CardId.CompareTo(b.CardId);
        if (c != 0) return c;
        c = a.UpgradeLevel.CompareTo(b.UpgradeLevel);
        if (c != 0) return c;
        c = ((byte)a.CostKind).CompareTo((byte)b.CostKind);
        if (c != 0) return c;
        c = a.Cost.CompareTo(b.Cost);
        if (c != 0) return c;
        c = ((byte)a.TargetKind).CompareTo((byte)b.TargetKind);
        if (c != 0) return c;
        c = a.Playable.CompareTo(b.Playable);
        if (c != 0) return c;
        c = a.PreviewDamage.CompareTo(b.PreviewDamage);
        if (c != 0) return c;
        c = a.PreviewBlock.CompareTo(b.PreviewBlock);
        if (c != 0) return c;
        c = a.PreviewHits.CompareTo(b.PreviewHits);
        if (c != 0) return c;
        c = a.Flags.CompareTo(b.Flags);
        if (c != 0) return c;
        c = a.EnchantmentId.CompareTo(b.EnchantmentId);
        return c != 0 ? c : a.AfflictionId.CompareTo(b.AfflictionId);
    }
}
