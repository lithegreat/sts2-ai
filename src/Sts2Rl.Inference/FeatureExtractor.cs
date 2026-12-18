using System;
using System.Collections.Generic;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

/// <summary>
/// Deterministic entity-token feature extractor — 1:1 parity with python/sts2_rl/features.py.
/// </summary>
public sealed class FeatureSequence
{
    public const int FeatureDim = 58;
    public const int MaxTokens = 640;
    public const int VocabCapacity = 2048;
    public const int UnknownId = 1;

    public const int NTokenTypes = 14;
    public const int TokenPlayer = 0;
    public const int TokenHandCard = 1;
    public const int TokenDrawEntry = 2;
    public const int TokenDiscardCard = 3;
    public const int TokenExhaustCard = 4;
    public const int TokenMasterDeckCard = 5;
    public const int TokenEnemy = 6;
    public const int TokenAlly = 7;
    public const int TokenPower = 8;
    public const int TokenRelic = 9;
    public const int TokenPotion = 10;
    public const int TokenOrb = 11;
    public const int TokenOption = 12;
    public const int TokenMapNode = 13;

    public const int OwnerGlobal = 0;
    public const int OwnerPlayer = 1;
    public const int OwnerEnemyBase = 2;
    public const int OwnerAllyBase = 14;
    public const int NOwnerSlots = 22;
    public const int NSlotIds = 129;
    public const int NSubtypeIds = 32;

    public int TokenCount { get; init; }
    public float[] TokenFeatures { get; init; } = Array.Empty<float>(); // [TokenCount * FeatureDim]
    public int[] TokenTypes { get; init; } = Array.Empty<int>();
    public int[] PrimaryIds { get; init; } = Array.Empty<int>();
    public int[] SecondaryIds { get; init; } = Array.Empty<int>();
    public int[] TertiaryIds { get; init; } = Array.Empty<int>();
    public int[] OwnerIds { get; init; } = Array.Empty<int>();
    public int[] SlotIds { get; init; } = Array.Empty<int>();
    public int[] SubtypeIds { get; init; } = Array.Empty<int>();

    public int[] HandTokenIndices { get; init; } = new int[ActionSpace.HandSlots];
    public int[] PotionTokenIndices { get; init; } = new int[ActionSpace.PotionSlots];
    public int[] EnemyTokenIndices { get; init; } = new int[ObservationLimits.MaxEnemies];
    public int[] AllyTokenIndices { get; init; } = new int[ObservationLimits.MaxAllies];
    public int[] OptionTokenIndices { get; init; } = new int[ActionSpace.SelectOptionSlots];
}

public static class FeatureExtractor
{
    private const int IdxHpRatio = 0;
    private const int IdxHpScaled = 1;
    private const int IdxMaxHpScaled = 2;
    private const int IdxBlockScaled = 3;
    private const int IdxEnergyScaled = 4;
    private const int IdxMaxEnergyScaled = 5;
    private const int IdxStarsScaled = 6;
    private const int IdxOrbSlotsScaled = 7;
    private const int IdxArrowSlotsScaled = 8;
    private const int IdxAvailableArrowsScaled = 9;
    private const int IdxGoldScaled = 10;
    private const int IdxActIndexScaled = 11;
    private const int IdxAscensionScaled = 12;
    private const int IdxActFloorScaled = 13;
    private const int IdxTotalFloorScaled = 14;
    private const int IdxRunOutcomeScaled = 15;
    private const int IdxTurnNumberScaled = 16;
    private const int IdxRoundNumberScaled = 17;
    private const int IdxSelectMinScaled = 18;
    private const int IdxSelectMaxScaled = 19;
    private const int IdxSelectedCountScaled = 20;
    private const int IdxPlayerCountScaled = 21;
    private const int IdxIsPlayerFlag = 22;
    private const int IdxUpgradeOrCountScaled = 23;
    private const int IdxCostKindScaled = 24;
    private const int IdxCostScaled = 25;
    private const int IdxPlayableOrEnabled = 26;
    private const int IdxPreviewDamageScaled = 27;
    private const int IdxPreviewBlockScaled = 28;
    private const int IdxPreviewHitsScaled = 29;
    private const int IdxFlagsScaled = 30;
    private const int IdxAmountScaled = 31;
    private const int IdxDisplayAmountScaled = 32;
    private const int IdxStackOrCountScaled = 33;
    private const int IdxCounterScaled = 34;
    private const int IdxUsedUpOrVisited = 35;
    private const int IdxSelectedOrDiscardable = 36;
    private const int IdxPriceScaled = 37;
    private const int IdxIntentDamageScaled = 38;
    private const int IdxIntentHitsScaled = 39;
    private const int IdxIntentBlockScaled = 40;
    private const int IdxMapColScaled = 41;
    private const int IdxMapRowScaled = 42;
    private const int IdxMapIsCurrent = 43;
    private const int IdxMapIsAdjacentStep = 44;
    private const int IdxMapIsReachable = 45;
    private const int IdxMapInDegreeScaled = 46;
    private const int IdxMapOutDegreeScaled = 47;
    private const int IdxMapDownstreamElitesScaled = 48;
    private const int IdxMapDownstreamRestsScaled = 49;
    private const int IdxMapDownstreamShopsScaled = 50;
    private const int IdxIntentHasAttack = 51;
    private const int IdxIntentHasDefend = 52;
    private const int IdxIntentHasBuff = 53;
    private const int IdxIntentHasDebuff = 54;
    private const int IdxOptionRiskFlag = 55;
    private const int IdxOptionRewardFlag = 56;
    private const int IdxOptionKeyScaled = 57;

    private sealed class Builder
    {
        public readonly float[] FlatRows = new float[FeatureSequence.MaxTokens * FeatureSequence.FeatureDim];
        public readonly int[] Types = new int[FeatureSequence.MaxTokens];
        public readonly int[] Primaries = new int[FeatureSequence.MaxTokens];
        public readonly int[] Secondaries = new int[FeatureSequence.MaxTokens];
        public readonly int[] Tertiaries = new int[FeatureSequence.MaxTokens];
        public readonly int[] Owners = new int[FeatureSequence.MaxTokens];
        public readonly int[] Slots = new int[FeatureSequence.MaxTokens];
        public readonly int[] Subtypes = new int[FeatureSequence.MaxTokens];
        public int Count;

        public Span<float> Reserve(
            out int idx,
            int tokenType,
            int primaryId = 0,
            int secondaryId = 0,
            int tertiaryId = 0,
            int ownerId = FeatureSequence.OwnerGlobal,
            int slotId = 0,
            int subtypeId = 0)
        {
            idx = Count++;
            if (idx >= FeatureSequence.MaxTokens)
            {
                throw new InvalidOperationException(
                    $"Visible state produced more than {FeatureSequence.MaxTokens} entity tokens.");
            }
            Types[idx] = tokenType;
            Primaries[idx] = ClampVocab(primaryId);
            Secondaries[idx] = ClampVocab(secondaryId);
            Tertiaries[idx] = ClampVocab(tertiaryId);
            Owners[idx] = Math.Clamp(ownerId, 0, FeatureSequence.NOwnerSlots - 1);
            Slots[idx] = Math.Clamp(slotId, 0, FeatureSequence.NSlotIds - 1);
            Subtypes[idx] = Math.Clamp(subtypeId, 0, FeatureSequence.NSubtypeIds - 1);
            return FlatRows.AsSpan(idx * FeatureSequence.FeatureDim, FeatureSequence.FeatureDim);
        }
    }

    private sealed class MapTopology
    {
        public float[] IsCurrent = Array.Empty<float>();
        public float[] IsAdjacentStep = Array.Empty<float>();
        public float[] IsReachable = Array.Empty<float>();
        public int[] InDegree = Array.Empty<int>();
        public int[] OutDegree = Array.Empty<int>();
        public int[] DownstreamElites = Array.Empty<int>();
        public int[] DownstreamRests = Array.Empty<int>();
        public int[] DownstreamShops = Array.Empty<int>();
    }

    [ThreadStatic]
    private static ulong _cachedMapKey;
    [ThreadStatic]
    private static int _cachedMapNodes;
    [ThreadStatic]
    private static int _cachedMapEdges;
    [ThreadStatic]
    private static ushort _cachedMapCurrent;
    [ThreadStatic]
    private static MapTopology? _cachedMapTopology;

    private static int ClampVocab(int id)
        => (id >= 0 && id < FeatureSequence.VocabCapacity) ? id : FeatureSequence.UnknownId;

    private static ulong ComputeMapFingerprint(MapState map)
    {
        ulong h = 14695981039346656037UL;
        const ulong prime = 1099511628211UL;
        h = (h ^ map.CurrentNode) * prime;
        h = (h ^ (uint)map.Nodes.Count) * prime;
        h = (h ^ (uint)map.Edges.Count) * prime;
        for (int i = 0; i < map.Nodes.Count; i++)
        {
            MapNodeToken n = map.Nodes[i];
            uint packed = (uint)n.Col | ((uint)n.Row << 8) | ((uint)n.Kind << 16) | ((uint)n.Visited << 24);
            h = (h ^ packed) * prime;
        }
        for (int i = 0; i < map.Edges.Count; i++)
        {
            MapEdge e = map.Edges[i];
            uint packed = (uint)e.FromLocal | ((uint)e.ToLocal << 16);
            h = (h ^ packed) * prime;
        }
        return h;
    }

    private static MapTopology ComputeMapTopology(MapState map)
    {
        int n = map.Nodes.Count;
        int eCount = map.Edges.Count;
        ulong fp = ComputeMapFingerprint(map);
        if (_cachedMapTopology != null &&
            _cachedMapKey == fp &&
            _cachedMapNodes == n &&
            _cachedMapEdges == eCount &&
            _cachedMapCurrent == map.CurrentNode)
        {
            return _cachedMapTopology;
        }

        var topo = new MapTopology
        {
            IsCurrent = new float[n],
            IsAdjacentStep = new float[n],
            IsReachable = new float[n],
            InDegree = new int[n],
            OutDegree = new int[n],
            DownstreamElites = new int[n],
            DownstreamRests = new int[n],
            DownstreamShops = new int[n],
        };
        if (n == 0)
        {
            _cachedMapKey = fp;
            _cachedMapNodes = 0;
            _cachedMapEdges = eCount;
            _cachedMapCurrent = map.CurrentNode;
            _cachedMapTopology = topo;
            return topo;
        }

        var adj = new List<int>[n];
        for (int i = 0; i < n; i++)
        {
            adj[i] = new List<int>();
        }
        foreach (MapEdge edge in map.Edges)
        {
            adj[edge.FromLocal].Add(edge.ToLocal);
            topo.OutDegree[edge.FromLocal]++;
            topo.InDegree[edge.ToLocal]++;
        }

        var q = new Queue<int>();
        var visited = new bool[n];
        if (map.CurrentNode != ObservationLimits.NoMapNode && map.CurrentNode < n)
        {
            int cur = map.CurrentNode;
            topo.IsCurrent[cur] = 1f;
            foreach (int nxt in adj[cur])
            {
                topo.IsAdjacentStep[nxt] = 1f;
            }
            visited[cur] = true;
            q.Enqueue(cur);
        }
        else
        {
            int minRow = int.MaxValue;
            for (int i = 0; i < n; i++)
            {
                if (map.Nodes[i].Row < minRow)
                {
                    minRow = map.Nodes[i].Row;
                }
            }
            for (int i = 0; i < n; i++)
            {
                if (map.Nodes[i].Row == minRow)
                {
                    topo.IsAdjacentStep[i] = 1f;
                    visited[i] = true;
                    q.Enqueue(i);
                }
            }
        }

        while (q.Count > 0)
        {
            int u = q.Dequeue();
            topo.IsReachable[u] = 1f;
            foreach (int v in adj[u])
            {
                if (!visited[v])
                {
                    visited[v] = true;
                    q.Enqueue(v);
                }
            }
        }

        var seen = new bool[n];
        for (int start = 0; start < n; start++)
        {
            Array.Clear(seen);
            q.Clear();
            seen[start] = true;
            q.Enqueue(start);
            int elites = 0, rests = 0, shops = 0;
            while (q.Count > 0)
            {
                int u = q.Dequeue();
                MapNodeKind kind = map.Nodes[u].Kind;
                if (kind == MapNodeKind.Elite) elites++;
                else if (kind == MapNodeKind.RestSite) rests++;
                else if (kind == MapNodeKind.Shop) shops++;
                foreach (int v in adj[u])
                {
                    if (!seen[v])
                    {
                        seen[v] = true;
                        q.Enqueue(v);
                    }
                }
            }
            topo.DownstreamElites[start] = elites;
            topo.DownstreamRests[start] = rests;
            topo.DownstreamShops[start] = shops;
        }

        _cachedMapKey = fp;
        _cachedMapNodes = n;
        _cachedMapEdges = eCount;
        _cachedMapCurrent = map.CurrentNode;
        _cachedMapTopology = topo;
        return topo;
    }

    public static FeatureSequence Extract(ObservationSnapshot obs)
    {
        ObservationSnapshot c = ObservationCanonicalizer.Normalize(obs);
        var b = new Builder();
        MapTopology topo = ComputeMapTopology(c.Map);

        int[] handIdx = new int[ActionSpace.HandSlots];
        int[] potionIdx = new int[ActionSpace.PotionSlots];
        int[] enemyIdx = new int[ObservationLimits.MaxEnemies];
        int[] allyIdx = new int[ObservationLimits.MaxAllies];
        int[] optionIdx = new int[ActionSpace.SelectOptionSlots];
        Array.Fill(handIdx, -1);
        Array.Fill(potionIdx, -1);
        Array.Fill(enemyIdx, -1);
        Array.Fill(allyIdx, -1);
        Array.Fill(optionIdx, -1);

        AddPlayer(b, c.Summary, c.Player, c.Combat.TurnNumber, c.Combat.RoundNumber);
        foreach (PowerToken power in c.Player.Powers)
        {
            AddPower(b, power, FeatureSequence.OwnerPlayer);
        }
        foreach (RelicToken relic in c.Player.Relics)
        {
            AddRelic(b, relic);
        }
        int potionCount = Math.Min(c.Player.PotionSlots.Count, ActionSpace.PotionSlots);
        for (int i = 0; i < potionCount; i++)
        {
            potionIdx[i] = AddPotion(b, c.Player.PotionSlots[i], i);
        }
        for (int i = 0; i < c.Player.Orbs.Count; i++)
        {
            AddOrb(b, c.Player.Orbs[i], i);
        }

        int allyCount = Math.Min(c.Combat.Allies.Count, ObservationLimits.MaxAllies);
        for (int i = 0; i < allyCount; i++)
        {
            allyIdx[i] = AddAlly(b, c.Combat.Allies[i], i);
        }
        int enemyCount = Math.Min(c.Combat.Enemies.Count, ObservationLimits.MaxEnemies);
        for (int i = 0; i < enemyCount; i++)
        {
            enemyIdx[i] = AddEnemy(b, c.Combat.Enemies[i], i);
        }

        int handCount = Math.Min(c.Combat.Hand.Count, ActionSpace.HandSlots);
        for (int i = 0; i < handCount; i++)
        {
            handIdx[i] = AddCard(b, c.Combat.Hand[i], FeatureSequence.TokenHandCard, slotId: 1 + i);
        }
        foreach (DrawPileEntry entry in c.Combat.DrawPile)
        {
            AddDrawEntry(b, entry);
        }
        foreach (CardToken card in c.Combat.DiscardPile)
        {
            AddCard(b, card, FeatureSequence.TokenDiscardCard);
        }
        foreach (CardToken card in c.Combat.ExhaustPile)
        {
            AddCard(b, card, FeatureSequence.TokenExhaustCard);
        }
        foreach (CardToken card in c.Player.MasterDeck)
        {
            AddCard(b, card, FeatureSequence.TokenMasterDeckCard);
        }

        int optCount = Math.Min(c.Choices.Options.Count, ActionSpace.SelectOptionSlots);
        for (int i = 0; i < optCount; i++)
        {
            optionIdx[i] = AddOption(b, c.Choices.Options[i], i, c.Map, topo);
        }
        for (int i = 0; i < c.Map.Nodes.Count; i++)
        {
            AddMapNode(b, c.Map.Nodes[i], i, topo, c.Summary);
        }

        int count = b.Count;
        float[] flat = new float[count * FeatureSequence.FeatureDim];
        Buffer.BlockCopy(b.FlatRows, 0, flat, 0, flat.Length * sizeof(float));

        static int[] SliceInt(int[] src, int n)
        {
            int[] dst = new int[n];
            Buffer.BlockCopy(src, 0, dst, 0, n * sizeof(int));
            return dst;
        }

        return new FeatureSequence
        {
            TokenCount = count,
            TokenFeatures = flat,
            TokenTypes = SliceInt(b.Types, count),
            PrimaryIds = SliceInt(b.Primaries, count),
            SecondaryIds = SliceInt(b.Secondaries, count),
            TertiaryIds = SliceInt(b.Tertiaries, count),
            OwnerIds = SliceInt(b.Owners, count),
            SlotIds = SliceInt(b.Slots, count),
            SubtypeIds = SliceInt(b.Subtypes, count),
            HandTokenIndices = handIdx,
            PotionTokenIndices = potionIdx,
            EnemyTokenIndices = enemyIdx,
            AllyTokenIndices = allyIdx,
            OptionTokenIndices = optionIdx,
        };
    }

    private static void AddPlayer(
        Builder b, SummaryState summary, PlayerState player, int turnNumber, int roundNumber)
    {
        Span<float> f = b.Reserve(
            out _,
            FeatureSequence.TokenPlayer,
            primaryId: player.CharacterId,
            secondaryId: summary.ContextId,
            tertiaryId: summary.BossEncounterId,
            ownerId: FeatureSequence.OwnerPlayer,
            subtypeId: (int)summary.ScreenKind);
        f[IdxHpRatio] = player.MaxHp > 0 ? (float)player.Hp / player.MaxHp : 0f;
        f[IdxHpScaled] = player.Hp / 100f;
        f[IdxMaxHpScaled] = player.MaxHp / 100f;
        f[IdxBlockScaled] = player.Block / 100f;
        f[IdxEnergyScaled] = player.Energy / 10f;
        f[IdxMaxEnergyScaled] = player.MaxEnergy / 10f;
        f[IdxStarsScaled] = player.Stars / 10f;
        f[IdxOrbSlotsScaled] = player.OrbSlots / 10f;
        f[IdxArrowSlotsScaled] = player.ArrowSlots / 10f;
        f[IdxAvailableArrowsScaled] = player.AvailableArrows / 10f;
        f[IdxGoldScaled] = player.Gold / 1000f;
        f[IdxActIndexScaled] = summary.ActIndex / 10f;
        f[IdxAscensionScaled] = summary.AscensionLevel / 20f;
        f[IdxActFloorScaled] = summary.ActFloor / 100f;
        f[IdxTotalFloorScaled] = summary.TotalFloor / 200f;
        f[IdxRunOutcomeScaled] = (int)summary.RunOutcome / 3f;
        f[IdxTurnNumberScaled] = turnNumber / 50f;
        f[IdxRoundNumberScaled] = roundNumber / 50f;
        f[IdxSelectMinScaled] = summary.SelectMin / 10f;
        f[IdxSelectMaxScaled] = summary.SelectMax / 10f;
        f[IdxSelectedCountScaled] = summary.SelectedCount / 10f;
        f[IdxPlayerCountScaled] = summary.PlayerCount / 4f;
        f[IdxIsPlayerFlag] = 1f;
    }

    private static void AddPower(Builder b, PowerToken power, int ownerId)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenPower, primaryId: power.PowerId, ownerId: ownerId);
        f[IdxAmountScaled] = power.Amount / 100f;
        f[IdxDisplayAmountScaled] = power.DisplayAmount / 100f;
    }

    private static void AddRelic(Builder b, RelicToken relic)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenRelic, primaryId: relic.RelicId, ownerId: FeatureSequence.OwnerPlayer);
        f[IdxStackOrCountScaled] = relic.StackCount / 100f;
        f[IdxCounterScaled] = relic.Counter / 100f;
        f[IdxUsedUpOrVisited] = relic.UsedUp;
    }

    private static int AddPotion(Builder b, PotionToken potion, int slotIndex)
    {
        Span<float> f = b.Reserve(
            out int idx,
            FeatureSequence.TokenPotion,
            primaryId: potion.PotionId,
            ownerId: FeatureSequence.OwnerPlayer,
            slotId: 1 + slotIndex,
            subtypeId: (int)potion.TargetKind);
        f[IdxPlayableOrEnabled] = potion.Usable;
        f[IdxSelectedOrDiscardable] = potion.Discardable;
        return idx;
    }

    private static void AddOrb(Builder b, OrbToken orb, int slotIndex)
    {
        Span<float> f = b.Reserve(
            out _,
            FeatureSequence.TokenOrb,
            primaryId: orb.OrbId,
            ownerId: FeatureSequence.OwnerPlayer,
            slotId: 1 + slotIndex);
        f[IdxAmountScaled] = orb.PassiveValue / 100f;
        f[IdxDisplayAmountScaled] = orb.EvokeValue / 100f;
    }

    private static int AddAlly(Builder b, AllyToken ally, int allyIndex)
    {
        int owner = FeatureSequence.OwnerAllyBase + allyIndex;
        Span<float> f = b.Reserve(
            out int idx,
            FeatureSequence.TokenAlly,
            primaryId: ally.MonsterId,
            ownerId: owner,
            slotId: 1 + allyIndex);
        f[IdxHpRatio] = ally.MaxHp > 0 ? (float)ally.Hp / ally.MaxHp : 0f;
        f[IdxHpScaled] = ally.Hp / 100f;
        f[IdxMaxHpScaled] = ally.MaxHp / 100f;
        f[IdxBlockScaled] = ally.Block / 100f;
        f[IdxIsPlayerFlag] = ally.IsPlayer;
        foreach (PowerToken power in ally.Powers)
        {
            AddPower(b, power, owner);
        }
        return idx;
    }

    private static int AddEnemy(Builder b, EnemyToken enemy, int enemyIndex)
    {
        int owner = FeatureSequence.OwnerEnemyBase + enemyIndex;
        VisibleIntent intent = enemy.VisibleIntent;
        Span<float> f = b.Reserve(
            out int idx,
            FeatureSequence.TokenEnemy,
            primaryId: enemy.MonsterId,
            ownerId: owner,
            slotId: 1 + enemyIndex,
            subtypeId: 8 + (int)intent.Kind);
        f[IdxHpRatio] = enemy.MaxHp > 0 ? (float)enemy.Hp / enemy.MaxHp : 0f;
        f[IdxHpScaled] = enemy.Hp / 100f;
        f[IdxMaxHpScaled] = enemy.MaxHp / 100f;
        f[IdxBlockScaled] = enemy.Block / 100f;
        f[IdxIntentDamageScaled] = intent.Damage / 100f;
        f[IdxIntentHitsScaled] = intent.Hits / 10f;
        f[IdxIntentBlockScaled] = intent.Block / 100f;
        ushort iflags = intent.IntentFlags;
        f[IdxIntentHasAttack] = (iflags & ((1 << (int)VisibleIntentKind.Attack) | (1 << (int)VisibleIntentKind.DeathBlow))) != 0 ? 1f : 0f;
        f[IdxIntentHasDefend] = (iflags & (1 << (int)VisibleIntentKind.Defend)) != 0 ? 1f : 0f;
        f[IdxIntentHasBuff] = (iflags & ((1 << (int)VisibleIntentKind.Buff) | (1 << (int)VisibleIntentKind.Heal) | (1 << (int)VisibleIntentKind.Summon))) != 0 ? 1f : 0f;
        f[IdxIntentHasDebuff] = (iflags & ((1 << (int)VisibleIntentKind.Debuff) | (1 << (int)VisibleIntentKind.StatusCard))) != 0 ? 1f : 0f;
        foreach (PowerToken power in enemy.Powers)
        {
            AddPower(b, power, owner);
        }
        return idx;
    }

    private static int AddCard(Builder b, CardToken card, int tokenType, int slotId = 0)
    {
        Span<float> f = b.Reserve(
            out int idx,
            tokenType,
            primaryId: card.CardId,
            secondaryId: card.EnchantmentId,
            tertiaryId: card.AfflictionId,
            ownerId: FeatureSequence.OwnerPlayer,
            slotId: slotId,
            subtypeId: (int)card.TargetKind);
        f[IdxUpgradeOrCountScaled] = card.UpgradeLevel / 10f;
        f[IdxCostKindScaled] = (int)card.CostKind / 2f;
        f[IdxCostScaled] = card.Cost / 10f;
        f[IdxPlayableOrEnabled] = card.Playable;
        f[IdxPreviewDamageScaled] = card.PreviewDamage / 100f;
        f[IdxPreviewBlockScaled] = card.PreviewBlock / 100f;
        f[IdxPreviewHitsScaled] = card.PreviewHits / 10f;
        f[IdxFlagsScaled] = card.Flags / 1000f;
        return idx;
    }

    private static void AddDrawEntry(Builder b, DrawPileEntry entry)
    {
        Span<float> f = b.Reserve(
            out _,
            FeatureSequence.TokenDrawEntry,
            primaryId: entry.CardId,
            ownerId: FeatureSequence.OwnerPlayer);
        f[IdxUpgradeOrCountScaled] = entry.UpgradeLevel / 10f;
        f[IdxStackOrCountScaled] = entry.Count / 1024f;
    }

    private static void FillMapNodeFeatures(Span<float> f, MapNodeToken node, int nodeIdx, MapTopology topo)
    {
        f[IdxMapColScaled] = node.Col / 7f;
        f[IdxMapRowScaled] = node.Row / 16f;
        f[IdxUsedUpOrVisited] = node.Visited;
        f[IdxMapIsCurrent] = topo.IsCurrent[nodeIdx];
        f[IdxMapIsAdjacentStep] = topo.IsAdjacentStep[nodeIdx];
        f[IdxMapIsReachable] = topo.IsReachable[nodeIdx];
        f[IdxMapInDegreeScaled] = topo.InDegree[nodeIdx] / 8f;
        f[IdxMapOutDegreeScaled] = topo.OutDegree[nodeIdx] / 8f;
        f[IdxMapDownstreamElitesScaled] = topo.DownstreamElites[nodeIdx] / 10f;
        f[IdxMapDownstreamRestsScaled] = topo.DownstreamRests[nodeIdx] / 10f;
        f[IdxMapDownstreamShopsScaled] = topo.DownstreamShops[nodeIdx] / 10f;
    }

    private static int AddOption(
        Builder b, OptionToken option, int optionIndex, MapState map, MapTopology topo)
    {
        Span<float> f = b.Reserve(
            out int idx,
            FeatureSequence.TokenOption,
            primaryId: option.EntityId,
            secondaryId: option.EnchantmentId,
            ownerId: FeatureSequence.OwnerGlobal,
            slotId: 1 + optionIndex,
            subtypeId: (int)option.OptionKind);
        f[IdxUpgradeOrCountScaled] = option.UpgradeLevel / 10f;
        f[IdxPlayableOrEnabled] = option.Enabled;
        f[IdxPriceScaled] = option.Price / 1000f;
        f[IdxAmountScaled] = option.Amount / 100f;
        f[IdxSelectedOrDiscardable] = option.Selected;
        uint oflags = option.OptionFlags;
        f[IdxOptionRiskFlag] = (oflags & ((1u << 0) | (1u << 2) | (1u << 4) | (1u << 6))) != 0 ? 1f : 0f;
        f[IdxOptionRewardFlag] = (oflags & ((1u << 1) | (1u << 3) | (1u << 5) | (1u << 7))) != 0 ? 1f : 0f;
        f[IdxOptionKeyScaled] = ((oflags >> 8) & 0xFFu) / 255f;
        if (option.OptionKind == OptionKind.MapChoice &&
            option.Amount >= 0 &&
            option.Amount < map.Nodes.Count)
        {
            FillMapNodeFeatures(f, map.Nodes[option.Amount], option.Amount, topo);
        }
        return idx;
    }

    private static void AddMapNode(
        Builder b, MapNodeToken node, int nodeIdx, MapTopology topo, SummaryState summary)
    {
        Span<float> f = b.Reserve(
            out _,
            FeatureSequence.TokenMapNode,
            primaryId: node.Kind == MapNodeKind.Boss ? summary.BossEncounterId : 0,
            secondaryId: node.Kind == MapNodeKind.Boss ? summary.SecondBossEncounterId : 0,
            ownerId: FeatureSequence.OwnerGlobal,
            slotId: 1 + nodeIdx,
            subtypeId: 20 + (int)node.Kind);
        FillMapNodeFeatures(f, node, nodeIdx, topo);
    }
}
