using System;
using System.Collections.Generic;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

/// <summary>
/// Deterministic entity-token feature extractor — 1:1 parity with python/sts2_rl/features.py.
/// </summary>
public sealed class FeatureSequence
{
    public const int FeatureDim = 96;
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
    private const int IdxHpSymlog = 58;
    private const int IdxBlockSymlog = 59;
    private const int IdxAmountSymlog = 60;
    private const int IdxGoldSymlog = 61;
    private const int IdxDamageSymlog = 62;
    private const int IdxSmallIntIsZero = 63;
    private const int IdxSmallIntIsOne = 64;
    private const int IdxSmallIntIsTwo = 65;
    private const int IdxSmallIntIsNeg = 66;
    private const int IdxCalcIncomingDamageSymlog = 67;
    private const int IdxCalcNetHpLossSymlog = 68;
    private const int IdxCalcIsLethalIncoming = 69;
    private const int IdxCalcPlayableDamageSymlog = 70;
    private const int IdxCalcPlayableBlockSymlog = 71;
    private const int IdxCalcKillableFlag = 72;
    private const int IdxCalcClearableFlag = 73;
    private const int IdxShopGoldSurplusSymlog = 74;
    private const int IdxShopPriceToGoldRatio = 75;
    private const int IdxMapMaxPathElitesScaled = 76;
    private const int IdxMapMinPathElitesScaled = 77;
    private const int IdxMapDistRestScaled = 78;
    private const int IdxMapRestBeforeElite = 79;
    private const int IdxShopRemovalCountScaled = 80;
    private const int IdxShopRemovalPriceSymlog = 81;
    private const int IdxActCombatsDoneScaled = 82;
    private const int IdxActElitesDoneScaled = 83;
    private const int IdxParentScreenScaled = 84;
    private const int IdxRelicTriggerArmed = 85;
    private const int IdxEnemyPassiveDamageSymlog = 86;
    private const int IdxEnemyPassiveLethal = 87;
    private const int IdxOptionCostDeltaScaled = 88;
    private const int IdxOptionDamageDeltaSymlog = 89;
    private const int IdxOptionBlockDeltaSymlog = 90;
    private const int IdxTargetPreviewDamageSymlog = 91;
    private const int IdxTargetPreviewLethal = 92;
    private const int IdxHistoryRoomStepsScaled = 93;
    private const int IdxHistoryLastActionScaled = 94;
    private const int IdxHistoryDeclinedRewardsScaled = 95;

    private const float SymlogClip = 8f;

    private static float SymlogNorm(float x)
    {
        if (x == 0f) return 0f;
        double v = Math.CopySign(Math.Log(1.0 + Math.Abs((double)x)), x);
        if (v > SymlogClip) v = SymlogClip;
        else if (v < -SymlogClip) v = -SymlogClip;
        return (float)(v / SymlogClip);
    }

    private readonly struct CombatCalc
    {
        public readonly int IncomingTotal;
        public readonly int NetHpLoss;
        public readonly float IsLethalIncoming;
        public readonly int PlayableDamage;
        public readonly int PlayableBlock;
        public readonly float AnyKillable;
        public readonly float Clearable;

        public CombatCalc(
            int incomingTotal, int netHpLoss, float isLethalIncoming,
            int playableDamage, int playableBlock, float anyKillable, float clearable)
        {
            IncomingTotal = incomingTotal;
            NetHpLoss = netHpLoss;
            IsLethalIncoming = isLethalIncoming;
            PlayableDamage = playableDamage;
            PlayableBlock = playableBlock;
            AnyKillable = anyKillable;
            Clearable = clearable;
        }
    }

    private static int GreedyPlayableSum(List<(int Val, int Cost, int Slot)> items, int energy)
    {
        int total = 0;
        var paid = new List<(int Val, int Cost, int Slot)>(items.Count);
        for (int i = 0; i < items.Count; i++)
        {
            var it = items[i];
            if (it.Val <= 0) continue;
            if (it.Cost <= 0) total += it.Val;
            else if (it.Cost <= energy) paid.Add(it);
        }
        paid.Sort((a, b) =>
        {
            int c = b.Val.CompareTo(a.Val);
            if (c != 0) return c;
            c = a.Cost.CompareTo(b.Cost);
            return c != 0 ? c : a.Slot.CompareTo(b.Slot);
        });
        int rem = energy;
        for (int i = 0; i < paid.Count; i++)
        {
            if (paid[i].Cost <= rem)
            {
                total += paid[i].Val;
                rem -= paid[i].Cost;
            }
        }
        return total;
    }

    private static CombatCalc ComputeCombatCalc(PlayerState player, CombatView combat)
    {
        int incoming = 0;
        int enemyLim = Math.Min(combat.Enemies.Count, ObservationLimits.MaxEnemies);
        for (int i = 0; i < enemyLim; i++)
        {
            EnemyToken e = combat.Enemies[i];
            if (e.Hp <= 0) continue;
            if (e.VisibleIntent.Damage > 0)
            {
                int hits = e.VisibleIntent.Hits > 0 ? e.VisibleIntent.Hits : 1;
                incoming += e.VisibleIntent.Damage * hits;
            }
        }

        int pBlock = player.Block > 0 ? player.Block : 0;
        int netLoss = incoming > pBlock ? incoming - pBlock : 0;
        float isLethal = (player.Hp > 0 && netLoss >= player.Hp) ? 1f : 0f;

        int energy = player.Energy > 0 ? player.Energy : 0;
        var dmgItems = new List<(int Val, int Cost, int Slot)>(ActionSpace.HandSlots);
        var blkItems = new List<(int Val, int Cost, int Slot)>(ActionSpace.HandSlots);
        int handLim = Math.Min(combat.Hand.Count, ActionSpace.HandSlots);
        for (int slot = 0; slot < handLim; slot++)
        {
            CardToken card = combat.Hand[slot];
            if (card.Playable != 1) continue;
            int effCost;
            if (card.CostKind == CardCostKind.Normal) effCost = card.Cost > 0 ? card.Cost : 0;
            else if (card.CostKind == CardCostKind.X) effCost = energy;
            else continue;
            if (card.PreviewDamage > 0)
            {
                int hits = card.PreviewHits > 0 ? card.PreviewHits : 1;
                dmgItems.Add((card.PreviewDamage * hits, effCost, slot));
            }
            if (card.PreviewBlock > 0)
            {
                blkItems.Add((card.PreviewBlock, effCost, slot));
            }
        }

        int playableDmg = GreedyPlayableSum(dmgItems, energy);
        int playableBlk = GreedyPlayableSum(blkItems, energy);

        float anyKillable = 0f;
        int totalEffHp = 0;
        for (int i = 0; i < enemyLim; i++)
        {
            EnemyToken e = combat.Enemies[i];
            if (e.Hp <= 0) continue;
            int effHp = e.Hp + (e.Block > 0 ? e.Block : 0);
            totalEffHp += effHp;
            if (effHp <= playableDmg) anyKillable = 1f;
        }
        float clearable = (totalEffHp > 0 && totalEffHp <= playableDmg) ? 1f : 0f;
        return new CombatCalc(incoming, netLoss, isLethal, playableDmg, playableBlk, anyKillable, clearable);
    }

    private static void FillSmallIntBuckets(Span<float> f, int val)
    {
        if (val == 0) f[IdxSmallIntIsZero] = 1f;
        else if (val == 1) f[IdxSmallIntIsOne] = 1f;
        else if (val == 2) f[IdxSmallIntIsTwo] = 1f;
        else if (val < 0) f[IdxSmallIntIsNeg] = 1f;
    }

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
        public readonly int[] HandIdx = new int[ActionSpace.HandSlots];
        public readonly int[] PotionIdx = new int[ActionSpace.PotionSlots];
        public readonly int[] EnemyIdx = new int[ObservationLimits.MaxEnemies];
        public readonly int[] AllyIdx = new int[ObservationLimits.MaxAllies];
        public readonly int[] OptionIdx = new int[ActionSpace.SelectOptionSlots];
        public int Count;
        private int _lastCount;

        public void Reset()
        {
            if (_lastCount > 0)
            {
                Array.Clear(FlatRows, 0, _lastCount * FeatureSequence.FeatureDim);
            }
            Count = 0;
            Array.Fill(HandIdx, -1);
            Array.Fill(PotionIdx, -1);
            Array.Fill(EnemyIdx, -1);
            Array.Fill(AllyIdx, -1);
            Array.Fill(OptionIdx, -1);
        }

        public void CommitCount()
        {
            _lastCount = Count;
        }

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

    [ThreadStatic]
    private static Builder? _cachedBuilder;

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
        public int[] MaxPathElites = Array.Empty<int>();
        public int[] MinPathElites = Array.Empty<int>();
        public int[] DistRest = Array.Empty<int>();
        public float[] RestBeforeElite = Array.Empty<float>();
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
            MaxPathElites = new int[n],
            MinPathElites = new int[n],
            DistRest = new int[n],
            RestBeforeElite = new float[n],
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

        // 16-step synchronous DAG DP for single-path elite bounds and nearest Rest/Elite hop distances.
        var isElite = new int[n];
        var isRest = new int[n];
        var maxE = new int[n];
        var minE = new int[n];
        var distR = new int[n];
        var distE = new int[n];
        for (int u = 0; u < n; u++)
        {
            isElite[u] = map.Nodes[u].Kind == MapNodeKind.Elite ? 1 : 0;
            isRest[u] = map.Nodes[u].Kind == MapNodeKind.RestSite ? 1 : 0;
            maxE[u] = isElite[u];
            minE[u] = isElite[u];
            distR[u] = isRest[u] != 0 ? 0 : 16;
            distE[u] = isElite[u] != 0 ? 0 : 16;
        }
        var nMaxE = new int[n];
        var nMinE = new int[n];
        var nDistR = new int[n];
        var nDistE = new int[n];
        for (int step = 0; step < 16; step++)
        {
            Array.Copy(maxE, nMaxE, n);
            Array.Copy(minE, nMinE, n);
            Array.Copy(distR, nDistR, n);
            Array.Copy(distE, nDistE, n);
            for (int u = 0; u < n; u++)
            {
                List<int> nbrs = adj[u];
                if (nbrs.Count == 0) continue;
                int bestMax = int.MinValue;
                int bestMin = int.MaxValue;
                int bestDr = 16;
                int bestDe = 16;
                for (int k = 0; k < nbrs.Count; k++)
                {
                    int v = nbrs[k];
                    if (maxE[v] > bestMax) bestMax = maxE[v];
                    if (minE[v] < bestMin) bestMin = minE[v];
                    if (distR[v] < bestDr) bestDr = distR[v];
                    if (distE[v] < bestDe) bestDe = distE[v];
                }
                nMaxE[u] = isElite[u] + bestMax;
                nMinE[u] = isElite[u] + bestMin;
                nDistR[u] = isRest[u] != 0 ? 0 : Math.Min(16, 1 + bestDr);
                nDistE[u] = isElite[u] != 0 ? 0 : Math.Min(16, 1 + bestDe);
            }
            (maxE, nMaxE) = (nMaxE, maxE);
            (minE, nMinE) = (nMinE, minE);
            (distR, nDistR) = (nDistR, distR);
            (distE, nDistE) = (nDistE, distE);
        }
        for (int u = 0; u < n; u++)
        {
            topo.MaxPathElites[u] = maxE[u];
            topo.MinPathElites[u] = minE[u];
            topo.DistRest[u] = distR[u];
            topo.RestBeforeElite[u] = (distR[u] < 16 && distR[u] < distE[u]) ? 1f : 0f;
        }

        _cachedMapKey = fp;
        _cachedMapNodes = n;
        _cachedMapEdges = eCount;
        _cachedMapCurrent = map.CurrentNode;
        _cachedMapTopology = topo;
        return topo;
    }

    private static Builder PopulateBuilder(ObservationSnapshot obs)
    {
        ObservationSnapshot c = ObservationCanonicalizer.Normalize(obs);
        Builder b = _cachedBuilder ??= new Builder();
        b.Reset();
        MapTopology topo = ComputeMapTopology(c.Map);
        CombatCalc calc = ComputeCombatCalc(c.Player, c.Combat);

        int[] handIdx = b.HandIdx;
        int[] potionIdx = b.PotionIdx;
        int[] enemyIdx = b.EnemyIdx;
        int[] allyIdx = b.AllyIdx;
        int[] optionIdx = b.OptionIdx;

        Span<int> handTpDmg = stackalloc int[ActionSpace.HandSlots];
        Span<float> handTpLethal = stackalloc float[ActionSpace.HandSlots];
        Span<int> enemyTpDmg = stackalloc int[ObservationLimits.MaxEnemies];
        Span<float> enemyTpLethal = stackalloc float[ObservationLimits.MaxEnemies];
        for (int i = 0; i < c.Combat.TargetPreviews.Count; i++)
        {
            HandTargetPreview tp = c.Combat.TargetPreviews[i];
            if (tp.HandSlot < ActionSpace.HandSlots)
            {
                if (tp.Damage > handTpDmg[tp.HandSlot]) handTpDmg[tp.HandSlot] = tp.Damage;
                if (tp.Lethal != 0) handTpLethal[tp.HandSlot] = 1f;
            }
            if (tp.EnemySlot < ObservationLimits.MaxEnemies)
            {
                if (tp.Damage > enemyTpDmg[tp.EnemySlot]) enemyTpDmg[tp.EnemySlot] = tp.Damage;
                if (tp.Lethal != 0) enemyTpLethal[tp.EnemySlot] = 1f;
            }
        }

        AddPlayer(b, c.Summary, c.Player, c.Combat.TurnNumber, c.Combat.RoundNumber, calc, (int)c.Choices.ParentScreenKind);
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
            enemyIdx[i] = AddEnemy(b, c.Combat.Enemies[i], i, calc.PlayableDamage, enemyTpDmg[i], enemyTpLethal[i]);
        }

        int handCount = Math.Min(c.Combat.Hand.Count, ActionSpace.HandSlots);
        for (int i = 0; i < handCount; i++)
        {
            handIdx[i] = AddCard(b, c.Combat.Hand[i], FeatureSequence.TokenHandCard, slotId: 1 + i, handTpDmg[i], handTpLethal[i]);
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
            optionIdx[i] = AddOption(b, c.Choices.Options[i], i, c.Map, topo, c.Player.Gold);
        }
        for (int i = 0; i < c.Map.Nodes.Count; i++)
        {
            AddMapNode(b, c.Map.Nodes[i], i, topo, c.Summary);
        }

        b.CommitCount();
        return b;
    }

    /// <summary>
    /// Zero-allocation (zero-LOH) feature extraction backed by thread-local scratch buffers.
    /// Returned arrays are valid until the next Extract/ExtractReusable call on the same thread.
    /// </summary>
    public static FeatureSequence ExtractReusable(ObservationSnapshot obs)
    {
        Builder b = PopulateBuilder(obs);
        return new FeatureSequence
        {
            TokenCount = b.Count,
            TokenFeatures = b.FlatRows,
            TokenTypes = b.Types,
            PrimaryIds = b.Primaries,
            SecondaryIds = b.Secondaries,
            TertiaryIds = b.Tertiaries,
            OwnerIds = b.Owners,
            SlotIds = b.Slots,
            SubtypeIds = b.Subtypes,
            HandTokenIndices = b.HandIdx,
            PotionTokenIndices = b.PotionIdx,
            EnemyTokenIndices = b.EnemyIdx,
            AllyTokenIndices = b.AllyIdx,
            OptionTokenIndices = b.OptionIdx,
        };
    }

    public static FeatureSequence Extract(ObservationSnapshot obs)
    {
        Builder b = PopulateBuilder(obs);
        int count = b.Count;
        float[] flat = new float[count * FeatureSequence.FeatureDim];
        Buffer.BlockCopy(b.FlatRows, 0, flat, 0, flat.Length * sizeof(float));

        static int[] SliceInt(int[] src, int n)
        {
            int[] dst = new int[n];
            Buffer.BlockCopy(src, 0, dst, 0, n * sizeof(int));
            return dst;
        }

        static int[] CloneInt(int[] src)
        {
            int[] dst = new int[src.Length];
            Buffer.BlockCopy(src, 0, dst, 0, src.Length * sizeof(int));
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
            HandTokenIndices = CloneInt(b.HandIdx),
            PotionTokenIndices = CloneInt(b.PotionIdx),
            EnemyTokenIndices = CloneInt(b.EnemyIdx),
            AllyTokenIndices = CloneInt(b.AllyIdx),
            OptionTokenIndices = CloneInt(b.OptionIdx),
        };
    }

    private static void AddPlayer(
        Builder b, SummaryState summary, PlayerState player, int turnNumber, int roundNumber, CombatCalc calc, int parentScreenKind)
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
        f[IdxHpSymlog] = SymlogNorm(player.Hp);
        f[IdxBlockSymlog] = SymlogNorm(player.Block);
        f[IdxGoldSymlog] = SymlogNorm(player.Gold);
        f[IdxCalcIncomingDamageSymlog] = SymlogNorm(calc.IncomingTotal);
        f[IdxCalcNetHpLossSymlog] = SymlogNorm(calc.NetHpLoss);
        f[IdxCalcIsLethalIncoming] = calc.IsLethalIncoming;
        f[IdxCalcPlayableDamageSymlog] = SymlogNorm(calc.PlayableDamage);
        f[IdxCalcPlayableBlockSymlog] = SymlogNorm(calc.PlayableBlock);
        f[IdxCalcKillableFlag] = calc.AnyKillable;
        f[IdxCalcClearableFlag] = calc.Clearable;
        f[IdxShopRemovalCountScaled] = summary.ShopRemovalCount / 10f;
        f[IdxShopRemovalPriceSymlog] = SymlogNorm(summary.ShopRemovalPrice);
        f[IdxActCombatsDoneScaled] = summary.ActCombatsDone / 10f;
        f[IdxActElitesDoneScaled] = summary.ActElitesDone / 6f;
        f[IdxParentScreenScaled] = parentScreenKind / 7f;
        f[IdxHistoryRoomStepsScaled] = summary.HistoryRoomSteps / 20f;
        f[IdxHistoryLastActionScaled] = summary.HistoryLastAction / 539f;
        f[IdxHistoryDeclinedRewardsScaled] = summary.HistoryDeclinedRewards / 4f;
    }

    private static void AddPower(Builder b, PowerToken power, int ownerId)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenPower, primaryId: power.PowerId, ownerId: ownerId);
        f[IdxAmountScaled] = power.Amount / 100f;
        f[IdxDisplayAmountScaled] = power.DisplayAmount / 100f;
        f[IdxAmountSymlog] = SymlogNorm(power.Amount);
        FillSmallIntBuckets(f, power.Amount);
    }

    private static void AddRelic(Builder b, RelicToken relic)
    {
        Span<float> f = b.Reserve(out _, FeatureSequence.TokenRelic, primaryId: relic.RelicId, ownerId: FeatureSequence.OwnerPlayer);
        f[IdxStackOrCountScaled] = relic.StackCount / 100f;
        f[IdxCounterScaled] = relic.Counter / 100f;
        f[IdxUsedUpOrVisited] = relic.UsedUp;
        f[IdxAmountSymlog] = SymlogNorm(relic.Counter);
        f[IdxRelicTriggerArmed] = relic.TriggerArmed;
        FillSmallIntBuckets(f, relic.Counter);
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
        f[IdxAmountSymlog] = SymlogNorm(orb.PassiveValue);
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
        f[IdxHpSymlog] = SymlogNorm(ally.Hp);
        f[IdxBlockSymlog] = SymlogNorm(ally.Block);
        foreach (PowerToken power in ally.Powers)
        {
            AddPower(b, power, owner);
        }
        return idx;
    }

    private static int AddEnemy(
        Builder b, EnemyToken enemy, int enemyIndex, int playableDamage, int tpMaxDmg, float tpLethal)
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
        f[IdxHpSymlog] = SymlogNorm(enemy.Hp);
        f[IdxBlockSymlog] = SymlogNorm(enemy.Block);
        f[IdxEnemyPassiveDamageSymlog] = SymlogNorm(enemy.PassiveTurnDamage);
        f[IdxEnemyPassiveLethal] = enemy.PassiveLethal;
        f[IdxTargetPreviewDamageSymlog] = SymlogNorm(tpMaxDmg);
        f[IdxTargetPreviewLethal] = tpLethal;
        f[IdxIntentDamageScaled] = intent.Damage / 100f;
        f[IdxIntentHitsScaled] = intent.Hits / 10f;
        f[IdxIntentBlockScaled] = intent.Block / 100f;
        if (intent.Damage > 0)
        {
            int hits = intent.Hits > 0 ? intent.Hits : 1;
            f[IdxDamageSymlog] = SymlogNorm(intent.Damage * hits);
        }
        if (enemy.Hp > 0)
        {
            int effHp = enemy.Hp + (enemy.Block > 0 ? enemy.Block : 0);
            if (effHp <= playableDamage) f[IdxCalcKillableFlag] = 1f;
        }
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

    private static int AddCard(
        Builder b, CardToken card, int tokenType, int slotId = 0, int tpMaxDmg = 0, float tpLethal = 0f)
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
        if (card.PreviewDamage > 0)
        {
            int hits = card.PreviewHits > 0 ? card.PreviewHits : 1;
            f[IdxDamageSymlog] = SymlogNorm(card.PreviewDamage * hits);
        }
        if (card.PreviewBlock > 0)
        {
            f[IdxBlockSymlog] = SymlogNorm(card.PreviewBlock);
        }
        if (tpMaxDmg > 0)
        {
            f[IdxTargetPreviewDamageSymlog] = SymlogNorm(tpMaxDmg);
        }
        f[IdxTargetPreviewLethal] = tpLethal;
        FillSmallIntBuckets(f, card.Cost);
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
        f[IdxMapMaxPathElitesScaled] = Math.Min(topo.MaxPathElites[nodeIdx], 6) / 6f;
        f[IdxMapMinPathElitesScaled] = Math.Min(topo.MinPathElites[nodeIdx], 6) / 6f;
        f[IdxMapDistRestScaled] = topo.DistRest[nodeIdx] / 16f;
        f[IdxMapRestBeforeElite] = topo.RestBeforeElite[nodeIdx];
    }

    private static int AddOption(
        Builder b, OptionToken option, int optionIndex, MapState map, MapTopology topo, int playerGold)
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
        f[IdxAmountSymlog] = SymlogNorm(option.Amount);
        if (option.Price > 0)
        {
            f[IdxGoldSymlog] = SymlogNorm(option.Price);
            int surplus = playerGold > option.Price ? playerGold - option.Price : 0;
            f[IdxShopGoldSurplusSymlog] = SymlogNorm(surplus);
            int denom = playerGold > 1 ? playerGold : 1;
            float ratio = (float)option.Price / denom;
            f[IdxShopPriceToGoldRatio] = (ratio > 2f ? 2f : ratio) / 2f;
        }
        uint oflags = option.OptionFlags;
        f[IdxOptionRiskFlag] = (oflags & ((1u << 0) | (1u << 2) | (1u << 4) | (1u << 6))) != 0 ? 1f : 0f;
        f[IdxOptionRewardFlag] = (oflags & ((1u << 1) | (1u << 3) | (1u << 5) | (1u << 7))) != 0 ? 1f : 0f;
        f[IdxOptionKeyScaled] = ((oflags >> 8) & 0xFFu) / 255f;
        f[IdxOptionCostDeltaScaled] = option.PreviewCostDelta / 5f;
        f[IdxOptionDamageDeltaSymlog] = SymlogNorm(option.PreviewDamageDelta);
        f[IdxOptionBlockDeltaSymlog] = SymlogNorm(option.PreviewBlockDelta);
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
