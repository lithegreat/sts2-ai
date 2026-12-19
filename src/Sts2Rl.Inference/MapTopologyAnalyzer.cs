using System;
using System.Collections.Generic;
using Sts2Rl.Contracts.Observation;

namespace Sts2Rl.Inference;

internal readonly record struct CombatCalc(
    int IncomingTotal, int NetHpLoss, float IsLethalIncoming,
    int PlayableDamage, int PlayableBlock, float AnyKillable, float Clearable);

internal sealed class MapTopology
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

internal static class MapTopologyAnalyzer
{
    [ThreadStatic] private static ulong _cachedKey;
    [ThreadStatic] private static int _cachedNodes;
    [ThreadStatic] private static int _cachedEdges;
    [ThreadStatic] private static ushort _cachedCurrent;
    [ThreadStatic] private static MapTopology? _cachedTopo;

    public static CombatCalc ComputeCombatCalc(PlayerState player, CombatView combat)
    {
        int incoming = 0;
        int enemyLim = Math.Min(combat.Enemies.Count, ObservationLimits.MaxEnemies);
        for (int i = 0; i < enemyLim; i++)
        {
            EnemyToken e = combat.Enemies[i];
            if (e.Hp > 0 && e.VisibleIntent.Damage > 0)
                incoming += e.VisibleIntent.Damage * (e.VisibleIntent.Hits > 0 ? e.VisibleIntent.Hits : 1);
        }

        int pBlock = Math.Max(player.Block, 0);
        int netLoss = Math.Max(incoming - pBlock, 0);
        float isLethal = (player.Hp > 0 && netLoss >= player.Hp) ? 1f : 0f;

        int energy = Math.Max(player.Energy, 0);
        var dmgItems = new List<(int Val, int Cost, int Slot)>(ActionSpace.HandSlots);
        var blkItems = new List<(int Val, int Cost, int Slot)>(ActionSpace.HandSlots);
        int handLim = Math.Min(combat.Hand.Count, ActionSpace.HandSlots);
        for (int slot = 0; slot < handLim; slot++)
        {
            CardToken card = combat.Hand[slot];
            if (card.Playable != 1) continue;
            int effCost = card.CostKind == CardCostKind.Normal ? Math.Max((int)card.Cost, 0)
                : card.CostKind == CardCostKind.X ? energy : -1;
            if (effCost < 0) continue;
            if (card.PreviewDamage > 0) dmgItems.Add((card.PreviewDamage * (card.PreviewHits > 0 ? card.PreviewHits : 1), effCost, slot));
            if (card.PreviewBlock > 0) blkItems.Add((card.PreviewBlock, effCost, slot));
        }

        int playableDmg = GreedyPlayableSum(dmgItems, energy);
        int playableBlk = GreedyPlayableSum(blkItems, energy);

        float anyKillable = 0f;
        int totalEffHp = 0;
        for (int i = 0; i < enemyLim; i++)
        {
            EnemyToken e = combat.Enemies[i];
            if (e.Hp <= 0) continue;
            int effHp = e.Hp + Math.Max(e.Block, 0);
            totalEffHp += effHp;
            if (effHp <= playableDmg) anyKillable = 1f;
        }
        return new CombatCalc(incoming, netLoss, isLethal, playableDmg, playableBlk, anyKillable, (totalEffHp > 0 && totalEffHp <= playableDmg) ? 1f : 0f);
    }

    private static int GreedyPlayableSum(List<(int Val, int Cost, int Slot)> items, int energy)
    {
        int total = 0;
        var paid = new List<(int Val, int Cost, int Slot)>(items.Count);
        foreach (var it in items)
        {
            if (it.Val <= 0) continue;
            if (it.Cost <= 0) total += it.Val;
            else if (it.Cost <= energy) paid.Add(it);
        }
        paid.Sort((a, b) => (-a.Val, a.Cost, a.Slot).CompareTo((-b.Val, b.Cost, b.Slot)));
        int rem = energy;
        foreach (var it in paid)
        {
            if (it.Cost <= rem) { total += it.Val; rem -= it.Cost; }
        }
        return total;
    }

    private static ulong Fingerprint(MapState map)
    {
        ulong h = 14695981039346656037UL;
        const ulong prime = 1099511628211UL;
        h = (h ^ map.CurrentNode) * prime;
        h = (h ^ (uint)map.Nodes.Count) * prime;
        h = (h ^ (uint)map.Edges.Count) * prime;
        foreach (MapNodeToken n in map.Nodes)
            h = (h ^ ((uint)n.Col | ((uint)n.Row << 8) | ((uint)n.Kind << 16) | ((uint)n.Visited << 24))) * prime;
        foreach (MapEdge e in map.Edges)
            h = (h ^ ((uint)e.FromLocal | ((uint)e.ToLocal << 16))) * prime;
        return h;
    }

    public static MapTopology ComputeMapTopology(MapState map)
    {
        int n = map.Nodes.Count, eCount = map.Edges.Count;
        ulong fp = Fingerprint(map);
        if (_cachedTopo != null && _cachedKey == fp && _cachedNodes == n && _cachedEdges == eCount && _cachedCurrent == map.CurrentNode)
            return _cachedTopo;

        var topo = new MapTopology
        {
            IsCurrent = new float[n], IsAdjacentStep = new float[n], IsReachable = new float[n],
            InDegree = new int[n], OutDegree = new int[n],
            DownstreamElites = new int[n], DownstreamRests = new int[n], DownstreamShops = new int[n],
            MaxPathElites = new int[n], MinPathElites = new int[n], DistRest = new int[n], RestBeforeElite = new float[n],
        };
        if (n == 0) return Cache(fp, n, eCount, map.CurrentNode, topo);

        var adj = new List<int>[n];
        for (int i = 0; i < n; i++) adj[i] = new List<int>();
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
            foreach (int nxt in adj[cur]) topo.IsAdjacentStep[nxt] = 1f;
            visited[cur] = true;
            q.Enqueue(cur);
        }
        else
        {
            int minRow = int.MaxValue;
            for (int i = 0; i < n; i++) if (map.Nodes[i].Row < minRow) minRow = map.Nodes[i].Row;
            for (int i = 0; i < n; i++)
                if (map.Nodes[i].Row == minRow) { topo.IsAdjacentStep[i] = 1f; visited[i] = true; q.Enqueue(i); }
        }

        while (q.Count > 0)
        {
            int u = q.Dequeue();
            topo.IsReachable[u] = 1f;
            foreach (int v in adj[u]) if (!visited[v]) { visited[v] = true; q.Enqueue(v); }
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
                switch (map.Nodes[u].Kind)
                {
                    case MapNodeKind.Elite: elites++; break;
                    case MapNodeKind.RestSite: rests++; break;
                    case MapNodeKind.Shop: shops++; break;
                }
                foreach (int v in adj[u]) if (!seen[v]) { seen[v] = true; q.Enqueue(v); }
            }
            topo.DownstreamElites[start] = elites;
            topo.DownstreamRests[start] = rests;
            topo.DownstreamShops[start] = shops;
        }

        // 16-step synchronous DAG DP for single-path elite bounds and nearest Rest/Elite hop distances.
        int[] isElite = new int[n], isRest = new int[n], maxE = new int[n], minE = new int[n], distR = new int[n], distE = new int[n];
        for (int u = 0; u < n; u++)
        {
            isElite[u] = map.Nodes[u].Kind == MapNodeKind.Elite ? 1 : 0;
            isRest[u] = map.Nodes[u].Kind == MapNodeKind.RestSite ? 1 : 0;
            maxE[u] = minE[u] = isElite[u];
            distR[u] = isRest[u] != 0 ? 0 : 16;
            distE[u] = isElite[u] != 0 ? 0 : 16;
        }
        int[] nMaxE = new int[n], nMinE = new int[n], nDistR = new int[n], nDistE = new int[n];
        for (int step = 0; step < 16; step++)
        {
            Array.Copy(maxE, nMaxE, n); Array.Copy(minE, nMinE, n);
            Array.Copy(distR, nDistR, n); Array.Copy(distE, nDistE, n);
            for (int u = 0; u < n; u++)
            {
                if (adj[u].Count == 0) continue;
                int bestMax = int.MinValue, bestMin = int.MaxValue, bestDr = 16, bestDe = 16;
                foreach (int v in adj[u])
                {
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
            (maxE, nMaxE) = (nMaxE, maxE); (minE, nMinE) = (nMinE, minE);
            (distR, nDistR) = (nDistR, distR); (distE, nDistE) = (nDistE, distE);
        }
        for (int u = 0; u < n; u++)
        {
            topo.MaxPathElites[u] = maxE[u];
            topo.MinPathElites[u] = minE[u];
            topo.DistRest[u] = distR[u];
            topo.RestBeforeElite[u] = (distR[u] < 16 && distR[u] < distE[u]) ? 1f : 0f;
        }
        return Cache(fp, n, eCount, map.CurrentNode, topo);
    }

    private static MapTopology Cache(ulong fp, int n, int e, ushort cur, MapTopology topo)
    {
        _cachedKey = fp; _cachedNodes = n; _cachedEdges = e; _cachedCurrent = cur; _cachedTopo = topo;
        return topo;
    }
}
