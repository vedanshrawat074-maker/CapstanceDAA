"""
Mini-Courier Planner  (DAA Capstone)
------------------------------------
Pipeline:
  1. Merge Sort          -> prioritise parcels (earliest deadline first, then highest value)
  2. 0/1 Knapsack (DP)   -> choose best parcels that fit in the van for ONE trip
  3. Dijkstra            -> shortest road distance between every pair of needed stops
  4. Nearest Neighbour   -> approximate TSP route that visits all chosen delivery stops
  5. Benchmark           -> time each step for small -> large inputs and plot a chart

Run:  python courier_planner.py
"""

import heapq
import json
import random
import time
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")  # no display needed, we just save the PNG
import matplotlib.pyplot as plt

INF = float("inf")


# ----------------------------------------------------------------------
# DATA DESIGN
# ----------------------------------------------------------------------
@dataclass
class Parcel:
    pid: int          # parcel id
    weight: int       # kg  (knapsack weight)
    value: int        # priority / importance score (knapsack value)
    deadline: int     # hours left to deliver (smaller = more urgent)
    dest: int         # node number of customer in the graph (0 = depot)


# ----------------------------------------------------------------------
# PHASE 2a : MERGE SORT   O(n log n) time, O(n) space, stable
# ----------------------------------------------------------------------
def sort_key(p):
    # earliest deadline first; if tie, higher value first
    return (p.deadline, -p.value)


def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return merge(left, right)


def merge(left, right):
    result, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if sort_key(left[i]) <= sort_key(right[j]):
            result.append(left[i]); i += 1
        else:
            result.append(right[j]); j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


# ----------------------------------------------------------------------
# PHASE 2b : 0/1 KNAPSACK (Dynamic Programming)   O(n*W) time and space
# ----------------------------------------------------------------------
def knapsack(parcels, capacity):
    n = len(parcels)
    # dp[i][w] = best total value using first i parcels with weight limit w
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        p = parcels[i - 1]
        for w in range(capacity + 1):
            dp[i][w] = dp[i - 1][w]                       # skip parcel i
            if p.weight <= w:                             # or take it
                dp[i][w] = max(dp[i][w], dp[i - 1][w - p.weight] + p.value)

    # backtrack to find WHICH parcels were chosen
    chosen, w = [], capacity
    for i in range(n, 0, -1):
        if dp[i][w] != dp[i - 1][w]:   # value changed -> parcel i was taken
            chosen.append(parcels[i - 1])
            w -= parcels[i - 1].weight
    chosen.reverse()
    return dp[n][capacity], chosen, dp


# ----------------------------------------------------------------------
# PHASE 3a : GRAPH + DIJKSTRA   O((V+E) log V) with a min-heap
# ----------------------------------------------------------------------
def build_graph(edges, n_nodes):
    """Adjacency list for an undirected weighted graph. Node 0 = depot."""
    g = {i: [] for i in range(n_nodes)}
    for u, v, w in edges:
        g[u].append((v, w))
        g[v].append((u, w))
    return g


def dijkstra(graph, source):
    dist = {node: INF for node in graph}
    prev = {node: None for node in graph}
    dist[source] = 0
    heap = [(0, source)]
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue                       # stale entry, skip
        for v, w in graph[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))
    return dist, prev


def get_path(prev, target):
    path = []
    while target is not None:
        path.append(target)
        target = prev[target]
    return path[::-1]


# ----------------------------------------------------------------------
# PHASE 3b : NEAREST-NEIGHBOUR TSP APPROXIMATION   O(k^2) on k stops
# ----------------------------------------------------------------------
def nearest_neighbor_route(graph, depot, stops):
    """
    Greedy: from current stop always go to the closest unvisited stop,
    using Dijkstra distances. Finally return to depot.
    Not optimal, but fast and simple (TSP is NP-hard).
    """
    dist_cache = {}
    for s in set(stops) | {depot}:
        dist_cache[s] = dijkstra(graph, s)[0]

    route, total = [depot], 0
    current, unvisited = depot, set(stops) - {depot}
    while unvisited:
        nxt = min(unvisited, key=lambda s: dist_cache[current][s])
        total += dist_cache[current][nxt]
        route.append(nxt)
        unvisited.remove(nxt)
        current = nxt
    total += dist_cache[current][depot]      # return to depot
    route.append(depot)
    return route, total


# ----------------------------------------------------------------------
# DATASET GENERATION
# ----------------------------------------------------------------------
def make_dataset(n_parcels, n_nodes, seed=1):
    rnd = random.Random(seed)
    # connected graph: first a chain so everything is reachable, then extra roads
    edges = [(i, i + 1, rnd.randint(2, 15)) for i in range(n_nodes - 1)]
    for _ in range(n_nodes * 2):
        u, v = rnd.sample(range(n_nodes), 2)
        edges.append((u, v, rnd.randint(2, 20)))
    parcels = [
        Parcel(i + 1, rnd.randint(1, 15), rnd.randint(5, 100),
               rnd.randint(1, 48), rnd.randint(1, n_nodes - 1))
        for i in range(n_parcels)
    ]
    return parcels, edges


# ----------------------------------------------------------------------
# FULL PIPELINE
# ----------------------------------------------------------------------
def run_pipeline(parcels, edges, n_nodes, capacity, verbose=True):
    times = {}

    t = time.perf_counter()
    sorted_parcels = merge_sort(parcels)
    times["Merge Sort"] = time.perf_counter() - t

    t = time.perf_counter()
    best_value, chosen, dp = knapsack(sorted_parcels, capacity)
    times["Knapsack DP"] = time.perf_counter() - t

    graph = build_graph(edges, n_nodes)
    stops = sorted({p.dest for p in chosen})

    t = time.perf_counter()
    dist_from_depot, prev = dijkstra(graph, 0)
    times["Dijkstra"] = time.perf_counter() - t

    t = time.perf_counter()
    route, total = nearest_neighbor_route(graph, 0, stops)
    times["Nearest Neighbour"] = time.perf_counter() - t

    if verbose:
        print("\n=== STEP 1: SORTED PARCELS (deadline, then value) ===")
        print(f"{'ID':>4} {'Wt':>3} {'Val':>4} {'Deadline':>8} {'Dest':>4}")
        for p in sorted_parcels:
            print(f"{p.pid:>4} {p.weight:>3} {p.value:>4} {p.deadline:>8} {p.dest:>4}")

        print(f"\n=== STEP 2: KNAPSACK (capacity = {capacity} kg) ===")
        print("DP table (rows = parcels considered, columns = capacity 0..W):")
        for i, row in enumerate(dp):
            print(f"  i={i:<2}", row)
        print(f"Best total value : {best_value}")
        print(f"Chosen parcels   : {[p.pid for p in chosen]}")
        print(f"Total weight     : {sum(p.weight for p in chosen)} kg")

        print("\n=== STEP 3: DIJKSTRA from depot (node 0) ===")
        for s in stops:
            print(f"  Depot -> {s}: dist = {dist_from_depot[s]}, path = {get_path(prev, s)}")

        print("\n=== STEP 4: NEAREST-NEIGHBOUR DELIVERY ROUTE ===")
        print("Route :", " -> ".join(map(str, route)))
        print("Total route length:", total)

        print("\n=== RUNTIME (seconds) ===")
        for k, v in times.items():
            print(f"  {k:<18}: {v:.6f}")
    return times, chosen, route, total


# ----------------------------------------------------------------------
# PHASE 4 : PERFORMANCE TESTING
# ----------------------------------------------------------------------
def benchmark(sizes=(10, 50, 100, 200, 400, 800), capacity=100):
    results = {"Merge Sort": [], "Knapsack DP": [], "Dijkstra": [], "Nearest Neighbour": []}
    print("\n=== BENCHMARK ===")
    print(f"{'n':>5} " + " ".join(f"{k:>18}" for k in results))
    for n in sizes:
        n_nodes = max(10, n // 2)
        parcels, edges = make_dataset(n, n_nodes, seed=n)
        times, *_ = run_pipeline(parcels, edges, n_nodes, capacity, verbose=False)
        for k in results:
            results[k].append(times[k])
        print(f"{n:>5} " + " ".join(f"{times[k]:>18.6f}" for k in results))

    plt.figure(figsize=(9, 5.5))
    for k, v in results.items():
        plt.plot(sizes, v, marker="o", label=k)
    plt.yscale("log")
    plt.xlabel("Number of parcels (n)")
    plt.ylabel("Runtime in seconds (log scale)")
    plt.title("Mini-Courier Planner: runtime of major steps")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("runtime_chart.png", dpi=150)
    print("\nSaved runtime_chart.png")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # ---- small sample dataset (easy to trace by hand in viva) ----
    parcels = [
        Parcel(1, 5, 60, 4, 3),
        Parcel(2, 3, 40, 2, 1),
        Parcel(3, 8, 90, 6, 5),
        Parcel(4, 4, 30, 2, 2),
        Parcel(5, 6, 70, 8, 4),
        Parcel(6, 2, 25, 10, 6),
    ]
    n_nodes = 7   # node 0 = depot, 1..6 = customers
    edges = [
        (0, 1, 4), (0, 2, 6), (1, 2, 3), (1, 3, 7),
        (2, 4, 5), (3, 5, 4), (4, 5, 2), (4, 6, 8), (5, 6, 3),
    ]
    CAPACITY = 15

    with open("sample_dataset.json", "w") as f:
        json.dump({"capacity": CAPACITY, "nodes": n_nodes,
                   "parcels": [p.__dict__ for p in parcels],
                   "edges": edges}, f, indent=2)

    run_pipeline(parcels, edges, n_nodes, CAPACITY)
    benchmark()
