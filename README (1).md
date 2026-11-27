# Mini-Courier Planner (DAA Capstone)

Integrated Python prototype: sort parcels -> pick best set for one trip -> shortest paths -> delivery route -> runtime benchmarking.

## Design (Phase 1)
- **Parcel**: id, weight (kg), value (priority score), deadline (hrs), dest (graph node)
- **Graph**: undirected weighted adjacency list, node 0 = depot, nodes 1..n = customers
- **Algorithms**: Merge Sort, 0/1 Knapsack (DP), Dijkstra (min-heap), Nearest-Neighbour TSP

Flow: `Parcels -> Merge Sort -> Knapsack (capacity) -> chosen parcels' destinations -> Dijkstra distances -> Nearest-Neighbour route -> total length`

## Complexity
| Step | Time | Space |
|---|---|---|
| Merge Sort | O(n log n) | O(n) |
| Knapsack DP | O(n*W) | O(n*W) |
| Dijkstra | O((V+E) log V) | O(V) |
| Nearest Neighbour (k stops) | O(k * (V+E) log V) for distances + O(k^2) selection | O(k*V) |

## How to run
```
pip install matplotlib
python courier_planner.py
```
Outputs: console trace (see `output_log.txt`), `sample_dataset.json`, `runtime_chart.png`.

## Sample result
Chosen parcels [1, 3, 6] (value 175, 15 kg). Route 0 -> 3 -> 5 -> 6 -> 0, length 34.

## Optimisation ideas
- Knapsack: use a 1-D DP array to cut space to O(W)
- Nearest Neighbour: improve with 2-opt
- Dijkstra: stop early / cache distances between stops
