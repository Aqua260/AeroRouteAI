import pandas as pd
import math
import heapq
import matplotlib.pyplot as plt


# ==============================
# 🟦 A* PATHFINDING ALGORITHM
# ==============================
def heuristic(pos1, pos2):
    """Calculate Euclidean distance between two coordinates"""
    x1, y1 = pos1
    x2, y2 = pos2
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)


def a_star(graph, start, goal):
    """A* algorithm for finding the shortest path"""
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {node: float('inf') for node in graph}
    g_score[start] = 0

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            # Reconstruct the path
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        for neighbor in graph[current]:
            if neighbor == 'pos':  # skip 'pos' key
                continue
            tentative_g = g_score[current] + graph[current][neighbor]
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(graph[current]['pos'], graph[neighbor]['pos'])
                heapq.heappush(open_set, (f_score, neighbor))
    return None


# ==============================
# 🟩 GREEDY REFUEL ALGORITHM
# ==============================
def greedy_refuel(route, graph, max_fuel):
    """Simple greedy algorithm to decide refueling stops."""
    refuels = []
    remaining_fuel = max_fuel

    for i in range(len(route) - 1):
        start = route[i]
        end = route[i + 1]
        distance = graph[start][end]
        if distance > remaining_fuel:
            refuels.append(start)
            remaining_fuel = max_fuel
        remaining_fuel -= distance

    return refuels


# ==============================
# 🟨 KNAPSACK OPTIMIZATION
# ==============================
def knapsack(weights, profits, capacity):
    """0/1 Knapsack dynamic programming solution."""
    n = len(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        for w in range(1, capacity + 1):
            if weights[i - 1] <= w:
                dp[i][w] = max(profits[i - 1] + dp[i - 1][w - weights[i - 1]], dp[i - 1][w])
            else:
                dp[i][w] = dp[i - 1][w]
    return dp[n][capacity]


# ==============================
# 🟥 VISUALIZATION
# ==============================
def plot_route(route, graph):
    """Visualize the route using matplotlib."""
    x = [graph[airport]['pos'][0] for airport in route]
    y = [graph[airport]['pos'][1] for airport in route]

    plt.figure(figsize=(8, 6))
    plt.plot(x, y, marker='o', color='blue', linewidth=2)
    for i, airport in enumerate(route):
        plt.text(x[i], y[i] + 0.2, airport, fontsize=9, ha='center')

    plt.title("AeroRouteAI Flight Path Visualization")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.show()


# ==============================
# 🧠 GRAPH BUILDER
# ==============================
def build_graph(df):
    """Build graph dictionary with distances between airports."""
    graph = {}
    positions = {row['Airport']: (row['X'], row['Y']) for _, row in df.iterrows()}

    for _, row in df.iterrows():
        airport = row['Airport']
        graph[airport] = {}

        for _, dest_row in df.iterrows():
            dest = dest_row['Airport']
            if airport != dest:
                dist = math.sqrt((row['X'] - dest_row['X'])**2 + (row['Y'] - dest_row['Y'])**2)
                graph[airport][dest] = dist

    for a in graph:
        graph[a]['pos'] = positions[a]
    return graph


# ==============================
# 🚀 MAIN PROGRAM
# ==============================
def main():
    # Step 1: Load airport data
    df = pd.DataFrame({
        "Airport": ["DELHI", "DUBAI", "PARIS", "LONDON", "ROME"],
        "X": [0, 2, 5, 7, 4],
        "Y": [0, 3, 5, 8, 2],
        "FuelCost": [5, 4, 6, 7, 5],
        "FuelUsage": [150, 100, 120, 130, 110],
        "CargoProfit": [100, 150, 200, 250, 180]
    })

    # Step 2: Build the graph
    graph = build_graph(df)

    # Step 3: A* Algorithm (Shortest Path)
    route = a_star(graph, "DELHI", "LONDON")
    print("Optimal Route (A*):", route)

    # Step 4: Greedy Refuel
    refuels = greedy_refuel(route, graph, max_fuel=1000)
    print("Refueling Stops (Greedy):", refuels)

    # Step 5: Knapsack Optimization
    weights = [10, 15, 20, 25]
    profits = [100, 150, 200, 250]
    capacity = 40
    best_profit = knapsack(weights, profits, capacity)
    print("Max Cargo Profit (Knapsack):", best_profit)

    # Step 6: Visualization
    plot_route(route, graph)


# ==============================
# ✅ RUN MAIN
# ==============================
if __name__ == "__main__":
    main()
