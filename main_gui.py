import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import math
from heapq import heappush, heappop
import matplotlib.pyplot as plt

# ============================================================
# ----------------- A* PATHFINDING ALGORITHM -----------------
# ============================================================
def heuristic(pos1, pos2):
    """Euclidean distance heuristic"""
    x1, y1 = pos1
    x2, y2 = pos2
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

def a_star(graph, start, goal):
    """A* Pathfinding Algorithm"""
    open_set = []
    heappush(open_set, (0, start))
    came_from = {}
    g_score = {node: float('inf') for node in graph}
    g_score[start] = 0

    while open_set:
        _, current = heappop(open_set)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return path[::-1]

        for neighbor, dist in graph[current].items():
            # skip non-airport keys
            if neighbor in ['pos', 'FuelCost', 'FuelUsage', 'CargoProfit']:
                continue

            tentative_g = g_score[current] + dist
            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(graph[current]['pos'], graph[neighbor]['pos'])
                heappush(open_set, (f_score, neighbor))

    return None

# ============================================================
# ----------------- GREEDY REFUEL STRATEGY -------------------
# ============================================================
def greedy_refuel(route, graph, max_fuel):
    """Simplified greedy algorithm for refueling stops."""
    refuels = []
    fuel = max_fuel

    for i in range(len(route) - 1):
        src = route[i]
        dest = route[i + 1]
        distance = graph[src][dest]
        usage = graph[src]['FuelUsage']

        if fuel < usage:
            refuels.append(src)
            fuel = max_fuel  # Refuel
        fuel -= usage

    return refuels

# ============================================================
# ------------------ KNAPSACK OPTIMIZATION -------------------
# ============================================================
def knapsack(weights, profits, capacity):
    """0/1 Knapsack algorithm to maximize profit."""
    n = len(weights)
    dp = [[0 for _ in range(capacity + 1)] for _ in range(n + 1)]

    for i in range(1, n + 1):
        for w in range(1, capacity + 1):
            if weights[i - 1] <= w:
                dp[i][w] = max(profits[i - 1] + dp[i - 1][w - weights[i - 1]], dp[i - 1][w])
            else:
                dp[i][w] = dp[i - 1][w]

    return dp[n][capacity]

# ============================================================
# ------------------- VISUALIZATION --------------------------
# ============================================================
def plot_route(route, graph):
    """Visualize the flight route between airports."""
    x = [graph[airport]['pos'][0] for airport in route]
    y = [graph[airport]['pos'][1] for airport in route]

    plt.figure(figsize=(8, 6))
    plt.plot(x, y, 'o-r', label="Flight Path", linewidth=2)
    for i, airport in enumerate(route):
        plt.text(x[i] + 0.1, y[i] + 0.1, airport, fontsize=9, color='blue')
    plt.title("AeroRouteAI+ Optimal Flight Path")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.grid(True)
    plt.legend()
    plt.show()

# ============================================================
# ---------------------- GUI PART ----------------------------
# ============================================================
def build_graph(df):
    graph = {}
    for _, row in df.iterrows():
        graph[row['Airport']] = {
            'pos': (row['X'], row['Y']),
            'FuelCost': row['FuelCost'],
            'FuelUsage': row['FuelUsage'],
            'CargoProfit': row['CargoProfit'],
        }

    for _, row in df.iterrows():
        airport = row['Airport']
        for _, dest_row in df.iterrows():
            dest = dest_row['Airport']
            if airport != dest:
                x1, y1 = row['X'], row['Y']
                x2, y2 = dest_row['X'], dest_row['Y']
                dist = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
                graph[airport][dest] = dist
    return graph

class AeroRouteAIApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AeroRouteAI+ : Intelligent Air Navigation")
        self.root.geometry("600x500")
        self.root.configure(bg="#f0f4ff")

        # --- Sample Data ---
        data = {
            'Airport': ['DELHI', 'DUBAI', 'PARIS', 'LONDON', 'ROME'],
            'X': [0, 2, 5, 7, 4],
            'Y': [0, 3, 5, 8, 2],
            'FuelCost': [5, 4, 6, 7, 5],
            'FuelUsage': [150, 100, 120, 130, 110],
            'CargoProfit': [100, 150, 200, 250, 180]
        }
        self.df = pd.DataFrame(data)
        self.graph = build_graph(self.df)
        airports = list(self.df["Airport"])

        # --- Title ---
        tk.Label(root, text="✈ AeroRouteAI+", font=("Arial", 20, "bold"), bg="#f0f4ff", fg="#003366").pack(pady=10)
        tk.Label(root, text="AI-based Optimal Air Navigation System", font=("Arial", 11), bg="#f0f4ff").pack(pady=2)

        # --- Dropdowns ---
        frame = tk.Frame(root, bg="#f0f4ff")
        frame.pack(pady=15)
        tk.Label(frame, text="Source:", bg="#f0f4ff").grid(row=0, column=0, padx=10)
        tk.Label(frame, text="Destination:", bg="#f0f4ff").grid(row=0, column=2, padx=10)

        self.src_combo = ttk.Combobox(frame, values=airports, width=12)
        self.dest_combo = ttk.Combobox(frame, values=airports, width=12)
        self.src_combo.grid(row=0, column=1)
        self.dest_combo.grid(row=0, column=3)

        # --- Fuel Input ---
        tk.Label(root, text="Enter Max Fuel Capacity:", bg="#f0f4ff").pack(pady=5)
        self.fuel_entry = tk.Entry(root, width=20, justify="center")
        self.fuel_entry.insert(0, "1000")
        self.fuel_entry.pack(pady=3)

        # --- Button ---
        tk.Button(root, text="Find Optimal Route", command=self.run_ai, bg="#0047AB", fg="white",
                  font=("Arial", 10, "bold"), relief="raised", width=20).pack(pady=10)

        # --- Output Box ---
        self.output_box = tk.Text(root, height=12, width=65, wrap="word", bg="#eef3ff")
        self.output_box.pack(pady=10)

    def run_ai(self):
        src = self.src_combo.get().strip().upper()
        dest = self.dest_combo.get().strip().upper()
        if not src or not dest or src == dest:
            messagebox.showerror("Error", "Please select valid Source and Destination airports!")
            return
        try:
            max_fuel = int(self.fuel_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Fuel capacity must be a number.")
            return

        # --- Step 1: A* Route ---
        route = a_star(self.graph, src, dest)
        if not route:
            messagebox.showerror("Error", "No valid route found!")
            return

        # --- Step 2: Greedy Refueling ---
        refuels = greedy_refuel(route, self.graph, max_fuel)

        # --- Step 3: Knapsack Optimization ---
        weights = [10, 15, 20, 25]
        profits = [100, 150, 200, 250]
        capacity = 40
        max_profit = knapsack(weights, profits, capacity)

        # --- Step 4: Display Results ---
        self.output_box.delete("1.0", tk.END)
        self.output_box.insert(tk.END, f"Optimal Route (A*): {route}\n")
        self.output_box.insert(tk.END, f"Refueling Stops (Greedy): {refuels}\n")
        self.output_box.insert(tk.END, f"Max Cargo Profit (Knapsack): {max_profit}\n")
        self.output_box.insert(tk.END, "\nVisualization will open in a new window...")

        # --- Step 5: Visualize ---
        plot_route(route, self.graph)

# ============================================================
# ---------------------- RUN APP -----------------------------
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = AeroRouteAIApp(root)
    root.mainloop()
