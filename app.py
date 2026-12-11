import heapq

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Linear Algebra Project", layout="wide")

# ---------------------------------------------------------------
# DATA: road distances between cities (km, by car, from Google Maps)
# ---------------------------------------------------------------
EDGES = [
    ("Serang", "Jakarta", 86),
    ("Jakarta", "Bandung", 156),
    ("Jakarta", "Cirebon", 223),
    ("Bandung", "Cirebon", 141),
    ("Cirebon", "Tegal", 80),
    ("Tegal", "Semarang", 156),
    ("Tegal", "Purwokerto", 101),
    ("Purwokerto", "Yogyakarta", 293),
    ("Semarang", "Yogyakarta", 146),
    ("Semarang", "Solo", 108),
    ("Yogyakarta", "Solo", 78),
    ("Solo", "Madiun", 115),
    ("Madiun", "Surabaya", 165),
    ("Semarang", "Surabaya", 353),
    ("Surabaya", "Malang", 97),
    ("Surabaya", "Banyuwangi", 303),
    ("Malang", "Banyuwangi", 307),
]

# (longitude, latitude) so the graph follows the map of Java Island
COORDS = {
    "Serang": (106.15, -6.12), "Jakarta": (106.85, -6.21),
    "Bandung": (107.61, -6.92), "Cirebon": (108.56, -6.73),
    "Tegal": (109.14, -6.87), "Purwokerto": (109.24, -7.42),
    "Semarang": (110.42, -6.97), "Yogyakarta": (110.37, -7.80),
    "Solo": (110.82, -7.57), "Madiun": (111.52, -7.63),
    "Surabaya": (112.75, -7.25), "Malang": (112.63, -7.98),
    "Banyuwangi": (114.37, -8.22),
}

CITIES = sorted({c for a, b, _ in EDGES for c in (a, b)})
IDX = {c: i for i, c in enumerate(CITIES)}


def build_matrix():
    """Weight matrix W (n x n). W[i][j] = distance, 0 if not directly connected."""
    n = len(CITIES)
    W = np.zeros((n, n))
    for a, b, d in EDGES:
        W[IDX[a], IDX[b]] = d
        W[IDX[b], IDX[a]] = d
    return W


def dijkstra(W, src, dst):
    """Dijkstra's algorithm working directly on the weight matrix."""
    n = len(W)
    dist = [float("inf")] * n
    prev = [None] * n
    dist[src] = 0
    pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u == dst:
            break
        for v in range(n):
            if W[u][v] > 0 and d + W[u][v] < dist[v]:
                dist[v] = d + W[u][v]
                prev[v] = u
                heapq.heappush(pq, (dist[v], v))
    if dist[dst] == float("inf"):
        return None, []
    path, cur = [], dst
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    return dist[dst], path[::-1]


def draw_graph(path_names):
    G = nx.Graph()
    G.add_weighted_edges_from(EDGES)
    pos = {c: COORDS[c] for c in G.nodes}
    fig, ax = plt.subplots(figsize=(13, 6))
    nx.draw_networkx_edges(G, pos, ax=ax, width=1.2, edge_color="#555555")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#4a90e2", node_size=170)
    if path_names:
        path_edges = list(zip(path_names, path_names[1:]))
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color="red", width=3.5, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=path_names, node_color="red", node_size=210, ax=ax)
    # city names are placed above the dots so they never cover the distances
    below = {"Yogyakarta", "Malang"}
    for c, (x, y) in pos.items():
        if c in below:
            ax.text(x, y - 0.14, c, ha="center", va="top", fontsize=9, fontweight="bold")
        else:
            ax.text(x, y + 0.14, c, ha="center", va="bottom", fontsize=9, fontweight="bold")
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=nx.get_edge_attributes(G, "weight"), font_size=8, ax=ax,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95),
    )
    ax.margins(0.07)
    ax.axis("off")
    return fig


def page_shortest_path():
    st.header("Shortest Path Between Two Cities on Java Island")
    st.write(
        "The road network between cities is represented as a **weight matrix** W, "
        "and the shortest route is found with **Dijkstra's algorithm**."
    )

    col1, col2 = st.columns(2)
    start = col1.selectbox("Origin city", CITIES, index=CITIES.index("Jakarta"))
    end = col2.selectbox("Destination city", CITIES, index=CITIES.index("Banyuwangi"))

    W = build_matrix()
    path_names = []

    if st.button("Find shortest route"):
        if start == end:
            st.warning("Origin and destination are the same. Please choose different cities.")
        else:
            total, path = dijkstra(W, IDX[start], IDX[end])
            if total is None:
                st.error("No route exists between the two cities.")
            else:
                path_names = [CITIES[i] for i in path]
                st.success(" → ".join(path_names))
                st.metric("Total distance (km)", f"{total:,.0f}")

    st.pyplot(draw_graph(path_names))

    with st.expander("View weight matrix (km)"):
        st.dataframe(pd.DataFrame(W, index=CITIES, columns=CITIES))


def page_vector():
    st.header("Vector Operations and Visualization")
    st.info(
        "Coming soon: vector addition, subtraction, scalar multiplication, dot product, "
        "cross product (3D), magnitude, angle between two vectors, and vector projection."
    )


def page_transform():
    st.header("Geometric Transformations")
    st.info(
        "Coming soon: image upload with rotation, scaling, reflection, shearing, "
        "and translation, including the transformation matrix."
    )


MENUS = {
    "Vector Operations and Visualization": page_vector,
    "Geometric Transformations": page_transform,
    "Shortest Path Between Two Cities on Java Island": page_shortest_path,
}

menu = st.sidebar.selectbox("Menu", list(MENUS), index=2)
MENUS[menu]()
