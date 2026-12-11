import heapq

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Linear Algebra Project", layout="wide")

# ---------------------------------------------------------------
# DATA: jarak jalan darat antar kota (km, PERKIRAAN).
# Cek ulang dengan Google Maps sebelum dikumpulkan.
# ---------------------------------------------------------------
EDGES = [
    ("Serang", "Jakarta", 90),
    ("Jakarta", "Bandung", 150),
    ("Jakarta", "Cirebon", 250),
    ("Bandung", "Cirebon", 130),
    ("Cirebon", "Tegal", 65),
    ("Tegal", "Semarang", 170),
    ("Tegal", "Purwokerto", 90),
    ("Purwokerto", "Yogyakarta", 190),
    ("Semarang", "Yogyakarta", 120),
    ("Semarang", "Solo", 100),
    ("Yogyakarta", "Solo", 65),
    ("Solo", "Madiun", 100),
    ("Madiun", "Surabaya", 170),
    ("Semarang", "Surabaya", 350),
    ("Surabaya", "Malang", 95),
    ("Surabaya", "Banyuwangi", 290),
    ("Malang", "Banyuwangi", 310),
]

CITIES = sorted({c for a, b, _ in EDGES for c in (a, b)})
IDX = {c: i for i, c in enumerate(CITIES)}


# Koordinat (bujur, lintang) supaya graf mengikuti peta Pulau Jawa
COORDS = {
    "Serang": (106.15, -6.12), "Jakarta": (106.85, -6.21),
    "Bandung": (107.61, -6.92), "Cirebon": (108.56, -6.73),
    "Tegal": (109.14, -6.87), "Purwokerto": (109.24, -7.42),
    "Semarang": (110.42, -6.97), "Yogyakarta": (110.37, -7.80),
    "Solo": (110.82, -7.57), "Madiun": (111.52, -7.63),
    "Surabaya": (112.75, -7.25), "Malang": (112.63, -7.98),
    "Banyuwangi": (114.37, -8.22),
}

def build_matrix():
    """Weight matrix W (n x n). W[i][j] = jarak, 0 jika tidak terhubung langsung."""
    n = len(CITIES)
    W = np.zeros((n, n))
    for a, b, d in EDGES:
        W[IDX[a], IDX[b]] = d
        W[IDX[b], IDX[a]] = d
    return W


def dijkstra(W, src, dst):
    """Dijkstra yang membaca langsung dari weight matrix."""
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
    fig, ax = plt.subplots(figsize=(12, 5))
    nx.draw_networkx(G, pos, ax=ax, node_color="#cfe3ff", node_size=1300, font_size=8)
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=nx.get_edge_attributes(G, "weight"), font_size=7, ax=ax
    )
    if path_names:
        path_edges = list(zip(path_names, path_names[1:]))
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color="red", width=3, ax=ax)
        nx.draw_networkx_nodes(G, pos, nodelist=path_names, node_color="#ffb3b3", node_size=1300, ax=ax)
    ax.axis("off")
    return fig


def page_shortest_path():
    st.header("Shortest Path Between Two Cities on Java Island")
    st.write(
        "Jaringan jalan antar kota direpresentasikan sebagai **weight matrix** W, "
        "lalu rute terpendek dicari dengan algoritma **Dijkstra**."
    )

    col1, col2 = st.columns(2)
    start = col1.selectbox("Kota asal", CITIES, index=CITIES.index("Jakarta"))
    end = col2.selectbox("Kota tujuan", CITIES, index=CITIES.index("Banyuwangi"))

    W = build_matrix()
    path_names = []

    if st.button("Cari rute terpendek"):
        if start == end:
            st.warning("Kota asal dan tujuan sama. Pilih kota yang berbeda.")
        else:
            total, path = dijkstra(W, IDX[start], IDX[end])
            if total is None:
                st.error("Tidak ada rute antara kedua kota.")
            else:
                path_names = [CITIES[i] for i in path]
                st.success(" → ".join(path_names))
                st.metric("Total jarak (km)", f"{total:,.0f}")

    st.pyplot(draw_graph(path_names))

    with st.expander("Lihat weight matrix (km)"):
        st.dataframe(pd.DataFrame(W, index=CITIES, columns=CITIES))


def page_coming_soon(title):
    st.header(title)
    st.info("Coming soon.")


menu = st.sidebar.selectbox(
    "Menu",
    [
        "Shortest Path (Java Island)",
        "Vector Operations and Visualization",
        "Geometric Transformations",
    ],
)

if menu == "Shortest Path (Java Island)":
    page_shortest_path()
else:
    page_coming_soon(menu)
