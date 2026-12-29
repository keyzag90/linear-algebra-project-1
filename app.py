import heapq
import io

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageOps

st.set_page_config(page_title="LinAlg Lab", page_icon="📐", layout="wide")
NAVY, TEAL, VIOLET, ROSE, AMBER = "#12263f", "#0f766e", "#6d5bd0", "#e11d48", "#f59e0b"
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
html, body, [class*="css"] {font-family:'Inter',sans-serif;}
h1,h2,h3,h4 {color:#12263f; letter-spacing:-.02em; font-weight:800;}
[data-testid="stSidebar"] {background:#eef2f7;}
.hero {background:linear-gradient(120deg,#12263f,#0f766e); padding:2rem 2.3rem; border-radius:20px; margin-bottom:1.2rem;}
.hero h1 {color:#fff; font-size:2.5rem; margin:0;} .hero p {color:#d7f3ef; font-size:1.08rem; margin:.4rem 0 0;}
.card {border:1px solid #e2e8f0; border-radius:16px; padding:1rem 1.2rem; background:#fff; box-shadow:0 2px 10px rgba(18,38,63,.06);}
.chip {display:inline-block; padding:.25rem .75rem; margin:.2rem; border-radius:999px; background:#ccfbf1; color:#115e59; font-size:.85rem; font-weight:600;}
.av {width:64px; height:64px; border-radius:50%; background:linear-gradient(135deg,#0f766e,#6d5bd0); color:#fff; font-weight:800; font-size:1.4rem; display:flex; align-items:center; justify-content:center; margin-bottom:.6rem;}
</style>""", unsafe_allow_html=True)

PAGES = ["Home", "Vector Operations and Visualization", "Geometric Transformations", "Shortest Path (Java Island)"]
OPS = ["Vector Addition", "Vector Subtraction", "Scalar Multiplication", "Dot Product", "Cross Product",
       "Vector Magnitude", "Angle Between Two Vectors", "Vector Projection"]
TRANS = ["Rotation", "Scaling", "Reflection", "Shearing", "Translation"]
TEAM = [("Keyza Agney", "004202500147"), ("Nasywa Ika Mawaddah", "004202500110"),
        ("Yahya Dheyab Al Ghunaimi", "004202500152")]


def hero(t, s):
    st.markdown(f'<div class="hero"><h1>{t}</h1><p>{s}</p></div>', unsafe_allow_html=True)


# ============================== VECTORS ==============================
def f(x):
    x = float(x) + 0.0
    return f"{x:.4g}" if abs(x) < 1e6 else f"{x:.3e}"


def p(x):
    return "(" + f(x) + ")" if x < 0 else f(x)


def M(items):
    return r"\begin{pmatrix}" + r"\\".join(items) + r"\end{pmatrix}"


def col(v):
    return M([f(c) for c in v])


AB, BB = r"\mathbf{A}", r"\mathbf{B}"


def V(o, v, label, c, dash=False, w=5):
    return dict(k="vec", o=np.array(o, float), v=np.array(v, float), label=label, c=c, dash=dash, w=w)


def compute(op, A, B, k):
    n = len(A); Z = np.zeros(n)
    nA, nB, dot = np.linalg.norm(A), np.linalg.norm(B), float(A @ B)
    row = lambda t: M([t.format(i=i) for i in range(1, n + 1)])
    if op == "Vector Addition":
        R = A + B
        return dict(F=AB + "+" + BB + "=" + row("a_{i}+b_{i}"),
                    S=AB + "+" + BB + "=" + col(A) + "+" + col(B) + "=" + M([p(x) + "+" + p(y) for x, y in zip(A, B)]) + "=" + col(R),
                    R=AB + "+" + BB + "=" + col(R),
                    note="Placing the tail of B at the head of A (head-to-tail) lands on the head of A+B, the diagonal of the parallelogram spanned by A and B. Its length is |A+B| = " + f(np.linalg.norm(R)) + ", which never exceeds |A| + |B| = " + f(nA + nB) + " (triangle inequality).",
                    tr=[V(Z, A, "A", NAVY), V(Z, B, "B", VIOLET), V(A, B, "B shifted to head of A", VIOLET, True, 3),
                        V(B, A, "A shifted to head of B", NAVY, True, 3), V(Z, R, "A + B", ROSE, w=6)])
    if op == "Vector Subtraction":
        R = A - B
        return dict(F=AB + "-" + BB + "=" + row("a_{i}-b_{i}"),
                    S=AB + "-" + BB + "=" + col(A) + "-" + col(B) + "=" + M([p(x) + "-" + p(y) for x, y in zip(A, B)]) + "=" + col(R),
                    R=AB + "-" + BB + "=" + col(R),
                    note="A - B is the vector that points from the head of B to the head of A. Equivalently, A - B = A + (-B). Its length |A - B| = " + f(np.linalg.norm(R)) + " is the distance between the two points A and B.",
                    tr=[V(Z, A, "A", NAVY), V(Z, B, "B", VIOLET), V(B, R, "A - B (head of B to head of A)", ROSE, w=6),
                        V(Z, R, "A - B (from origin)", ROSE, True, 3)])
    if op == "Scalar Multiplication":
        R = k * A
        return dict(F=r"k" + AB + "=" + row(r"k\,a_{i}"),
                    S=f(k) + col(A) + "=" + M([f(k) + r"\cdot" + p(x) for x in A]) + "=" + col(R),
                    R=r"k" + AB + "=" + f(k) + col(A) + "=" + col(R),
                    note="Multiplying by k stretches (|k| > 1) or shrinks (|k| < 1) the vector, and flips its direction when k < 0. Here |kA| = |k||A| = " + f(abs(k) * nA) + ".",
                    tr=[V(Z, A, "A", NAVY), V(Z, R, "kA", ROSE, w=6)])
    if op == "Dot Product":
        c = "The vectors are perpendicular (dot product 0)." if abs(dot) < 1e-9 else ("Positive: the angle between the vectors is acute." if dot > 0 else "Negative: the angle between the vectors is obtuse.")
        if nA > 0 and nB > 0:
            c += " Angle = " + f(np.degrees(np.arccos(np.clip(dot / (nA * nB), -1, 1)))) + " degrees."
        tr = [V(Z, A, "A", NAVY), V(Z, B, "B", VIOLET)]
        if nB > 0:
            tr.append(V(Z, dot / nB ** 2 * B, "projection of A on B", AMBER, True, 4))
        return dict(F=AB + r"\cdot" + BB + "=" + "+".join("a_{" + str(i) + "}b_{" + str(i) + "}" for i in range(1, n + 1)),
                    S=AB + r"\cdot" + BB + "=" + "+".join(p(x) + r"\cdot" + p(y) for x, y in zip(A, B)) + "=" + f(dot),
                    R=AB + r"\cdot" + BB + "=" + f(dot), note="The dot product is a scalar. " + c, tr=tr)
    if op == "Cross Product":
        R = np.cross(A, B)
        t = [(1, 2), (2, 0), (0, 1)]
        return dict(F=AB + r"\times" + BB + "=" + M(["a_2b_3-a_3b_2", "a_3b_1-a_1b_3", "a_1b_2-a_2b_1"]),
                    S=AB + r"\times" + BB + "=" + M([p(A[i]) + r"\cdot" + p(B[j]) + "-" + p(A[j]) + r"\cdot" + p(B[i]) for i, j in t]) + "=" + col(R),
                    R=AB + r"\times" + BB + "=" + col(R),
                    note="A x B is perpendicular to both A and B (A·(A x B) = " + f(A @ R) + ", B·(A x B) = " + f(B @ R) + "), and its direction follows the right-hand rule. Its length |A x B| = " + f(np.linalg.norm(R)) + " equals the area of the parallelogram spanned by A and B (|A||B| sin θ). It is the zero vector when A and B are parallel.",
                    tr=[V(Z, A, "A", NAVY), V(Z, B, "B", VIOLET), V(Z, R, "A x B", ROSE, w=6), dict(k="poly", pts=[Z, A, A + B, B])])
    if op == "Vector Magnitude":
        return dict(F=r"\|" + AB + r"\|=\sqrt{" + "+".join("a_{" + str(i) + "}^2" for i in range(1, n + 1)) + "}",
                    S=r"\|" + AB + r"\|=\sqrt{" + "+".join(p(x) + "^2" for x in A) + r"}=\sqrt{" + f(nA ** 2) + "}=" + f(nA),
                    R=r"\|" + AB + r"\|=" + f(nA),
                    note="The magnitude is the length of the arrow, obtained by applying the Pythagorean theorem to the components (dashed path).",
                    tr=[V(Z, A, "A", NAVY), dict(k="path", pts=[[0] * n] + [list(A[:i + 1]) + [0] * (n - i - 1) for i in range(n)])])
    if op == "Angle Between Two Vectors":
        if nA == 0 or nB == 0:
            raise ValueError("The angle is undefined when one of the vectors is the zero vector.")
        c = float(np.clip(dot / (nA * nB), -1, 1)); th = np.degrees(np.arccos(c))
        return dict(F=r"\theta=\arccos\left(\frac{" + AB + r"\cdot" + BB + r"}{\|" + AB + r"\|\|" + BB + r"\|}\right)",
                    S=r"\theta=\arccos\left(\frac{" + f(dot) + "}{" + f(nA) + r"\cdot" + f(nB) + r"}\right)=\arccos(" + f(c) + ")=" + f(th) + r"^\circ",
                    R=r"\theta=" + f(th) + r"^\circ\ (" + f(np.radians(th)) + r"\ \mathrm{rad})",
                    note="The angle lies between 0 and 180 degrees. " + ("The vectors are perpendicular." if abs(c) < 1e-9 else "They point in " + ("nearly the same" if c > 0 else "opposing") + " directions."),
                    tr=[V(Z, A, "A", NAVY), V(Z, B, "B", VIOLET)])
    if op == "Vector Projection":
        if nB == 0:
            raise ValueError("Cannot project onto the zero vector.")
        s = dot / (B @ B); R = s * B
        return dict(F=r"\operatorname{proj}_{" + BB + "}" + AB + r"=\frac{" + AB + r"\cdot" + BB + "}{" + BB + r"\cdot" + BB + "}" + BB,
                    S=r"\operatorname{proj}_{" + BB + "}" + AB + r"=\frac{" + f(dot) + "}{" + f(B @ B) + "}" + col(B) + "=" + f(s) + col(B) + "=" + col(R),
                    R=r"\operatorname{proj}_{" + BB + "}" + AB + "=" + col(R),
                    note="The projection is the component of A along B (shadow of A on the line of B). The scalar projection is A·B/|B| = " + f(dot / nB) + ". The remainder A - proj is perpendicular to B.",
                    tr=[V(Z, A, "A", NAVY), V(Z, B, "B", VIOLET), V(Z, R, "proj of A on B", AMBER, w=6), V(R, A - R, "A - proj (perpendicular to B)", ROSE, True, 3)])


def plot(tr, n, title):
    pts = [np.zeros(n)] + [t["o"] + t["v"] for t in tr if t["k"] == "vec"] + [np.array(q, float) for t in tr if t["k"] != "vec" for q in t["pts"]]
    lim = max(1.0, float(np.abs(np.array(pts)).max())) * 1.2
    fig = go.Figure()
    for t in tr:
        if t["k"] == "vec":
            o, e = t["o"], t["o"] + t["v"]
            ln = dict(color=t["c"], width=t["w"], dash="dash" if t["dash"] else "solid")
            if n == 2:
                fig.add_trace(go.Scatter(x=[o[0], e[0]], y=[o[1], e[1]], mode="lines+markers", name=t["label"], line=ln,
                                         marker=dict(symbol="arrow", size=[0, 14], angleref="previous", color=t["c"])))
            else:
                fig.add_trace(go.Scatter3d(x=[o[0], e[0]], y=[o[1], e[1]], z=[o[2], e[2]], mode="lines", name=t["label"], line=ln))
                L = np.linalg.norm(t["v"])
                if L > 0:
                    u = t["v"] / L
                    fig.add_trace(go.Cone(x=[e[0]], y=[e[1]], z=[e[2]], u=[u[0]], v=[u[1]], w=[u[2]], anchor="tip", sizemode="absolute",
                                          sizeref=lim * 0.25, colorscale=[[0, t["c"]], [1, t["c"]]], showscale=False, hoverinfo="skip", showlegend=False))
        elif t["k"] == "path":
            P = np.array(t["pts"], float).T
            fig.add_trace((go.Scatter if n == 2 else go.Scatter3d)(**dict(zip("xyz", P)), mode="lines", name="components", line=dict(color="#94a3b8", dash="dash", width=3)))
        else:
            P = np.array(t["pts"], float).T
            if n == 2:
                fig.add_trace(go.Scatter(x=list(P[0]) + [P[0][0]], y=list(P[1]) + [P[1][0]], fill="toself", fillcolor="rgba(109,91,208,.15)", line=dict(width=0), name="parallelogram"))
            else:
                fig.add_trace(go.Mesh3d(x=P[0], y=P[1], z=P[2], i=[0, 0], j=[1, 2], k=[2, 3], color=VIOLET, opacity=.25, name="parallelogram"))
    rng = [-lim, lim]
    if n == 2:
        fig.update_layout(xaxis=dict(range=rng, title="x"), yaxis=dict(range=rng, title="y", scaleanchor="x"))
    else:
        ax = lambda s: dict(range=rng, title=s)
        fig.update_layout(scene=dict(xaxis=ax("x"), yaxis=ax("y"), zaxis=ax("z"), aspectmode="cube"))
    fig.update_layout(title=title, height=540, template="plotly_white", margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.12))
    return fig


def vec_inputs(name, n, default):
    st.markdown(f"**Vector {name}**")
    cs = st.columns(n)
    return np.array([cs[i].number_input("xyz"[i], value=float(default[i]), step=1.0, key=f"{name}{i}") for i in range(n)])


def page_vectors():
    hero("Vector Operations and Visualization", "Choose an operation, enter the components, and the formula, numerical steps and plot update together.")
    c1, c2 = st.columns([1, 1.5])
    with c1:
        with st.container(border=True):
            st.subheader("Inputs")
            op = st.selectbox("Choose operation", OPS)
            if op == "Cross Product":
                dim = 3; st.info("The cross product is only defined for 3D vectors, so it is shown in 3D.")
            else:
                dim = st.radio("Dimension", [2, 3], horizontal=True, format_func=lambda d: f"{d}D", key="vdim")
            A = vec_inputs("A", dim, (3, 2, 1))
            B = vec_inputs("B", dim, (1, 3, 2)) if op not in ("Scalar Multiplication", "Vector Magnitude") else np.zeros(dim)
            k = st.number_input("Scalar k", value=2.0, step=0.5) if op == "Scalar Multiplication" else 1.0
    try:
        r = compute(op, A, B, k)
    except ValueError as e:
        c2.error(str(e)); return
    c2.plotly_chart(plot(r["tr"], dim, op + " (" + str(dim) + "D)"), width="stretch")
    with st.container(border=True):
        st.subheader(op + ": calculation")
        st.markdown("**1 · Formula**"); st.latex(r["F"])
        st.markdown("**2 · Numerical calculation**"); st.latex(r["S"])
        st.markdown("**3 · Result**"); st.latex(r["R"])
        st.markdown("**4 · Interpretation**"); st.write(r["note"])


# ============================ TRANSFORMS ============================
def demo_image():
    im = Image.new("RGB", (520, 360), "#f4f6fb"); d = ImageDraw.Draw(im)
    for x in range(0, 520, 40): d.line([(x, 0), (x, 360)], fill="#dde3ee")
    for y in range(0, 360, 40): d.line([(0, y), (520, y)], fill="#dde3ee")
    d.line([(260, 0), (260, 360)], fill="#7b8794", width=2); d.line([(0, 180), (520, 180)], fill="#7b8794", width=2)
    d.rectangle([60, 60, 120, 260], fill=NAVY); d.rectangle([60, 60, 210, 105], fill=NAVY); d.rectangle([60, 140, 170, 180], fill=NAVY)
    d.ellipse([340, 50, 450, 160], fill=VIOLET); d.polygon([(330, 320), (400, 210), (470, 320)], fill=TEAL)
    d.rectangle([0, 0, 519, 359], outline=NAVY, width=4)
    return im


def bmat(m):
    return r"\begin{pmatrix}" + r"\\".join("&".join(f(round(x, 4)) for x in row) for row in m) + r"\end{pmatrix}"


REFL = {"x-axis": [[1, 0], [0, -1]], "y-axis": [[-1, 0], [0, 1]], "Line y = x": [[0, 1], [1, 0]],
        "Line y = -x": [[0, -1], [-1, 0]], "Origin": [[-1, 0], [0, -1]]}
GEN = {"Rotation": r"R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{pmatrix}",
       "Scaling": r"S=\begin{pmatrix}s_x&0\\0&s_y\end{pmatrix}",
       "Reflection": r"F=\begin{pmatrix}f_{11}&f_{12}\\f_{21}&f_{22}\end{pmatrix}\ \text{(depends on the chosen axis)}",
       "Shearing": r"H=\begin{pmatrix}1&sh_x\\sh_y&1\end{pmatrix}",
       "Translation": r"T=\begin{pmatrix}1&0&t_x\\0&1&t_y\\0&0&1\end{pmatrix}"}


def apply(img, Mx):
    w, h = img.size
    C = np.array([[-w / 2, -h / 2, 1], [w / 2, -h / 2, 1], [w / 2, h / 2, 1], [-w / 2, h / 2, 1]]).T
    T = (Mx @ C)[:2].T
    allp = np.vstack([T, C[:2].T])
    xmin, ymin = np.floor(allp.min(0)); xmax, ymax = np.ceil(allp.max(0))
    W, H = int(xmax - xmin), int(ymax - ymin)
    m = np.linalg.inv(Mx)
    data = (m[0, 0], -m[0, 1], m[0, 0] * xmin + m[0, 1] * ymax + m[0, 2] + w / 2,
            -m[1, 0], m[1, 1], h / 2 - m[1, 0] * xmin - m[1, 1] * ymax - m[1, 2])
    out = img.convert("RGBA").transform((W, H), Image.AFFINE, data, Image.BILINEAR, fillcolor=(0, 0, 0, 0))
    bg = Image.new("RGBA", (W, H), "#f4f6fb"); bg.alpha_composite(out)
    ox = [(x - xmin, ymax - y) for x, y in C[:2].T]
    ImageDraw.Draw(bg).line(ox + [ox[0]], fill="#94a3b8", width=2)
    return bg.convert("RGB"), T


def page_transform():
    hero("Geometric Transformations", "Upload an image, pick a transformation and tune its parameters. Every pixel is moved by a matrix, shown next to the result.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("##### 1. Image")
        up = st.file_uploader("Upload a PNG, JPG or JPEG image", type=["png", "jpg", "jpeg"])
    img = ImageOps.exif_transpose(Image.open(up)).convert("RGB") if up else demo_image()
    if not up:
        c1.caption("No file uploaded yet, so the demonstration image is used.")
    img.thumbnail((420, 420)); w, h = img.size
    with c2:
        st.markdown("##### 2. Transformation")
        t = st.selectbox("Choose transformation", TRANS)
    L = np.eye(3); par = {}
    with c3:
        st.markdown("##### 3. Parameters")
        if t == "Rotation":
            a = st.slider("Rotation angle (degrees, counter-clockwise)", -180, 180, 30); r_ = np.radians(a)
            L[:2, :2] = [[np.cos(r_), -np.sin(r_)], [np.sin(r_), np.cos(r_)]]; par = {"Rotation angle θ": f"{a}°"}
        elif t == "Scaling":
            sx = st.slider("Scale factor x", 0.2, 3.0, 1.5, 0.1); sy = st.slider("Scale factor y", 0.2, 3.0, 1.0, 0.1)
            L[0, 0], L[1, 1] = sx, sy; par = {"Scale x (sx)": sx, "Scale y (sy)": sy}
        elif t == "Reflection":
            ax_ = st.selectbox("Reflect about", list(REFL)); L[:2, :2] = REFL[ax_]; par = {"Reflection about": ax_}
        elif t == "Shearing":
            hx = st.slider("Shear factor x (shx)", -1.5, 1.5, 0.5, 0.1); hy = st.slider("Shear factor y (shy)", -1.5, 1.5, 0.0, 0.1)
            L[0, 1], L[1, 0] = hx, hy; par = {"Shear x (shx)": hx, "Shear y (shy)": hy}
        else:
            tx = st.slider("Translation x (px, right)", -w, w, 80); ty = st.slider("Translation y (px, up)", -h, h, 40)
            L[0, 2], L[1, 2] = tx, ty; par = {"Translation tx (px)": tx, "Translation ty (px)": ty}
    if abs(np.linalg.det(L[:2, :2])) < 1e-6:
        st.error("This combination collapses the image onto a line (singular matrix). Please change the parameters."); return
    out, T = apply(img, L)
    with st.container(border=True):
        a, b = st.columns(2)
        a.markdown("#### Original"); a.image(img, width="stretch")
        b.markdown("#### Transformed"); b.image(out, width="stretch")
        buf = io.BytesIO(); out.save(buf, "PNG")
        b.download_button("Download result (PNG)", buf.getvalue(), "transformed.png", "image/png")
    q1, q2 = st.columns(2)
    with q1.container(border=True):
        st.markdown("#### Parameters")
        st.table(pd.DataFrame({"Parameter": list(par), "Value": [str(v) for v in par.values()]}).set_index("Parameter"))
    with q2.container(border=True):
        st.markdown("#### Transformation matrix")
        st.latex(GEN[t])
        st.latex(("T=" if t == "Translation" else "M=") + bmat(L if t == "Translation" else L[:2, :2]))
        st.latex(r"M_{\mathrm{homog.}}=" + bmat(L) + r",\quad \begin{pmatrix}x'\\y'\\1\end{pmatrix}=M_{\mathrm{homog.}}\begin{pmatrix}x\\y\\1\end{pmatrix}")
    d1, d2 = st.columns([1, 1])
    C = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    with d1.container(border=True):
        st.markdown("#### Corner coordinates")
        st.dataframe(pd.DataFrame({"Corner": ["Bottom-left", "Bottom-right", "Top-right", "Top-left"],
                                   "Original (x, y)": [f"({x:.1f}, {y:.1f})" for x, y in C],
                                   "Transformed (x', y')": [f"({x:.1f}, {y:.1f})" for x, y in T]}), hide_index=True, width="stretch")
        with st.expander("Why homogeneous coordinates?"):
            st.write("Rotation, scaling, reflection and shearing are linear: a 2 x 2 matrix maps (x, y) to (x', y') and keeps the origin fixed. Translation moves the origin, so no 2 x 2 matrix can represent it. Writing each point as (x, y, 1) lets a 3 x 3 matrix do it, with tx and ty in the last column. This app uses 3 x 3 matrices for every transformation. Coordinates are centred on the image: x points right, y points up, and positive angles turn counter-clockwise.")
    with d2.container(border=True):
        st.markdown("#### Coordinate-plane view")
        fig = go.Figure()
        for P, n_, c in ((C, "Original frame", NAVY), (T, "Transformed frame", VIOLET)):
            P = np.vstack([P, P[:1]]); fig.add_trace(go.Scatter(x=P[:, 0], y=P[:, 1], mode="lines+markers", name=n_, line=dict(color=c, width=3)))
        fig.update_layout(template="plotly_white", height=360, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(title="x (px)"), yaxis=dict(title="y (px, up)", scaleanchor="x"), legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(fig, width="stretch")


# ============================ SHORTEST PATH ============================
EDGES = [("Serang", "Jakarta", 86), ("Jakarta", "Bandung", 156), ("Jakarta", "Cirebon", 223), ("Bandung", "Cirebon", 141),
         ("Cirebon", "Tegal", 80), ("Tegal", "Semarang", 156), ("Tegal", "Purwokerto", 101), ("Purwokerto", "Yogyakarta", 293),
         ("Semarang", "Yogyakarta", 146), ("Semarang", "Solo", 108), ("Yogyakarta", "Solo", 78), ("Solo", "Madiun", 115),
         ("Madiun", "Surabaya", 165), ("Semarang", "Surabaya", 353), ("Surabaya", "Malang", 97), ("Surabaya", "Banyuwangi", 303),
         ("Malang", "Banyuwangi", 307)]
COORDS = {"Serang": (106.15, -6.12), "Jakarta": (106.85, -6.21), "Bandung": (107.61, -6.92), "Cirebon": (108.56, -6.73),
          "Tegal": (109.14, -6.87), "Purwokerto": (109.24, -7.42), "Semarang": (110.42, -6.97), "Yogyakarta": (110.37, -7.80),
          "Solo": (110.82, -7.57), "Madiun": (111.52, -7.63), "Surabaya": (112.75, -7.25), "Malang": (112.63, -7.98),
          "Banyuwangi": (114.37, -8.22)}
CITIES = sorted(COORDS); IDX = {c: i for i, c in enumerate(CITIES)}


def build_matrix():
    W = np.zeros((len(CITIES), len(CITIES)))
    for a, b, d in EDGES:
        W[IDX[a], IDX[b]] = W[IDX[b], IDX[a]] = d
    return W


def dijkstra(W, src, dst):
    n = len(W); dist = [float("inf")] * n; prev = [None] * n; dist[src] = 0; pq = [(0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]: continue
        if u == dst: break
        for v in range(n):
            if W[u][v] > 0 and d + W[u][v] < dist[v]:
                dist[v] = d + W[u][v]; prev[v] = u; heapq.heappush(pq, (dist[v], v))
    if dist[dst] == float("inf"): return None, []
    path, cur = [], dst
    while cur is not None: path.append(cur); cur = prev[cur]
    return dist[dst], path[::-1]


def draw_graph(path_names):
    G = nx.Graph(); G.add_weighted_edges_from(EDGES)
    fig, ax = plt.subplots(figsize=(13, 6))
    nx.draw_networkx_edges(G, COORDS, ax=ax, width=1.2, edge_color="#555555")
    nx.draw_networkx_nodes(G, COORDS, ax=ax, node_color="#4a90e2", node_size=170)
    if path_names:
        nx.draw_networkx_edges(G, COORDS, edgelist=list(zip(path_names, path_names[1:])), edge_color="red", width=3.5, ax=ax)
        nx.draw_networkx_nodes(G, COORDS, nodelist=path_names, node_color="red", node_size=210, ax=ax)
    for c, (x, y) in COORDS.items():
        dn = c in ("Yogyakarta", "Malang")
        ax.text(x, y + (-0.14 if dn else 0.14), c, ha="center", va="top" if dn else "bottom", fontsize=9, fontweight="bold")
    nx.draw_networkx_edge_labels(G, COORDS, edge_labels=nx.get_edge_attributes(G, "weight"), font_size=8, ax=ax,
                                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95))
    ax.margins(0.07); ax.axis("off")
    return fig


def page_shortest():
    hero("Shortest Path Between Two Cities on Java Island", "The road network is stored as a weight matrix W and the shortest route is found with Dijkstra's algorithm.")
    c1, c2 = st.columns(2)
    s = c1.selectbox("Origin city", CITIES, index=CITIES.index("Jakarta")); e = c2.selectbox("Destination city", CITIES, index=CITIES.index("Banyuwangi"))
    W = build_matrix(); names = []
    if st.button("Find shortest route"):
        if s == e:
            st.warning("Origin and destination are the same. Please choose different cities.")
        else:
            tot, path = dijkstra(W, IDX[s], IDX[e]); names = [CITIES[i] for i in path]
            st.success(" → ".join(names)); st.metric("Total distance (km)", f"{tot:,.0f}")
    st.pyplot(draw_graph(names))
    with st.expander("View weight matrix (km)"):
        st.dataframe(pd.DataFrame(W, index=CITIES, columns=CITIES))


# ================================ HOME ================================
def goto(pg):
    st.session_state["page"] = pg


def page_home():
    hero("Linear Algebra, Visualized.", "An interactive laboratory for vector operations, geometric transformations and shortest routes across Java Island.")
    desc = ["Enter 2D or 3D vectors and explore eight operations with formulas, step-by-step numbers and an interactive plot.",
            "Upload an image and apply rotation, scaling, reflection, shearing or translation, with the exact matrix shown beside the result.",
            "A weight matrix of 13 cities and Dijkstra's algorithm give the shortest road route between two cities."]
    for c, t, d in zip(st.columns(3), PAGES[1:], desc):
        with c:
            st.markdown(f'<div class="card"><h4>{t}</h4><p>{d}</p></div>', unsafe_allow_html=True)
            st.button("Open", key="o" + t, on_click=goto, args=(t,), width="stretch")
    st.markdown("#### Eight vector operations"); st.markdown("".join(f'<span class="chip">{o}</span>' for o in OPS), unsafe_allow_html=True)
    st.markdown("#### Five geometric transformations"); st.markdown("".join(f'<span class="chip">{o}</span>' for o in TRANS), unsafe_allow_html=True)
    st.markdown("## The team")
    st.write("Industrial Engineering students (Class M IE-2025, Group 08) who built this application for the Linear Algebra final project.")
    for c, (n_, i_) in zip(st.columns(3), TEAM):
        c.markdown(f'<div class="card"><div class="av">{n_[0]}</div><h4>{n_}</h4><p>Industrial Engineering · Batch 2025<br>Student ID <b>{i_}</b></p></div>', unsafe_allow_html=True)


st.session_state.setdefault("page", "Home")
st.sidebar.markdown("## 📐 LINALG LAB\nAn interactive Linear Algebra laboratory")
page = st.sidebar.radio("Navigate", PAGES, key="page")
st.sidebar.caption("Group 08 · Industrial Engineering · President University")
{"Home": page_home, PAGES[1]: page_vectors, PAGES[2]: page_transform, PAGES[3]: page_shortest}[page]()
