""" Echo Chamber Markov Chain Simulator (3-State)

How to run:
1) Put this file in a GitHub repo (e.g., app.py) + requirements.txt
2) Deploy on Streamlit Community Cloud and set "Main file path" to app.py

States (fixed order):
1) Discovery (The Feed)
2) Rabbit Hole (Niche Focus)
3) Echo Chamber (Reinforcement)

Two perspectives:
- Micro (individual): each user is in exactly one state per day; transitions follow matrix P.
- Macro (population): π_n is the expected population distribution over states on day n.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# ----------------------------
# Theme (Modern, simple)
# ----------------------------

CYBERPUNK_CSS = """
<style>
:root{
  --bg0:#070811;
  --bg1:#0b1024;
  --panel:#0c122b;
  --panel2:#0a0f22;
  --txt:#f5f6ff;
  --muted:#b4b7e6;
  --neon:#7df9ff;
  --neon2:#ff4fd8;
  --neon3:#9dff6b;
  --border:rgba(125,249,255,0.30);
  --shadow:0 0 14px rgba(0,0,0,0.7);
}

/* Use a clean sans-serif for UI text for better legibility */
html, body, [class*="css"]{
  font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
               sans-serif !important;
}

/* App background simplified slightly */
.stApp{
  background:
    radial-gradient(900px 600px at 15% 10%, rgba(255,79,216,0.09), transparent 60%),
    radial-gradient(800px 550px at 85% 20%, rgba(125,249,255,0.09), transparent 55%),
    linear-gradient(180deg, var(--bg0), var(--bg1));
  color: var(--txt);
}

/* SIDEBAR: high-contrast, simple, readable */
[data-testid="stSidebar"]{
  background: #050712;
  border-right: 1px solid rgba(125,249,255,0.25);
  box-shadow: var(--shadow);
}

/* Sidebar content container: comfortable padding and spacing */
[data-testid="stSidebar"] > div{
  padding: 1.25rem 1rem 1.5rem 1.1rem;
}

/* Sidebar headings: clear, slightly larger, strong contrast */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4{
  color: #ffffff;
  font-weight: 600;
  letter-spacing: 0.02em;
  margin-bottom: 0.4rem;
}

/* Sidebar explanatory text / captions */
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stText,
[data-testid="stSidebar"] .stCaption{
  color: #dde0ff;
  font-size: 0.92rem;
  line-height: 1.4;
}

/* Make widget labels stand out slightly from inputs */
[data-testid="stSidebar"] label{
  font-weight: 500;
  margin-bottom: 0.15rem;
}

/* Group spacing between controls for scannability */
[data-testid="stSidebar"] [data-testid="stNumberInput"],
[data-testid="stSidebar"] [data-testid="stSlider"],
[data-testid="stSidebar"] [data-testid="stRadio"],
[data-testid="stSidebar"] [data-testid="stCheckbox"]{
  margin-bottom: 0.75rem;
}

/* Inputs: stronger borders, bigger text, subtle radius */
.stNumberInput input,
.stTextInput input,
.stSelectbox div[role="combobox"],
.stSlider > div{
  border: 1px solid rgba(125,249,255,0.45) !important;
  background: rgba(10,14,30,0.95) !important;
  color: #f5f6ff !important;
  font-size: 0.95rem;
  border-radius: 8px !important;
}

/* Slider label / current value text */
.stSlider span{
  color: #dde0ff !important;
}

/* Sidebar buttons: clearer shape, less glow */
.stButton button{
  width: 100%;
  border-radius: 999px !important;
  border: 1px solid var(--border) !important;
  background: linear-gradient(180deg, rgba(125,249,255,0.18), rgba(7,8,17,0.95)) !important;
  color: #f5f6ff !important;
  font-weight: 500;
  font-size: 0.95rem;
  padding: 0.4rem 0.8rem;
  box-shadow: 0 0 0 rgba(0,0,0,0);
  transition: transform 0.12s ease-out, box-shadow 0.12s ease-out, background 0.12s ease-out;
}

.stButton button:hover{
  transform: translateY(-1px);
  box-shadow: 0 4px 14px rgba(0,0,0,0.6);
  background: linear-gradient(180deg, rgba(125,249,255,0.24), rgba(7,8,17,0.95)) !important;
}

/* Sidebar warnings / errors: simpler card look */
[data-testid="stSidebar"] [data-testid="stAlert"]{
  border-radius: 10px;
  border: 1px solid rgba(255,255,255,0.14);
  background: rgba(12,18,43,0.95);
  box-shadow: 0 0 0 rgba(0,0,0,0.4);
}

/* Global headings in main area */
h1, h2, h3, h4{
  letter-spacing: 0.03em;
  font-weight: 600;
}

/* Body text in main area */
.stMarkdown, .stText, .stCaption, .stWrite{
  color: var(--txt);
}

/* Muted text (captions) */
.stCaption, .stMarkdown small{
  color: var(--muted) !important;
}

/* Metrics: keep neon accent but readable value size */
[data-testid="stMetricValue"]{
  color: var(--neon) !important;
  font-size: 1.3rem;
}

/* Tables and dataframes: subtle border, minimal chrome */
[data-testid="stDataFrame"]{
  border: 1px solid rgba(125,249,255,0.25);
  box-shadow: 0 0 18px rgba(0,0,0,0.45);
}

/* Tabs: understated accent for active tab */
button[data-baseweb="tab"]{
  color: var(--txt) !important;
  font-size: 0.95rem;
}
button[data-baseweb="tab"][aria-selected="true"]{
  color: var(--neon) !important;
  text-shadow: none;
  border-bottom: 2px solid var(--neon);
}

/* Horizontal rules */
hr{
  border-color: rgba(125,249,255,0.28) !important;
}
</style>
"""

# ----------------------------
# Constants / labels
# ----------------------------

STATE_NAMES = [
    "Discovery (The Feed)",
    "Rabbit Hole (Niche Focus)",
    "Echo Chamber (Reinforcement)",
]
STATE_SHORT = ["Discovery", "Rabbit Hole", "Echo Chamber"]

TOL = 0.001
EPS_EDGE = 1e-12

# ----------------------------
# Utilities
# ----------------------------


def _as_float(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def _safe_gcd(a: int, b: int) -> int:
    return math.gcd(int(a), int(b))


def _normalize_preserve_proportions(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    s = float(vec.sum())
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(vec, 1.0 / len(vec), dtype=float)
    return vec / s


def _validate_prob_vector(vec: np.ndarray, name: str) -> List[str]:
    errs: List[str] = []
    if vec.shape != (3,):
        errs.append(f"{name} must have 3 values.")
        return errs
    if not np.all(np.isfinite(vec)):
        errs.append(f"{name} contains non-numeric values.")
        return errs
    if np.any(vec < -1e-12) or np.any(vec > 1 + 1e-12):
        errs.append(f"{name} values must be between 0 and 1.")
    s = float(vec.sum())
    if not (1.0 - TOL <= s <= 1.0 + TOL):
        errs.append(f"{name} must sum to 1 (tolerance ±{TOL}). Current sum = {s:.4f}.")
    return errs


def _validate_prob_matrix(P: np.ndarray, name: str = "P") -> List[str]:
    errs: List[str] = []
    if P.shape != (3, 3):
        errs.append(f"{name} must be a 3×3 matrix.")
        return errs
    if not np.all(np.isfinite(P)):
        errs.append(f"{name} contains non-numeric values.")
        return errs
    if np.any(P < -1e-12) or np.any(P > 1 + 1e-12):
        errs.append(f"All {name} entries must be between 0 and 1.")
    row_sums = P.sum(axis=1)
    for i, s in enumerate(row_sums):
        if not (1.0 - TOL <= float(s) <= 1.0 + TOL):
            errs.append(
                f"Row {i+1} (From {STATE_SHORT[i]}) must sum to 1 (±{TOL}). "
                f"Current sum = {float(s):.4f}."
            )
    return errs


def _tuple_params(T: int, S: int, pi0: np.ndarray, P: np.ndarray, seed_on: bool, seed: int) -> Tuple:
    return (
        int(T),
        int(S),
        tuple(np.round(pi0.astype(float), 12).tolist()),
        tuple(np.round(P.astype(float), 12).reshape(-1).tolist()),
        bool(seed_on),
        int(seed),
    )


def _rng(seed_on: bool, seed: int) -> np.random.Generator:
    return np.random.default_rng(int(seed)) if seed_on else np.random.default_rng()


def _mat_pow_binary(P: np.ndarray, n: int) -> np.ndarray:
    """Binary exponentiation for small 3×3 matrices."""
    if n < 0:
        raise ValueError("n must be non-negative")
    result = np.eye(3, dtype=float)
    base = P.astype(float)
    exp = int(n)
    while exp > 0:
        if exp & 1:
            result = result @ base
        base = base @ base
        exp >>= 1
    return result


def _format_matrix_df(M: np.ndarray, name: str) -> pd.DataFrame:
    df = pd.DataFrame(
        M,
        index=[f"From {s}" for s in STATE_SHORT],
        columns=[f"To {s}" for s in STATE_SHORT],
    )
    df = df.applymap(lambda x: f"{float(x):.4f}")
    df.index.name = name
    return df


def _prob_paths_to_empirical(paths: np.ndarray, T: int) -> np.ndarray:
    """paths shape: (S, T+1) -> probs shape (T+1, 3)."""
    S = paths.shape[0]
    probs = np.zeros((T + 1, 3), dtype=float)
    for t in range(T + 1):
        counts = np.bincount(paths[:, t], minlength=3)
        probs[t, :] = counts / S
    return probs


# ----------------------------
# Markov computations (cached)
# ----------------------------


@st.cache_data(show_spinner=False)
def compute_analytical_path(
    T: int, pi0_tuple: Tuple[float, float, float], P_tuple: Tuple[float, ...]
) -> np.ndarray:
    pi0 = np.array(pi0_tuple, dtype=float)
    P = np.array(P_tuple, dtype=float).reshape(3, 3)
    pis = np.zeros((T + 1, 3), dtype=float)
    pis[0] = pi0
    for t in range(T):
        pis[t + 1] = pis[t] @ P
    return pis


@st.cache_data(show_spinner=False)
def compute_p_power(P_tuple: Tuple[float, ...], n: int) -> np.ndarray:
    P = np.array(P_tuple, dtype=float).reshape(3, 3)
    return _mat_pow_binary(P, int(n))


@st.cache_data(show_spinner=False)
def compute_monte_carlo(
    T: int,
    S: int,
    pi0_tuple: Tuple[float, float, float],
    P_tuple: Tuple[float, ...],
    seed_on: bool,
    seed: int,
) -> np.ndarray:
    pi0 = np.array(pi0_tuple, dtype=float)
    P = np.array(P_tuple, dtype=float).reshape(3, 3)
    rng = _rng(seed_on, seed)

    paths = np.empty((S, T + 1), dtype=np.int8)
    paths[:, 0] = rng.choice(3, size=S, p=pi0)

    cdfs = np.cumsum(P, axis=1)
    cdfs[:, -1] = 1.0  # stability for searchsorted

    cur = paths[:, 0].copy()
    for t in range(T):
        nxt = np.empty_like(cur)
        for i in range(3):
            mask = cur == i
            if not np.any(mask):
                continue
            u = rng.random(mask.sum())
            nxt[mask] = np.searchsorted(cdfs[i], u, side="right")
        paths[:, t + 1] = nxt
        cur = nxt

    return _prob_paths_to_empirical(paths, T)


@st.cache_data(show_spinner=False)
def compute_p_powers_over_time(
    P_tuple: Tuple[float, ...],
    days: List[int],
) -> Dict[int, np.ndarray]:
    """
    Efficiently compute P^n for multiple n values, reusing powers.
    For irreducible, aperiodic chains, each row of P^n converges to the stationary distribution.[web:46][web:51]
    """
    P = np.array(P_tuple, dtype=float).reshape(3, 3)
    if not days:
        return {}
    results: Dict[int, np.ndarray] = {}
    max_day = max(days)
    Pk = np.eye(3, dtype=float)
    current_n = 0
    targets = sorted(set(days))
    for target in targets:
        while current_n < target:
            Pk = Pk @ P
            current_n += 1
        results[target] = Pk.copy()
    return results


# ----------------------------
# Diagnostics
# ----------------------------


def _adjacency_from_P(P: np.ndarray, eps: float = EPS_EDGE) -> List[List[int]]:
    adj: List[List[int]] = [[] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            if float(P[i, j]) > eps:
                adj[i].append(j)
    return adj


def _reachable(adj: List[List[int]], start: int) -> set:
    seen = set()
    stack = [start]
    while stack:
        u = stack.pop()
        if u in seen:
            continue
        seen.add(u)
        for v in adj[u]:
            if v not in seen:
                stack.append(v)
    return seen


def is_irreducible(P: np.ndarray) -> bool:
    adj = _adjacency_from_P(P)
    for s in range(3):
        if len(_reachable(adj, s)) != 3:
            return False
    return True


def period_of_chain(P: np.ndarray, K: int = 30, eps: float = 1e-12) -> Optional[int]:
    """
    For irreducible chains:
    For each i, find k in 1..K where (P^k)[i,i] > eps; gcd within i; then gcd across i.
    """
    Pk = np.eye(3, dtype=float)
    hits: List[List[int]] = [[] for _ in range(3)]

    for k in range(1, K + 1):
        Pk = Pk @ P
        for i in range(3):
            if float(Pk[i, i]) > eps:
                hits[i].append(k)

    per_all = 0
    for i in range(3):
        if not hits[i]:
            return None
        gi = hits[i][0]
        for k in hits[i][1:]:
            gi = _safe_gcd(gi, k)
        per_all = gi if per_all == 0 else _safe_gcd(per_all, gi)

    return per_all if per_all != 0 else None


# ----------------------------
# Matplotlib plots
# ----------------------------


def plot_line_over_time(
    T: int, analytic: Optional[np.ndarray], sim: Optional[np.ndarray], mode: str
) -> plt.Figure:
    x = np.arange(T + 1)
    fig, ax = plt.subplots()

    if mode in ("Analytical (Macro)", "Overlay Both") and analytic is not None:
        for i in range(3):
            ax.plot(x, analytic[:, i], label=f"{STATE_SHORT[i]} (Analytical)")

    if mode in ("Monte Carlo (Micro)", "Overlay Both") and sim is not None:
        for i in range(3):
            ax.plot(x, sim[:, i], linestyle="--", label=f"{STATE_SHORT[i]} (Simulated)")

    ax.set_title("State probability over time")
    ax.set_xlabel("Day")
    ax.set_ylabel("Probability")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_day_bar(
    day: int, analytic: Optional[np.ndarray], sim: Optional[np.ndarray], mode: str
) -> plt.Figure:
    fig, ax = plt.subplots()
    idx = np.arange(3)

    if mode == "Overlay Both" and analytic is not None and sim is not None:
        width = 0.38
        ax.bar(idx - width / 2, analytic[day], width=width, label="Analytical")
        ax.bar(idx + width / 2, sim[day], width=width, label="Simulated")
        ax.set_xticks(idx)
        ax.set_xticklabels(STATE_SHORT, rotation=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        ax.set_title(f"Day {day} distribution (Analytical vs Simulated)")
        ax.legend()
    else:
        y = None
        label = ""
        if mode == "Analytical (Macro)" and analytic is not None:
            y = analytic[day]
            label = "Analytical"
        if mode == "Monte Carlo (Micro)" and sim is not None:
            y = sim[day]
            label = "Simulated"
        if y is None:
            y = np.zeros(3, dtype=float)
            label = "No results"
        ax.bar(idx, y, label=label)
        ax.set_xticks(idx)
        ax.set_xticklabels(STATE_SHORT, rotation=0)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Probability")
        ax.set_title(f"Day {day} distribution ({label})")
        ax.legend()

    fig.tight_layout()
    return fig


# ----------------------------
# Interactive transition diagram (SVG + JS)
# ----------------------------


def build_transition_edges(P: np.ndarray, threshold: float) -> List[dict]:
    edges: List[dict] = []
    for i in range(3):
        for j in range(3):
            p = float(P[i, j])
            if p > threshold:
                edges.append({"i": i, "j": j, "p": p})
    return edges


def render_interactive_diagram_html(P: np.ndarray, threshold: float, speed: float, play: bool) -> str:
    nodes = [
        {"id": 0, "label": "Discovery", "x": 140, "y": 220},
        {"id": 1, "label": "Rabbit Hole", "x": 520, "y": 220},
        {"id": 2, "label": "Echo Chamber", "x": 330, "y": 70},
    ]
    edges = build_transition_edges(P, threshold)
    payload = {
        "nodes": nodes,
        "edges": edges,
        "speed": float(speed),
        "play": bool(play),
    }
    data_json = json.dumps(payload)

    html = """
<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<style>
body {
  margin: 0;
  background: transparent;
  color: #e6e7ff;
}
.wrap {
  border: 1px solid rgba(125,249,255,0.18);
  border-radius: 14px;
  background: rgba(12,18,43,0.55);
  box-shadow: 0 0 18px rgba(125,249,255,0.10);
  padding: 10px;
}
svg {
  width: 100%;
  height: 420px;
  display: block;
}
.node {
  cursor: pointer;
  filter: drop-shadow(0 0 10px rgba(125,249,255,0.18));
}
.node circle {
  fill: rgba(10,15,34,0.9);
  stroke: rgba(125,249,255,0.55);
  stroke-width: 2;
}
.node text {
  font: 12px ui-monospace, Menlo, Consolas, monospace;
  fill: #e6e7ff;
}
.edge {
  stroke: rgba(125,249,255,0.35);
  stroke-width: 2;
  fill: none;
  transition: stroke 120ms ease-in-out, stroke-width 120ms ease-in-out;
}
.edge.hot {
  stroke: rgba(255,79,216,0.65);
  stroke-width: 3.2;
}
.label {
  font: 12px ui-monospace, Menlo, Consolas, monospace;
  fill: rgba(230,231,255,0.95);
  paint-order: stroke;
  stroke: rgba(7,8,17,0.8);
  stroke-width: 4px;
}
.particle {
  fill: rgba(157,255,107,0.85);
  filter: drop-shadow(0 0 8px rgba(157,255,107,0.25));
}
.tooltip {
  position: absolute;
  pointer-events: none;
  background: rgba(10,15,34,0.95);
  border: 1px solid rgba(125,249,255,0.22);
  border-radius: 10px;
  padding: 8px 10px;
  font: 12px ui-monospace, Menlo, Consolas, monospace;
  color: #e6e7ff;
  box-shadow: 0 0 18px rgba(125,249,255,0.12);
  opacity: 0;
  transition: opacity 120ms ease-in-out;
  z-index: 9999;
  max-width: 280px;
}
.hint {
  margin: 8px 2px 0;
  font: 12px ui-monospace, Menlo, Consolas, monospace;
  color: rgba(168,171,221,0.95);
}
</style>
</head>
<body>
<div class="wrap">
  <div id="tooltip" class="tooltip"></div>
  <svg id="svg" viewBox="0 0 660 420" aria-label="Interactive Markov chain diagram">
    <defs>
      <marker id="arrow" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto" markerUnits="strokeWidth">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(125,249,255,0.55)"></path>
      </marker>
      <marker id="arrowHot" markerWidth="10" markerHeight="10" refX="9" refY="5" orient="auto" markerUnits="strokeWidth">
        <path d="M 0 0 L 10 5 L 0 10 z" fill="rgba(255,79,216,0.70)"></path>
      </marker>
    </defs>
    <g id="edges"></g>
    <g id="labels"></g>
    <g id="particles"></g>
    <g id="nodes"></g>
  </svg>
  <div class="hint">Hover nodes/edges. Green particles indicate flow along transitions (rate ∝ probability).</div>
</div>
<script>
const DATA = __DATA_JSON__;

const svg = document.getElementById("svg");
const edgesG = document.getElementById("edges");
const labelsG = document.getElementById("labels");
const nodesG = document.getElementById("nodes");
const particlesG = document.getElementById("particles");
const tip = document.getElementById("tooltip");
const R_NODE = 34;
const EDGE_PAD = 40;

function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }

function showTip(html, x, y) {
  tip.innerHTML = html;
  tip.style.left = (x + 12) + "px";
  tip.style.top = (y + 12) + "px";
  tip.style.opacity = 1;
}
function hideTip() { tip.style.opacity = 0; }

function nodeById(id) { return DATA.nodes.find(n => n.id === id); }

function pathForEdge(i, j) {
  const a = nodeById(i);
  const b = nodeById(j);
  if (i === j) {
    const x = a.x, y = a.y;
    return `M ${x - 12} ${y - R_NODE} C ${x - 60} ${y - 70}, ${x + 60} ${y - 70}, ${x + 12} ${y - R_NODE}`;
  }
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const mx = (a.x + b.x) / 2;
  const my = (a.y + b.y) / 2;
  const len = Math.hypot(dx, dy) || 1;
  const px = -dy / len;
  const py = dx / len;
  const sign = (i < j) ? 1 : -1;
  const curve = 55 * sign;
  const ux = dx / len;
  const uy = dy / len;
  const sx = a.x + ux * EDGE_PAD;
  const sy = a.y + uy * EDGE_PAD;
  const ex = b.x - ux * EDGE_PAD;
  const ey = b.y - uy * EDGE_PAD;
  const cx = mx + px * curve;
  const cy = my + py * curve;
  return `M ${sx} ${sy} Q ${cx} ${cy} ${ex} ${ey}`;
}

function pathMidpoint(d) {
  const temp = document.createElementNS("http://www.w3.org/2000/svg", "path");
  temp.setAttribute("d", d);
  const len = temp.getTotalLength();
  const p = temp.getPointAtLength(len * 0.52);
  return {x: p.x, y: p.y};
}

function clearAll() {
  edgesG.innerHTML = "";
  labelsG.innerHTML = "";
  nodesG.innerHTML = "";
  particlesG.innerHTML = "";
}

function render() {
  clearAll();

  // Nodes
  for (const n of DATA.nodes) {
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", "node");
    g.setAttribute("data-node", n.id);
    const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    c.setAttribute("cx", n.x);
    c.setAttribute("cy", n.y);
    c.setAttribute("r", R_NODE);
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", n.x);
    t.setAttribute("y", n.y + 4);
    t.setAttribute("text-anchor", "middle");
    t.textContent = n.label;
    g.appendChild(c);
    g.appendChild(t);
    nodesG.appendChild(g);
    g.addEventListener("mousemove", (e) => {
      showTip(`<b>${n.label}</b><br/>State index: ${n.id}`, e.clientX, e.clientY);
    });
    g.addEventListener("mouseleave", hideTip);
  }

  // Edges + labels
  const edgePaths = [];
  for (const ed of DATA.edges) {
    const d = pathForEdge(ed.i, ed.j);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    path.setAttribute("class", "edge");
    path.setAttribute("marker-end", "url(#arrow)");
    path.setAttribute("data-i", ed.i);
    path.setAttribute("data-j", ed.j);
    path.setAttribute("data-p", ed.p.toFixed(6));
    edgesG.appendChild(path);

    const mid = pathMidpoint(d);
    const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
    label.setAttribute("class", "label");
    label.setAttribute("x", mid.x);
    label.setAttribute("y", mid.y - 6);
    label.setAttribute("text-anchor", "middle");
    label.textContent = ed.p.toFixed(3);
    labelsG.appendChild(label);

    path.addEventListener("mousemove", (e) => {
      path.classList.add("hot");
      path.setAttribute("marker-end", "url(#arrowHot)");
      const from = DATA.nodes.find(n => n.id === ed.i).label;
      const to = DATA.nodes.find(n => n.id === ed.j).label;
      showTip(`<b>${from} → ${to}</b><br/>p = ${ed.p.toFixed(4)}`, e.clientX, e.clientY);
    });
    path.addEventListener("mouseleave", () => {
      path.classList.remove("hot");
      path.setAttribute("marker-end", "url(#arrow)");
      hideTip();
    });

    edgePaths.push({ed, d});
  }

  // Particles
  for (let k = 0; k < edgePaths.length; k++) {
    const {ed, d} = edgePaths[k];
    const p = ed.p;
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "transparent");
    path.setAttribute("id", "path_" + k);
    particlesG.appendChild(path);

    const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("r", 5.0);
    dot.setAttribute("class", "particle");
    dot.setAttribute("data-k", k);
    particlesG.appendChild(dot);
    dot._path = path;
    dot._phase = Math.random();
    dot._speed = DATA.speed;
    dot._p = p;
  }

  animate();
}

let lastTs = null;
function animate(ts) {
  if (!DATA.play) return;
  if (lastTs === null) lastTs = ts;
  const dt = Math.min(0.05, ((ts - lastTs) / 1000) || 0.016);
  lastTs = ts;

  const dots = particlesG.querySelectorAll("circle.particle");
  for (const dot of dots) {
    const path = dot._path;
    const len = path.getTotalLength();
    const rate = clamp(dot._p * 2.2, 0.15, 2.0);
    dot._phase = (dot._phase + dt * dot._speed * rate) % 1.0;
    const pt = path.getPointAtLength(len * dot._phase);
    dot.setAttribute("cx", pt.x);
    dot.setAttribute("cy", pt.y);
    dot.setAttribute("opacity", clamp(0.25 + dot._p * 0.9, 0.25, 1.0));
  }
  window.requestAnimationFrame(animate);
}

render();
</script>
</body>
</html>
"""
    return html.replace("__DATA_JSON__", data_json)


# ----------------------------
# Presets
# ----------------------------

PRESETS: Dict[str, Dict[str, np.ndarray]] = {
    "Ergodic / Convergence": {
        "pi0": np.array([0.60, 0.25, 0.15], dtype=float),
        "P": np.array(
            [
                [0.70, 0.25, 0.05],
                [0.20, 0.65, 0.15],
                [0.10, 0.25, 0.65],
            ],
            dtype=float,
        ),
    },
    "Absorbing Echo Chamber": {
        "pi0": np.array([0.60, 0.25, 0.15], dtype=float),
        "P": np.array(
            [
                [0.70, 0.25, 0.05],
                [0.20, 0.60, 0.20],
                [0.00, 0.00, 1.00],
            ],
            dtype=float,
        ),
    },
    "Sticky Echo Chamber": {
        "pi0": np.array([0.60, 0.25, 0.15], dtype=float),
        "P": np.array(
            [
                [0.75, 0.20, 0.05],
                [0.20, 0.70, 0.10],
                [0.02, 0.03, 0.95],
            ],
            dtype=float,
        ),
    },
}


# ----------------------------
# Session state helpers
# ----------------------------


def _init_state():
    if "initialized" in st.session_state:
        return
    st.session_state.T = 60
    st.session_state.S = 5000
    st.session_state.seed_on = False
    st.session_state.seed = 123

    default_pi0 = PRESETS["Ergodic / Convergence"]["pi0"]
    default_P = PRESETS["Ergodic / Convergence"]["P"]

    for i in range(3):
        st.session_state[f"pi0_{i}"] = float(default_pi0[i])
    for i in range(3):
        for j in range(3):
            st.session_state[f"P_{i}_{j}"] = float(default_P[i, j])

    st.session_state.last_results = None
    st.session_state.initialized = True


def _read_pi0_P() -> Tuple[np.ndarray, np.ndarray]:
    pi0 = np.array(
        [_as_float(st.session_state.get(f"pi0_{i}", 0.0)) for i in range(3)],
        dtype=float,
    )
    P = np.array(
        [
            [
                _as_float(st.session_state.get(f"P_{i}_{j}", 0.0))
                for j in range(3)
            ]
            for i in range(3)
        ],
        dtype=float,
    )
    return pi0, P


def _write_pi0_P(pi0: np.ndarray, P: np.ndarray):
    for i in range(3):
        st.session_state[f"pi0_{i}"] = float(pi0[i])
    for i in range(3):
        for j in range(3):
            st.session_state[f"P_{i}_{j}"] = float(P[i, j])


def _apply_preset(name: str):
    _write_pi0_P(
        PRESETS[name]["pi0"].copy(),
        PRESETS[name]["P"].copy(),
    )


@dataclass(frozen=True)
class Results:
    analytic: Optional[np.ndarray]
    sim: Optional[np.ndarray]
    Pn: np.ndarray
    diag_irreducible: bool
    diag_aperiodic: Optional[bool]
    diag_period: Optional[int]


def _compute_results(
    T: int,
    S: int,
    pi0: np.ndarray,
    P: np.ndarray,
    mode: str,
    selected_day: int,
    seed_on: bool,
    seed: int,
) -> Results:
    P_tuple = tuple(np.round(P.astype(float), 12).reshape(-1).tolist())
    pi0_tuple = tuple(np.round(pi0.astype(float), 12).tolist())
    analytic = None
    sim = None

    if mode in ("Analytical (Macro)", "Overlay Both"):
        analytic = compute_analytical_path(T, pi0_tuple, P_tuple)
    if mode in ("Monte Carlo (Micro)", "Overlay Both"):
        sim = compute_monte_carlo(T, S, pi0_tuple, P_tuple, seed_on, seed)

    Pn = compute_p_power(P_tuple, selected_day)

    irr = is_irreducible(P)
    if not irr:
        ap = None
        per = None
    else:
        per = period_of_chain(P, K=30, eps=1e-12)
        ap = (per == 1) if per is not None else None

    return Results(
        analytic=analytic,
        sim=sim,
        Pn=Pn,
        diag_irreducible=irr,
        diag_aperiodic=ap,
        diag_period=per,
    )


# ----------------------------
# App
# ----------------------------

st.set_page_config(
    page_title="Echo Chamber Markov Chain Simulator",
    layout="wide",
)

st.markdown(CYBERPUNK_CSS, unsafe_allow_html=True)
_init_state()

st.title("Echo Chamber Markov Chain Simulator")
st.markdown(
    """
This app simulates a **3-state Markov chain** that models how someone’s content experience can drift into an **echo chamber**.

**States (fixed):**
1) **Discovery (The Feed)** — diverse exposure  
2) **Rabbit Hole (Niche Focus)** — deep dive into a niche  
3) **Echo Chamber (Reinforcement)** — content that confirms existing beliefs  

**Micro vs Macro**  
- **Micro (individual):** each person is in exactly one state per day; transitions follow **P**.  
- **Macro (population):** **πₙ** is the expected distribution across a population on day *n*.
"""
)

# Sidebar: inputs
with st.sidebar:
    st.header("1) Simulation settings")
    T = st.number_input(
        "Time steps T (days)",
        min_value=1,
        max_value=365,
        value=int(st.session_state.T),
        step=1,
        help="Number of days to simulate (0..T).",
        key="T",
    )
    S = st.number_input(
        "Simulations S (Monte Carlo runs)",
        min_value=1,
        max_value=50000,
        value=int(st.session_state.S),
        step=100,
        help="Number of independent simulated users (micro runs).",
        key="S",
    )
    mode = st.radio(
        "Computation mode",
        options=["Overlay Both", "Analytical (Macro)", "Monte Carlo (Micro)"],
        index=0,
        help="Overlay Both compares expected (macro) vs simulated (micro).",
    )
    seed_on = st.checkbox(
        "Set random seed (reproducible Monte Carlo)",
        value=bool(st.session_state.seed_on),
        key="seed_on",
        help="If enabled, Monte Carlo results are repeatable for the same seed.",
    )
    seed = st.number_input(
        "Seed",
        min_value=0,
        max_value=2_147_483_647,
        value=int(st.session_state.seed),
        step=1,
        disabled=not seed_on,
        key="seed",
    )

    if S > 20000:
        st.warning("Large S can be slower. Consider ≤ 20,000 unless you need extra precision.")
    if int(S) * int(T) > 12_000_000:
        st.warning("This run is quite large (S×T). If it feels slow, reduce S or T.")

    st.divider()

    st.header("2) Initial distribution (π₀)")
    st.caption("π₀ is the starting probability of being in each state on day 0. It must sum to 1.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input(
            "Discovery",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["pi0_0"]),
            step=0.01,
            key="pi0_0",
        )
    with c2:
        st.number_input(
            "Rabbit Hole",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["pi0_1"]),
            step=0.01,
            key="pi0_1",
        )
    with c3:
        st.number_input(
            "Echo Chamber",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["pi0_2"]),
            step=0.01,
            key="pi0_2",
        )

    if st.button(
        "Normalize π₀",
        help="Scales values to sum to 1 while preserving proportions. If all zeros, sets uniform.",
    ):
        pi0_raw, P_raw = _read_pi0_P()
        _write_pi0_P(_normalize_preserve_proportions(pi0_raw), P_raw)
        st.rerun()

    st.divider()

    st.header("3) Transition matrix (P)")
    st.caption("Row i = probabilities of moving FROM state i TO each state. Each row must sum to 1.")

    st.subheader("From Discovery →")
    r0c1, r0c2, r0c3, r0b = st.columns([1, 1, 1, 1.2])
    with r0c1:
        st.number_input(
            "To Discovery",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_0_0"]),
            step=0.01,
            key="P_0_0",
        )
    with r0c2:
        st.number_input(
            "To Rabbit Hole",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_0_1"]),
            step=0.01,
            key="P_0_1",
        )
    with r0c3:
        st.number_input(
            "To Echo Chamber",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_0_2"]),
            step=0.01,
            key="P_0_2",
        )
    with r0b:
        if st.button("Normalize row (Discovery)"):
            pi0_raw, P_raw = _read_pi0_P()
            P_raw[0] = _normalize_preserve_proportions(P_raw[0])
            _write_pi0_P(pi0_raw, P_raw)
            st.rerun()

    st.subheader("From Rabbit Hole →")
    r1c1, r1c2, r1c3, r1b = st.columns([1, 1, 1, 1.2])
    with r1c1:
        st.number_input(
            "To Discovery ",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_1_0"]),
            step=0.01,
            key="P_1_0",
        )
    with r1c2:
        st.number_input(
            "To Rabbit Hole ",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_1_1"]),
            step=0.01,
            key="P_1_1",
        )
    with r1c3:
        st.number_input(
            "To Echo Chamber ",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_1_2"]),
            step=0.01,
            key="P_1_2",
        )
    with r1b:
        if st.button("Normalize row (Rabbit Hole)"):
            pi0_raw, P_raw = _read_pi0_P()
            P_raw[1] = _normalize_preserve_proportions(P_raw[1])
            _write_pi0_P(pi0_raw, P_raw)
            st.rerun()

    st.subheader("From Echo Chamber →")
    r2c1, r2c2, r2c3, r2b = st.columns([1, 1, 1, 1.2])
    with r2c1:
        st.number_input(
            "To Discovery ",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_2_0"]),
            step=0.01,
            key="P_2_0",
        )
    with r2c2:
        st.number_input(
            "To Rabbit Hole ",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_2_1"]),
            step=0.01,
            key="P_2_1",
        )
    with r2c3:
        st.number_input(
            "To Echo Chamber ",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state["P_2_2"]),
            step=0.01,
            key="P_2_2",
        )
    with r2b:
        if st.button("Normalize row (Echo Chamber)"):
            pi0_raw, P_raw = _read_pi0_P()
            P_raw[2] = _normalize_preserve_proportions(P_raw[2])
            _write_pi0_P(pi0_raw, P_raw)
            st.rerun()

    st.divider()
    st.header("Presets")
    p1, p2, p3 = st.columns(3)
    with p1:
        if st.button("Ergodic / Convergence"):
            _apply_preset("Ergodic / Convergence")
            st.rerun()
    with p2:
        if st.button("Absorbing Echo Chamber"):
            _apply_preset("Absorbing Echo Chamber")
            st.rerun()
    with p3:
        if st.button("Sticky Echo Chamber"):
            _apply_preset("Sticky Echo Chamber")
            st.rerun()

# Read and validate current inputs
pi0, P = _read_pi0_P()
errors: List[str] = []
errors += _validate_prob_vector(pi0, "π₀")
errors += _validate_prob_matrix(P, "P")
valid = len(errors) == 0

with st.sidebar:
    st.divider()
    st.header("Run")
    if not valid:
        st.error("Fix the issues below to enable Run:")
        for e in errors:
            st.error(e)
    run_clicked = st.button(
        "Run / Update results",
        disabled=not valid,
        help="Runs the selected computations and updates charts. Invalid inputs disable this button.",
    )
    selected_day = st.slider(
        "Day selector (0..T)",
        min_value=0,
        max_value=int(T),
        value=min(10, int(T)),
        step=1,
    )

if run_clicked and valid:
    with st.spinner("Computing results..."):
        st.session_state.last_results = _compute_results(
            T=int(T),
            S=int(S),
            pi0=pi0,
            P=P,
            mode=mode,
            selected_day=int(selected_day),
            seed_on=bool(seed_on),
            seed=int(seed),
        )

res: Optional[Results] = st.session_state.get("last_results", None)

tabs = st.tabs(["Overview", "Day snapshot", "Transition diagram", "Diagnostics"])

# Overview
with tabs[0]:
    st.subheader("Overview")
    if res is None:
        st.info("Click **Run / Update results** in the sidebar to compute and view results.")
    else:
        st.pyplot(
            plot_line_over_time(int(T), res.analytic, res.sim, mode),
            clear_figure=True,
        )
        cols = st.columns(3)
        with cols[0]:
            st.metric(
                "Analytical: Echo Chamber (Day T)",
                f"{res.analytic[int(T), 2]:.3f}" if res.analytic is not None else "—",
            )
        with cols[1]:
            st.metric(
                "Simulated: Echo Chamber (Day T)",
                f"{res.sim[int(T), 2]:.3f}" if res.sim is not None else "—",
            )
        with cols[2]:
            if res.analytic is not None and res.sim is not None:
                diff = float(res.sim[int(T), 2] - res.analytic[int(T), 2])
                st.metric("Sim − analytic (Echo, Day T)", f"{diff:+.3f}")
            else:
                st.metric("Sim − analytic (Echo, Day T)", "—")

        st.markdown("#### πₙ over time (table)")
        df = pd.DataFrame({"Day": np.arange(int(T) + 1, dtype=int)})
        if res.analytic is not None:
            for i, s in enumerate(STATE_SHORT):
                df[f"Analytical: {s}"] = res.analytic[:, i]
        if res.sim is not None:
            for i, s in enumerate(STATE_SHORT):
                df[f"Simulated: {s}"] = res.sim[:, i]
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "Download results as CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="echo_chamber_markov_results.csv",
            mime="text/csv",
        )

        # ---- NEW: P^n over time table ----
        P_tuple = tuple(np.round(P.astype(float), 12).reshape(-1).tolist())
        pn_days = [0, 1, 2, 5, 10, 20, int(T)]
        pn_days = sorted(set(d for d in pn_days if 0 <= d <= int(T)))
        p_powers = compute_p_powers_over_time(P_tuple, pn_days)

        rows = []
        for n in pn_days:
            M = p_powers[n]
            for i, from_state in enumerate(STATE_SHORT):
                for j, to_state in enumerate(STATE_SHORT):
                    rows.append(
                        {
                            "n (days)": n,
                            "From": from_state,
                            "To": to_state,
                            "P^n(i→j)": M[i, j],
                        }
                    )

        df_pn_long = pd.DataFrame(rows)
        st.markdown("#### Powers of P over time (Pⁿ)")
        st.caption(
            "For an irreducible, aperiodic Markov chain, each row of Pⁿ converges to the same stationary distribution as n grows.[web:46][web:51]"
        )
        st.dataframe(df_pn_long, use_container_width=True)

        st.markdown("#### Row-wise view of Pⁿ (rows converging to stationary distribution)")
        df_row_view = (
            df_pn_long.pivot_table(
                index=["n (days)", "From"],
                columns="To",
                values="P^n(i→j)",
            )
            .reset_index()
        )
        st.dataframe(df_row_view, use_container_width=True)

# Day Snapshot
with tabs[1]:
    st.subheader("Day snapshot")
    if res is None:
        st.info("Click **Run / Update results** in the sidebar to compute and view results.")
    else:
        st.pyplot(
            plot_day_bar(int(selected_day), res.analytic, res.sim, mode),
            clear_figure=True,
        )
        st.markdown("#### Pⁿ (transition matrix after n steps)")
        st.caption("Row i shows the distribution after n steps given starting in state i.")
        st.table(_format_matrix_df(res.Pn, name=f"P^{int(selected_day)}"))

# Transition Diagram
with tabs[2]:
    st.subheader("Transition diagram (interactive)")
    left, right = st.columns([1.15, 1.0])
    with left:
        st.caption(
            "This diagram updates instantly with P. Particles animate along edges; rate is proportional to probability."
        )
    with right:
        play = st.toggle(
            "Animate flow",
            value=True,
            help="Turn on/off the real-time transition flow animation.",
        )
        speed = st.slider(
            "Animation speed",
            min_value=0.2,
            max_value=3.0,
            value=1.0,
            step=0.1,
        )
        threshold = st.slider(
            "Hide edges below probability",
            min_value=0.0,
            max_value=0.05,
            value=0.001,
            step=0.001,
            help="Increases clarity by removing tiny edges from the diagram.",
        )
    html = render_interactive_diagram_html(
        P,
        threshold=float(threshold),
        speed=float(speed),
        play=bool(play),
    )
    st.components.v1.html(html, height=460, scrolling=False)

# Diagnostics
with tabs[3]:
    st.subheader("Markov chain diagnostics")
    with st.expander("How these diagnostics work (simple explanation)"):
        st.markdown(
            """
- **Irreducible**: from any state, you can eventually reach every other state (following edges where probability > 0).
- **Aperiodic** (only meaningful if irreducible): the chain does not get stuck cycling in a fixed rhythm.

We estimate the **period** by checking return times *k* where *(P^k)[i,i] > 0* and taking a gcd. Aperiodic iff period = 1.[web:48][web:57]
"""
        )

    irr = is_irreducible(P)
    st.write(f"**Irreducible?** {'Yes' if irr else 'No'}")
    if not irr:
        st.write("**Aperiodic?** N/A (not irreducible)")
    else:
        per = period_of_chain(P, K=30, eps=1e-12)
        if per is None:
            st.write(
                "**Aperiodic?** Could not determine within K=30 (rare for 3-state, but possible)."
            )
        else:
            st.write(f"**Period (estimated):** {per}")
            st.write(f"**Aperiodic?** {'Yes' if per == 1 else 'No'}")

    st.markdown("#### Adjacency (edges where p > 0)")
    adj = _adjacency_from_P(P, eps=EPS_EDGE)
    st.dataframe(
        pd.DataFrame(
            {
                "From state": [STATE_SHORT[i] for i in range(3)],
                "Can move to": [
                    ", ".join(STATE_SHORT[j] for j in adj[i]) if adj[i] else "(none)"
                    for i in range(3)
                ],
            }
        ),
        use_container_width=True,
    )

if not valid and st.session_state.get("last_results", None) is not None:
    st.warning(
        "Inputs are currently invalid, but the app is showing the last valid results. Fix sidebar errors and click Run again."
    )




