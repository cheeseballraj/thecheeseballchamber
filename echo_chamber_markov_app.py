# streamlit_app.py
"""
Echo Chamber Markov Chain Simulator (3-State)

How to run:
1) Paste this entire file into Streamlit (Community Cloud or local).
2) Click "Run / Update Results" in the sidebar after setting inputs.

States (fixed order):
1) Discovery (The Feed)
2) Rabbit Hole (Niche Focus)
3) Echo Chamber (Reinforcement)

Two perspectives:
- Micro (individual): a single user is in exactly one state per day; transitions follow matrix P.
- Macro (population): π_n is the expected population distribution over states on day n.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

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
EDGE_DRAW_THRESHOLD = 0.001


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
    if seed_on:
        return np.random.default_rng(int(seed))
    return np.random.default_rng()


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
    df = pd.DataFrame(M, index=[f"From {s}" for s in STATE_SHORT], columns=[f"To {s}" for s in STATE_SHORT])
    df = df.applymap(lambda x: f"{float(x):.4f}")
    df.index.name = name
    return df


def _prob_paths_to_empirical(paths: np.ndarray, T: int) -> np.ndarray:
    """paths shape: (S, T+1), states as 0..2 -> returns probs shape (T+1, 3)."""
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
def compute_analytical_path(T: int, pi0_tuple: Tuple[float, float, float], P_tuple: Tuple[float, ...]) -> np.ndarray:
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
    cdfs[:, -1] = 1.0  # ensure exact 1.0 for searchsorted stability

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
    For each state i, find k in 1..K where (P^k)[i,i] > eps; take gcd over those k; then gcd across i.
    Returns period, or None if insufficient evidence within K.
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
# Plotting
# ----------------------------

def plot_line_over_time(
    T: int,
    analytic: Optional[np.ndarray],
    sim: Optional[np.ndarray],
    mode: str,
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
    day: int,
    analytic: Optional[np.ndarray],
    sim: Optional[np.ndarray],
    mode: str,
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


def plot_transition_diagram(P: np.ndarray) -> plt.Figure:
    # Fixed node positions (triangle)
    pos = {
        0: np.array([0.0, 0.0]),
        1: np.array([1.0, 0.0]),
        2: np.array([0.5, 0.85]),
    }
    fig, ax = plt.subplots()
    ax.set_title("State transition diagram (edges with p > 0.001)")
    ax.set_axis_off()

    # Draw nodes
    for i in range(3):
        x, y = pos[i]
        circ = plt.Circle((x, y), 0.10, fill=False)
        ax.add_patch(circ)
        ax.text(x, y, STATE_SHORT[i], ha="center", va="center")

    # Draw directed edges with labels
    for i in range(3):
        for j in range(3):
            p = float(P[i, j])
            if p <= EDGE_DRAW_THRESHOLD:
                continue
            xi, yi = pos[i]
            xj, yj = pos[j]

            if i == j:
                # self-loop
                ax.annotate(
                    "",
                    xy=(xi + 0.02, yi + 0.12),
                    xytext=(xi - 0.02, yi + 0.12),
                    arrowprops=dict(arrowstyle="->", lw=1.2, connectionstyle="arc3,rad=0.7"),
                )
                ax.text(xi, yi + 0.18, f"{p:.3f}", ha="center", va="center")
                continue

            # Slightly shorten arrows so they don't pierce node circles
            vec = np.array([xj - xi, yj - yi], dtype=float)
            dist = np.linalg.norm(vec) + 1e-12
            u = vec / dist
            start = np.array([xi, yi]) + u * 0.12
            end = np.array([xj, yj]) - u * 0.12

            rad = 0.15 if (i, j) in [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)] else 0.0
            if i > j:
                rad = -rad

            ax.annotate(
                "",
                xy=end,
                xytext=start,
                arrowprops=dict(arrowstyle="->", lw=1.2, connectionstyle=f"arc3,rad={rad}"),
            )

            mid = (start + end) / 2
            ax.text(mid[0], mid[1], f"{p:.3f}", ha="center", va="center")

    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.25, 1.10)
    fig.tight_layout()
    return fig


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

    # Defaults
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

    st.session_state.last_valid_params = None
    st.session_state.last_results = None
    st.session_state.initialized = True


def _read_pi0_P() -> Tuple[np.ndarray, np.ndarray]:
    pi0 = np.array([_as_float(st.session_state.get(f"pi0_{i}", 0.0)) for i in range(3)], dtype=float)
    P = np.array(
        [[_as_float(st.session_state.get(f"P_{i}_{j}", 0.0)) for j in range(3)] for i in range(3)],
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
    pi0 = PRESETS[name]["pi0"].copy()
    P = PRESETS[name]["P"].copy()
    _write_pi0_P(pi0, P)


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

st.set_page_config(page_title="Echo Chamber Markov Chain Simulator", layout="wide")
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
- **Macro (population):** **πₙ** is the expected distribution across a population on day *n* (e.g., πₙ[Echo] = 0.60 ≈ 60% expected in Echo that day).
"""
)

# Sidebar: inputs
with st.sidebar:
    st.header("1) Simulation Settings")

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
    st.header("2) Initial Distribution (π₀)")
    st.caption("π₀ is the starting probability of being in each state on day 0. It must sum to 1.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.number_input("Discovery", min_value=0.0, max_value=1.0, value=float(st.session_state["pi0_0"]), step=0.01, key="pi0_0")
    with c2:
        st.number_input("Rabbit Hole", min_value=0.0, max_value=1.0, value=float(st.session_state["pi0_1"]), step=0.01, key="pi0_1")
    with c3:
        st.number_input("Echo Chamber", min_value=0.0, max_value=1.0, value=float(st.session_state["pi0_2"]), step=0.01, key="pi0_2")

    if st.button("Normalize π₀", help="Scales values to sum to 1 while preserving proportions. If all zeros, sets uniform."):
        pi0_raw, P_raw = _read_pi0_P()
        pi0_new = _normalize_preserve_proportions(pi0_raw)
        _write_pi0_P(pi0_new, P_raw)
        st.rerun()

    st.divider()
    st.header("3) Transition Matrix (P)")
    st.caption("Row i = probabilities of moving FROM state i TO each state. Each row must sum to 1.")

    # Row 0
    st.subheader("From Discovery →")
    r0c1, r0c2, r0c3, r0b = st.columns([1, 1, 1, 1.2])
    with r0c1:
        st.number_input("To Discovery", min_value=0.0, max_value=1.0, value=float(st.session_state["P_0_0"]), step=0.01, key="P_0_0")
    with r0c2:
        st.number_input("To Rabbit Hole", min_value=0.0, max_value=1.0, value=float(st.session_state["P_0_1"]), step=0.01, key="P_0_1")
    with r0c3:
        st.number_input("To Echo Chamber", min_value=0.0, max_value=1.0, value=float(st.session_state["P_0_2"]), step=0.01, key="P_0_2")
    with r0b:
        if st.button("Normalize row (Discovery)"):
            pi0_raw, P_raw = _read_pi0_P()
            P_raw[0] = _normalize_preserve_proportions(P_raw[0])
            _write_pi0_P(pi0_raw, P_raw)
            st.rerun()

    # Row 1
    st.subheader("From Rabbit Hole →")
    r1c1, r1c2, r1c3, r1b = st.columns([1, 1, 1, 1.2])
    with r1c1:
        st.number_input("To Discovery ", min_value=0.0, max_value=1.0, value=float(st.session_state["P_1_0"]), step=0.01, key="P_1_0")
    with r1c2:
        st.number_input("To Rabbit Hole ", min_value=0.0, max_value=1.0, value=float(st.session_state["P_1_1"]), step=0.01, key="P_1_1")
    with r1c3:
        st.number_input("To Echo Chamber ", min_value=0.0, max_value=1.0, value=float(st.session_state["P_1_2"]), step=0.01, key="P_1_2")
    with r1b:
        if st.button("Normalize row (Rabbit Hole)"):
            pi0_raw, P_raw = _read_pi0_P()
            P_raw[1] = _normalize_preserve_proportions(P_raw[1])
            _write_pi0_P(pi0_raw, P_raw)
            st.rerun()

    # Row 2
    st.subheader("From Echo Chamber →")
    r2c1, r2c2, r2c3, r2b = st.columns([1, 1, 1, 1.2])
    with r2c1:
        st.number_input("To Discovery  ", min_value=0.0, max_value=1.0, value=float(st.session_state["P_2_0"]), step=0.01, key="P_2_0")
    with r2c2:
        st.number_input("To Rabbit Hole  ", min_value=0.0, max_value=1.0, value=float(st.session_state["P_2_1"]), step=0.01, key="P_2_1")
    with r2c3:
        st.number_input("To Echo Chamber  ", min_value=0.0, max_value=1.0, value=float(st.session_state["P_2_2"]), step=0.01, key="P_2_2")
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

# Friendly validation messages + run control
with st.sidebar:
    st.divider()
    st.header("Run")

    if not valid:
        st.error("Fix the issues below to enable Run:")
        for e in errors:
            st.error(e)

    run_clicked = st.button(
        "Run / Update Results",
        disabled=not valid,
        help="Runs the selected computations and updates charts. Invalid inputs disable this button.",
    )

# Selected day control (main area, but needs T)
selected_day = st.slider("Day selector (0..T)", min_value=0, max_value=int(T), value=min(10, int(T)), step=1)

# Compute (only when valid + clicked), otherwise keep last valid results visible
if run_clicked and valid:
    params_key = _tuple_params(int(T), int(S), pi0, P, bool(seed_on), int(seed))
    st.session_state.last_valid_params = params_key

    spinner_msg = "Computing results..."
    if mode in ("Monte Carlo (Micro)", "Overlay Both") and int(S) > 20000:
        spinner_msg = "Computing Monte Carlo (large S)..."

    with st.spinner(spinner_msg):
        res = _compute_results(
            T=int(T),
            S=int(S),
            pi0=pi0,
            P=P,
            mode=mode,
            selected_day=int(selected_day),
            seed_on=bool(seed_on),
            seed=int(seed),
        )
    st.session_state.last_results = res

# If inputs invalid, still show last results (safety)
res: Optional[Results] = st.session_state.get("last_results", None)

tabs = st.tabs(["Overview", "Day Snapshot", "Transition Diagram", "Diagnostics"])

# ----------------------------
# Overview tab
# ----------------------------
with tabs[0]:
    st.subheader("Overview")

    if res is None:
        st.info("Click **Run / Update Results** in the sidebar to compute and view results.")
    else:
        fig = plot_line_over_time(int(T), res.analytic, res.sim, mode)
        st.pyplot(fig, clear_figure=True)

        # Key takeaways
        cols = st.columns(3)
        with cols[0]:
            if res.analytic is not None:
                st.metric("Analytical: Echo Chamber (Day T)", f"{res.analytic[int(T), 2]:.3f}")
            else:
                st.metric("Analytical: Echo Chamber (Day T)", "—")
        with cols[1]:
            if res.sim is not None:
                st.metric("Simulated: Echo Chamber (Day T)", f"{res.sim[int(T), 2]:.3f}")
            else:
                st.metric("Simulated: Echo Chamber (Day T)", "—")
        with cols[2]:
            if res.analytic is not None and res.sim is not None:
                diff = float(res.sim[int(T), 2] - res.analytic[int(T), 2])
                st.metric("Sim − Analytic (Echo, Day T)", f"{diff:+.3f}")
            else:
                st.metric("Sim − Analytic (Echo, Day T)", "—")

        # Table + download
        st.markdown("#### πₙ over time (table)")
        df = pd.DataFrame({"Day": np.arange(int(T) + 1, dtype=int)})
        if res.analytic is not None:
            for i, s in enumerate(STATE_SHORT):
                df[f"Analytical: {s}"] = res.analytic[:, i]
        if res.sim is not None:
            for i, s in enumerate(STATE_SHORT):
                df[f"Simulated: {s}"] = res.sim[:, i]

        st.dataframe(df, use_container_width=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download results as CSV",
            data=csv_bytes,
            file_name="echo_chamber_markov_results.csv",
            mime="text/csv",
        )

# ----------------------------
# Day Snapshot tab
# ----------------------------
with tabs[1]:
    st.subheader("Day Snapshot")

    if res is None:
        st.info("Click **Run / Update Results** in the sidebar to compute and view results.")
    else:
        fig = plot_day_bar(int(selected_day), res.analytic, res.sim, mode)
        st.pyplot(fig, clear_figure=True)

        st.markdown("#### P^n (transition matrix after n steps)")
        st.caption("Row i shows the distribution after n steps given starting in state i.")
        Pn_df = _format_matrix_df(res.Pn, name=f"P^{int(selected_day)}")
        st.table(Pn_df)

# ----------------------------
# Transition Diagram tab
# ----------------------------
with tabs[2]:
    st.subheader("Transition Diagram")

    st.caption("Edges are drawn only for probabilities > 0.001 to reduce clutter.")
    fig = plot_transition_diagram(P)
    st.pyplot(fig, clear_figure=True)

# ----------------------------
# Diagnostics tab
# ----------------------------
with tabs[3]:
    st.subheader("Markov Chain Diagnostics")

    with st.expander("How these diagnostics work (simple explanation)"):
        st.markdown(
            """
- **Irreducible** means: from any state, you can eventually reach every other state (following edges where probability > 0).
- **Aperiodic** (only meaningful if irreducible) means: the chain does not get “stuck” cycling in a fixed rhythm.
  We estimate the **period** by looking for return times *k* where *(P^k)[i,i] > 0* and taking a **gcd** of those *k* values.
  A chain is **aperiodic** if the period is **1**.
"""
        )

    irr = is_irreducible(P)
    st.write(f"**Irreducible?** {'Yes' if irr else 'No'}")

    if not irr:
        st.write("**Aperiodic?** N/A (not irreducible)")
    else:
        per = period_of_chain(P, K=30, eps=1e-12)
        if per is None:
            st.write("**Aperiodic?** Could not determine within K=30 (rare for 3-state, but possible).")
        else:
            st.write(f"**Period (estimated):** {per}")
            st.write(f"**Aperiodic?** {'Yes' if per == 1 else 'No'}")

    st.markdown("#### Adjacency (edges where p > 0)")
    adj = _adjacency_from_P(P, eps=EPS_EDGE)
    adj_df = pd.DataFrame(
        {
            "From state": [STATE_SHORT[i] for i in range(3)],
            "Can move to": [", ".join(STATE_SHORT[j] for j in adj[i]) if adj[i] else "(none)" for i in range(3)],
        }
    )
    st.dataframe(adj_df, use_container_width=True)

# Footer note for invalid inputs while showing last results
if not valid and st.session_state.get("last_results", None) is not None:
    st.warning("Inputs are currently invalid, but the app is showing the last valid results. Fix sidebar errors and click Run again.")
