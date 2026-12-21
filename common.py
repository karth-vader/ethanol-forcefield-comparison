# ============================================================
# common.py
#
# Shared setup for the three-way force-field competition: classical
# analytical FF vs. descriptor-based (Behler-Parrinello) NN vs. NequIP
# (E(3)-equivariant GNN). All paths are absolute (derived from
# __file__), so these scripts work regardless of the caller's cwd.
#
# The DFT ground truth is rMD17 ethanol, official split "01", in
# data/ethanol_test.npz: 1000 held-out configurations with energies and
# forces. The same 1000 rows score all three models, which is the whole
# point -- NequIP's own training run tests on a different internal
# random split, so re-evaluating it here is what makes the comparison
# apples-to-apples rather than close enough.
# ============================================================

import pathlib

import numpy as np
import jax.numpy as jnp

HERE = pathlib.Path(__file__).parent.resolve()
DATA_DIR = HERE / "data"
WEIGHTS_DIR = HERE / "weights"
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

import analytical_ff as aff          # noqa: E402
import bp_descriptors as bpd         # noqa: E402


# ------------------------------------------------------------
# 1. DFT ground truth: the official 1000-config held-out test split.
# ------------------------------------------------------------
_test = np.load(DATA_DIR / "ethanol_test.npz")
_baseline = np.load(DATA_DIR / "ethanol_baseline.npz")

TEST_COORDS = _test["coords"]                 # (1000, 9, 3) Angstrom
TEST_FORCES = _test["forces"]                 # (1000, 9, 3) kcal/mol/Angstrom
TEST_ENERGY_RAW = _test["energies_raw"]       # (1000,) kcal/mol, absolute DFT energy
TEST_ENERGY_TARGET = _test["energies_target"]  # (1000,) baseline-subtracted residual

Z_ATOMS = _baseline["nuclear_charges"].astype(np.float64)   # [6,6,8,1,1,1,1,1,1]
N_ATOMS = len(Z_ATOMS)
E_BASELINE_CONST = float(_baseline["E_baseline_const"])

Z_TO_SYMBOL = {1: "H", 6: "C", 8: "O"}
MASS = {"H": 1.008, "C": 12.011, "O": 15.999}
ATOM_SYMBOLS = [Z_TO_SYMBOL[int(z)] for z in Z_ATOMS]
MASSES_NP = np.array([MASS[s] for s in ATOM_SYMBOLS])   # (9,) amu
MASSES = jnp.array(MASSES_NP)

r0_np = TEST_COORDS[0]     # a real DFT geometry, used as the MD starting point
r0 = jnp.array(r0_np)


# ------------------------------------------------------------
# 2. Bonded topology, detected from geometry (identical logic/params
#    to the parent project's ethanol_setup.py, so the FF here is
#    the exact same model, just re-derived without a cwd dependency).
# ------------------------------------------------------------
BOND_PARAMS = {
    frozenset(["H", "O"]): [0.9611, 74000.0],
    frozenset(["C", "H"]): [1.0900, 60000.0],
    frozenset(["C", "C"]): [1.5300, 50000.0],
    frozenset(["C", "O"]): [1.4100, 45000.0],
}
ANGLE_PARAMS = {
    ("H", "C", "H"): [109.50 * np.pi / 180, 15200.0],
    ("H", "C", "C"): [110.70 * np.pi / 180, 18700.0],
    ("C", "C", "O"): [109.50 * np.pi / 180, 20000.0],
    ("H", "C", "O"): [109.50 * np.pi / 180, 18700.0],
    ("C", "O", "H"): [108.50 * np.pi / 180, 15000.0],
}

_dist0 = np.linalg.norm(r0_np[:, None, :] - r0_np[None, :, :], axis=-1)
BOND_LIST = []
for i in range(N_ATOMS):
    for j in range(i + 1, N_ATOMS):
        pair_type = frozenset([ATOM_SYMBOLS[i], ATOM_SYMBOLS[j]])
        if pair_type not in BOND_PARAMS:
            continue
        r_eq_typical = BOND_PARAMS[pair_type][0]
        if _dist0[i, j] < 1.3 * r_eq_typical:
            BOND_LIST.append((i, j))

_adjacency = {i: [] for i in range(N_ATOMS)}
for i, j in BOND_LIST:
    _adjacency[i].append(j)
    _adjacency[j].append(i)

ANGLE_LIST = []
for vertex, neighbors in _adjacency.items():
    for a_idx in range(len(neighbors)):
        for b_idx in range(a_idx + 1, len(neighbors)):
            ANGLE_LIST.append((neighbors[a_idx], vertex, neighbors[b_idx]))

_b_i = jnp.array([b[0] for b in BOND_LIST], dtype=jnp.int32)
_b_j = jnp.array([b[1] for b in BOND_LIST], dtype=jnp.int32)
_b_r0, _b_K = [], []
for i, j in BOND_LIST:
    r_eq, K = BOND_PARAMS[frozenset([ATOM_SYMBOLS[i], ATOM_SYMBOLS[j]])]
    _b_r0.append(r_eq)
    _b_K.append(K)
B_I, B_J = _b_i, _b_j
B_R0, B_K = jnp.array(_b_r0), jnp.array(_b_K)

_a1, _a2, _a3, _a_th0, _a_K = [], [], [], [], []
for i, v, k in ANGLE_LIST:
    t1, t2, t3 = ATOM_SYMBOLS[i], ATOM_SYMBOLS[v], ATOM_SYMBOLS[k]
    p = ANGLE_PARAMS.get((t1, t2, t3)) or ANGLE_PARAMS.get((t3, t2, t1))
    if p is None:
        continue
    _a1.append(i); _a2.append(v); _a3.append(k)
    _a_th0.append(p[0]); _a_K.append(p[1])
A_1, A_2, A_3 = jnp.array(_a1, dtype=jnp.int32), jnp.array(_a2, dtype=jnp.int32), jnp.array(_a3, dtype=jnp.int32)
A_TH0, A_K = jnp.array(_a_th0), jnp.array(_a_K)


# ------------------------------------------------------------
# 3. Unit conversion. The analytical FF's bond/angle force constants
#    are NOT in kcal/mol -- they're in an ad hoc "already MD-ready"
#    unit where dividing force by mass gives Angstrom/ps^2 directly
#    with no extra scale factor.
#    NOTE: ff_models.analytical_forces divides by CONV, so what it hands
#    back is already kcal/mol/Angstrom. An MD driver using those forces
#    must pass accel_scale=CONV and kb=KB_KCAL, not accel_scale=1.0 and
#    kb=KB_ANALYTICAL. Getting that wrong is the bug described in the README. CONV converts that native unit down to real
#    kcal/mol / kcal/mol/Angstrom so it's comparable to DFT:
#        E_kcal = E_analytical_raw / CONV
#        F_kcal = F_analytical_raw / CONV
#    (Verified self-consistently: KB_ANALYTICAL / KB_KCAL == CONV.)
# ------------------------------------------------------------
CONV = 418.4
KB_KCAL = 0.0019872042586042064
KB_ANALYTICAL = 0.8314459920816467
assert abs(KB_ANALYTICAL / KB_KCAL - CONV) < 0.5

dt = 0.0001   # ps (0.1 fs), the timestep validated in the parent project


def initial_velocities(T0, seed=0):
    """Maxwell-Boltzmann initial velocities (same random directions,
    correct scale per unit system) for the analytical-unit and
    real-kcal/mol-unit (NN / NequIP) integrators.

    Note that the two returned arrays are numerically IDENTICAL, since
    KB_ANALYTICAL == CONV * KB_KCAL to within the assert above. They are
    kept separate only to document which scale a caller believes it is
    working in. That makes the distinction useless as a safeguard: it
    does not catch a caller that pairs these velocities with the wrong
    accel_scale, which is exactly the mistake run_sim_jax.py made for
    the analytical FF (see the comment on its main()).
    """
    rng = np.random.RandomState(seed)
    v_direction = rng.randn(N_ATOMS, 3)
    v0_analytical = jnp.array(v_direction * np.sqrt(KB_ANALYTICAL * T0 / MASSES_NP)[:, None])
    v0_kcal = jnp.array(v_direction * np.sqrt(CONV * KB_KCAL * T0 / MASSES_NP)[:, None])
    return v0_analytical, v0_kcal


print(f"[common] {N_ATOMS} atoms, {len(BOND_LIST)} bonds, {len(ANGLE_LIST)} angles, "
      f"{TEST_COORDS.shape[0]} DFT test configs loaded")
