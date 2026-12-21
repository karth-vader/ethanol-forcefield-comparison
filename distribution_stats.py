# ============================================================
# distribution_stats.py
#
# A second dynamical observable, beside the one in bond_length_stats.py.
#
# bond_length_stats.py scores each model by how far the MEAN of each
# sampled bond length sits from the DFT test distribution. A mean is the
# most forgiving summary there is: it is dominated by the harmonic
# minimum, which is the part every model gets roughly right, and it says
# nothing about whether a model samples the right WIDTH or the right
# shape. The README has said so in prose, and said that a more demanding
# observable could well separate the models again. This turns that
# sentence into a number.
#
# What it measures: the 1-Wasserstein distance (earth mover's distance)
# between each model's sampled distribution and the DFT one, for
#   1. all 8 bond lengths, in Angstrom, then the mean over bonds
#   2. the C1-C0-O2 heavy-atom angle, in degrees
#   3. the H8-O2-C0-C1 hydroxyl torsion, in degrees
#
# The torsion is the one soft degree of freedom in the molecule, and the
# one a harmonic bond-plus-angle form has no term for at all.
#
# This script does NOT touch bond_length_stats.py or regenerate
# results/bond_length_stats.json. The numbers in the existing table
# cannot move by running this.
#
# Run in the JAX environment (only numpy is used):
#   python distribution_stats.py
# ============================================================
import json

import numpy as np

import common as C
from bond_length_stats import _bond_labels, _lengths, read_lammps_dump, read_xyz

# C0 is the carbon bonded to C1, O2, H3 and H4; O2-H8 is the hydroxyl.
ANGLE_IJK = (1, 0, 2)        # C1-C0-O2
TORSION_IJKL = (8, 2, 0, 1)  # H8-O2-C0-C1, rotation about the C0-O2 bond


def w1(a, b):
    """Exact 1-Wasserstein distance between two 1D empirical samples.

    Sample sizes may differ (they do here: 200 frames for two models,
    1002 for NequIP, 1000 DFT configurations). For 1D this is the
    integral of |F(x) - G(x)| over x, which is exact on the merged
    support rather than an approximation on a histogram.
    """
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    grid = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(a, grid, side="right") / a.size
    fb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.sum(np.abs(fa[:-1] - fb[:-1]) * np.diff(grid)))


def w1_circular(a, b, period=360.0):
    """1-Wasserstein distance on a circle, for the torsion.

    A torsion is periodic, and ethanol's hydroxyl minima sit near 180
    and near +-60 degrees, so a distribution straddles the +-180 branch
    cut. Treating it as a line would charge a model the full width of
    the circle for density sitting on both sides of that cut, which is
    an artefact of where the cut was put and not a difference between
    the distributions.

    On a circle the transport plan is free to rotate, so the distance is
    the minimum over a shift theta of the integral of |F - G - theta|,
    and that minimum is reached at the weighted median of (F - G)
    (Delon, Salomon and Sobolevskii). That is what this computes.
    """
    a = np.sort(np.mod(np.asarray(a, float), period))
    b = np.sort(np.mod(np.asarray(b, float), period))
    grid = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(a, grid, side="right") / a.size
    fb = np.searchsorted(b, grid, side="right") / b.size
    diff = fa - fb
    dx = np.diff(np.append(grid, grid[0] + period))

    order = np.argsort(diff)
    cw = np.cumsum(dx[order])
    theta = diff[order][np.searchsorted(cw, cw[-1] / 2.0)]
    return float(np.sum(np.abs(diff - theta) * dx))


def angles_deg(frames, ijk):
    i, j, k = ijk
    v1 = frames[:, i, :] - frames[:, j, :]
    v2 = frames[:, k, :] - frames[:, j, :]
    cos = np.einsum("ij,ij->i", v1, v2) / (
        np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def torsions_deg(frames, ijkl):
    """Signed dihedral in (-180, 180], by the standard praxeolitic form."""
    i, j, k, l = ijkl
    b0 = frames[:, i, :] - frames[:, j, :]
    b1 = frames[:, k, :] - frames[:, j, :]
    b2 = frames[:, l, :] - frames[:, k, :]
    b1 = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - np.einsum("ij,ij->i", b0, b1)[:, None] * b1
    w = b2 - np.einsum("ij,ij->i", b2, b1)[:, None] * b1
    x = np.einsum("ij,ij->i", v, w)
    y = np.einsum("ij,ij->i", np.cross(b1, v), w)
    return np.degrees(np.arctan2(y, x))


def main():
    labels = _bond_labels()
    sources = {
        "dft_test_set": np.asarray(C.TEST_COORDS, dtype=float),
        "analytical": read_lammps_dump(C.RESULTS_DIR / "traj_analytical.dump", C.N_ATOMS),
        "bp_nn": read_lammps_dump(C.RESULTS_DIR / "traj_bp_nn.dump", C.N_ATOMS),
        "nequip": read_xyz(C.RESULTS_DIR / "traj_nequip.xyz", C.N_ATOMS),
    }

    obs = {}
    for name, frames in sources.items():
        f = np.asarray(frames, dtype=float)
        obs[name] = {
            "n_frames": int(len(f)),
            "bond_lengths": _lengths(f),
            "angle": angles_deg(f, ANGLE_IJK),
            "torsion": torsions_deg(f, TORSION_IJKL),
        }

    # --- agreement check against the table this sits beside -------------
    # If the per-bond means computed here disagree with the ones already
    # in results/bond_length_stats.json, this script is reading different
    # frames and nothing below it is trustworthy.
    checks = {"agrees_with_bond_length_stats": None, "dft_self_distance_zero": None}
    try:
        with open(C.RESULTS_DIR / "bond_length_stats.json") as f:
            old = json.load(f)
        worst, worst_at = 0.0, ""
        for name in sources:
            for b, lab in enumerate(labels):
                here = obs[name]["bond_lengths"][:, b].mean()
                there = old[name]["bonds"][lab]["mean_A"]
                if abs(here - there) > worst:
                    worst, worst_at = abs(here - there), f"{name}/{lab}"
            assert obs[name]["n_frames"] == old[name]["n_frames"], name
        checks["agrees_with_bond_length_stats"] = {
            "max_abs_mean_difference_A": float(worst),
            "where": worst_at,
            "passes_at_4dp": bool(worst < 5e-5),
        }
    except FileNotFoundError:
        checks["agrees_with_bond_length_stats"] = "bond_length_stats.json not found; run it first"

    ref = obs["dft_test_set"]
    checks["dft_self_distance_zero"] = {
        "bond_C0-C1": w1(ref["bond_lengths"][:, 0], ref["bond_lengths"][:, 0]),
        "angle": w1(ref["angle"], ref["angle"]),
        "torsion": w1_circular(ref["torsion"], ref["torsion"]),
    }

    # --- the distances ---------------------------------------------------
    summary = {
        "what": "1-Wasserstein distance from the DFT test distribution. "
                "Lower is better. The torsion uses circular transport.",
        "caveat": "The three trajectories are NOT integrated identically: the two JAX "
                  "models run velocity-Verlet with velocity rescaling at 0.1 fs for 2 ps, "
                  "NequIP runs ASE Langevin at 0.5 fs for 10 ps. Distribution WIDTHS "
                  "respond to the thermostat far more strongly than means do, so every "
                  "number here describes a model together with its integrator, not the "
                  "model alone. The torsion is not ergodic over 2 ps, so that column "
                  "reports which basin a run stayed in, not a population.",
        "checks": checks,
        "models": {},
    }

    for name in sources:
        if name == "dft_test_set":
            continue
        per_bond = {lab: w1(obs[name]["bond_lengths"][:, b], ref["bond_lengths"][:, b])
                    for b, lab in enumerate(labels)}
        summary["models"][name] = {
            "n_frames": obs[name]["n_frames"],
            "bond_W1_A": per_bond,
            "mean_bond_W1_A": float(np.mean(list(per_bond.values()))),
            "angle_W1_deg": w1(obs[name]["angle"], ref["angle"]),
            "torsion_W1_deg": w1_circular(obs[name]["torsion"], ref["torsion"]),
        }

    agree = checks["agrees_with_bond_length_stats"]
    if isinstance(agree, dict):
        print(f"agreement with bond_length_stats.json: max mean difference "
              f"{agree['max_abs_mean_difference_A']:.2e} A at {agree['where']} "
              f"({'PASS' if agree['passes_at_4dp'] else 'FAIL'})")
    print(f"DFT against itself: {checks['dft_self_distance_zero']}\n")

    print(f"{'model':<12}{'frames':>8}{'mean bond W1 (A)':>20}"
          f"{'angle W1 (deg)':>18}{'torsion W1 (deg)':>19}")
    for name, m in summary["models"].items():
        print(f"{name:<12}{m['n_frames']:>8}{m['mean_bond_W1_A']:>20.4f}"
              f"{m['angle_W1_deg']:>18.3f}{m['torsion_W1_deg']:>19.3f}")

    out = C.RESULTS_DIR / "distribution_stats.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
