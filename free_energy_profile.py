# ============================================================
# free_energy_profile.py
#
# The same sampled distributions as distribution_stats.py, read as
# free energies instead of as distances.
#
# A potential of mean force is W(x) = -kT ln P(x): the free energy
# along one coordinate, recovered from how often the trajectory visits
# each value of it. That matters here for one reason. Table 1 of this
# repository reports static error in kcal/mol, and every dynamical
# number so far has been in Angstrom or degrees, so the two have never
# been directly comparable. A PMF error is in kcal/mol. It is the first
# dynamical number in this repository that can be put beside the force
# MAE without changing units in the middle of the comparison.
#
# The 0.5 kcal/mol column: free energy workflows are usually judged
# against "chemical accuracy" of about 1 kcal/mol, and the harder
# condensed-phase workflows against roughly half of that. The boolean
# here is scored against 0.5 kcal/mol so each model's distribution
# error can be read against a bar someone would actually apply.
#
# WHAT THIS IS NOT. It is not a solvation or hydration free energy.
# There is no solvent, no alchemical leg and no condensed phase: this
# is one 9-atom molecule in vacuum, and the only thing being integrated
# over is its own internal coordinates. Nothing here transfers to a
# solvation number without doing that calculation properly.
#
# Run in the JAX environment (only numpy is used):
#   python free_energy_profile.py
# ============================================================
import json

import numpy as np

import common as C
from bond_length_stats import read_lammps_dump, read_xyz
from distribution_stats import ANGLE_IJK, TORSION_IJKL, angles_deg, torsions_deg

T_KELVIN = 300.0
KT = C.KB_KCAL * T_KELVIN            # kcal/mol, about 0.596 at 300 K
N_BINS = 20                          # set by the thinnest run: 200 frames
MIN_COUNT = 5                        # a bin below this is not a measurement
HALF_CHEMICAL_ACCURACY = 0.5         # kcal/mol


def pmf(values, edges):
    """W(x) = -kT ln P(x), zeroed at its own minimum.

    Returns (W, counts). Bins under MIN_COUNT come back as NaN rather
    than as a large number: -kT ln of a count of one is not a free
    energy, it is a bin that happened to be visited once.
    """
    counts, _ = np.histogram(np.asarray(values, float), bins=edges)
    w = np.full(counts.shape, np.nan)
    ok = counts >= MIN_COUNT
    if not ok.any():
        return w, counts
    p = counts[ok] / counts.sum()
    w[ok] = -KT * np.log(p)
    return w - np.nanmin(w), counts


def compare(model_vals, ref_vals, lo, hi):
    """Model PMF against the DFT PMF on one shared grid."""
    edges = np.linspace(lo, hi, N_BINS + 1)
    wm, cm = pmf(model_vals, edges)
    wr, cr = pmf(ref_vals, edges)

    both = ~np.isnan(wm) & ~np.isnan(wr)
    if both.sum() < 3:
        return {"status": "not measurable: fewer than 3 bins both runs populate",
                "bins_compared": int(both.sum())}

    # Each curve was zeroed at its own global minimum, which may sit in a
    # bin the other never reached. Re-zero both over the bins they share,
    # so the comparison is of shape and not of where each minimum landed.
    dm = wm[both] - wm[both].min()
    dr = wr[both] - wr[both].min()
    d = dm - dr

    # Counting noise: a bin holding n samples carries dW of about kT/sqrt(n),
    # so this is the level below which a difference means nothing.
    floor = float(KT * np.mean(1.0 / np.sqrt(np.minimum(cm[both], cr[both]))))
    peak = float(np.max(np.abs(d)))
    return {
        "status": "ok",
        "bins_compared": int(both.sum()),
        "max_abs_dW_kcal_per_mol": peak,
        "rms_dW_kcal_per_mol": float(np.sqrt(np.mean(d ** 2))),
        "noise_floor_kcal_per_mol": floor,
        "under_half_chemical_accuracy": bool(peak < HALF_CHEMICAL_ACCURACY),
        "above_noise_floor": bool(peak > 3 * floor),
    }


def self_check():
    """The checks that say this measured something rather than broke."""
    out = {}
    # A Gaussian sample must give back the analytic parabola W = kT (x-mu)^2/(2 s^2).
    rng = np.random.default_rng(0)
    mu, sigma = 1.5, 0.05
    x = rng.normal(mu, sigma, 200_000)
    edges = np.linspace(mu - 2.5 * sigma, mu + 2.5 * sigma, N_BINS + 1)
    w, _ = pmf(x, edges)
    centres = 0.5 * (edges[1:] + edges[:-1])
    exact = KT * (centres - mu) ** 2 / (2 * sigma ** 2)
    exact -= np.nanmin(exact)
    err = float(np.nanmax(np.abs(w - exact)))
    out["gaussian_recovers_analytic_parabola"] = {
        "max_abs_error_kcal_per_mol": err, "passes": bool(err < 0.05)}
    return out


def main():
    sources = {
        "dft_test_set": np.asarray(C.TEST_COORDS, dtype=float),
        "analytical": read_lammps_dump(C.RESULTS_DIR / "traj_analytical.dump", C.N_ATOMS),
        "bp_nn": read_lammps_dump(C.RESULTS_DIR / "traj_bp_nn.dump", C.N_ATOMS),
        "nequip": read_xyz(C.RESULTS_DIR / "traj_nequip.xyz", C.N_ATOMS),
    }

    # C0-O2 is bond index 1 in common.BOND_LIST.
    def coords(f):
        f = np.asarray(f, dtype=float)
        return {
            "bond_C0-O2": np.linalg.norm(f[:, 0, :] - f[:, 2, :], axis=-1),
            "angle_C1-C0-O2": angles_deg(f, ANGLE_IJK),
            "torsion_H8-O2-C0-C1": torsions_deg(f, TORSION_IJKL),
        }

    got = {name: coords(f) for name, f in sources.items()}
    ref = got["dft_test_set"]
    names = list(ref.keys())

    # One shared range per coordinate, covering every run.
    ranges = {}
    for cname in names:
        allv = np.concatenate([got[m][cname] for m in got])
        ranges[cname] = (float(allv.min()), float(allv.max()))

    summary = {
        "what": "Potential of mean force W(x) = -kT ln P(x) at 300 K, per model, "
                "against the DFT test set. Errors in kcal/mol, the same units as "
                "the force MAE in the static table.",
        "kT_kcal_per_mol": KT,
        "temperature_K": T_KELVIN,
        "bins": N_BINS,
        "min_count_per_bin": MIN_COUNT,
        "not_a_solvation_free_energy": (
            "Gas phase, one 9-atom molecule, no solvent and no alchemical leg. "
            "This is an internal-coordinate PMF, not a hydration or solvation "
            "free energy, and nothing here transfers to one."),
        "caveats": {
            "ergodicity": "The two JAX runs are 2 ps with 200 frames and do not cross "
                          "the hydroxyl rotor barrier, so their torsional PMF describes "
                          "the shape of one basin, never a population or a barrier.",
            "integrators_differ": "NequIP ran ASE Langevin 0.5 fs for 10 ps (1002 frames); "
                                  "the two JAX models ran velocity-Verlet with velocity "
                                  "rescaling at 0.1 fs for 2 ps (200 frames). The controlled "
                                  "pair is classical FF against descriptor NN.",
            "reference_temperature": "The DFT test set is somebody else's MD at its own "
                                     "temperature, while these trajectories run at 300 K, so "
                                     "part of any dW is a temperature mismatch, not model error.",
        },
        "checks": self_check(),
        "frame_counts": {k: int(len(v)) for k, v in sources.items()},
        "models": {},
    }

    # DFT against itself must be exactly zero.
    summary["checks"]["dft_against_itself"] = {
        c: compare(ref[c], ref[c], *ranges[c])["max_abs_dW_kcal_per_mol"] for c in names}

    for m in sources:
        if m == "dft_test_set":
            continue
        summary["models"][m] = {c: compare(got[m][c], ref[c], *ranges[c]) for c in names}

    g = summary["checks"]["gaussian_recovers_analytic_parabola"]
    print(f"kT at {T_KELVIN:.0f} K = {KT:.4f} kcal/mol")
    print(f"gaussian check: max error {g['max_abs_error_kcal_per_mol']:.4f} kcal/mol "
          f"({'PASS' if g['passes'] else 'FAIL'})")
    print(f"DFT against itself: {summary['checks']['dft_against_itself']}\n")

    print(f"{'model':<12}{'coordinate':<22}{'max |dW|':>10}{'rms dW':>9}"
          f"{'floor':>8}{'<0.5?':>7}{'>noise?':>9}")
    for m, per in summary["models"].items():
        for c, r in per.items():
            if r["status"] != "ok":
                print(f"{m:<12}{c:<22}{r['status']}")
                continue
            print(f"{m:<12}{c:<22}{r['max_abs_dW_kcal_per_mol']:>10.3f}"
                  f"{r['rms_dW_kcal_per_mol']:>9.3f}{r['noise_floor_kcal_per_mol']:>8.3f}"
                  f"{str(r['under_half_chemical_accuracy']):>7}"
                  f"{str(r['above_noise_floor']):>9}")

    out = C.RESULTS_DIR / "free_energy_profile.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
