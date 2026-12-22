# ============================================================
# matched_stats.py
#
# distribution_stats.py and free_energy_profile.py again, on the
# trajectories from run_sim_matched.py: one integrator, one length, and
# the reference's own temperature (500 K).
#
# Every number comes with two things the 300 K scripts did not have:
#   - a 95% interval, resampling whole independent chains for the model
#     and single configurations for the reference;
#   - what a PERFECT model would score. The reference is only 1000
#     configurations, so even the exact distribution does not score zero
#     against it. That is measured by scoring resamples of the reference
#     against the reference. A model inside that range is
#     indistinguishable from DFT here, and a model outside it is not.
#
# Only numpy is used:   python matched_stats.py
# ============================================================
import json

import numpy as np

import common as C
from bond_length_stats import _bond_labels, _lengths
from distribution_stats import ANGLE_IJK, TORSION_IJKL, angles_deg, torsions_deg, w1, w1_circular

MODELS = ("analytical", "bp_nn", "nequip")
N_BOOT = 200
N_BINS = 20
MIN_SHARE = 0.005                    # a bin needs 0.5% of both samples to count, whatever their size


def observables(f):
    f = np.asarray(f, float)
    return {"bonds": _lengths(f), "angle": angles_deg(f, ANGLE_IJK), "torsion": torsions_deg(f, TORSION_IJKL)}


def pmf_error(x, ref, edges, temp):
    """rms and max |dW| (kcal/mol), both curves zeroed on their mean over the shared bins."""
    kt = C.KB_KCAL * temp
    a, _ = np.histogram(x, edges)
    b, _ = np.histogram(ref, edges)
    ok = (a >= MIN_SHARE * a.sum()) & (b >= MIN_SHARE * b.sum())
    d = -kt * (np.log(a[ok] / a.sum()) - np.log(b[ok] / b.sum()))
    d -= d.mean()
    return float(np.sqrt(np.mean(d ** 2))), float(np.abs(d).max())


def score(o, r, edges, temp):
    b = [w1(o["bonds"][:, k], r["bonds"][:, k]) for k in range(o["bonds"].shape[1])]
    rms, peak = pmf_error(o["bonds"][:, 1], r["bonds"][:, 1], edges, temp)
    return {"mean_bond_W1_A": float(np.mean(b)), "angle_W1_deg": w1(o["angle"], r["angle"]),
            "torsion_W1_deg": w1_circular(o["torsion"], r["torsion"]),
            "CO_pmf_rms_kcal": rms, "CO_pmf_max_kcal": peak}


def pick(o, i):
    return {k: v[i] for k, v in o.items()}


def interval(rows, key):
    return [float(q) for q in np.percentile([r[key] for r in rows], [2.5, 97.5])]


def main():
    rng = np.random.default_rng(0)
    ref = observables(C.TEST_COORDS)
    n = len(ref["angle"])
    edges = np.linspace(*np.percentile(ref["bonds"][:, 1], [0.5, 99.5]), N_BINS + 1)
    out = {"what": "Distance from the DFT test set (MD17 geometries, 500 K). 95% intervals: chains and reference resampled.",
           "reference_CO_bond_sd_A": float(ref["bonds"][:, 1].std()), "bonds": _bond_labels(), "runs": {}}
    # The same reference resamples are used for every model, so model differences are paired.
    ref_idx = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    perfect = [score(pick(ref, rng.integers(0, n, n)), ref, edges, 500.0) for _ in range(N_BOOT)]
    keys = list(perfect[0])
    out["perfect_model"] = {k: {"median": float(np.median([p[k] for p in perfect])),
                                "p95": float(np.percentile([p[k] for p in perfect], 95))} for k in keys}
    boots = {}
    for temp in (500, 300):
        for m in MODELS:
            path = C.RESULTS_DIR / "matched" / f"{m}_{temp}K.npz"
            if not path.exists():
                continue
            d = np.load(path)
            ch, fr = d["coords"].shape[:2]
            o = observables(d["coords"].reshape(ch * fr, *d["coords"].shape[2:]))
            by = np.arange(ch * fr).reshape(ch, fr)
            # Reference curves are always read at 500 K. A 300 K run against them is the mismatch, on purpose.
            point = score(o, ref, edges, 500.0)
            rows = [score(pick(o, by[rng.integers(0, ch, ch)].ravel()), pick(ref, i), edges, 500.0) for i in ref_idx]
            boots[m, temp] = rows
            longest = [round(float(_lengths(c.astype(float)).max()), 2) for c in d["coords"]]
            out["runs"][f"{m}_{temp}K"] = {
                "longest_bond_per_chain_A": longest,
                "chains": ch, "frames_per_chain": fr, "mean_T_K": float(d["T"].mean()),
                "CO_bond_sd_A": float(o["bonds"][:, 1].std()),
                "max_bond_A": float(o["bonds"].max()),
                **{k: {"value": point[k], "ci95": interval(rows, k),
                       "outside_perfect_model": bool(point[k] > out["perfect_model"][k]["p95"])} for k in keys}}
    out["ordering_500K"] = {}
    for a, b in (("analytical", "bp_nn"), ("bp_nn", "nequip")):
        if (a, 500) in boots and (b, 500) in boots:
            out["ordering_500K"][f"{a}_minus_{b}"] = {
                k: {"ci95": [float(q) for q in np.percentile(
                    [x[k] - y[k] for x, y in zip(boots[a, 500], boots[b, 500])], [2.5, 97.5])]} for k in keys}
    with open(C.RESULTS_DIR / "matched_stats.json", "w") as f:
        json.dump(out, f, indent=2)

    print("perfect model (median, 95th pct):", {k: (round(v["median"], 4), round(v["p95"], 4)) for k, v in out["perfect_model"].items()})
    print("reference C-O sd", round(out["reference_CO_bond_sd_A"], 4))
    for name, r in out["runs"].items():
        print(name, f"T={r['mean_T_K']:.0f} sd={r['CO_bond_sd_A']:.4f} maxbond={r['max_bond_A']:.2f}")
        for k in keys:
            print(f"    {k:<18}{r[k]['value']:.4f}  [{r[k]['ci95'][0]:.4f}, {r[k]['ci95'][1]:.4f}]  outside perfect: {r[k]['outside_perfect_model']}")
    print(json.dumps(out["ordering_500K"], indent=1))


if __name__ == "__main__":
    main()
