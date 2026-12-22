# ============================================================
# novelty_sensitivity.py
#
# Does the answer in novelty_warning.py depend on choices I made by hand?
# Same 64 runs, same two scores. It varies the covariance shrinkage, how
# atoms are pooled and what counts as a failed run, and reports:
#   - novelty minus bond check, PAIRED (same resampled runs for both),
#     since two separate intervals cannot say whether one score is better;
#   - false stops when each alarm is set just low enough to catch every
#     failed run, so the two are compared at equal sensitivity;
#     NOT a fair comparison of the alarms: a catch one frame before failure
#     counts, which favours the bond check. alarm_comparison.py replaces it;
#   - how many runs that pass 2.0 A come back to a normal bond length.
#
# Run in the JAX environment, about a minute:  python novelty_sensitivity.py
# ============================================================
import json

import numpy as np

import common as C
import novelty_warning as N
import run_sim_matched as R
from stability import LIMIT_A, TEMP, lengths

LEADS_FS = [100, 200, 500, 1000]
N_BOOT = 400


def main():
    rng = np.random.default_rng(0)
    ref = np.asarray(C.TEST_COORDS, float)
    a = rng.permutation(len(ref))[:500]                 # the same half as novelty_warning.py
    z = np.asarray(C.Z_ATOMS).astype(int)
    m = np.array([R.MASS[int(q)] for q in z])
    chains = list(range(N.FIRST, N.LAST))
    R.DT = 0.0005
    X, _ = R.baoab(R.forces_jax("bp_nn"), ref[[(c * 31) % len(ref) for c in chains]], m, TEMP, chains, 0,
                   R.EQUIL + R.STEPS, N.EVERY)
    n, f = X.shape[:2]
    flat = X.reshape(n * f, *X.shape[2:]).astype(float)
    every = lengths(flat)
    longest = every.max(1).reshape(n, f)
    step_fs = N.EVERY * 0.5

    e, er = N.batched(N.embed, flat), N.batched(N.embed, ref[a])
    mean = np.stack([er[:, z == q].reshape(-1, er.shape[-1]).mean(0) for q in z])
    d = (er - mean).reshape(-1, er.shape[-1])
    raw, dev = d.T @ d / len(d), e - mean
    L = lengths(ref[a])
    bond = np.abs((every - L.mean(0)) / L.std(0)).max(1).reshape(n, f)
    variants = {}
    for s in (0.001, 0.05, 0.3):
        inv = np.linalg.inv((1 - s) * raw + s * np.trace(raw) / len(raw) * np.eye(len(raw)))
        q = np.einsum("nai,ij,naj->na", dev, inv, dev, optimize=True)
        variants[f"shrinkage {s}, mean over atoms"] = q.mean(1).reshape(n, f)
        variants[f"shrinkage {s}, max over atoms"] = q.max(1).reshape(n, f)

    good = np.flatnonzero((longest <= LIMIT_A).all(1))
    first = np.array([np.flatnonzero(q > LIMIT_A)[0] if (q > LIMIT_A).any() else -1 for q in longest])
    crossed = np.flatnonzero(first >= 0)
    # Back to normal: the last picosecond stays inside the longest bond of any DFT configuration.
    normal = float(lengths(ref).max())
    tail = round(1000 / step_fs)
    back = [int(r) for r in crossed if longest[r, -tail:].max() <= normal]
    out = {"what": "novelty_warning.py under other choices; differences are novelty minus bond check",
           "runs": n, "passed_2.0_A": int(len(crossed)), "passed_2.5_A": int((longest > 2.5).any(1).sum()),
           "passed_2.0_A_but_normal_in_last_ps": len(back), "longest_reference_bond_A": normal, "limits": {}}
    print({k: v for k, v in out.items() if k != "limits"})

    def equal_sensitivity(s, bad):
        """Highest limit that still flags every failed run before it fails, and the intact runs it stops."""
        limit = min(s[r, :first[r]].max() for r in bad)
        return int((s[good].max(1) >= limit).sum())

    for lim in (LIMIT_A, 2.5):
        bad = np.flatnonzero((longest > lim).any(1))
        res = {"failed_runs": int(len(bad)), "intact_runs": int(len(good)),
               "bond_check_false_stops_at_equal_sensitivity": equal_sensitivity(bond, bad), "variants": {}}
        print(f"\nfailed = past {lim} A: {len(bad)}; bond check false stops {res['bond_check_false_stops_at_equal_sensitivity']} of {len(good)}")
        for name, s in variants.items():
            rows = []
            for lead in LEADS_FS:
                k = round(lead / step_fs)
                runs = bad[first[bad] >= k]
                diff = lambda r, g: (N.auroc(s[r, first[r] - k], s[g][:, ::20].ravel())
                                     - N.auroc(bond[r, first[r] - k], bond[g][:, ::20].ravel()))
                boot = [diff(rng.choice(runs, len(runs)), rng.choice(good, len(good))) for _ in range(N_BOOT)]
                rows.append({"lead_fs": lead, "runs": int(len(runs)), "difference": diff(runs, good), "ci95": N.ci(boot)})
            stops = equal_sensitivity(s, bad)
            res["variants"][name] = {"auroc_difference": rows, "false_stops_at_equal_sensitivity": stops}
            print(f"  {name:<34} " + "  ".join(f"{r['lead_fs']}: {r['difference']:+.2f} [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}]" for r in rows) + f"  false stops {stops}")
        out["limits"][f"{lim} A"] = res
    with open(C.RESULTS_DIR / "novelty_sensitivity.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
