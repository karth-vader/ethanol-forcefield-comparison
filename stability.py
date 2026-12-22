# ============================================================
# stability.py
#
# Does the molecule survive its own force field? Many independent
# 20 ps runs at 500 K, the temperature the reference data was sampled
# at, counting the runs in which any bond passes 2.0 A. The longest
# bond in the 1000 DFT test configurations is 1.76 A, and no ethanol
# bond breaks thermally at 500 K on this timescale, so a run that gets
# there has left the physical surface.
#
# Same sampler, start frames and random numbers for every model. The
# timestep is repeated at 0.1 fs, because a molecule that flies apart
# at 0.5 fs could be the integrator's fault rather than the model's.
#
#   python stability.py run bp_nn 0.5 100 164        (JAX environment)
#   python stability.py run nequip 0.5 100 101       (NequIP environment; chains may run apart)
#   python stability.py table                        (numpy only)
# ============================================================
import json
import re
import sys

import numpy as np

import run_sim_matched as R

# The bonds common.py finds, written out so the NequIP environment, which has no JAX, can run this too.
BONDS = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7), (2, 8)]
LABELS = ["C0-C1", "C0-O2", "C0-H3", "C0-H4", "C1-H5", "C1-H6", "C1-H7", "O2-H8"]
LIMIT_A = 2.0
TEMP = 500.0


def lengths(x):
    return np.stack([np.linalg.norm(x[:, i] - x[:, j], axis=-1) for i, j in BONDS], 1)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0, mid - half)), float(min(1, mid + half))]


def run(model, dt_fs, first, last):
    z = np.load(R.HERE / "data" / "ethanol_baseline.npz")["nuclear_charges"].astype(int)
    ref = np.load(R.HERE / "data" / "ethanol_test.npz")["coords"].astype(float)
    m = np.array([R.MASS[int(q)] for q in z])
    chains, k = list(range(first, last)), round(0.5 / dt_fs)
    R.DT = dt_fs / 1000
    f = R.forces_nequip(z) if model == "nequip" else R.forces_jax(model)
    X, T = R.baoab(f, ref[[(c * 31) % len(ref) for c in chains]], m, TEMP, chains, 0,
                   (R.EQUIL + R.STEPS) * k, R.EVERY * k)
    rows = []
    for c, x, t in zip(chains, X, T):
        bonds = lengths(x.astype(float))
        gone = np.flatnonzero(bonds.max(1) > LIMIT_A)
        rows.append({"chain": c, "longest_bond_A": round(float(bonds.max()), 3), "mean_T_K": round(float(t.mean()), 1),
                     "broke_at_ps": round(float((gone[0] + 1) * R.EVERY * 0.0005), 2) if gone.size else None,
                     "bond": LABELS[int(bonds[gone[0]].argmax())] if gone.size else None})
    out = R.OUT / f"stability_{model}_{dt_fs}fs_{first}-{last}.json"
    out.write_text(json.dumps(rows, indent=1))
    print(model, dt_fs, "fs:", sum(r["broke_at_ps"] is not None for r in rows), "of", len(rows), "broke")


def table():
    groups = {}
    for p in sorted(R.OUT.glob("stability_*.json")):
        model, dt = re.match(r"stability_(.+)_([\d.]+)fs_", p.name).groups()
        groups.setdefault((model, float(dt)), []).extend(json.loads(p.read_text()))
    summary = {"what": f"Independent 22 ps runs at {TEMP:.0f} K in which any bond passed {LIMIT_A} A", "rows": []}
    for (model, dt), rows in sorted(groups.items()):
        assert len({r["chain"] for r in rows}) == len(rows), f"{model} {dt}: a chain was counted twice"
        k = sum(r["broke_at_ps"] is not None for r in rows)
        far = sum(r["longest_bond_A"] > 2.5 for r in rows)
        summary["rows"].append({"model": model, "dt_fs": dt, "runs": len(rows), "broke": k,
                                "broke_ci95": wilson(k, len(rows)), "past_2.5_A": far})
        lo, hi = wilson(k, len(rows))
        print(f"{model:<12}{dt} fs  {k:>3} of {len(rows):<4} ({100 * lo:.0f} to {100 * hi:.0f}%)   past 2.5 A: {far}")
    (R.HERE / "results" / "stability.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    else:
        table()
