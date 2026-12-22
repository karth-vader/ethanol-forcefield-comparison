# ============================================================
# novelty_warning.py
#
# stability.py finds that the descriptor network stretches a bond past
# 2 A in a share of its 500 K runs. This asks whether a novelty score would
# have said so in advance.
#
# The score is Mahalanobis++ (Mueller and Hein, arXiv:2505.18032). Using
# it on interatomic potentials, and the three questions, are from Sevi and
# Laulainen, "Diagnostic Accuracy Is Not Deployment Value" (arXiv:2611.30066).
# They score foundation potentials with Mahalanobis++ on per-atom
# embeddings (L2-normalised features, class means, one shared shrinkage
# covariance) and ask whether it (1) detects shift, (2) ranks error,
# and (3) helps the decision that follows. Their decision is which
# crystal to send to DFT. Here it is whether to stop a trajectory.
#
# Differences from theirs, so nobody reads this as a reproduction:
#   - the embedding is the last hidden layer of my small network;
#   - the reference is half of the 1000 held-out DFT configurations, not
#     the training set, which is not in this repository;
#   - one molecule, one model.
#
# Two controls. A plain bond check (how many reference standard
# deviations the most displaced bond is from its mean) needs no network,
# so the score has to beat it to be worth having. A random score gives
# 0.5 by construction, which is what "no warning" looks like.
#
# Run in the JAX environment, about two minutes:  python novelty_warning.py
# ============================================================
import json

import jax
import jax.numpy as jnp
import numpy as np

import common as C
import ff_models as M
import run_sim_matched as R
from stability import LIMIT_A, TEMP, lengths

FIRST, LAST = 100, 164          # the same 64 runs as stability.py, 0.5 fs
EVERY = 10                      # a frame every 5 fs: a bond can go within tens of fs
LEADS_FS = [5, 10, 20, 50, 100, 200, 500, 1000]
N_BOOT = 1000


@jax.jit
@jax.vmap
def embed(r):
    h = M._nn_atomic_inputs(r)
    for W, b in M._NN_PARAMS[:-1]:
        h = jnp.tanh(h @ W + b)
    return h / jnp.linalg.norm(h, axis=-1, keepdims=True)      # the "++": normalise first


def batched(f, x, size=4096):
    return np.concatenate([np.asarray(f(jnp.asarray(x[i:i + size]))) for i in range(0, len(x), size)])


def fit(ref):
    """Class (element) means and one shared covariance, shrunk toward its own diagonal scale."""
    e, z = batched(embed, ref), np.asarray(C.Z_ATOMS).astype(int)
    mean = np.stack([e[:, z == q].reshape(-1, e.shape[-1]).mean(0) for q in z])
    d = (e - mean).reshape(-1, e.shape[-1])
    cov = d.T @ d / len(d)
    s = 0.05
    cov = (1 - s) * cov + s * np.trace(cov) / len(cov) * np.eye(len(cov))
    return mean, np.linalg.inv(cov)


def novelty(x, model):
    """Mean over atoms of the squared distance to that element's reference."""
    mean, inv = model
    out = []
    for i in range(0, len(x), 4096):
        d = np.asarray(embed(jnp.asarray(x[i:i + 4096]))) - mean
        out.append(np.einsum("nai,ij,naj->na", d, inv, d).mean(1))
    return np.concatenate(out)


def auroc(pos, neg):
    """Chance that a random positive scores above a random negative, ties counted half."""
    neg = np.sort(neg)
    return float(((np.searchsorted(neg, pos, "left") + np.searchsorted(neg, pos, "right")) / 2).mean() / len(neg))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def ci(values):
    return [float(q) for q in np.percentile(values, [2.5, 97.5])]


def main():
    rng = np.random.default_rng(0)
    ref = np.asarray(C.TEST_COORDS, float)
    order = rng.permutation(len(ref))
    a, b = order[:500], order[500:]
    model = fit(ref[a])
    L = lengths(ref[a])
    stretch = lambda x: np.abs((lengths(x) - L.mean(0)) / L.std(0)).max(1)
    scores = {"novelty": lambda x: novelty(x, model), "bond_check": stretch}

    z = np.asarray(C.Z_ATOMS).astype(int)
    m = np.array([R.MASS[int(q)] for q in z])
    chains = list(range(FIRST, LAST))
    R.DT = 0.0005
    X, _ = R.baoab(R.forces_jax("bp_nn"), ref[[(c * 31) % len(ref) for c in chains]], m, TEMP, chains, 0,
                   R.EQUIL + R.STEPS, EVERY)
    n, f = X.shape[:2]
    flat = X.reshape(n * f, *X.shape[2:]).astype(float)
    longest = lengths(flat).max(1).reshape(n, f)
    broke = np.array([np.flatnonzero(q > LIMIT_A)[0] if (q > LIMIT_A).any() else -1 for q in longest])
    bad, good = np.flatnonzero(broke >= 0), np.flatnonzero(broke < 0)
    step_fs = EVERY * 0.5
    force_error = np.abs(np.asarray(jax.vmap(M.bp_nn_forces)(jnp.asarray(ref[b]))) - np.asarray(C.TEST_FORCES)[b]).mean((1, 2))

    out = {"what": "Does a novelty score warn that a descriptor-network trajectory is about to break?",
           "method_from": "Sevi and Laulainen, arXiv:2611.30066, section 3.1",
           "runs": n, "broke": int(len(bad)), "frame_spacing_fs": step_fs, "scores": {}}
    for name, score in scores.items():
        held = score(ref[b])
        s = score(flat).reshape(n, f)
        res = {}
        # 1. Shift: frames at the moment a bond has gone, against held-out DFT configurations.
        res["detects_broken_auroc"] = auroc(s[bad, broke[bad]], held)
        # 2. Severity: does a higher score mean a larger force error, on real configurations?
        pairs = [rng.integers(0, len(b), len(b)) for _ in range(N_BOOT)]
        res["force_error_spearman"] = {"value": spearman(held, force_error),
                                       "ci95": ci([spearman(held[i], force_error[i]) for i in pairs])}
        # 3. The decision. Score each run a fixed time BEFORE it breaks against runs that never do.
        res["warning"] = []
        for lead in LEADS_FS:
            k = round(lead / step_fs)
            runs = bad[broke[bad] - k >= 0]
            before = s[runs, broke[runs] - k]
            boot = []
            for _ in range(N_BOOT):                      # whole runs are resampled, frames are not independent
                g = rng.choice(good, len(good))
                boot.append(auroc(rng.choice(before, len(before)), s[g][:, ::20].ravel()))
            res["warning"].append({"lead_fs": lead, "runs": int(len(runs)),
                                   "auroc": auroc(before, s[good][:, ::20].ravel()), "ci95": ci(boot)})
        # The alarm as someone would use it: stop when the score passes anything seen in held-out DFT.
        limit = held.max()
        first = [np.flatnonzero(q > limit)[0] if (q > limit).any() else -1 for q in s]
        leads = [float((broke[r] - first[r]) * step_fs) for r in bad if 0 <= first[r] < broke[r]]
        res["alarm"] = {"rule": "score above every held-out DFT configuration",
                        "broken_runs_flagged_before": len(leads), "broken_runs": int(len(bad)),
                        "median_lead_fs": float(np.median(leads)) if leads else None,
                        "intact_runs_also_flagged": int(sum(first[r] >= 0 for r in good)), "intact_runs": int(len(good))}
        out["scores"][name] = res
    with open(C.RESULTS_DIR / "novelty_warning.json", "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"{len(bad)} of {n} runs broke")
    for name, r in out["scores"].items():
        q = r["force_error_spearman"]
        print(f"\n{name}: detects a broken frame AUROC {r['detects_broken_auroc']:.3f}; force error rho {q['value']:.2f} [{q['ci95'][0]:.2f}, {q['ci95'][1]:.2f}]")
        for w in r["warning"]:
            print(f"   {w['lead_fs']:>5} fs before: AUROC {w['auroc']:.2f} [{w['ci95'][0]:.2f}, {w['ci95'][1]:.2f}] ({w['runs']} runs)")
        print("   alarm:", r["alarm"])


if __name__ == "__main__":
    main()
