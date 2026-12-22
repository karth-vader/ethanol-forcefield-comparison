# ============================================================
# alarm_comparison.py
#
# Which is the better alarm for a run that is about to fail: the novelty
# score or a plain bond check? novelty_warning.py had 20 failed runs, and
# novelty_sensitivity.py compared the alarms by setting each just low
# enough to catch every failure. That second comparison is not fair: a
# catch 5 fs before failure counted as much as one 500 fs before, and the
# bond check measures the very thing that defines failure, so it is
# always high in the last frame.
#
# Here both alarms are allowed the SAME share of false stops, and what is
# compared is how early they catch the failures. 256 independent runs
# instead of 64. The limits come from the intact runs only.
#
# The main number is the share of failed runs caught at least 100 fs ahead
# with 10% false stops. It was chosen after a check on the first 64 start
# points had favoured novelty at about that setting, so it is repeated on
# the other 192 runs, which nobody had looked at.
#
# Other alarms, added after the first result favoured novelty:
#   all_bonds    root mean square over all eight bonds, not just the worst
#   high_energy  the network's own potential energy, stopping when high
#   low_energy   the same, stopping when low (tried because the energy
#                turned out to fall before a failure, so chosen afterwards)
#   no_network   the same Mahalanobis++ score on the descriptors that go
#                INTO the network, which shows what the network adds
#
# Run in the JAX environment. Four sets, about a minute each:
#   python alarm_comparison.py run 100      (then 200, 300, 400)
#   python alarm_comparison.py table
# ============================================================
import json
import sys

import numpy as np

import common as C

SETS, SIZE = [100, 200, 300, 400], 64
FALSE_STOPS = [0.05, 0.10, 0.20, 0.50]
AHEAD_FS = [20, 100, 500]
LEADS_FS = [100, 200, 500, 1000]
NAMES = ["novelty", "bond_check", "all_bonds", "high_energy", "low_energy", "no_network"]
N_BOOT = 1000
K = len(NAMES)
OUT = C.RESULTS_DIR / "alarms"


def run(first_chain):
    import jax
    import jax.numpy as jnp

    import ff_models as M
    import novelty_warning as N
    import run_sim_matched as R
    from stability import LIMIT_A, TEMP, lengths
    ref = np.asarray(C.TEST_COORDS, float)
    a = np.random.default_rng(0).permutation(len(ref))[:500]          # the same reference half as novelty_warning.py
    model, L = N.fit(ref[a]), lengths(ref[a])
    m = np.array([R.MASS[int(q)] for q in np.asarray(C.Z_ATOMS)])
    chains = list(range(first_chain, first_chain + SIZE))
    R.DT = 0.0005
    X, _ = R.baoab(R.forces_jax("bp_nn"), ref[[(c * 31) % len(ref) for c in chains]], m, TEMP, chains, 0,
                   R.EQUIL + R.STEPS, N.EVERY)
    n, f = X.shape[:2]
    flat = X.reshape(n * f, *X.shape[2:]).astype(float)
    every = lengths(flat)
    longest = every.max(1).reshape(n, f)
    dev = (every - L.mean(0)) / L.std(0)
    energy = N.batched(jax.jit(jax.vmap(M.bp_nn_energy)), flat)
    novelty = N.novelty(flat, model)
    # The same score with the network taken out: normalised input descriptors instead of the last hidden layer.
    N.embed = jax.jit(jax.vmap(lambda x: (lambda h: h / jnp.linalg.norm(h, axis=-1, keepdims=True))(M._nn_atomic_inputs(x))))
    no_network = N.novelty(flat, N.fit(ref[a]))
    s = np.stack([q.reshape(n, f) for q in (novelty, np.abs(dev).max(1), np.sqrt((dev ** 2).mean(1)), energy, -energy, no_network)])
    failed = np.array([np.flatnonzero(q > LIMIT_A)[0] if (q > LIMIT_A).any() else -1 for q in longest])
    # An alarm's first crossing of any limit is set by the running maximum, so only its steps are kept.
    rows = []
    for k in range(K):
        for r in range(n):
            q = s[k, r, :failed[r]] if failed[r] >= 0 else s[k, r]
            top = np.maximum.accumulate(q)
            new = np.flatnonzero(np.r_[True, top[1:] > top[:-1]])
            rows += [(k, r, int(i), float(top[i])) for i in new]
    before = np.array([[[s[k, r, failed[r] - round(t / 5)] if failed[r] >= round(t / 5) else np.nan for t in LEADS_FS]
                        for r in range(n)] for k in range(K)])
    before[:, failed < 0] = np.nan
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / f"{first_chain}.npz", failed=failed, steps=np.array(rows), before=before,
                        frames=s[:, :, ::20].astype(np.float32), past_2_5=(longest > 2.5).any(1))
    print(first_chain, "failed", int((failed >= 0).sum()), "of", n)


def table():
    from novelty_warning import auroc, ci
    failed, before, frames, tops, times = [], [], [], [[] for _ in NAMES], [[] for _ in NAMES]
    for first in SETS:
        d = np.load(OUT / f"{first}.npz")
        failed.append(d["failed"]); before.append(d["before"]); frames.append(d["frames"])
        for k in range(K):
            for r in range(SIZE):
                q = d["steps"][(d["steps"][:, 0] == k) & (d["steps"][:, 1] == r)]
                times[k].append(q[:, 2]); tops[k].append(q[:, 3])
    failed, before, frames = np.concatenate(failed), np.concatenate(before, 1), np.concatenate(frames, 1)
    bad, good = np.flatnonzero(failed >= 0), np.flatnonzero(failed < 0)
    peak = np.array([[q[-1] if len(q) else -np.inf for q in tops[k]] for k in range(K)])

    def warning(k, runs, limit):
        """How long before failure each run first passes the limit, in fs; 0 if it never does."""
        out = []
        for r in runs:
            i = np.searchsorted(tops[k][r], limit, "right")
            out.append((failed[r] - times[k][r][i]) * 5.0 if i < len(tops[k][r]) else 0.0)
        return np.array(out)

    def measure(b, g):
        out = {}
        for share in FALSE_STOPS:
            w = [warning(k, b, np.quantile(peak[k][g], 1 - share, method="higher")) for k in range(K)]
            for t in AHEAD_FS:
                out[share, f"caught_{t}_fs_ahead"] = [float((q >= t).mean()) for q in w]
            out[share, "median_warning_fs"] = [float(np.median(q)) for q in w]
        for j, t in enumerate(LEADS_FS):
            ok = b[~np.isnan(before[0, b, j])]
            out["frames", f"auroc_{t}_fs"] = [auroc(before[k, ok, j], frames[k][g].ravel()) for k in range(K)]
        return out

    point = measure(bad, good)
    rng = np.random.default_rng(0)
    boot = [measure(rng.choice(bad, len(bad)), rng.choice(good, len(good))) for _ in range(N_BOOT)]
    out = {"what": "Two alarms allowed the same share of false stops: how early does each catch a failing run?",
           "main_number": "caught_100_fs_ahead at 10% false stops",
           "how_it_was_chosen": "after a check on the first 64 start points had favoured novelty at about that setting",
           "runs": len(failed), "failed": len(bad), "intact": len(good),
           "failed_by_set": [int((failed[i * SIZE:(i + 1) * SIZE] >= 0).sum()) for i in range(len(SETS))], "results": []}
    print(f"{len(bad)} of {len(failed)} failed, by set {out['failed_by_set']}")
    for key, v in point.items():
        both = np.array([b[key] for b in boot])
        row = {"false_stops": key[0], "measure": key[1], **dict(zip(NAMES, v)),
               **{f"{n}_ci95": ci(both[:, k]) for k, n in enumerate(NAMES)},
               **{f"novelty_minus_{n}": {"value": v[0] - v[k], "ci95": ci(both[:, 0] - both[:, k])}
                  for k, n in enumerate(NAMES) if k}}
        out["results"].append(row)
        gaps = "  ".join("{value:+.2f} [{ci95[0]:+.2f},{ci95[1]:+.2f}]".format(**row[f"novelty_minus_{n}"]) for n in NAMES[1:])
        print(f"{str(key[0]):>7} {key[1]:<20} " + " ".join(f"{x:7.2f}" for x in v) + "   novelty minus: " + gaps)
    # Luck: how often an alarm that stops 10% of good runs would go off that early in a run that is not failing.
    k_limit = [np.quantile(peak[k][good], 0.9, method="higher") for k in range(K)]
    def first(k, r):
        i = np.searchsorted(tops[k][r], k_limit[k], "right")
        return times[k][r][i] if i < len(tops[k][r]) else np.inf
    out["caught_100_fs_ahead_by_luck"] = {n: float(np.mean([np.mean([first(k, g) <= failed[b] - 20 for g in good]) for b in bad]))
                                          for k, n in enumerate(NAMES)}
    print("by luck:", out["caught_100_fs_ahead_by_luck"])
    # Limits set on two of the four sets and scored on the other two.
    out["limits_from_other_sets"] = []
    for own in ([0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]):
        there = np.isin(np.arange(len(failed)) // SIZE, own)
        g0, b1, g1 = good[there[good]], bad[~there[bad]], good[~there[good]]
        row = {"limits_from": [SETS[i] for i in own]}
        for k, n in enumerate(NAMES):
            limit = np.quantile(peak[k][g0], 0.9, method="higher")
            row[n] = {"caught": float((warning(k, b1, limit) >= 100).mean()), "false_stops": float((peak[k][g1] > limit).mean())}
        out["limits_from_other_sets"].append(row)
        print("limits from", row["limits_from"], {n: (round(row[n]["caught"], 2), round(row[n]["false_stops"], 2)) for n in ("novelty", "bond_check")})
    # The first 64 runs are the ones that raised the question, so repeat the main number without them.
    main_key = (0.10, "caught_100_fs_ahead")
    nb, ng = bad[bad >= SIZE], good[good >= SIZE]
    v = measure(nb, ng)[main_key]
    both = np.array([measure(rng.choice(nb, len(nb)), rng.choice(ng, len(ng)))[main_key] for _ in range(N_BOOT)])
    out["main_number_on_new_runs_only"] = {"failed": len(nb), "intact": len(ng), **dict(zip(NAMES, v)),
        **{f"novelty_minus_{n}_ci95": ci(both[:, 0] - both[:, k]) for k, n in enumerate(NAMES) if k}}
    print("new runs only:", out["main_number_on_new_runs_only"])
    with open(C.RESULTS_DIR / "alarm_comparison.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    run(int(sys.argv[2])) if sys.argv[1] == "run" else table()
