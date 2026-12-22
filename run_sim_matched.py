# ============================================================
# run_sim_matched.py
#
# All three force fields under ONE integrator, at the temperature the
# DFT reference was sampled at.
#
# run_sim_jax.py and run_sim_nequip.py run at 300 K, under two different
# integrators. The reference geometries come from MD17, whose ab initio
# MD was run at 500 K (Chmiela et al. 2017). Comparing 300 K widths with
# 500 K widths charges the temperature difference to the model, so those
# trajectories cannot say how good a model's distribution is.
#
# Here every model gets the same BAOAB Langevin code, the same 0.5 fs
# step, friction, length and number of independent chains, and the same
# starting geometries and random numbers. Only the forces differ.
#
#   python run_sim_matched.py analytical          (JAX environment)
#   python run_sim_matched.py bp_nn               (JAX environment)
#   python run_sim_matched.py nequip --chains 0 1 (NequIP environment)
#   python run_sim_matched.py nequip --merge      (after all chains ran)
# ============================================================
import argparse
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).parent.resolve()
OUT = HERE / "results" / "matched"
KB = 0.0019872042586042064    # kcal/mol/K
ACC = 418.4                   # kcal/mol/A/amu -> A/ps^2
MASS = {1: 1.008, 6: 12.011, 8: 15.999}

N_CHAINS = 8
DT = 0.0005                   # ps
GAMMA = 10.0                  # 1/ps
EQUIL = 4000                  # 2 ps, discarded
STEPS = 40000                 # 20 ps kept per chain
EVERY = 40                    # one frame per 20 fs


def forces_jax(name):
    import jax
    import ff_models as M
    f = jax.jit(jax.vmap(M.MODELS[name]["forces"]))
    return lambda x: np.asarray(f(x))


def forces_nequip(z):
    from ase import Atoms, units
    from run_sim_nequip import load_calculator, CHECKPOINT
    calc = load_calculator(CHECKPOINT)
    atoms = Atoms(numbers=z, positions=np.zeros((len(z), 3)))
    atoms.calc = calc
    to_kcal = units.mol / units.kcal

    def f(x):
        out = np.empty_like(x)
        for c in range(len(x)):
            atoms.set_positions(x[c])
            out[c] = atoms.get_forces() * to_kcal
        return out
    return f


def baoab(forces, x0, m, temp, chains, equil, steps, every):
    """Langevin BAOAB. Each chain owns its random stream, so chains may be run apart."""
    rngs = [np.random.default_rng([7, c]) for c in chains]
    im = m[None, :, None]
    sig = np.sqrt(KB * temp * ACC / im)
    c1 = np.exp(-GAMMA * DT)
    c2 = np.sqrt(1 - c1 ** 2)
    x = x0.copy()
    draw = lambda: np.stack([r.standard_normal(x.shape[1:]) for r in rngs])
    v = sig * draw()
    a = ACC * forces(x) / im
    keep, ke = [], []
    for s in range(1, equil + steps + 1):
        v = v + 0.5 * DT * a
        x = x + 0.5 * DT * v
        v = c1 * v + c2 * sig * draw()
        x = x + 0.5 * DT * v
        a = ACC * forces(x) / im
        v = v + 0.5 * DT * a
        if s > equil and s % every == 0:
            keep.append(x.astype(np.float32))
            ke.append((im * v ** 2).sum((1, 2)) / (3 * len(m) * KB * ACC))
    return np.stack(keep, 1), np.stack(ke, 1)     # (chain, frame, atom, 3), (chain, frame)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["analytical", "bp_nn", "nequip"])
    p.add_argument("--temp", type=float, default=500.0)
    p.add_argument("--chains", type=int, nargs="*", default=list(range(N_CHAINS)))
    p.add_argument("--merge", action="store_true")
    p.add_argument("--time-only", action="store_true")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    final = OUT / f"{a.model}_{a.temp:.0f}K.npz"
    part = lambda c: OUT / f"part_{a.model}_{a.temp:.0f}K_{c}.npz"
    if a.merge:
        d = [np.load(part(c)) for c in range(N_CHAINS)]
        np.savez_compressed(final, coords=np.concatenate([q["coords"] for q in d]), T=np.concatenate([q["T"] for q in d]))
        for c in range(N_CHAINS):
            part(c).unlink()
        print("wrote", final)
        return
    z = np.load(HERE / "data" / "ethanol_baseline.npz")["nuclear_charges"].astype(int)
    ref = np.load(HERE / "data" / "ethanol_test.npz")["coords"].astype(float)
    m = np.array([MASS[int(q)] for q in z])
    x0 = ref[[c * 100 for c in a.chains]]          # spread over the test set, same for every model
    f = forces_nequip(z) if a.model == "nequip" else forces_jax(a.model)
    t = time.time()
    n = (20, 100) if a.time_only else (EQUIL, STEPS)
    X, T = baoab(f, x0, m, a.temp, a.chains, *n, EVERY)
    print(f"{a.model}: {sum(n)} steps x {len(a.chains)} chains in {time.time() - t:.1f}s, mean T {T.mean():.1f} K")
    if a.time_only:
        return
    if len(a.chains) == N_CHAINS:
        np.savez_compressed(final, coords=X, T=T)
    else:
        for i, c in enumerate(a.chains):
            np.savez_compressed(part(c), coords=X[i:i + 1], T=T[i:i + 1])


if __name__ == "__main__":
    main()
