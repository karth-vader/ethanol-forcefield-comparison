# ============================================================
# run_sim_jax.py
#
# NVT (thermostatted) MD simulation for the two JAX-side force fields
# (classical analytical FF, descriptor-based BP-NN), starting from the
# same real DFT geometry, same random initial velocities (matched
# directions, common.py's initial_velocities). Same velocity-Verlet +
# velocity-rescaling-thermostat integrator validated in
# the parent project's NVT script, trimmed to a shorter run and writing its
# own trajectory dump, energy log and bond-length plot into results/.
#
# Run in the JAX environment (requirements-jax.txt): python run_sim_jax.py
# ============================================================
import time

import numpy as np
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as C
import ff_models as M

T0 = 300.0
N_STEPS = 20000
LOG_EVERY = 10
DUMP_EVERY = 100   # write a full-geometry trajectory frame this often


def rescale_temperature(v, T_target, kb, accel_scale):
    KE = 0.5 * jnp.sum(C.MASSES[:, None] * v ** 2) / accel_scale
    n_dof = 3 * C.N_ATOMS
    T_now = (2.0 / n_dof) * KE / kb
    lam = jnp.sqrt(T_target / T_now)
    lam = (lam - 1.0) * 0.5 + 1.0
    return lam * v


def run_nvt(name, r, v, forces_fn, accel_scale, kb, T0, n_steps):
    a = accel_scale * forces_fn(r) / C.MASSES[:, None]
    traj = [np.array(r)]
    bond_log = []
    equil = n_steps // 5

    dump_path = C.RESULTS_DIR / f"traj_{name}.dump"
    log_path = C.RESULTS_DIR / f"md_{name}.log"
    logf = open(log_path, "w")
    logf.write("# step  time_ps  T_K\n")

    t0 = time.time()
    with open(dump_path, "w") as dumpf:
        for step in range(n_steps):
            r_new = r + C.dt * v + 0.5 * C.dt * C.dt * a
            a_new = accel_scale * forces_fn(r_new) / C.MASSES[:, None]
            v_new = v + 0.5 * C.dt * (a + a_new)
            v_new = rescale_temperature(v_new, T0, kb, accel_scale)
            r, v, a = r_new, v_new, a_new

            if step > equil and step % LOG_EVERY == 0:
                bl = jnp.linalg.norm(r[C.B_I] - r[C.B_J], axis=-1)
                bond_log.append(np.array(bl))

            if step % DUMP_EVERY == 0:
                KE = 0.5 * jnp.sum(C.MASSES[:, None] * v ** 2) / accel_scale
                T_now = (2.0 / (3 * C.N_ATOMS)) * KE / kb
                t_ps = step * C.dt
                logf.write(f"{step:8d} {t_ps:10.4f} {float(T_now):9.2f}\n")
                _write_lammps_dump(dumpf, step, np.array(r))

    logf.close()
    print(f"[{name}] {n_steps} steps in {time.time()-t0:.1f}s -> {dump_path.name}, {log_path.name}")
    return np.array(bond_log)


def _write_lammps_dump(f, step, r):
    f.write("ITEM: TIMESTEP\n")
    f.write(f"{step}\n")
    f.write("ITEM: NUMBER OF ATOMS\n")
    f.write(f"{C.N_ATOMS}\n")
    f.write("ITEM: BOX BOUNDS pp pp pp\n")
    lo, hi = r.min() - 5, r.max() + 5
    for _ in range(3):
        f.write(f"{lo:.3f} {hi:.3f}\n")
    f.write("ITEM: ATOMS id type x y z\n")
    for i, (x, y, z) in enumerate(r):
        f.write(f"{i+1} {int(C.Z_ATOMS[i])} {x:.5f} {y:.5f} {z:.5f}\n")


def main():
    v0_analytical, v0_kcal = C.initial_velocities(T0, seed=1)

    # Both models get accel_scale=C.CONV and kb=C.KB_KCAL, because ff_models
    # returns BOTH of them in kcal/mol/Angstrom -- analytical_forces divides the
    # raw analytical-unit force by CONV so it can be scored against DFT.
    #
    # This line used to read accel_scale=1.0, kb=C.KB_ANALYTICAL, carried over
    # from md_sim_ethanol_nvt.py, which was fed the raw analytical-unit forces
    # directly. Against the converted forces that scaling draws the initial
    # velocities from a distribution CONV = 418.4 times too energetic, so the
    # analytical FF ran at an effective ~125,000 K and the molecule came apart:
    # a mean C-C bond of 2.90 A against DFT's 1.54 A. Energy was conserved the
    # whole time, which is why nothing looked wrong in the temperature log --
    # the thermostat reported a steady 300 K on its own inconsistent scale.
    # With the scaling fixed the same run gives C-C 1.536 A.
    print("Running analytical-FF NVT trajectory...")
    bl_ana = run_nvt("analytical", C.r0, v0_kcal, M.analytical_forces,
                      accel_scale=C.CONV, kb=C.KB_KCAL, T0=T0, n_steps=N_STEPS)

    print("Running BP-NN NVT trajectory...")
    bl_nn = run_nvt("bp_nn", C.r0, v0_kcal, M.bp_nn_forces,
                     accel_scale=C.CONV, kb=C.KB_KCAL, T0=T0, n_steps=N_STEPS)

    # Bond-length distributions vs DFT test-set geometries, grouped by
    # bond type.
    bond_types = [frozenset([C.ATOM_SYMBOLS[i], C.ATOM_SYMBOLS[j]])
                  for i, j in zip([int(x) for x in C.B_I], [int(x) for x in C.B_J])]
    unique_types = sorted(set(bond_types), key=lambda t: sorted(t))

    dft_coords = C.TEST_COORDS
    dft_bonds = {
        btype: np.concatenate([
            np.linalg.norm(dft_coords[:, i, :] - dft_coords[:, j, :], axis=-1)
            for k, (i, j) in enumerate(zip([int(x) for x in C.B_I], [int(x) for x in C.B_J]))
            if bond_types[k] == btype
        ])
        for btype in unique_types
    }

    fig, axes = plt.subplots(1, len(unique_types), figsize=(4.2 * len(unique_types), 4))
    if len(unique_types) == 1:
        axes = [axes]
    for ax, btype in zip(axes, unique_types):
        cols = [k for k, t in enumerate(bond_types) if t == btype]
        label = "-".join(sorted(btype))
        ax.hist(dft_bonds[btype], bins=40, alpha=0.5, density=True, label="DFT (rMD17)", color="tab:gray")
        ax.hist(bl_ana[:, cols].ravel(), bins=40, alpha=0.5, density=True, label="Analytical FF MD", color="tab:blue")
        ax.hist(bl_nn[:, cols].ravel(), bins=40, alpha=0.5, density=True, label="BP-NN MD", color="tab:orange")
        ax.set_title(f"{label} bond length")
        ax.set_xlabel("Angstrom")
        ax.legend(fontsize=7)
    fig.suptitle(f"NVT MD @ {T0:.0f} K, {N_STEPS} steps: sampled bond lengths vs. DFT reference")
    fig.tight_layout()
    png = C.RESULTS_DIR / "bond_lengths_jax_models.png"
    fig.savefig(png, dpi=150)
    print(f"Wrote {png}")


if __name__ == "__main__":
    main()
