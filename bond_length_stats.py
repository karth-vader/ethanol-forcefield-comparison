# ============================================================
# bond_length_stats.py
#
# Turns the bond-length check into numbers instead of three pictures.
#
# run_sim_jax.py and run_sim_nequip.py each plot the bond-length
# distribution their trajectory sampled against the DFT test set, which
# answers "does this model stay on a physically sensible part of the
# surface when you actually integrate it forward". Reading that off a
# histogram by eye is not an answer anyone can check, so this reads the
# trajectories back and reports, per bond, the mean and standard
# deviation each model sampled next to the DFT reference.
#
# Run with .venv (jax, though only numpy is used here):
#   python bond_length_stats.py   (JAX environment)
# ============================================================
import json

import numpy as np

import common as C


def _bond_labels():
    return [f"{C.ATOM_SYMBOLS[i]}{i}-{C.ATOM_SYMBOLS[j]}{j}" for i, j in C.BOND_LIST]


def _lengths(frames):
    """frames: (n_frames, n_atoms, 3) -> (n_frames, n_bonds) in Angstrom."""
    out = np.empty((len(frames), len(C.BOND_LIST)))
    for b, (i, j) in enumerate(C.BOND_LIST):
        out[:, b] = np.linalg.norm(frames[:, i, :] - frames[:, j, :], axis=-1)
    return out


def read_lammps_dump(path, n_atoms):
    """Minimal reader for the ITEM: ATOMS id type x y z dumps written here."""
    frames, buf, reading = [], [], False
    with open(path) as f:
        for line in f:
            if line.startswith("ITEM: ATOMS"):
                reading, buf = True, []
                continue
            if line.startswith("ITEM:"):
                reading = False
                continue
            if reading:
                parts = line.split()
                if len(parts) >= 5:
                    buf.append([float(parts[2]), float(parts[3]), float(parts[4])])
                    if len(buf) == n_atoms:
                        frames.append(buf)
                        reading = False
    return np.array(frames)


def read_xyz(path, n_atoms):
    frames, buf = [], []
    with open(path) as f:
        for line in f:
            parts = line.split()
            # extxyz rows here are "species x y z momenta_x momenta_y momenta_z",
            # so match on the species column rather than on a field count.
            if len(parts) >= 4 and parts[0] in ("C", "H", "O"):
                buf.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(buf) == n_atoms:
                    frames.append(buf)
                    buf = []
    return np.array(frames)


def main():
    labels = _bond_labels()
    sources = {
        "dft_test_set": C.TEST_COORDS,
        "analytical": read_lammps_dump(C.RESULTS_DIR / "traj_analytical.dump", C.N_ATOMS),
        "bp_nn": read_lammps_dump(C.RESULTS_DIR / "traj_bp_nn.dump", C.N_ATOMS),
        "nequip": read_xyz(C.RESULTS_DIR / "traj_nequip.xyz", C.N_ATOMS),
    }

    summary = {}
    for name, frames in sources.items():
        lens = _lengths(np.asarray(frames, dtype=float))
        summary[name] = {
            "n_frames": int(len(frames)),
            "bonds": {lab: {"mean_A": float(lens[:, b].mean()),
                            "std_A": float(lens[:, b].std())}
                      for b, lab in enumerate(labels)},
        }

    ref = summary["dft_test_set"]["bonds"]
    print(f"{'bond':<10}" + "".join(f"{n:>22}" for n in sources))
    for lab in labels:
        row = f"{lab:<10}"
        for name in sources:
            b = summary[name]["bonds"][lab]
            row += f"{b['mean_A']:>14.4f} +-{b['std_A']:.4f}"
        print(row)

    print("\nmean |model - DFT| over all bonds, in Angstrom:")
    for name in sources:
        if name == "dft_test_set":
            continue
        dev = np.mean([abs(summary[name]["bonds"][lab]["mean_A"] - ref[lab]["mean_A"])
                       for lab in labels])
        summary[name]["mean_abs_bond_deviation_A"] = float(dev)
        print(f"  {name:<12} {dev:.4f}")

    out = C.RESULTS_DIR / "bond_length_stats.json"
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
