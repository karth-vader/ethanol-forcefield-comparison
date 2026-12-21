# ============================================================
# live_view_all.py
#
# Live, three-panel 3D animation replaying the trajectories already
# produced by run_sim_jax.py (analytical FF, BP-NN) and
# run_sim_nequip.py (NequIP) side by side -- same visual style as
# the parent project's live viewer, extended to three panels.
#
# This REPLAYS the saved trajectories rather than re-stepping the
# physics live: the analytical FF / BP-NN need jax (.venv) and NequIP
# needs torch (mlpot env) -- two mutually-exclusive environments in
# this project, so there's no single Python process that can step all
# three integrators live. Replaying the already-computed (and already
# validated, see results/bond_lengths_*.png) trajectories sidesteps
# that entirely, needs only numpy/matplotlib, and shows the exact same
# physics that was actually run.
#
# Note the three trajectories are NOT on the same physical clock: the
# analytical FF / BP-NN runs cover 2 ps (20000 steps * 0.0001 ps),
# while the NequIP run covers 10 ps (20000 steps * 0.5 fs) -- each
# panel's title shows its own elapsed time, and each loops
# independently once it reaches its last saved frame. This is a
# qualitative side-by-side viewer, not a synchronized-time comparison
# (that's what results/bond_lengths_*.png and compare_all.py's error
# numbers are for).
#
# Run (needs a display -- don't use MPLBACKEND=Agg):
#   python live_view_all.py   (JAX environment)
# ============================================================
import pathlib

import numpy as np
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).parent.resolve()
RESULTS = HERE / "results"

Z_TO_SYMBOL = {1: "H", 6: "C", 8: "O"}
ATOM_SYMBOLS = ["C", "C", "O", "H", "H", "H", "H", "H", "H"]   # rMD17 ethanol atom order
BOND_PAIRS = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7), (2, 8)]  # C-C,C-O,C-H x2,C-H x3,O-H

DT_ANALYTICAL_PS = 0.0001 * 100    # dt * DUMP_EVERY, from run_sim_jax.py
DT_BP_NN_PS = 0.0001 * 100
DT_NEQUIP_PS = 0.0005 * 20         # 0.5 fs * DUMP_EVERY, from run_sim_nequip.py


def parse_lammps_dump(path):
    """Returns (n_frames, n_atoms, 3) array of coordinates."""
    lines = path.read_text().splitlines()
    frames = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("ITEM: TIMESTEP"):
            n = int(lines[i + 3])
            coords = np.zeros((n, 3))
            for k in range(n):
                parts = lines[i + 9 + k].split()
                idx = int(parts[0]) - 1
                coords[idx] = [float(parts[2]), float(parts[3]), float(parts[4])]
            frames.append(coords)
            i += 9 + n
        else:
            i += 1
    return np.array(frames)


def parse_xyz_multi(path):
    lines = path.read_text().splitlines()
    frames = []
    i = 0
    while i < len(lines):
        n = int(lines[i].strip())
        coords = np.zeros((n, 3))
        for k in range(n):
            parts = lines[i + 2 + k].split()
            coords[k] = [float(parts[1]), float(parts[2]), float(parts[3])]
        frames.append(coords)
        i += 2 + n
    return np.array(frames)


def recenter(frames):
    """Remove center-of-mass drift so each panel's view stays fixed on
    the molecule instead of drifting off-frame."""
    com = frames.mean(axis=1, keepdims=True)
    return frames - com


def main():
    print("Loading saved trajectories...")
    traj_ana = recenter(parse_lammps_dump(RESULTS / "traj_analytical.dump"))
    traj_nn = recenter(parse_lammps_dump(RESULTS / "traj_bp_nn.dump"))
    traj_neq = recenter(parse_xyz_multi(RESULTS / "traj_nequip.xyz"))
    print(f"  analytical: {len(traj_ana)} frames, bp_nn: {len(traj_nn)} frames, "
          f"nequip: {len(traj_neq)} frames")

    color_map = {"H": "#FFFFFF", "O": "#FF2200", "C": "#404040"}
    size_map = {"H": 60, "O": 220, "C": 200}
    colors = [color_map[s] for s in ATOM_SYMBOLS]
    sizes = [size_map[s] for s in ATOM_SYMBOLS]

    plt.ion()
    fig = plt.figure(figsize=(15, 5.5))
    axes = [fig.add_subplot(1, 3, k + 1, projection="3d") for k in range(3)]
    fig.patch.set_facecolor("black")

    HALF_WINDOW = 2.5

    def draw(ax, r, title):
        ax.cla()
        ax.set_xlim(-HALF_WINDOW, HALF_WINDOW)
        ax.set_ylim(-HALF_WINDOW, HALF_WINDOW)
        ax.set_zlim(-HALF_WINDOW, HALF_WINDOW)
        ax.set_facecolor("black")
        for i, j in BOND_PAIRS:
            ax.plot([r[i, 0], r[j, 0]], [r[i, 1], r[j, 1]], [r[i, 2], r[j, 2]],
                     color="gray", linewidth=1.5)
        ax.scatter3D(r[:, 0], r[:, 1], r[:, 2], c=colors, s=sizes,
                     edgecolors="gray", linewidths=0.3, depthshade=True)
        ax.set_title(title, color="white", fontsize=10)
        ax.set_axis_off()

    print("Playing (close the window to stop)...")
    frame = 0
    while plt.fignum_exists(fig.number):
        i_ana = frame % len(traj_ana)
        i_nn = frame % len(traj_nn)
        i_neq = frame % len(traj_neq)

        draw(axes[0], traj_ana[i_ana], f"Classical FF  |  t={i_ana * DT_ANALYTICAL_PS:.2f} ps")
        draw(axes[1], traj_nn[i_nn], f"Descriptor NN (BP)  |  t={i_nn * DT_BP_NN_PS:.2f} ps")
        draw(axes[2], traj_neq[i_neq], f"NequIP (equivariant GNN)  |  t={i_neq * DT_NEQUIP_PS:.2f} ps")

        fig.suptitle("Ethanol NVT @ 300K -- three force fields, replayed side by side", color="white")
        plt.pause(0.03)
        frame += 1

    plt.ioff()


if __name__ == "__main__":
    main()
