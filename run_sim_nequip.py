# ============================================================
# run_sim_nequip.py
#
# NVT (Langevin) MD simulation using the trained NequIP potential,
# same idea/length as run_sim_jax.py's two runs (same starting DFT
# geometry, same target temperature) so all three trajectories are
# directly comparable. Adapted from nequip_ethanol/md_nequip.py, just
# retargeted to write into results/ instead of
# nequip_ethanol/md_out/, and trimmed to the same 20000-step / 300K
# settings used for the other two models.
#
# Run with the mlpot conda env:
#   conda run -n mlpot python run_sim_nequip.py
# ============================================================
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ase import Atoms, units
from ase.io import write as ase_write
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary, ZeroRotation

from nequip.utils.global_state import set_global_state
from nequip.model import ModelFromCheckpoint
from nequip.data.transforms import ChemicalSpeciesToAtomTypeMapper, NeighborListTransform
from nequip.integrations.ase import NequIPCalculator

HERE = pathlib.Path(__file__).parent.resolve()
DATA_DIR = HERE / "data"
WEIGHTS_DIR = HERE / "weights"
RESULTS_DIR = HERE / "results"
RESULTS_DIR.mkdir(exist_ok=True)

CUTOFF_RADIUS = 5.0
TYPE_NAMES = ["C", "H", "O"]

T0 = 300.0
N_STEPS = 20000
DT_FS = 0.5
FRICTION = 0.01
DUMP_EVERY = 20
SEED = 1
START_FRAME = 0   # same DFT frame used as r0 elsewhere in this folder


# The checkpoint is pinned by name, not picked as the newest file on disk.
# The earlier version of this script globbed outputs/*/*/best.ckpt and took the
# most recently modified one, which meant the reported numbers silently depended
# on which training run happened to have been touched last. The weights here are
# the run that produced results/error_nequip.json.
CHECKPOINT = WEIGHTS_DIR / "nequip_ethanol_best.ckpt"


def pinned_checkpoint():
    return CHECKPOINT if CHECKPOINT.exists() else None


def load_calculator(ckpt_path):
    set_global_state()
    model = ModelFromCheckpoint(str(ckpt_path), compile_mode="eager")
    if hasattr(model, "keys"):
        model = model[list(model.keys())[0]]
    model.eval()
    transforms = [
        ChemicalSpeciesToAtomTypeMapper(
            chemical_species_to_atom_type_map={s: s for s in TYPE_NAMES},
            model_type_names=TYPE_NAMES,
        ),
        NeighborListTransform(r_max=CUTOFF_RADIUS),
    ]
    return NequIPCalculator(model=model, device="cpu", transforms=transforms)


BONDS = {
    "C-C": [(0, 1)],
    "C-O": [(0, 2)],
    "C-H": [(0, 3), (0, 4), (1, 5), (1, 6), (1, 7)],
    "O-H": [(2, 8)],
}


def bond_lengths(coords, pairs):
    out = []
    for i, j in pairs:
        d = coords[:, i, :] - coords[:, j, :]
        out.append(np.linalg.norm(d, axis=-1))
    return np.concatenate(out)


def main():
    rng = np.random.default_rng(SEED)

    ckpt = pinned_checkpoint()
    assert ckpt is not None, f"no checkpoint at {CHECKPOINT}"
    print(f"force field: {ckpt}")

    test = np.load(DATA_DIR / "ethanol_test.npz")
    baseline = np.load(DATA_DIR / "ethanol_baseline.npz")
    Z = baseline["nuclear_charges"].astype(int)
    coords = test["coords"]   # (1000, 9, 3) -- the SAME held-out DFT test set
                                # used by evaluate_error_nequip.py / run_sim_jax.py's bond-length reference

    atoms = Atoms(numbers=Z, positions=coords[START_FRAME])
    atoms.center(vacuum=10.0)
    atoms.calc = load_calculator(ckpt)

    e0 = atoms.get_potential_energy()
    print(f"start frame {START_FRAME}: E_pred = {e0:.4f} eV")

    MaxwellBoltzmannDistribution(atoms, temperature_K=T0, rng=rng)
    Stationary(atoms)
    ZeroRotation(atoms)

    dyn = Langevin(atoms, timestep=DT_FS * units.fs, temperature_K=T0,
                    friction=FRICTION / units.fs, rng=rng)

    logf = open(RESULTS_DIR / "md_nequip.log", "w")
    logf.write("# step   time_ps      PE_eV        KE_eV        T_K\n")
    traj_frames = []

    def report():
        step = dyn.nsteps
        ke = atoms.get_kinetic_energy()
        pe = atoms.get_potential_energy()
        T = ke / (1.5 * units.kB * len(atoms))
        t_ps = step * DT_FS / 1000.0
        line = f"{step:7d} {t_ps:9.4f} {pe:12.5f} {ke:12.5f} {T:9.2f}"
        logf.write(line + "\n")
        logf.flush()
        traj_frames.append(atoms.copy())

    dyn.attach(report, interval=DUMP_EVERY)
    report()
    dyn.run(N_STEPS)
    logf.close()

    ase_write(RESULTS_DIR / "traj_nequip.xyz", traj_frames)
    print(f"wrote {len(traj_frames)} frames -> {RESULTS_DIR / 'traj_nequip.xyz'}")

    md_coords = np.stack([f.get_positions() for f in traj_frames])
    burn = len(md_coords) // 5
    md_coords = md_coords[burn:]

    ref_idx = rng.choice(len(coords), size=min(1000, len(coords)), replace=False)
    ref_coords = coords[ref_idx]

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (name, pairs) in zip(axes.flat, BONDS.items()):
        md_d = bond_lengths(md_coords, pairs)
        ref_d = bond_lengths(ref_coords, pairs)
        lo, hi = min(md_d.min(), ref_d.min()), max(md_d.max(), ref_d.max())
        bins = np.linspace(lo, hi, 60)
        ax.hist(ref_d, bins=bins, density=True, alpha=0.5, label="DFT (rMD17 test set)")
        ax.hist(md_d, bins=bins, density=True, alpha=0.5, label="NequIP MD")
        ax.set_title(f"{name}   mean DFT {ref_d.mean():.3f} / MD {md_d.mean():.3f} Å")
        ax.set_xlabel("bond length [Å]")
        ax.legend(fontsize=8)
    fig.suptitle(f"ethanol bond lengths: NequIP NVT MD @ {T0:.0f} K vs DFT test set")
    fig.tight_layout()
    png = RESULTS_DIR / "bond_lengths_nequip.png"
    fig.savefig(png, dpi=130)
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
