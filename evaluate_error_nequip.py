# ============================================================
# evaluate_error_nequip.py
#
# Error-vs-DFT benchmark for the trained NequIP model, evaluated on the
# EXACT SAME 1000-config held-out test set (data/ethanol_test.npz,
# official rMD17 split "01") used for the analytical
# FF and BP-NN in evaluate_error_jax.py -- apples-to-apples across all
# three models.
#
# (NequIP's own `nequip-train ... test` run already reports a test MAE,
# but on ITS OWN internal random split of the rMD17 data (seed=123,
# subset_len=2200) -- not necessarily the same 1000 rows as the
# official split "01" used elsewhere in this project. Re-evaluating
# here on the shared official test set is what makes the three-way
# comparison rigorous instead of "close enough".)
#
# Run with the mlpot conda env (has torch + nequip + ase):
#   conda run -n mlpot python evaluate_error_nequip.py
# ============================================================
import json
import pathlib
import time

import numpy as np
from ase import Atoms, units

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
EV_TO_KCAL_MOL = 1.0 / (units.kcal / units.mol)   # eV -> kcal/mol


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


def main():
    test = np.load(DATA_DIR / "ethanol_test.npz")
    coords = test["coords"]              # (1000, 9, 3) Angstrom
    forces_true = test["forces"]         # (1000, 9, 3) kcal/mol/Angstrom
    energy_true = test["energies_raw"]   # (1000,) kcal/mol, absolute

    baseline = np.load(DATA_DIR / "ethanol_baseline.npz")
    Z = baseline["nuclear_charges"].astype(int)

    ckpt = pinned_checkpoint()
    assert ckpt is not None, f"no checkpoint at {CHECKPOINT}"
    print(f"loading checkpoint: {ckpt}")
    calc = load_calculator(ckpt)

    n = len(coords)
    energy_pred = np.zeros(n)
    forces_pred = np.zeros_like(forces_true)

    t0 = time.time()
    for i in range(n):
        atoms = Atoms(numbers=Z, positions=coords[i])
        atoms.calc = calc
        energy_pred[i] = atoms.get_potential_energy() * EV_TO_KCAL_MOL
        forces_pred[i] = atoms.get_forces() * EV_TO_KCAL_MOL
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n}  ({time.time() - t0:.1f}s elapsed)")

    offset = np.mean(energy_true - energy_pred)
    energy_pred_aligned = energy_pred + offset

    energy_mae = float(np.mean(np.abs(energy_pred_aligned - energy_true)))
    energy_rmse = float(np.sqrt(np.mean((energy_pred_aligned - energy_true) ** 2)))
    force_mae = float(np.mean(np.abs(forces_pred - forces_true)))
    force_rmse = float(np.sqrt(np.mean((forces_pred - forces_true) ** 2)))

    print(f"\n[nequip] energy_offset_applied={offset:+.3f} kcal/mol  "
          f"E_MAE={energy_mae:.4f}  E_RMSE={energy_rmse:.4f}  "
          f"F_MAE={force_mae:.4f}  F_RMSE={force_rmse:.4f}   "
          f"({time.time() - t0:.1f}s total, n={n})")

    result = {
        "name": "nequip",
        "checkpoint": str(ckpt),
        "n_test": int(n),
        "energy_offset_kcal_mol": offset,
        "energy_mae_kcal_mol": energy_mae,
        "energy_rmse_kcal_mol": energy_rmse,
        "force_mae_kcal_mol_A": force_mae,
        "force_rmse_kcal_mol_A": force_rmse,
    }
    out_path = RESULTS_DIR / "error_nequip.json"
    out_path.write_text(json.dumps({"nequip": result}, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
