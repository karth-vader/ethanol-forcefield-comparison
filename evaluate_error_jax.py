# ============================================================
# evaluate_error_jax.py
#
# Error-vs-DFT benchmark for the two JAX-side models (classical
# analytical FF, descriptor-based BP-NN) on the held-out 1000-config
# rMD17 ethanol test set. Run with the project's .venv (has jax).
#
# ENERGY METRIC CAVEAT (analytical FF only): the analytical FF is a
# hand-parameterized bonded-only force field -- it was never fit to
# reproduce DFT's absolute energy scale (it has no baseline/offset
# term at all, unlike the BP-NN which learns one implicitly via its
# bias weights). A raw MAE against DFT's absolute energy would be
# meaningless (comparing ~tens of kcal/mol to ~-97,000 kcal/mol). The
# fair, standard way to score a FF that's only correct up to an
# additive constant is to remove the single best-fit constant offset
# (= mean residual) before computing MAE/RMSE -- equivalent to asking
# "how well does this FF get RELATIVE energies across configurations
# right", which is what actually matters for MD (constant energy
# offsets don't affect dynamics at all). The BP-NN needs no such
# correction (its own offset already matches DFT's, since it was
# trained against it) but we apply the identical procedure to it too
# so the comparison is apples-to-apples.
#
# Forces have no such ambiguity -- they're physical vectors, and
# comparable directly after the analytical FF's /CONV unit fix.
# ============================================================
import json
import time

import numpy as np
import jax
import jax.numpy as jnp

import common as C
import ff_models as M

jax.config.update("jax_enable_x64", True)


def evaluate(name, energy_fn, forces_fn):
    t0 = time.time()
    coords = jnp.array(C.TEST_COORDS)
    E_pred = jax.vmap(energy_fn)(coords)
    F_pred = jax.vmap(forces_fn)(coords)
    E_pred = np.array(E_pred)
    F_pred = np.array(F_pred)

    E_true = C.TEST_ENERGY_RAW
    F_true = C.TEST_FORCES

    # Best-fit constant offset (fair for models with no absolute-energy
    # anchor; a no-op for models that already match DFT's scale).
    offset = np.mean(E_true - E_pred)
    E_pred_aligned = E_pred + offset

    energy_mae = float(np.mean(np.abs(E_pred_aligned - E_true)))
    energy_rmse = float(np.sqrt(np.mean((E_pred_aligned - E_true) ** 2)))
    force_mae = float(np.mean(np.abs(F_pred - F_true)))
    force_rmse = float(np.sqrt(np.mean((F_pred - F_true) ** 2)))

    dt = time.time() - t0
    print(f"[{name}] energy_offset_applied={offset:+.3f} kcal/mol  "
          f"E_MAE={energy_mae:.4f}  E_RMSE={energy_rmse:.4f}  "
          f"F_MAE={force_mae:.4f}  F_RMSE={force_rmse:.4f}   ({dt:.1f}s, n={len(E_true)})")

    return {
        "name": name,
        "n_test": int(len(E_true)),
        "energy_offset_kcal_mol": offset,
        "energy_mae_kcal_mol": energy_mae,
        "energy_rmse_kcal_mol": energy_rmse,
        "force_mae_kcal_mol_A": force_mae,
        "force_rmse_kcal_mol_A": force_rmse,
    }


if __name__ == "__main__":
    results = {}
    results["analytical"] = evaluate("analytical", M.analytical_energy, M.analytical_forces)
    results["bp_nn"] = evaluate("bp_nn", M.bp_nn_energy, M.bp_nn_forces)

    out_path = C.RESULTS_DIR / "error_jax_models.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}")
