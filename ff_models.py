# ============================================================
# ff_models.py
#
# The two force fields that can be evaluated purely in JAX (no torch,
# runs in .venv): the classical analytical bond+angle FF, and the
# trained Behler-Parrinello descriptor-based NN. Both exposed as
# energy(r) -> kcal/mol, forces(r) -> kcal/mol/Angstrom, r: (9,3)
# Angstrom -- i.e. the SAME units DFT reports in, so predictions can be
# compared to ground truth directly (module docstring in common.py
# explains the /CONV unit fix needed for the analytical FF).
#
# NequIP is deliberately NOT here: it lives in a separate conda env
# (mlpot, has torch+nequip) that this project's .venv doesn't have, so
# its evaluation/simulation scripts are standalone files run with that
# env's python instead of importing this module.
# ============================================================

import numpy as np
import jax
import jax.numpy as jnp

import common as C

jax.config.update("jax_enable_x64", True)


# ------------------------------------------------------------
# Classical analytical FF (harmonic bonds + angles), converted to real
# kcal/mol units.
# ------------------------------------------------------------
@jax.jit
def analytical_energy(r):
    raw = (C.aff.bond_energy(r, C.B_I, C.B_J, C.B_R0, C.B_K) +
           C.aff.angle_energy(r, C.A_1, C.A_2, C.A_3, C.A_TH0, C.A_K))
    return raw / C.CONV


@jax.jit
def analytical_forces(r):
    raw = (C.aff.bond_forces(r, C.B_I, C.B_J, C.B_R0, C.B_K, C.N_ATOMS) +
           C.aff.angle_forces(r, C.A_1, C.A_2, C.A_3, C.A_TH0, C.A_K, C.N_ATOMS))
    return raw / C.CONV


# ------------------------------------------------------------
# Descriptor-based (wACSF) NN, loading the weights already trained by
# the parent project (weights/ethanol_nn_ff_params.npz). Loaded by absolute
# path so this does not depend on cwd.
# ------------------------------------------------------------
_PARAM_FILE = C.WEIGHTS_DIR / "ethanol_nn_ff_params.npz"
_d = np.load(_PARAM_FILE)

_layer_sizes = _d["layer_sizes"].tolist()
_n_layers = len(_layer_sizes) - 1
_NN_PARAMS = [(jnp.array(_d[f"W{i}"]), jnp.array(_d[f"b{i}"])) for i in range(_n_layers)]
_DESC_MEAN = jnp.array(_d["desc_mean"])
_DESC_STD = jnp.array(_d["desc_std"])
_TYPE_ONEHOT = jnp.array(_d["type_onehot"])
_Z_ATOMS_NN = jnp.array(_d["nuclear_charges"])
_NN_E_BASELINE = float(_d["E_baseline_const"])
assert abs(_NN_E_BASELINE - C.E_BASELINE_CONST) < 1e-6, "NN was trained on a different baseline"

print(f"[ff_models] loaded {_PARAM_FILE.name}: MLP layer sizes {_layer_sizes}")


def _mlp_forward(params, x):
    h = x
    for (W, b) in params[:-1]:
        h = jnp.tanh(h @ W + b)
    W_out, b_out = params[-1]
    return (h @ W_out + b_out)[0]


def _nn_atomic_inputs(r):
    desc = C.bpd.compute_wacsf(r, _Z_ATOMS_NN)
    desc_norm = (desc - _DESC_MEAN) / _DESC_STD
    return jnp.concatenate([_TYPE_ONEHOT, desc_norm], axis=-1)


@jax.jit
def bp_nn_residual_energy(r):
    x = _nn_atomic_inputs(r)
    atomic_e = jax.vmap(lambda xi: _mlp_forward(_NN_PARAMS, xi))(x)
    return jnp.sum(atomic_e)


@jax.jit
def bp_nn_energy(r):
    """Absolute energy (baseline added back), kcal/mol -- directly
    comparable to DFT's raw total energy."""
    return bp_nn_residual_energy(r) + _NN_E_BASELINE


@jax.jit
def bp_nn_forces(r):
    return -jax.grad(bp_nn_residual_energy)(r)


MODELS = {
    "analytical": {"energy": analytical_energy, "forces": analytical_forces,
                   "has_absolute_energy": False},
    "bp_nn": {"energy": bp_nn_energy, "forces": bp_nn_forces,
              "has_absolute_energy": True},
}
