# ============================================================
# analytical_ff.py
#
# Generic (molecule-agnostic) harmonic bond + angle force field --
# the exact same math as the bond_forces/angle_forces/potential_energy
# functions already validated in md_sim_jax.py's NVE test (0.0086%
# energy drift over 5000 steps), just rewritten to take the bond/angle
# index and parameter arrays as ARGUMENTS instead of closing over
# caffeine-specific module-level globals. That's what makes it reusable
# for ethanol here without touching md_sim_jax.py or md_sim_general.py
# at all -- caffeine's analytical FF stays exactly as it was, so it's
# still there untouched for any future A/B comparison.
#
# No nonbonded (Lennard-Jones/Coulomb) terms here: for a single
# isolated molecule there ARE no inter-molecular pairs (that's the only
# thing LJ/Coulomb were used for in md_sim_jax.py -- same-molecule
# pairs were always masked out to 0 there too), so this is intentionally
# just the bonded (bond-stretch + angle-bend) part of the force field.
# ============================================================

from functools import partial
import jax.numpy as jnp
from jax import jit


@jit
def bond_energy(r, b_i, b_j, b_r0, b_K):
    """U = K*(|r_i - r_j| - r0)^2, summed over all bonds."""
    ri, rj = r[b_i], r[b_j]
    dist = jnp.linalg.norm(ri - rj, axis=-1)
    return jnp.sum(b_K * (dist - b_r0) ** 2)


@partial(jit, static_argnums=(5,))
def bond_forces(r, b_i, b_j, b_r0, b_K, n_atoms):
    """F = -dU/dr for the harmonic bond term above."""
    ri, rj = r[b_i], r[b_j]
    dr = ri - rj
    dist = jnp.linalg.norm(dr, axis=-1, keepdims=True)
    dF = 2.0 * b_K[:, None] * (dist - b_r0[:, None]) * dr / dist
    F = jnp.zeros((n_atoms, 3))
    F = F.at[b_i].add(-dF)
    F = F.at[b_j].add(dF)
    return F


@jit
def angle_energy(r, a_1, a_2, a_3, a_th0, a_K):
    """U = K*(theta - theta0)^2, summed over all angles (a_2 = vertex atom)."""
    r1 = r[a_1] - r[a_2]
    r2 = r[a_3] - r[a_2]
    ar1 = jnp.linalg.norm(r1, axis=-1)
    ar2 = jnp.linalg.norm(r2, axis=-1)
    ndot = jnp.clip(jnp.sum(r1 * r2, axis=-1) / (ar1 * ar2), -1.0, 1.0)
    th = jnp.arccos(ndot)
    return jnp.sum(a_K * (th - a_th0) ** 2)


@partial(jit, static_argnums=(6,))
def angle_forces(r, a_1, a_2, a_3, a_th0, a_K, n_atoms):
    """F = -dU/dr for the harmonic angle term above (chain-rule
    derivative on U = K*(theta-theta0)^2, identical derivation to
    md_sim_jax.py's angle_forces)."""
    r1 = r[a_1] - r[a_2]
    r2 = r[a_3] - r[a_2]
    ar1 = jnp.linalg.norm(r1, axis=-1, keepdims=True)
    ar2 = jnp.linalg.norm(r2, axis=-1, keepdims=True)
    dot = jnp.sum(r1 * r2, axis=-1, keepdims=True)
    ndot = jnp.clip(dot / (ar1 * ar2), -1.0, 1.0)
    th = jnp.arccos(ndot)
    dUdth = 2.0 * a_K[:, None] * (th - a_th0[:, None])
    denom = jnp.sqrt(jnp.maximum(1.0 - ndot ** 2, 1e-10))
    pref = dUdth / denom

    F_a1 = pref * (r2 / (ar1 * ar2) - ndot * r1 / ar1 ** 2)
    F_a3 = pref * (r1 / (ar1 * ar2) - ndot * r2 / ar2 ** 2)
    F_a2 = -(F_a1 + F_a3)

    F = jnp.zeros((n_atoms, 3))
    F = F.at[a_1].add(F_a1)
    F = F.at[a_3].add(F_a3)
    F = F.at[a_2].add(F_a2)
    return F
