# ============================================================
# bp_descriptors.py
#
# Behler-Parrinello-style atom-centered symmetry functions (ACSF),
# specifically the *weighted* ACSF (wACSF) variant of Gastegger et al.
# (J. Chem. Phys. 148, 241709, 2018).
#
# WHY wACSF INSTEAD OF CLASSIC BP SYMMETRY FUNCTIONS:
# The original Behler-Parrinello scheme needs a separate symmetry
# function *per pair/triplet of element types* (e.g. a G2 for C-C
# neighbors, another for C-O, another for C-H, ...), so the descriptor
# size grows combinatorially with the number of elements. wACSF instead
# weights each neighbor's contribution by its nuclear charge Z, folding
# the element identity into the sum itself. This gives ONE compact
# descriptor whose size doesn't depend on how many elements are present
# -- much simpler to implement correctly, and plenty expressive for a
# 3-element, 9-atom molecule like ethanol (C2H6O). We still concatenate
# the central atom's own one-hot element type onto the descriptor
# (below, in train_ff_ethanol.py) so the network can tell a carbon and
# an oxygen apart even if their local wACSF pattern were ever similar.
#
# Everything here is written with jax.numpy so it is automatically
# differentiable -- train_ff_ethanol.py gets forces "for free" as
# F = -d(energy)/d(r), where energy is built from these descriptors,
# by calling jax.grad straight through this module.
# ============================================================

import jax.numpy as jnp


def cutoff_fn(dist, Rc):
    """
    Smooth cutoff function (Behler 2011, Eq. 3).

    Goes smoothly from 1 (at dist=0) to 0 (at dist=Rc) with zero
    derivative at the cutoff -- this is what makes the descriptor (and
    therefore the energy and forces built from it) continuous and
    differentiable as an atom crosses the cutoff radius, instead of
    jumping discontinuously the way a hard distance cutoff would.
    """
    inside = dist < Rc
    # jnp.where evaluates BOTH branches everywhere (that's how autodiff-
    # friendly conditionals work in JAX), so we clip the cosine argument
    # to avoid inf/nan gradients from the unused branch at large dist.
    safe_dist = jnp.minimum(dist, Rc)
    fc = 0.5 * (jnp.cos(jnp.pi * safe_dist / Rc) + 1.0)
    return jnp.where(inside, fc, 0.0)


def pairwise_distances(r):
    """
    r: (n_atoms, 3) Cartesian coordinates.
    Returns:
      dist  (n_atoms, n_atoms) -- dist[i,j] = |r_j - r_i|, with the
            diagonal offset by +1.0 before the sqrt so that d(sqrt)/dx
            stays finite at x=0 (the diagonal is never used physically
            -- every symmetry function below explicitly zeros out i==j
            contributions -- but JAX still differentiates through the
            sqrt at those entries, so we need it to not blow up to inf).
      dvec  (n_atoms, n_atoms, 3) -- dvec[i,j] = r_j - r_i
    """
    n = r.shape[0]
    dvec = r[None, :, :] - r[:, None, :]           # dvec[i,j] = r_j - r_i
    dist2 = jnp.sum(dvec ** 2, axis=-1) + jnp.eye(n)  # +1.0 on diagonal only
    dist = jnp.sqrt(dist2)
    return dist, dvec


def radial_wacsf(dist, Z, etas, Rs, Rc):
    """
    Weighted radial symmetry function (wACSF G2), one value per (atom, eta).

        G2_i(eta) = sum_{j != i}  Z_j * exp(-eta * (r_ij - Rs)^2) * fc(r_ij)

    dist: (n,n) pairwise distances
    Z:    (n,)  nuclear charge of each atom (the WEIGHT -- this is what
                lets one function stand in for "sum over C neighbors" +
                "sum over O neighbors" + "sum over H neighbors" at once)
    etas: 1-D array of Gaussian widths (1/Angstrom^2) -- each eta probes
          a different distance shell; several etas together sketch out
          a coarse radial density profile around each atom.
    Rs:   Gaussian center (Angstrom) -- 0.0 here (Gastegger et al. show a
          handful of etas with Rs=0 is nearly as expressive as varying
          both, and it's one fewer hyperparameter to hand-tune).
    Rc:   cutoff radius (Angstrom)

    Returns: (n_atoms, n_etas)
    """
    n = dist.shape[0]
    off_diag = 1.0 - jnp.eye(n)                 # zero out the i==j term
    fc = cutoff_fn(dist, Rc)                    # (n,n)
    etas = jnp.asarray(etas)[:, None, None]      # (n_eta,1,1) for broadcasting
    gauss = jnp.exp(-etas * (dist[None, :, :] - Rs) ** 2)   # (n_eta,n,n)
    weighted = gauss * fc[None, :, :] * off_diag[None, :, :] * Z[None, None, :]
    G2 = jnp.sum(weighted, axis=-1)              # sum over neighbor j -> (n_eta, n)
    return G2.T                                   # (n, n_eta)


def angular_wacsf(r, dist, dvec, Z, etas, zetas, lambdas, Rc):
    """
    Weighted angular symmetry function (wACSF G4), one value per
    (atom, eta, zeta, lambda) combination:

        G4_i(eta,zeta,lam) = 2^(1-zeta) * sum_{j,k != i, j != k}
              Z_j * Z_k
            * (1 + lam*cos(theta_ijk))^zeta
            * exp(-eta * (r_ij^2 + r_ik^2 + r_jk^2))
            * fc(r_ij) * fc(r_ik) * fc(r_jk)

    theta_ijk is the angle at atom i between the bonds to j and k, so
    this function encodes 3-body (bond-angle-like) information the
    purely radial G2 above can't see -- important for ethanol, where
    e.g. the H-C-H and C-C-O angles matter a lot for the energy.

    The sum above is over ORDERED (j,k) pairs with j!=k, which double
    counts each unordered pair {j,k} (since the summand is symmetric
    under swapping j and k) -- we correct for that with an extra 0.5
    factor rather than trying to build a j<k index mask, since the
    fully-vectorized ordered-pair tensor is simpler and, for a 9-atom
    molecule, only 9^3=729 elements -- trivially cheap either way.

    Returns: (n_atoms, n_eta*n_zeta*n_lambda)
    """
    n = r.shape[0]
    idx = jnp.arange(n)
    # mask3[i,j,k] = True where j!=i, k!=i, j!=k
    mask3 = ((idx[:, None, None] != idx[None, :, None]) &
             (idx[:, None, None] != idx[None, None, :]) &
             (idx[None, :, None] != idx[None, None, :])).astype(dist.dtype)

    fc = cutoff_fn(dist, Rc)                         # (n,n)
    dist2 = dist ** 2

    # cos(theta_ijk) = (r_j-r_i) . (r_k-r_i) / (|r_ij| |r_ik|)
    dot_jk = jnp.einsum('ijc,ikc->ijk', dvec, dvec)   # (n,n,n): dvec[i,j].dvec[i,k]
    cos_theta = dot_jk / (dist[:, :, None] * dist[:, None, :])
    cos_theta = jnp.clip(cos_theta, -1.0, 1.0)         # guard tiny FP overshoot past +/-1

    # Broadcasting convention below: axis 0 = i, axis 1 = j, axis 2 = k
    fc_ij = fc[:, :, None]                # depends on (i,j)
    fc_ik = fc[:, None, :]                # depends on (i,k)
    fc_jk = fc[None, :, :]                # depends on (j,k) only
    r2_ij = dist2[:, :, None]
    r2_ik = dist2[:, None, :]
    r2_jk = dist2[None, :, :]
    Zjk = Z[None, :, None] * Z[None, None, :]   # Z_j * Z_k, independent of i

    fc_prod = fc_ij * fc_ik * fc_jk * mask3     # (n,n,n), zeroed where mask3==0
    Zjk = Zjk * jnp.ones((n, 1, 1))             # broadcast to (n,n,n) shape

    feats = []
    for eta in etas:
        exp_term = jnp.exp(-eta * (r2_ij + r2_ik + r2_jk))   # (n,n,n)
        base = Zjk * exp_term * fc_prod                       # (n,n,n), no angle part yet
        for zeta in zetas:
            for lam in lambdas:
                ang_term = (1.0 + lam * cos_theta) ** zeta     # (n,n,n), always >= 0
                G4 = (2.0 ** (1.0 - zeta)) * 0.5 * jnp.sum(base * ang_term, axis=(1, 2))
                feats.append(G4)   # each entry: (n,)

    return jnp.stack(feats, axis=-1)   # (n_atoms, n_eta*n_zeta*n_lambda)


# ------------------------------------------------------------
# Default hyperparameters for ethanol.
#
# Rc_rad/Rc_ang: ethanol's largest atom-atom separation is roughly
# 4-5 Angstrom (it's a 9-atom, non-ring molecule), so a 5 Angstrom
# cutoff comfortably includes every other atom in the molecule for
# every central atom -- i.e. these descriptors see the WHOLE molecule,
# which is fine (even desirable) at this small size. For a bigger
# molecule/bulk system you'd shrink the cutoff so it only sees local
# neighbors, for both physical locality and compute-cost reasons.
#
# RADIAL_ETAS: a handful of Gaussian widths spanning "sees only very
# close neighbors" (large eta) to "sees the whole cutoff sphere
# smoothly" (small eta).
#
# ANGULAR_ETAS/ZETAS/LAMBDAS: small grids, kept few in number since
# each (eta,zeta,lambda) triple adds one more descriptor dimension and
# we only have 1000 training configurations to fit with -- more
# descriptors than data supports would just overfit.
# ------------------------------------------------------------
RC_RADIAL   = 5.0
RC_ANGULAR  = 5.0
RADIAL_ETAS  = [0.05, 0.2, 0.5, 1.0, 2.0, 4.0]     # -> 6 radial features
ANGULAR_ETAS = [0.005]
ANGULAR_ZETAS = [1.0, 2.0, 4.0]
ANGULAR_LAMBDAS = [1.0, -1.0]
# -> 1 * 3 * 2 = 6 angular features
# total wACSF descriptor size = 6 + 6 = 12 (before appending the
# central atom's one-hot element type in train_ff_ethanol.py)
#
# (A wider 25-feature version with a bigger 3-hidden-layer net was
# tried to chase published kernel-method accuracy on rMD17 ethanol,
# but on this hardware that's not the point -- this smaller/faster
# net, trained in ~4 min, is the one whose weights are saved in
# ethanol_nn_ff_params.npz and used from here on.)


def compute_wacsf(r, Z):
    """
    r: (n_atoms, 3) Cartesian coordinates (Angstrom)
    Z: (n_atoms,)   nuclear charge of each atom
    Returns: (n_atoms, 12) wACSF descriptor per atom, using the default
             hyperparameters above.
    """
    dist, dvec = pairwise_distances(r)
    G2 = radial_wacsf(dist, Z, RADIAL_ETAS, Rs=0.0, Rc=RC_RADIAL)
    G4 = angular_wacsf(r, dist, dvec, Z, ANGULAR_ETAS, ANGULAR_ZETAS, ANGULAR_LAMBDAS, RC_ANGULAR)
    return jnp.concatenate([G2, G4], axis=-1)
