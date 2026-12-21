# Three force fields for ethanol, scored against the same DFT test set

A head-to-head on one molecule: a hand-parameterized **classical analytical force
field**, a **descriptor-based neural network** (Behler-Parrinello / wACSF), and
**NequIP**, an E(3)-equivariant graph network. All three are scored on the same
1000 held-out DFT configurations, then each one drives its own molecular dynamics
trajectory so the static accuracy can be compared against what the models actually
do when you integrate them forward in time.

The short version: force error spans a factor of 16 across the three models, and
the bond lengths they sample span a factor of 2. The most accurate model on forces
is not the most accurate on bond-length distributions.

## Results

**Static accuracy**, 1000 held-out rMD17 ethanol configurations, energies offset-corrected
(see [below](#how-the-energy-comparison-is-made-fair)):

| model | Energy MAE (kcal/mol) | Force MAE (kcal/mol/Å) |
|---|---|---|
| Classical FF (harmonic bond + angle) | 2.042 | 11.895 |
| Descriptor NN (Behler-Parrinello, wACSF) | 1.173 | 2.786 |
| **NequIP (equivariant GNN)** | **0.189** | **0.733** |

NequIP wins on both, by about 6x on energy and 3.8x on forces over the BP-NN, and
by 11x and 16x over the classical FF. That ordering is what the architectures
predict: the classical FF has a fixed functional form that cannot represent an
anharmonic surface at all, the BP-NN learns from hand-picked radial and angular
symmetry functions, and NequIP builds its features from geometric tensors and
passes messages across the molecule, so it can represent many-body and anharmonic
effects the other two structurally cannot.

**Dynamical accuracy**, mean bond length sampled over each model's own 300 K
trajectory, against the DFT test-set distribution (full table in
`results/bond_length_stats.json`):

| model | mean abs. deviation from DFT (Å) | Force MAE rank |
|---|---|---|
| Classical FF | 0.0171 | 3rd |
| Descriptor NN | **0.0078** | 2nd |
| NequIP | 0.0082 | 1st |

This is the result worth paying attention to. **The ranking does not carry over.**
NequIP has roughly 4x lower force error than the BP-NN and samples bond lengths
very slightly *worse* than it, 0.0082 Å against 0.0078 Å, which is a difference of
no consequence. And the classical FF, with 16x NequIP's force error, still lands
within 0.017 Å. Static force error on held-out snapshots is not a proxy for the
observable you usually care about, and a benchmark that reports only the first
number will rank models in an order that the second number does not support.

Three caveats on that, none of which I think change the conclusion but all of
which bound it. Bond-length means are a forgiving observable: they are dominated
by the harmonic minimum, which is the part every model gets roughly right, and a
more demanding observable (a torsional population, a transition rate, a
vibrational spectrum) could well separate the models again. The two JAX models
and NequIP are integrated differently, as described under
[Limitations](#limitations). And this is one 9-atom molecule.

**Distribution shape**, 1-Wasserstein distance from the DFT distribution, lower better
(`results/distribution_stats.json`). The table above compares the *centre* of each
distribution; this one compares its *shape*:

| model | mean bond W1 (Å) | angle W1 (°) | torsion W1 (°) | Force MAE rank |
|---|---|---|---|---|
| Classical FF | 0.0178 | 2.534 | 34.87 | 3rd |
| Descriptor NN | 0.0200 | 0.943 | 39.06 | 2nd |
| NequIP | **0.0100** | **0.685** | **7.17** | 1st |

The two tables answer different questions and neither replaces the other. On the centre of
the bond-length distribution the descriptor NN is best; on its shape it is **last**, behind
the classical force field it beats by a factor of 4 on force error. It puts the mean in the
right place and the width in the wrong one, which is invisible to any summary that reports
only a mean.

So the ranking still does not follow force error, and this is the cleanest statement of
that: the classical FF and the descriptor NN run under the *same* integrator, the same
2 ps, the same 200 frames, so the comparison between those two is controlled, and the model
with 4x lower force error samples the worse bond-length distribution.

NequIP's lead here is **not** controlled and should not be read as one. It ran under ASE
Langevin for 10 ps and 1002 frames against velocity-rescaling for 2 ps and 200 frames, and
distribution widths respond to the thermostat far more strongly than means do, so part of
that column is its integrator and its longer run. The torsion column is the worst affected:
2 ps does not sample the hydroxyl rotor ergodically, so for the two JAX models it reports
which basin the run stayed in rather than a population. Putting all three under one
integrator is what would turn this into a real head-to-head.

The torsion uses circular rather than straight-line transport, because a dihedral is
periodic and ethanol's hydroxyl minima sit near 180° and near ±60°, so a distribution
straddles the ±180° branch cut. On a line that cut would be charged as a real difference
when it is only an artefact of where the angle was cut.

**The same distributions read as free energies** (`results/free_energy_profile.json`). A
potential of mean force is `W(x) = -kT ln P(x)`, so the error in it is in **kcal/mol** — the
same units as the force MAE in the first table. This is the first dynamical number here that
can sit beside the static one without a change of units in the middle:

| model | bond C0–O2 | angle C1–C0–O2 | torsion | Force MAE | Force MAE rank |
|---|---|---|---|---|---|
| Classical FF | 1.182 | 0.854 | 0.732 | 11.895 | 3rd |
| Descriptor NN | 1.417 | 0.635 | 0.413 † | 2.786 | 2nd |
| NequIP | **0.982** | **0.575** | 0.253 † | 0.733 | 1st |

max |ΔW| against the DFT test set, kcal/mol. **† below its own counting-noise floor**, so the
cell means "no measurable difference at this sample size", not "accurate". The test is
`peak > 3 x kT/sqrt(n)` per bin (`above_noise_floor` in the JSON), and the two rows that fail
it are Descriptor NN and NequIP on the torsion, not the two shortest runs: the classical force
field's torsion error of 0.732 clears its floor of 0.166 and is a real result. Note also that
`under_half_chemical_accuracy` reads true for both daggered cells only because they are below
the floor, so neither is evidence that any model reaches 0.5 kcal/mol on the torsion.

Two things worth taking from it. **No model reaches 0.5 kcal/mol on the bond PMF.** NequIP
has 16x lower force error than the classical force field and is still at roughly twice that
bar, so a large improvement in force error did not deliver a free-energy-grade distribution.
And on the controlled pair, classical FF against descriptor NN under the same integrator,
same 2 ps and same 200 frames, **the descriptor NN is the worse of the two** on the bond PMF,
1.417 against 1.182, with 4x less force error. That is the same inversion the distribution
table shows, now in energy units.

Why 0.5 kcal/mol: free energy workflows are commonly judged against chemical accuracy near
1 kcal/mol, and the harder condensed-phase ones against about half of it, so it is a bar
someone would actually apply rather than one chosen here.

**This is not a solvation free energy.** There is no solvent, no condensed phase and no
alchemical leg: it is one 9-atom molecule in vacuum, integrated over its own internal
coordinates. Nothing here transfers to a hydration or solvation number without doing that
calculation properly. The torsional rows are further limited by ergodicity, since 2 ps does
not cross the hydroxyl barrier, so for the JAX models they describe one basin rather than a
population. The DFT reference is also somebody else's MD at its own temperature against
trajectories run at 300 K, so some part of every ΔW is a temperature mismatch.

## What is here

```
common.py                  DFT test set, topology, units, shared constants
analytical_ff.py           harmonic bond + angle force field (JAX)
bp_descriptors.py          weighted ACSF descriptors (JAX)
ff_models.py               both JAX models as energy(r) / forces(r) in kcal/mol
evaluate_error_jax.py      scores the classical FF and the BP-NN against DFT
evaluate_error_nequip.py   scores NequIP against the SAME 1000 configs
compare_all.py             combines both into the table and results/error_comparison.png
run_sim_jax.py             300 K NVT trajectories for the classical FF and the BP-NN
run_sim_nequip.py          300 K Langevin trajectory for NequIP
bond_length_stats.py       bond-length means and spreads from all three trajectories
distribution_stats.py      Wasserstein distances: distribution shape, not just its centre
free_energy_profile.py     the same distributions as potentials of mean force, in kcal/mol
live_view_all.py           live three-panel viewer, for watching rather than measuring
data/                      rMD17 ethanol, official split "01": 1000 test configs
weights/                   the trained BP-NN parameters and the NequIP checkpoint
results/                   every number and figure in this README
```

`analytical_ff.py` and `bp_descriptors.py` are the pure-math modules from the
larger project this was cut out of; the models were trained there and are reused
here frozen, not retrained.

## Running it

Two environments, because NequIP needs torch and the rest is JAX.

```bash
# the JAX side
pip install -r requirements-jax.txt
python evaluate_error_jax.py
python run_sim_jax.py
python bond_length_stats.py
python distribution_stats.py
python free_energy_profile.py
python compare_all.py
```

```bash
# the NequIP side (needs torch + nequip + ase)
pip install -r requirements-nequip.txt
python evaluate_error_nequip.py
python run_sim_nequip.py
```

`compare_all.py` reads both JSON outputs, so run the NequIP evaluation before it
if you want all three in the table.

Everything in `results/` is committed, so the numbers above can be checked without
running anything. Re-running reproduces them exactly: the models are frozen, the
test set is fixed, and every trajectory is seeded.

## How the energy comparison is made fair

The classical FF has no fitted offset to DFT's absolute energy scale. It is
bonded-terms-only and hand-parameterized, never trained on this data, so a raw MAE
against DFT's roughly -97,000 kcal/mol absolute energy would measure the offset and
nothing else. Before scoring, every model has its single best-fit constant offset
removed, which asks "does this model get *relative* energies between configurations
right" instead. That is the question that matters for dynamics, since a constant
shift changes no force and no trajectory. It is close to a no-op for the BP-NN
(+0.087 kcal/mol) and NequIP (-0.190 kcal/mol), which both learned the offset from
data; for the classical FF it is the whole -97,085 kcal/mol.

NequIP is re-evaluated here rather than quoting the test MAE from its own training
run, because that run tests on its own internal random split rather than on the
official split "01" used for the other two. Re-scoring it on the shared 1000 rows
is what makes the comparison a comparison.

## A bug this turned up

The classical FF's trajectory was wrong, and the way it was wrong is worth
recording.

`ff_models.analytical_forces` divides the raw analytical-unit force by
`CONV = 418.4` so it comes back in kcal/mol/Å and can be scored against DFT.
`run_sim_jax.py` was still calling it with `accel_scale=1.0, kb=KB_ANALYTICAL`,
carried over from the earlier script that was fed raw analytical-unit forces
directly. Against the converted forces, that pairing draws the initial velocities
from a distribution 418.4 times too energetic: the classical FF was running at an
effective 125,000 K, and the molecule came apart, averaging a 2.90 Å C-C bond
against DFT's 1.538 Å.

Nothing in the output said so. Energy was conserved to 0.000% the entire time,
because the integrator was internally consistent, and the temperature log read a
steady 300.0 K, because the thermostat measured temperature on the same wrong
scale it was setting it on. The only thing that showed it was the bond-length
distribution, and the earlier version of this README pointed at those histograms
as the stability check without saying that one of the three models was failing it.
The fix is one line, and `initial_velocities` now carries a note that its two
return values are numerically identical and therefore catch none of this.

Two things I would take from that. A conserved energy says the integrator agrees
with itself, not that it agrees with physics. And the check that caught this was
the one comparing against an external reference rather than against the run's own
internal consistency.

## Limitations

- **The three trajectories are not integrated identically.** The two JAX models run
  under velocity-Verlet with a velocity-rescaling thermostat at a 0.1 fs timestep
  for 2 ps; NequIP runs under ASE's Langevin integrator at 0.5 fs for 10 ps. So the
  bond-length comparison is "does each model, integrated sensibly, sample the right
  geometry", not a controlled head-to-head of the dynamics. Putting all three under
  one integrator is the obvious next step and would make the second table stronger.
- **The models are frozen, not retrained here.** They come from the parent project
  with converged weights on this dataset. Nothing in this repository trains anything,
  so it cannot say anything about training cost, data efficiency or seed variance.
- **One molecule, 9 atoms, gas phase.** Ethanol has no interesting conformational
  landscape and no condensed-phase environment. The classical FF has no nonbonded
  terms at all, which costs it nothing here because an isolated molecule has no
  intermolecular pairs, and would cost it everything in a liquid.
- **The classical FF's parameters are hand-set**, not fitted to this data, so it is
  a reasonable stand-in for "a generic force field someone hands you" and not for
  "the best a classical form can do on ethanol".

## Data

rMD17 ethanol, official split "01". rMD17 is a recomputation of the MD17 molecular
dynamics datasets at tighter DFT convergence, published by Christensen and von
Lilienfeld, and is distributed under CC BY 4.0. `data/ethanol_test.npz` holds the
1000 held-out configurations with energies in kcal/mol and forces in kcal/mol/Å;
`data/ethanol_baseline.npz` holds the nuclear charges and the constant energy
baseline that was subtracted during training.
