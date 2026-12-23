# Three force fields for ethanol, scored against the same DFT test set

A head-to-head on one molecule: a hand-parameterized **classical analytical force
field**, a **descriptor-based neural network** (Behler-Parrinello / wACSF), and
**NequIP**, an E(3)-equivariant graph network. All three are scored on the same
1000 held-out DFT configurations, then each one drives its own molecular dynamics
trajectory so the static accuracy can be compared against what the models actually
do when you integrate them forward in time.

The short version: force error on held-out configurations does not tell you how a model
behaves once you run it. Under one integrator, at the temperature the reference was sampled
at, the descriptor network has 4x lower force error than the classical force field, and in
about a third of its runs it stretches a bond past 2 Å, which the classical field never does. See
[Matched conditions](#matched-conditions-one-integrator-at-the-references-temperature).

**Correction, 21 December 2026.** Two sections below compared trajectories run at 300 K with
reference geometries that come from 500 K dynamics, and read the temperature difference as
model error. Their tables are kept as they were, with what is wrong said beside them.

## Where this came from

I built the models in 2026 and split this comparison into its own repository in December 2026.
It started as a straightforward question, which three force fields are most accurate on one
molecule, and turned into a different one once I ran them.

**Graduate Machine Learning for Materials Science (CHEM 541/441)** is where the models come from,
and more usefully it is where I picked up the habit that shapes this whole repository: compare a
model against a baseline that is not a model, rather than reporting its score on its own. That is
the only reason a hand-parameterized classical force field is in this comparison at all. It is the
thing nobody would publish, and it is the thing that turned out to behave best in the trajectories.
The same habit is why the novelty score above is scored against a bond check with no network in it.

**Physical Chemistry** is why I did not stop at the force error. A force field is a potential
energy surface, and what you actually want from one is the ensemble it samples, not its pointwise
accuracy at configurations somebody else chose. Those are different questions, and this repository
exists because I could not find the second one answered anywhere for these three models side by side.

**Biostatistics** is why there are intervals on every number here and why the trajectory counts went
from 64 runs to 256. With 20 failures out of 64, the difference between two alarms is inside the
noise, and I was reading it as a result until I ran more.

### What went wrong, and where each is written down

Three mistakes are recorded in this README rather than quietly fixed, because in two of the three
nothing in the output looked wrong:

1. **The classical force field ran at an effective 125,000 K** for a while, from a unit-conversion
   mismatch, while reporting a steady 300.0 K and conserving energy to 0.000%. See
   [A bug this turned up](#a-bug-this-turned-up). The only check that caught it compared against an
   external reference instead of the run's own internal consistency.
2. **A free energy comparison scored 300 K runs against a 500 K reference** and read the temperature
   difference as model error. The conclusions that rested on it are withdrawn in place, above.
3. **An earlier reading of the novelty score said there was no early warning**, on the strength of 20
   failed runs and a comparison that counted a catch 5 fs before failure the same as one 500 fs
   before. That reverses above. The current answer splits: at 100 fs of notice the network's learned
   features add nothing measurable to a plain bond check, and at 20 fs they do help, 91% against 84%
   at 10% false stops. Reporting only one of those two would be the same mistake again.

### What I think comes out of this

The reusable finding is the negative one. Force error on held-out configurations ranks these three
models across a factor of 16, and the geometry they actually sample ranks them across a factor of 2,
in a different order. If that holds beyond ethanol, then the number everyone reports when releasing a
potential is not the number that predicts whether it will survive a trajectory, and the cheap fix is
to publish a sampled distribution next to the force MAE.

I have not shown that it holds beyond ethanol. One molecule with nine atoms and no conformational
landscape is the weakest possible case, and the obvious next step is a condensed-phase system where
the nonbonded terms matter, which is what the molten nitrate project is for.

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

A fourth, added later: the reference geometries come from 500 K dynamics and these runs are at
300 K, so part of each deviation is thermal expansion and not the model. The matched runs below
do not have that problem.

**Distribution shape**, 1-Wasserstein distance from the DFT distribution, lower better
(`results/distribution_stats.json`). The table above compares the *centre* of each
distribution; this one compares its *shape*:

| model | mean bond W1 (Å) | angle W1 (°) | torsion W1 (°) | Force MAE rank |
|---|---|---|---|---|
| Classical FF | 0.0178 | 2.534 | 34.87 | 3rd |
| Descriptor NN | 0.0200 | 0.943 | 39.06 | 2nd |
| NequIP | **0.0100** | **0.685** | **7.17** | 1st |

**What this table cannot say.** An earlier version of this README concluded from the first
column that the descriptor NN samples the worst bond-length shape, and called that the cleanest
statement here. It is not supported. A correct 300 K distribution is *narrower* than a 500 K
one, so a model is charged for being right about temperature. At matched temperature the
difference between those two models on this column is not resolved.

NequIP's lead here is **not** controlled and should not be read as one. It ran under ASE
Langevin for 10 ps and 1002 frames against velocity-rescaling for 2 ps and 200 frames, and
distribution widths respond to the thermostat far more strongly than means do, so part of
that column is its integrator and its longer run. The torsion column is the worst affected:
2 ps does not sample the hydroxyl rotor ergodically, so for the two JAX models it reports
which basin the run stayed in rather than a population. `run_sim_matched.py` puts
all three under one integrator.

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

**What this table cannot say.** It converts 500 K reference counts into free energies with
the 300 K value of kT. An earlier version concluded that no model reaches 0.5 kcal/mol on the
bond, and that the descriptor NN is worse than the classical field. Neither holds:

- A *perfect* model fails this test. A harmonic bond with exactly the reference's width, sampled
  at 300 K and scored this way, comes out at a median max |ΔW| of 0.50 kcal/mol with 200 frames
  and 0.81 with 1002.
- Resampling the runs, the descriptor NN is the worse of the two in only 40% of resamples. Read
  the reference at 500 K instead and the order reverses.

The 0.5 kcal/mol bar itself, about half of chemical accuracy, is one the harder condensed-phase
free energy workflows ask for. This table is not evidence about whether these models meet it.

**This is not a solvation free energy.** There is no solvent, no condensed phase and no
alchemical leg: it is one 9-atom molecule in vacuum, integrated over its own internal
coordinates. Nothing here transfers to a hydration or solvation number without doing that
calculation properly. The torsional rows are further limited by ergodicity, since 2 ps does
not cross the hydroxyl barrier, so for the JAX models they describe one basin rather than a
population. The DFT reference is also somebody else's MD at its own temperature against
trajectories run at 300 K, so some part of every ΔW is a temperature mismatch.

## Matched conditions: one integrator, at the reference's temperature

`run_sim_matched.py` gives all three models the same BAOAB Langevin code, 0.5 fs step, friction,
start geometries and random numbers, for 8 independent 20 ps chains at 500 K. Only the forces
differ. The temperature is the one MD17's direct dynamics was run at
([arXiv:2205.11663](https://arxiv.org/abs/2205.11663)); if the reference was effectively hotter, as
[arXiv:2606.31660](https://arxiv.org/abs/2606.31660) argues, every model here is slightly too narrow for
that reason and the comparison between models is unaffected. `matched_stats.py` scores them, resampling whole chains for the intervals, and adds the
score a **perfect** model would get: 1000 reference configurations are a finite sample, so even
the exact distribution does not score zero.

| distance from DFT (95% interval) | Classical FF | Descriptor NN | NequIP | perfect model, 95th pct |
|---|---|---|---|---|
| mean bond W1 (Å) | 0.0176 (0.0170 to 0.0184) | 0.0860 (0.0086 to 0.2482) ‡ | 0.0096 (0.0090 to 0.0106) | 0.0022 |
| angle W1 (°) | 2.85 (2.52 to 3.17) | 0.85 (0.57 to 2.10) ‡ | 0.45 (0.32 to 0.72) | 0.37 |
| torsion W1 (°) | 8.0 (6.7 to 11.7) | 19.9 (16.2 to 25.5) ‡ | 4.6 (2.9 to 10.3) | 4.2 |

‡ includes 2 of 8 chains in which a bond passed 2 Å. Without them: 0.0089 Å, 0.71° and 18.6°.

- **The angle follows force error.** The hydroxyl torsion does not: the descriptor NN samples it
  worse than the classical field, which has no torsion term at all, and that is true of every
  intact chain (16.9 to 24.9° against 7.5 to 11.8°).
- NequIP is closest on the angle and torsion, and still outside what a perfect model would score.
- The bond PMF error (`CO_pmf_*` in the JSON) does not separate the models at this sample size.

**Does the molecule hold together?** `stability.py` repeats this with many more independent runs, 22 ps
each, and counts those in which any bond passes 2 Å. The longest bond in the reference is 1.76 Å.

| model | timestep | runs with a bond past 2 Å | 95% interval |
|---|---|---|---|
| Classical FF | 0.5 fs | 0 of 64 | 0 to 6% |
| **Descriptor NN** | 0.5 fs | **19 of 64** | 20 to 42% |
| Descriptor NN | 0.1 fs | 13 of 32 | 26 to 58% |
| NequIP | 0.5 fs | 0 of 8 | 0 to 32% |

NequIP also held in all 8 of the matched chains above, but it was run far fewer times than the
other two, so "none seen" is weaker evidence for it.
Passing 2 Å is not always permanent: 14 of the 19 also passed 2.5 Å, and a few came back.

The 0.1 fs row is there because a bond that stretches this far at 0.5 fs could be the integrator's
fault. It is not.

### Would a novelty score have warned?

A model that fails in some runs and not others raises a practical question: is there a signal
that says stop before it happens? Sevi and Laulainen
([arXiv:2611.30066](https://arxiv.org/abs/2611.30066)) score foundation potentials with
Mahalanobis++ (Müller and Hein, [arXiv:2505.18032](https://arxiv.org/abs/2505.18032)) on per-atom embeddings and ask three things of it: does it detect shift, does it
rank error, and does it improve the decision that follows. In their case the decision is which
crystals to send to DFT. `novelty_warning.py` asks the same three of the descriptor NN here, where
the decision is whether to stop a trajectory. The control is a check with no network in it: how
many reference standard deviations the most displaced bond is from its mean.

| | novelty score | plain bond check |
|---|---|---|
| tells the first frame past 2 Å from DFT (AUROC) | 1.00 | 1.00 |
| ranks force error on real configurations (Spearman) | **0.53** (0.45 to 0.59) | 0.14 (0.04 to 0.22) |
| warns 50 fs before a bond passes 2 Å (AUROC) | 0.94 (0.87 to 0.99) | 0.96 (0.92 to 0.99) |
| 100 fs before | 0.86 (0.77 to 0.95) | 0.89 (0.80 to 0.96) |
| 200 fs before | 0.77 (0.63 to 0.88) | 0.76 (0.62 to 0.89) |
| 500 fs before | 0.65 (0.50 to 0.79) | 0.61 (0.47 to 0.75) |
| 1000 fs before | 0.58 (0.41 to 0.73) | 0.56 (0.41 to 0.70) |

Frame by frame, the two cannot be told apart as warnings: both are good 100 fs ahead and weak by
500 fs, and at 1000 fs neither differs from chance. The score does rank force error far better, on
held-out DFT configurations.

**As an alarm, the novelty score warns earlier.** Frames are not what someone running a simulation
decides on. They set a limit, accept that some good runs will be stopped by mistake, and want the
failures caught in time. `alarm_comparison.py` allows each alarm the same share of false stops and
asks how early it catches the failures, on 256 independent runs, of which 80 failed:

| good runs stopped by mistake | failures caught at least 100 fs ahead: novelty | plain bond check | difference (95% interval) |
|---|---|---|---|
| 5% | 57% | 24% | +34 points (+16 to +57) |
| **10%** | **75%** | **45%** | **+30 points (+14 to +46)** |
| 20% | 76% | 64% | +12 points (+7 to +22) |
| 50% | 84% | 84% | 0 points (-4 to +11) |

- At 10% false stops the median warning is 290 fs for novelty and 80 fs for the bond check.
- At 10% false stops both catch over 90% of failures if 20 fs of notice is enough. The gain is in the
  notice, not in whether the failure is seen, and it is gone by 50% false stops.
- I chose 100 fs and 10% as the main number after a check on the first 64 starting points had favoured
  novelty at about that setting. The other 192 runs had not been looked at, and they give 78% against
  45%, a difference of +15 to +48 points.
- The limits are set and scored on the same good runs. Setting them on two of the four sets of 64 and
  scoring the other two, novelty leads in all six splits (66 to 83% against 38 to 60%), though the
  false stops then range from 5 to 24%.
- An alarm at this setting would catch about 5% of the failures that early by luck.

**The gain does not come from the network.** Other alarms at the same setting, 10% false stops and
100 fs ahead:

| alarm | caught | novelty minus this one (95% interval) |
|---|---|---|
| novelty score, on the network's last hidden layer | 75% | |
| **the same score on the raw input descriptors, no network** | **74%** | **+1 point (-5 to +6)** |
| low potential energy | 54% | +21 points (+10 to +33) |
| root mean square over all eight bonds | 47% | +28 points (+11 to +44) |
| plain bond check | 45% | +30 points (+14 to +46) |
| high potential energy | 10% | +65 points (+51 to +79) |

What seems to help is scoring each atom's whole surroundings instead of only the bond lengths. The
network's learned features add nothing measurable to that at 100 fs. They do help catch failures with
only 20 fs of notice: 91% against 84% at 10% false stops (0 to +16 points), and 97% against 85% at 20%
(+5 to +19). Stopping on low energy was tried because the
energy turned out to fall before a failure, so its direction was picked after seeing the data.

**This reverses what an earlier version of this section said.** It reported no sign of an earlier
warning, from 20 failed runs, and compared the alarms by setting each just low enough to catch every
failure. That counted a catch 5 fs before failure the same as one 500 fs before, which favours the
bond check because it measures the very thing that defines failure. `novelty_sensitivity.py` still
prints those counts. What it is good for is the frame by frame comparison, which does not change
with the covariance shrinkage (0.001 to 0.3), with pooling atoms by maximum instead of mean, or with
failure counted at 2.5 Å (timed from the 2 Å crossing).

What this is not:

- **Not a reproduction of their result.** One small network, one molecule, and half of the held-out
  set as the reference, because the training set is not in this repository. The outcome differs too:
  they found novelty ranks error only weakly (every |ρ| below 0.35), and here it does better.
- **Not a rule for other systems.** A few hundred femtoseconds is enough to stop a run, not to repair it.
- "Failed" means a bond passed 2 Å. In the first 64 runs, 14 of the 20 went on past 2.5 Å, and 2 were
  back at normal bond lengths in the last picosecond. These scripts save a frame every 5 fs rather
  than 20, which is why they count 20 where the table above counts 19. The bond check telling a
  failed frame from DFT is true by construction.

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
run_sim_matched.py         all three models, one integrator, 500 K, 8 chains each
matched_stats.py           the same distances on those runs, with intervals and a perfect-model score
stability.py               how often each model stretches a bond past 2 Å, at two timesteps
novelty_warning.py         whether a novelty score warns before it happens (after arXiv:2611.30066)
novelty_sensitivity.py     the frame by frame answer under other choices
alarm_comparison.py        how early each alarm catches a failing run, at equal false stops, 256 runs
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
python run_sim_matched.py analytical
python run_sim_matched.py bp_nn
python matched_stats.py                       # after the NequIP chains below
python stability.py run bp_nn 0.5 100 164
python novelty_warning.py
python novelty_sensitivity.py
python alarm_comparison.py run 100            # then 200, 300 and 400
python alarm_comparison.py table
```

```bash
# the NequIP side (needs torch + nequip + ase)
pip install -r requirements-nequip.txt
python evaluate_error_nequip.py
python run_sim_nequip.py
python run_sim_matched.py nequip              # about 40 minutes on one core
python stability.py run nequip 0.5 100 108
```

`compare_all.py` reads both JSON outputs, so run the NequIP evaluation before it
if you want all three in the table.

Everything in `results/` is committed, so the numbers above can be checked without
running anything. Re-running reproduces them exactly: the models are frozen, the
test set is fixed, and every trajectory is seeded. For the 500 K runs that needs the pinned
versions and the same batch of chains: rounding differences grow, so another batch size gives a
similar count of failed runs but not the same ones.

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
  geometry", not a controlled head-to-head of the dynamics. `run_sim_matched.py` is the
  controlled version.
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
