# NRAD BSM analysis package

This package tests any BSM model against the analysis of

> F. L. T. Jumawan and M. M. Flores, *Learned background extrapolation and anomaly detection in a real search:
> non-resonant semi-visible jets in ATLAS Open Data*

It uses ATLAS Open Data from 2015 and 2016 (√s = 13 TeV, 36.1 fb⁻¹) and the event selection of the ATLAS
non-resonant semi-visible-jet search, PLB 848 (2024) 138324.

You give the package truth-level events of your model (HepMC). It does four things:

1. A Rivet routine stores the truth objects.
2. They are smeared with a detector response derived from the ATLAS Open Data simulation.
3. The analysis selection is applied.
4. The selected events are scored by the paper's anomaly detectors: an autoencoder (AE) and a Wasserstein
   normalized autoencoder (WNAE).

From this you get the 95% CL upper limit on the signal strength for each background template, the verdict
(excluded or allowed), and checks of whether the analysis suits your model.

## Requirements

- **Rivet 4** (the routine uses `LeptonFinder`), with `rivet` and `rivet-build` on the `PATH`. For example, source
  an LCG view, or Rivet's `rivetenv.sh`. Version 4.1.4 has been tested.
- **Python 3.8 or later with numpy and scipy.** Nothing else is needed. To use an interpreter other than `python3`,
  run `PYTHON=/path/to/python3 ./build` and `PYTHON=... ./run`.
- **Memory and disk:** about 1.5 GB of memory and 300 MB of disk. Most of both is the lookup response,
  `data/response.npz`.

## Steps

```bash
tar xf bsm_analysis.tar
cd bsm_analysis
./build                                     # compiles rivet/NRAD_SVJ_TRUTH.cc, checks Python and the data files
./run mymodel.hepmc                         # one model; several files of the same model can be given
./run mymodel_*.hepmc.gz --name mymodel --xsec 0.25 -reweight --raw
```

### The HepMC input

The input must be pp collisions at 13 TeV.

**Cross section.** It is taken from the events, using the generator's running estimate at the end of each file.
Give `--xsec` (in pb, including any k-factor) if the events have no cross section, or to use your own.

**Normalization.** Each event is weighted by σ × L / Σw. The sum Σw runs over all generated events, so a
generator-level filter counts as part of the efficiency.

**Invisible particles.** The invisible momentum is built from the particles that Rivet does not count as
visible. These include neutrinos and the dark-sector PDG IDs 51–53 and 49xxxxx. Check that the invisible states
of your model are among them: run with `--raw` and look at `truth_met` in `events.csv.gz`.

### Options of `./run`

| option | meaning |
|---|---|
| `--name NAME` | model name: output folder `results/NAME/`, default the input file name |
| `--out DIR` | output folder (default `./results`) |
| `--xsec PB` | cross section in pb (default: from the HepMC events) |
| `-nominal`, `-reweight`, `-generate` | background templates to use (default: all three) |
| `--functions` | smear with the parametric smearing functions instead of the lookup (see below) |
| `--compare-smearing` | also smear with the other method and report how much the limits move |
| `--raw` | write the smeared events: `events.csv.gz` (one row per event) and `objects.csv.gz` (one row per object) |
| `--seed N` | seed of the smearing (default 1, as in the paper) |
| `--dsid N` | integer mixed into the smearing seed (the paper's grid used its DSIDs; default 0) |
| `--minmet`, `--minjet` | Rivet preselection: truth MET and leading-jet pT in GeV (default 150 and 150; the selection needs 250 and 250) |
| `--nevents N` | process at most N events per HepMC file |

### Rerunning without Rivet

`./run` also accepts the Rivet output of an earlier run, either the folder `results/NAME/rivet` or `.jsonl.gz`
files that each have a `.summary.json` beside them. Use this to change the smearing, the templates or the seed
without running Rivet again.

## Outputs (in `results/NAME/`)

| file | content |
|---|---|
| `result.txt` | the summary below (also printed): limits per template and score, the verdict per template, and the suitability checks |
| `result.json` | everything, machine-readable |
| `cutflow.txt` | signal yield after each selection step, from σ × L to the SR of the analysis, with the efficiency of each step |
| `regions.txt` | signal yield in each region of the analysis (SR, CR0L, the muon CRs, the multijet VR) next to the data |
| `working_points.txt` | for each template and score: every working point of the background-only test, with the signal above its threshold and the expected local significance |
| `log.txt` | log of the run, including every check |
| `rivet/` | Rivet output (`.jsonl.gz` + summary) and `rivet.log` |
| `events.csv.gz`, `objects.csv.gz` | with `--raw`: smeared events and objects (columns are listed in their first line; 9 significant digits; `nan` where a quantity is undefined, e.g. the scores outside the analysis sample) |

### Reading the result

**Working points and limits.** The SR is the zero-lepton region with MET > 600 GeV and HT > 600 GeV. Each
anomaly score has eight working points, at background efficiencies ε_B from 20% to 0.1%. At each one, the
paper's background-only test gives:

- the background b ± σ_b predicted by the template;
- the observed data count n_obs.

The background normalization comes from the data. A signal S in the SR therefore also raises the prediction by
ε_B S, so only s' = s_ε − ε_B S counts as signal. The upper limit μ_up on μ = σ/σ_model uses CLs. It is set at
the working point with the best expected limit, chosen before the observed count is looked at.

**Verdict.** The model is excluded if μ_up < 1, i.e. r = 1/μ_up > 1 (the CheckMATE convention). For each
template, the verdict uses the score (AE or WNAE) with the better expected limit.

**Templates:**

- **Reweight** is the main result of the paper; its exclusion plot uses this template.
- **Generate** gave a false discovery in the pseudo-SR test of the paper.
- **Nominal** is the simulation alone, which does not close in the training region.

Generate and Nominal are given for comparison only.

## Smearing: lookup (default) or functions

**Lookup** (`data/response.npz`) is the method behind the paper's results. Each truth jet is replaced by the
reconstructed partner of one of its 20 nearest matched jets in the Open Data simulation. For small-R jets the
neighbours are chosen in pT, |η| and flavour; for large-R jets also in substructure. The MET soft term, pile-up
jets and τ candidates are drawn the same way. Leptons are taken from truth with flat efficiencies (e 0.90,
μ 0.95). Photons are not modelled.

**Functions** (`--functions`, `data/functions.json`) are parametric fits to the same simulation. They are
documented in Appendix D of the analysis note. On the paper's SVJ grid the two methods agree:

- SR yields agree within 1% on average.
- Expected limits agree within 0.83–1.17 for mediator masses from 2 to 4 TeV.

They differ where the signal resembles the background (m_Φ = 1 TeV). The lookup reproduces the large-R jet
substructure better: KS distance 0.013 for the lookup against 0.045 for the functions, on held-out simulation.

### Coverage warning

The simulation does not contain every kind of jet. In particular, it has few large-R jets as massive as some
signal jets, and few jets above 3.2–3.8 TeV. `./run` reports the fraction of the SR signal that has an object
barely covered by the simulation. This fraction was 2.4–10.9% on the paper's grid. The flags are:

- a large-R jet whose 20th nearest simulated jet is farther away than for 99% of the simulated jets themselves;
- a small-R jet whose 20th neighbour differs by more than 10% in pT or 0.2 in |η|;
- a jet above the simulated pT range;
- a τ above 300 GeV;
- a prompt lepton.

## Suitability checks

Every run ends with a list of checks. Each has a level:

- **INFO:** for the record.
- **WARNING:** the result holds with the stated caveat.
- **SEVERE:** do not use the result for this model.

The verdict line reads OK, CAUTION or NOT SUITABLE. The thresholds are in `data/analysis.json` under `checks`.
They are judgement calls of the package, not calibrated uncertainties.

| check | WARNING (SEVERE) when | why it matters |
|---|---|---|
| `no_signal` | (no signal event in the SR) | no acceptance |
| `signal_loss` | a selection step keeps < 30% of the signal that reached it | the model differs from what the analysis targets (the message names the step and why) |
| `acceptance` | SR acceptance × efficiency < 10⁻³ | the analysis sees a very small part of the model |
| `mc_stat` | effective number of generated SR events (negative weights reduce it) below 100 (20), or > 20% statistical uncertainty of the SR yield | the signal efficiency per working point is poorly measured; generate more events |
| `mc_stat_wp` | the signal above the working point that sets the limit has > 20% (50%) statistical uncertainty | the limit does not include the signal's MC statistics |
| `coverage` | more than 15% (30%) of the SR signal is barely covered by the simulation | the detector response there is extrapolated |
| `cr_contamination` | contamination ratio r > 0.1 (0.5) | the templates are trained on data of the 0-lepton CR and would absorb part of a real signal |
| `lepton_cr` | signal/data > 5% (20%) in a muon CR that normalizes W, top or Z | the normalization of the simulation would absorb the signal |
| `sanity_cuts` | > 5% of the signal at SR kinematics has MET > 2 TeV, HT > 4 TeV or m_jj > 10 TeV | those events are dropped by the analysis |
| `tau_fallback` | > 10% of the SR signal has an undefined N-subjettiness ratio | their score is set by the analysis convention for these jets |
| `fragile` | every AUC is within 0.05 of 0.5 | the limit rests on percent-level differences in the score shape (the paper's 1 TeV points moved by up to ×30 between the two smearings) |
| `no_limit` | no working point is sensitive | the data-driven normalization absorbs the signal |
| `smearing` | with `--compare-smearing`: expected limits differ by more than ×1.3 | the result depends on the detector modelling |

## What is not included

- **Systematic uncertainties of the signal** (cross section, PDFs, detector response, MC statistics). The
  background uncertainties of the paper's test (statistics, template ensemble, non-closure) are included.
- **CWoLa.** It is retrained on the data and has no fixed score in this version.
- **Signal in the training CR.** It is not propagated into the templates. The verdict concerns the SR only; the
  contamination ratio tells how far this assumption is from true.
- **Trigger.** The trigger is assumed to be on its plateau. This is exact for the SR (MET > 600 GeV).
- **Other final states.** Photons, displaced objects and long-lived particles are not modelled.

## Reproducing the paper

Run the package on the Rivet output of a grid point (DSID 515604–515657) with `--name <DSID> --dsid <DSID>`. It
reproduces the paper's results. This was checked on all 54 points of the grid:

- **Lookup:** the same events in every cutflow step and region, the same signal yields, and the same limits
  (relative difference below 10⁻¹²).
- **`--functions`:** the smearing-function study of the analysis note is reproduced in the same way, except
  for one signal event that sits exactly at a working-point threshold (DSID 515613, AE score, Generate
  template). That limit moves by 0.09%. The cause is the rounding of the anomaly scores, which agree with the
  analysis to about 10⁻⁶ (numpy here, PyTorch in the analysis).
