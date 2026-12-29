# Test a BSM model with ATLAS Open Data

Give this tool truth-level events of your model (HepMC). It tells you whether the model is excluded by the analysis of

> F. L. T. Jumawan and M. M. Flores, *Background extrapolation and anomaly detection:
> non-resonant semi-visible jets in ATLAS Open Data*

The analysis uses 36.1 fb⁻¹ of proton–proton collisions at √s = 13 TeV (2015 and 2016) and looks for jets aligned
with missing transverse momentum (MET), in events without leptons, with MET > 600 GeV and HT > 600 GeV.

## Requirements

- **Rivet 4**, with `rivet` and `rivet-build` on the `PATH` (tested with 4.1.4)
- **Python 3.9 or later** with `numpy` and `scipy`
- About 2 GB of memory and 1 GB of disk

## Quick start

```bash
git clone https://github.com/sherkaicode/opendata-svj-recast
cd opendata-svj-recast
./build                      # once: unpacks the data, compiles the Rivet routine, checks the installation
./run mymodel.hepmc          # prints the result and saves it in results/mymodel/
```

To use another Python: `PYTHON=/path/to/python3 ./build`, and the same for `./run`.

## Input

- Proton–proton collisions at 13 TeV in HepMC format. Several files of the same model can be given together.
- Generate enough events: at least 100 must pass the full selection, and the tool warns you if there are fewer.
- The cross section is read from the file. Use `--xsec` to set it yourself (in pb, including any k-factor).
- Neutrinos and dark-sector particles with PDG IDs 51–53 and 49xxxxx count as invisible. If your model has other
  invisible particles, run with `--raw` and check `truth_met` in `events.csv.gz`.

## Options

| option | meaning |
|---|---|
| `--name NAME` | name of the model and of its output folder |
| `--out DIR` | where to save the results (default `./results`) |
| `--xsec PB` | cross section in pb |
| `-reweight`, `-generate`, `-nominal` | background templates to use (default: all three) |
| `--detectors LIST` | anomaly detectors to use (default `ae,wnae,cwola`) |
| `--compare-smearing` | run both detector simulations (see below) and report how much the limits change |
| `--functions` | use the alternative detector simulation instead of the one of the paper |
| `--raw` | also save the simulated events as CSV files |
| `--nevents N` | read at most N events per file |

`./run --help` lists all options. Example:

```bash
./run mymodel_*.hepmc.gz --name mymodel --xsec 0.25 -reweight --compare-smearing
```

To repeat a run without Rivet, for example with other options, give its Rivet output as input:
`./run results/mymodel/rivet --name mymodel2`.

## Detector simulation

Your events are not passed through the full ATLAS detector simulation. The tool has two fast replacements, both
derived from the ATLAS Open Data simulation:

| method | how it works | when it is used |
|---|---|---|
| **Lookup** | each true jet is replaced by the reconstructed version of a similar simulated jet | **default; used for all results of the paper** |
| **Functions** | each true jet is changed with fitted formulas for the detector response | only with `--functions` or `--compare-smearing`, as a cross-check |

Use the default to compare with the paper.

## Reading the result

The summary is printed and saved in `results/NAME/result.txt`. Look at two things.

**1. The limit, `mu_up`.** This is the 95% CL upper limit on the signal strength, relative to the cross section of
your model. The model is **excluded if `mu_up` < 1**.

- **Use the Reweight result.** It is the main result of the paper. Generate and Nominal (simulation only) failed the
  paper's validation and are there for comparison.
- There is one limit for each anomaly detector: an autoencoder (AE), a Wasserstein normalized autoencoder (WNAE) and
  a classifier trained on data against the background template (CWoLa). The verdict uses the detector with the best
  expected limit.

**2. The suitability of the analysis for your model.**

| verdict | meaning |
|---|---|
| OK | no problem found |
| CAUTION | the result holds, but read the warnings |
| NOT SUITABLE | do not use the result for this model |

The most common warnings:

| warning | what it means | what to do |
|---|---|---|
| `mc_stat`, `mc_stat_wp` | too few simulated events | generate more events |
| `signal_loss`, `acceptance` | most of the signal fails the selection | the analysis is not aimed at this model |
| `fragile` | the signal looks like the background | run with `--compare-smearing`; do not rely on the limit if it changes |
| `coverage` | the detector simulation is extrapolated for many events | run with `--compare-smearing` |
| `cr_contamination`, `lepton_cr` | the signal also appears in the control regions | the background estimate may be biased |
| `sanity_cuts` | very energetic events are removed | the limit is weaker than it could be |
| `no_limit` | no limit can be set | the analysis is not sensitive to this model |

### Output files

| file in `results/NAME/` | content |
|---|---|
| `result.txt`, `result.json` | the result, as text and in machine-readable form |
| `cutflow.txt` | signal events after each selection step |
| `regions.txt` | signal and data in each region of the analysis |
| `working_points.txt` | signal, background and data at each score threshold |
| `log.txt` | log of the run, with all checks |
| `rivet/` | output of the Rivet step |
| `events.csv.gz`, `objects.csv.gz` | simulated events (only with `--raw`) |

## Limitations

- **Signals similar to the background.** Their limits can depend strongly on the detector simulation. The paper uses
  the lookup method. For its semi-visible-jet models with a 1 TeV mediator, the alternative method (functions) gives
  autoencoder limits that are stronger, by up to a factor of about 100. All models excluded in the paper are also
  excluded with the alternative method.
- **No systematic uncertainties of the signal** are included.
- **CWoLa is not retrained** with your signal, so its limit is conservative.
- **Not simulated:** photons, displaced objects and long-lived particles.

## Reproducing the paper

Run the tool on the events of a signal model of the paper (DSID 515604–515657) with `--name <DSID> --dsid <DSID>`.
With its default settings, the tool reproduces the limits of the paper for all 54 models.
