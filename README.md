# Digital-twin benchmark

Can a simulator that predicts individual choices also identify the best rule for a group? This repository compares simulated and observed outcomes across 680 common-pool resource games played by 520 groups.

Companion code for *Behavioural fit does not certify institutional decisions made with simulated human groups*.

[Archived software (v1.0.0)](https://doi.org/10.5281/zenodo.23836433) · [Citation](CITATION.cff) · [License](LICENSE) · [Data attribution](THIRD_PARTY_NOTICES.md)

## Reproduce the figures

Use Python 3.13 in a fresh virtual environment. If you already have a local copy, start with the installation command in the repository root. The figure pipeline uses the supplied simulation results and runs on a CPU.

```bash
git clone https://github.com/Q-Bigdata/digital-twin-benchmark.git
cd digital-twin-benchmark
python -m pip install -r requirements-validated.txt
python run_figures.py
python -m unittest discover -s tests -v
```

The pinned environment is in [requirements-validated.txt](requirements-validated.txt). For a separate environment with flexible versions, use [requirements.txt](requirements.txt).

### Outputs

All generated files are under `output/reproduction/`. The source data and reference tables stay in place.

| Output | Contents |
| --- | --- |
| `figs2/Fig1_*` to `Fig6_*` | Six main figures in PDF and PNG |
| `figs2/EDFig1_*` to `EDFig5_*` | Supplementary Figures 1–5 in PDF and PNG, using the archived filename prefix |
| `analysis2/` | 21 regenerated CSV tables, two JSON summaries and the supplied `carry_forward_signed.csv` input for Figure 5 |
| `run_timings.json` | Elapsed seconds for each step |

The tests check the sample size, figure files and regenerated tables against the reference data. For the decision robustness summary, they compare the shared numeric fields, selected rules and stability flags across 30 model–menu–criterion combinations. The archive uses more detailed status labels.

## Analysis pipeline

1. [rev_load.py](rev_load.py) loads game arrays from [stage/](stage/) and baseline results from [analysis/](analysis/).
2. [rev_local.py](rev_local.py) estimates uncertainty, compares rankings and evaluates behavioural controls.
3. [rev_res2.py](rev_res2.py) uses [remote_outputs/](remote_outputs/) to assess decision robustness, calibration and surrogate fidelity.
4. [make_figs2.py](make_figs2.py) plots the results. [run_figures.py](run_figures.py) runs these steps in a shared Python namespace.

## Train and simulate models

Training is optional and requires PyTorch and Bash. From the repository root, run the baseline models before the robustness analyses.

```bash
python -m pip install -r requirements-training.txt
bash stage/run_all.sh
bash stage/run2.sh
```

[bench.py](stage/bench.py) writes checkpoints and results to `stage/out_surr/` and the regime-specific `stage/out_*/` directories. [bench2.py](stage/bench2.py) reads these checkpoints and writes to `stage/out_revision/`. Both scripts use CUDA when available. The figure pipeline continues to read the distributed snapshots unless you replace them in a separate working copy.

### Rebuild baseline tables from the original data

[code_analysis.py](code_analysis.py) requires the original `sustainable_behavior.csv` and baseline outputs arranged under `RESULTS/w/out_surr/` and `RESULTS/w/out_*/`. Run it in a separate working directory because it writes `stage/` and `analysis/` relative to the current directory. Use `--no-figs` to skip the legacy plotting step.

```bash
python /path/to/digital-twin-benchmark/code_analysis.py /path/to/sustainable_behavior.csv /path/to/RESULTS --no-figs
```

## Data and license

The game arrays and derived tables use public data from [Koster et al. (2025)](https://doi.org/10.1038/s41467-025-58043-7). See the [original repository](https://github.com/google-deepmind/sustainable_behavior) for data access and the loading notebook. This repository includes transformed game arrays and derived results. Obtain the full CSV from the original data source and run the training scripts to generate neural checkpoints.

The benchmark code uses the [MIT License](LICENSE). The original data retain their [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms. See [third-party notices](THIRD_PARTY_NOTICES.md) for attribution and transformations.

## Cite the software

Shi, T., Qian, H. & Tu, C. (2026). *Digital twin benchmark: research code* (v1.0.0). Zenodo. [doi:10.5281/zenodo.23836433](https://doi.org/10.5281/zenodo.23836433).
