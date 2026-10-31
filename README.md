# Digital-twin benchmark

Research code for *Behavioural fit does not certify institutional decisions made with simulated human groups* (Tianyu Shi, Hanqing Qian and Chengyi Tu).

This package reproduces the local analyses and six main plus five Extended Data figures from supplied benchmark outputs. It also includes the original training and simulation implementation. A successful figure run does not establish independent reproduction of neural-model training.

## Run figures and local analyses

Use Python 3.11 or later. Install `python -m pip install -r requirements.txt`, then run:

```sh
python run_figures.py
```

Outputs are written to `output/reproduction/analysis2/` and `output/reproduction/figs2/`. The entry point runs the original analysis scripts in one shared namespace, as their interactive-kernel design requires. The source snapshots in `analysis/`, `analysis2/`, `remote_outputs/` and `stage/` remain unchanged. Files under `output/` are regenerated and are excluded from the proposed release.

## Contents

- `stage/bench.py`, `stage/bench2.py`: original model fitting, simulation and revision analyses; compact stage inputs are alongside these scripts.
- `stage/run_all.sh`, `stage/run2.sh`: sequential Bash launchers with portable working directories.
- `analysis/`: supplied first-round derived tables.
- `analysis2/`: supplied revised tables and summary snapshots.
- `remote_outputs/`: supplied simulation arrays, summaries and calibration tables; original run logs are retained outside the release candidate.
- `rev_load.py`, `rev_local.py`, `rev_res2.py`: data loading and local analyses.
- `make_figs2.py`: revised manuscript figures.
- `code_analysis.py`: historical first-round reconstruction from the original CSV and baseline run outputs; see the note below.

## Full training and simulation

Install `requirements-training.txt` in an appropriate PyTorch environment. From a Bash shell run `bash stage/run_all.sh`, then `bash stage/run2.sh`. The commands preserve the original model parameters and random seeds and run sequentially; runtime on one GPU differs from the original multi-GPU jobs. Python automatically uses CUDA when PyTorch detects it.

Neural checkpoints are not included. The baseline script creates them in `stage/out_surr/` and `stage/out_T*/`; the revision script reads these and writes `stage/out_revision/`. To reanalyse newly trained outputs, copy their files into the corresponding `analysis/` and `remote_outputs/` input structure first. The default figure entry point deliberately uses the supplied snapshots.

`code_analysis.py` additionally requires `sustainable_behavior.csv` and a legacy results tree containing `w/out_surr/` and `w/out_*/`. It is not part of the default snapshot-based figure run. Place or copy newly trained baseline outputs into that tree before invoking `python code_analysis.py <csv> <results_root>` in a separate workspace.

## Original data and attribution

The original study is Koster, R. et al. *Deep reinforcement learning can promote sustainable human behaviour in a common-pool resource problem*. Nature Communications 16, 2824 (2025), https://doi.org/10.1038/s41467-025-58043-7.

Original repository: https://github.com/google-deepmind/sustainable_behavior. It provides the data-loading notebook. This benchmark contains compact transformed game arrays and derived tables; it does not contain the complete original CSV. Original dataset fields have been regrouped into games, and E4 outcomes are evaluated on the first 25 rounds. The original source's software uses Apache-2.0; its other materials use CC-BY-4.0. See THIRD_PARTY_NOTICES.md.

## License and validation scope

Study-specific code is released under the MIT License (see LICENSE). Original third-party data retain their CC-BY-4.0 terms and attribution (see THIRD_PARTY_NOTICES.md). Local analysis and figure regeneration were verified; PyTorch training was not independently rerun. Version v1.0.0 is archived at https://doi.org/10.5281/zenodo.23836433 (source commit 39390d77e6b495e2a78d9cb3d62a58b33545b0fd).

### Validation performed on 2026-10-31

The default figure entry point completed successfully: 11 PDF and 11 PNG figures, 21 matching regenerated CSV tables and one numerically matching summary after field mapping. The data audit recovered 680 human games from 520 groups and 97,688 full player-rounds. The benchmark model files are unchanged. The manuscript reports the original Python 3.11/PyTorch 2.0/scikit-learn 1.3 environment; the local figure validation used Python 3.13 with the exact library versions in requirements-validated.txt. Full training and the original raw-CSV reconstruction were not run.

Portability/integration corrections are confined to launch directories, a shared-session entry point, tuple-key JSON serialization, the masked-NLL field alias (same numeric value), and equivalent robustness-status labels. No model, seed, threshold or simulation-count changes were made. The regenerated robustness summary uses different column names and status labels; the numerical fields and 30 stability flags were checked against the supplied summary.

## Cite the archived software

Shi, T., Qian, H. & Tu, C. (2026). *Digital twin benchmark: research code* (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.23836433

The fixed v1.0.0 tag identifies the archived code; this README and CITATION.cff may subsequently record its assigned DOI without changing that tag.
