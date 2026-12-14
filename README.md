# AIC — spontaneous activity and avalanche statistics in connectome-constrained spiking networks

Code and derived data for the manuscript:

> Spontaneous asynchronous-irregular activity and avalanche statistics are generic properties of balanced spiking networks: a connectome-constrained test in *Drosophila*

The study asks whether two spontaneous readouts, asynchronous-irregular activity and avalanche statistics, identify the connectome that constrains a spiking network. It combines a balance-crossed ingredient ladder, a degree-, sign- and weight-multiset-preserving structural null, and a threshold-avalanche assay validated on synthetic branching processes. The main analyses use Flywire v783, with BANC v888 and MCNS v1.0 as replication datasets.

## What is included

- `code/scripts/`: simulation and analysis code.
- `experiments/`: derived summary, statistics, manifest and calibration files for the reported runs. Per-run raster dumps and avalanche tables are excluded; the ladder raster samples used for Figure S4 are included.
- `paper/A/figures/`: figure source data, generated figure files, the editable Figure 1 SVG kit, and the scripts that regenerate the figures.
- `paper/A/figures/tables/`: editable table sources.

Raw connectome releases are **not** redistributed here. Flywire v783, BANC v888 and MCNS v1.0 should be obtained from their original sources and placed under `inputs/` following the paths used by the scripts.

## Environment

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`libreoffice` is optional and is used only to convert SVG/DOCX outputs to PDF.

## Reproduction

Run scripts from the repository root.

| Output | Command | Main inputs |
|---|---|---|
| Figure 1 | `python3 paper/A/figures/scripts/make_fig1_workflow.py` | `paper/A/figures/Figure_1_SVG_kit/` |
| Figure 2, Figure S1 | `python3 paper/A/figures/scripts/make_figure2.py` | `experiments/AIC-A-ladder-bal033-20261202/`, `paper/A/figures/fig2_phase_data.csv` |
| Figure 3, Figure S2 | `python3 paper/A/figures/scripts/make_figure3.py` | `experiments/AIC-A-supp-20261202/`, `experiments/AIC-A-power-20261208/` |
| Figure 4, Figure S3 | `python3 paper/A/figures/scripts/make_figure4.py` | `experiments/AIC-E1-crit-20261101-s*/`, `experiments/AIC-A-crit-*/` |
| Figure S4 | `python3 paper/A/figures/scripts/make_figure_s5.py` | `experiments/AIC-A-ladder-bal033-20261202/l3_raster_sample_*.csv` |
| Graphical Abstract | `python3 paper/A/figures/scripts/make_graphical_abstract.py` | none |
| Tables 1–4 and S1 | `python3 paper/A/figures/scripts/make_table_attachments.py` | `paper/A/figures/tables/Table_*.md` |

Figure 1 is written as `Figure_1_workflow.svg`; convert it to PDF with LibreOffice or Inkscape if needed.

## Key experiment directories

| Directory | Content |
|---|---|
| `AIC-A-ladder-bal033-20261202` | balance-crossed ingredient ladder |
| `AIC-E1-crit-20261101-s0` to `s2` | Flywire criticality grid |
| `AIC-A-supp-20261202` | criticality positive controls |
| `AIC-A-power-20261208` | detection-power subsampling |
| `AIC-A-aibase-20261208` | cross-dataset asynchronous-irregular baseline |
| `AIC-A-crit-BANC-20261202-s*` | BANC anchor |
| `AIC-A-crit-MCNS-20261202-s*` | MCNS anchor |
| `AIC-A-crit-RGdeg-Flywire-20261202` | degree-preserving Flywire anchor |

Each retained run directory keeps its `manifest.json` and summary files. Raw spikes, raster dumps and individual avalanche tables are omitted to keep the repository small; they can be regenerated with the scripts.

## Data sources

- Flywire v783 (FAFB): Dorkenwald et al. (2024); Schlegel et al. (2024).
- BANC v888: Bates et al. (2026).
- MCNS v1.0: Berg et al. (2026).

Please follow the terms of use of each connectome release.

## Citation

If you use this code, please cite the manuscript above. The bibliographic entry will be updated when the paper is published.

## License

MIT. See `LICENSE`.
