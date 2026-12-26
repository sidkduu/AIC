# AIC — spontaneous activity and avalanche statistics in connectome-constrained spiking networks

Code and derived data for the manuscript:

> Spontaneous asynchronous-irregular activity and avalanche statistics are generic properties of balanced spiking networks: a connectome-constrained test in *Drosophila*

The study asks whether two spontaneous readouts, asynchronous-irregular activity and avalanche statistics, identify the connectome that constrains a spiking network. It combines a balance-crossed ingredient ladder, a degree-, sign- and weight-multiset-preserving structural null, and a threshold-avalanche assay validated on synthetic branching processes. The main analyses use Flywire v783, with BANC v888 and MCNS v1.0 as replication datasets.

## What is included

- `code/`: simulation and analysis code (flattened, no intermediate `scripts/` folder).
- `experiments/`: derived summary, statistics, manifest and calibration files for the reported runs.

Not included in this release: raw connectome releases, manuscript figures/tables, and figure/table generation scripts. Those are maintained in the manuscript workspace (`paper/`). Raw connectome releases should be obtained from their original sources and placed under `inputs/` following the paths used by the code.


## Environment

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`libreoffice` is optional and is used only to convert SVG/DOCX outputs to PDF.

## Manuscript figures and tables

Figure and table generation scripts (`make_figure*.py`, `make_table_attachments.py`) and their outputs are maintained in the manuscript workspace under `paper/scripts/`, `paper/figures/` and `paper/tables/`; they are not duplicated in this code/data release.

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
| `AIC-A-crit-FlywireFull-20261216` | unpruned Flywire sensitivity anchor |
| `AIC-A-banc-mcns-ladder-20261217` | BANC/MCNS 12-configuration ladder and 4 s criticality assay summaries |

Each retained run directory keeps its `manifest.json` and summary files. Raw spikes, raster dumps and individual avalanche tables are omitted to keep the repository small; they can be regenerated with the analysis code.

## Data sources

- Flywire v783 (FAFB): Dorkenwald et al. (2024); Schlegel et al. (2024).
- BANC v888: Bates et al. (2026).
- MCNS v1.0: Berg et al. (2026).

Please follow the terms of use of each connectome release.

## Citation

If you use this code, please cite the manuscript above. Published article DOI: https://doi.org/10.59717/ipj.aiplus.2026.100029

## License

MIT. See `LICENSE`.
