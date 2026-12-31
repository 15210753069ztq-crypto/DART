# DART: Data-Aware node-parameter RouTing for Continual Traffic Forecasting

Official code for the DART method on the AGCRN backbone. This repository contains only the DART implementation and the three benchmark datasets used for the main experiments; baseline algorithms and exploratory scripts are not included.

## Datasets

- `data/PEMS`: PeMS-Stream (2011–2017), raw data and graph files.
- `data/AIR`: AIR (2016–2019), raw data and graph files.
- `data/LargeST-GBA`: LargeST District 4 expanding-graph stream (four stages), raw data and graph files.

Raw `.npz` files are stored as `.npz.xz` to keep the repository size manageable. The loader reads them directly; no manual decompression is needed. On the first run, `data_process=1` generates `FastData/*.npz` under each dataset folder, which may take several GB of local disk space.

## Environment

```bash
pip install -r requirements.txt
```

The experiments were run with PyTorch, PyTorch Geometric and NetworkX on a single GPU. CUDA is optional for a small smoke test (`--gpuid -1` uses CPU).

## Run DART

Train the initial stage and all incremental stages for one configuration:

```bash
python main.py --conf configs/pems_dart_k3.json --gpuid 0 --seed 43 --load_first_year 0
```

or:

```bash
bash scripts/run_dart.sh pems k3 43 0
```

Available configurations: `pems`, `air`, `largest` × `k0`, `k1`, `k3`, `full`.
- `k0`: zero-shot new sensors (no labelled windows).
- `k1` / `k3`: one or three days of labelled windows for new sensors.
- `full`: all training history available.

`--load_first_year 1` can be used to reuse an existing initial-stage checkpoint under `logs/<dataset>/<logname>-<seed>/<begin_year>/`. By default the script trains the initial stage from scratch (`--load_first_year 0`).

Results are written to `results/<logname>-<seed>.json`, with per-stage MAE/RMSE/MAPE and group metrics (All, New, Old-Near, Old-Far).

## Method summary

DART uses a data-aware gate

```
alpha_i = [n_i / (n_i + tau)] / [W / (W + tau)]
```

where `n_i` is the number of labelled training windows for sensor `i`, `W` is the number of training windows and `tau` is a time constant. The gate blends a shared forecast (no sensor-specific parameters) with the sensor-specific AGCRN forecast and attenuates outgoing messages from data-poor sensors on the learned graph. The training objective adds a shared-path auxiliary loss with weight `lambda` (1.0 for AGCRN; the shared embedding is the only additional parameter).
