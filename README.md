# Singapore HDB resale price prediction

This project compares a GLM and LGBM for estimating
Singapore HDB resale prices.

## Installation

Install [Pixi](https://pixi.sh/) first. From the project root (the directory
containing `pixi.toml`), run:

```sh
pixi install --locked
pixi run --locked test
```

Pixi uses the committed lockfile to install the Python 3.12 environment and the
local `hdb_analysis` package. The raw CSV is included in /data, so no separate data
download is needed.

## Reproduce the analysis

1. Start JupyterLab from the project root:

   ```sh
   pixi run --locked notebook
   ```

   Open `notebooks/eda_cleaning.ipynb` and select Python 3 (ipykernel) if
   prompted. Run all cells to explore the raw data and generate
   `data/hdb_cleaned.parquet` - though this is already in /data.

2. From a terminal at the project root, run:

   ```sh
   pixi run --locked python model_training.py
   ```

   This might take a while bc of five-fold cross-validation and model fitting. The
   script writes the fitted pipelines, CV result CSVs and validation data to
   `outputs/`. The outputs are already there as well so there's no need to wait.

3. In the Pixi-launched JupyterLab session, open `notebooks/evaluation.ipynb`
   with Python 3 (ipykernel) and run all cells. This produces the validation
   metrics, predicted-versus-actual plots, permutation importances and partial
   dependence plots. Reference partial dependence images are included in
   `outputs/figures/pdp/` because these might take a while to generate.

## Data

The bundled Housing & Development Board resale transaction data contains 246,901
records from January 2017 through December 2026. The input file is
`data/ResaleflatpricesbasedonregistrationdatefromJan2017onwards (1).csv`. The
target is the registered resale price in Singapore dollars.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/hdb_analysis/` | Data loading, preprocessing, cleaning, plotting, feature engineering and model pipelines |
| `notebooks/` | Exploratory analysis, data preparation and model evaluation |
| `model_training.py` | Train/validation split, model tuning and fitted model export |
| `data/` | Bundled raw CSV and prepared Parquet |
| `outputs/` | Fitted models, CV results, validation data and reference figures |
| `tests/` | Package import and parametrised month transformer tests |
