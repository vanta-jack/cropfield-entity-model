# Tutorial: run the notebook end to end

1. Open `notebooks/field_entity_model.ipynb` on Kaggle (GPU + Internet on) or in Colab.
2. On Kaggle, attach the five datasets listed in section 1 of the notebook. Elsewhere they are fetched with `kagglehub`, which needs Kaggle credentials.
3. Run all cells. With two T4 GPUs a full run takes a few hours; most of it is detector training.
4. Find the results in `outputs/`: `field_model.p`, `metrics.json`, the benchmark CSVs and the plots.

For a quick pipeline check, set the environment variable `FEM_RUN_MODE=smoke` before starting the kernel. It trains one epoch on a few images, so its scores are meaningless.
