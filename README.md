<div align="center">

# Countermovement Jump Prediction

**Eleven regression models compared on a small biomechanics dataset, and the best one explained.**

<img alt="Python: 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white">
<img alt="scikit-learn: regression" src="https://img.shields.io/badge/scikit--learn-regression-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
<img alt="license: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-1a7f37?style=flat-square">

[How it works](#how-it-works) · [Findings](#findings) · [Quick start](#quick-start)

</div>

A second-year freelance project, and the start of my work on jump analysis. It continues in [Standing Long Jump Prediction](https://github.com/Nektarios-I/SLJ_Prediction_Showcase).

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
  <img alt="44 jumps are split and scaled, Lasso selects features, eleven regressors are tuned and tested, and the random forest is tuned further and explained." src="assets/architecture-light.svg" width="100%">
</picture>

## Findings

| What drives the prediction | Where it is wrong |
|---|---|
| <img alt="Random forest feature importance" src="assets/screenshots/random_forest_importance.png" width="400"> | <img alt="Residuals against predicted values" src="assets/screenshots/prediction_error_plot.png" width="400"> |

One feature, `h`, carries about 80% of the random forest's importance; the rest add little. With only 44 jumps, treat these figures as exploratory.

## Quick start

```bash
git clone https://github.com/Nektarios-I/CMJ_ML_Prediction.git
cd CMJ_ML_Prediction
pip install -r requirements.txt

python Best_Model.py    # compare all models (slow: tunes every model)
python Final.py         # tune the random forest
python Graphs.py        # diagnostic plots
```

> [!NOTE]
> The athletes' measurements are private. The included [sample](data/sample) is random synthetic data that lets the code run, so its scores mean nothing. The figures above come from the original data.

The code is in [`src/jump_regressor`](src/jump_regressor), and the original analysis is in the [notebook](notebooks/Graphs_MLP.ipynb).

## The models

| Family | Models |
|---|---|
| Linear | Linear, Ridge, ElasticNet, Lasso (LARS), Bayesian Ridge, Tweedie, SGD |
| Trees | Random forest, gradient boosting |
| Other | Support vector machine, neural network |

- **Same rules for all.** Every model gets the same features, the same 25% test set and the same 5-fold search for the lowest average error.
- **Fewer inputs first.** Lasso removes features that add nothing, which matters when there are more columns than the data can support.
- **A deeper search for the finalist.** The random forest is tuned again over 216 combinations.

## What I learned

- **Too little data beats clever models.** With 44 jumps, a different random split can change the ranking.
- **Split by person, not by jump.** Here the test set is drawn at random, so jumps of one athlete can be on both sides, which can make results look better than they are. In [Standing Long Jump Prediction](https://github.com/Nektarios-I/SLJ_Prediction_Showcase) I fixed this: every athlete in the test set is new to the model.
- **Explain before you trust.** The importance chart shows that the forest is mostly one feature, which a score alone would have hidden.

## License

[Apache 2.0](LICENSE)
