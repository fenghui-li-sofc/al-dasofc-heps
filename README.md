# Active learning for high-entropy perovskite anodes

Three Gaussian process regression (GPR) models predict nitrogen
adsorption energy, hydrogen adsorption energy and oxygen vacancy
formation energy (eV) from seven composition-derived features.

## Data and code

[AL_FINAL_106.xlsx](AL_FINAL_106.xlsx) contains 4,089 compositions.
Starting with 21 DFT-labelled compositions, we added five per
active-learning round for 17 rounds, bringing the training set
to 106. We reserved 15 compositions for independent testing and
predicted the three descriptors for the remaining 3,968.

[AL_FINAL_106.py](AL_FINAL_106.py) fits the models and performs
five-fold cross-validation grouped by B-site element set.

[select_batch_example.py](select_batch_example.py) illustrates
one batch selection rule based on predictive uncertainty,
feature-space coverage and diversity. This standalone example
is independent of the analysis.

## Run

From the repository root with Python 3.12, run
