"""Grouped GPR evaluation for a synthetic active-learning demonstration.

Targets for 90 training rows and all 15 fixed holdout rows are synthetic.
Run with the matching AL_FINAL_106.xlsx, including its CV_FOLDS sheet.
"""

import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, pearsonr, spearmanr
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
FEATURES = ['rB', 'IE', 'ISA', 'χ', 'Z', 'M', 'S_config']
TARGETS = ['N_Abs', 'H_Abs', 'E_Ov']
KERNEL_PARAMETERS = {'N_Abs': (7.5, 0.0007), 'H_Abs': (6.3, 0.001), 'E_Ov': (4.8, 0.0003)}
SEED = 2026
Z95 = norm.ppf(.975)
RELEASE_DATA_SHA256 = '3fe2d908330a5370d7ecd0f90180c0a4c4eaa92019524549f51b6ea6167704d9'


def data_digest(train, holdout):
    train_fields = ['round_added', 'B_site_elements', *FEATURES, *TARGETS]
    text = train[train_fields].to_csv(index=False, float_format='%.12g', lineterminator='\n')
    text += holdout[FEATURES + TARGETS].to_csv(index=False, float_format='%.12g', lineterminator='\n')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def read_data():
    sheets = ['TRAIN_106', 'POOL_3968', 'BLIND_15']
    data = pd.read_excel(ROOT / 'AL_FINAL_106.xlsx', sheet_name=sheets, dtype={'sample_uid': str})
    train, pool, holdout = (data[sheet] for sheet in sheets)
    ids = pd.concat([table.sample_uid for table in data.values()])
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError('Sample IDs must be present and unique across the three sheets.')
    train = train.sort_values('round_added', kind='stable')
    holdout = holdout.sort_values('sample_uid', kind='stable')
    if data_digest(train, holdout) != RELEASE_DATA_SHA256:
        raise ValueError('Training or holdout data differ from this release. '
                         'Use the AL_FINAL_106.xlsx supplied with this script.')
    return train, pool, holdout


def read_fold_assignments():
    """Load the original group folds stored with the data."""
    folds = pd.read_excel(ROOT / 'AL_FINAL_106.xlsx', sheet_name='CV_FOLDS')
    return folds.set_index(['training_size', 'b_site_group'], verify_integrity=True)


def group_splits(groups, fold_by_group, n_splits):
    assignments = fold_by_group.loc[groups].to_numpy(dtype=int)
    if set(assignments) != set(range(1, n_splits + 1)):
        raise ValueError(f'Expected {n_splits} numbered folds for the current groups.')
    for fold in range(1, n_splits + 1):
        yield np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold)


def fit_gpr(X, y, target):
    length, noise = KERNEL_PARAMETERS[target]
    kernel = (ConstantKernel(1., constant_value_bounds='fixed')
              * Matern(length, length_scale_bounds='fixed', nu=2.5)
              + WhiteKernel(noise, noise_level_bounds='fixed'))
    scaler = StandardScaler().fit(X)
    model = GaussianProcessRegressor(kernel=kernel, alpha=1e-10, normalize_y=True,
                                     optimizer=None, random_state=SEED)
    model.fit(scaler.transform(X), y)
    return scaler, model


def predict(fit, X):
    scaler, model = fit
    return model.predict(scaler.transform(X), return_std=True)


def calibrate_sigma(X, y, groups, target, fold_by_group):
    mean, raw_sigma = np.empty(len(y)), np.empty(len(y))
    for fit, test in group_splits(groups, fold_by_group, n_splits=4):
        mean[test], raw_sigma[test] = predict(fit_gpr(X[fit], y[fit], target), X[test])
    residual = (y - mean) / np.maximum(raw_sigma, 1e-12)
    return float(np.sqrt(np.mean(residual ** 2)))


def correlation(statistic, y, mean):
    if len(y) < 2 or np.std(y) < 1e-12 or np.std(mean) < 1e-12:
        return np.nan
    return float(statistic(y, mean).statistic)


def metrics(y, mean, sigma):
    error = mean - y
    sigma = np.maximum(sigma, 1e-12)
    return {
        'n': len(y),
        'RMSE': np.sqrt(np.mean(error ** 2)),
        'MAE': np.mean(np.abs(error)),
        'R2': r2_score(y, mean),
        'Pearson': correlation(pearsonr, y, mean),
        'Spearman': correlation(spearmanr, y, mean),
        'Gaussian_NLL': np.mean(.5 * np.log(2 * np.pi * sigma ** 2) + .5 * (error / sigma) ** 2),
        'median_sigma': np.median(sigma),
        'coverage_95': np.mean(np.abs(error) <= Z95 * sigma),
    }


def prediction_table(ids, target, values, mean, sigma):
    return pd.DataFrame({'sample_uid': ids, 'target': target, 'reference': values,
                         'prediction': mean, 'sigma': sigma,
                         'ci95_low': mean - Z95 * sigma, 'ci95_high': mean + Z95 * sigma})


def evaluate(train, fold_assignments):
    learning, final_folds, final_predictions = [], [], []
    checkpoints = train.groupby('round_added', sort=False).size().cumsum()
    for n in checkpoints:
        batch = train.iloc[:n]
        X = batch[FEATURES].to_numpy(float)
        groups = batch.B_site_elements.to_numpy()
        checkpoint_folds = fold_assignments.loc[n]
        splits = list(group_splits(groups, checkpoint_folds['outer_fold'], n_splits=5))
        for target in TARGETS:
            y = batch[target].to_numpy(float)
            mean, sigma = np.empty(n), np.empty(n)
            fold_id = np.empty(n, dtype=int)
            for fold, (fit, test) in enumerate(splits, start=1):
                calibration_folds = checkpoint_folds[f'calibration_fold_outer_{fold}']
                scale = calibrate_sigma(X[fit], y[fit], groups[fit], target, calibration_folds)
                mean[test], raw_sigma = predict(fit_gpr(X[fit], y[fit], target), X[test])
                sigma[test] = scale * raw_sigma
                fold_id[test] = fold
                if n == len(train):
                    final_folds.append({'target': target, 'fold': fold,
                                        **metrics(y[test], mean[test], sigma[test])})
            learning.append({'cumulative_n': n, 'target': target, **metrics(y, mean, sigma)})
            if n == len(train):
                table = prediction_table(batch.sample_uid.to_numpy(), target, y, mean, sigma)
                final_predictions.append(table.assign(fold=fold_id))
    return pd.DataFrame(learning), pd.DataFrame(final_folds), pd.concat(final_predictions, ignore_index=True)


def predict_final(train, pool, holdout, calibration_folds):
    X = train[FEATURES].to_numpy(float)
    groups = train.B_site_elements.to_numpy()
    X_pool = pool[FEATURES].to_numpy(float)
    X_holdout = holdout[FEATURES].to_numpy(float)
    pool_predictions = pool[['sample_uid']].copy()
    holdout_predictions, holdout_metrics = [], []
    for target in TARGETS:
        y = train[target].to_numpy(float)
        scale = calibrate_sigma(X, y, groups, target, calibration_folds)
        model = fit_gpr(X, y, target)
        mean, raw_sigma = predict(model, X_pool)
        pool_predictions[target + '_prediction'] = mean
        pool_predictions[target + '_sigma'] = scale * raw_sigma
        mean, raw_sigma = predict(model, X_holdout)
        sigma = scale * raw_sigma
        reference = holdout[target].to_numpy(float)
        holdout_predictions.append(prediction_table(holdout.sample_uid.to_numpy(), target, reference, mean, sigma))
        holdout_metrics.append({'target': target, **metrics(reference, mean, sigma)})
    return pool_predictions, pd.concat(holdout_predictions, ignore_index=True), pd.DataFrame(holdout_metrics)


def plot_curves(curves, output):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, layout='constrained')
    for ax, target in zip(axes, TARGETS):
        part = curves[curves.target.eq(target)]
        ax.plot(part.cumulative_n, part.RMSE, 'o-', ms=3.5)
        ax.set(title=target, xlabel='Training samples')
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('OOF RMSE (eV)')
    fig.savefig(output / 'learning_curve.png', dpi=180)
    plt.close(fig)


def plot_parity(predictions, output):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout='constrained')
    for ax, target in zip(axes, TARGETS):
        part = predictions[predictions.target.eq(target)]
        bounds = [min(part.reference.min(), part.ci95_low.min()),
                  max(part.reference.max(), part.ci95_high.max())]
        ax.plot(bounds, bounds, '--', color='0.55', lw=1)
        ax.errorbar(part.reference, part.prediction, yerr=Z95 * part.sigma,
                    fmt='o', ms=3, elinewidth=.7, alpha=.55)
        ax.set(title=target, xlabel='Reference (eV)', xlim=bounds, ylim=bounds)
        ax.set_aspect('equal', adjustable='box')
    axes[0].set_ylabel('OOF prediction (eV)')
    fig.savefig(output / 'five_fold_parity.png', dpi=180)
    plt.close(fig)


def main():
    train, pool, holdout = read_data()
    fold_assignments = read_fold_assignments()
    final_calibration = fold_assignments.loc[len(train), 'final_model_calibration_fold']
    with threadpool_limits(limits=1):
        curves, folds, oof = evaluate(train, fold_assignments)
        pool_pred, holdout_pred, holdout_scores = predict_final(train, pool, holdout, final_calibration)

    final_scores = curves[curves.cumulative_n.eq(len(train))]
    tables = {
        'final_106_cv_metrics': final_scores,
        'five_fold_metrics': folds,
        'final_106_oof_predictions': oof,
        'POOL_3968_predictions': pool_pred,
        'BLIND_15_metrics': holdout_scores,
        'BLIND_15_predictions': holdout_pred,
        'learning_curve_metrics': curves,
    }
    output = ROOT / 'AL_RESULTS'
    output.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f'{name}.csv', index=False, float_format='%.16g')
    plot_curves(curves, output)
    plot_parity(oof, output)

    columns = ['target', 'RMSE', 'MAE', 'R2', 'median_sigma', 'coverage_95']
    print('Five-fold CV')
    print(final_scores[columns].to_string(index=False, float_format=lambda x: f'{x:.5f}'))
    print('\nFixed holdout')
    print(holdout_scores[columns].to_string(index=False, float_format=lambda x: f'{x:.5f}'))


if __name__ == '__main__':
    main()
