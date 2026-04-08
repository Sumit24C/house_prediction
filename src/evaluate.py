# src/evaluate.py
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from src.train import build_poly_matrix


def evaluate_models(linear_model, poly_model, poly_tf, scaler, X_test, y_test_log):

    y_test_orig = np.expm1(y_test_log)
    results     = {}

    # ── Linear ───────────────────────────────────────────────────────────────
    lin_pred_log  = linear_model.predict(X_test)
    lin_pred_orig = np.expm1(lin_pred_log)
    results['Linear'] = {
        'r2':   r2_score(y_test_log, lin_pred_log),
        'rmse': np.sqrt(mean_squared_error(y_test_orig, lin_pred_orig)),
        'mae':  mean_absolute_error(y_test_orig, lin_pred_orig),
        'mape': np.mean(np.abs((y_test_orig - lin_pred_orig) / y_test_orig)) * 100,
    }

    # ── Polynomial (uses scaler + poly_tf via build_poly_matrix) ─────────────
    X_test_poly    = build_poly_matrix(X_test, poly_tf, scaler, fit=False)
    poly_pred_log  = poly_model.predict(X_test_poly)
    poly_pred_orig = np.expm1(poly_pred_log)
    results['Polynomial'] = {
        'r2':   r2_score(y_test_log, poly_pred_log),
        'rmse': np.sqrt(mean_squared_error(y_test_orig, poly_pred_orig)),
        'mae':  mean_absolute_error(y_test_orig, poly_pred_orig),
        'mape': np.mean(np.abs((y_test_orig - poly_pred_orig) / y_test_orig)) * 100,
    }

    print("\n" + "="*55)
    print(f"{'Metric':<20} {'Linear Regression':>17} {'Polynomial (deg 2)':>17}")
    print("="*55)
    for metric, label in [('r2',  'R² (log-scale)'),
                           ('rmse','RMSE (Lakhs)'),
                           ('mae', 'MAE  (Lakhs)'),
                           ('mape','MAPE (%)')]:
        lv = results['Linear'][metric]
        pv = results['Polynomial'][metric]
        winner = '←' if (lv > pv if metric == 'r2' else lv < pv) else \
                 ('→' if (pv > lv if metric == 'r2' else pv < lv) else ' ')
        print(f"{label:<20} {lv:>17.4f} {pv:>17.4f}  {winner}")
    print("="*55)

    best = max(results, key=lambda k: results[k]['r2'])
    print(f"\n🏆 Best R²: {best} Regression (R² = {results[best]['r2']:.4f})\n")
    return results