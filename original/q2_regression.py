"""Q2: Manual least-squares calculations and linear/polynomial regression."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q2"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    x = np.arange(10, 50, 5, dtype=float)
    y = np.array([25, 35, 42, 50, 65, 72, 85, 92], dtype=float)
    X = x[:, None]
    print("AIM: Fit advertising expenditure (INR thousands) to product sales.")
    print("Simple: y_hat=b0+b1*x; multiple: y_hat=b0+sum(bj*xj).")
    print("Polynomial degree d: y_hat=b0+b1*x+...+bd*x**d; linear in its coefficients.")
    table = pd.DataFrame({"x": x, "y": y, "x_squared": x*x, "xy": x*y})
    print(table.to_string(index=False))
    n, sx, sy, sxx, sxy = len(x), x.sum(), y.sum(), (x*x).sum(), (x*y).sum()
    numerator, denominator = n*sxy - sx*sy, n*sxx - sx*sx
    slope = numerator / denominator
    intercept = (sy - slope*sx)/n
    print(f"n={n}; sum_x={sx}; sum_y={sy}; sum_x2={sxx}; sum_xy={sxy}")
    print(f"b1=(n*sum_xy-sum_x*sum_y)/(n*sum_x2-sum_x**2)={numerator}/{denominator}={slope}")
    print(f"b0=(sum_y-b1*sum_x)/n={intercept}")
    print(f"For INR 50,000, x=50: predicted sales={intercept+slope*50:.6f} units")
    linear = LinearRegression().fit(X, y)
    pred = linear.predict(X)
    assert np.allclose(pred, intercept + slope*x)
    residual = y-pred
    print(pd.DataFrame({"y": y, "prediction": pred, "residual": residual,
                        "abs_error": abs(residual), "squared_error": residual**2}).to_string(index=False))
    sse, sst = sum(residual**2), sum((y-y.mean())**2)
    print(f"SSE={sse:.8f}; SST={sst:.8f}")
    print(f"MAE=sum(abs_error)/8={mean_absolute_error(y,pred):.8f}")
    print(f"MSE=SSE/8={mean_squared_error(y,pred):.8f}; RMSE=sqrt(MSE)={np.sqrt(sse/n):.8f}")
    print(f"R2=1-SSE/SST={r2_score(y,pred):.8f} (training fit, not unseen performance)")
    grid = np.linspace(8, 52, 250)[:, None]
    fig, ax = plt.subplots(figsize=(8, 5)); ax.scatter(x, y, label="Observed")
    rows = []
    for degree in [1, 2, 7]:
        # Polynomial features are fitted inside each leave-one-out fold.
        model = make_pipeline(PolynomialFeatures(degree, include_bias=False), LinearRegression())
        cvpred = cross_val_predict(model, X, y, cv=LeaveOneOut())
        model.fit(X, y)
        rows.append({"degree": degree, "train_MSE": mean_squared_error(y, model.predict(X)),
                     "LOO_MSE": mean_squared_error(y, cvpred)})
        ax.plot(grid.ravel(), model.predict(grid), label=f"Degree {degree}")
    ax.set(title="Linear and polynomial regression", xlabel="Advertising (INR thousands)", ylabel="Sales (units)")
    ax.legend(); fig.tight_layout(); fig.savefig(OUT / "01_regression_fits.png"); plt.close(fig)
    scores = pd.DataFrame(rows); print("Complexity comparison:\n", scores.to_string(index=False))
    scores.to_csv(OUT / "complexity_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4)); ax.bar(x, residual, width=3)
    ax.axhline(0, color="black"); ax.set(title="Linear regression residuals", xlabel="Advertising (INR thousands)", ylabel="Actual - predicted sales")
    fig.tight_layout(); fig.savefig(OUT / "02_residuals.png"); plt.close(fig)
    print("CONCLUSION: A high-degree polynomial may memorize training points yet have large")
    print("leave-one-out errors and unstable extrapolation. Eight observations give limited evidence.")

if __name__ == "__main__":
    main()
