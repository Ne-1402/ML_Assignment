"""Q1: Clean the eight-student dataset and explain each preprocessing step."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q1"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.DataFrame({
        "Student": [f"S{i}" for i in range(1, 9)],
        "Age": [19, 20, 21, 19, 22, 20, 21, np.nan],
        "Study Hours": [4, 6, np.nan, 3, 8, 5, 25, 7],
        "Attendance": [85, 90, 75, np.nan, 95, 80, 88, 92],
        "City": ["Mumbai", "Pune", "Mumbai", "Thane", "Pune", "Thane", "Mumbai", "Pune"],
        "Marks": [75, 85, 65, 55, 92, 72, 82, 88],
    })
    original = df.copy()
    print("AIM: Impute, detect outliers, scale and encode the supplied student data.")
    print("Missing counts before imputation:\n", df.isna().sum())
    # Median study hours resists the extreme observation 25; means suit age/attendance.
    for col, method in [("Age", "mean"), ("Study Hours", "median"), ("Attendance", "mean")]:
        value = getattr(df[col], method)()
        print(f"{col}: {method} imputation = {value:.6f}")
        df[col] = df[col].fillna(value)
    q1, q3 = df["Study Hours"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (df["Study Hours"] < lo) | (df["Study Hours"] > hi)
    print(f"IQR after imputation: Q1={q1}, Q3={q3}, IQR={iqr}, fences=({lo}, {hi})")
    print("Detected outliers:\n", df.loc[mask, ["Student", "Study Hours"]])
    print("Outlier detection is required; the question does not require removing these rows.")
    df["Marks_MinMax"] = MinMaxScaler().fit_transform(df[["Marks"]]).ravel()
    df["Age_Zscore"] = StandardScaler().fit_transform(df[["Age"]]).ravel()
    encoded = pd.get_dummies(df, columns=["City"], dtype=int)
    print("Min-Max: (x-min)/(max-min). Age z-score: (x-mean)/population_std (ddof=0).")
    print(encoded.to_string(index=False))
    original.to_csv(OUT / "original.csv", index=False)
    encoded.to_csv(OUT / "preprocessed.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot(df["Study Hours"], tick_labels=["Study Hours"])
    ax.set(title="Study hours: IQR outlier detection", ylabel="Hours")
    fig.tight_layout(); fig.savefig(OUT / "01_study_hours_boxplot.png"); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(df.Student, df.Marks); axes[0].set(title="Original marks", xlabel="Student", ylabel="Marks")
    axes[1].bar(df.Student, df.Marks_MinMax); axes[1].set(title="Min-Max marks", xlabel="Student", ylabel="Normalized marks")
    fig.tight_layout(); fig.savefig(OUT / "02_marks_scaling.png"); plt.close(fig)
    print("CONCLUSION: Imputation retains rows; IQR identifies S7; scaling changes units;")
    print("one-hot encoding avoids imposing an artificial order on cities.")

if __name__ == "__main__":
    main()
