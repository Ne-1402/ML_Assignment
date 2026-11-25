"""Q3: Deterministic unscaled KNN, impurity calculations and decision trees."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q3"
OUT.mkdir(parents=True, exist_ok=True)


def entropy(y):
    p = np.bincount(y, minlength=2)/len(y)
    return -sum(v*np.log2(v) for v in p if v > 0)


def main():
    X = np.array([[2,45],[3,55],[4,60],[5,65],[6,75],[7,80],[8,85],[3,70],[6,60],[4,50]], float)
    y = np.array([0,0,0,1,1,1,1,0,1,0])  # Fail=0, Pass=1
    query = np.array([5,70])
    ids = np.arange(1,11)
    distances = np.linalg.norm(X-query, axis=1)
    # lexsort's last key is primary: distance first, then NUMERIC student ID.
    order = np.lexsort((ids, distances))
    table = pd.DataFrame({"Student": [f"S{i}" for i in ids], "Hours": X[:,0], "Attendance": X[:,1],
                          "DistanceSquared": ((X-query)**2).sum(axis=1), "Distance": distances,
                          "Result": np.where(y, "Pass", "Fail")})
    print("AIM: Compare nearest-neighbor voting with a learned decision tree.")
    print("KNN stores examples, measures Euclidean distance, selects k neighbors and votes.")
    print("Decision trees recursively select feature thresholds that reduce node impurity.")
    print("Distance=sqrt((hours-5)**2+(attendance-70)**2); ties use ascending numeric ID.")
    print(table.iloc[order].to_string(index=False))
    for k in [3,5]:
        chosen = order[:k]; label = int(y[chosen].sum() > k/2)
        print(f"k={k}: neighbors={ids[chosen].tolist()}, Pass votes={sum(y[chosen])}, prediction={['Fail','Pass'][label]}")
        # Input is ID-ordered; brute-force sklearn agrees for this supplied query.
        knn = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(X, y)
        print("sklearn unscaled prediction:", ["Fail","Pass"][int(knn.predict([query])[0])])
        scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)).fit(X, y)
        print("scaled prediction:", ["Fail","Pass"][int(scaled.predict([query])[0])])
    p = np.bincount(y)/len(y)
    h, gini = entropy(y), 1-sum(p*p)
    left = X[:,0] <= 4
    hl, hr = entropy(y[left]), entropy(y[~left])
    weighted = left.mean()*hl + (~left).mean()*hr
    print(f"Parent: Fail=5, Pass=5; H=-2*(0.5*log2(0.5))={h}; Gini=1-2*0.5**2={gini}")
    print(f"Hours<=4: n={sum(left)}, labels={y[left].tolist()}, entropy={hl}")
    print(f"Hours>4: n={sum(~left)}, labels={y[~left].tolist()}, entropy={hr}")
    print(f"Weighted entropy=(5/10)*{hl}+(5/10)*{hr}={weighted}; gain={h-weighted}")
    tree = DecisionTreeClassifier(criterion="entropy", random_state=42).fit(X, y)
    print("Tree prediction:", ["Fail","Pass"][int(tree.predict([query])[0])])
    table.iloc[order].to_csv(OUT / "distance_table.csv", index=False)
    fig, ax = plt.subplots(figsize=(8,4)); plot_tree(tree, feature_names=["Hours","Attendance"], class_names=["Fail","Pass"], filled=True, ax=ax)
    ax.set_title("Entropy decision tree"); fig.tight_layout(); fig.savefig(OUT / "01_tree.png"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,5))
    for label, name in [(0,"Fail"),(1,"Pass")]:
        ax.scatter(X[y==label,0], X[y==label,1], label=name)
    ax.scatter(*query, marker="*", s=180, color="black", label="Query")
    ax.set(title="Student classes and query", xlabel="Study hours", ylabel="Attendance (%)"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "02_classes.png"); plt.close(fig)
    print("CONCLUSION: On unscaled data both k values predict Pass; the hours threshold perfectly")
    print("separates this toy dataset. Attendance's larger numeric range can dominate KNN distances.")
    print("These are full-data demonstrations, not held-out estimates of generalization.")

if __name__ == "__main__":
    main()
