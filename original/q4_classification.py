"""Q4: Confusion-matrix arithmetic and four-model breast-cancer comparison."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                            roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay)

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q4"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    print("AIM: Calculate diagnostic metrics and compare four supervised classifiers.")
    print("Logistic Regression: z=b+w.x; sigmoid(z)=1/(1+exp(-z)); predict positive if p>=0.5.")
    print("The 0.5 decision boundary is z=0. Logistic regression models log-odds linearly.")
    print("Random Forest: bootstrap rows with replacement, fit trees using random feature")
    print("subsets at splits, and aggregate. Hard-label majority voting is the conceptual")
    print("rule; sklearn averages tree class probabilities and takes their argmax.")
    tp, fn, fp, tn = 75,15,20,90
    formula = {
        "Accuracy": ("(TP+TN)/N = 165/200", (tp+tn)/(tp+fn+fp+tn)),
        "Precision": ("TP/(TP+FP) = 75/95", tp/(tp+fp)),
        "Recall": ("TP/(TP+FN) = 75/90", tp/(tp+fn)),
        "Specificity": ("TN/(TN+FP) = 90/110", tn/(tn+fp)),
        "F1": ("2TP/(2TP+FP+FN) = 150/185", 2*tp/(2*tp+fp+fn)),
        "FPR": ("FP/(FP+TN) = 20/110", fp/(fp+tn)),
        "FNR": ("FN/(FN+TP) = 15/90", fn/(fn+tp)),
    }
    for name,(expr,value) in formula.items(): print(f"{name}: {expr} = {value:.6f} ({100*value:.2f}%)")
    data = load_breast_cancer()
    X = data.data
    y = (data.target == 0).astype(int)  # Explicitly make malignant the positive class.
    Xtr, Xte, ytr, yte = train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000,random_state=42)),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200,random_state=42,n_jobs=1),
    }
    rows=[]; fig, axes = plt.subplots(2,2,figsize=(10,9)); rocfig, rocax = plt.subplots(figsize=(7,6))
    for (name,model),ax in zip(models.items(),axes.flat):
        model.fit(Xtr,ytr); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]
        rows.append({"Model":name,"TrainAccuracy":model.score(Xtr,ytr),"Accuracy":accuracy_score(yte,pred),
                     "Precision":precision_score(yte,pred,zero_division=0),"Recall":recall_score(yte,pred),
                     "F1":f1_score(yte,pred),"ROC_AUC":roc_auc_score(yte,prob)})
        ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=["Benign","Malignant"],ax=ax,colorbar=False)
        ax.set_title(name)
        RocCurveDisplay.from_predictions(yte,prob,name=name,ax=rocax)
    fig.suptitle("Held-out confusion matrices (positive = malignant)"); fig.tight_layout()
    fig.savefig(OUT / "01_confusion_matrices.png"); plt.close(fig)
    rocax.plot([0,1],[0,1],"k--",label="Chance"); rocax.set_title("Held-out ROC curves"); rocax.legend()
    rocfig.tight_layout(); rocfig.savefig(OUT / "02_roc.png"); plt.close(rocfig)
    scores=pd.DataFrame(rows).set_index("Model"); print(scores.to_string()); scores.to_csv(OUT / "metrics.csv")
    ax=scores[["Accuracy","Precision","Recall","F1","ROC_AUC"]].plot.bar(figsize=(11,5),ylim=(0,1.08),rot=15)
    ax.set(title="Four-model performance",xlabel="Classifier",ylabel="Score"); ax.legend(loc="lower left")
    ax.figure.tight_layout(); ax.figure.savefig(OUT / "03_comparison.png"); plt.close(ax.figure)
    print("CONCLUSION: Underfitting gives poor training and test performance; overfitting gives")
    print("high training performance but weaker unseen performance. Averaging randomized trees")
    print("reduces variance but does not guarantee freedom from overfitting. Compare the measured")
    print("training/test gap, not training accuracy alone. These are educational, nonclinical results.")

if __name__ == "__main__":
    main()
