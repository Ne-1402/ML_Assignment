"""Revised Q4: Training-only decision-tree tuning, pruning and held-out evaluation."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV,cross_validate
from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,
                            ConfusionMatrixDisplay,RocCurveDisplay)

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q4"
OUT.mkdir(parents=True, exist_ok=True)


def tree_search(Xtr,ytr):
    # Same search is reproduced in Q5, keeping that solution independently runnable.
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    grid={"criterion":["gini","entropy","log_loss"],"max_depth":[2,4,8,None],
          "min_samples_split":[2,10],"min_samples_leaf":[1,4],"ccp_alpha":[0,.005,.02]}
    search=GridSearchCV(DecisionTreeClassifier(random_state=42),grid,scoring="roc_auc",cv=cv,
                        n_jobs=1,return_train_score=True)
    search.fit(Xtr,ytr)
    return search


def main():
    data=load_breast_cancer(as_frame=True); X=data.data; y=(data.target==0).astype(int)
    print("AIM: Compare splitting criteria, control tree complexity, prune and tune.")
    print("SOURCE: sklearn Breast Cancer Wisconsin Diagnostic dataset. Positive=malignant.")
    print("Shape:",X.shape,"Missing values:",int(X.isna().sum().sum()))
    print(X.describe().to_string()); X.describe().to_csv(OUT/"eda_summary.csv")
    counts=y.value_counts().sort_index(); print("Class counts (0=benign,1=malignant):",counts.to_dict())
    fig,ax=plt.subplots(figsize=(6,4)); ax.bar(["Benign","Malignant"],counts.to_numpy())
    ax.set(title="Breast cancer target distribution",xlabel="Class",ylabel="Number of records")
    fig.tight_layout(); fig.savefig(OUT/"01_classes.png"); plt.close(fig)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    pd.DataFrame({"RowIndex":Xte.index,"Malignant":yte.to_numpy()}).to_csv(OUT/"test_indices.csv",index=False)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    print("No scaling needed: tree thresholds are insensitive to monotonic feature rescaling.")
    print("Gini=1-sum(p_k**2); entropy/log_loss use -sum(p_k*log(p_k)).")
    criterion_rows=[]
    for criterion in ["gini","entropy","log_loss"]:
        model=DecisionTreeClassifier(criterion=criterion,random_state=42)
        values=cross_validate(model,Xtr,ytr,cv=cv,scoring="accuracy",return_train_score=True)
        criterion_rows.append({"Criterion":criterion,"TrainAccuracy":values["train_score"].mean(),
                               "CVAccuracy":values["test_score"].mean()})
    print("Splitting criteria:\n",pd.DataFrame(criterion_rows).to_string(index=False))
    pd.DataFrame(criterion_rows).to_csv(OUT/"criterion_scores.csv",index=False)
    depth_rows=[]
    for depth in range(1,16):
        scores=cross_validate(DecisionTreeClassifier(max_depth=depth,random_state=42),Xtr,ytr,cv=cv,
                              scoring="accuracy",return_train_score=True)
        depth_rows.append({"Depth":depth,"TrainAccuracy":scores["train_score"].mean(),
                           "CVAccuracy":scores["test_score"].mean()})
    depths=pd.DataFrame(depth_rows); depths.to_csv(OUT/"depth_scores.csv",index=False)
    ax=depths.set_index("Depth").plot(marker="o",figsize=(8,4))
    ax.set(title="Tree depth: training versus validation accuracy",xlabel="Maximum depth",ylabel="Accuracy")
    ax.figure.tight_layout(); ax.figure.savefig(OUT/"02_depth_accuracy.png"); plt.close(ax.figure)
    # The pruning path describes nested subtrees; validation chooses alpha in the grid.
    path=DecisionTreeClassifier(random_state=42).cost_complexity_pruning_path(Xtr,ytr)
    pd.DataFrame({"ccp_alpha":path.ccp_alphas,"leaf_impurity":path.impurities}).to_csv(OUT/"pruning_path.csv",index=False)
    fig,ax=plt.subplots(figsize=(7,4)); ax.step(path.ccp_alphas,path.impurities,where="post")
    ax.set(title="Cost-complexity pruning path (training data)",xlabel="ccp_alpha",ylabel="Total leaf impurity")
    fig.tight_layout(); fig.savefig(OUT/"03_pruning.png"); plt.close(fig)
    start=time.perf_counter(); search=tree_search(Xtr,ytr); tuning_seconds=time.perf_counter()-start
    pd.DataFrame(search.cv_results_).to_csv(OUT/"grid_search.csv",index=False)
    model=search.best_estimator_
    start=time.perf_counter(); model.fit(Xtr,ytr); fit_seconds=time.perf_counter()-start
    start=time.perf_counter(); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]; inference_seconds=time.perf_counter()-start
    metrics={"Accuracy":accuracy_score(yte,pred),"Precision":precision_score(yte,pred),
             "Recall":recall_score(yte,pred),"F1":f1_score(yte,pred),"ROC_AUC":roc_auc_score(yte,prob),
             "TrainAccuracy":model.score(Xtr,ytr),"BestCV_AUC":search.best_score_,
             "FitSeconds":fit_seconds,"InferenceSeconds":inference_seconds,"TuningSeconds":tuning_seconds}
    print("Best hyperparameters:",search.best_params_); print("Metrics:",metrics)
    pd.Series(metrics).to_csv(OUT/"final_metrics.csv")
    rows=Xte.head(5).copy(); rows["Actual"]=np.where(yte.head(5),"Malignant","Benign")
    rows["Predicted"]=np.where(model.predict(Xte.head(5)),"Malignant","Benign")
    rows[["Actual","Predicted"]].to_csv(OUT/"five_unseen_predictions.csv")
    print("Five held-out records:\n",rows[["Actual","Predicted"]].to_string())
    fig,ax=plt.subplots(figsize=(18,10))
    plot_tree(model,feature_names=X.columns.tolist(),class_names=["Benign","Malignant"],filled=True,ax=ax,fontsize=7,max_depth=4)
    ax.set_title("Optimized decision tree (display capped at depth 4; deeper nodes marked)")
    fig.tight_layout(); fig.savefig(OUT/"04_tree.png",dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=["Benign","Malignant"],ax=axes[0],colorbar=False)
    axes[0].set_title("Decision Tree confusion matrix")
    RocCurveDisplay.from_predictions(yte,prob,ax=axes[1],name="Decision Tree")
    axes[1].plot([0,1],[0,1],"k--",label="Chance"); axes[1].legend(); axes[1].set_title("Decision Tree held-out ROC")
    fig.tight_layout(); fig.savefig(OUT/"05_evaluation.png"); plt.close(fig)
    importance=pd.Series(model.feature_importances_,index=X.columns).sort_values(ascending=False)
    importance.to_csv(OUT/"feature_importance.csv")
    ax=importance.head(10).sort_values().plot.barh(figsize=(9,5))
    ax.set(title="Decision Tree top feature importances",xlabel="Impurity decrease importance",ylabel="Feature")
    ax.figure.tight_layout(); ax.figure.savefig(OUT/"06_importance.png"); plt.close(ax.figure)
    print("OBSERVATIONS: Larger depth and smaller leaf constraints increase capacity. A large")
    print("training/CV gap signals overfitting; low scores on both signal underfitting.")
    print("Cost-complexity pruning minimizes leaf impurity + alpha * number_of_leaves.")
    print("CONCLUSION: The grid chooses depth, split size, leaf size, criterion and pruning strength")
    print("using training CV AUC. The 20% test split is used only for final evaluation.")
    print("If alpha=0 wins, CV did not favor pruning among the tested alternatives.")

if __name__ == "__main__":
    main()
