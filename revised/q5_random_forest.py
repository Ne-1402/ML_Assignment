"""Revised Q5: Bootstrap forests, OOB estimates, tuning and matched Decision Tree comparison.
Standalone: reproduces Q4's split and exact tree tuning internally; no Q4 import needed.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split,StratifiedKFold,GridSearchCV,RandomizedSearchCV,cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,
                            ConfusionMatrixDisplay,RocCurveDisplay)

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q5"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    data=load_breast_cancer(as_frame=True); X=data.data; y=(data.target==0).astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    print("AIM: Study forest size and regularization, tune a forest and compare with Q4's tree.")
    print("SOURCE: sklearn Breast Cancer Wisconsin Diagnostic. Positive=malignant.")
    print("Shape:",X.shape,"Missing:",int(X.isna().sum().sum()))
    print("No imputation or scaling is necessary for this complete numeric tree-based dataset.")
    pd.DataFrame({"RowIndex":Xte.index,"Malignant":yte.to_numpy()}).to_csv(OUT/"test_indices.csv",index=False)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    base=dict(bootstrap=True,oob_score=True,random_state=42,n_jobs=1)
    size_rows=[]
    for n in [10,50,100,200,500]:
        model=RandomForestClassifier(n_estimators=n,**base)
        # Turn off OOB within CV: 10-tree OOB coverage can be incomplete in small folds.
        cvmodel=RandomForestClassifier(n_estimators=n,bootstrap=True,random_state=42,n_jobs=1)
        scores=cross_val_score(cvmodel,Xtr,ytr,cv=cv,scoring="accuracy")
        model.fit(Xtr,ytr)
        votes=model.oob_decision_function_.sum(axis=1)>0
        size_rows.append({"Trees":n,"CVAccuracy":scores.mean(),"CVStd":scores.std(),
                          "OOB":model.oob_score_,"OOBCoverage":votes.mean()})
    sizes=pd.DataFrame(size_rows); print("Forest size study (training only):\n",sizes.to_string(index=False))
    sizes.to_csv(OUT/"tree_count_scores.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].errorbar(sizes.Trees,sizes.CVAccuracy,yerr=sizes.CVStd,marker="o",capsize=3)
    axes[0].set(title="Number of trees vs CV accuracy",xlabel="Number of trees",ylabel="Validation accuracy (+/- 1 SD)")
    axes[1].plot(sizes.Trees,sizes.OOB,"o-")
    axes[1].set(title="Number of trees vs OOB score",xlabel="Number of trees",ylabel="Out-of-bag accuracy")
    fig.tight_layout(); fig.savefig(OUT/"01_forest_size.png"); plt.close(fig)
    # One-at-a-time studies isolate each parameter around a fixed 100-tree baseline.
    effects=[]
    options={"max_depth":[2,4,8,None],"max_features":["sqrt","log2",.5,1.0],
             "min_samples_split":[2,5,10],"min_samples_leaf":[1,2,4]}
    for parameter,values in options.items():
        for value in values:
            model=RandomForestClassifier(n_estimators=100,bootstrap=True,random_state=42,n_jobs=1,**{parameter:value})
            score=cross_val_score(model,Xtr,ytr,cv=cv,scoring="accuracy").mean()
            effects.append({"Parameter":parameter,"Value":str(value),"CVAccuracy":score})
    effect=pd.DataFrame(effects); print("Parameter effects:\n",effect.to_string(index=False))
    effect.to_csv(OUT/"parameter_effects.csv",index=False)
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,parameter in zip(axes.flat,options):
        part=effect[effect.Parameter==parameter]; ax.bar(part.Value,part.CVAccuracy)
        ax.set(title=f"Effect of {parameter}",xlabel=parameter,ylabel="CV accuracy",ylim=(.7,1))
    fig.tight_layout(); fig.savefig(OUT/"02_parameter_effects.png"); plt.close(fig)
    distributions={"n_estimators":[100,200,500],"max_depth":[None,4,8,12],"max_features":["sqrt","log2",.5],
                   "min_samples_split":[2,5,10],"min_samples_leaf":[1,2,4]}
    # Candidate budget keeps a standalone student program practical; CV still excludes test rows.
    start=time.perf_counter()
    search=RandomizedSearchCV(RandomForestClassifier(**base),distributions,n_iter=12,cv=cv,scoring="roc_auc",
                              random_state=42,n_jobs=1,return_train_score=True)
    search.fit(Xtr,ytr); forest_tuning=time.perf_counter()-start
    pd.DataFrame(search.cv_results_).to_csv(OUT/"randomized_search.csv",index=False)
    print("Forest best parameters:",search.best_params_,"CV AUC:",search.best_score_)
    # Exact same parameter grid, scoring, folds and training rows as revised Q4.
    grid={"criterion":["gini","entropy","log_loss"],"max_depth":[2,4,8,None],
          "min_samples_split":[2,10],"min_samples_leaf":[1,4],"ccp_alpha":[0,.005,.02]}
    start=time.perf_counter()
    treesearch=GridSearchCV(DecisionTreeClassifier(random_state=42),grid,scoring="roc_auc",cv=cv,n_jobs=1,return_train_score=True)
    treesearch.fit(Xtr,ytr); tree_tuning=time.perf_counter()-start
    print("Reproduced Q4 best tree parameters:",treesearch.best_params_)
    rows=[]; fig,axes=plt.subplots(1,2,figsize=(11,4)); rocfig,rocax=plt.subplots(figsize=(7,5))
    models={"Decision Tree":treesearch.best_estimator_,"Random Forest":search.best_estimator_}
    for ax,(name,model) in zip(axes,models.items()):
        start=time.perf_counter(); model.fit(Xtr,ytr); fit_seconds=time.perf_counter()-start
        start=time.perf_counter(); pred=model.predict(Xte); prob=model.predict_proba(Xte)[:,1]; infer_seconds=time.perf_counter()-start
        cvaccuracy=cross_val_score(model,Xtr,ytr,cv=cv,scoring="accuracy").mean()
        trainaccuracy=model.score(Xtr,ytr)
        rows.append({"Model":name,"TrainAccuracy":trainaccuracy,"CVAccuracy":cvaccuracy,
                     "TrainMinusCV":trainaccuracy-cvaccuracy,"TestAccuracy":accuracy_score(yte,pred),
                     "Precision":precision_score(yte,pred),"Recall":recall_score(yte,pred),"F1":f1_score(yte,pred),
                     "ROC_AUC":roc_auc_score(yte,prob),"OOB":getattr(model,"oob_score_",np.nan),
                     "FitSeconds":fit_seconds,"InferenceSeconds":infer_seconds,
                     "TuningSeconds":forest_tuning if name=="Random Forest" else tree_tuning})
        ConfusionMatrixDisplay.from_predictions(yte,pred,display_labels=["Benign","Malignant"],ax=ax,colorbar=False)
        ax.set_title(name)
        RocCurveDisplay.from_predictions(yte,prob,name=name,ax=rocax)
    fig.tight_layout(); fig.savefig(OUT/"03_confusion_matrices.png"); plt.close(fig)
    rocax.plot([0,1],[0,1],"k--",label="Chance"); rocax.set_title("Decision Tree vs Random Forest held-out ROC"); rocax.legend()
    rocfig.tight_layout(); rocfig.savefig(OUT/"04_roc.png"); plt.close(rocfig)
    result=pd.DataFrame(rows).set_index("Model"); print("Final matched comparison:\n",result.to_string()); result.to_csv(OUT/"comparison.csv")
    importance=pd.Series(models["Random Forest"].feature_importances_,index=X.columns).nlargest(10)
    print("Top ten forest features:\n",importance.to_string()); importance.to_csv(OUT/"top_ten_features.csv")
    ax=importance.sort_values().plot.barh(figsize=(9,5)); ax.set(title="Random Forest top ten features",xlabel="Mean impurity decrease",ylabel="Feature")
    ax.figure.tight_layout(); ax.figure.savefig(OUT/"05_importance.png"); plt.close(ax.figure)
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    result[["TrainAccuracy","CVAccuracy","TestAccuracy","F1","ROC_AUC"]].plot.bar(ax=axes[0],rot=0,ylim=(0,1.12))
    axes[0].set(title="Matched model performance",xlabel="Model",ylabel="Score"); axes[0].legend(fontsize=7,loc="lower left")
    result[["FitSeconds","InferenceSeconds"]].plot.bar(ax=axes[1],rot=0)
    axes[1].set(title="Execution time (hardware dependent)",xlabel="Model",ylabel="Seconds")
    fig.tight_layout(); fig.savefig(OUT/"06_comparison.png"); plt.close(fig)
    print("OBSERVATIONS: Bootstrap samples leave some training rows out of each tree; their")
    print("out-of-bag predictions estimate accuracy without using the test set. With only ten")
    print("trees some rows may have no OOB votes; inspect OOBCoverage. More trees stabilize the")
    print("ensemble but increase runtime. Depth/leaf constraints control individual-tree capacity;")
    print("max_features trades tree strength against diversity. Impurity importance can favor")
    print("continuous features and distributes importance among correlated predictors.")
    print("CONCLUSION: Compare OOB, CV, test accuracy, train-minus-CV gap and execution time")
    print("in the measured table. CV scores after tuning can be optimistic; the untouched test")
    print("split is the final check. No performance ordering is assumed in advance.")

if __name__ == "__main__":
    main()
