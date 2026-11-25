"""Revised Q2: Wine scaling/transformation comparison using identical held-out rows."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import (MinMaxScaler,StandardScaler,MaxAbsScaler,RobustScaler,
                                   Normalizer,PowerTransformer,QuantileTransformer,FunctionTransformer)
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_val_score
from sklearn.neighbors import KNeighborsClassifier

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q2"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    data=load_wine(as_frame=True); X=data.data; y=data.target
    X.to_csv(OUT/"wine_features.csv",index=False)
    print("AIM: Compare scaling and transformations on the sklearn Wine dataset.")
    print("Data shape:",X.shape,"Class counts:\n",y.value_counts().sort_index())
    print("Full-data descriptive summary (not fitted model preprocessing):\n",X.describe().to_string())
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    # Select log columns from training skewness only; no test statistics enter this decision.
    skew=Xtr.skew(); logcols=np.flatnonzero((skew>.5).to_numpy() & (Xtr.min().to_numpy()>0))
    print("Log-transformed training-selected columns:",X.columns[logcols].tolist())
    def log_transform(values):
        values=np.asarray(values,dtype=float).copy()
        values[:,logcols]=np.log1p(values[:,logcols])
        return values
    transforms={
        "Original":"passthrough", "MinMax":MinMaxScaler(),"Zscore":StandardScaler(),
        "MaxAbs":MaxAbsScaler(),"Robust":RobustScaler(),"L1":Normalizer(norm="l1"),
        "L2":Normalizer(norm="l2"),"Log":FunctionTransformer(log_transform),
        "YeoJohnson":PowerTransformer(method="yeo-johnson"),
        "Quantile":QuantileTransformer(n_quantiles=50,output_distribution="normal",random_state=42),
    }
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    rows=[]; transformed={}; stats=[]
    for name,transform in transforms.items():
        pipe=make_pipeline(transform,KNeighborsClassifier(n_neighbors=5))
        # For log CV, derive the chosen log columns within EACH fold, rather than reuse
        # the complete training selection in validation. Other transformers use Pipeline.
        if name=="Log":
            fold_scores=[]
            for train_idx,val_idx in cv.split(Xtr,ytr):
                a,b=Xtr.iloc[train_idx].copy(),Xtr.iloc[val_idx].copy()
                cols=a.columns[(a.skew()>.5)&(a.min()>0)]
                a[cols]=np.log1p(a[cols]); b[cols]=np.log1p(b[cols])
                knn=KNeighborsClassifier(n_neighbors=5).fit(a,ytr.iloc[train_idx])
                fold_scores.append(knn.score(b,ytr.iloc[val_idx]))
            cvs=np.array(fold_scores)
        else:
            cvs=cross_val_score(pipe,Xtr,ytr,cv=cv,n_jobs=1)
        pipe.fit(Xtr,ytr)
        accuracy=pipe.score(Xte,yte)
        values=Xtr.to_numpy() if name=="Original" else pipe.steps[0][1].transform(Xtr)
        transformed[name]=pd.DataFrame(values,columns=X.columns,index=Xtr.index)
        frame=transformed[name]
        stat=pd.DataFrame({"min":frame.min(),"max":frame.max(),"mean":frame.mean(),
                           "std_ddof0":frame.std(ddof=0),"skewness":frame.skew()})
        stat["Technique"]=name; stats.append(stat.rename_axis("Feature").reset_index())
        rows.append({"Technique":name,"CV_mean":cvs.mean(),"CV_std":cvs.std(),"TestAccuracy":accuracy})
    results=pd.DataFrame(rows).set_index("Technique")
    print(results.to_string()); results.to_csv(OUT/"accuracy.csv")
    pd.concat(stats,ignore_index=True).to_csv(OUT/"all_transformation_statistics.csv",index=False)
    winner=results.CV_mean.idxmax()
    print("Best by training-only CV (first listed technique breaks exact score ties):",winner)
    print("Corresponding held-out accuracy:",results.loc[winner,"TestAccuracy"])
    print("Highest observed test accuracy:",results.TestAccuracy.max(),"(descriptive comparison only)")
    feature="proline"
    fig,axes=plt.subplots(2,5,figsize=(16,7))
    for ax,(name,frame) in zip(axes.flat,transformed.items()):
        ax.hist(frame[feature],bins=15); ax.set(title=name,xlabel=feature,ylabel="Frequency")
    fig.suptitle("Training proline distribution across transformations"); fig.tight_layout()
    fig.savefig(OUT/"01_distributions.png"); plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(17,7))
    for ax,(name,frame) in zip(axes.flat,transformed.items()):
        ax.boxplot(frame.to_numpy(),showfliers=False)
        ax.set(title=name,xlabel="Feature index",ylabel="Transformed value"); ax.tick_params(axis="x",labelsize=6)
    fig.suptitle("Feature boxplots by transformation"); fig.tight_layout(); fig.savefig(OUT/"02_boxplots.png"); plt.close(fig)
    ax=results[["CV_mean","TestAccuracy"]].plot.bar(figsize=(11,5),ylim=(0,1.08),rot=25)
    ax.set(title="Wine KNN accuracy: same split for every experiment",xlabel="Technique",ylabel="Accuracy")
    ax.figure.tight_layout(); ax.figure.savefig(OUT/"03_accuracy.png"); plt.close(ax.figure)
    print("OBSERVATIONS: MinMax maps training ranges to [0,1]; Zscore centers/scales columns;")
    print("MaxAbs divides by maximum absolute value; Robust uses median/IQR; L1/L2 normalize")
    print("each row, not each feature. Log reduces right skew; Yeo-Johnson also accepts zero")
    print("and negative values; quantile mapping changes marginal distributions nonlinearly.")
    print("CONCLUSION: Choose using training CV. Scaling changes Euclidean neighbor relationships;")
    print("a technique's success on this split is not a universal guarantee.")

if __name__ == "__main__":
    main()
