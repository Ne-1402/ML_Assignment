"""Revised Q3: Titanic encodings, engineered features, selectors and PCA without leakage.
Required companion: data/titanic.csv (the Seaborn Titanic dataset).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,LabelEncoder,StandardScaler
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.feature_selection import SelectKBest,f_classif,mutual_info_classif,RFE
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q3"
OUT.mkdir(parents=True, exist_ok=True)


class FrequencyEncoder(BaseEstimator,TransformerMixin):
    """Learn category frequencies on training data; unknown categories map to zero."""
    def fit(self,X,y=None):
        values=pd.DataFrame(X).fillna("Unknown")
        self.maps_=[values[c].value_counts(normalize=True).to_dict() for c in values]
        return self
    def transform(self,X):
        values=pd.DataFrame(X).fillna("Unknown")
        return np.column_stack([values[c].map(self.maps_[i]).fillna(0).to_numpy() for i,c in enumerate(values)])
    def get_feature_names_out(self,input_features=None):
        return np.array([f"{x}_frequency" for x in input_features],dtype=object)


class CorrelationSelector(BaseEstimator,TransformerMixin):
    """Select the top k absolute Pearson correlations using only fit(X,y)."""
    def __init__(self,k=8): self.k=k
    def fit(self,X,y):
        X=np.asarray(X); y=np.asarray(y)
        centered=X-X.mean(axis=0); yc=y-y.mean()
        denominator=np.sqrt((centered**2).sum(axis=0)*(yc**2).sum())
        self.scores_=np.divide(abs(centered.T@yc),denominator,out=np.zeros(X.shape[1]),where=denominator>0)
        self.indices_=np.sort(np.argsort(-self.scores_,kind="stable")[:self.k])
        return self
    def transform(self,X): return np.asarray(X)[:,self.indices_]


def mi_scores(X,y):
    # Dense one-hot, ordinal and frequency columns are discrete; first 6 are numeric.
    discrete=np.ones(X.shape[1],dtype=bool); discrete[:6]=False; discrete[[2,3,5]]=True
    return mutual_info_classif(X,y,discrete_features=discrete,random_state=42)


def make_preprocessor():
    numeric=["age","fare","FamilySize","IsAlone","FarePerPerson","sibsp"]
    cat=make_pipeline(SimpleImputer(strategy="most_frequent"),OneHotEncoder(handle_unknown="ignore",sparse_output=False,drop="first"))
    ordinal=make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OrdinalEncoder(categories=[[1,2,3]],handle_unknown="use_encoded_value",unknown_value=-1))
    return ColumnTransformer([
        ("numeric",make_pipeline(SimpleImputer(strategy="median")),numeric),
        ("onehot",cat,["sex","embarked"]),
        ("ordinal",ordinal,["pclass"]),
        ("frequency",FrequencyEncoder(),["embark_town"]),
    ],verbose_feature_names_out=False)


def main():
    path=BASE/"data"/"titanic.csv"
    if not path.exists():
        raise FileNotFoundError("Place the included Titanic CSV at data/titanic.csv beside this script/notebook.")
    df=pd.read_csv(path)
    print("AIM: Build Titanic features and compare leakage-safe selection/PCA pipelines.")
    print("SOURCE: https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv")
    print("Shape:",df.shape,"Missing values:\n",df.isna().sum().to_string())
    print("Numerical: age, fare, sibsp, parch. Categorical: sex, embarked, embark_town, deck.")
    print("Ordinal: pclass/class. Binary: survived, adult_male, alone; sex also has two categories.")
    print("Remove alive (exact target leak), class (pclass duplicate), deck (sparse),")
    print("who/adult_male (redundant sex/age derivatives), and alone (replaced by IsAlone).")
    # Features are row-local arithmetic; no statistics are learned before splitting.
    df["FamilySize"]=df.sibsp+df.parch+1
    df["IsAlone"]=(df.FamilySize==1).astype(int)
    df["FarePerPerson"]=df.fare/df.FamilySize
    features=["age","fare","FamilySize","IsAlone","FarePerPerson","sibsp","sex","embarked","pclass","embark_town"]
    # parch is algebraically redundant with FamilySize and sibsp. Both embark columns
    # describe the same port; keep embarked for modeling and demonstrate frequency on
    # embark_town separately, then omit its encoded column from final model features.
    print("Frequency encoding demonstration uses embark_town; modeling excludes it because")
    print("it duplicates embarked. Correlated engineered numerical features are evaluated by selection.")
    X=df[features]; y=df.survived
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    label=LabelEncoder().fit(ytr)
    print("LabelEncoder target mapping:",dict(zip(label.classes_.tolist(),label.transform(label.classes_).tolist())))
    # Label encoding is appropriate for the target; unordered predictor categories use one-hot.
    freq=FrequencyEncoder().fit(Xtr[["embark_town"]])
    print("Training frequency map:",freq.maps_[0])
    pd.DataFrame({"embark_town":Xtr.embark_town, "frequency":freq.transform(Xtr[["embark_town"]]).ravel()}).to_csv(OUT/"frequency_encoded_training.csv",index=False)
    def preprocessor():
        pre=make_preprocessor()
        # Demonstrated frequency encoding is excluded from predictive features as redundant.
        pre.transformers=[t for t in pre.transformers if t[0]!="frequency"]
        return pre
    selectors={"AllFeatures":"passthrough","Correlation":CorrelationSelector(k=8),
               "SelectKBest_ANOVA":SelectKBest(f_classif,k=8),
               "MutualInformation":SelectKBest(mi_scores,k=8),
               "RFE":RFE(LogisticRegression(max_iter=3000,random_state=42),n_features_to_select=8),
               "PCA95":PCA(n_components=.95,svd_solver="full",random_state=42)}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    rows=[]; models={}
    for name,selector in selectors.items():
        pipe=Pipeline([("prepare",preprocessor()),("scale",StandardScaler()),("select",selector),
                       ("model",LogisticRegression(max_iter=3000,random_state=42))])
        cvs=cross_validate(pipe,Xtr,ytr,cv=cv,scoring=["accuracy","f1","roc_auc"],n_jobs=1)
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte); prob=pipe.predict_proba(Xte)[:,1]
        models[name]=pipe
        rows.append({"Method":name,"CV_Accuracy":cvs["test_accuracy"].mean(),"CV_F1":cvs["test_f1"].mean(),
                     "CV_AUC":cvs["test_roc_auc"].mean(),"TestAccuracy":accuracy_score(yte,pred),
                     "TestF1":f1_score(yte,pred),"TestAUC":roc_auc_score(yte,prob)})
    scores=pd.DataFrame(rows).set_index("Method"); print(scores.to_string()); scores.to_csv(OUT/"performance.csv")
    base=models["AllFeatures"]; names=base.named_steps["prepare"].get_feature_names_out()
    transformed=base.named_steps["prepare"].transform(Xtr)
    corr=pd.DataFrame(transformed,columns=names).assign(Survived=ytr.to_numpy()).corr()
    fig,ax=plt.subplots(figsize=(11,9)); sns.heatmap(corr,cmap="coolwarm",center=0,ax=ax)
    ax.set(title="Training-only feature correlation",xlabel="Feature",ylabel="Feature")
    fig.tight_layout(); fig.savefig(OUT/"01_correlation.png"); plt.close(fig)
    rankings=pd.DataFrame({"Feature":names,
        "AbsCorrelation":models["Correlation"].named_steps["select"].scores_,
        "ANOVA":models["SelectKBest_ANOVA"].named_steps["select"].scores_,
        "MutualInformation":models["MutualInformation"].named_steps["select"].scores_,
        "RFE_rank":models["RFE"].named_steps["select"].ranking_})
    rankings.to_csv(OUT/"selection_scores.csv",index=False)
    print("Selection scores:\n",rankings.sort_values("MutualInformation",ascending=False).to_string(index=False))
    for name in ["Correlation","SelectKBest_ANOVA","MutualInformation","RFE"]:
        selector=models[name].named_steps["select"]
        idx=selector.indices_ if name=="Correlation" else np.flatnonzero(selector.get_support())
        print(name,"selected:",names[idx].tolist())
    fig,ax=plt.subplots(figsize=(10,5)); ranking=rankings.sort_values("MutualInformation")
    ax.barh(ranking.Feature,ranking.MutualInformation)
    ax.set(title="Training mutual information scores",xlabel="Mutual information (nats)",ylabel="Feature")
    fig.tight_layout(); fig.savefig(OUT/"02_selection_scores.png"); plt.close(fig)
    pca=models["PCA95"].named_steps["select"]; ratios=pca.explained_variance_ratio_
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar(range(1,len(ratios)+1),ratios,label="Individual")
    ax.plot(range(1,len(ratios)+1),np.cumsum(ratios),"o-",label="Cumulative"); ax.axhline(.95,color="red",linestyle="--",label="95% threshold")
    ax.set(title="PCA training explained variance",xlabel="Principal component",ylabel="Variance proportion"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT/"03_pca_variance.png"); plt.close(fig)
    ax=scores[["CV_Accuracy","TestAccuracy","TestF1","TestAUC"]].plot.bar(figsize=(11,5),rot=20,ylim=(0,1.05))
    ax.set(title="Logistic Regression before/after selection and PCA",xlabel="Method",ylabel="Score")
    ax.figure.tight_layout(); ax.figure.savefig(OUT/"04_performance.png"); plt.close(ax.figure)
    best=scores.CV_AUC.idxmax()
    print("CONCLUSION: Best training CV AUC method:",best,"; PCA components:",pca.n_components_)
    print("Use training selection scores above to identify informative features. Association is")
    print("not causation. Frequency encodings, imputers, scalers, selectors and PCA learn only")
    print("from each CV training fold; the held-out test set is reserved for final comparisons.")

if __name__ == "__main__":
    main()
