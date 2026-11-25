"""Q5: Every K-means iteration and average-linkage merge, with deterministic ties."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import dendrogram
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score

BASE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
OUT = BASE / "outputs" / "q5"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    X=np.array([[2,3],[3,4],[4,3],[6,7],[7,8],[8,7],[10,12],[11,13],[12,11]],float)
    names=list("ABCDEFGHI"); centers=np.array([[2,3],[4,3],[10,12]],float)
    print("AIM: Trace K-means and average-linkage hierarchical clustering on nine customers.")
    print("K-means minimizes WCSS=sum_k sum_(x in cluster k) ||x-mu_k||^2.")
    print("Assignment: argmin_k ||x-mu_k||; update: mu_k=mean(cluster k).")
    print("All distances use the supplied unscaled features; smaller centroid number wins ties.")
    for iteration in range(1,101):
        distances=cdist(X,centers); labels=distances.argmin(axis=1)
        updated=np.array([X[labels==i].mean(axis=0) if np.any(labels==i) else centers[i] for i in range(3)])
        table=pd.DataFrame(distances,index=names,columns=["C1","C2","C3"])
        table["Assigned"]=labels+1
        print(f"\nK-MEANS ITERATION {iteration}: current centroids\n{centers}")
        print(table.to_string(float_format=lambda v:f"{v:.6f}"))
        print("Updated centroids:\n",updated)
        table.to_csv(OUT / f"kmeans_iteration_{iteration}.csv")
        if np.allclose(updated,centers,rtol=0,atol=1e-12): break
        centers=updated
    else: raise RuntimeError("K-means did not converge")
    wcss=[]
    for i in range(3):
        value=float(((X[labels==i]-centers[i])**2).sum()); wcss.append(value)
        print(f"C{i+1}: members={[names[j] for j in np.flatnonzero(labels==i)]}, centroid={centers[i]}, WCSS={value:.8f}")
    print(f"TOTAL WCSS={sum(wcss):.8f}")
    km=KMeans(n_clusters=3,init=np.array([[2,3],[4,3],[10,12]],float),n_init=1,random_state=42).fit(X)
    assert np.isclose(km.inertia_,sum(wcss))
    print("sklearn agreement (ARI):",adjusted_rand_score(labels,km.labels_))

    # Each active cluster holds leaf indices. Recompute average pair distances at EVERY stage.
    clusters=[(i,) for i in range(len(X))]; node_ids={c:i for i,c in enumerate(clusters)}
    linkage_rows=[]; hierarchy_three=None; pairdist=cdist(X,X)
    def label(c): return "".join(names[i] for i in c)
    stage=0
    while True:
        clusters.sort(key=label)
        matrix=np.zeros((len(clusters),len(clusters)))
        candidates=[]
        for i in range(len(clusters)):
            for j in range(i+1,len(clusters)):
                distance=float(pairdist[np.ix_(clusters[i],clusters[j])].mean())
                matrix[i,j]=matrix[j,i]=distance
                candidates.append((distance,label(clusters[i]),label(clusters[j]),i,j))
        table=pd.DataFrame(matrix,index=list(map(label,clusters)),columns=list(map(label,clusters)))
        print(f"\nAVERAGE-LINKAGE DISTANCE MATRIX stage {stage} ({len(clusters)} clusters)")
        print(table.to_string(float_format=lambda v:f"{v:.5f}"))
        table.to_csv(OUT / f"hierarchy_stage_{stage}.csv")
        if len(clusters)==3:
            hierarchy_three=np.zeros(len(X),int)
            for k,c in enumerate(clusters): hierarchy_three[list(c)]=k
        if len(clusters)==1: break
        best=min(x[0] for x in candidates)
        # Treat numerical rounding at 1e-12 as a tie, then compare alphabetical labels.
        distance,_,_,i,j=min((x for x in candidates if np.isclose(x[0],best,rtol=0,atol=1e-12)),key=lambda x:(x[1],x[2]))
        a,b=clusters[i],clusters[j]; merged=tuple(sorted(a+b))
        print(f"Merge {label(a)} + {label(b)} at distance {distance:.8f} -> {label(merged)}")
        linkage_rows.append([node_ids[a],node_ids[b],distance,len(merged)])
        node_ids[merged]=len(X)+stage
        clusters=[c for c in clusters if c not in (a,b)]+[merged]; stage+=1
    Z=np.asarray(linkage_rows)
    pd.DataFrame(Z,columns=["LeftNode","RightNode","Distance","Size"]).to_csv(OUT / "linkage.csv",index=False)
    agg=AgglomerativeClustering(n_clusters=3,linkage="average",metric="euclidean").fit_predict(X)
    print("Average linkage D(A,B)=sum_(i in A,j in B) d(i,j)/(|A|*|B|).")
    print("sklearn may choose another merge at exact ties; requested alphabetical trace is above.")
    print("Hierarchy manual vs sklearn ARI:",adjusted_rand_score(hierarchy_three,agg))
    print("K-means silhouette:",silhouette_score(X,labels))
    print("Manual average-linkage silhouette:",silhouette_score(X,hierarchy_three))
    print("sklearn average-linkage silhouette:",silhouette_score(X,agg))
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,labs,title in [(axes[0],labels,"K-means"),(axes[1],hierarchy_three,"Average linkage (3 clusters)")]:
        for k in np.unique(labs):
            group=labs==k; ax.scatter(X[group,0],X[group,1],label=f"Cluster {k+1}")
        for name,point in zip(names,X): ax.annotate(name,point,xytext=(3,3),textcoords="offset points")
        ax.set(title=title,xlabel="Annual income (INR lakh)",ylabel="Spending score"); ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "01_clusters.png"); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5)); dendrogram(Z,labels=names,ax=ax)
    ax.set(title="Average-linkage dendrogram (alphabetical tie rule)",xlabel="Customer",ylabel="Euclidean merge distance")
    fig.tight_layout(); fig.savefig(OUT / "02_dendrogram.png"); plt.close(fig)
    ks=range(1,8); inertia=[KMeans(n_clusters=k,n_init=10,random_state=42).fit(X).inertia_ for k in ks]
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot(list(ks),inertia,"o-")
    ax.set(title="Elbow method",xlabel="Number of clusters k",ylabel="Total WCSS")
    fig.tight_layout(); fig.savefig(OUT / "03_elbow.png"); plt.close(fig)
    print("CONCLUSION: K=3 yields the three spatial groups. The elbow seeks diminishing WCSS")
    print("improvement; silhouette balances within-cluster cohesion and between-cluster separation.")
    print("Euclidean distances depend on measurement units; scaling can change the clusters.")

if __name__ == "__main__":
    main()
