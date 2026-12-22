"""Recommendation and clustering helpers for books and movies."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


def item_mean_baseline(train):
    """Return per-item means, falling back to global mean for cold-start items."""
    a=np.asarray(train,dtype=float); global_mean=float(np.nanmean(a))
    means=np.nanmean(a,axis=0); return np.where(np.isfinite(means),means,global_mean)


def _similarities(train):
    a=np.asarray(train,dtype=float); means=np.nanmean(a,axis=1,keepdims=True)
    means=np.where(np.isfinite(means),means,np.nanmean(a))
    centered=np.where(np.isfinite(a),a-means,0.0)
    sim=cosine_similarity(centered); np.fill_diagonal(sim,0)
    return centered,means.ravel(),sim


def collaborative_predict(train,user,item,k=10):
    """Predict one user/item score with similarity-weighted centered ratings."""
    a=np.asarray(train,dtype=float); centered,means,sim=_similarities(a)
    rated=np.isfinite(a[:,item]); rated[user]=False
    candidates=np.flatnonzero(rated)
    if not len(candidates): return float(item_mean_baseline(a)[item])
    candidates=sorted(candidates,key=lambda v:abs(sim[user,v]),reverse=True)[:k]
    weights=sim[user,candidates]; denom=np.sum(np.abs(weights))
    score=means[user] if denom==0 else means[user]+np.dot(weights,centered[candidates,item])/denom
    return float(np.clip(score,1,5))


def recommend(train,item_ids,user,n=5,k=10):
    """Return (item_id, predicted score) pairs for unrated items."""
    a=np.asarray(train,dtype=float)
    ranked=[(item_ids[i],collaborative_predict(a,user,i,k)) for i in range(a.shape[1]) if not np.isfinite(a[user,i])]
    return sorted(ranked,key=lambda pair:pair[1],reverse=True)[:n]


def cluster_users(train,k_values=range(2,7),random_state=0):
    """Impute missing ratings with item means; select k by silhouette."""
    a=np.asarray(train,dtype=float); means=item_mean_baseline(a)
    X=np.where(np.isfinite(a),a,means)
    scan=[]
    for k in k_values:
        model=KMeans(n_clusters=k,n_init=10,random_state=random_state).fit(X)
        score=float(silhouette_score(X,model.labels_))
        scan.append((int(k),score))
    best=max(scan,key=lambda row:row[1])[0]
    labels=KMeans(n_clusters=best,n_init=10,random_state=random_state).fit_predict(X)
    return labels,X,scan


def tfidf_recommend(items,item_id,n=5,media_type=None):
    """Find similar catalog entries by TF-IDF cosine similarity."""
    frame=items.reset_index(drop=True); matches=np.flatnonzero(frame.item_id.to_numpy()==item_id)
    if not len(matches): raise KeyError(f"Unknown item_id: {item_id}")
    matrix=TfidfVectorizer(stop_words="english").fit_transform(frame.description.fillna(""))
    scores=cosine_similarity(matrix[matches[0]],matrix).ravel(); scores[matches[0]]=-1
    order=np.argsort(scores)[::-1]
    result=[]
    for i in order:
        if media_type is not None and frame.iloc[i].type!=media_type: continue
        result.append((frame.iloc[i].item_id,float(scores[i])))
        if len(result)>=n: break
    return result


def demo(random_state=7):
    """Run a small deterministic synthetic books/movies recommendation pipeline."""
    rng=np.random.default_rng(random_state)
    ids=[f"i{i}" for i in range(10)]
    names=["Dune","Pride and Prejudice","The Hobbit","Educated","The Martian","Arrival","Little Women","Lord of the Rings","Hidden Figures","Interstellar"]
    desc=["science fiction desert planet politics","classic romance family society","fantasy adventure dragon journey","memoir family education resilience","science fiction space survival","science fiction language aliens drama","classic family drama romance","fantasy adventure journey","history science biography drama","science fiction space family adventure"]
    kinds=["book"]*5+["movie"]*5
    items=pd.DataFrame({'item_id':ids,'title':names,'type':kinds,'description':desc})
    profiles=np.array([[5,2,5,2,5,5,2,5,2,5],[2,5,2,4,2,2,5,2,4,2],[4,3,4,3,4,4,3,4,3,4]])
    R=np.full((24,10),np.nan)
    for u in range(24):
        for j in range(10):
            if rng.random()<.78: R[u,j]=np.clip(profiles[u%3,j]+rng.integers(-1,2),1,5)
    obs=np.argwhere(np.isfinite(R)); test=obs[rng.permutation(len(obs))[:int(.2*len(obs))]]
    train=R.copy(); truth=np.array([R[u,i] for u,i in test])
    for u,i in test: train[u,i]=np.nan
    base=item_mean_baseline(train); pred=np.array([base[i] for u,i in test])
    cf=np.array([collaborative_predict(train,u,i) for u,i in test])
    rmse=lambda x:float(np.sqrt(np.mean((truth-x)**2)))
    labels,X,scan=cluster_users(train,range(2,6),random_state)
    print(f"Ratings: {int(np.isfinite(R).sum())}; holdout: {len(test)}")
    print(f"Item-mean RMSE: {rmse(pred):.3f}; collaborative RMSE: {rmse(cf):.3f}")
    print("Silhouette scan:",[(k,round(s,3)) for k,s in scan])
    print("User 0 recommendations:",recommend(train,ids,0,3))
    print("Similar titles to Dune:",[(items.set_index('item_id').loc[i,'title'],round(s,3)) for i,s in tfidf_recommend(items,'i0',3)])
    return {'items':items,'ratings':R,'train':train,'labels':labels,'rmse_baseline':rmse(pred),'rmse_cf':rmse(cf),'silhouette':scan}

if __name__ == "__main__":
    demo()
