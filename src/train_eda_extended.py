"""Train-only supplemental EDA (steps 11–14). Optional UMAP.
Run: python src/train_eda_extended.py data/raw/train.csv --out results/eda_extended
"""
import argparse, json
from pathlib import Path
from collections import Counter
from itertools import combinations_with_replacement
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_eda import classify, tokens, SUB, selftest


def run(train, out, do_umap=False):
    train, out = Path(train), Path(out)
    if 'test' in train.name.lower():
        raise ValueError('Only the Train CSV may be used.')
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(train, dtype=str, keep_default_na=False)
    if not {'ID','SUBCLASS'}.issubset(df.columns):
        raise ValueError('Train must have ID and SUBCLASS.')
    y = df['SUBCLASS'].to_numpy()
    labels = np.unique(y)
    X = df.drop(columns=['ID','SUBCLASS']).to_numpy()
    B = (X != 'WT') & (X != '')
    burden = B.sum(axis=1)
    # All-zero vectors have no observed mutated-gene pattern; separate them.
    M = csr_matrix(B, dtype=np.int32)
    groups = {c: np.flatnonzero((y == c) & (burden > 0)) for c in labels}
    rows = []
    for a,b in combinations_with_replacement(labels,2):
        i,j = groups[a],groups[b]
        if not len(i) or not len(j):
            continue
        inter = (M[i] @ M[j].T).toarray()
        union = burden[i,None] + burden[None,j] - inter
        sim = inter / union
        if a == b:
            sim = sim[np.triu_indices(len(i),k=1)]
        else:
            sim = sim.ravel()
        if not len(sim):
            continue
        nonident = sim[sim != 1]
        rows.append(dict(a=a,b=b,n=len(sim),mean=float(sim.mean()),median=float(np.median(sim)),identical=int((sim==1).sum()),nonident_mean=float(nonident.mean()) if len(nonident) else np.nan))
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out/'jaccard_pairs.csv',index=False)
    heat = pd.DataFrame(np.nan,index=labels,columns=labels)
    for r in rows:
        heat.loc[r['a'],r['b']] = heat.loc[r['b'],r['a']] = r['mean']
    fig,ax = plt.subplots(figsize=(10,9),layout='constrained')
    im=ax.imshow(heat.to_numpy(),cmap='viridis')
    ax.set_xticks(range(len(labels)),labels,rotation=90);ax.set_yticks(range(len(labels)),labels)
    ax.set_title('Mean Jaccard similarity (nonempty patterns; no self-pairs)')
    fig.colorbar(im,ax=ax);fig.savefig(out/'jaccard_heatmap.png',dpi=150);plt.close(fig)
    selftest()
    sub_counts={c:Counter() for c in labels}
    total=np.zeros(len(y),dtype=int);miss=np.zeros(len(y),dtype=int)
    for i in range(len(y)):
        for j in np.flatnonzero(B[i]):
            for t in tokens(X[i,j]):
                total[i]+=1
                if classify(t)=='Missense':
                    match=SUB.fullmatch(t)
                    sub_counts[y[i]][f'{match[1]}>{match[3]}']+=1
                    miss[i]+=1
    spectrum=pd.DataFrame(sub_counts).fillna(0).astype(int).sort_index()
    spectrum.to_csv(out/'protein_substitution_counts.csv')
    summary=pd.DataFrame({'SUBCLASS':y,'mutated_genes':burden,'variant_tokens':total,'missense_tokens':miss}).groupby('SUBCLASS').median()
    summary.to_csv(out/'observed_burden_median.csv')
    metadata={'n':len(y),'genes':X.shape[1],'all_zero_binary':int((burden==0).sum()),'missing_cells':int((X=='').sum()),'missense_tokens':int(miss.sum()),'unique_substitutions':len(spectrum),'umap':'not requested','clinical_tmb':'not estimable without callable territory and eligible somatic variant counts','sbs96':'not estimable without DNA substitutions and sequence context'}
    if do_umap:
        try:
            import umap
        except ImportError:
            metadata['umap']='missing umap-learn'
        else:
            mask=burden>0
            # sparse Jaccard: geometry uses nonzero features only
            emb=umap.UMAP(n_components=2,n_neighbors=15,min_dist=.1,metric='jaccard',random_state=42).fit_transform(M[mask].astype(bool))
            valid=np.isfinite(emb).all(axis=1)
            fig,ax=plt.subplots(figsize=(12,8),layout='constrained')
            for c in labels:
                take=(y[mask]==c)&valid
                ax.scatter(emb[take,0],emb[take,1],s=6,alpha=.55,label=c)
            ax.legend(bbox_to_anchor=(1.02,1),loc='upper left',fontsize=8)
            ax.set(title='Train-only UMAP (Jaccard)',xlabel='UMAP 1',ylabel='UMAP 2')
            fig.savefig(out/'umap_jaccard.png',dpi=150);plt.close(fig)
            metadata['umap']='executed';metadata['umap_nonfinite']=int((~valid).sum())
            if len(np.unique(y[mask][valid]))>1:
                metadata['umap_silhouette_2d']=float(silhouette_score(emb[valid],y[mask][valid],sample_size=min(3000,int(valid.sum())),random_state=42))
    (out/'summary.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
    print(json.dumps(metadata,ensure_ascii=False,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('train');p.add_argument('--out',default='results/eda_extended');p.add_argument('--umap',action='store_true');a=p.parse_args();run(a.train,a.out,a.umap)
