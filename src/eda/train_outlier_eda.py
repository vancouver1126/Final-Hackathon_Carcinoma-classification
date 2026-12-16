"""Train-only descriptive anomaly audit. No sample identifiers or row-level output.
Usage: python train_outlier_eda.py data/raw/train.csv --out results/outlier_eda
Requires pandas, numpy, scikit-learn. Full-train/class thresholds are EDA only.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
AA='ACDEFGHIKLMNPQRSTVWY'
SUB=re.compile(rf'([{AA}])(\d+)([{AA}])')
STOP=re.compile(rf'([{AA}])(\d+)(?:\*|X|Ter)')
FS=re.compile(rf'(?:[{AA}]+)?-?\d+(?:[{AA}])?fs(?:\*?\d+)?')
INDEL=re.compile(rf'[{AA}]\d+(?:_[{AA}]\d+)?(?:delins|del|ins|dup)[{AA}]*')
TYPES=['Missense','Synonymous','Nonsense-like','Frameshift-like','Indel-like','Other']
def classify(t):
    m=SUB.fullmatch(t)
    if m:return 'Synonymous' if m[1]==m[3] else 'Missense'
    if STOP.fullmatch(t):return 'Nonsense-like'
    if FS.fullmatch(t):return 'Frameshift-like'
    if INDEL.fullmatch(t):return 'Indel-like'
    return 'Other'
def limits(x,method):
    if method=='IQR':
        a,b=np.quantile(x,[.25,.75]);d=b-a;lo=a-1.5*d;hi=b+1.5*d
    else:
        m=np.median(x);d=np.median(np.abs(x-m));lo=m-3.5*d/0.6744897501960817;hi=m+3.5*d/0.6744897501960817
    if d==0:return None,None,np.zeros(len(x),bool),np.zeros(len(x),bool)
    return float(lo),float(hi),x<lo,x>hi

def main():
    p=argparse.ArgumentParser();p.add_argument('train',type=Path);p.add_argument('--out',type=Path,default=Path('results/outlier_eda'));a=p.parse_args()
    if 'test' in a.train.name.lower():raise ValueError('Train only')
    a.out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.train,dtype=str,keep_default_na=False)
    if not {'ID','SUBCLASS'}<=set(df):raise ValueError('Labeled training data required')
    genes=np.array([c for c in df if c not in {'ID','SUBCLASS'}]);x=df[genes].to_numpy();y=df.SUBCLASS.to_numpy();n=len(y);labels=np.unique(y);missing=x=='';B=(x!='WT')&~missing;burden=B.sum(1)
    count=np.zeros((n,len(TYPES)),int);raw=np.zeros(n,int);maxcell=np.zeros(n,int);multi=np.zeros(n,int);dups=np.zeros(n,int);unusual=Counter();fs_shape=Counter();fs_fields=Counter();gene_multi=np.zeros(len(genes),int);gene_max=np.zeros(len(genes),int);gene_tokens=np.zeros(len(genes),int)
    for i in range(n):
        for j in np.flatnonzero(B[i]):
            ts=x[i,j].split();u=set(ts);k=len(u);raw[i]+=len(ts);dups[i]+=len(ts)-k;maxcell[i]=max(maxcell[i],k);multi[i]+=k>1;gene_multi[j]+=k>1;gene_max[j]=max(gene_max[j],k);gene_tokens[j]+=k
            for t in u:
                c=classify(t);count[i,TYPES.index(c)]+=1
                if c=='Other':
                    kind='complex_arrow' if '>' in t else 'stop_position_stop' if re.fullmatch(r'\*\d+\*',t) else 'other_unparsed'
                    unusual[kind]+=1
                if c=='Frameshift-like':
                    m=re.fullmatch(r'([A-Z])(\d+)([A-Z]?)fs((?:\*?\d+)?)',t)
                    shape=('alternate_present' if m[3] else 'alternate_absent')+('_stop_digits_present' if m[4] else '_stop_digits_absent') if m else 'nonstandard_shape'
                    fs_shape[shape]+=1
                    m2=re.fullmatch(r'([A-Z]*)(-?\d+)([A-Z]?)fs((?:\*?\d+)?)',t)
                    if m2:
                        fs_fields['reference_prefix_'+('missing' if not m2[1] else 'single' if len(m2[1])==1 else 'multiple')]+=1
                        fs_fields['position_'+('positive' if int(m2[2])>0 else 'nonpositive')]+=1
                        fs_fields['alternate_'+('present' if m2[3] else 'absent')]+=1
                        fs_fields['stop_digits_'+('present' if m2[4] else 'absent')]+=1
    total=count.sum(1);ratio=np.divide(count,total[:,None],out=np.zeros(count.shape,float),where=total[:,None]>0);concentration=np.divide(maxcell,total,out=np.zeros(n,float),where=total>0)
    flags={};thresholds=[]
    for metric,arr in [('gene_count',burden),('token_count',total),('max_gene_token_count',maxcell)]:
        for scale,z in [('raw',arr.astype(float)),('log1p',np.log1p(arr))]:
            for method in ['IQR','MAD']:
                for scope in ['global','class']:
                    high=np.zeros(n,bool);low=np.zeros(n,bool)
                    for lab in ['ALL'] if scope=='global' else labels:
                        idx=np.arange(n) if lab=='ALL' else np.flatnonzero(y==lab)
                        lo,hi,l,h=limits(z[idx],method);high[idx]=h;low[idx]=l
                        thresholds.append(dict(metric=metric,scale=scale,method=method,scope=scope,label=lab,n=len(idx),lower=lo,upper=hi,lower_raw=(float(np.expm1(lo)) if scale=='log1p' else lo) if lo is not None else None,upper_raw=(float(np.expm1(hi)) if scale=='log1p' else hi) if hi is not None else None,low=int(l.sum()),high=int(h.sum()),status='ok' if lo is not None else 'zero_dispersion_skipped'))
                    flags[f'{metric}_{scale}_{method}_{scope}_high']=high;flags[f'{metric}_{scale}_{method}_{scope}_low']=low
    # Full-Train diagnostic only. No label, ID or row index used as features. Zero rows kept.
    features=np.column_stack([np.log1p(burden),np.log1p(total),np.log1p(maxcell),np.log1p(multi),np.log1p(dups),ratio,concentration])
    for frac in [.01,.05]:
        model=IsolationForest(n_estimators=250,contamination=frac,max_samples='auto',random_state=42,n_jobs=2)
        flags[f'IF_{int(frac*100)}pct']=model.fit_predict(features)==-1
    flags['all_WT']=(burden==0)&~missing.any(1);flags['has_other']=count[:,5]>0;flags['has_duplicate_token']=dups>0;flags['multi_cell']=multi>0
    focus=['gene_count_raw_IQR_global_high','gene_count_log1p_IQR_global_high','gene_count_raw_MAD_global_high','gene_count_log1p_MAD_global_high','gene_count_raw_IQR_class_high','gene_count_log1p_IQR_class_high','gene_count_raw_MAD_class_high','gene_count_log1p_MAD_class_high','token_count_raw_IQR_global_high','max_gene_token_count_raw_IQR_global_high','IF_1pct','IF_5pct','all_WT','has_other','has_duplicate_token','multi_cell']
    overlap=pd.DataFrame([[int((flags[a]&flags[b]).sum()) for b in focus] for a in focus],index=focus,columns=focus)
    overlap.to_csv(a.out/'outlier_overlap.csv')
    classrows=[];profiles=[]
    for lab in labels:
        idx=y==lab;r={'class':lab,'n':int(idx.sum()),'median_genes':float(np.median(burden[idx])),'max_genes':int(burden[idx].max()),'max_tokens':int(total[idx].max()),'max_cell_tokens':int(maxcell[idx].max())}
        r.update({k:int((idx&flags[k]).sum()) for k in focus});classrows.append(r)
    for k in ['all']+focus:
        ix=np.ones(n,bool) if k=='all' else flags[k]
        if not ix.any():continue
        c=count[ix].sum(0);r={'group':k,'n':int(ix.sum()),'gene_median':float(np.median(burden[ix])),'token_median':float(np.median(total[ix])),'maxcell_median':float(np.median(maxcell[ix])),'maxcell_max':int(maxcell[ix].max()),'mean_gene_burden':float(burden[ix].mean()),'nonempty_n':int((total[ix]>0).sum())}
        r.update({t+'_pooled_ratio':float(v/c.sum()) if c.sum() else None for t,v in zip(TYPES,c)})
        r.update({t+'_sample_median_ratio':float(np.median(ratio[ix & (total>0),j])) if (ix&(total>0)).any() else None for j,t in enumerate(TYPES)})
        profiles.append(r)
    pd.DataFrame(thresholds).to_csv(a.out/'outlier_thresholds.csv',index=False)
    pd.DataFrame(classrows).to_csv(a.out/'outlier_by_class.csv',index=False)
    pd.DataFrame(profiles).to_csv(a.out/'outlier_profiles.csv',index=False)
    sensitivity=[]
    for k in ['all']+focus[:12]:
        remove=np.zeros(n,bool) if k=='all' else flags[k];keep=~remove
        sensitivity.append({'diagnostic_exclusion':k,'n_excluded':int(remove.sum()),'n_remaining':int(keep.sum()),'remaining_gene_mean':float(burden[keep].mean()),'remaining_gene_median':float(np.median(burden[keep])),'max_class_exclusion_fraction':max(float(remove[y==lab].mean()) for lab in labels)})
    pd.DataFrame(sensitivity).to_csv(a.out/'outlier_sensitivity.csv',index=False)
    pd.DataFrame([{'gene':g,'mutated_samples':int(B[:,j].sum()),'multi_token_samples':int(gene_multi[j]),'max_unique_tokens_per_cell':int(gene_max[j]),'unique_cell_token_total':int(gene_tokens[j])} for j,g in enumerate(genes)]).sort_values(['max_unique_tokens_per_cell','multi_token_samples'],ascending=False).to_csv(a.out/'gene_token_concentration.csv',index=False)
    with a.train.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    s={'n':n,'genes':len(genes),'classes':len(labels),'sha256':sha,'missing_cells':int(missing.sum()),'gene_quantiles':np.quantile(burden,[0,.25,.5,.75,.9,.95,.99,1]).tolist(),'token_quantiles':np.quantile(total,[0,.25,.5,.75,.9,.95,.99,1]).tolist(),'raw_tokens':int(raw.sum()),'unique_cell_tokens':int(total.sum()),'type_counts':dict(zip(TYPES,map(int,count.sum(0)))),'duplicate_tokens':int(dups.sum()),'max_cell_tokens':int(maxcell.max()),'other_patterns':dict(unusual),'frameshift_shapes':dict(fs_shape),'frameshift_fields':dict(fs_fields),'flag_counts':{k:int(v.sum()) for k,v in flags.items()},'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'scikit-learn':sklearn.__version__},'IF_features':['log1p_gene_count','log1p_token_count','log1p_max_cell_tokens','log1p_multitoken_cells','log1p_duplicate_tokens']+[t+'_ratio' for t in TYPES]+['max_cell_fraction']}
    (a.out/'outlier_summary.json').write_text(json.dumps(s,indent=2),encoding='utf-8');print(json.dumps(s,indent=2))
if __name__=='__main__':main()
