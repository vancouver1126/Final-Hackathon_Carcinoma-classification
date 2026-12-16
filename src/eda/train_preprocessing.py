"""Train-only feature extraction audit. Usage: python train_preprocessing.py data/raw/train.csv --out preprocessing_summary.json"""
import argparse,json,re,hashlib
from pathlib import Path
from collections import Counter
from itertools import permutations
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize,RobustScaler

AA='ACDEFGHIKLMNPQRSTVWY'
TYPES=('Missense','Synonymous','Nonsense-like','Frameshift-like','Indel-like','Other')
PAIRS=tuple(a+b for a,b in permutations(AA,2)); PI={p:i for i,p in enumerate(PAIRS)}
SUB=re.compile(rf'([{AA}])(\d+)([{AA}])')
STOP=re.compile(rf'([{AA}])(\d+)(?:\*|Ter)')
FS=re.compile(rf'([{AA}]*)(-?\d+)([{AA}]?)fs((?:\*?\d+|Ter\d+)?)')
INDEL=re.compile(rf'[{AA}]\d+(?:_[{AA}]\d+)?(?:delins|del|ins|dup)[{AA}]*')
GROUPS=('binary','count','log_count','type_binary','type_count','multi_hit','position','bin10','bin50','bin100','exact')
def parse_token(t):
    """Conservative candidate; not complete HGVS validation. X remains ambiguous."""
    m=SUB.fullmatch(t)
    if m and int(m[2])>0:return ('Synonymous' if m[1]==m[3] else 'Missense',int(m[2]),m[1],m[3])
    m=STOP.fullmatch(t)
    if m and int(m[2])>0:return 'Nonsense-like',int(m[2]),m[1],None
    m=FS.fullmatch(t)
    if m:return 'Frameshift-like',int(m[2]) if int(m[2])>0 and len(m[1])==1 else None,m[1] if len(m[1])==1 else None,m[3] or None
    if INDEL.fullmatch(t):return 'Indel-like',None,None,None
    return 'Other',None,None,None

def row_features(cells,n_genes):
    f={k:{} for k in GROUPS}; types=Counter(); aa=np.zeros(380,np.float32); refcount=np.zeros(20,np.float32); altcount=refcount.copy();quality=Counter();maxcell=multi=0
    for gene,raw in cells:
        if pd.isna(raw) or not str(raw).strip():quality['missing_cells']+=1;continue
        ts=str(raw).split()
        if ts==['WT']:continue
        if 'WT' in ts:quality['mixed_WT_cells']+=1;ts=[t for t in ts if t!='WT']
        unique=set(ts);n=len(unique)
        if not n:continue
        quality['duplicate_excess']+=len(ts)-n;maxcell=max(maxcell,n);multi+=n>1
        f['binary'][gene]=1;f['count'][gene]=n;f['log_count'][gene]=np.log1p(n)
        if n>1:f['multi_hit'][gene]=1
        for t in unique:
            typ,pos,ref,alt=parse_token(t);types[typ]+=1;key=gene+'|'+typ
            f['type_binary'][key]=1;f['type_count'][key]=f['type_count'].get(key,0)+1
            if typ=='Other':quality['other_tokens']+=1
            if typ=='Frameshift-like' and pos is None:quality['ambiguous_fs_position']+=1
            if typ=='Missense':
                aa[PI[ref+alt]]+=1;refcount[AA.index(ref)]+=1;altcount[AA.index(alt)]+=1
                f['exact'][gene+'|'+t]=1;f['position'][gene+'|'+str(pos)]=1
                for w in (10,50,100):f['bin'+str(w)][gene+'|'+str((pos-1)//w)]=1
    total=sum(types.values());burden=len(f['binary']);miss=types['Missense']
    sample=[burden,total,np.log1p(burden),np.log1p(total),multi,maxcell,int(burden==0 and quality['missing_cells']==0 and quality['mixed_WT_cells']==0),int(total==0),maxcell/total if total else 0,burden/n_genes]
    sample += [types[t] for t in TYPES]+[types[t]/total if total else 0 for t in TYPES]
    return f,np.array(sample,np.float32),aa,aa/miss if miss else aa.copy(),np.concatenate([refcount,altcount]),altcount-refcount,quality

class SparseGroupEncoder:
    def __init__(self,min_support=1):self.min_support=min_support
    def fit(self,rows):
        self.vec=DictVectorizer(sparse=True,dtype=np.float32);x=self.vec.fit_transform(rows).tocsc();x.eliminate_zeros()
        support=np.diff(x.indptr);mean=np.asarray(x.mean(axis=0)).ravel();sq=np.asarray(x.power(2).mean(axis=0)).ravel()
        self.keep=np.flatnonzero((support>=self.min_support)&((sq-mean**2)>1e-10));self.selected=set(self.vec.get_feature_names_out()[self.keep]);return self
    def transform(self,rows):return self.vec.transform(rows).tocsr()[:,self.keep]
    def audit(self,rows):
        n=sum(len(r) for r in rows);unseen=sum(sum(k not in self.vec.vocabulary_ for k in r) for r in rows);excluded=sum(sum(k not in self.selected for k in r) for r in rows)
        return {'validation_active_keys':n,'unseen_keys':unseen,'unseen_pct':100*unseen/n if n else None,'not_retained_keys':excluded,'not_retained_pct':100*excluded/n if n else None}

def tests():
    assert parse_token('K16fs')[0]=='Frameshift-like' and parse_token('S221Kfs')==('Frameshift-like',221,'S','K')
    assert parse_token('R97Pfs*23')[0]=='Frameshift-like' and parse_token('R213X')[0]=='Other' and parse_token('R213*')[0]=='Nonsense-like'
    assert parse_token('721_722LA>FS')[0]=='Other' and parse_token('-287fs')[1] is None
    f,s,aa,rat,origalt,net,q=row_features([('TP53','R100H R101H R100H R213*'),('BRAF','WT'),('X','')],3)
    assert f['count']['TP53']==3 and f['type_count']['TP53|Missense']==2 and f['bin100']=={'TP53|0':1,'TP53|1':1}
    assert q['duplicate_excess']==1 and q['missing_cells']==1 and net.sum()==0 and aa.sum()==2 and np.isclose(rat.sum(),1)
    e=SparseGroupEncoder().fit([{'a':1},{'b':1}]);x=e.transform([{'a':1,'novel':1}]);z=e.transform([{'a':1,'novel':1},{'b':1}]);assert (x!=z[:1]).nnz==0 and 'novel' not in e.selected
    a=row_features([('G','WT')],1);assert a[1][6]==1 and a[2].sum()==0 and a[3].sum()==0
    return 'passed'

def main():
    p=argparse.ArgumentParser();p.add_argument('train',type=Path);p.add_argument('--out',type=Path,default=Path('results/preprocessing_summary.json'));args=p.parse_args()
    if 'test' in args.train.name.lower():raise ValueError('Train only')
    df=pd.read_csv(args.train,dtype=str,keep_default_na=False)
    if not {'ID','SUBCLASS'}<=set(df.columns) or df.SUBCLASS.eq('').any():raise ValueError('Labeled training data required')
    genes=[g for g in df if g not in ('ID','SUBCLASS')];y=df.SUBCLASS.to_numpy();X=df[genes].to_numpy();n=len(df);B=(X!='WT')&(X!='');mapping={};groups=np.array([mapping.setdefault(tuple(np.flatnonzero(b)),len(mapping)) for b in B]);folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(B,y,groups));tr,va=folds[0]
    features=[];sample=[];aac=[];aar=[];origalt=[];net=[];quality=Counter();types=Counter()
    for i in range(n):
        ix=np.flatnonzero(B[i]|(X[i]==''));f,s,c,r,o,d,q=row_features([(genes[j],X[i,j]) for j in ix],len(genes));features.append(f);sample.append(s);aac.append(c);aar.append(r);origalt.append(o);net.append(d);quality.update(q)
        for k,v in f['type_count'].items():types[k.rsplit('|',1)[1]]+=v
    S=np.stack(sample);C=np.stack(aac);R=np.stack(aar);O=np.stack(origalt);D=np.stack(net)
    assert np.all(D.sum(1)==0) and np.allclose(R.sum(1)[C.sum(1)>0],1) and np.all(R.sum(1)[C.sum(1)==0]==0)
    assert np.array_equal(S[:,0],B.sum(1));assert not np.isin(groups[va],groups[tr]).any()
    with args.train.open('rb') as fp:sha=hashlib.file_digest(fp,'sha256').hexdigest()
    out={'unit_checks':tests(),'rows':n,'genes':len(genes),'classes':len(set(y)),'train_sha256':sha,'folds':[{'fold':i,'train':len(t),'validation':len(v),'overlap':int(np.isin(groups[v],groups[t]).sum()),'minimum_validation_class_support':min(Counter(y[v]).get(c,0) for c in set(y))} for i,(t,v) in enumerate(folds)],'fold_audited':0,'quality':dict(quality),'type_counts':dict(types),'all_train':{'multi_hit_rows':int((S[:,4]>0).sum()),'rows_with_nonzero_net_aa':int(np.any(D!=0,axis=1).sum()),'rows_with_missense':int((C.sum(1)>0).sum()),'observed_substitutions':int((C.sum(0)>0).sum()),'unique_tokens':int(S[:,1].sum())},'groups':{}}
    matrices={}
    for k in GROUPS:
        a=[features[i][k] for i in tr];b=[features[i][k] for i in va];minimum=3 if k in ('exact','position','bin10','bin50','bin100') else 1
        e=SparseGroupEncoder(minimum).fit(a);u=e.transform(a);v=e.transform(b)
        assert u.shape[1]==v.shape[1] and (v[:1]!=e.transform(b[:1])).nnz==0
        out['groups'][k]={'min_support':minimum,'train_vocab':len(e.vec.vocabulary_),'retained':u.shape[1],'train_nnz':int(u.nnz),'validation_nnz':int(v.nnz),**e.audit(b)}
        if k=='binary':matrices[k]=u
        print(k,out['groups'][k]['retained'],flush=True)
    count=Counter();binary=Counter()
    for i in tr:count.update(features[i]['count']);binary.update(features[i]['binary'])
    out['redundancy']={'observed_genes':len(binary),'binary_count_identical_genes':sum(count[g]==binary[g] for g in binary)}
    m=matrices['binary']; nt=len(tr); marg=np.asarray(m.sum(axis=0)).ravel()/nt;mi=np.zeros(m.shape[1]);
    for label in np.unique(y[tr]):
        mask=y[tr]==label; py=mask.mean(); joint=np.asarray(m[mask].sum(axis=0)).ravel()/nt
        for actual,expected in ((joint,marg*py),(py-joint,(1-marg)*py)):
            valid=(actual>0)&(expected>0);mi[valid]+=actual[valid]*np.log(actual[valid]/expected[valid])
    assert np.isfinite(mi).all();out['mi_selection']={'eligible':len(mi),'top_k_candidate_dimensions':[min(k,len(mi)) for k in (100,300,500,1000)]}
    scaler=RobustScaler().fit(S[tr,:2]);scaled=scaler.transform(S[va,:2]);cap=np.quantile(S[tr,:2],.99,axis=0);clipped=np.minimum(S[va,:2],cap);l2=normalize(m,norm='l2');assert np.isfinite(scaled).all() and np.isfinite(clipped).all() and np.isfinite(l2.data).all()
    out['fixed_dimensions']={'sample':S.shape[1],'aa_count':C.shape[1],'aa_ratio':R.shape[1],'aa_reference_alternate':O.shape[1],'net_aa':D.shape[1]};out['robust_transform']={'train_p99_gene_token_caps':cap.tolist(),'validation_clipped_rows':int(np.any(S[va,:2]>cap,axis=1).sum()),'robust_scaling_finite':True,'l2_finite':True};out['model_training']='not performed';out['note']='Validation is internal Train fold 0; retained-key rate includes unseen and training support/constant exclusions. No sample data exported.'
    args.out.parent.mkdir(parents=True,exist_ok=True);args.out.write_text(json.dumps(out,indent=2,ensure_ascii=False));print('Done',flush=True)
if __name__=='__main__':main()
