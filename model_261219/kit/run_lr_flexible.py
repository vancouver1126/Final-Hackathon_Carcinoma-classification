"""Fixed 4500-column budget; group CV, LR only, Train only."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,time,warnings,hashlib,argparse,multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,scipy.sparse as sp,sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,log_loss
from sklearn.feature_selection import chi2
from features import Pipeline,build_data,parse_records
from features.v12_features import parse_token
from features.v41_features import NS,FS
from features.codon_spectrum import CODE,CHANNELS,COMP,transform
from features.v12_features import AA
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));import make_common_folds as cf
PARAMS=dict(C=.1,max_iter=400,class_weight='balanced',solver='lbfgs')
DESIGN={'P00_Support5':'binary support >=5; all other baseline columns retained','P01_Shrink':'P00 +5 fold-local shrinkage ratios','P02_Codon7':'P00 + existing missense codon7','P03_Codon9':'P00 + nine GitHub-inspired missense/nonsense codon proxies; exact token dedup; mapped denominator'}
TYPE=['missense','synonymous','nonsense','frameshift','other']
def codon9(R):
 m={}
 for a in AA:
  for b in AA+'*':
   if a==b:continue
   v=np.zeros(8);n=0
   for c0,aa in CODE.items():
    if aa!=a:continue
    for c1,bb in CODE.items():
     if bb!=b:continue
     d=[i for i in range(3) if c0[i]!=c1[i]]
     if len(d)!=1:continue
     k=d[0];x,y=c0[k],c1[k];n+=1
     v[6]+=int((x=='C' and k<2 and c0[k+1]=='G') or (x=='G' and k>0 and c0[k-1]=='C'))
     v[7]+=int((x,y) in [('A','G'),('G','A'),('C','T'),('T','C')])
     if x in 'AG':x,y=COMP[x],COMP[y]
     v[CHANNELS.index(x+'>'+y)]+=1
   if n:m[a,b]=v/n
 out=np.zeros((len(R),9),np.float32);mapped=np.zeros(len(R),int);ns=0
 for i,rec in enumerate(R):
  for g,ts in rec:
   for t in ts:
    if parse_token(t)[0]!='miss' and not NS.fullmatch(t):continue
    v=m.get((t[0],t[-1]))
    if v is not None:out[i,:8]+=v;mapped[i]+=1;ns+=int(bool(NS.fullmatch(t)))
 out[:,:8]/=np.maximum(mapped,1)[:,None];out[:,8]=mapped>0
 assert np.allclose(out[:,:6].sum(1),out[:,8],atol=1e-6) and np.allclose(out[:,7],out[:,2]+out[:,4],atol=1e-6)
 print('CODON AUDIT',dict(mapped=int(mapped.sum()),mapped_nonsense=ns,rows=int((mapped>0).sum())),flush=True)
 return out

def run(job):
 s,k,cases=job;tr=np.flatnonzero(F[s]!=k);va=np.flatnonzero(F[s]==k);assert not set(GROUPS[tr])&set(GROUPS[va]);pipe=Pipeline(G,'V12','M2').fit(DATA,tr);x=pipe.transform(DATA);names=np.asarray(pipe.names);support=np.asarray((x[tr]>0).sum(0)).ravel();keep=~(np.char.startswith(names,'binary:')&(support<5));base=x[:,keep].tocsr();bn=names[keep];prior=COUNTS[tr].sum(0,dtype=np.float64);prior/=prior.sum();sh=(COUNTS+10*prior)/(COUNTS.sum(1,keepdims=True)+10);old=ROOT/f'lr_compact_gentle/K05_BinarySupport5_{s}_{k}.npz'
 if old.exists():
  with np.load(old) as z:assert np.array_equal(bn,z['selected_names'])
  print(f'K05 verified {s}/{k}',flush=True)
 for c in cases:
  path=OUT/f'{c}_{s}_{k}.npz'
  if path.exists() or (c=='P00_Support5' and old.exists()):continue
  start=time.monotonic();extra,nn={'P00_Support5':(None,[]),'P01_Shrink':(sh,['shrink:'+t for t in TYPE]),'P02_Codon7':(CODON7,['codon7:'+t for t in CHANNELS+['no_single_path']]),'P03_Codon9':(CODON9,['codon9:'+t for t in CHANNELS+['within_codon_CpG','transition','has_mapped']])}[c];mat=base if extra is None else sp.hstack([base,sp.csr_matrix(extra)],format='csr');sel=np.concatenate([bn,nn]) if nn else bn
  assert len(set(sel))==mat.shape[1]
  with warnings.catch_warnings(record=True) as w:
   warnings.simplefilter('always');m=LogisticRegression(**PARAMS).fit(mat[tr],Y[tr]);p=m.predict_proba(mat[va]);q=m.predict(mat[tr]);msgs=[{'category':i.category.__name__,'message':str(i.message)} for i in w]
  assert np.array_equal(m.classes_,L) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
  r=dict(case=c,seed=s,fold=k,f1=f1_score(Y[va],L[p.argmax(1)],labels=L,average='macro',zero_division=0),train_f1=f1_score(Y[tr],q,labels=L,average='macro',zero_division=0),log_loss=log_loss(Y[va],p,labels=L),columns=mat.shape[1],seconds=time.monotonic()-start,lr_iterations=int(m.n_iter_[0]),warning_messages=msgs,removed_binary=int((~keep).sum()),prior=prior.tolist() if c=='P01_Shrink' else None,selected_names_sha256=hashlib.sha256('\n'.join(sel).encode()).hexdigest());tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,indices=va,prob=p,record=json.dumps(r),selected_names=sel);tmp.replace(path);print(json.dumps(r),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--train',required=True);a.add_argument('--out',required=True);a.add_argument('--seed',type=int,choices=cf.COMMON_SEEDS,default=42);a.add_argument('--folds',nargs='+',type=int,choices=range(5),default=list(range(5)));a.add_argument('--workers',type=int,default=2);a.add_argument('--cases',nargs='+',choices=DESIGN,default=list(DESIGN));args=a.parse_args();OUT=Path(args.out);OUT.mkdir(exist_ok=True,parents=True)
 assert cf.sha256_file(Path(args.train))==cf.TRAIN_SHA256 and sklearn.__version__=='1.8.0';D=pd.read_csv(args.train);G=[c for c in D if c not in ('ID','SUBCLASS')];Y=D.SUBCLASS.to_numpy();L=np.unique(Y);GROUPS,n=cf.make_groups(D);F={s:cf.make_folds(Y,GROUPS,s) for s in cf.COMMON_SEEDS};assert n==94 and len(set(GROUPS))==5703 and all(cf.fold_hash(f)==cf.EXPECTED_HASH[s] for s,f in F.items());old=np.load(ROOT/'team05_extended/common_results/metadata.npz');assert np.array_equal(D.ID.to_numpy(),old['ids']) and np.array_equal(Y,old['labels']) and all(np.array_equal(F[s],old[f'fold{s}']) for s in F);print('ALL 5 HASHES MATCH',flush=True)
 protocol=dict(train_sha256=cf.TRAIN_SHA256,fold_hashes={s:cf.fold_hash(f) for s,f in F.items()},params=PARAMS,design=DESIGN,selection='binary support >=5 in outer training only; codon research only, pending team approval; exact dedup; no observed DNA inference',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),test_access=False,p1=False,holdout_777=False,sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__);p=OUT/'protocol.json';canon=json.dumps(protocol,indent=2,sort_keys=True);assert not p.exists() or p.read_text()==canon;p.write_text(canon)
 R,raw=parse_records(D.fillna(''),G);del D,raw;rr=[];cc=[];COUNTS=np.zeros((len(R),5),np.float32)
 for i,row in enumerate(R):
  seen=set()
  for g,ts in row:
   for t in ts:
    kind,_=parse_token(t);typ=0 if kind=='miss' else 1 if kind=='syn' else 2 if NS.fullmatch(t) else 3 if FS.fullmatch(t) else 4;COUNTS[i,typ]+=1;seen.add(g*3+(0 if typ==1 else 1 if typ in (0,2,3) else 2))
  rr.extend([i]*len(seen));cc.extend(sorted(seen))
 CODON7=transform(R)[0];CODON9=codon9(R);DATA=build_data(R,G);del R,rr,cc;print('FEATURES READY',flush=True)
 jobs=[(args.seed,k,args.cases) for k in args.folds]
 with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('fork')) as ex:
  for _ in ex.map(run,jobs):pass
