"""Train-only hierarchical gene mutation features; final LR only."""
from run_lr_flexible import *
import run_lr_lookup as lookup
from sklearn.feature_extraction import DictVectorizer
from collections import defaultdict,Counter
import re
DESIGN_Q={
'Q01_TypeCount':('type','count'), 'Q02_Position':('position',), 'Q03_Exact':('exact',),
'Q04_PositionExact':('position','exact'), 'Q05_AllCodon':('type','count','position','exact','codon'),
'Q06_AllLookup':('type','count','position','exact','lookup'),
'Q07_AllCombined':('type','count','position','exact','codon','lookup','shrink')}
QUOTA={'type':120,'count':30,'position':100,'exact':100}; MIN_DF=5

def docs(R,G):
 out=[];counts=np.zeros((len(R),5),np.float32);audit=Counter()
 for i,row in enumerate(R):
  d={}
  for g,ts in row:
   gene=G[g]; n=len(ts)
   if n>1:d[f'count:{gene}']=float(np.log1p(n))
   for t in ts:
    kind,_=parse_token(t);typ=0 if kind=='miss' else 1 if kind=='syn' else 2 if NS.fullmatch(t) else 3 if FS.fullmatch(t) else 4
    counts[i,typ]+=1;d[f'exact:{gene}:{t}']=1.;audit[TYPE[typ]]+=1
    if typ in (0,1,4):d[f'type:{gene}:{TYPE[typ]}']=1.
    if typ<4:
     p=re.search(r'\d+',t).group();d[f'position:{gene}:{p}']=1.;audit['position_parsed']+=1
  out.append(d)
 return out,counts,dict(audit)

def signature(csc,j):
 a,b=csc.indptr[j:j+2];return hashlib.sha256(csc.indices[a:b].astype('<i4').tobytes()+csc.data[a:b].astype('<f4').tobytes()).digest()

def blocks(tr,va,base):
 v=DictVectorizer(sparse=True,sort=True,dtype=np.float32);xt=v.fit_transform([DOCS[i] for i in tr]).tocsr();xv=v.transform([DOCS[i] for i in va]).tocsr();names=np.asarray(v.get_feature_names_out(),dtype=str);support=np.asarray((xt>0).sum(0)).ravel();eligible=np.flatnonzero(support>=MIN_DF)
 scores=np.full(len(names),-np.inf);scores[eligible]=np.nan_to_num(chi2(xt[:,eligible],Y[tr])[0],nan=-np.inf)
 # Avoid identical training column vectors (not proven semantic equivalence); prioritize lower-level features.
 tc=xt.tocsc();bc=base[tr].tocsc();seen={signature(bc,j) for j in range(bc.shape[1])};res={};diag={}
 for typ,quota in QUOTA.items():
  cand=eligible[np.char.startswith(names[eligible],typ+':')];order=cand[np.argsort(-scores[cand],kind='stable')];sel=[];dup=0
  for j in order:
   sig=signature(tc,j)
   if sig in seen:dup+=1;continue
   seen.add(sig);sel.append(j)
   if len(sel)==quota:break
  ix=np.array(sel,dtype=int);res[typ]=(xt[:,ix],xv[:,ix],names[ix]);diag[typ]=dict(eligible=len(cand),selected=len(ix),skipped_identical_train_vectors=dup,selected_support_min=int(support[ix].min()) if len(ix) else None)
 return res,diag

def run(k):
 s=SEED;tr=np.flatnonzero(F[s]!=k);va=np.flatnonzero(F[s]==k);assert not set(GROUPS[tr])&set(GROUPS[va]);pipe=Pipeline(G,'V12','M2').fit(DATA,tr);x=pipe.transform(DATA);names=np.asarray(pipe.names);support=np.asarray((x[tr]>0).sum(0)).ravel();keep=~(np.char.startswith(names,'binary:')&(support<5));base=x[:,keep].tocsr();bn=names[keep]
 old=ROOT/f'lr_compact_gentle/K05_BinarySupport5_{s}_{k}.npz'
 if not old.exists():old=ROOT/f'lr_flexible/P00_Support5_{s}_{k}.npz'
 if old.exists():
  with np.load(old) as o:assert np.array_equal(o['selected_names'],bn)
 b,diag=blocks(tr,va,base);print('HIERARCHY SELECTION',s,k,diag,flush=True)
 prior=COUNTS[tr].sum(0,dtype=np.float64);prior/=prior.sum();sh=(COUNTS+10*prior)/(COUNTS.sum(1,keepdims=True)+10)
 b['shrink']=(sp.csr_matrix(sh[tr]),sp.csr_matrix(sh[va]),np.array(['shrink:'+t for t in TYPE]));b['codon']=(sp.csr_matrix(CODON[tr]),sp.csr_matrix(CODON[va]),np.array(['codon7:'+t for t in CHANNELS+['no_single_path']]))
 if any('lookup' in DESIGN_Q[c] for c in CASES if not (OUT/f'{c}_{s}_{k}.npz').exists()):
  z,audit=lookup.nested(tr,va);(OUT/f'inner_{s}_{k}.json').write_text(json.dumps(audit,indent=2));b['lookup']=(sp.csr_matrix(z[tr]),sp.csr_matrix(z[va]),np.array([f'lookup_jaccard:{c}' for c in L]+[f'lookup_rare:{c}' for c in L]+['lookup_sparse_gate','lookup_ambiguity_gate']));print('LOOKUP AUDIT',s,k,audit,flush=True)
 for case in CASES:
  path=OUT/f'{case}_{s}_{k}.npz'
  if path.exists():continue
  start=time.monotonic();keys=DESIGN_Q[case];xt=sp.hstack([base[tr]]+[b[t][0] for t in keys],format='csr');xv=sp.hstack([base[va]]+[b[t][1] for t in keys],format='csr');sel=np.concatenate([bn]+[b[t][2] for t in keys]);assert len(set(sel))==xt.shape[1]==xv.shape[1]
  with warnings.catch_warnings(record=True) as w:
   warnings.simplefilter('always');m=LogisticRegression(**PARAMS).fit(xt,Y[tr]);p=m.predict_proba(xv);q=m.predict(xt);msgs=[dict(category=i.category.__name__,message=str(i.message)) for i in w]
  assert np.array_equal(m.classes_,L) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
  r=dict(case=case,seed=s,fold=k,f1=f1_score(Y[va],L[p.argmax(1)],labels=L,average='macro',zero_division=0),train_f1=f1_score(Y[tr],q,labels=L,average='macro',zero_division=0),log_loss=log_loss(Y[va],p,labels=L),columns=xt.shape[1],seconds=time.monotonic()-start,lr_iterations=int(m.n_iter_[0]),warning_messages=msgs,selection=diag,selected_names_sha256=hashlib.sha256('\n'.join(sel).encode()).hexdigest());tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,indices=va,prob=p,record=json.dumps(r),selected_names=sel);tmp.replace(path);print(json.dumps(r),flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--train',required=True);a.add_argument('--seed',type=int,choices=cf.COMMON_SEEDS,default=42);a.add_argument('--folds',nargs='+',type=int,choices=range(5),default=[0,1]);a.add_argument('--workers',type=int,default=2);a.add_argument('--cases',nargs='+',choices=DESIGN_Q,default=list(DESIGN_Q));args=a.parse_args();OUT=ROOT/'lr_hierarchy';OUT.mkdir(exist_ok=True);SEED=args.seed;CASES=args.cases
 assert cf.sha256_file(Path(args.train))==cf.TRAIN_SHA256 and sklearn.__version__=='1.8.0';D=pd.read_csv(args.train);G=[c for c in D if c not in ('ID','SUBCLASS')];Y=D.SUBCLASS.to_numpy();L=np.unique(Y);GROUPS,n=cf.make_groups(D);F={s:cf.make_folds(Y,GROUPS,s) for s in cf.COMMON_SEEDS};assert n==94 and len(set(GROUPS))==5703 and all(cf.fold_hash(v)==cf.EXPECTED_HASH[s] for s,v in F.items());old=np.load(ROOT/'team05_extended/common_results/metadata.npz');assert np.array_equal(D.ID.to_numpy(),old['ids']) and np.array_equal(Y,old['labels']) and all(np.array_equal(F[s],old[f'fold{s}']) for s in F);print('ALL 5 HASHES MATCH',flush=True)
 protocol=dict(train_sha256=cf.TRAIN_SHA256,fold_hashes={s:cf.fold_hash(v) for s,v in F.items()},params=PARAMS,design=DESIGN_Q,quota=QUOTA,min_df=MIN_DF,selection='outer-train-only vocabulary, support>=5, chi2 rank, skip identical training vectors in fixed type/count/position/exact order; positions only strict missense/synonymous/nonsense/frameshift grammar; recurrent positions are not externally validated hotspots; no P1 normalization',lookup='reuse H01 group-disjoint nested reference, no label override; research pending team approval',codon='existing standard codon 7 possible paths, research pending approval',test_access=False,p1=False,holdout_777=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());p=OUT/'protocol.json';canon=json.dumps(protocol,indent=2,sort_keys=True);assert not p.exists() or p.read_text()==canon;p.write_text(canon)
 R,raw=parse_records(D.fillna(''),G);del D,raw;DOCS,COUNTS,parse_audit=docs(R,G);print('PARSE AUDIT',parse_audit,flush=True);CODON=transform(R)[0];DATA=build_data(R,G);lookup.Y=Y;lookup.GROUPS=GROUPS;lookup.L=L;lookup.DOC=[{f'{g}:{t}':1. for g,ts in row for t in ts} for row in R];lookup.COUNTS=np.asarray([len(row) for row in R]);del R;print('FEATURES READY',flush=True)
 with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('fork')) as ex:
  for _ in ex.map(run,args.folds):pass
