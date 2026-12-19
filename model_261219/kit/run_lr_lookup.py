"""Train-only, group cross-fitted lookup features, never label replacement."""
import run_lr_flexible as f
from run_lr_flexible import *
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import confusion_matrix
DESIGN_LOOKUP={'H01_Lookup':'P00 + 54 gated reference similarity features; 26 exact-token Jaccard maxima + 26 smoothed rare-token containment maxima + 2 gates'}

def reference(doc,counts,ref,query,y,groups,classes):
 assert not np.intersect1d(ref,query).size and not np.intersect1d(groups[ref],groups[query]).size
 assert set(y[ref])==set(classes)
 v=DictVectorizer(sparse=True,sort=True,dtype=np.float32)
 x=v.fit_transform([doc[i] for i in ref]).tocsr(); q=v.transform([doc[i] for i in query]).tocsr()
 df=np.asarray((x>0).sum(0)).ravel();rare=(df>=1)&(df<=2);xr=x[:,rare];qr=q[:,rare]
 rs=np.asarray(x.sum(1)).ravel();qs=np.asarray([len(doc[i]) for i in query]);qrare=np.asarray(qr.sum(1)).ravel()
 threshold=float(np.quantile(counts[ref][counts[ref]>0],.25)) if (counts[ref]>0).any() else 0.
 sparse=(counts[query]>0)&(counts[query]<=threshold)
 scores=np.zeros((len(query),len(classes)*2),np.float32);exact_excluded=0
 for b in range(0,len(query),128):
  e=min(b+128,len(query)); inter=(q[b:e]@x.T).toarray();den=qs[b:e,None]+rs[None,:]-inter
  exact=(inter>0)&(inter==qs[b:e,None])&(inter==rs[None,:]);exact_excluded+=int(exact.sum())
  sim=np.divide(inter,den,out=np.zeros_like(inter),where=den>0);sim[exact]=0
  ri=(qr[b:e]@xr.T).toarray();rare_sim=ri/(qrare[b:e,None]+2.);rare_sim[exact]=0
  for j,c in enumerate(classes):
   mask=y[ref]==c;scores[b:e,j]=sim[:,mask].max(1);scores[b:e,j+len(classes)]=rare_sim[:,mask].max(1)
 # Ambiguity is computed from feature values, not the query label.
 top=np.sort(scores[:,:len(classes)],axis=1)[:,-2:];amb=(top[:,0]>0)&((top[:,1]-top[:,0])<=.05)
 gate=sparse|amb;scores[~gate]=0
 out=np.column_stack([scores,sparse.astype(np.float32),amb.astype(np.float32)]).astype(np.float32)
 assert np.isfinite(out).all() and (out[~gate]==0).all()
 return out,dict(ref_rows=len(ref),query_rows=len(query),group_overlap=0,self_overlap=0,exact_matches_excluded=exact_excluded,rare_vocab=int(rare.sum()),sparse_threshold=threshold,sparse_queries=int(sparse.sum()),ambiguous_queries=int(amb.sum()),gated_queries=int(gate.sum()))

def nested(tr,va):
 z=np.full((len(Y),54),np.nan,np.float32);logs=[];covered=np.zeros(len(Y),int)
 for k,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(tr)),Y[tr],GROUPS[tr])):
  ref,query=tr[a],tr[b];z[query],audit=reference(DOC,COUNTS,ref,query,Y,GROUPS,L);covered[query]+=1;logs.append(dict(inner_fold=k,**audit))
 z[va],audit=reference(DOC,COUNTS,tr,va,Y,GROUPS,L);covered[va]+=1
 assert (covered==1).all() and np.isfinite(z).all()
 return z,dict(inner=logs,outer_validation=audit,coverage_min=int(covered.min()),coverage_max=int(covered.max()))

def job(k):
 tr=np.flatnonzero(F[42]!=k);va=np.flatnonzero(F[42]==k);assert not set(GROUPS[tr])&set(GROUPS[va]);start=time.monotonic()
 z,audit=nested(tr,va);(OUT/f'inner_42_{k}.json').write_text(json.dumps(audit,indent=2));print('LOOKUP AUDIT',k,audit,flush=True)
 pipe=Pipeline(G,'V12','M2').fit(DATA,tr);x=pipe.transform(DATA);names=np.asarray(pipe.names);support=np.asarray((x[tr]>0).sum(0)).ravel();keep=~(np.char.startswith(names,'binary:')&(support<5));bn=names[keep];base=x[:,keep].tocsr();prior=ROOT/f'lr_compact_gentle/K05_BinarySupport5_42_{k}.npz'
 if not prior.exists():prior=ROOT/f'lr_flexible/P00_Support5_42_{k}.npz'
 with np.load(prior) as old:assert np.array_equal(bn,old['selected_names'])
 mat=sp.hstack([base,sp.csr_matrix(z)],format='csr');sel=np.concatenate([bn,[f'lookup_jaccard:{c}' for c in L],[f'lookup_rare:{c}' for c in L],['lookup_sparse_gate','lookup_ambiguity_gate']]);assert mat.shape[1]==len(set(sel))
 with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter('always');m=LogisticRegression(**PARAMS).fit(mat[tr],Y[tr]);p=m.predict_proba(mat[va]);q=m.predict(mat[tr]);msgs=[dict(category=i.category.__name__,message=str(i.message)) for i in w]
 assert np.array_equal(m.classes_,L) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1)
 r=dict(case='H01_Lookup',seed=42,fold=k,f1=f1_score(Y[va],L[p.argmax(1)],labels=L,average='macro',zero_division=0),train_f1=f1_score(Y[tr],q,labels=L,average='macro',zero_division=0),log_loss=log_loss(Y[va],p,labels=L),columns=mat.shape[1],seconds=time.monotonic()-start,lr_iterations=int(m.n_iter_[0]),warning_messages=msgs,selected_names_sha256=hashlib.sha256('\n'.join(sel).encode()).hexdigest(),gated_validation=audit['outer_validation']['gated_queries']);path=OUT/f'H01_Lookup_42_{k}.npz';tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,indices=va,prob=p,record=json.dumps(r),selected_names=sel,gated=z[va,-2:].any(1));tmp.replace(path);print(json.dumps(r),flush=True)

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--train',required=True);a.add_argument('--folds',nargs='+',type=int,choices=range(5),default=[0,1]);args=a.parse_args();OUT=ROOT/'lr_lookup';OUT.mkdir(exist_ok=True)
 assert cf.sha256_file(Path(args.train))==cf.TRAIN_SHA256 and sklearn.__version__=='1.8.0';D=pd.read_csv(args.train);G=[c for c in D if c not in ('ID','SUBCLASS')];Y=D.SUBCLASS.to_numpy();L=np.unique(Y);GROUPS,n=cf.make_groups(D);F={s:cf.make_folds(Y,GROUPS,s) for s in cf.COMMON_SEEDS};assert n==94 and len(set(GROUPS))==5703 and all(cf.fold_hash(v)==cf.EXPECTED_HASH[s] for s,v in F.items());old=np.load(ROOT/'team05_extended/common_results/metadata.npz');assert np.array_equal(D.ID.to_numpy(),old['ids']) and np.array_equal(Y,old['labels']) and all(np.array_equal(F[s],old[f'fold{s}']) for s in F);print('ALL 5 HASHES MATCH',flush=True)
 protocol=dict(train_sha256=cf.TRAIN_SHA256,fold_hashes={s:cf.fold_hash(v) for s,v in F.items()},params=PARAMS,design=DESIGN_LOOKUP,inner='5-fold SGKF seed42, all reference/query groups disjoint, exact matches excluded explicitly',sparse_gate='positive mutated-gene count <= reference positive count Q25',ambiguous_gate='two positive class Jaccard maxima, difference <=0.05',rare='reference token DF1–2, overlap/(query known rare tokens+2)',lookup='classwise similarity only, no direct label, no postprocessing; supervised research pending team approval',test_access=False,p1=False,holdout_777=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());p=OUT/'protocol.json';canon=json.dumps(protocol,sort_keys=True,indent=2);assert not p.exists() or p.read_text()==canon;p.write_text(canon)
 R,raw=parse_records(D.fillna(''),G);del D,raw;DOC=[{f'{g}:{t}':1. for g,ts in row for t in ts} for row in R];COUNTS=np.asarray([len(row) for row in R]);DATA=build_data(R,G);del R;print('FEATURES READY',flush=True)
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('fork')) as ex:
  for _ in ex.map(job,[k for k in args.folds if not (OUT/f'H01_Lookup_42_{k}.npz').exists()]):pass
