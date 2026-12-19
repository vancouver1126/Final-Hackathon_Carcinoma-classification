"""Q07 full-Train fit; same features and LR as CV. Test only after model frozen.
No Test statistics, no label override. Same binary group excluded per query.
"""
import run_lr_hierarchy as q
import run_lr_lookup as lk
from run_lr_flexible import *
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction import DictVectorizer
import joblib, platform, scipy

def key(r):
    b=np.asarray([not(pd.isna(v) or (isinstance(v,str) and v.strip() in ('','WT'))) for v in r],bool)
    return hashlib.md5(np.packbits(b).tobytes()).hexdigest() if b.any() else None

def fit_lookup(refdoc,refcounts):
    v=DictVectorizer(sparse=True,sort=True,dtype=np.float32);x=v.fit_transform(refdoc).tocsr()
    df=np.asarray((x>0).sum(0)).ravel();rare=(df>=1)&(df<=2)
    threshold=float(np.quantile(refcounts[refcounts>0],.25)) if (refcounts>0).any() else 0.
    return v,x,rare,x[:,rare],np.asarray(x.sum(1)).ravel(),threshold

def q_lookup(doc,counts,ref,y,classes,refkeys,qkeys):
    # Same math as CV reference, with row-specific same-group masking at inference.
    v,x,rare,xr,rs,threshold=ref;z=v.transform(doc).tocsr();zr=z[:,rare]
    qs=np.asarray([len(d) for d in doc]);qr=np.asarray(zr.sum(1)).ravel()
    sparse=(counts>0)&(counts<=threshold); scores=np.zeros((len(doc),2*len(classes)),np.float32)
    rk=np.asarray(refkeys,object)
    for b in range(0,len(doc),128):
        e=min(b+128,len(doc));inter=(z[b:e]@x.T).toarray();den=qs[b:e,None]+rs[None,:]-inter
        exact=(inter>0)&(inter==qs[b:e,None])&(inter==rs[None,:])
        same=np.array([(rk==g) if g is not None else np.zeros(len(rk),bool) for g in qkeys[b:e]])
        excluded=exact|same
        sim=np.divide(inter,den,out=np.zeros_like(inter),where=den>0);sim[excluded]=0
        ri=(zr[b:e]@xr.T).toarray();rare_sim=ri/(qr[b:e,None]+2.);rare_sim[excluded]=0
        for j,c in enumerate(classes):
            mask=y==c;scores[b:e,j]=sim[:,mask].max(1);scores[b:e,j+len(classes)]=rare_sim[:,mask].max(1)
    top=np.sort(scores[:,:len(classes)],axis=1)[:,-2:];amb=(top[:,0]>0)&((top[:,1]-top[:,0])<=.05);gate=sparse|amb;scores[~gate]=0
    out=np.column_stack([scores,sparse.astype(np.float32),amb.astype(np.float32)]).astype(np.float32)
    assert np.isfinite(out).all() and (out[~gate]==0).all();return out

def rawdocs(R):return [{f'{g}:{t}':1. for g,ts in row for t in ts} for row in R]
def make(args):
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    assert cf.sha256_file(Path(args.train))==cf.TRAIN_SHA256 and sklearn.__version__=='1.8.0'
    D=pd.read_csv(args.train);G=[c for c in D if c not in ('ID','SUBCLASS')];Y=D.SUBCLASS.to_numpy();L=np.unique(Y);groups,n=cf.make_groups(D);assert n==94 and len(set(groups))==5703
    hashes={s:cf.fold_hash(cf.make_folds(Y,groups,s)) for s in cf.COMMON_SEEDS};assert hashes==cf.EXPECTED_HASH
    print('ALL 5 HASHES MATCH',flush=True)
    rk=[key(r) for r in D[G].to_numpy()];R,_=parse_records(D.fillna(''),G);del D,_
    refdocs=rawdocs(R);rc=np.asarray([len(row) for row in R]);DATA=build_data(R,G);docs,counts,_=q.docs(R,G);codon=transform(R)[0];del R
    tr=np.arange(len(Y));pipe=Pipeline(G,'V12','M2').fit(DATA,tr);x=pipe.transform(DATA);names=np.asarray(pipe.names);support=np.asarray((x>0).sum(0)).ravel();keep=~(np.char.startswith(names,'binary:')&(support<5));base=x[:,keep].tocsr();bn=names[keep]
    q.DOCS=docs;q.Y=Y;blocks,diag=q.blocks(tr,tr[:1],base);sel=np.concatenate([bn]+[blocks[t][2] for t in q.QUOTA]);vv=DictVectorizer(sparse=True,sort=True,dtype=np.float32);vv.feature_names_=list(sel[len(bn):]);vv.vocabulary_={n:i for i,n in enumerate(vv.feature_names_)}
    prior=counts.sum(0,dtype=np.float64);prior/=prior.sum();sh=(counts+10*prior)/(counts.sum(1,keepdims=True)+10)
    z=np.full((len(Y),54),np.nan,np.float32);covered=np.zeros(len(Y),int);audits=[]
    for k,(a,b) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(np.zeros(len(Y)),Y,groups)):
        z[b],audit=lk.reference(refdocs,rc,a,b,Y,groups,L);covered[b]+=1;audits.append(audit)
        # verify new reference implementation matches CV for group-disjoint query sample
        if k==0:
            check=b[:12];expected,_=lk.reference(refdocs,rc,a,check,Y,groups,L)
            actual=q_lookup([refdocs[i] for i in check],rc[check],fit_lookup([refdocs[i] for i in a],rc[a]),Y[a],L,[rk[i] for i in a],[rk[i] for i in check]);assert np.allclose(actual,expected)
    assert (covered==1).all() and np.isfinite(z).all()
    xt=sp.hstack([base]+[blocks[t][0] for t in q.QUOTA]+[sp.csr_matrix(codon),sp.csr_matrix(z),sp.csr_matrix(sh)],format='csr');feature_names=np.concatenate([sel,[f'codon7:{t}' for t in CHANNELS+['no_single_path']],[f'lookup_jaccard:{c}' for c in L],[f'lookup_rare:{c}' for c in L],['lookup_sparse_gate','lookup_ambiguity_gate'],['shrink:'+t for t in TYPE]])
    assert len(set(feature_names))==xt.shape[1]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always');m=LogisticRegression(**PARAMS).fit(xt,Y);msgs=[dict(category=i.category.__name__,message=str(i.message)) for i in w]
    assert np.array_equal(m.classes_,L)
    audit=dict(train_sha256=cf.TRAIN_SHA256,fold_hashes=hashes,params=PARAMS,model_random_state=None,inner_seed=42,features=int(xt.shape[1]),iterations=int(m.n_iter_[0]),warning_messages=msgs,selection=diag,inner=audits,python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__,test_access_before_fit=False,feature_names_sha256=hashlib.sha256('\n'.join(feature_names).encode()).hexdigest())
    (out/'fit_audit.json').write_text(json.dumps(audit,indent=2));(out/'feature_names.txt').write_text('\n'.join(feature_names)+'\n');pipe.save(out/'base_pipeline.json');ref=fit_lookup(refdocs,rc);print('FULL TRAIN FIT COMPLETE',audit['features'],audit['iterations'],flush=True)
    # Do not persist patient rows to a public repo. Private model bundle includes reference data only if explicitly needed; not saved here.
    del xt,DATA,docs,blocks,base,x,z,counts,codon,sh,q.DOCS
    # Test access begins here. Output-only schema check; no mutation-format EDA.
    T=pd.read_csv(args.test);S=pd.read_csv(args.sample);assert list(T.columns)==['ID']+G and len(T)==len(S)==2546 and T.ID.is_unique and S.ID.is_unique and set(T.ID)==set(S.ID)
    assert list(S.columns)==['ID','SUBCLASS'];T=T.set_index('ID').loc[S.ID].reset_index();tk=[key(r) for r in T[G].to_numpy()];ids=T.ID.to_numpy();R,_=parse_records(T.fillna(''),G);del T,_
    td,tc,_=q.docs(R,G);tb=pipe.transform(build_data(R,G))[:,keep];tv=vv.transform(td);tco=transform(R)[0];tsh=(tc+10*prior)/(tc.sum(1,keepdims=True)+10);tld=rawdocs(R);tlc=np.asarray([len(row) for row in R]);tl=q_lookup(tld,tlc,ref,Y,L,rk,tk)
    # Row-independence: compare a single query with batched results, using fixed reference.
    for i in [0,len(ids)-1]:
        one=q_lookup(tld[i:i+1],tlc[i:i+1],ref,Y,L,rk,tk[i:i+1]);assert np.allclose(one,tl[i:i+1])
    test=sp.hstack([tb,tv,sp.csr_matrix(tco),sp.csr_matrix(tl),sp.csr_matrix(tsh)],format='csr');assert test.shape[1]==m.n_features_in_
    p=m.predict_proba(test);assert p.shape==(2546,26) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-12)
    pred=pd.DataFrame(p,columns=L);pred.insert(0,'ID',ids);sub=pd.DataFrame({'ID':ids,'SUBCLASS':L[p.argmax(1)]});assert pred.ID.equals(S.ID) and sub.ID.equals(S.ID)
    probfile=out/'TEAM05_고은_Q07_pred_proba.csv';subfile=out/'TEAM05_Q07_submission.csv';pred.to_csv(probfile,index=False);sub.to_csv(subfile,index=False)
    back=pd.read_csv(probfile);check=pd.read_csv(subfile);assert back.ID.equals(S.ID) and check.ID.equals(S.ID) and back.ID.is_unique and not back.isna().any().any() and np.allclose(back[L].sum(1),1,atol=1e-12) and np.array_equal(check.SUBCLASS.to_numpy(),L[back[L].to_numpy().argmax(1)])
    audit.update(test_rows=len(ids),probability_columns=26,row_sum_max_abs_error=float(np.max(abs(back[L].sum(1)-1))),test_missing=int(back.isna().sum().sum()),sample_order_verified=True,independent_lookup_check=True,submission_sha256=cf.sha256_file(subfile),pred_proba_sha256=cf.sha256_file(probfile));(out/'fit_audit.json').write_text(json.dumps(audit,indent=2));print('SUBMISSION VERIFIED',flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--train',required=True);a.add_argument('--test',required=True);a.add_argument('--sample',required=True);a.add_argument('--out',required=True);make(a.parse_args())
