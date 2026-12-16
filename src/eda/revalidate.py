import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np,pandas as pd,networkx as nx
from scipy import sparse as sp
from scipy.special import xlogy
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.exceptions import ConvergenceWarning
import warnings,time,sklearn
from train_domain_eda import parse,AA,FS,COMPLEX
p=Path(sys.argv[1]);assert 'test' not in p.name.lower();df=pd.read_csv(p,dtype=str,keep_default_na=False);assert {'ID','SUBCLASS'}<=set(df);g=np.array([x for x in df if x not in ('ID','SUBCLASS')]);X=df[g].to_numpy();labels,y=np.unique(df.SUBCLASS,return_inverse=True);n=len(y);C=len(labels);assert C==26
B=sp.csr_matrix((X!='WT')&(X!=''),dtype=float);bur=np.asarray(B.sum(1)).ravel();gm={};groups=np.array([gm.setdefault(tuple(B.indices[B.indptr[i]:B.indptr[i+1]]),len(gm)) for i in range(n)]);folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(B,y,groups));assert all(not np.isin(groups[v],groups[t]).any() for t,v in folds)
def ent(a):
 a=np.array(a,float);s=a.sum(axis=-1,keepdims=True);q=np.divide(a,s,out=np.zeros_like(a),where=s>0);return -xlogy(q,q).sum(axis=-1)
def mi(A,Y):
 N=len(Y);z=np.eye(C)[Y];nc=z.sum(0);u=np.asarray(A.T@z);s=np.asarray(A.sum(0)).ravel();o=np.zeros(len(s))
 for w,d in [(u,s),(nc-u,N-s)]:
  ex=d[:,None]*nc/N;rat=np.divide(w,ex,out=np.ones_like(w),where=(w>0)&(ex>0));o+=xlogy(w,rat).sum(1)/N
 return o
def save(R):Path('revalidation_results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))
TYPES=['Missense','Synonymous','Nonsense-like','Frameshift-like','Indel-like','Other'];pairs=[(r,s) for r in AA for s in AA if r!=s];aid={x:i for i,x in enumerate(pairs)};aa=np.zeros((n,380));typ=np.zeros((n,6));ann=np.zeros((n,6));arch=np.zeros((n,7));rows={k:[] for k in ['type','pos','bin','exact']};positions=defaultdict(Counter);ctx=defaultdict(list);multi=set()
for i in range(n):
 d={k:{} for k in rows};cnt=[]
 for j in B.indices[B.indptr[i]:B.indptr[i+1]]:
  gene=g[j];raw=X[i,j].split();ts=set(raw)-{'WT'};cnt.append(len(ts));ann[i,0]+=len(raw)-len(ts);ann[i,1]+=sum(map(len,ts));
  if len(ts)>1:multi.add(j)
  for tok in ts:
   ty,pos,r,s=parse(tok);typ[i,TYPES.index(ty)]+=1;d['type'][gene+'|'+ty]=1;d['exact'][gene+'|'+tok]=1;m=FS.fullmatch(tok);ann[i,2]+=ty=='Other';ann[i,3]+=bool(COMPLEX.fullmatch(tok));ann[i,4]+=bool(m and len(m[1])!=1);ann[i,5]+=bool(m and int(m[2])<=0)
   if ty=='Missense':aa[i,aid[r,s]]+=1
   if pos is not None and r:positions[gene][pos]+=1;d['pos'][f'{gene}|{pos}']=1;d['bin'][f'{gene}|{ty}|{(pos-1)//100}']=1
   if (gene,tok) in [('BRAF','V600E'),('IDH1','R132H')]:ctx[gene+'|'+tok].append(i)
 z=np.array(cnt,float);s=z.sum();arch[i]=[s,ent(z),sum((z/s)**2) if s else 0,max(z,default=0),sum(z>1),ent(typ[i]),ent(aa[i])]
 for k in rows:rows[k].append(d[k])
del X,df
R={'n':n,'genes':len(g),'labels':labels,'folds':[],'network':[],'models':{},'status':'running'}
ratio=np.divide(aa,aa.sum(1,keepdims=True),out=np.zeros_like(aa),where=aa.sum(1,keepdims=True)>0)
# Cache internal features in memory only; no row-level exports.
def vec(k,t,v,h=3):
 d=DictVectorizer();a=d.fit_transform([rows[k][i] for i in t]).tocsc();b=d.transform([rows[k][i] for i in v]).tocsr();s=np.diff(a.indptr);keep=(s>=h)&(s<len(t));return a[:,keep].tocsr(),b[:,keep].tocsr(),s,b
def fit(a,b,Y):
 with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter('always',ConvergenceWarning)
  m=OneVsRestClassifier(LogisticRegression(solver='liblinear',dual=True,C=1,class_weight='balanced',tol=1e-4,max_iter=5000,random_state=42),n_jobs=1);m.fit(a,Y)
 cw=sum(issubclass(x.category,ConvergenceWarning) for x in w)
 return m.predict(b),m.predict_proba(b),cw,max(int(e.n_iter_.max()) for e in m.estimators_)
def block(a):return normalize(sp.csr_matrix(a,dtype=float),norm='l2',axis=1)*3

def score(Y,p):return dict(f1=f1_score(Y,p,labels=np.arange(C),average='macro',zero_division=0),accuracy=accuracy_score(Y,p))
preds={};prob=np.zeros((n,C));nn=np.zeros(n);pur=np.full(n,np.nan);cov=[];mis=[];esets=[];lc=defaultdict(list)
def record(k,t,v,a,b):
 start=time.monotonic();p,q,cw,its=fit(a,b,y[t]);preds.setdefault(k,np.full(n,-1,int))[v]=p
 if k=='type':prob[v]=q
 r=dict(**score(y[v],p),warnings=cw,max_iterations=its,dimensions=a.shape[1],seconds=round(time.monotonic()-start,3));print(k,r,flush=True);return r
for f,(t,v) in enumerate(folds):
 bt,bv=B[t],B[v];m=mi(bt,y[t]);sel=np.argsort(-m)[:100];mis.append(set(sel[:50]));Y=np.eye(C)[y[t]];adj=np.zeros(len(g));edges=[0,6,16,41,101,np.inf]
 for lo,hi in zip(edges[:-1],edges[1:]):
  a1=(bur[t]-1>=lo)&(bur[t]-1<hi);a0=(bur[t]>=lo)&(bur[t]<hi);u=np.asarray(bt[a1].T@Y[a1]);z=Y[a0].sum(0)-np.asarray(bt[a0].T@Y[a0]);tot=u+z;ns=tot.sum(1)
  for w in [u,z]:
   ex=np.divide(w.sum(1)[:,None]*tot,ns[:,None],out=np.zeros_like(tot),where=ns[:,None]>0);rat=np.divide(w,ex,out=np.ones_like(w),where=(w>0)&(ex>0));adj+=xlogy(w,rat).sum(1)/len(t)
 tr,va,*_=vec('type',t,v);dense=np.column_stack([np.log1p(bur),np.log1p(arch[:,0]),arch[:,1:],np.divide(typ,typ.sum(1,keepdims=True),out=np.zeros_like(typ),where=typ.sum(1,keepdims=True)>0)]);sc=StandardScaler().fit(dense[t]);dt=sc.transform(dense[t]);dv=sc.transform(dense[v]);T=bt[:,sel].toarray();V=bv[:,sel].toarray();bins=np.digitize(bur[t]-T.sum(1),[5,15,40,100]);res=T.copy()
 for b in np.unique(bins):res[bins==b]-=T[bins==b].mean(0)
 norm=np.linalg.norm(res,axis=0);cor=res.T@res/np.maximum(norm[:,None]*norm[None,:],1e-12);co=T.T@T;G=nx.Graph();G.add_nodes_from(range(len(sel)));es=sorted([(i,j,float(cor[i,j])) for i,j in zip(*np.triu_indices(len(sel),1)) if co[i,j]>=5 and cor[i,j]>=.12],key=lambda z:-z[2])[:250];G.add_weighted_edges_from(es);mods=list(nx.community.greedy_modularity_communities(G,weight='weight')) if es else [{i} for i in G];mods=sorted(mods,key=lambda s:(-len(s),min(s)));M=np.zeros((len(sel),len(mods)))
 for k,s in enumerate(mods):M[list(s),k]=1/len(s)
 W=nx.to_numpy_array(G,weight='weight');Q=W+np.eye(len(sel));Q/=Q.sum(1,keepdims=True);val,U=np.linalg.eigh(W);E=U[:,np.argsort(-val)[:16]];pl=[(i,j) for i,j in zip(*np.triu_indices(len(sel),1)) if co[i,j]>=5];I=np.column_stack([T[:,i]*T[:,j] for i,j in pl]);im=mi(I,y[t]);pk=np.argsort(-im)[:150];it=I[:,pk];iv=np.column_stack([V[:,pl[k][0]]*V[:,pl[k][1]] for k in pk]);esets.append({tuple(sorted((g[sel[i]],g[sel[j]]))) for i,j,w in es});R['network'].append(dict(fold=f,nodes=len(sel),edges=len(es),modules=len(mods),sizes=[len(s) for s in mods],hubs=[dict(gene=g[sel[i]],degree=d) for i,d in sorted(G.degree(),key=lambda z:-z[1])[:8]],top_edges=[dict(a=g[sel[i]],b=g[sel[j]],cor=w,support=co[i,j]) for i,j,w in es[:8]],top_interactions=[dict(a=g[sel[pl[k][0]]],b=g[sel[pl[k][1]]],mi=im[k]) for k in pk[:8]]))
 addons={'arch':(dt,dv),'aa':(ratio[t],ratio[v]),'bin':vec('bin',t,v)[:2],'exact':vec('exact',t,v)[:2],'interaction':(it,iv),'module':(T@M,V@M),'propagation':(.5*T+.5*T@Q,.5*V+.5*V@Q),'embedding':(T@E,V@E),'binary':(bt,bv)};scs={}
 tr,va=block(tr),block(va);addons={k:(block(a),block(b)) for k,(a,b) in addons.items()}
 scs['type']=record('type',t,v,tr,va)
 for k,keys in [('type+arch',['arch']),('type+aa',['aa']),('type+arch+aa',['arch','aa']),('type+bin',['bin']),('type+exact',['exact']),('type+interaction',['interaction']),('type+network',['module','propagation','embedding']),('type+all',list(addons))]:
  scs[k]=record(k,t,v,sp.hstack([tr]+[addons[j][0] for j in keys],format='csr'),sp.hstack([va]+[addons[j][1] for j in keys],format='csr'))
 R['folds'].append(dict(fold=f,n_train=len(t),n_valid=len(v),train_class=np.bincount(y[t],minlength=C),valid_class=np.bincount(y[v],minlength=C),overlap=0,raw_mi=[dict(gene=g[j],raw=m[j],adjusted=adj[j]) for j in np.argsort(-m)[:15]],adjusted_mi=[dict(gene=g[j],raw=m[j],adjusted=adj[j]) for j in np.argsort(-adj)[:15]],scores=scs));print('fold',f,'done',flush=True);save(R)
for k,p in preds.items():
 assert (p>=0).all();R['models'][k]=dict(**score(y,p),class_f1=dict(zip(labels,f1_score(y,p,labels=np.arange(C),average=None,zero_division=0))),confusion=confusion_matrix(y,p,labels=np.arange(C)))
R['status']='completed';R['config']={'solver':'liblinear dual OVR','C':1,'class_weight':'balanced','max_iter':5000,'tol':1e-4,'block_normalization':'L2 per row x3; architecture StandardScaler fit train only','support':3,'sklearn':sklearn.__version__};save(R);print('DONE',flush=True)
