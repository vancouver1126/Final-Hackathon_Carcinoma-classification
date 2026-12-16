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
from sklearn.preprocessing import StandardScaler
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
def save(R):Path('advanced_results.json').write_text(json.dumps(R,ensure_ascii=False,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))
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
R={'n':n,'genes':len(g),'labels':labels,'domain':{},'conditional':{},'folds':[],'network':[],'models':{},'status':'descriptive only'}
D=R['domain'];D['classes']=[dict(c=c,n=sum(y==i),burden=np.median(bur[y==i]),entropy=np.median(arch[y==i,1]),hhi=np.median(arch[y==i,2]),type_entropy=np.median(arch[y==i,5]),aa_entropy=np.median(arch[y==i,6]),annotation_per_token=ann[y==i].sum(0)/max(1,arch[y==i,0].sum())) for i,c in enumerate(labels)];D['annotation_fields']=['duplicate extra','mean token length','Other','complex','ambiguous fs prefix','nonpositive fs position'];pc=[]
for gene,z in positions.items():
 if sum(z.values())>=20:
  v=np.array(list(z.values()));q=v/v.sum();pc.append(dict(gene=gene,tokens=v.sum(),positions=len(v),top1=q.max(),hhi=sum(q*q),entropy=ent(v)))
D['position_top']=sorted(pc,key=lambda a:-a['top1'])[:20];D['position_gene_count']=len(pc);profile=np.array([np.asarray(B[y==i].mean(0)).ravel() for i in range(C)]);norm=np.linalg.norm(profile,axis=1);cos=profile@profile.T/(norm[:,None]*norm[None,:]);D['class_similarity']=[dict(a=labels[i],b=labels[j],cosine=cos[i,j]) for i,j in sorted(zip(*np.triu_indices(C,1)),key=lambda ij:-cos[ij])[:10]]
sup=np.asarray(B.sum(0)).ravel();eligible=np.flatnonzero(sup>=20);q=profile[:,eligible].T;qn=q/np.linalg.norm(q,axis=1,keepdims=True);cs=qn@qn.T;ii,jj=np.triu_indices(len(eligible),1);D['gene_similarity']=[dict(a=g[eligible[ii[k]]],b=g[eligible[jj[k]]],cosine=cs[ii[k],jj[k]]) for k in np.argsort(cs[ii,jj])[-10:][::-1]];D['specificity']=[dict(gene=g[j],support=sup[j],top_class=labels[np.argmax(profile[:,j])],entropy=ent(profile[:,j])/np.log(C)) for j in sorted(eligible,key=lambda j:ent(profile[:,j]))[:15]];D['redundancy']=dict(observed=sum(sup>0),binary_count_identical=sum(sup>0)-len(multi))
ratio=np.divide(aa,aa.sum(1,keepdims=True),out=np.zeros_like(aa),where=aa.sum(1,keepdims=True)>0);nz=aa.sum(1)>0;km=KMeans(8,n_init=10,random_state=42).fit(ratio[nz]);D['aa_clusters']=[dict(cluster=k,n=sum(km.labels_==k),top_class=labels[np.bincount(y[nz][km.labels_==k],minlength=C).argmax()],median_burden=np.median(bur[nz][km.labels_==k]),top_pairs=[''.join(pairs[j]) for j in np.argsort(-km.cluster_centers_[k])[:3]]) for k in range(8)]
for name,idx in ctx.items():
 idx=np.unique(idx);m=mi(B[idx],y[idx]);R['conditional'][name]=dict(n=len(idx),class_counts=dict(zip(labels,np.bincount(y[idx],minlength=C))),top_mi=[dict(gene=g[j],mi=m[j]) for j in np.argsort(-m)[:8]])
print('PARSED',flush=True)
# Independent, low-dimensional fixed model comparisons with matching folds; no Test.
from sklearn.cluster import AgglomerativeClustering
from sklearn.exceptions import ConvergenceWarning
import warnings
R=json.loads(Path('advanced_results.json').read_text());preds=defaultdict(lambda:np.full(n,-1,int));prob=np.zeros((n,C));lc=defaultdict(list);info=[];warn=0
base_dense=np.column_stack([np.log1p(bur),np.log1p(arch[:,0]),arch[:,1:],np.divide(typ,typ.sum(1,keepdims=True),out=np.zeros_like(typ),where=typ.sum(1,keepdims=True)>0)])
def fit(a,b,Y):
 global warn
 with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter('always',ConvergenceWarning);m=LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=2000,random_state=42);m.fit(a,Y);warn+=sum(issubclass(x.category,ConvergenceWarning) for x in w)
 return m.predict(b),m.predict_proba(b),m.classes_
def f1(Y,p):return f1_score(Y,p,labels=np.arange(C),average='macro',zero_division=0)
for f,(t,v) in enumerate(folds):
 bt,bv=B[t],B[v];sel=np.argsort(-mi(bt,y[t]))[:60];T=bt[:,sel].toarray();V=bv[:,sel].toarray();sc=StandardScaler().fit(base_dense[t]);d=sc.transform(base_dense[t]);dv=sc.transform(base_dense[v]);a=ratio[t];av=ratio[v]
 p,pr,cl=fit(T,V,y[t]);preds['main'][v]=p;prob[np.ix_(v,cl)]=pr
 for name,x,z in [('burden',d[:,:2],dv[:,:2]),('main+architecture',np.column_stack([T,d]),np.column_stack([V,dv])),('main+aa',np.column_stack([T,a]),np.column_stack([V,av])),('main+architecture+aa',np.column_stack([T,d,a]),np.column_stack([V,dv,av]))]:preds[name][v]=fit(x,z,y[t])[0]
 # exact token candidate selection within fold, no external variant list.
 ve=DictVectorizer();et=ve.fit_transform([rows['exact'][i] for i in t]).tocsc();ev=ve.transform([rows['exact'][i] for i in v]).tocsr();su=np.diff(et.indptr);keep=np.flatnonzero(su>=5);et=et[:,keep].tocsr();ev=ev[:,keep];ek=np.argsort(-mi(et,y[t]))[:15];A=et[:,ek].toarray();Av=ev[:,ek].toarray();ct=[];cv=[]
 for k in range(A.shape[1]):
  for j in range(20):
   z=A[:,k]*T[:,j];s=z.sum()
   if 5<=s<min(A[:,k].sum(),T[:,j].sum()):ct.append(z);cv.append(Av[:,k]*V[:,j])
 ca=np.column_stack(ct);cb=np.column_stack(cv);kk=np.argsort(-mi(ca,y[t]))[:30];preds['main+variant'][v]=fit(np.column_stack([T,A]),np.column_stack([V,Av]),y[t])[0];preds['main+variant+interaction'][v]=fit(np.column_stack([T,A,ca[:,kk]]),np.column_stack([V,Av,cb[:,kk]]),y[t])[0]
 # Greedy routing with train-defined grouping of classes.
 cp=np.array([np.asarray(bt[y[t]==c].mean(0)).ravel() for c in range(C)]);hc=AgglomerativeClustering(n_clusters=4,metric='cosine',linkage='average').fit_predict(cp);gp=fit(T,V,hc[y[t]])[0];hp=np.full(len(v),-1,int)
 for k in range(4):
  tt=hc[y[t]]==k;vv=gp==k;classes=np.unique(y[t][tt]);
  if vv.any():hp[vv]=classes[0] if len(classes)==1 else fit(T[tt],V[vv],y[t][tt])[0]
 preds['hierarchy'][v]=hp
 for frac,num in [(.25,4),(.5,2)]:
  _,st=next(StratifiedGroupKFold(num,shuffle=True,random_state=42).split(bt,y[t],groups[t]));sub=t[st];ss=np.argsort(-mi(B[sub],y[sub]))[:60];p=fit(B[sub][:,ss].toarray(),B[v][:,ss].toarray(),y[sub])[0];lc[str(frac)].append(dict(fold=f,n=len(sub),f1=f1(y[v],p)))
 lc['1.0'].append(dict(fold=f,n=len(t),f1=f1(y[v],preds['main'][v])));info.append(dict(fold=f,variant_interaction_candidates=len(ct),hierarchy_groups={str(k):labels[hc==k].tolist() for k in range(4)}));print('extension fold',f,'done',flush=True)
R['extensions']={'models':{k:dict(f1=f1(y,p),accuracy=accuracy_score(y,p),class_f1=dict(zip(labels,f1_score(y,p,labels=np.arange(C),average=None,zero_division=0)))) for k,p in preds.items()},'learning':dict(lc),'folds':info,'convergence_warnings':warn};p=preds['main'];e=ent(prob);s=np.sort(prob,axis=1);margin=s[:,-1]-s[:,-2];R['extensions']['uncertainty']=dict(correct_entropy=np.median(e[p==y]),wrong_entropy=np.median(e[p!=y]),correct_margin=np.median(margin[p==y]),wrong_margin=np.median(margin[p!=y]));R['status']='core and extension completed';save(R);print('EXTENSIONS DONE',flush=True)
