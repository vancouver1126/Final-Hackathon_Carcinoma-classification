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
save(R);print('DESCRIPTIVE DONE',flush=True)
# Fold-only audit; graph and pair selection on training only. No full-data learned inputs.
from sklearn.metrics import f1_score,accuracy_score
R['coverage']=[];R['folds']=[];R['network']=[];mi_sets=[];edge_sets=[];cov=defaultdict(lambda:np.zeros(5,int));neighbors=[];preds=defaultdict(lambda:np.full(n,-1,int));learning=defaultdict(list)
def learn(A,V,Y):
 m=LogisticRegression(C=1,class_weight='balanced',solver='lbfgs',max_iter=100,random_state=42);m.fit(A,Y);return m.predict(V)
for f,(t,v) in enumerate(folds):
 bt,bv=B[t],B[v];m=mi(bt,y[t]);sel=np.argsort(-m)[:60];mi_sets.append(set(np.argsort(-m)[:50]));Y=np.eye(C)[y[t]];adj=np.zeros(len(g))
 for lo,hi in zip([0,6,16,41,101],[6,16,41,101,np.inf]):
  a1=(bur[t]-1>=lo)&(bur[t]-1<hi);a0=(bur[t]>=lo)&(bur[t]<hi);u=np.asarray(bt[a1].T@Y[a1]);z=Y[a0].sum(0)-np.asarray(bt[a0].T@Y[a0]);total=u+z;ns=total.sum(1)
  for w in (u,z):
   ex=np.divide(w.sum(1)[:,None]*total,ns[:,None],out=np.zeros_like(total),where=ns[:,None]>0);rr=np.divide(w,ex,out=np.ones_like(w),where=(w>0)&(ex>0));adj+=xlogy(w,rr).sum(1)/len(t)
 for k in rows:
  counts=Counter(x for i in t for x in rows[k][i])
  for i in v:
   s=rows[k][i];z=len(s)
   for h in (1,2,3,5,10):
    a=sum(h<=counts[x]<len(t) for x in s);cov[k,h,int(y[i])]+=np.array([1,z,a,a==0,z>0 and a==0])
 # query vs reference only; deterministic top-5 ties by reference order
 inter=(bv@bt.T).toarray();union=bur[v,None]+bur[t][None,:]-inter;sim=np.divide(inter,union,out=np.zeros_like(inter),where=union>0);maxs=sim.max(1);idx=np.argsort(-sim,axis=1,kind='stable')[:,:5];pur=(y[t][idx]==y[v,None]).mean(1);kn=np.array([np.bincount(y[t][r],minlength=C).argmax() for r in idx]);kn[maxs==0]=np.bincount(y[t],minlength=C).argmax();preds['knn'][v]=kn;neighbors.extend(zip(maxs.tolist(),pur.tolist(),(bur[v]>0).tolist()));del inter,union,sim
 T=bt[:,sel].toarray();V=bv[:,sel].toarray();bins=np.digitize(bur[t]-T.sum(1),[5,15,40,100]);res=T.copy()
 for b in np.unique(bins):res[bins==b]-=T[bins==b].mean(0)
 norm=np.linalg.norm(res,axis=0);cor=res.T@res/np.maximum(norm[:,None]*norm[None,:],1e-12);co=T.T@T;G=nx.Graph();G.add_nodes_from(range(len(sel)));edges=sorted([(i,j,float(cor[i,j])) for i,j in zip(*np.triu_indices(len(sel),1)) if co[i,j]>=5 and cor[i,j]>=.12],key=lambda z:-z[2])[:150];G.add_weighted_edges_from(edges);mods=list(nx.community.greedy_modularity_communities(G,weight='weight')) if edges else [{i} for i in G];mods=sorted(mods,key=lambda s:(-len(s),min(s)));M=np.zeros((len(sel),len(mods)))
 for k,s in enumerate(mods):M[list(s),k]=1/len(s)
 W=nx.to_numpy_array(G,weight='weight');Q=W+np.eye(len(sel));Q/=Q.sum(1,keepdims=True);vals,U=np.linalg.eigh(W);E=U[:,np.argsort(-vals)[:12]];pl=[(i,j) for i,j in zip(*np.triu_indices(len(sel),1)) if co[i,j]>=5];I=np.column_stack([T[:,i]*T[:,j] for i,j in pl]);im=mi(I,y[t]);pk=np.argsort(-im)[:50];it=I[:,pk];iv=np.column_stack([V[:,pl[k][0]]*V[:,pl[k][1]] for k in pk]);edge_sets.append({tuple(sorted((g[sel[i]],g[sel[j]]))) for i,j,w in edges});R['network'].append(dict(fold=f,nodes=len(sel),edges=len(edges),modules=len(mods),sizes=[len(s) for s in mods],hubs=[dict(gene=g[sel[i]],degree=d) for i,d in sorted(G.degree(),key=lambda z:-z[1])[:8]],top_edges=[dict(a=g[sel[i]],b=g[sel[j]],cor=w,support=co[i,j]) for i,j,w in edges[:8]],top_interactions=[dict(a=g[sel[pl[k][0]]],b=g[sel[pl[k][1]]],mi=im[k]) for k in pk[:8]]))
 # Low-dimensional comparison, same 60 gene main effects plus added blocks. No full high-dimensional fit here.
 # Main effects and module/propagation/embedding are linear transforms, not independent molecular evidence.
 blocks={'main':(T,V),'interaction':(np.column_stack([T,it]),np.column_stack([V,iv])),'module':(np.column_stack([T,T@M]),np.column_stack([V,V@M])),'propagation':(np.column_stack([T,.5*T+.5*T@Q]),np.column_stack([V,.5*V+.5*V@Q])),'embedding':(np.column_stack([T,T@E]),np.column_stack([V,V@E]))}
 for name,(a,b) in blocks.items():preds[name][v]=learn(a,b,y[t])
 R['folds'].append(dict(fold=f,n_train=len(t),n_valid=len(v),train_class=np.bincount(y[t],minlength=C),valid_class=np.bincount(y[v],minlength=C),overlap=0,raw_mi=[dict(gene=g[j],raw=m[j],adjusted=adj[j]) for j in np.argsort(-m)[:15]],adjusted_mi=[dict(gene=g[j],raw=m[j],adjusted=adj[j]) for j in np.argsort(-adj)[:15]]));print('fold',f,'done',flush=True);save(R)
R['coverage']=[dict(feature=k,support=h,c=labels[c],n=z[0],keys=z[1],retained=z[2],zero_rows=z[3],lost_rows=z[4]) for (k,h,c),z in cov.items()];R['stability']=dict(mi_top50=np.mean([len(a&b)/len(a|b) for i,a in enumerate(mi_sets) for b in mi_sets[i+1:]]),edge_jaccard=np.mean([len(a&b)/max(1,len(a|b)) for i,a in enumerate(edge_sets) for b in edge_sets[i+1:]]));q=np.array(neighbors);R['neighbor']=dict(ge08=int(((q[:,0]>=.8)&(q[:,2]>0)).sum()),zero=int((q[:,0]==0).sum()),median_nonempty=np.median(q[q[:,2]>0,0]),purity=np.mean(q[q[:,0]>0,1]));R['models']={k:dict(f1=f1_score(y,p,labels=np.arange(C),average='macro',zero_division=0),accuracy=accuracy_score(y,p),class_f1=dict(zip(labels,f1_score(y,p,labels=np.arange(C),average=None,zero_division=0))),confusion=confusion_matrix(y,p,labels=np.arange(C))) for k,p in preds.items()};R['status']='fold audit + 60-gene model complete';save(R);print('COMPLETE',flush=True)
