"""Run: python Team5_train_eda.py data/raw/train.csv --out eda_work
Dependencies: pandas numpy scipy scikit-learn statsmodels matplotlib. Train only.
"""
import argparse, hashlib, json, re, sys, warnings
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import numpy as np, pandas as pd
from scipy import sparse
from scipy.stats import fisher_exact, spearmanr
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.contingency_tables import StratifiedTable
import sklearn, scipy, statsmodels
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
AA='ACDEFGHIKLMNPQRSTVWY'
SUB=re.compile(rf'([{AA}])(\d+)([{AA}])')
STOP=re.compile(rf'([{AA}])(\d+)(?:\*|X|Ter)')
FS=re.compile(rf'(?:[{AA}]+)?-?\d+(?:[{AA}])?fs(?:\*?\d+)?')
INDEL=re.compile(rf'[{AA}]\d+(?:_[{AA}]\d+)?(?:delins|del|ins|dup)[{AA}]*')
def classify(t):
 m=SUB.fullmatch(t)
 if m:return 'Synonymous' if m[1]==m[3] else 'Missense'
 if STOP.fullmatch(t):return 'Nonsense-like'
 if FS.fullmatch(t):return 'Frameshift-like'
 if INDEL.fullmatch(t):return 'Indel-like'
 return 'Other'
def tokens(s):return sorted(set(s.split())) if s and s!='WT' else []
def selftest():
 cases={'R132H':'Missense','R132R':'Synonymous','R213*':'Nonsense-like','L306Yfs':'Frameshift-like','-287fs':'Frameshift-like','WQ288fs':'Frameshift-like','F508del':'Indel-like','721_722LA>FS':'Other','586_587LA>FS':'Other','251_252LT>FS':'Other'}
 for t,v in cases.items():assert classify(t)==v,(t,classify(t),v)
 assert tokens('R132H R132H')==['R132H'] and tokens('WT')==[] and tokens('')==[]
 return len(cases)+3
def num(x):return float(x) if np.isfinite(x) else None
def main():
 ap=argparse.ArgumentParser();ap.add_argument('train',type=Path);ap.add_argument('--out',type=Path,default=Path('eda_work'));args=ap.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
 assert 'test' not in args.train.name.lower()
 df=pd.read_csv(args.train,dtype=str,keep_default_na=False);assert {'ID','SUBCLASS'}<=set(df.columns)
 genes=np.array([c for c in df if c not in ['ID','SUBCLASS']]);y=df.SUBCLASS.to_numpy();labels,yi=np.unique(y,return_inverse=True);n=len(y);nc=len(labels);N=np.bincount(yi);x=df[genes].to_numpy();missing=(x=='');B=(x!='WT')&~missing;burden=B.sum(1);print('Loaded',x.shape,flush=True)
 with open(args.train,'rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 stats={'sha256':sha,'file':args.train.name,'n':n,'g':len(genes),'classes':nc,'missing':int(missing.sum()),'duplicate_id':int(df.ID.duplicated().sum()),'wt':int((x=='WT').sum()),'mutated':int(B.sum()),'constant_wt':int((~B.any(0)&~missing.any(0)).sum()),'all_wt':int(((burden==0)&~missing.any(1)).sum()),'quantiles':np.quantile(burden,[0,.25,.5,.75,.95,.99,1]).tolist(),'mean':float(burden.mean()),'unit_tests':selftest(),'versions':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'statsmodels':statsmodels.__version__}}
 C=np.stack([B[yi==i].sum(0) for i in range(nc)]);rates=C/N[:,None];total=C.sum(0);rest=(total-C)/(n-N[:,None]);delta=rates-rest
 raw=[];canon=[];binary=[];tc=Counter();bytype=[Counter() for _ in labels];others=Counter();variant=defaultdict(Counter);position=defaultdict(Counter);rawtokens=0;multi=0
 for r in range(n):
  ix=np.flatnonzero(B[r]|missing[r]);raw.append(tuple((int(j),x[r,j]) for j in ix));canon.append(tuple((int(j),tuple(tokens(x[r,j]))) for j in ix));binary.append(tuple(np.flatnonzero(B[r])))
  for j in np.flatnonzero(B[r]):
   s=x[r,j];ts=tokens(s);rawtokens+=len(s.split());multi+=len(ts)>1;pos=set()
   for t in ts:
    k=classify(t);tc[k]+=1;bytype[yi[r]][k]+=1
    if k=='Other':others[t]+=1
    if k=='Missense':m=SUB.fullmatch(t);variant[(int(j),t)][int(yi[r])]+=1;pos.add(int(m[2]))
   for p in pos:position[(int(j),p)][int(yi[r])]+=1
 def groupinfo(keys):
  mapping={};ids=np.array([mapping.setdefault(k,len(mapping)) for k in keys]);counts=np.zeros((len(mapping),nc),int);np.add.at(counts,(ids,yi),1);sizes=counts.sum(1);conflict=(counts>0).sum(1)>1
  return ids,counts,{'unique':len(mapping),'duplicate_groups':int((sizes>1).sum()),'duplicate_rows':int(sizes[sizes>1].sum()),'extra_rows':int(n-len(mapping)),'conflict_groups':int(conflict.sum()),'conflict_rows':int(sizes[conflict].sum()),'max_correct':int(counts.max(1).sum()),'conflict_by_class':counts[conflict].sum(0).tolist()}
 gr,cr,rs=groupinfo(raw);gc,cc,cs=groupinfo(canon);gb,cb,bs=groupinfo(binary);conflict_patterns=Counter(' + '.join(labels[c>0]) for c in cr[(cr>0).sum(1)>1]);print('Parser and groups done',flush=True)
 folds=[];foldmap={}
 for name,split in [('Stratified',StratifiedKFold(5,shuffle=True,random_state=42).split(B,y)),('Group(raw)',StratifiedGroupKFold(5,shuffle=True,random_state=42).split(B,y,gr)),('Group(binary)',StratifiedGroupKFold(5,shuffle=True,random_state=42).split(B,y,gb))]:
  arr=np.empty(n,int)
  for f,(tr,va) in enumerate(split,1):
   arr[va]=f;folds.append({'method':name,'fold':f,'train':len(tr),'val':len(va),'raw_overlap':int(np.isin(gr[va],gr[tr]).sum()),'binary_overlap':int(np.isin(gb[va],gb[tr]).sum()),'min_class':int(np.bincount(yi[va],minlength=nc).min()),'counts':np.bincount(yi[va],minlength=nc).tolist()})
  foldmap[name]=arr
 pd.DataFrame({'group_binary':gb,'fold_group_binary':foldmap['Group(binary)'],'fold_group_raw':foldmap['Group(raw)'],'fold_stratified':foldmap['Stratified']}).to_csv(out/'fold_assignments_local.csv',index=False)
 tops=[];pairwise=[]
 for i,c in enumerate(labels):
  idx=np.argsort(-delta[i],kind='stable')[:10];tops.append([{'gene':genes[j],'n':int(C[i,j]),'rate':float(rates[i,j]),'rest':float(rest[i,j]),'delta':float(delta[i,j])} for j in idx])
 for i,k in combinations(range(nc),2):
  diff=rates[i]-rates[k];ix=np.argsort(-np.abs(diff),kind='stable')[:5];pairwise.append({'a':labels[i],'b':labels[k],'top':[{'gene':genes[j],'a':float(rates[i,j]),'b':float(rates[k,j])} for j in ix]})
 rows=[]
 def contingency(M,a,b):
  va=M[:,a];vb=M[:,b];both=int((va&vb).sum());A=int(va.sum());D=int(vb.sum());return np.array([[both,A-both],[D-both,len(M)-A-D+both]],int)
 def pair_stats(M,a,b):
  tab=contingency(M,a,b);orr,p=fisher_exact(tab);return tab,num(orr),float(p),float(tab.sum(0)[0]*tab.sum(1)[0]/len(M))
 for i,c in enumerate(labels):
  sel=np.argsort(-C[i],kind='stable')[:20];sel=sel[C[i,sel]>=5];M=B[yi==i];b=burden[yi==i];g=gb[yi==i];keep=b<=np.quantile(b,.9);_,first=np.unique(g,return_index=True)
  for a,j in combinations(sel,2):
   tab,orr,p,exp=pair_stats(M,a,j);_,o2,p2,_=pair_stats(M[keep],a,j);_,od,pd_,_=pair_stats(M[first],a,j)
   z=b-M[:,a].astype(int)-M[:,j].astype(int);edges=np.unique(np.quantile(z,[.2,.4,.6,.8]));strata=np.searchsorted(edges,z,side='left');tables=[]
   for v in np.unique(strata):
    tt=contingency(M[strata==v],a,j)
    if (tt.sum(0)>0).all() and (tt.sum(1)>0).all():tables.append(tt)
   oc=None;pc=1.;valid=False
   if tables:
    with warnings.catch_warnings():
     warnings.simplefilter('ignore');st=StratifiedTable(tables);oc=num(st.oddsratio_pooled);pp=st.test_null_odds().pvalue;valid=bool(np.isfinite(pp));pc=float(pp) if valid else 1.
   t=tab.astype(float);t+=.5 if (t==0).any() else 0;logor=np.log(t[0,0]*t[1,1]/(t[0,1]*t[1,0]));se=np.sqrt((1/t).sum());ci=np.exp([logor-1.96*se,logor+1.96*se]).tolist()
   rows.append({'c':c,'a':genes[a],'b':genes[j],'n':len(M),'obs':int(tab[0,0]),'exp':exp,'table':tab.tolist(),'or':orr,'or_inf':orr is None and tab[0,0]*tab[1,1]>0,'p':p,'ci':ci,'or_trim':o2,'p_trim':p2,'or_dedup':od,'p_dedup':pd_,'or_cmh':oc,'p_cmh':pc,'cmh_valid':valid,'strata':len(tables)})
 for pk,qk in [('p','q'),('p_trim','q_trim'),('p_dedup','q_dedup'),('p_cmh','q_cmh')]:
  for r,q in zip(rows,multipletests([r[pk] for r in rows],method='fdr_bh')[1]):r[qk]=float(q)
 print('Pair tests',len(rows),flush=True)
 X=sparse.csr_matrix(B,dtype=np.float32);coords={};dim=[]
 for name,model,mat in [('PCA',PCA(n_components=20,svd_solver='randomized',random_state=42),B.astype(np.float32)),('SVD',TruncatedSVD(n_components=20,random_state=42),X),('L2-SVD',TruncatedSVD(n_components=20,random_state=42),normalize(X,norm='l2'))]:
  Z=model.fit_transform(mat);coords[name]=Z[:,:2];ev=np.cumsum(model.explained_variance_ratio_);dim.append({'name':name,'ev':[float(ev[k-1]) for k in [1,2,10,20]],'rho':float(spearmanr(Z[:,0],burden).statistic),'silhouette':float(silhouette_score(Z[:,:2],y,sample_size=min(n,3000),random_state=42)),'load1':genes[np.argsort(-np.abs(model.components_[0]))[:8]].tolist(),'load2':genes[np.argsort(-np.abs(model.components_[1]))[:8]].tolist()});print(name,flush=True)
 fig,axes=plt.subplots(1,3,figsize=(15,5));colors=plt.get_cmap('turbo')(np.linspace(0,1,nc))
 for ax,(name,Z) in zip(axes,coords.items()):
  for i,c in enumerate(labels):ax.scatter(Z[yi==i,0],Z[yi==i,1],s=4,alpha=.55,color=colors[i],label=c)
  ax.set(title=name,xlabel='Component 1',ylabel='Component 2');ax.grid(alpha=.15)
 handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',ncol=13,fontsize=7);fig.tight_layout(rect=[0,.10,1,1]);fig.savefig(out/'projection.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
 for ax,(name,Z) in zip(axes,coords.items()):
  im=ax.scatter(Z[:,0],Z[:,1],c=np.log1p(burden),s=5,alpha=.7,cmap='viridis');ax.set(title=name,xlabel='Component 1',ylabel='Component 2')
 fig.colorbar(im,ax=axes,label='log(1 + mutated gene count)');fig.savefig(out/'burden_projection.png',dpi=150);plt.close(fig)
 fig,ax=plt.subplots(figsize=(13,4.8),layout='constrained');ax.boxplot([np.log1p(burden[yi==i]) for i in range(nc)],tick_labels=labels,showfliers=True,flierprops={'markersize':2,'alpha':.4});ax.tick_params(axis='x',rotation=60);ax.set_ylabel('log(1 + mutated gene count)');ax.set_title('Mutation burden by SUBCLASS (train only)');fig.savefig(out/'burden.png',dpi=150);plt.close(fig)
 gene_stats=[{'gene':g,'n':int(total[j]),'classes':int((C[:,j]>0).sum()),'rates':rates[:,j].tolist(),'counts':C[:,j].tolist()} for j,g in enumerate(genes)]
 def ranked(d):return [{'gene':genes[j],'v':v,'n':sum(z.values()),'counts':[z.get(i,0) for i in range(nc)]} for (j,v),z in sorted(d.items(),key=lambda q:-sum(q[1].values())) if sum(z.values())>=5]
 def summary(d):
  a=np.array([sum(z.values()) for z in d.values()]);return {'unique':len(a),'thresholds':{str(k):int((a>=k).sum()) for k in [1,2,5,10]},'single':int((a==1).sum())}
 result={'stats':stats,'labels':labels.tolist(),'N':N.tolist(),'median':[float(np.median(burden[yi==i])) for i in range(nc)],'zero':[int((burden[yi==i]==0).sum()) for i in range(nc)],'raw_groups':rs,'canonical_groups':cs,'binary_groups':bs,'conflict_patterns':dict(conflict_patterns),'folds':folds,'types':dict(tc),'bytype':[dict(t) for t in bytype],'other_examples':others.most_common(15),'rawtokens':rawtokens,'multi':multi,'top':tops,'pairs':pairwise,'genes':gene_stats,'variant_summary':summary(variant),'position_summary':summary(position),'variants':ranked(variant),'positions':ranked(position),'interactions':rows,'dim':dim}
 (out/'eda.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,default=lambda x:x.item()));print('DONE',out,flush=True)
if __name__=='__main__':main()
