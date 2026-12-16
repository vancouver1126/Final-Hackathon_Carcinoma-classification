import argparse,json,time,hashlib,platform
from collections import Counter
from pathlib import Path
import numpy as np,pandas as pd,sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction import DictVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
from train_domain_eda import parse
SPECS={'A1_position':3,'A2_ref_position':3,'B1_syn':1,'B2_nonsyn':1,'B3_union':1,'B4_all':1,'C1_type_eligible':3,'C2_type_bin100':3,'C3_type_all':3,'C4_type_bin50':3,'C5_type_bin10':3}
NONSYN={'Missense','Nonsense-like','Frameshift-like','Indel-like'}
def extract(cells):
 d={k:set() for k in SPECS}
 for g,raw in cells:
  for t in set(raw.split())-{'WT'}:
   typ,p,ref,alt=parse(t)
   d['B4_all'].add(g);d['C3_type_all'].add(g+'|'+typ)
   if typ=='Synonymous':d['B1_syn'].add(g);d['B3_union'].add(g)
   if typ in NONSYN:d['B2_nonsyn'].add(g);d['B3_union'].add(g)
   if p is not None and ref:
    d['A1_position'].add(f'{g}|{p}');d['A2_ref_position'].add(f'{g}|{ref}|{p}')
    d['C1_type_eligible'].add(g+'|'+typ)
    for w in (100,50,10):d[f'C'+{100:'2',50:'4',10:'5'}[w]+f'_type_bin{w}'].add(f'{g}|{typ}|{(p-1)//w}')
 return d
def main():
 a=argparse.ArgumentParser();a.add_argument('train',type=Path);a.add_argument('--out',type=Path,default=Path('results.json'));args=a.parse_args();assert 'test' not in args.train.name.lower()
 df=pd.read_csv(args.train,dtype=str,keep_default_na=False);assert {'ID','SUBCLASS'}<=set(df.columns) and not df.SUBCLASS.eq('').any();genes=[g for g in df if g not in ('ID','SUBCLASS')];X=df[genes].to_numpy();y=df.SUBCLASS.to_numpy();labels=sorted(set(y));assert len(labels)==26
 B=(X!='WT')&(X!='');mapping={};groups=np.array([mapping.setdefault(tuple(np.flatnonzero(b)),len(mapping)) for b in B]);folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(B,y,groups));assert all(not np.isin(groups[v],groups[t]).any() for t,v in folds)
 rows={k:[] for k in SPECS}
 for i in range(len(y)):
  d=extract((genes[j],X[i,j]) for j in np.flatnonzero(B[i]));
  for k in rows:rows[k].append({x:1 for x in d[k]})
 assert all(set(rows['B3_union'][i])==set(rows['B1_syn'][i])|set(rows['B2_nonsyn'][i]) for i in range(len(y)))
 del X,B,df
 out={'n':len(y),'genes':len(genes),'labels':labels,'versions':{'python':platform.python_version(),'sklearn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__},'model':'OneVsRestClassifier(LogisticRegression(solver=liblinear,C=1,class_weight=balanced,max_iter=500,random_state=42))','folds':[{'train':len(t),'val':len(v),'overlap':0,'min_validation_class':min(Counter(y[v]).get(c,0) for c in labels)} for t,v in folds],'results':{}}
 with args.train.open('rb') as f:out['train_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
 preds={}
 for k,minimum in SPECS.items():
  pred=np.empty(len(y),dtype=object);seen=np.zeros(len(y),int);details=[]
  for fold,(t,v) in enumerate(folds):
   start=time.monotonic();vec=DictVectorizer(dtype=np.float64,sparse=True);tr=vec.fit_transform([rows[k][i] for i in t]).tocsc();va=vec.transform([rows[k][i] for i in v]).tocsr();support=np.diff(tr.indptr);keep=np.flatnonzero((support>=minimum)&(support<len(t)));tr=tr[:,keep].tocsr();va=va[:,keep].tocsr();total=sum(len(rows[k][i]) for i in v);unseen=sum(sum(key not in vec.vocabulary_ for key in rows[k][i]) for i in v)
   model=OneVsRestClassifier(LogisticRegression(solver='liblinear',C=1,class_weight='balanced',max_iter=500,random_state=42),n_jobs=1);model.fit(tr,y[t]);p=model.predict(va);pred[v]=p;seen[v]+=1
   details.append({'fold':fold,'dimension':len(keep),'active_keys':total,'unseen_keys':unseen,'retained_keys':va.nnz,'zero_rows':int((np.diff(va.indptr)==0).sum()),'macro_f1':f1_score(y[v],p,labels=labels,average='macro',zero_division=0),'accuracy':accuracy_score(y[v],p),'seconds':time.monotonic()-start})
  assert np.all(seen==1);preds[k]=pred;out['results'][k]={'min_support':minimum,'macro_f1':f1_score(y,pred,labels=labels,average='macro',zero_division=0),'accuracy':accuracy_score(y,pred),'class_f1':dict(zip(labels,f1_score(y,pred,labels=labels,average=None,zero_division=0).tolist())),'confusion_matrix':confusion_matrix(y,pred,labels=labels).tolist(),'folds':details,'mean_dimension':float(np.mean([d['dimension'] for d in details])),'unseen_pct':100*sum(d['unseen_keys'] for d in details)/sum(d['active_keys'] for d in details),'retained_pct':100*sum(d['retained_keys'] for d in details)/sum(d['active_keys'] for d in details),'zero_rows':sum(d['zero_rows'] for d in details),'fold_mean_macro_f1':float(np.mean([d['macro_f1'] for d in details])),'fold_sd_macro_f1':float(np.std([d['macro_f1'] for d in details],ddof=1))}
  print(k,round(out['results'][k]['macro_f1'],5),flush=True);args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2))
 out['pair_comparisons']={}
 for a,b in [('A1_position','A2_ref_position'),('B1_syn','B4_all'),('B2_nonsyn','B4_all'),('B2_nonsyn','B3_union'),('C1_type_eligible','C2_type_bin100'),('C1_type_eligible','C4_type_bin50'),('C1_type_eligible','C5_type_bin10')]:
  p,q=preds[a],preds[b];out['pair_comparisons'][a+'__'+b]={'different_predictions':int((p!=q).sum()),'only_first_correct':int(((p==y)&(q!=y)).sum()),'only_second_correct':int(((p!=y)&(q==y)).sum())}
 args.out.write_text(json.dumps(out,ensure_ascii=False,indent=2));print('DONE',flush=True)
if __name__=='__main__':main()
