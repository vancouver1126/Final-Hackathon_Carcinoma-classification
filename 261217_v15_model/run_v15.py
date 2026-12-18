"""V15 only: unchanged V12 blocks + fold-supported Gene x Type. Train only."""
import argparse,hashlib,json,platform,time,warnings
from pathlib import Path
import numpy as np,pandas as pd,scipy,sklearn
from scipy import sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score,precision_recall_fscore_support,log_loss
from threadpoolctl import threadpool_limits
from v12_features import parse_records,build_features,select_pairs,make_matrix
from extra_features import blocks

def assemble_matrix(features,gene_type,train_rows):
 pairs=select_pairs(features,train_rows)
 types=np.flatnonzero(np.asarray(gene_type[train_rows].sum(0)).ravel()>=3)
 x=sp.hstack([make_matrix(features,pairs),gene_type[:,types]],format='csr')
 return x,pairs,types

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('outputs/v15_binary_seed42'))
 p.add_argument('--split',choices=['binary','raw'],default='binary');p.add_argument('--seed',type=int,default=42)
 p.add_argument('--folds',type=int,nargs='+',choices=range(1,6),default=list(range(1,6)))
 p.add_argument('--audit-only',action='store_true',help='Check parsing, groups and fold feature dimensions; no classifier fit')
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 df=pd.read_csv(a.train,dtype=str,keep_default_na=False)
 if not {'ID','SUBCLASS'}<=set(df):p.error('A labelled Train CSV with ID and SUBCLASS is required; Test is unsupported')
 if not df.ID.is_unique or df.ID.str.startswith('TEST_').any():p.error('Duplicate IDs or Test IDs are unsupported')
 genes=[g for g in df if g not in ['ID','SUBCLASS']];y=df.SUBCLASS.to_numpy();ids=df.ID.to_numpy(dtype=str);lab=np.unique(y)
 records,raw_groups=parse_records(df,genes);del df
 groups=raw_groups if a.split=='raw' else np.array([','.join(str(j) for j,ts in r if ts) for r in records],object)
 f=build_features(records,genes);t=blocks(records,genes)['gene_type'];del records,raw_groups
 params=dict(C=.1,max_iter=400,class_weight='balanced',solver='lbfgs')
 config=dict(model='V15_gene_type',train_sha256=hashlib.sha256(a.train.read_bytes()).hexdigest(),split=a.split,seed=a.seed,params=params,pair_min_carriers=10,type_min_carriers=3,classes=lab.tolist(),genes=len(genes),rows=len(y),test_used=False,versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),source_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['run_v15.py','v12_features.py','extra_features.py','experiment.py']})
 fingerprint=json.dumps(config,sort_keys=True);audit=[];parts=[];fold_scores=[]
 for i,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=a.seed).split(np.zeros(len(y)),y,groups),1):
  if i not in a.folds:continue
  assert not set(groups[tr])&set(groups[va]);x,pk,tk=assemble_matrix(f,t,tr)
  audit.append(dict(fold=i,train_rows=len(tr),validation_rows=len(va),features=x.shape[1],pairs=len(pk),types=len(tk)))
  if a.audit_only:continue
  dest=a.out/f'fold{i}.npz'
  if dest.exists():
   z=np.load(dest);assert str(z['fingerprint'])==fingerprint and np.array_equal(z['row'],va) and np.array_equal(z['classes'],lab), 'Checkpoint differs; use another output directory'
   prob=z['prob'];warn=str(z['warnings']);elapsed=float(z['seconds']);print('REUSE',i,flush=True)
  else:
   start=time.monotonic()
   with threadpool_limits(1),warnings.catch_warnings(record=True) as w:
    warnings.simplefilter('always');m=LogisticRegression(**params).fit(x[tr],y[tr]);assert np.array_equal(m.classes_,lab);prob=m.predict_proba(x[va])
   elapsed=time.monotonic()-start;warn='; '.join(str(z.message) for z in w)
   tmp=dest.with_suffix('.tmp.npz');np.savez_compressed(tmp,row=va,ids=ids[va],true=y[va].astype(str),classes=lab.astype(str),prob=prob,pair_columns=pk,type_columns=tk,features=x.shape[1],seconds=elapsed,warnings=warn,fingerprint=fingerprint);tmp.replace(dest)
  assert np.isfinite(prob).all() and np.allclose(prob.sum(1),1)
  parts.append((va,i,prob));fold_scores.append(dict(fold=i,f1=float(f1_score(y[va],lab[prob.argmax(1)],labels=lab,average='macro',zero_division=0)),features=x.shape[1],seconds=elapsed,warnings=warn));pd.DataFrame(fold_scores).to_csv(a.out/'fold_metrics.csv',index=False);print(fold_scores[-1],flush=True)
 (a.out/'config.json').write_text(json.dumps(config,indent=2));pd.DataFrame(audit).to_csv(a.out/'feature_audit.csv',index=False)
 if a.audit_only:print('AUDIT ONLY; no classifier fits',audit,flush=True);return
 idx=np.concatenate([z[0] for z in parts]);order=np.argsort(idx);row=idx[order];prob=np.concatenate([z[2] for z in parts])[order];fold=np.concatenate([np.full(len(z[0]),z[1]) for z in parts])[order];pred=lab[prob.argmax(1)]
 assert len(np.unique(row))==len(row)
 pd.DataFrame(dict(ID=ids[row],true=y[row],fold=fold,pred=pred)).to_csv(a.out/'oof.csv',index=False)
 pd.DataFrame(dict(ID=ids[row],**{c:prob[:,j] for j,c in enumerate(lab)})).to_csv(a.out/'oof_probabilities.csv',index=False)
 pr,re,ff,su=precision_recall_fscore_support(y[row],pred,labels=lab,zero_division=0);pd.DataFrame(dict(SUBCLASS=lab,precision=pr,recall=re,f1=ff,support=su)).to_csv(a.out/'class_metrics.csv',index=False)
 result=dict(is_full_oof=len(row)==len(y),rows=len(row),folds=sorted(set(fold.tolist())),macro_f1=float(f1_score(y[row],pred,labels=lab,average='macro',zero_division=0)),log_loss=float(log_loss(y[row],prob,labels=lab)))
 (a.out/'metrics.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()
