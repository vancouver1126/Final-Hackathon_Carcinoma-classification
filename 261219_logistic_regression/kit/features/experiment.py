"""V12 기반 AASP 표현 비교. Train only. 원본 V14 재현이 아님."""
import argparse, hashlib, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning
from .v12_features import parse_records, build_features, make_matrix, select_pairs, parse_token, HOTSPOTS

CASES = ['v12','log_count','l2_block','low_miss_gate']
DESCRIPTION = {
    'v12': '10*k/(n+10), 기존 V12',
    'log_count': 'log1p(k), 전체/비핫스팟 AASP 2블록 대체',
    'l2_block': '2*k/||k||2, 각 AASP 블록 독립 L2 정규화',
    'low_miss_gate': '각 AASP 블록에서 missense 5개 미만이면 0, 그 외 기존 수축 유지',
}

def count_blocks(records, genes):
    a=np.zeros((len(records),380),np.float32)
    b=np.zeros_like(a)
    for i,rec in enumerate(records):
        for j,tokens in rec:
            for t in tokens:
                typ,k=parse_token(t)
                if typ=='miss':
                    a[i,k]+=1
                    if (genes[j],t) not in HOTSPOTS:
                        b[i,k]+=1
    return a,b

def variant_blocks(case, counts):
    if case=='log_count':
        return [np.log1p(c) for c in counts]
    if case=='l2_block':
        return [2*c/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1) for c in counts]
    if case=='low_miss_gate':
        return [10*c/(c.sum(1,keepdims=True)+10)*(c.sum(1,keepdims=True)>=5) for c in counts]
    raise ValueError(case)

def new_matrix(case, features, keep, counts):
    if case=='v12':
        return make_matrix(features, keep)
    aa=variant_blocks(case,counts)
    return sp.hstack([features['base'],*[sp.csr_matrix(x) for x in aa],
        sp.csr_matrix(features['entropy']),features['pair'][:,keep],
        sp.csr_matrix(features['combos'])],format='csr')

def evaluate(names, groups, seed, features, counts, y, ids, labels, burden, out):
    pred={name:np.empty(len(y),object) for name in names}
    proba={name:np.zeros((len(y),len(labels))) for name in names}
    folds={name:[] for name in names}
    fold_ids=np.zeros(len(y),int)
    for f,(tr,va) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,groups),1):
        assert not set(groups[tr]) & set(groups[va])
        fold_ids[va]=f
        keep=select_pairs(features,tr)
        for name in names:
            X=new_matrix(name,features,keep,counts)
            model=LogisticRegression(C=.1,max_iter=400,class_weight='balanced',solver='lbfgs')
            with threadpool_limits(1),warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always',ConvergenceWarning)
                model.fit(X[tr],y[tr])
                pred[name][va]=model.predict(X[va])
                proba[name][va]=model.predict_proba(X[va])
                assert np.array_equal(model.classes_,labels)
            score=float(f1_score(y[va],pred[name][va],labels=labels,average='macro',zero_division=0))
            folds[name].append(dict(fold=f,f1=score,features=X.shape[1],iterations=int(model.n_iter_.max()),
                convergence_warning=any(isinstance(z.message,ConvergenceWarning) for z in w)))
            print(f'{out.name} fold={f} {name}: {score:.6f}',flush=True)
    res={}
    metrics=[]
    for name in names:
        pp,rr,ff,ss=precision_recall_fscore_support(y,pred[name],labels=labels,zero_division=0)
        per=dict(zip(labels,map(float,ff)))
        for lab,p,r,f,s in zip(labels,pp,rr,ff,ss):
            metrics.append(dict(case=name,SUBCLASS=lab,precision=p,recall=r,f1=f,support=s))
        bins={}
        for lo,hi in [(0,0),(1,5),(6,14),(15,40),(41,100000)]:
            mask=(burden>=lo)&(burden<=hi)
            bins[f'{lo}-{hi}']=dict(n=int(mask.sum()),accuracy=float(np.mean(pred[name][mask]==y[mask])))
        res[name]=dict(oof=float(f1_score(y,pred[name],labels=labels,average='macro',zero_division=0)),
            folds=folds[name],fold_mean=float(np.mean([v['f1'] for v in folds[name]])),
            fold_sd=float(np.std([v['f1'] for v in folds[name]])),log_loss=float(log_loss(y,proba[name],labels=labels)),
            sarc_f1=per['SARC'],ov_f1=per['OV'],per_class=per,burden_accuracy=bins)
        print(out.name,name,res[name]['oof'],res[name]['sarc_f1'],res[name]['ov_f1'],flush=True)
    out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(dict(ID=ids,true=y,fold=fold_ids,burden=burden,**pred)).to_csv(out/'oof.csv',index=False)
    pd.DataFrame(metrics).to_csv(out/'class_metrics.csv',index=False)
    np.savez_compressed(out/'probabilities.npz',ID=ids.astype(str),labels=labels.astype(str),**proba)
    (out/'metrics.json').write_text(json.dumps(res,indent=2,ensure_ascii=False))
    return res

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    df=pd.read_csv(a.train,dtype=str,keep_default_na=False)
    genes=[x for x in df if x not in ('ID','SUBCLASS')]
    y=df.SUBCLASS.to_numpy();ids=df.ID.to_numpy();labels=np.unique(y)
    records,groups=parse_records(df,genes)
    del df
    features=build_features(records,genes)
    counts=count_blocks(records,genes)
    for c,key in zip(counts,['all_aasp','nonhot_aasp']):
        # 기준 모델과 동일한 파싱 결과인지 확인.
        np.testing.assert_allclose(5*c/(c.sum(1,keepdims=True)+10),features[key])
    burden=np.asarray(features['base'][:,:len(genes)].sum(1)).ravel()
    print('samples',len(y),'genes',len(genes),'labels',len(labels),'missense tokens',int(counts[0].sum()),
        'low missense (0-4)',int((counts[0].sum(1)<5).sum()),flush=True)
    res=evaluate(CASES,groups,0,features,counts,y,ids,labels,burden,a.out/'raw_seed0')
    baseline=res['v12']['oof']
    assert abs(baseline-0.4754772479049209)<1e-9,baseline
    best=max(CASES[1:],key=lambda k:res[k]['oof'])
    # 사전 지정: +0.003 미만이면 후보 채택하지 않고 기준과 최상위 후보의 강건성만 기록.
    # Binary group seed42: 다른 그룹 정의의 민감도 확인. 독립 외부 테스트는 아님.
    binary_groups=np.array([','.join(map(str,[j for j,t in r if len(t)])) for r in records],object)
    print('best candidate',best,'delta',res[best]['oof']-baseline,flush=True)
    res2=evaluate(['v12',best],binary_groups,42,features,counts,y,ids,labels,burden,a.out/'binary_seed42')
    summary=dict(description=DESCRIPTION,train_sha256=hashlib.sha256(a.train.read_bytes()).hexdigest(),
        baseline_reproduced=baseline,selected_for_robustness=best,raw_delta=res[best]['oof']-baseline,
        binary_delta=res2[best]['oof']-res2['v12']['oof'],
        criterion='raw delta >= 0.003 and binary delta > 0; not independent external validation',
        exploratory_pass=bool(res[best]['oof']-baseline>=.003 and res2[best]['oof']>res2['v12']['oof']))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print('DONE',summary,flush=True)
if __name__=='__main__': main()
