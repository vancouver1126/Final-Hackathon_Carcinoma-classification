"""추가 후보: 팀원 보고서에서 제안된 유전자×변이 유형, 유전자×위치.
V12 기준 피처는 유지. 어휘는 각 훈련 fold 안에서만 선택.
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse as sp
from . import experiment as exp
from .v12_features import parse_records, build_features, AA, MISSENSE_PATTERN, parse_token, select_pairs, make_matrix
TYPE=['miss','syn','trunc','other']
TRUNC=re.compile(rf'(?:[{AA}]+|-)\d+fs(?:\*\d+)?|[{AA}]\d+\*')
def blocks(records, genes):
    # 전체 후보 키를 해싱하지 않고 정확한 튜플로 표현.
    rr=[];cc=[]; pr=[];pc=[]; key_index={}
    for i,rec in enumerate(records):
        keys=set(); pos=set()
        for j,tokens in rec:
            for t in tokens:
                k,_=parse_token(t)
                if k not in ('miss','syn'):
                    k='trunc' if TRUNC.fullmatch(t) else 'other'
                keys.add(j*4+TYPE.index(k))
                if k=='miss':
                    m=MISSENSE_PATTERN.fullmatch(t)
                    key=(j,int(m[2]))
                    pos.add(key_index.setdefault(key,len(key_index)))
        rr.extend([i]*len(keys));cc.extend(sorted(keys))
        pr.extend([i]*len(pos));pc.extend(sorted(pos))
    n=len(records)
    return {
        'gene_type':sp.csr_matrix((np.ones(len(rr),np.float32),(rr,cc)),shape=(n,len(genes)*4)),
        'gene_position':sp.csr_matrix((np.ones(len(pr),np.float32),(pr,pc)),shape=(n,len(key_index)))
    }
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    df=pd.read_csv(a.train,dtype=str,keep_default_na=False)
    genes=[x for x in df if x not in ('ID','SUBCLASS')]
    y=df.SUBCLASS.to_numpy();ids=df.ID.to_numpy();labels=np.unique(y)
    records,groups=parse_records(df,genes);del df
    features=build_features(records,genes);burden=np.asarray(features['base'][:,:len(genes)].sum(1)).ravel()
    feats=blocks(records,genes)
    # evaluate()의 pair 선택과 함께 별도 추가 피처도 fold 내부 선택하도록 래핑한다.
    original=exp.select_pairs
    current={}
    def pick(f,tr):
        for name,mat in feats.items():
            minimum=3 if name=='gene_type' else 5
            current[name]=np.flatnonzero(np.asarray(mat[tr].sum(0)).ravel()>=minimum)
        return original(f,tr)
    def matrix(name,f,keep,counts):
        X=make_matrix(f,keep)
        return X if name=='v12' else sp.hstack([X,feats[name][:,current[name]]],format='csr')
    exp.select_pairs=pick;exp.new_matrix=matrix
    names=['gene_type','gene_position']
    res=exp.evaluate(names,groups,0,features,None,y,ids,labels,burden,a.out/'raw_seed0')
    baseline=.4754772479049209
    best=max(names,key=lambda k:res[k]['oof'])
    binary_groups=np.array([','.join(map(str,[j for j,t in r if len(t)])) for r in records],object)
    res2=exp.evaluate(['v12',best],binary_groups,42,features,None,y,ids,labels,burden,a.out/'binary_seed42')
    summary=dict(selected_for_robustness=best,raw_delta=res[best]['oof']-baseline,
        binary_delta=res2[best]['oof']-res2['v12']['oof'],criterion='raw delta >= 0.003 and binary delta > 0',
        exploratory_pass=bool(res[best]['oof']-baseline>=.003 and res2[best]['oof']>res2['v12']['oof']))
    (a.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('DONE',summary,flush=True)
if __name__=='__main__': main()
