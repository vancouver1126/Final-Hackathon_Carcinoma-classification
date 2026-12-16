"""Train-only domain audit. No external reference data or classifier training."""
import argparse, re, json, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_extraction import DictVectorizer
AA='ACDEFGHIKLMNPQRSTVWY'
SUB=re.compile(rf'([{AA}])(\d+)([{AA}])'); STOP=re.compile(rf'([{AA}])(\d+)(?:\*|Ter)'); FS=re.compile(rf'([{AA}]*)(-?\d+)([{AA}]?)fs((?:\*?\d+|Ter\d+)?)'); INDEL=re.compile(rf'[{AA}]\d+(?:_[{AA}]\d+)?(?:delins|del|ins|dup)[{AA}]*'); COMPLEX=re.compile(rf'(\d+)_(\d+)([{AA}*]+)>([{AA}*]+)')
def parse(t):
 m=SUB.fullmatch(t)
 if m and int(m[2])>0:return ('Synonymous' if m[1]==m[3] else 'Missense',int(m[2]),m[1],m[3])
 m=STOP.fullmatch(t)
 if m and int(m[2])>0:return 'Nonsense-like',int(m[2]),m[1],'*'
 m=FS.fullmatch(t)
 if m:return 'Frameshift-like',int(m[2]) if int(m[2])>0 and len(m[1])==1 else None,m[1] if len(m[1])==1 else None,m[3] or None
 if INDEL.fullmatch(t):return 'Indel-like',None,None,None
 return 'Other',None,None,None

def main():
 p=argparse.ArgumentParser();p.add_argument('train',type=Path);p.add_argument('--out',type=Path,default=Path('domain_summary.json'));a=p.parse_args()
 if 'test' in a.train.name.lower():raise ValueError('Train only')
 df=pd.read_csv(a.train,dtype=str,keep_default_na=False);assert {'ID','SUBCLASS'}<=set(df.columns) and not df.SUBCLASS.eq('').any()
 genes=[g for g in df if g not in ('ID','SUBCLASS')];X=df[genes].to_numpy();y=df.SUBCLASS.to_numpy();B=(X!='WT')&(X!='');n=len(df);labels=sorted(set(y))
 hist=Counter(); syntax_rows=defaultdict(set);fs=Counter();complexes=Counter();refs=defaultdict(Counter);refs_simple=defaultdict(Counter);multi=Counter();multi_rows=defaultdict(set);positions=defaultdict(list);class_types=defaultdict(Counter);features=[];type_counts=Counter();start=Counter();syn_b=[];non_b=[];all_b=[];raw=0
 for i in range(n):
  f={k:set() for k in ['pos','typepos','bin10','typebin10','bin50','typebin50','bin100','typebin100']};sg=set();ng=set();ag=set();types=Counter()
  for j in np.flatnonzero(B[i]):
   g=genes[j];ts=X[i,j].split();unique=set(ts)-{'WT'};raw+=len([t for t in ts if t!='WT']);local=defaultdict(set);local_refs=defaultdict(set)
   for t in unique:
    typ,pos,ref,alt=parse(t);type_counts[typ]+=1;types[typ]+=1;ag.add(g)
    if typ=='Synonymous':sg.add(g)
    if typ in ('Missense','Nonsense-like','Frameshift-like','Indel-like'):ng.add(g)
    fm=FS.fullmatch(t);cm=COMPLEX.fullmatch(t)
    if fm:
     cat='fs_single_ref' if len(fm[1])==1 else ('fs_multi_prefix' if len(fm[1])>1 else 'fs_no_prefix');fs[cat]+=1;fs['positive_pos' if int(fm[2])>0 else 'nonpositive_pos']+=1;fs['alt_present' if fm[3] else 'alt_absent']+=1;fs['stop_suffix_present' if fm[4] else 'stop_suffix_absent']+=1
    elif re.fullmatch(r'\*\d+\*',t):cat='stop_retained_like'
    elif re.fullmatch(rf'\*\d+[{AA}](?:ext.*)?',t):cat='stop_loss_like'
    elif re.fullmatch(rf'[{AA}]\d+X',t):cat='ambiguous_X'
    elif cm:
     cat='complex_range_arrow';s,e,r,b=int(cm[1]),int(cm[2]),cm[3],cm[4];complexes['range_matches_ref_length' if e-s+1==len(r) else 'range_ref_length_mismatch']+=1;complexes['same_string' if r==b else 'equal_length_changed' if len(r)==len(b) else 'different_length']+=1
    elif '>' in t:cat='other_arrow'
    else:cat=typ
    hist[cat]+=1;syntax_rows[cat].add(i)
    if typ in ('Missense','Synonymous') and pos==1 and ref=='M':start['M1_same' if ref==alt else 'M1_changed']+=1
    if pos is not None and ref:
     refs[(g,pos)][ref]+=1;positions[(g,typ)].append(pos);local[pos].add(t);local_refs[pos].add(ref)
     if typ in ('Missense','Synonymous','Nonsense-like'):refs_simple[(g,pos)][ref]+=1
     f['pos'].add((g,pos));f['typepos'].add((g,typ,pos))
     for w in (10,50,100):f['bin'+str(w)].add((g,(pos-1)//w));f['typebin'+str(w)].add((g,typ,(pos-1)//w))
   for pos,tokens in local.items():
    if len(tokens)>1:multi['same_position_groups']+=1;multi_rows['same_position'].add(i)
    if len(local_refs[pos])>1:multi['same_position_ref_conflict_groups']+=1;multi_rows['same_position_ref_conflict'].add(i)
  features.append(f);syn_b.append(sg);non_b.append(ng);all_b.append(ag);class_types[y[i]].update(types)
 def consistency(r):
  conflict={k:v for k,v in r.items() if len(v)>1};gc=Counter(g for g,p in conflict);gt=Counter(g for g,p in r);return {'keys':len(r),'conflicts':len(conflict),'genes':len(gt),'conflict_genes':len(gc),'tokens_at_conflict_keys':sum(sum(v.values()) for v in conflict.values()),'all_position_tokens':sum(sum(v.values()) for v in r.values()),'conflicts_with_each_ref_ge2':sum(sum(x>=2 for x in v.values())>=2 for v in conflict.values()),'top_genes':[{'gene':g,'conflict_keys':c,'all_keys':gt[g]} for g,c in gc.most_common(12)]}
 groupmap={};groups=np.array([groupmap.setdefault(tuple(np.flatnonzero(b)),len(groupmap)) for b in B]);tr,va=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(B,y,groups));coverage={}
 for k in features[0]:
  vocab=Counter(key for i in tr for key in features[i][k]);val=Counter(key for i in va for key in features[i][k]);total=sum(val.values());coverage[k]={'train_vocab':len(vocab),'selected_min3':sum(v>=3 for v in vocab.values()),'val_active_keys':total,'unseen_pct':100*sum(v for x,v in val.items() if x not in vocab)/total,'retained_pct':100*sum(v for x,v in val.items() if vocab[x]>=3)/total}
 S=np.array([(len(s),len(t),len(u)) for s,t,u in zip(syn_b,non_b,all_b)]);class_stats=[]
 for c in labels:
  ix=y==c;ct=class_types[c];class_stats.append({'class':c,'n':int(ix.sum()),'syn_tokens':ct['Synonymous'],'missense_tokens':ct['Missense'],'syn_gene_median':float(np.median(S[ix,0])),'nonsyn_gene_median':float(np.median(S[ix,1])),'syn_positive_rows':int((S[ix,0]>0).sum()),'nonsyn_positive_rows':int((S[ix,1]>0).sum())})
 def mi(rows):
  v=DictVectorizer(sparse=True);m=v.fit_transform([{g:1 for g in rows[i]} for i in tr]).tocsc();Y=np.array([(y[tr]==c).astype(np.int32) for c in labels]).T;nc=Y.sum(0);p=nc/len(tr);joint=(m.T@Y).astype(float);cnt=np.asarray(m.sum(0)).ravel();n0=len(tr)-cnt;z=nc[None,:]-joint
  def calc(t,den):
   expected=den[:,None]*p[None,:];mask=(t>0)&(expected>0);ratio=np.ones_like(t);np.divide(t,expected,out=ratio,where=mask);return np.sum(np.where(mask,t/len(tr)*np.log(ratio),0),axis=1)
  scores=calc(joint,cnt)+calc(z,n0);names=v.get_feature_names_out();ix=np.argsort(-scores)[:8];return {'genes':len(names),'top':[{'gene':names[j],'mi_nats':float(scores[j])} for j in ix]}
 tp=[]
 for g in ['TP53','APC','NPM1','BRAF','IDH1','PTEN','PIK3CA','ATRX']:
  for typ in ('Missense','Synonymous','Nonsense-like','Frameshift-like'):
   z=positions[(g,typ)]
   if z:tp.append({'gene':g,'type':typ,'tokens_with_position':len(z),'q25':float(np.quantile(z,.25)),'median':float(np.median(z)),'q75':float(np.quantile(z,.75))})
 with a.train.open('rb') as fp:sha=hashlib.file_digest(fp,'sha256').hexdigest()
 out={'rows':n,'genes':len(genes),'classes':len(labels),'train_sha256':sha,'raw_tokens':raw,'dedup_tokens':sum(hist.values()),'types':dict(type_counts),'syntax':[{'pattern':k,'tokens':v,'rows':len(syntax_rows[k])} for k,v in hist.most_common()],'frameshift':dict(fs),'complex':dict(complexes),'start':dict(start),'reference_simple':consistency(refs_simple),'reference_all_eligible':consistency(refs),'same_position':{**dict(multi),**{k+'_rows':len(v) for k,v in multi_rows.items()}},'fold0':{'train':len(tr),'validation':len(va),'binary_overlap':int(np.isin(groups[va],groups[tr]).sum()),'coverage':coverage,'syn_mi':mi(syn_b),'nonsyn_mi':mi(non_b),'all_mi':mi(all_b)},'sample_summary':{'syn_positive':int((S[:,0]>0).sum()),'nonsyn_positive':int((S[:,1]>0).sum()),'syn_only_no_nonsyn':int(((S[:,0]>0)&(S[:,1]==0)).sum()),'syn_and_nonsyn':int(((S[:,0]>0)&(S[:,1]>0)).sum()),'nonsyn_only_no_syn':int(((S[:,1]>0)&(S[:,0]==0)).sum())},'by_class':class_stats,'type_position':tp}
 assert sum(type_counts.values())==sum(hist.values());assert not np.isin(groups[va],groups[tr]).any()
 a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,ensure_ascii=False,indent=2));print('DONE',n,len(genes),sum(hist.values()))
if __name__=='__main__':main()
