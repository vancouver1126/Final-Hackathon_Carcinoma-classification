"""V41 additive LoF notation features, confined to original truncation grammar.
Presence denotes recorded variant notation, not proven functional loss.
"""
import re
import numpy as np
from scipy import sparse as sp
from .v12_features import AA,make_matrix,select_pairs
NS=re.compile(rf'[{AA}]\d+\*')
FS=re.compile(rf'(?:[{AA}]+|-)\d+fs(?:\*\d+)?')
# Reuse fixed panels from V39/V40; no label-driven panel expansion.
PANELS={'HR':['BRCA1','BRCA2','RAD51','RAD51C','BARD1','XRCC3'],
 'SWI_SNF':['ARID1A','ARID1B','ARID2','PBRM1','SMARCA2','SMARCA4','SMARCB1','SMARCC1','SMARCC2','SMARCE1','BRD7','BRD9','PHF10','DPF2'],
 'ATRX_DAXX':['ATRX','DAXX'],
 'G1S_no_RB1':['CDKN2A','CDKN2B','CDKN2C','CDKN2D','CDKN1A','CDKN1B','CDKN1C','CDK2','CDK4','CDK6','CCND1','CCND2','CCND3','CCNE1','CCNE2','E2F1','E2F2','E2F3','RBL1','RBL2']}
def split_types(records,genes):
 rows=[];cols=[]
 for i,rec in enumerate(records):
  seen=set()
  for j,tokens in rec:
   for token in tokens:
    if NS.fullmatch(token):seen.add(j*2)
    elif FS.fullmatch(token):seen.add(j*2+1)
  rows.extend([i]*len(seen));cols.extend(sorted(seen))
 return sp.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(len(records),len(genes)*2))
def additional(z,genes):
 global_counts=np.column_stack([np.asarray(z[:,k::2].sum(1)).ravel() for k in range(2)])
 panels=[]
 for names in PANELS.values():
  ix=[genes.index(g) for g in names if g in genes]
  for k in range(2):panels.append(np.asarray(z[:,np.array(ix,dtype=int)*2+k].sum(1)).ravel())
 return sp.csr_matrix(np.log1p(global_counts)/5),sp.csr_matrix(np.column_stack(panels))
def selection(f,t,z,tr):
 freq=np.asarray(t[tr].sum(0)).ravel();trunc=np.flatnonzero((freq>=5)&(np.arange(t.shape[1])%4==2))
 return select_pairs(f,tr),trunc,np.flatnonzero(np.asarray(z[tr].sum(0)).ravel()>=5)
def matrix(case,f,t,z,genes,selected):
 keep,trunc,zk=selected;base=make_matrix(f,keep)
 full=sp.hstack([base,t[:,trunc]],format='csr')
 global_z,panel_z=additional(z,genes)
 if case=='F':return full
 if case=='M1':extra=global_z
 elif case=='M2':extra=z[:,zk]
 elif case=='M3':
  # Replace selected parent truncation columns; rare subtype columns remain
  # so every selected original carrier retains representation.
  children=np.ravel(np.column_stack([(trunc//4)*2,(trunc//4)*2+1]))
  return sp.hstack([base,z[:,children]],format='csr')
 elif case=='M4':extra=panel_z
 elif case=='M5':
  j=genes.index('ATRX');extra=z[:,[j*2,j*2+1]]
 else:raise ValueError(case)
 return sp.hstack([full,extra],format='csr')
def mask_records(records,seed,rate=.1):
 """Original V26 token masking, validation stress only; shared across models."""
 rng=np.random.default_rng(seed)
 result=[]
 for rec in records:
  row=[]
  for j,ts in rec:
   kept=tuple(t for t,u in zip(ts,rng.random(len(ts))) if u>=rate)
   if kept:row.append((j,kept))
  result.append(row)
 return result
