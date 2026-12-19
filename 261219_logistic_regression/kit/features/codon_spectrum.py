"""Fixed codon proxy, not observed DNA or causal signatures; no notation normalization."""
from itertools import product
import numpy as np
from .v12_features import DIRECTIONS,parse_token
CODE=dict(zip(map(''.join,product('TCAG',repeat=3)), 'FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG'))
CHANNELS=['C>A','C>G','C>T','T>A','T>C','T>G']; COMP=dict(A='T',T='A',C='G',G='C')
NAMES=CHANNELS+['no_single_base_path']
MAP=np.zeros((380,7),float)
for i,d in enumerate(DIRECTIONS):
 a,b=d.split('>')
 for c0,aa in CODE.items():
  if aa!=a:continue
  for c1,bb in CODE.items():
   if bb!=b:continue
   dif=[(x,y) for x,y in zip(c0,c1) if x!=y]
   if len(dif)!=1:continue
   x,y=dif[0]
   if x in 'AG':x,y=COMP[x],COMP[y]
   MAP[i,CHANNELS.index(x+'>'+y)]+=1
 if MAP[i].sum():MAP[i]/=MAP[i].sum()
 else:MAP[i,-1]=1

def transform(records):
 counts=np.zeros((len(records),380),np.float32)
 for i,rec in enumerate(records):
  for j,tokens in rec:
   for token in set(tokens):
    typ,k=parse_token(token)
    if typ=='miss':counts[i,k]+=1
 expected=counts@MAP
 assert np.allclose(expected.sum(1),counts.sum(1))
 return (10*expected/(counts.sum(1,keepdims=True)+10)).astype(np.float32),counts

def gene_transform(records, n_genes):
    """Sample-local gene x proxy values. No labels, no population-fitted state."""
    from scipy.sparse import csr_matrix
    rows, cols, vals = [], [], []
    for i, rec in enumerate(records):
        for j, tokens in rec:
            idx = [k for t in set(tokens) for kind, k in [parse_token(t)] if kind == 'miss']
            if not idx: continue
            v = 10 * MAP[idx].sum(0) / (len(idx) + 10)
            for ch in np.flatnonzero(v):
                rows.append(i); cols.append(j * 7 + ch); vals.append(v[ch])
    return csr_matrix((np.asarray(vals, np.float32), (rows, cols)), shape=(len(records), n_genes*7))
