"""Reusable, label-free V41 feature transformer with JSON-persisted fold selection.

Build sample-local data once, fit selection only on outer-training indices,
then transform clean/validation/masked samples with the same fitted pipeline.
"""
import json,hashlib
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from .v12_features import build_features,make_matrix,DIRECTIONS
from .extra_features import blocks,TYPE
from .v41_features import split_types,selection

def build_data(records,genes):
 return build_features(records,genes),blocks(records,genes)['gene_type'],split_types(records,genes)

class V41FeaturePipeline:
 def __init__(self,genes,branch='F',addition='M2'):
  if branch not in ['V12','F','V15'] or addition not in ['none','M2']:raise ValueError('Supported: V12/F/V15 and none/M2')
  self.genes=list(genes)
  if len(set(self.genes))!=len(self.genes):raise ValueError('Duplicate genes')
  self.branch=branch;self.addition=addition;self.fitted=False
 def fit(self,data,train_indices):
  f,t,z=data;tr=np.asarray(train_indices,dtype=int)
  if not len(tr) or len(np.unique(tr))!=len(tr):raise ValueError('Nonempty unique training indices required')
  if np.any(tr<0) or np.any(tr>=t.shape[0]):raise IndexError('Training indices out of bounds')
  self.keep,self.trunc,self.subtypes=selection(f,t,z,tr)
  self.types=np.flatnonzero(np.asarray(t[tr].sum(0)).ravel()>=3)
  self.training_rows=len(tr);self.fitted=True
  self.names=self._names();return self
 def transform(self,data):
  if not self.fitted:raise RuntimeError('Fit on training rows or load fitted JSON first')
  f,t,z=data;g=len(self.genes)
  if f['base'].shape[1]!=g+1 or t.shape[1]!=g*4 or z.shape[1]!=g*2:raise ValueError('Incompatible feature dimensions')
  x=make_matrix(f,self.keep)
  if self.branch!='V12':x=sp.hstack([x,t[:,self.trunc if self.branch=='F' else self.types]],format='csr')
  if self.addition=='M2':x=sp.hstack([x,z[:,self.subtypes]],format='csr')
  if x.shape[1]!=len(self.names) or not np.isfinite(x.data).all():raise ValueError('Invalid feature matrix')
  return x
 def transform_records(self,records,genes):
  if list(genes)!=self.genes:raise ValueError('Gene order differs from fitted pipeline')
  return self.transform(build_data(records,self.genes))
 def _names(self):
  names=['binary:'+g for g in self.genes]+['burden:log1p_div5']
  names += [b+':'+d for b in ['global_AASP','nonhot_AASP'] for d in DIRECTIONS]
  names += ['entropy:gene','entropy:normalized_gene','entropy:AASP']
  names += ['gene_AASP:'+self.genes[k//380]+':'+DIRECTIONS[k%380] for k in self.keep]
  names += ['interaction:'+n for n in ['ATRX_or_RB1','TP53_RB1','TP53_ATRX','ATRX_RB1','ATRX_burden','RB1_burden','TP53_burden']]
  if self.branch!='V12':names += ['gene_type:'+self.genes[k//4]+':'+TYPE[k%4] for k in (self.trunc if self.branch=='F' else self.types)]
  if self.addition=='M2':names+=['gene_subtype:'+self.genes[k//2]+':'+['nonsense','frameshift'][k%2] for k in self.subtypes]
  assert len(set(names))==len(names)
  return names
 @staticmethod
 def _sources():
  root=Path(__file__).resolve().parent
  return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in ['feature_pipeline.py','v12_features.py','extra_features.py','v41_features.py']}
 def save(self,path):
  if not self.fitted:raise RuntimeError('Unfitted')
  d=dict(schema=1,genes=self.genes,branch=self.branch,addition=self.addition,training_rows=self.training_rows,feature_names=self.names,sources=self._sources(),**{k:getattr(self,k).tolist() for k in ['keep','trunc','subtypes','types']})
  p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,indent=2));tmp.replace(p)
 @classmethod
 def load(cls,path):
  d=json.loads(Path(path).read_text())
  if d['schema']!=1 or d['sources']!=cls._sources():raise ValueError('Schema or source fingerprint differs')
  obj=cls(d['genes'],d['branch'],d['addition']);obj.training_rows=d['training_rows']
  for k in ['keep','trunc','subtypes','types']:setattr(obj,k,np.array(d[k],dtype=int))
  obj.fitted=True;obj.names=obj._names()
  if obj.names!=d['feature_names']:raise ValueError('Feature names differ')
  return obj
