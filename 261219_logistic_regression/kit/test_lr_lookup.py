"""Small deterministic leakage checks; no real sample labels exported."""
import numpy as np
from run_lr_lookup import reference

def test_query_label_invariance_and_exact_exclusion():
    doc=[{'0:A1V':1.},{'0:A1V':1.,'1:R2H':1.},{'1:R2H':1.},{'0:A1V':1.},{'2:G3D':1.},{}]
    counts=np.array([1,2,1,1,1,0]); y=np.array(['A','B','B','A','B','A']);groups=np.arange(len(y));classes=np.array(['A','B'])
    ref=np.array([0,1,2]);query=np.array([3,4,5]);a,log=reference(doc,counts,ref,query,y,groups,classes)
    yy=y.copy();yy[query]=['B','A','B'];b,_=reference(doc,counts,ref,query,yy,groups,classes)
    assert np.array_equal(a,b)
    assert log['exact_matches_excluded']==1
    assert a[0,0]==0 and a[0,2]==0 # Exact ref A excluded from both lookup blocks.
    assert np.all(a[2]==0) # All WT does not trigger lookup.
    assert log['group_overlap']==log['self_overlap']==0

def test_group_overlap_rejected():
    doc=[{'x':1.},{'x':1.}];counts=np.ones(2);y=np.array(['A','A']);groups=np.zeros(2)
    try:reference(doc,counts,np.array([0]),np.array([1]),y,groups,np.array(['A']))
    except AssertionError:return
    raise AssertionError('same group was accepted')

if __name__=='__main__':
    test_query_label_invariance_and_exact_exclusion();test_group_overlap_rejected();print('PASS: query-label invariance; exact exclusion; all-WT zero; group overlap rejected')
