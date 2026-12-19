"""Regenerate private CV metadata locally; never commit the output."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import make_common_folds as cf

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train', required=True, type=Path)
    args = p.parse_args()
    assert sklearn.__version__ == '1.8.0'
    assert cf.sha256_file(args.train) == cf.TRAIN_SHA256
    d = pd.read_csv(args.train)
    y = d.SUBCLASS.to_numpy()
    groups, all_wt = cf.make_groups(d)
    assert all_wt == 94 and len(set(groups)) == 5703
    folds = {s: cf.make_folds(y, groups, s) for s in cf.COMMON_SEEDS}
    assert all(cf.fold_hash(v) == cf.EXPECTED_HASH[s] for s, v in folds.items())
    out = Path(__file__).resolve().parent / 'team05_extended/common_results/metadata.npz'
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=d.ID.to_numpy(dtype=str), labels=y.astype(str), **{f'fold{s}': v for s, v in folds.items()})
    print('All five fold hashes match; private metadata regenerated locally.')
