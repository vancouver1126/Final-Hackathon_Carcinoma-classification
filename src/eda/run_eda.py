"""Run Train-only EDA scripts without building an HTML report or dashboard."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ('core', 'extended', 'outlier', 'preprocessing', 'domain', 'ablation', 'advanced', 'extensions', 'revalidation')
MODEL_STAGES = {'ablation', 'advanced', 'extensions', 'revalidation'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=ROOT / 'data/raw/train.csv')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/eda_reproduction')
    parser.add_argument('--stage', choices=(*STAGES, 'descriptive', 'all'), default='descriptive')
    parser.add_argument('--list', action='store_true')
    args = parser.parse_args()
    if args.list:
        print('\n'.join(STAGES))
        return
    train = args.train.resolve(strict=True)
    if 'test' in train.name.lower() or train.suffix.lower() != '.csv' or not train.name.lower().startswith('train'):
        parser.error('Only a labeled Train CSV is accepted.')
    with train.open(encoding='utf-8-sig', newline='') as fp:
        cols = next(csv.reader(fp), [])
    if not {'ID', 'SUBCLASS'} <= set(cols):
        parser.error('Train must contain ID and SUBCLASS columns.')
    out = args.out.resolve()
    stages = list(STAGES) if args.stage == 'all' else [s for s in STAGES if s not in MODEL_STAGES] if args.stage == 'descriptive' else [args.stage]
    if args.stage == 'extensions' and not (out / 'advanced' / 'advanced_results.json').is_file():
        parser.error('Run --stage advanced with the same --out first.')
    for stage in stages:
        directory = out / ('advanced' if stage == 'extensions' else stage)
        directory.mkdir(parents=True, exist_ok=True)
        if stage == 'core':
            script, extra = ROOT / 'src/train_eda.py', ['--out', str(directory)]
        elif stage == 'extended':
            script, extra = ROOT / 'src/train_eda_extended.py', ['--out', str(directory)]
        else:
            filename, output = {
                'outlier': ('train_outlier_eda.py', directory),
                'preprocessing': ('train_preprocessing.py', directory / 'preprocessing_summary.json'),
                'domain': ('train_domain_eda.py', directory / 'domain_summary.json'),
                'ablation': ('train_domain_ablation.py', directory / 'ablation_results.json'),
                'advanced': ('audit_fast.py', None),
                'extensions': ('model_extensions_convergence.py', None),
                'revalidation': ('revalidate.py', None),
            }[stage]
            script, extra = HERE / filename, ['--out', str(output)] if output is not None else []
        if stage == 'extensions':
            import json
            result = json.loads((directory / 'advanced_results.json').read_text())
            if result.get('status') not in {'fold audit + 60-gene model complete', 'core and extension completed'}:
                raise RuntimeError('Advanced audit is incomplete; rerun it first.')
        print(f'=== {stage} ===', flush=True)
        subprocess.run([sys.executable, str(script), str(train), *extra], cwd=directory, check=True)
    print(f'Completed: {", ".join(stages)}; output: {out}', flush=True)


if __name__ == '__main__':
    main()
