"""Opt-in three-seed extension, leaving the original study's run list intact."""
from scripts.runtime_io import setup,load,evaluation_data,SPECS
from pathlib import Path

D=Path('work/fast')
ARMS=('treek8v4','treek12v4','gqa2')
SEEDS=(6202,6203,6204)
SPECS['treek8v4']=('T84','tree',5,8,4,32,26557440,3169920)

if __name__=='__main__':
    from scripts.train import run
    from scripts import evaluate
    for seed in SEEDS:run(f'treek8v4_{seed}')
    # Score the additional models after completing the original public study.
    evaluate.TAGS=[f'treek8v4_{seed}' for seed in SEEDS]
    evaluate.main()
