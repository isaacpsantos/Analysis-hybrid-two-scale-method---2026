#!/usr/bin/env python3
"""One entry point for the paper experiments.

python reproduce.py         -> figures and tables from the included saved fields
python reproduce.py --test  -> solve and check one small case from the paper
python reproduce.py --run   -> solve all ten cases, then generate figures and tables
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def run_script(name, *arguments, environment):
    command = [sys.executable, '-u', str(ROOT / 'scripts' / name), *map(str, arguments)]
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--test', action='store_true', help='Recompute the structured 8 x 8 smooth case.')
    mode.add_argument('--run', action='store_true', help='Recompute all ten paper cases with the fixed paper settings.')
    args = parser.parse_args()
    missing = [name for name in ('numpy', 'scipy', 'matplotlib')
               if importlib.util.find_spec(name) is None]
    if missing:
        parser.exit(1, 'Missing dependencies: ' + ', '.join(missing) + '\n'
                    'Install them first: python -m pip install -r requirements.txt\n')
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    name = f'test_{timestamp}' if args.test else (f'run_{timestamp}' if args.run else 'saved')
    output = ROOT / 'outputs' / name
    output.mkdir(parents=True, exist_ok=False if args.test or args.run else True)
    environment = os.environ.copy()
    environment.setdefault('OPENBLAS_NUM_THREADS', '1')
    environment.setdefault('OMP_NUM_THREADS', '1')
    environment.setdefault('MPLCONFIGDIR', str(output / '.matplotlib'))

    if args.test:
        case = 'smooth_structured_n8'
        data = output / 'results'
        print('MODE: one fresh paper experiment (smooth, structured 8 x 8).', flush=True)
        run_script('executar_experimentos.py', '--case', case, '--out', data, environment=environment)
        run_script('verificar_reproducao.py', '--case', case, '--data-dir', data,
                   '--out', output / 'verification', '--recompute-errors', environment=environment)
        summary = json.loads((data / case / 'summary.json').read_text())
        print('\nSmall test completed and checked against the paper reference.')
        print(f"Coefficient updates: {summary['updates']} (reference: 25)")
        for key in ('L2', 'H1_broken', 'energy_physical'):
            print(f"{key}: {summary['errors'][key]:.8e}")
    else:
        if args.run:
            data = output / 'results'
            print('MODE: ten fresh paper experiments. This takes longer than the saved-data mode.', flush=True)
            run_script('executar_experimentos.py', '--case', 'all', '--out', data, environment=environment)
            run_script('verificar_reproducao.py', '--data-dir', data,
                       '--out', output / 'verification', environment=environment)
        else:
            data = ROOT / 'dados' / 'referencias'
            print('MODE: included saved fields; no new PDE solves.', flush=True)
        run_script('gerar_tabelas.py', '--data-dir', data, '--out', output / 'tables', environment=environment)
        run_script('gerar_figuras.py', '--data-dir', data, '--out', output / 'figures', '--png', environment=environment)
        print('\nPaper tables and figures are ready.')
        print(f'Tables:  {output / "tables"}')
        print(f'Figures: {output / "figures"}')
    print(f'Output directory: {output}')


if __name__ == '__main__':
    try:
        main()
    except subprocess.CalledProcessError as exc:
        print(f'\nA reproduction step failed (exit code {exc.returncode}). See the message above.', file=sys.stderr)
        raise SystemExit(exc.returncode)
    except KeyboardInterrupt:
        print('\nInterrupted. Completed outputs remain in outputs/.', file=sys.stderr)
        raise SystemExit(130)
