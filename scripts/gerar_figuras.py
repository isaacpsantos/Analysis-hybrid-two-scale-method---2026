"""Generate the six paper figures from saved fields and errors.

This script does not run simulations or modify the data or manuscript.
The primal is plotted without interelement averaging, and the trace is
shown only on the mesh skeleton. Historical layer references with
C_mu=.75 and mu=sqrt(area) are algebraically equivalent to C_mu=.5 and
mu=1.5*sqrt(area), with unchanged initialization. Parameter values are
not included in the figures.

Examples:
    python scripts/gerar_figuras.py
    python scripts/gerar_figuras.py --only layer --out saidas/figuras
    python scripts/gerar_figuras.py --data-dir saidas/calculos --only all --png
"""
import argparse
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / 'saidas' / 'figuras'
SAVE_PNG = False
FAMILIES = ('structured', 'unstructured')
LEVELS = (8, 16, 32, 64)
EDGES = ((0, 1), (1, 2), (2, 0))
TOL = 1.e-12
NAMES = ('mesh_families', 'smooth_convergence', 'outflow_structured_3d',
         'outflow_unstructured_3d', 'sine_hybrid_cuts',
         'sine_hybrid_cuts_unstructured')
COLOR_PRIMAL = '#225a84'
COLOR_TRACE = '#d57920'
ZLIM = (-.025, 1.025)


def read_summary(folder):
    """Read an existing summary without recomputing errors."""
    path = folder / 'summary.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing summary: {path}')
    data = json.loads(path.read_text(encoding='utf-8'))
    if not data.get('primal_tolerance_reached', False):
        raise ValueError(f'The run did not meet the primal tolerance: {folder}')
    if not np.isclose(data['epsilon'], 1.e-4):
        raise ValueError(f'Physical diffusivity differs from the paper: {folder}')
    if not np.isclose(data['parameters'].get('relaxation', 1.), 1.):
        raise ValueError(f'The run does not use the direct update reported in the paper: {folder}')
    return data


def mu_factor(data):
    """Read the declared scale; historical references store a description."""
    factor = data.get('mu_factor', data['parameters'].get('mu_factor'))
    if factor is not None:
        return float(factor)
    description = str(data.get('mu', '')).strip().lower()
    if description == 'sqrt(area)' or description.startswith('sqrt(area),'):
        return 1.
    if re.search(r'1[.,]5\s*\*?\s*sqrt\(area\)', description):
        return 1.5
    raise ValueError('The summary must declare mu_factor or the expression for mu.')


def load_smooth(data_dir):
    smooth = {}
    for family in FAMILIES:
        for n in LEVELS:
            folder = data_dir / f'smooth_{family}_n{n}'
            data = read_summary(folder)
            if data['problem'] != 'smooth':
                raise ValueError(f'Unexpected problem: {folder}')
            if not (np.isclose(data['parameters']['C_mu'], .5)
                    and np.isclose(mu_factor(data), 1.)):
                raise ValueError(f'Artificial-diffusion law differs from the smooth experiment: {folder}')
            for key in ('L2', 'H1_broken', 'energy_physical'):
                if not (np.isfinite(data['errors'][key]) and data['errors'][key] > 0):
                    raise ValueError(f'Invalid error ({key}): {folder}')
            smooth[family, n] = data
    return smooth


def load_layer(data_dir):
    layer = {}
    for family in FAMILIES:
        folder = data_dir / f'sine_{family}_n40'
        data = read_summary(folder)
        coefficient = float(data['parameters']['C_mu'])
        scale = mu_factor(data)
        # Compare the effective law while preserving historical metadata.
        historical = np.isclose(coefficient, .75) and np.isclose(scale, 1.)
        current = np.isclose(coefficient, .5) and np.isclose(scale, 1.5)
        if data['problem'] != 'sine' or not (historical or current):
            raise ValueError(f'Artificial-diffusion law differs from the layer experiment: {folder}')
        with np.load(folder / 'solution.npz', allow_pickle=False) as saved:
            fields = {key: saved[key].copy() for key in ('points', 'triangles', 'uh', 'trace')}
        if fields['uh'].shape != (len(fields['triangles']), 3):
            raise ValueError(f'Invalid primal array shape: {folder}')
        if fields['trace'].shape != (len(fields['points']),):
            raise ValueError(f'Invalid trace array shape: {folder}')
        tri = fields['triangles']
        fields['edges'] = np.unique(np.sort(np.concatenate([tri[:, [i, j]] for i, j in EDGES]), axis=1), axis=0)
        for key in ('uh', 'trace'):
            if not np.isfinite(fields[key]).all():
                raise ValueError(f'Nonfinite field ({key}): {folder}')
            if fields[key].min() < ZLIM[0] or fields[key].max() > ZLIM[1]:
                raise ValueError(f'Field outside the common plot range used in the paper ({key}): {folder}')
        layer[family] = fields
    return layer


def save(fig, name):
    if name not in NAMES:
        raise ValueError(f'Unknown figure name: {name}')
    fig.savefig(FIGURES / f'{name}.pdf', dpi=300, bbox_inches='tight', pad_inches=.06)
    if SAVE_PNG:
        fig.savefig(FIGURES / f'{name}.png', dpi=170, bbox_inches='tight', pad_inches=.06)
    plt.close(fig)


def meshes_figure(data_dir):
    """Plot the saved level-16 meshes without reconstructing them."""
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.05), layout='constrained')
    titles = ('(a) Structured mesh', '(b) Unstructured mesh')
    for ax, family, title in zip(axes, FAMILIES, titles):
        path = data_dir / f'smooth_{family}_n16' / 'solution.npz'
        with np.load(path, allow_pickle=False) as fields:
            points, triangles = fields['points'], fields['triangles']
            ax.triplot(points[:, 0], points[:, 1], triangles, color='#24465b', lw=.35)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='$x$', ylabel='$y$', title=title)
        ax.set_aspect('equal')
        ax.set_xticks([0, .5, 1])
        ax.set_yticks([0, .5, 1])
    save(fig, 'mesh_families')


def smooth_figure(data):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), layout='constrained')
    metrics = [('L2', r'(a) $L^2$ error', 2),
               ('H1_broken', r'(b) Broken $H^1$ error', 1),
               ('energy_physical', '(c) Physical hybrid energy error', 1)]
    styles = [('structured', 'Structured', '#225a84', 'o'),
              ('unstructured', 'Unstructured', '#c47723', 's')]
    all_h = np.array([entry['h_max'] for entry in data.values()])
    guide_h = np.array([all_h.max() * .8, all_h.min() * 1.1])
    for ax, (key, title, order) in zip(axes, metrics):
        for family, label, color, marker in styles:
            h = np.array([data[family, n]['h_max'] for n in LEVELS])
            errors = np.array([data[family, n]['errors'][key] for n in LEVELS])
            assert np.all(np.diff(h) < 0)
            ax.loglog(h, errors, color=color, marker=marker, markersize=4.5,
                      markerfacecolor='white', markeredgewidth=.9,
                      linewidth=1.45, label=label)
        reference_coefficient = .65 * min(entry['errors'][key]/entry['h_max']**order
                                         for entry in data.values())
        ax.loglog(guide_h, reference_coefficient*guide_h**order,
                  color='#555555', linestyle='--', linewidth=1.1,
                  label=f'Reference slope {order}')
        ax.set(title=title, xlabel=r'$h_{\max}$', xlim=(.020, .21))
        ax.set_xticks([.025, .05, .1, .2], labels=['0.025', '0.05', '0.1', '0.2'])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(which='major', color='#dedede', linewidth=.6)
        ax.legend(loc='upper left', frameon=False, fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Error')
    save(fig, 'smooth_convergence')


def cut_geometry(case, diagonal):
    """Elementwise P1 restriction; trace values only at edge intersections."""
    points, tri, uh, trace = [case[key] for key in ('points', 'triangles', 'uh', 'trace')]
    level = points[:, 0]-points[:, 1] if diagonal else points[:, 1]-.5
    level[np.abs(level) <= TOL] = 0.
    segments = []
    for k, ids in enumerate(tri):
        hits = []
        for i, j in EDGES:
            a, b = level[ids[i]], level[ids[j]]
            if a == 0:
                bary = np.zeros(3)
                bary[i] = 1.
                hits.append((float(points[ids[i], 0]), bary))
            if a*b < 0:
                t = a/(a-b)
                bary = np.zeros(3)
                bary[i], bary[j] = 1-t, t
                hits.append((float(bary @ points[ids, 0]), bary))
        if len(hits) < 2:
            continue
        hits.sort(key=lambda item: item[0])
        a, b = hits[0], hits[-1]
        if b[0]-a[0] > TOL:
            segments.append([(a[0], float(a[1] @ uh[k])), (b[0], float(b[1] @ uh[k]))])
    crossings, aligned = {}, []
    for i, j in case['edges']:
        a, b = level[i], level[j]
        parameters = []
        if a == 0:
            parameters.append(0.)
        if b == 0:
            parameters.append(1.)
        if a*b < 0:
            parameters.append(float(a/(a-b)))
        for t in parameters:
            x = float((1-t)*points[i, 0]+t*points[j, 0])
            value = float((1-t)*trace[i]+t*trace[j])
            crossings.setdefault((round(x, 13), round(value, 13)), (x, value))
        if a == 0 and b == 0:
            aligned.append([(float(points[i, 0]), float(trace[i])),
                            (float(points[j, 0]), float(trace[j]))])
    return segments, np.asarray(sorted(crossings.values())).reshape(-1, 2), aligned


def cut_figure(case, problem, name):
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), layout='constrained', sharey=True)
    options = [(False, False, r'(a) Central cut, $y=0.5$'),
               (False, True, r'(b) Outflow detail, $y=0.5$'),
               (True, False, r'(c) Diagonal cut, $x=y$')]
    cached = {diagonal: cut_geometry(case, diagonal) for diagonal in (False, True)}
    for ax, (diagonal, zoom, title) in zip(axes, options):
        start = .8 if zoom else 0.
        x = np.unique(np.r_[np.linspace(start, 1, 1801),
                             1-problem.epsilon*np.linspace(0, 40, 801)])
        x = x[(x >= start) & (x <= 1)]
        y = x if diagonal else np.full_like(x, .5)
        ax.plot(x, problem.exact(x, y), color='#191919', linewidth=1.25, zorder=2)
        segments, crossings, aligned = cached[diagonal]
        ax.add_collection(LineCollection(segments, colors=COLOR_PRIMAL, linewidths=1.4, zorder=3))
        if len(aligned):
            ax.add_collection(LineCollection(aligned, colors=COLOR_TRACE, linewidths=1.15,
                                              linestyles='--', zorder=4))
        ax.plot(crossings[:, 0], crossings[:, 1], linestyle='none', marker='o',
                markersize=2.65, markerfacecolor='white', markeredgewidth=.65,
                color=COLOR_TRACE, zorder=5)
        ax.set(title=title, xlabel='$x$', xlim=(start, 1), ylim=ZLIM)
        ax.set_xticks([.8, .9, 1] if zoom else [0, .5, 1])
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.grid(color='#dedede', linewidth=.6)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Solution')
    handles = [Line2D([], [], color='#191919', linewidth=1.25, label='Exact'),
               Line2D([], [], color=COLOR_PRIMAL, linewidth=1.4, label=r'$u_h$'),
               Line2D([], [], color=COLOR_TRACE, linestyle='--', marker='o', markersize=3.,
                      markerfacecolor='white', markeredgewidth=.65, label=r'$\lambda_h$')]
    axes[0].legend(handles=handles, loc='upper left', frameon=False, fontsize=9)
    save(fig, name)


def exact_grid(problem):
    # Additional points sample only the analytical solution; the finite element mesh is unchanged.
    x = np.unique(np.r_[np.linspace(0, 1, 81), 1-problem.epsilon*np.linspace(0, 40, 161)])
    x = x[(x >= 0) & (x <= 1)]
    X, Y = np.meshgrid(x, np.linspace(0, 1, 65))
    return X, Y, problem.exact(X, Y)


def style_3d(ax, title, zlabel):
    ax.set(title=title, xlabel='$x$', ylabel='$y$', zlabel=zlabel,
           xlim=(0, 1), ylim=(0, 1), zlim=ZLIM)
    ax.set_xticks([0, .5, 1], labels=['0', '0.5', '1'])
    ax.set_yticks([0, .5, 1], labels=['', '0.5', '1'])
    ax.set_zticks([0, .5, 1], labels=['0', '0.5', '1'])
    ax.tick_params(pad=0, labelsize=8)
    ax.xaxis.labelpad = 2
    ax.yaxis.labelpad = 2
    ax.zaxis.labelpad = 2
    ax.view_init(elev=27, azim=-65)
    ax.set_box_aspect((1, 1, .70))


def layer_3d(case, problem, name):
    fig = plt.figure(figsize=(11.5, 3.45))
    grid = fig.add_gridspec(1, 3, left=.015, right=.995, bottom=.03, top=.90, wspace=.02)
    axes = [fig.add_subplot(grid[0, i], projection='3d') for i in range(3)]
    norm = Normalize(0, 1)
    X, Y, Z = exact_grid(problem)
    axes[0].plot_surface(X, Y, Z, cmap='viridis', norm=norm, linewidth=0,
                         rcount=Z.shape[0], ccount=Z.shape[1], shade=False,
                         antialiased=False, rasterized=True)
    local_xy = case['points'][case['triangles']].reshape(-1, 2)
    local_tri = np.arange(len(local_xy)).reshape(-1, 3)
    mesh = mtri.Triangulation(local_xy[:, 0], local_xy[:, 1], local_tri)
    axes[1].plot_trisurf(mesh, case['uh'].ravel(), cmap='viridis', norm=norm,
                        linewidth=0, shade=False, antialiased=False, rasterized=True)
    xyz = np.column_stack((case['points'], case['trace']))
    edges = case['edges']
    lines = Line3DCollection(xyz[edges], cmap='viridis', norm=norm, linewidths=.40)
    # Averaging determines only the colour; geometry uses the saved nodal field values.
    lines.set_array(case['trace'][edges].mean(axis=1))
    axes[2].add_collection3d(lines)
    for ax, title, zlabel in zip(axes, ['Exact solution', r'Resolved primal $u_h$', r'Hybrid trace $\lambda_h$'],
                               ['$u$', '$u_h$', r'$\lambda_h$']):
        style_3d(ax, title, zlabel)
    save(fig, name)


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'dados' / 'referencias',
                        help='Directory containing the ten saved case folders.')
    parser.add_argument('--out', type=Path, default=ROOT / 'saidas' / 'figuras',
                        help='PDF output directory; saved data are not modified.')
    parser.add_argument('--only', choices=('smooth', 'layer', 'meshes', 'all'), default='all',
                        help='Figure group to generate (default: all).')
    parser.add_argument('--png', action='store_true',
                        help='Also save PNG previews; Poppler is not required.')
    return parser.parse_args()


def main():
    global FIGURES, SAVE_PNG
    args = parse_arguments()
    data_dir = args.data_dir.expanduser().resolve()
    FIGURES = args.out.expanduser().resolve()
    SAVE_PNG = args.png
    if not data_dir.is_dir():
        raise FileNotFoundError(f'Missing data directory: {data_dir}')
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Serif', 'mathtext.fontset': 'dejavuserif',
                         'font.size': 9, 'axes.titlesize': 10.5, 'axes.labelsize': 9,
                         'legend.fontsize': 9, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    generated = []
    if args.only in ('meshes', 'all'):
        meshes_figure(data_dir)
        generated.append('mesh_families')
    if args.only in ('smooth', 'all'):
        smooth_figure(load_smooth(data_dir))
        generated.append('smooth_convergence')
    if args.only in ('layer', 'all'):
        # Import only the analytical problem definition; no linear solve is performed.
        sys.path.insert(0, str(ROOT / 'codigo'))
        from benchmarks import problem_for
        problem = problem_for('sine')
        if not np.isclose(problem.epsilon, 1.e-4):
            raise ValueError('The analytical problem must use epsilon=1e-4.')
        for family, case in load_layer(data_dir).items():
            name = f'outflow_{family}_3d'
            layer_3d(case, problem, name)
            generated.append(name)
            name = 'sine_hybrid_cuts' if family == 'structured' else 'sine_hybrid_cuts_unstructured'
            cut_figure(case, problem, name)
            generated.append(name)
    print(f'{len(generated)} PDFs generated from saved data; no simulations were run.')
    for name in generated:
        print(FIGURES / f'{name}.pdf')


if __name__ == '__main__':
    main()
