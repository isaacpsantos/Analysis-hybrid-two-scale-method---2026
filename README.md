# Reproduce the hybrid two-scale finite element experiments

This project contains the code, frozen meshes, and saved results for the two experiments in **Analysis of a continuous-trace hybrid two-scale method with residual-based artificial diffusion for convection-diffusion-reaction problems**, by Enéas Mendes de Jesus, Lucia Catabriga, and Isaac P. Santos.

The experiments are a smooth manufactured solution on two mesh families and a manufactured outflow layer on both families. The eight scientific modules in `codigo/` are preserved without modification. The entry point supplies the final paper's parameters explicitly and organizes execution and post-processing.

## Quick start

Use **Python 3.12**. Open a terminal in the project directory and run:

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

If your system uses the command `python3`, use it instead of `python` in these examples.

This creates tables and figures from the **included saved results** in `outputs/saved/`. **The default command does not solve the PDE again.** No data upload, additional input archive, or mesh reconstruction is needed.

## Choose what to reproduce

| Command | Action | New PDE solves? | Output directory |
|---|---|---|---|
| `python reproduce.py` | Generate tables and figures from the included reference results | No | `outputs/saved/` |
| `python reproduce.py --test` | Run the paper's `smooth_structured_n8` case and verify its output | Yes, one paper case | `outputs/test_TIMESTAMP/` |
| `python reproduce.py --run` | Run all ten paper cases, then generate tables, figures, and verification reports | Yes, all ten cases | `outputs/run_TIMESTAMP/` |

For a first numerical run, use:

```bash
python reproduce.py --test
```

This uses the actual structured level-8 smooth experiment, with the paper's parameters and stopping rule. It is not a reduced-iteration substitute.

To calculate the complete set of experiments:

```bash
python reproduce.py --run
```

The full run includes smooth meshes at levels 8, 16, 32, and 64 in each family, followed by the two outflow-layer cases at level 40. The timestamped directories keep new runs separate. The reference files in `dados/referencias/` are preserved.

## Installation details

`requirements.txt` pins the principal library versions:

| Library | Version |
|---|---:|
| NumPy | 2.2.4 |
| SciPy | 1.15.2 |
| Matplotlib | 3.10.1 |

A virtual environment is recommended. For example, on Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

Figures are generated directly by Matplotlib in PDF and PNG formats.

## Paper parameters

The complete case list and prescribed parameters are in `configuracoes/artigo.json`.

| Quantity | Value |
|---|---|
| Physical diffusivity | $\varepsilon=10^{-4}$ in both problems |
| Prescribed intensity | $C_\mu=0.5$ |
| Length scale, smooth problem | $\mu_K=\sqrt{\lvert K\rvert}$ |
| Length scale, outflow-layer problem | $\mu_K=\tfrac32\sqrt{\lvert K\rvert}$ on every element |
| Penalty parameter | $\sigma_0=36$ |
| Residual regularization | $\tau_R=10^{-5}$ |
| Coefficient update | $\xi_K^{n+1}=\xi_K(u_h^n)$; the code field `relaxation` is set to `1.0` |
| Primal stopping tolerance | $10^{-4}$ |
| Maximum coefficient updates | 100 |
| Initial artificial diffusivity | $\xi_K^0=0.5\sqrt{\lvert K\rvert}\,\lvert\boldsymbol b\rvert$ |

The approximation uses a discontinuous affine primal, one cubic bubble per triangle, and a continuous affine trace. Dirichlet data are imposed on the primal and trace before local condensation. The same artificial diffusivity acts in the element interiors and on the interfaces. The condensed trace system is solved with SciPy's sparse direct solver, `spsolve`.

The initialization is the same in both problems: the layer scale factor $3/2$ is **not** applied to $\xi_K^0$. There is one initial linear solve and one solve per coefficient update, so $N_{\rm it}$ updates require $N_{\rm it}+1$ linear solves.

The stopping indicator is the relative maximum nodal change of the primal. Coefficient increments, fixed-point defects, and residuals evaluated with recomputed coefficients are recorded separately. The primal stopping criterion alone does not certify satisfaction of the complete nonlinear equation. A relative indicator is zero when both numerator and denominator vanish, and infinite when only the denominator vanishes.

### Reference provenance and the final parameter notation

The saved layer reference runs used the historical representation $C_\mu=0.75$ and $\mu_K=\sqrt{\lvert K\rvert}$. The final paper writes the same product as

$$
0.5\left(\tfrac32\sqrt{\lvert K\rvert}\right)
=0.75\sqrt{\lvert K\rvert}.
$$

The coefficient law depends on $C_\mu\mu_K$, and the initialization was unchanged. The reference metadata retain their original values; the execution configuration uses the final paper's notation.

The original reference metadata also retain a limit of 2000 updates. Every reported run met the primal tolerance before 100 updates, with a maximum of 84. The final limit of 100 therefore does not truncate any of these reference cases.

## The two problems

Both problems are defined on $\Omega=(0,1)^2$ with homogeneous Dirichlet data and $\varepsilon=10^{-4}$.

### Smooth manufactured solution

$$
u(x,y)=\sin(\pi x)\sin(\pi y),\qquad
\boldsymbol b=(1,1),\qquad c=1,
$$

$$
f(x,y)=(1+2\varepsilon\pi^2)\sin(\pi x)\sin(\pi y)
+\pi\cos(\pi x)\sin(\pi y)+\pi\sin(\pi x)\cos(\pi y).
$$

Each mesh family uses the four levels $n=8,16,32,64$.

### Manufactured outflow layer

$$
q_\varepsilon(t)=t-
\frac{\exp((t-1)/\varepsilon)-\exp(-1/\varepsilon)}
{1-\exp(-1/\varepsilon)},
$$

$$
u(x,y)=q_\varepsilon(x)\sin(\pi y),\qquad
\boldsymbol b=(1,0),\qquad c=0,
$$

$$
f(x,y)=[1+\varepsilon\pi^2q_\varepsilon(x)]\sin(\pi y).
$$

Both level-40 meshes contain 3200 triangles.

## Meshes, integration, and error measurement

All ten meshes are included in `dados/malhas/` as coordinate and connectivity arrays. The execution layer loads these frozen files and checks their hashes. It does not generate a new unstructured triangulation.

Assembly and residual evaluation use the Duffy rule with $8\times8$ Gauss–Legendre points on each triangle. Edge integration uses three Gauss–Legendre points. Smooth-solution errors use Duffy $16\times16$. Layer-error integration subdivides the integration region near the exponential layer and compares orders 12 and 16. These subdivisions do not refine the finite element mesh.

The $L^2$ and broken $H^1$ errors are measured for the resolved primal $u_h$. The broken $H^1$ error is the full norm, including its $L^2$ term. The physical hybrid energy error uses the complete triple $(u_h,\lambda_h,u_B)$, with $u_E=u_h+u_B$ in the element-interior terms and the primal–trace difference on the edges. It contains no artificial-diffusion weights.

Convergence rates are computed from unrounded errors and the actual maximum element diameter of each mesh:

$$
p=\frac{\log(E_{\mathrm{coarse}}/E_{\mathrm{fine}})}
{\log(h_{\mathrm{coarse}}/h_{\mathrm{fine}})}.
$$

The six original paper PDFs are included in `dados/figuras_artigo/` for comparison with regenerated figures.

## Reference update counts

These are the update counts reported for the ten paper cases:

| Case | Updates $N_{\rm it}$ |
|---|---:|
| `smooth_structured_n8` | 25 |
| `smooth_structured_n16` | 29 |
| `smooth_structured_n32` | 24 |
| `smooth_structured_n64` | 24 |
| `smooth_unstructured_n8` | 69 |
| `smooth_unstructured_n16` | 84 |
| `smooth_unstructured_n32` | 38 |
| `smooth_unstructured_n64` | 22 |
| `sine_structured_n40` | 41 |
| `sine_unstructured_n40` | 53 |

Each reference case contains its parameters, fields, errors, and iteration history. Platform-dependent floating-point differences can affect the last digits and the stopping step; use the recorded errors and histories to examine a comparison rather than relying only on the plots.

## How to read the implementation

```text
reproduce.py
    Select saved-data, single-case test, or full-run mode.
    |
    +-- configuracoes/artigo.json
    |       Prescribed paper parameters and ten cases.
    |
    +-- scripts/experimentos.py
    |       Load frozen meshes and configure the existing model.
    |
    +-- codigo/hybrid_p1.py
    |       Element assembly, constraints, condensation, recovery,
    |       and the residual-based artificial-diffusion coefficient.
    |
    +-- codigo/run.py
    |       Initial solve, coefficient updates, stopping, and history.
    |
    +-- codigo/measure.py, error_general.py, layer_errors.py
    |       Primal and physical hybrid energy errors.
    |
    +-- scripts/gerar_tabelas.py, gerar_figuras.py,
        verificar_reproducao.py
            Tables, figures, and comparison reports.
```

A useful reading order is: configuration, `scripts/experimentos.py`, `codigo/hybrid_p1.py`, `codigo/run.py`, then the error and post-processing modules. The public entry point and this guide are in English; existing scientific module names and source files are retained for provenance.

For a step-by-step mathematical explanation in English, read
[How the numerical implementation works](docs/NUMERICAL_METHOD.md).

Use `reproduce.py` for the paper experiments. The direct CLI in `codigo/run.py` retains historical options and defaults; the execution layer passes the final settings explicitly.

The eight core modules are recorded in `reproducibilidade/codigo_numerico_sha256.json`, and file provenance is documented in `reproducibilidade/proveniencia.json`. The advanced scripts remain in `scripts/` for individual execution and inspection. No remote repository is created or published by these commands.
