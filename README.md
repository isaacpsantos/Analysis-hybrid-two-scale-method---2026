# Hybrid two-scale finite element experiments

Python code, meshes, and saved results for the two experiments in the article.

## Experiments

Both problems use $\Omega=(0,1)^2$ and structured and unstructured triangular meshes.

| Experiment | Mesh levels | Velocity $\boldsymbol b$ | Reaction $c$ |
|---|---|---|---|
| Smooth manufactured solution, $u=\sin(\pi x)\sin(\pi y)$ | $n=8,16,32,64$ in each family | $(1,1)$ | $1$ |
| Manufactured outflow layer, $u=q_\varepsilon(x)\sin(\pi y)$ | $n=40$ in each family | $(1,0)$ | $0$ |

Here $q_\varepsilon(x)=x-[\exp((x-1)/\varepsilon)-\exp(-1/\varepsilon)]/[1-\exp(-1/\varepsilon)]$.

## Final paper parameters

| Parameter | Value |
|---|---|
| Physical diffusivity $\varepsilon$ | $10^{-4}$ |
| $C_\mu$ | $0.5$ |
| $\mu_K$, smooth problem | $\sqrt{\lvert K\rvert}$ |
| $\mu_K$, outflow-layer problem | $\tfrac32\sqrt{\lvert K\rvert}$ on every element |
| Penalty $\sigma_0$ | $36$ |
| Residual regularization $\tau_R$ | $10^{-5}$ |
| Coefficient update | $\xi_K^{n+1}=\xi_K(u_h^n)$ |
| Initial coefficient | $\xi_K^0=0.5\sqrt{\lvert K\rvert}\,\lvert\boldsymbol b\rvert$ |
| Stopping rule | Relative maximum nodal primal increment below $10^{-4}$, or 100 updates |

The method uses a discontinuous $P_1$ primal, one cubic bubble per triangle, and a continuous $P_1$ trace. Dirichlet values are imposed on the primal and trace before local condensation. The same artificial diffusivity is used in the element interiors and on the interfaces.

Assembly and residual evaluation use Duffy $8\times8$ quadrature; edge integration uses three Gauss points. Error integration uses Duffy $16\times16$ for the smooth problem and layer-adapted orders 12 and 16 for the outflow layer. The $L^2$ and broken $H^1$ errors refer to the primal; the physical hybrid energy error uses the complete enriched triple.

## Run

Use **Python 3.12**. Download the repository through **Code > Download ZIP**, extract it, and open a terminal in the extracted folder. Use `python3` instead of `python` if required by your system.

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Linux/macOS: `source .venv/bin/activate`. Windows PowerShell: `.venv\Scripts\Activate.ps1`.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate the tables and figures from the included saved results:

```bash
python reproduce.py
```

Recalculate all ten cases of the two experiments and generate their tables and figures:

```bash
python reproduce.py --run
```

For a first numerical test, run `python reproduce.py --test` (smooth problem, structured $8\times8$ mesh).

Outputs are written to `outputs/`. All required meshes and reference results are included. The prescribed settings are in `configuracoes/artigo.json`.
