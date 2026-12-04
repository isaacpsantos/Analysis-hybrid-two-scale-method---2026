# How the numerical implementation works

This guide explains the computation in English. The eight files in `codigo/`
are preserved byte for byte, including their original comments. New launchers
provide the final paper settings without changing the numerical implementation.

## 1. Problems and meshes

Both experiments solve

$$
-\varepsilon\Delta u+\boldsymbol b\cdot\nabla u+cu=f
\quad\text{in }(0,1)^2,
\qquad u=0\quad\text{on the boundary},
$$

with $\varepsilon=10^{-4}$.

- **Smooth solution:** $u=\sin(\pi x)\sin(\pi y)$,
  $\boldsymbol b=(1,1)$, $c=1$.
- **Outflow layer:** $u=q_\varepsilon(x)\sin(\pi y)$,
  $\boldsymbol b=(1,0)$, $c=0$, where

$$
q_\varepsilon(t)=t-
\frac{e^{(t-1)/\varepsilon}-e^{-1/\varepsilon}}
     {1-e^{-1/\varepsilon}}.
$$

The source terms and exact gradients are in `codigo/benchmarks.py` and
`codigo/problem_data.py`. The launchers load the saved meshes in `dados/malhas/`;
they do not reconstruct or retriangulate the meshes.

## 2. Three discrete components

`HybridP1` uses three local affine primal coefficients, one cubic bubble
coefficient and a continuous affine trace represented by shared vertex values.
The enriched field is $u_E=u_h+u_B$, with local bubble
$b_K=27\ell_1\ell_2\ell_3$.

Boundary primal coefficients and boundary trace values are constrained before
condensation. Every local occurrence of a boundary vertex is constrained,
including triangles that meet the boundary only at that vertex. The bubble
coefficient remains free. No boundary overwrite follows field recovery.

## 3. Artificial diffusion

For an affine resolved primal field,

$$
R_K(u_h)=\boldsymbol b\cdot\nabla u_h+cu_h-f,
\qquad
\xi_K(u_h)=C_\mu\mu_K
\frac{\|R_K(u_h)\|_{L^2(K)}}
     {\|\nabla u_h\|_{L^2(K)}+\tau_R}.
$$

The paper uses $C_\mu=0.5$, $\tau_R=10^{-5}$ and

$$
\mu_K=\sqrt{|K|}\quad\text{for the smooth problem},
\qquad
\mu_K=1.5\sqrt{|K|}\quad\text{for the layer problem}.
$$

The same $\xi_K$ acts in the element interior and on its interfaces. The
interface matrices retain the normal derivatives of the cubic bubble. The layer
factor applies to **every element** of the mesh.

`scripts/experimentos.py` assigns `model.mu` before calling the unchanged
iteration routine. This is an external configuration: `mu` is used only by
`HybridP1.coefficient`, not by the coefficient-independent matrix assembly.

## 4. Local condensation and global solution

`HybridP1.solve` first accounts for the prescribed primal values, eliminates the
bubble coefficient, then eliminates the free primal coefficients. Element Schur
contributions are assembled into a global trace system. The nonsymmetric sparse
system is solved by SciPy's `spsolve`. The primal and bubble fields are then
recovered locally. This is repeated at every coefficient update.

## 5. Iteration and stopping

The first linear solve uses

$$
\xi_K^0=0.5\sqrt{|K|}\,|\boldsymbol b|.
$$

This initialization is the same in both experiments. Subsequent coefficients
are updated directly from the recovered primal. The public launch configuration
sets the existing `relaxation` argument to `1.0` and `max_updates` to `100`.

The stopping test is

$$
\frac{\max_{K,i}|u_{h,K,i}^{n+1}-u_{h,K,i}^{n}|}
     {\max_{K,i}|u_{h,K,i}^{n+1}|}<10^{-4},
$$

or the update limit. A zero denominator gives zero if the numerator also
vanishes, and infinity otherwise. An initial linear solve plus $N_{\rm it}$
updates gives $N_{\rm it}+1$ linear solves. Coefficient defects and weak
residuals are saved as separate diagnostics.

## 6. Quadrature and errors

- Assembly and coefficient evaluation: Duffy-mapped Gauss--Legendre $8\times8$.
- Edge assembly: three-point Gauss--Legendre.
- Smooth errors: Duffy-mapped Gauss--Legendre $16\times16$.
- Layer errors: the original subdivided integration, compared at orders 12 and 16.

The $L^2$ and full broken $H^1$ errors refer to the resolved primal $u_h$.
The physical hybrid energy error uses the complete computed triple, including
the bubble and trace. The integration does not change the finite element mesh.

Convergence rates use unrounded errors and actual maximum element diameters:

$$
p=\frac{\log(E_{\mathrm{coarse}}/E_{\mathrm{fine}})}
        {\log(h_{\mathrm{coarse}}/h_{\mathrm{fine}})}.
$$

## 7. Saved arrays

Each `solution.npz` stores `points`, `triangles`, local primal coefficients `uh`,
bubble coefficients `ub`, nodal trace values `trace`, the coefficients used in
the final linear solve `xi`, and the recomputed coefficients `raw_xi`.
Boundary constraints and local enriched-flux constants are also included.
`history.csv` records one row per coefficient update.

The primal is discontinuous: plots use local triangle values without averaging.
The hybrid trace is plotted only on actual mesh edges. On a cut through an
unstructured mesh, trace values are shown at edge crossings.

## 8. Historical reference metadata

The historical layer files record $C_\mu=0.75$ and $\mu_K=\sqrt{|K|}$.
The final paper and launcher use the exactly equivalent product
$0.5(1.5\sqrt{|K|})=0.75\sqrt{|K|}$, with the same initialization.
Historical files also retain their original update cap of 2000. All ten saved
runs stopped after at most 84 updates, so the final cap of 100 preserves those
trajectories. The reference files are preserved; `reproducibilidade/proveniencia.json`
records their relation to the final settings explicitly.
