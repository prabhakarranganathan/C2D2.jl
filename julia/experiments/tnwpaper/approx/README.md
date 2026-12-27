# Approximate trajectories, normalizers and h\*_K extraction (Thin-n-Win)

This folder holds the code that turns the C2D2 model into the closed-form quantities used in the
Thin-n-Win paper: the approximate capillary-thinning trajectory of the single-mode dumbbell, the
normalizers built from it, the master curve of the elastocapillary diagram, and the extraction of
the hydrodynamic-interaction (HI) parameter h\*_K from a measured elastic point. The elastic point is the
minimum of the Weissenberg number after the onset of elastocapillary thinning; "onset" is the preceding
maximum.

Everything runs on the Julia standard library. The drag of the C2D2 schemes comes from the kernel
file `julia/models/kernel/Drag.jl`, so the drag here is exactly that of the full solver.

## Files

| file | what it does |
|---|---|
| `TnwApprox.jl` | module: uniaxial dumbbell, steady and EC curves, Semenov energy cap, VC curve, plateau rule, corner calculator, normalizers, master curve, h\*_K extraction, approximate trajectories |
| `run_normalizers.jl` | normalizers for one family (command-line values) or many (CSV) |
| `run_approx_trajectory.jl` | the plateau and corner approximate trajectories of one family, as CSV |
| `run_hsk_extract.jl` | h\*_K for a table of measured elastic points |
| `test_approx.jl` | regression test against the paper's Python scripts |
| `csvio.jl` | small CSV helpers |
| `data/U1_dilute.csv` | dilute U1 = λ1 k_BT/(η_s R_eo³) of the C2D2 chain against (N_K, h\*_K), λ1 the relaxation time of the conformation tensor (0.325/2 in the non-draining limit). `phibar` is an overlap ratio φ read at the default C_φ |
| `data/master_fits.csv` | master-curve parameters (m, q) per closure and model |
| `data/approx_reference.csv` | reference values for `test_approx.jl` |
| `data/hsk_exptl_reference.csv` | experimental elastic points with a measured U1, and the paper's h\*_K (`h_ext`; empty: no root), for `test_approx.jl` |
| `examples/` | example inputs and the outputs of the commands below |

## Quick start

From this folder:

```bash
julia test_approx.jl                                                   # regression test against the paper's scripts
julia run_normalizers.jl --NK 3000 --hK 0.05 --phi 0.1                 # one family, printed
julia run_normalizers.jl --in examples/families.csv --out normalizers.csv
julia run_approx_trajectory.jl --NK 3000 --hK 0.05 --phi 0.3 --out approx_phi0p3
julia run_hsk_extract.jl --in examples/measurements_1d.csv --out hsk.csv --curves hsk_curves.csv
```

Options common to the scripts: `--model oescui|barecui|fenep` (shielded blob, bare blob, constant
drag; default `oescui`), `--Cphi` (overlap constant, default 0.5; the drag sees φ and the stress
sees φ/C_φ), and `--closure cap|lin2|lin1|xv|xe` (end-plate closure: Semenov energy cap, the paper's
default; the linear closure with a fixed cap ψ\* = 2, i.e. X_e = 3/2; ψ\* = 1, X_e = 1; a constant X = X_v;
a constant X = 3/2). ψ\* is the paper's ψ_ec. With a fixed cap only φ/ψ\* enters the 0-D stress terms;
a constant X = X0 is the fixed cap ψ\* = 2X0 - 1 run at H0 = (2X0 - 1)/3, so X = X_v is ψ\* = 0.43 and
X = 3/2 is the same with De scaled by H0/H_v = 4.7. All fixed-cap closures use the master curve fitted
to the ψ\* = 2 runs.

## Inputs and outputs

**Normalizers** (`run_normalizers.jl`). Input: N_K, h\*_K, φ (= c/c\*), model, C_φ. Output columns:

- `Wiebar` plateau elastic-point Weissenberg number (plateau rule);
- `De_plat`, `Caebar` the plateau onset Deborah number and Ca_e-bar = Wiebar/De_plat;
- `Debar` the corner onset Deborah number (calculator), `De0bar` the matching initial De0;
- `Caec` = 1.5 Wiebar/Debar, Ca_e at the corner, the ordinate normalizer of the master plot;
- `phi_over_phimin` = (φ/C_φ) U1 N_K^(3/4), and `valid` (1 if ≥ 0.97 and both normalizers exist).

A run at De0 is inside the range where the normalizers apply if, in addition, its predicted onset
stretch is M_on/N_K ≤ 0.34 (`TnwApprox.theta_on_pred`).

**Approximate trajectories** (`run_approx_trajectory.jl`). `<out>_curves.csv` holds the paths in the
(Wi, M) plane (`plateau`, `corner`) and the reconstructed neck radius R(t) (`*_vc`, `*_ec`; R in units
of R0, t in viscocapillary times η_s R0/γ); `<out>_points.csv` the predicted onset, landing and elastic
points, and for the corner the start (Wi0 = H_v De0-bar) and the effective initial Weissenberg number Wi_a.

**h\*_K extraction** (`run_hsk_extract.jl`). Input columns `id, NK, phi, Wi_e, De_on[, Cphi][, U1]`, with
De_on = De0 R0/R_on the onset Deborah number of the run or experiment. For each row the predicted
Ca_e,pred(h\*_K) = Ca_e,c F(De_on/De-bar) is computed on 46 values of h\*_K between 0.003 and 1 (`--hmin`,
`--nh`; the paper's experiments use `--hmin 0.001 --nh 61`), and h\*_K is where it equals the measured Ca_e = Wi_e/De_on. All roots are reported; in the 1-D tests of
the paper every run had exactly one. `--curves` writes Ca_e,pred/Ca_e against h\*_K for every row.

For experiments, give the column `U1`, the stress prefactor computed from the **measured** relaxation time:

    U1 = λ1 k_BT / (η_s R_eo³),    R_eo = b_K N_K^(1/2)

with λ1 the same time as in Wi_e and De_on, η_s the solvent viscosity and b_K the Kuhn length. The stress
concentration is then U1 φ/C_φ = c k_BT λ1/η_s, independent of h\*_K, and an error of λ1 enters De_on, Wi_e
and the stress together. This is what the paper does for all experimental samples. Without the column, or
where a cell is empty, U1 is the model's own value at each h\*_K, as for the one-dimensional simulations.
Because a measured U1 does not contain the constant U_∞, C_φ is then the measured overlap constant as it stands.

Where the onset law of the calculator would put the onset below the equilibrium stretch (φ ≳ 1.5) the
onset is set to M = 1.

## Provenance

Ported in December 2026 from the Python scripts used while writing the paper, which are not in this
repository. `data/approx_reference.csv` and `data/hsk_exptl_reference.csv` were written by those scripts, and
`test_approx.jl` checks this port against them. The experimental points come from the published
measurements listed in [`../data/README.md`](../data/README.md); please cite the original papers.
The code was written with AI assistance and checked against those references and against the
computed trajectories of the 0-D solver.
