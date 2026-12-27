"""
    test_usyext.jl

Regression tests for the Julia USYEXT (unsteady-extension ETDRK2) solver.

Compares Julia output against MATLAB reference CSVs in
  julia/experiments/test/reference/

Reference cases:
  ref_01 : FENE-PM, constant drag, Nm=1, phi=0.03, De=1.0  (CaBER)
  ref_02 : FENE-PM, c2d2 drag,    Nm=3, phi=0.1,  De=0.1  (CaBER, multimode)
  ref_03 : FENE-PM, constant drag, Nm=1, phi=0.09, De=0.02 (CaBER, near-Bhat)

Tolerance: relative error < 0.5% on estrain-matched points of Wi, E2, etaE1, Tr1.

Run with:
  julia --project=julia julia/experiments/test/test_usyext.jl
(from repo root)
"""

using Test
import TOML

# ── Bootstrap: load all modules in dependency order ───────────────────────────
const _MODELS = joinpath(@__DIR__, "..", "..", "models")
const _INPUTS = joinpath(@__DIR__, "..", "c2d2ref", "inputs")

include(joinpath(_MODELS, "kernel", "Fene.jl"))
include(joinpath(_MODELS, "kernel", "Drag.jl"))
include(joinpath(_MODELS, "kernel", "Spectrum.jl"))
include(joinpath(_MODELS, "kernel", "CoeffsRelax.jl"))
include(joinpath(_MODELS, "kernel", "evals", "Stress.jl"))
include(joinpath(_MODELS, "kernel", "evals", "StateObs.jl"))
include(joinpath(_MODELS, "kernel", "flows", "UsyextFlows.jl"))
include(joinpath(_MODELS, "numerics", "UsyextIntegrator.jl"))
include(joinpath(_MODELS, "front_end", "UsyextRunContext.jl"))
include(joinpath(_MODELS, "kernel", "Params.jl"))

using .Fene
using .Drag
using .Spectrum
using .CoeffsRelax
using .Stress
using .StateObs
using .UsyextFlows
using .UsyextIntegrator
using .UsyextRunContext

# ── Helpers ───────────────────────────────────────────────────────────────────

"""Load reference CSV, return (header, numeric_matrix, status_vector)."""
function _load_ref_csv(path::AbstractString)
    lines = readlines(path)
    hdr   = split(lines[1], ',')
    n_num = length(hdr) - 1     # last column is status (string)
    data  = zeros(length(lines)-1, n_num)
    status = String[]
    for (i, line) in enumerate(lines[2:end])
        parts = split(line, ',')
        for j in 1:n_num
            v = strip(parts[j])
            data[i, j] = (v == "NaN" || v == "NaN") ? NaN : parse(Float64, v)
        end
        push!(status, strip(parts[end]))
    end
    return hdr, data, status
end

function _col(hdr, name)
    idx = findfirst(==(name), hdr)
    idx !== nothing || error("Column '$name' not found in $hdr")
    return idx
end

function _relerr(a, b)
    denom = max(abs(b), 1e-30)
    return abs(a - b) / denom
end

const REF_DIR  = joinpath(@__DIR__, "reference")
const TOML_DIR = _INPUTS

# ── Unit tests: UsyextFlows ───────────────────────────────────────────────────

@testset "UsyextFlows" begin
    @testset "ConstantWiFlow" begin
        flow = ConstantWiFlow(1.0, 2.5, (-0.5, -0.5, 1.0))
        fs   = eval_flow(flow, 0.0, 0.0, 0.0)
        @test fs.Wi ≈ 2.5
        @test fs.De ≈ 1.0
        @test isnan(fs.R)
    end

    @testset "CaberFlow equilibrium IC" begin
        # At strain=0, N1_p=0: psi=0, X=Xv, Wi = (1/3)*(2Xv-1)*De
        De    = 1.0
        flow  = CaberFlow(De, (-0.5, -0.5, 1.0), 1.0, 1.0; x_closure=:standard)   # phi, U_1 (K̃=φU_1=1)
        fs    = eval_flow(flow, 0.0, 0.0, 0.0)
        @test fs.R   ≈ 1.0 atol=1e-15
        @test fs.psi ≈ 0.0 atol=1e-15
        @test fs.X   ≈ 0.7127 atol=1e-15
        @test fs.Wi  ≈ (1/3)*(2*0.7127-1)*De atol=1e-12
    end

    @testset "CaberFlow R decay" begin
        flow = CaberFlow(1.0, (-0.5, -0.5, 1.0), 1.0, 0.0; x_closure=:standard)   # phi, U_1 (K̃=0)
        for ε in [0.0, 1.0, 2.0, 5.0]
            fs = eval_flow(flow, 0.0, ε, 0.0)
            @test fs.R ≈ exp(-0.5*ε) atol=1e-14
        end
    end

    @testset "CaberInertialFlow (Oh-primary, 2026-06-12 pivot)" begin
        XR  = 0.5115
        H_R = sqrt(8*(2*XR - 1))

        # Pure solvent (N1_p = 0): Wi₀ = H_R·De_R at R = 1, any Oh
        for (De_R, Oh) in [(1.0, 0.005), (10.0, 0.05), (0.3, 0.005)]
            flow = CaberInertialFlow(De_R, (-0.5, -0.5, 1.0), 0.1, Oh, 0.325; XR=XR, x_closure=:standard)
            fs   = eval_flow(flow, 0.0, 0.0, 0.0)
            @test fs.Wi ≈ H_R * De_R rtol=1e-12
            @test fs.De ≈ De_R
        end

        # Pure-solvent power law: Wi ∝ R^{-3/2}  (β = 2/3)
        flow = CaberInertialFlow(1.0, (-0.5, -0.5, 1.0), 0.1, 0.005, 0.325; XR=XR, x_closure=:standard)
        fs1  = eval_flow(flow, 0.0, 1.0, 0.0)
        fs2  = eval_flow(flow, 0.0, 3.0, 0.0)
        @test log(fs2.Wi/fs1.Wi) / log(fs2.R/fs1.R) ≈ -1.5 atol=1e-12

        # Device locus: K̃ = φ·Oh·U_1/De_R  (U_R_eff ∝ 1/De_R across a sweep)
        phi = 0.5; Oh = 0.05; U_1 = 0.325
        for De_R in [0.1, 1.0, 10.0]
            flow = CaberInertialFlow(De_R, (-0.5, -0.5, 1.0), phi, Oh, U_1; XR=XR, x_closure=:standard)
            fs   = eval_flow(flow, 0.0, 1.0, -2.0)
            @test fs.K_til ≈ phi * Oh * U_1 / De_R rtol=1e-14
        end

        # Polymer term reduces driving (N1_p < 0 in extension)
        flow = CaberInertialFlow(1.0, (-0.5, -0.5, 1.0), 0.5, 0.05, 0.325; XR=XR, x_closure=:standard)
        fs0  = eval_flow(flow, 0.0, 2.0, 0.0)
        fsN  = eval_flow(flow, 0.0, 2.0, -1.0)
        @test fsN.Wi < fs0.Wi

        # Oh = 0: degenerate no-arrest (Keller–Miksis) limit — polymer term
        # vanishes identically; no divide-by-zero
        flow0 = CaberInertialFlow(1.0, (-0.5, -0.5, 1.0), 0.5, 0.0, 0.325; XR=XR, x_closure=:standard)
        fsA   = eval_flow(flow0, 0.0, 2.0, 0.0)
        fsB   = eval_flow(flow0, 0.0, 2.0, -1e6)
        @test fsA.Wi ≈ fsB.Wi rtol=1e-14   # N1_p has no effect at Oh=0
        @test fsB.K_til == 0.0
        @test isfinite(fsB.Wi)

        # U_R-equivalence: Oh = U_R·De_R/U_1 reproduces a given old-style U_R
        U_R_old = 0.01; De_R = 10.0
        Oh_eq   = U_R_old * De_R / U_1
        flowOh  = CaberInertialFlow(De_R, (-0.5, -0.5, 1.0), phi, Oh_eq, U_1; XR=XR, x_closure=:standard)
        fs      = eval_flow(flowOh, 0.0, 1.5, -3.0)
        @test fs.K_til ≈ phi * U_R_old rtol=1e-14
    end
end

# ── Integration test helper ───────────────────────────────────────────────────

"""
Run USYEXT solver for the given TOML and compare to a reference CSV.

Matching: reference rows are matched to Julia trajectory by closest estrain.
Only rows within 0.1% of the sample spacing are compared.
"""
function _run_and_compare(toml_path, ref_csv_path; rtol=0.005, verbose=false)

    ctx, flow, plan, tol = load_usyext_context(toml_path; x_closure = "standard")   # MATLAB references: X_e = 3/2

    traj = integrate_usyext(ctx, flow, plan, tol)
    @test length(traj) >= 2

    hdr, ref_data, ref_status = _load_ref_csv(ref_csv_path)

    cIdx   = _col(hdr, "idx")
    cStrain = _col(hdr, "estrain")
    cWi    = _col(hdr, "Wi")
    cE2    = _col(hdr, "E2")
    cetaE  = _col(hdr, "etaE1")
    cTr    = _col(hdr, "Tr1")

    n_ref  = size(ref_data, 1)
    n_jl   = length(traj)

    max_err_Wi   = 0.0
    max_err_E2   = 0.0
    max_err_etaE = 0.0
    max_err_Tr   = 0.0
    n_compared   = 0

    # Match ref rows to Julia traj by estrain proximity
    jl_strains = [pt.estrain for pt in traj]

    for i in 1:n_ref
        ref_row    = ref_data[i, :]
        ref_strain = ref_row[cStrain]

        # Find closest Julia point
        dists = abs.(jl_strains .- ref_strain)
        j_best = argmin(dists)
        if dists[j_best] > 1e-6 * (1.0 + ref_strain)
            continue   # no close match; skip this ref row
        end

        pt = traj[j_best]

        # Skip equilibrium row (τ all zero, etaE=0)
        if i == 1
            @test abs(pt.estrain) < 1e-10
            continue
        end

        n_compared += 1

        err_Wi   = _relerr(pt.Wi,    ref_row[cWi])
        err_E2   = _relerr(pt.E2,    ref_row[cE2])
        err_etaE = isnan(ref_row[cetaE]) ? 0.0 : _relerr(pt.etaE1, ref_row[cetaE])
        err_Tr   = isnan(ref_row[cTr])   ? 0.0 : _relerr(pt.Tr1,   ref_row[cTr])

        max_err_Wi   = max(max_err_Wi,   err_Wi)
        max_err_E2   = max(max_err_E2,   err_E2)
        max_err_etaE = max(max_err_etaE, err_etaE)
        max_err_Tr   = max(max_err_Tr,   err_Tr)

        err_Wi   < rtol || @warn "Wi   mismatch i=$i ε=$(ref_strain): Julia=$(pt.Wi)    ref=$(ref_row[cWi])    err=$err_Wi"
        err_E2   < rtol || @warn "E2   mismatch i=$i ε=$(ref_strain): Julia=$(pt.E2)    ref=$(ref_row[cE2])    err=$err_E2"
        err_etaE < rtol || @warn "etaE mismatch i=$i ε=$(ref_strain): Julia=$(pt.etaE1) ref=$(ref_row[cetaE])  err=$err_etaE"
        err_Tr   < rtol || @warn "Tr1  mismatch i=$i ε=$(ref_strain): Julia=$(pt.Tr1)   ref=$(ref_row[cTr])   err=$err_Tr"

        @test err_Wi   < rtol
        @test err_E2   < rtol
        @test err_etaE < rtol
        @test err_Tr   < rtol
    end

    return (n_pts=n_jl, n_ref=n_ref, n_cmp=n_compared,
            max_err_Wi=max_err_Wi, max_err_etaE=max_err_etaE)
end

# ── ref_01: FENE-PM, constant drag, Nm=1, phi=0.03, De=1.0 ───────────────────

@testset "usyext_ref_01 (FENE-PM, constant, Nm=1, phi=0.03, De=1.0)" begin
    toml = joinpath(TOML_DIR, "usyext_ref_01.toml")
    ref  = joinpath(REF_DIR,  "usyext_ref_01_summary.csv")
    isfile(toml) || @test_skip "TOML not found: $toml"
    isfile(ref)  || @test_skip "Reference CSV not found: $ref"
    isfile(toml) && isfile(ref) && begin
        result = _run_and_compare(toml, ref; rtol=0.005)
        @test result.n_pts  >= 10
        @test result.n_cmp  >= 10
        println("  ref_01: $(result.n_pts) pts, $(result.n_cmp) compared, " *
                "max Wi err=$(result.max_err_Wi), max etaE err=$(result.max_err_etaE)")
    end
end

# ── ref_02: FENE-PM, c2d2 drag, Nm=3, phi=0.1, De=0.1 ───────────────────────

@testset "usyext_ref_02 (FENE-PM, c2d2, Nm=3, phi=0.1, De=0.1)" begin
    toml = joinpath(TOML_DIR, "usyext_ref_02.toml")
    ref  = joinpath(REF_DIR,  "usyext_ref_02_summary.csv")
    isfile(toml) || @test_skip "TOML not found: $toml"
    isfile(ref)  || @test_skip "Reference CSV not found: $ref"
    isfile(toml) && isfile(ref) && begin
        result = _run_and_compare(toml, ref; rtol=0.005)
        @test result.n_pts  >= 10
        @test result.n_cmp  >= 10
        println("  ref_02: $(result.n_pts) pts, $(result.n_cmp) compared, " *
                "max Wi err=$(result.max_err_Wi), max etaE err=$(result.max_err_etaE)")
    end
end

# ── ref_03: FENE-PM, constant drag, Nm=1, phi=0.09, De=0.02 ─────────────────

@testset "usyext_ref_03 (FENE-PM, constant, Nm=1, phi=0.09, De=0.02)" begin
    toml = joinpath(TOML_DIR, "usyext_ref_03.toml")
    ref  = joinpath(REF_DIR,  "usyext_ref_03_summary.csv")
    isfile(toml) || @test_skip "TOML not found: $toml"
    isfile(ref)  || @test_skip "Reference CSV not found: $ref"
    isfile(toml) && isfile(ref) && begin
        result = _run_and_compare(toml, ref; rtol=0.005)
        @test result.n_pts  >= 10
        @test result.n_cmp  >= 10
        println("  ref_03: $(result.n_pts) pts, $(result.n_cmp) compared, " *
                "max Wi err=$(result.max_err_Wi), max etaE err=$(result.max_err_etaE)")
    end
end

# ── load_usyext_context: `phi` keyword alias of `phi_kw` (v1.1.1) ───────────

@testset "load_usyext_context phi keyword alias" begin
    toml_path = joinpath(_INPUTS, "usyext_ref_01.toml")   # file has phi = 0.03
    ctx_file, _, _, _ = load_usyext_context(toml_path)
    ctx_kw,   _, _, _ = load_usyext_context(toml_path; phi_kw = 0.5)
    ctx_phi,  _, _, _ = load_usyext_context(toml_path; phi = 0.5)
    ctx_both, _, _, _ = load_usyext_context(toml_path; phi = 0.5, phi_kw = 0.5)

    # c k_BT is proportional to φ, so the override is visible on the context
    @test ctx_kw.ckBT  == ctx_phi.ckBT
    @test ctx_both.ckBT == ctx_phi.ckBT
    @test ctx_phi.ckBT ≈ ctx_file.ckBT * (0.5 / 0.03)
    # one keyword alone still behaves as before
    @test ctx_kw.ckBT != ctx_file.ckBT
    # the two spellings must agree when both are given
    @test_throws ErrorException load_usyext_context(toml_path; phi = 0.5, phi_kw = 0.2)
end

# ── phi1phi2 cancellation regression ─────────────────────────────────────────
#
# Regression for the Taylor-threshold backport (2026-05-12).
# Old threshold was 1e-6; the direct formulas (exp(z)-1)/z and (exp(z)-1-z)/z²
# lose ~8 significant digits to cancellation for |z| in (1e-6, 1e-2).
# New threshold is 1e-2 with a 5-term Taylor series, safe to ~z⁵ truncation
# error ≈ 10⁻¹² at z=1e-2.
#
# Test at z = 1e-4 (in the previously unsafe gap) and z = 1e-2 (at boundary).
# Reference: 6-term Taylor is accurate to ~z⁶ ≈ 10⁻²⁴ — well below Float64 eps.

@testset "phi1phi2 cancellation-safe Taylor (threshold=1e-2)" begin
    # 6-term Taylor reference (truncation error O(z^6) < 10^-24 for z ≤ 1e-2)
    function phi1_taylor6(z)
        1.0 + z*(0.5 + z*(1.0/6.0 + z*(1.0/24.0 + z*(1.0/120.0 + z/720.0))))
    end
    function phi2_taylor6(z)
        0.5 + z*(1.0/6.0 + z*(1.0/24.0 + z*(1.0/120.0 + z*(1.0/720.0 + z/5040.0))))
    end

    # At z = 1e-4: old threshold (1e-6) would use direct formula → ~8 digits lost
    # New threshold (1e-2) uses Taylor → accurate to eps
    z_small = 1e-4
    p1, p2 = UsyextIntegrator._phi1phi2(fill(z_small, 1, 1))
    @test abs(p1[1] - phi1_taylor6(z_small)) < 1e-14   # near-machine precision
    @test abs(p2[1] - phi2_taylor6(z_small)) < 1e-14

    # At z = -1e-4 (negative argument, also in the gap)
    z_neg = -1e-4
    p1n, p2n = UsyextIntegrator._phi1phi2(fill(z_neg, 1, 1))
    @test abs(p1n[1] - phi1_taylor6(z_neg)) < 1e-14
    @test abs(p2n[1] - phi2_taylor6(z_neg)) < 1e-14

    # At z = 5e-3 (safely inside Taylor region; z^5/720 ≈ 9e-18 truncation error)
    z_bnd = 5e-3
    p1b, p2b = UsyextIntegrator._phi1phi2(fill(z_bnd, 1, 1))
    @test abs(p1b[1] - phi1_taylor6(z_bnd)) < 1e-14
    @test abs(p2b[1] - phi2_taylor6(z_bnd)) < 1e-14

    # At z = 0.5 (well above threshold — direct formula; accurate by construction)
    z_large = 0.5
    p1l, p2l = UsyextIntegrator._phi1phi2(fill(z_large, 1, 1))
    phi1_exact = (exp(z_large) - 1.0) / z_large
    phi2_exact = (exp(z_large) - 1.0 - z_large) / (z_large * z_large)
    @test abs(p1l[1] - phi1_exact) < 1e-14
    @test abs(p2l[1] - phi2_exact) < 1e-14
end

# ── Semenov energy cap (x_closure = "semenov", 2026-11-16) ────────────────────

# Single-mode uniaxial state m = 3M = diag(m_r, m_r, m_z)
_Muni(mz, mr) = reshape([mr/3, mr/3, mz/3], 1, 3)

# fp from the kernel's own FENE evaluation for a diagonal Nm×3 M
function _fp_of(model, M)
    Nm  = size(M, 1)
    trM = [M[p,1] + M[p,2] + M[p,3] for p in 1:Nm]
    model isa Hookean && return ones(Nm)
    model isa FenePME && return eval_fene(model, Float64[], sum(_rouse_weights_test(Nm) .* trM)).fp
    model isa FenePM  && return eval_fene(model, [sum(trM)/Nm], 0.0).fp
    return eval_fene(model, trM, 0.0).fp
end
_rouse_weights_test(Nm) = UsyextRunContext._rouse_weights(Nm)

@testset "fene_free_energy: 2 M ∂ΔA/∂M = 3 f M − 1 (stress identity)" begin
    NK = 400.0
    M3 = [0.9  0.05 0.07;  0.12 0.3  0.31;  0.2  0.33 0.36]   # Nm = 3, xx yy zz
    M3 = [M3[p, i] * (p == 1 ? (i == 3 ? 40.0 : 0.5) : 1.0) for p in 1:3, i in 1:3]
    cases = [("Hookean Nm=2", Hookean(2),                      M3[1:2, :]),
             ("FENE-PME Nm=1", build_fene_model(:fenepme, 1, 1.0, NK), _Muni(60.0, 0.4)),
             ("FENE-PM Nm=1",  build_fene_model(:fenepm,  1, 1.0, NK), _Muni(60.0, 0.4)),
             ("FENE-PM Nm=3",  build_fene_model(:fenepm,  3, 1.0, NK/3), M3),
             ("FENE-P Nm=3",   build_fene_model(:fenep,   3, 1.0, NK/3), M3)]
    for (name, model, M) in cases
        @testset "$name" begin
            fp = _fp_of(model, M)
            Meq = fill(1/3, size(M))
            @test abs(fene_free_energy(model, Meq)) < 1e-12
            for p in axes(M, 1), i in 1:3
                h  = 1e-6 * M[p, i]
                Mp = copy(M); Mp[p, i] += h
                Mm = copy(M); Mm[p, i] -= h
                dA = (fene_free_energy(model, Mp) - fene_free_energy(model, Mm)) / (2h)
                @test 2 * M[p, i] * dA ≈ 3 * fp[p] * M[p, i] - 1 rtol=1e-6 atol=1e-7
            end
        end
    end
    # FENE-PME has no consistent free energy for Nm > 1: refused, not approximated
    pme3 = build_fene_model(:fenepme, 3, 1.0, NK)
    @test !has_free_energy(pme3)
    @test_throws ArgumentError fene_free_energy(pme3, fill(1/3, 3, 3))
end

@testset "semenov_psistar limits" begin
    psistar_of(model, mz, mr) = begin
        M  = _Muni(mz, mr)
        S  = 3 * _fp_of(model, M)[1] * (M[1,3] - M[1,1])     # = −N1_p
        semenov_psistar(S, fene_free_energy(model, M))
    end
    # Hookean limit: stretched chain far from the pole → ψ* → 2
    big = build_fene_model(:fenepme, 1, 1.0, 1e9)
    for mz in (1e4, 1e5)
        @test abs(psistar_of(big, mz, 1/sqrt(mz)) - 2.0) < 1e-3
    end
    @test abs(psistar_of(Hookean(1), 1e5, 1/sqrt(1e5)) - 2.0) < 1e-3
    # Full extension: E² → N_K → ψ* → 1
    NK  = 3000.0
    pme = build_fene_model(:fenepme, 1, 1.0, NK)
    mr  = 1e-3
    mz  = 3NK * (1 - 1e-7) - 2mr                         # tr M = E² = N_K(1 − 1e-7)
    @test abs(psistar_of(pme, mz, mr) - 1.0) < 1e-3
    # Equilibrium: S → 0 gives ψ* → 1 (ΔA is quadratic in the stretch, S linear)
    @test semenov_psistar(0.0, 0.0) == 1.0
    @test abs(psistar_of(pme, 1 + 2e-4, 1 - 1e-4) - 1.0) < 1e-4
    # ψ* rises monotonically from 1 towards 2 along an affine stretch, then falls back to 1
    vals = [psistar_of(pme, m, 1/sqrt(m)) for m in (1.01, 2.0, 10.0, 100.0, 1000.0)]
    @test all(1.0 .< vals .< 2.0)
    @test issorted(vals[1:4])
end

@testset "energy-capped switch reduces to the standard one at ψ* = 2" begin
    for (X0, N1, R) in ((0.7127, -3.0, 0.4), (0.5115, -0.2, 0.9), (0.7127, -80.0, 0.05))
        a = UsyextFlows._x_switch(X0, 1.5, 0.3, 0.1, N1, R)
        b = UsyextFlows._x_switch_cap(X0, 2.0, 0.3, 0.1, N1, R)
        @test a[1] == b[1]
        @test a[2] ≈ b[2] rtol=1e-15
    end
    # Cap: ψ never exceeds ψ*, and X reaches X* = (1+ψ*)/2 there
    psi, X = UsyextFlows._x_switch_cap(0.7127, 1.3, 1.0, 1.0, -100.0, 1.0)
    @test psi == 1.3
    @test X ≈ 1.15 rtol=1e-15
    # eval_flow with the cap needs ψ*
    fl = CaberFlow(1.0, (-0.5, -0.5, 1.0), 0.1, 0.3)
    @test fl.x_closure === :semenov
    @test uses_energy_cap(fl)
    @test_throws ErrorException eval_flow(fl, 0.0, 1.0, -2.0)
    @test eval_flow(fl, 0.0, 1.0, -2.0, 1.4).psistar == 1.4
    fi = CaberInertialFlow(1.0, (-0.5, -0.5, 1.0), 0.1, 0.5, 0.3)
    @test fi.x_closure === :semenov
    @test eval_flow(fi, 0.0, 1.0, -2.0, 1.4).psistar == 1.4
    @test !uses_energy_cap(CaberFlow(1.0, (-0.5, -0.5, 1.0), 0.1, 0.3; x_closure=:standard))
    @test parse_x_closure("Semenov") === :semenov
    @test parse_x_closure("standard") === :standard
    @test_throws ErrorException parse_x_closure("energy")
end

# Onset (Wi max with the largest drop into the next Wi min) and elastic point (that min),
# the rule of the Python reference. The onset strain is refined by a parabola through
# 3 samples; Wi_e is the sampled minimum (the elastic point is a kink, so a parabola overshoots).
function _onset_elastic(eps, Wi)
    n = length(Wi)
    imax = [i for i in 2:n-1 if Wi[i] > Wi[i-1] && Wi[i] >= Wi[i+1]]
    imin = [i for i in 2:n-1 if Wi[i] < Wi[i-1] && Wi[i] <= Wi[i+1]]
    best = (0.0, 0, 0)
    for i in imax
        j = findfirst(>(i), imin); j === nothing && continue
        drop = Wi[i] / Wi[imin[j]]
        drop > best[1] && (best = (drop, i, imin[j]))
    end
    vertex(i) = begin
        x = eps[i-1:i+1] .- eps[i]; y = Wi[i-1:i+1]
        A = [x.^2 x ones(3)]; a, b, c = A \ y
        (eps[i] - b/(2a), c - b^2/(4a))
    end
    return vertex(best[2])[1], Wi[best[3]]              # eps_onset, Wi_e
end

function _f2_toml(De, xc)
    path = tempname() * ".toml"
    write(path, """
    [polymer]
    NK = 3000
    Nm = 1
    hK_star = 0.05
    [concentration]
    phi = 0.1
    [model]
    fe_model = "fenepme"
    drag_model = "c2d2"
    spectrum_model = "auto"
    drag_interp = "OESCUI"
    p_phi = 2.0
    q_oes = 0.25
    [flow]
    kind = "caber"
    De = $De
    x_closure = "$xc"
    [limits]
    max_frac_stretch_sq = 0.985
    [integration]
    independent = "strain"
    strain_max = 60.0
    rtol = 1e-8
    atol = 1e-10
    dstrain_max = 1e-2
    [output]
    sample_mode = "strain_grid"
    dstrain_out = 0.01
    """)
    return path
end

@testset "Semenov cap vs Python reference (F2: OESCUI, NK 3000, h*K 0.05, φ 0.1)" begin
    # Reference: an independent Python implementation (radial frozen) and its evolving-radial replica,
    # extrema refined by a parabola (docs/validation/2026-11-16_semenov_cap/py_ref2.py).
    rows = [split(l, ',') for l in readlines(joinpath(REF_DIR, "semenov_cap_python_ref.csv"))[2:end]]
    ref(De, xc, rad) = only(filter(r -> parse(Float64, r[1]) == De && r[2] == xc && r[3] == rad, rows))
    for De in (13.75, 34.38), xc in ("standard", "semenov")
        @testset "De0 = $De, $xc" begin
            ctx, flow, plan, tol = load_usyext_context(_f2_toml(De, xc))
            @test flow.x_closure === Symbol(xc)
            traj = integrate_usyext(ctx, flow, plan, tol)
            eps  = [p.estrain for p in traj];  Wi = [p.Wi for p in traj]
            es, Wie = _onset_elastic(eps, Wi)
            Deon = De * exp(es / 2)
            r = ref(De, xc, "evolving")          # the code evolves the radial component
            println("  F2 De0=$De $xc: De_on = $Deon (py $(r[4])), Wi_e = $Wie (py $(r[5]))")
            @test Deon ≈ parse(Float64, r[4]) rtol=5e-4
            @test Wie  ≈ parse(Float64, r[5]) rtol=1.5e-3
            # ψ ≤ ψ* everywhere; ψ* inside (1, 2): the clamp in semenov_psistar is not reached
            ps = [p.psistar for p in traj[2:end]]
            @test all(p.psi <= p.psistar for p in traj)
            xc == "semenov" && @test all(1.0 .< ps .< 2.0)
            xc == "standard" && @test all(ps .== 2.0)
        end
    end
end

@testset "load_usyext_context: x_closure" begin
    toml = joinpath(_INPUTS, "usyext_ref_01.toml")          # no x_closure key → default
    _, fl, _, _ = load_usyext_context(toml)
    @test fl.x_closure === :semenov
    _, fl, _, _ = load_usyext_context(toml; x_closure = "standard")
    @test fl.x_closure === :standard
    @test_throws ErrorException load_usyext_context(toml; x_closure = "bogus")
    # FENE-PME with Nm > 1 has no free energy: the cap is refused at load time
    path = tempname() * ".toml"
    write(path, replace(read(_f2_toml(13.75, "semenov"), String), "Nm = 1" => "Nm = 3"))
    @test_throws ErrorException load_usyext_context(path)
    write(path, replace(read(_f2_toml(13.75, "standard"), String), "Nm = 1" => "Nm = 3"))
    @test load_usyext_context(path)[2].x_closure === :standard
end

println("\nAll USYEXT tests complete.")

# ── U_∞ = 0.325/2 with default C_φ = 0.5: the CaBER stress balance is that of (0.325, 1) ──

@testset "CaBER stress prefactor: default C_phi, and the legacy U_R override" begin
    ref_toml = joinpath(_INPUTS, "usyext_ref_01.toml")
    ctx0, _, _, _ = load_usyext_context(ref_toml)
    # rewrite the reference input with another flow section and an optional C_phi
    function load_with(; flow, C_phi = nothing)
        d = TOML.parsefile(ref_toml)
        d["flow"] = flow
        C_phi === nothing || (d["model"]["C_phi"] = C_phi)
        mktemp() do path, io
            TOML.print(io, d); close(io); load_usyext_context(path)
        end
    end
    caber = Dict("kind" => "caber", "De" => 1.0)
    ctx, f, _, _ = load_with(flow = caber)
    d = TOML.parsefile(ref_toml); hK = Float64(d["polymer"]["hK_star"]); NK = Float64(d["polymer"]["NK"])
    phi = 0.03
    nd  = get(d["model"], "draining_model", "partialdraining") == "nondraining"
    r   = nd ? 1.0 : drag_draining_ratio(hK, NK) / drag_draining_ratio(hK, Inf)
    U1_old = 0.325 * r * eval_drag(ctx.kernel.drag_lut, 1.0)          # old convention, C_φ = 1
    @test f.U_1 ≈ U1_old / 2 rtol=1e-10
    @test f.phi * f.U_1 ≈ phi * U1_old rtol=1e-10                      # K̃ unchanged
    _, f1, _, _ = load_with(flow = caber, C_phi = 1.0)
    @test f1.phi * f1.U_1 ≈ f.phi * f.U_1 / 2 rtol=1e-14               # explicit C_φ is used as given

    # legacy [flow] U_R: the number means what it always did, K̃ = φ U_R without a C_phi in the file
    UR = 0.004
    _, g, _, _ = load_with(flow = Dict("kind" => "caber_inertial", "De" => 2.0, "U_R" => UR))
    @test g.phi * g.Oh * g.U_1 / g.De_R ≈ phi * UR rtol=1e-14
    @test g.Oh ≈ UR * 2.0 / U1_old rtol=1e-10
end
