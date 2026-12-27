#!/usr/bin/env julia
# Regression test of the Julia port against the paper's Python scripts
# (reference values in data/approx_reference.csv).
#   julia test_approx.jl            -> prints each comparison; exits 1 if any differs by more than the tolerance
# Tolerances: normalizers 1% (the plateau root grid differs: 500 here, 300 in the reference script),
# h*_K 2% (interpolation between grid points of h*_K).
# Then h*_K of experimental points with a measured U1 (data/hsk_exptl_reference.csv): 1%,
# on the same grid of h*_K as that script; an empty h_ext means that the script finds no root.
include(joinpath(@__DIR__, "TnwApprox.jl")); using .TnwApprox
include(joinpath(@__DIR__, "csvio.jl"))
using Printf
function main()
    R = read_csv(joinpath(@__DIR__, "data", "approx_reference.csv")); nfail = 0; worst = 0.0
    cache = Dict{Any,Any}(); N = Dict{Any,Any}()
    for r in R
        NK, hK, phi, Cphi = (parse(Float64, r[k]) for k in ("NK", "hK", "phi", "Cphi"))
        model, cl = Symbol(r["model"]), Symbol(r["closure"]); ref = parse(Float64, r["value"])
        if r["kind"] == "norm"
            k = (NK, hK, phi, model, Cphi, cl)
            haskey(N, k) || (N[k] = normalizers(UDModel(NK, hK, phi; model=model, Cphi=Cphi); closure=cl))
            v = getproperty(N[k], Symbol(r["key"])); tol = 0.01
        else
            kv = Dict(split(s, '=')[1] => parse(Float64, split(s, '=')[2]) for s in split(r["key"], ';'))
            v = extract_hsk(NK, phi, kv["Wi_e"], kv["De_on"]; closure=cl, model=model, cache=cache).hK; tol = 0.02
        end
        err = abs(v/ref - 1); worst = max(worst, err); ok = err <= tol; ok || (nfail += 1)
        @printf("%-4s %-7s %-5s NK %6.0f hK %.3f phi %.4f  %-16s julia %-12.6g ref %-12.6g  %5.2f%%  %s\n",
                r["kind"], r["model"], r["closure"], NK, hK, phi, first(r["key"], 16), v, ref, 100err, ok ? "ok" : "FAIL")
    end
    X = read_csv(joinpath(@__DIR__, "data", "hsk_exptl_reference.csv")); hg = TnwApprox.logspace(0.001, 1.0, 61)
    for r in X
        NK, phi, Cphi, U1, W, D = (parse(Float64, r[k]) for k in ("NK", "phi", "cphi", "U1", "Wi_e", "De_on"))
        v = extract_hsk(NK, phi, W, D; model=Symbol(r["model"]), Cphi=Cphi, U1=U1, hgrid=hg).hK
        ref = isempty(r["h_ext"]) ? NaN : parse(Float64, r["h_ext"])
        err = isnan(ref) && isnan(v) ? 0.0 : abs(v/ref - 1); worst = max(worst, err); ok = err <= 0.01; ok || (nfail += 1)
        @printf("expt %-7s %-26s phi %.4f  h*_K julia %-10.5g ref %-10.5g  %5.2f%%  %s\n", r["model"], r["sample"], phi, v, ref, 100err, ok ? "ok" : "FAIL")
    end
    @printf("\n%d comparisons, %d outside tolerance, worst %.2f%%\n", length(R) + length(X), nfail, 100worst)
    exit(nfail == 0 ? 0 : 1)
end
main()
