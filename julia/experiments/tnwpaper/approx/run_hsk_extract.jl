#!/usr/bin/env julia
# h*_K from measured elastic points, one row per sample/run.
#
#   julia run_hsk_extract.jl --in measurements.csv --out hsk.csv [--closure cap] [--model oescui] [--curves curves.csv]
#                             [--hmin 0.003] [--nh 46]
#
# measurements.csv columns: id,NK,phi,Wi_e,De_on[,Cphi][,U1]  (De_on = De0 R0/R_on, the onset Deborah number).
# U1 = λ1 k_BT/(η_s R_eo^3) from the measured λ1 (experiments); without the column, or where it is empty, the model's value.
# h*_K is searched on nh log-spaced values from hmin to 1 (the paper's experiments: --hmin 0.001 --nh 61).
# Output: id, NK, phi, Wi_e, De_on, Ca_e, hK (NaN if no root), n_roots, all roots (';'-separated).
# --curves also writes Ca_e,pred(h*_K)/Ca_e for every row.
include(joinpath(@__DIR__, "TnwApprox.jl")); using .TnwApprox
include(joinpath(@__DIR__, "csvio.jl"))
function main(args)
    cl = Symbol(getarg(args, "--closure", "cap")); model = Symbol(getarg(args, "--model", "oescui"))
    hg = TnwApprox.logspace(parse(Float64, getarg(args, "--hmin", "0.003")), 1.0, parse(Int, getarg(args, "--nh", "46")))
    rows = Dict{String,Any}[]; crv = Dict{String,Any}[]; cache = Dict{Any,Any}()
    for r in read_csv(getarg(args, "--in", "measurements.csv"))
        NK, phi, W, D = (parse(Float64, r[k]) for k in ("NK", "phi", "Wi_e", "De_on"))
        u = get(r, "U1", ""); U1 = isempty(u) ? nothing : parse(Float64, u)
        e = extract_hsk(NK, phi, W, D; closure=cl, model=model, Cphi=parse(Float64, get(r, "Cphi", "0.5")), U1=U1, hgrid=hg, cache=cache)
        push!(rows, Dict("id" => r["id"], "NK" => NK, "phi" => phi, "Wi_e" => W, "De_on" => D, "Ca_e" => e.Ca_meas,
                         "hK" => e.hK, "n_roots" => length(e.roots), "roots" => join(round.(e.roots; sigdigits=5), ';')))
        for (h, c) in zip(e.hgrid, e.Ca_pred); push!(crv, Dict("id" => r["id"], "hK" => h, "ratio" => c/e.Ca_meas)); end
        println(rpad(r["id"], 40), " h*_K = ", round(e.hK; sigdigits=4), length(e.roots) > 1 ? "  (several roots)" : "")
    end
    out = getarg(args, "--out", "hsk.csv")
    write_csv(out, ["id", "NK", "phi", "Wi_e", "De_on", "Ca_e", "hK", "n_roots", "roots"], rows)
    c = getarg(args, "--curves", nothing); c === nothing || write_csv(c, ["id", "hK", "ratio"], crv)
    println("wrote ", out)
end
main(ARGS)
