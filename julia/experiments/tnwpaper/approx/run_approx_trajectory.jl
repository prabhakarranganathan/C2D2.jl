#!/usr/bin/env julia
# Approximate trajectories: the plateau (zero-De0 limit) and the corner.
#
#   julia run_approx_trajectory.jl --NK 3000 --hK 0.05 --phi 0.3 [--model oescui] [--Cphi 0.5] [--closure cap] [--out approx_traj]
#
# Writes <out>_curves.csv (kind, x, y: Wi-M paths "plateau"/"corner", R(t) parts "plateau_vc", "plateau_ec",
# "corner_vc", "corner_ec") and <out>_points.csv (predicted onset, landing, elastic point, corner start/origin).
include(joinpath(@__DIR__, "TnwApprox.jl")); using .TnwApprox
include(joinpath(@__DIR__, "csvio.jl"))
function main(args)
    d = UDModel(parse(Float64, getarg(args, "--NK", "3000")), parse(Float64, getarg(args, "--hK", "0.05")),
                parse(Float64, getarg(args, "--phi", "0.3")); model=Symbol(getarg(args, "--model", "oescui")),
                Cphi=parse(Float64, getarg(args, "--Cphi", "0.5")))
    cl = Symbol(getarg(args, "--closure", "cap")); out = getarg(args, "--out", "approx_traj")
    P = plateau_trajectory(d; closure=cl); C = corner_trajectory(d; closure=cl)
    curves = Dict{String,Any}[]; pts = Dict{String,Any}[]
    add(kind, x, y) = for (a, b) in zip(x, y); push!(curves, Dict("kind" => kind, "x" => a, "y" => b)); end
    pt(kind, xy) = push!(pts, Dict("kind" => kind, "x" => xy[1], "y" => xy[2]))
    if P !== nothing
        add("plateau", P.Wi, P.M); add("plateau_vc", P.t_vc, P.R_vc); add("plateau_ec", P.t_ec, P.R_ec)
        pt("plateau_onset", P.onset); pt("plateau_landing", P.landing); pt("plateau_elastic", P.elastic)
        println("plateau: Wi_on ", round(P.onset[1]; sigdigits=4), "  De_on ", round(P.De_on; sigdigits=4),
                "  Wi_e-bar ", round(P.elastic[1]; sigdigits=4), "  Ca_e-bar ", round(P.Caebar; sigdigits=4))
    end
    if C !== nothing
        add("corner", C.Wi, C.M); add("corner_vc", C.t_vc, C.R_vc); add("corner_ec", C.t_ec, C.R_ec)
        pt("corner_start", C.start); pt("corner_origin", C.origin); pt("corner_onset", C.onset); pt("corner_landing", C.landing)
        println("corner:  De0-bar ", round(C.De0bar; sigdigits=4), "  De-bar (onset) ", round(C.Debar; sigdigits=4),
                "  Wi_on ", round(C.onset[1]; sigdigits=4))
    end
    write_csv(out * "_curves.csv", ["kind", "x", "y"], curves); write_csv(out * "_points.csv", ["kind", "x", "y"], pts)
    println("wrote ", out, "_curves.csv and ", out, "_points.csv")
end
main(ARGS)
