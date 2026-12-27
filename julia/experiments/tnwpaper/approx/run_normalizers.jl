#!/usr/bin/env julia
# Normalizers of the approximate trajectory for one or many families.
#
#   julia run_normalizers.jl --NK 3000 --hK 0.05 --phi 0.1 [--model oescui] [--Cphi 0.5] [--closure cap]
#   julia run_normalizers.jl --in families.csv --out normalizers.csv [--closure cap]
#
# families.csv columns: NK,hK,phi[,model,Cphi]. Output columns: the inputs and
# Wiebar, De_plat, Caebar, Debar, De0bar, Caec, phi_over_phimin, valid.
# Standard library only; the first call compiles for ~10-20 s.
include(joinpath(@__DIR__, "TnwApprox.jl")); using .TnwApprox
include(joinpath(@__DIR__, "csvio.jl"))
const COLS = ["NK", "hK", "phi", "model", "Cphi", "closure", "Wiebar", "De_plat", "Caebar", "Debar", "De0bar", "Caec", "phi_over_phimin", "valid"]
function one(NK, hK, phi, model, Cphi, closure)
    n = normalizers(UDModel(NK, hK, phi; model=model, Cphi=Cphi); closure=closure)
    Dict("NK" => NK, "hK" => hK, "phi" => phi, "model" => model, "Cphi" => Cphi, "closure" => closure,
         "Wiebar" => n.Wiebar, "De_plat" => n.De_plat, "Caebar" => n.Caebar, "Debar" => n.Debar, "De0bar" => n.De0bar,
         "Caec" => n.Caec, "phi_over_phimin" => n.phi_over_phimin, "valid" => Int(n.valid))
end
function main(args)
    closure = Symbol(getarg(args, "--closure", "cap"))
    inp = getarg(args, "--in", nothing)
    if inp === nothing
        r = one(parse(Float64, getarg(args, "--NK", "3000")), parse(Float64, getarg(args, "--hK", "0.05")),
                parse(Float64, getarg(args, "--phi", "0.1")), Symbol(getarg(args, "--model", "oescui")),
                parse(Float64, getarg(args, "--Cphi", "0.5")), closure)
        for c in COLS; println(rpad(c, 16), r[c]); end
    else
        rows = [one(parse(Float64, f["NK"]), parse(Float64, f["hK"]), parse(Float64, f["phi"]), Symbol(get(f, "model", "oescui")),
                    parse(Float64, get(f, "Cphi", "0.5")), closure) for f in read_csv(inp)]
        out = getarg(args, "--out", "normalizers.csv"); write_csv(out, COLS, rows); println("wrote ", out, " (", length(rows), " rows)")
    end
end
main(ARGS)
