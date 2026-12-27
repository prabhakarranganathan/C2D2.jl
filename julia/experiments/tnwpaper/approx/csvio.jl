# Minimal CSV helpers (standard library only), shared by the approx scripts.
"""Read a CSV with a header into a Vector of Dict{String,String}."""
function read_csv(path)
    L = [l for l in readlines(path) if !isempty(strip(l)) && !startswith(strip(l), "#")]
    h = strip.(split(L[1], ',')); [Dict(zip(h, strip.(split(l, ',')))) for l in L[2:end]]
end
"""Write rows (Vector of NamedTuple or Dict) with the given column order."""
function write_csv(path, cols::Vector{String}, rows)
    open(path, "w") do io
        println(io, join(cols, ','))
        for r in rows
            println(io, join([string(r isa AbstractDict ? r[c] : getproperty(r, Symbol(c))) for c in cols], ','))
        end
    end
end
getarg(args, key, default) = (i = findfirst(==(key), args); i === nothing ? default : args[i+1])
