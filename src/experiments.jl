"""
The named stages the drivers in `bench/` are thin over, and the names of the files they write:
the noisy Ulam operator of a map of `maps.jl` at one depth and one noise amplitude, read from a
block of `bench/tree_deepen.jl`; and the file names, which carry the script, the parameters,
the commit (for the records of `CertifiedRecords`) and the host.
"""

export ulam_system, block_file, record_file, grid_constants, noisy_ulam_operator,
    record_column_sweep, header_param, summarise_column_sweep

using CertifiedRecords: open_record, append_record, write_endpoint, read_record, read_endpoint, recorded_keys, run_header, file_sha256

"""
    ulam_system(name; kwargs...) -> (; name, F, domain, area)

`henon_system`, `lorenz_system` or `metzger_lorenz_system` by name (`"henon"`, `"lorenz"`, or
`"mlorenz_rho<p>-<q>"` for `metzger_lorenz_system` with `ρ = p//q`), with `kwargs` passed on.
"""
function ulam_system(name::AbstractString; kwargs...)
    name == "henon" && return henon_system(; kwargs...)
    name == "lorenz" && return lorenz_system(; kwargs...)
    m = match(r"^mlorenz_rho([0-9]+)-([0-9]+)$", name)
    m === nothing && throw(ArgumentError("unknown map $name: henon, lorenz or mlorenz_rho<p>-<q>"))
    ρ = parse(Int, m.captures[1]) // parse(Int, m.captures[2])
    return metzger_lorenz_system(; ρ, kwargs...)
end

"""
    block_file(dir, map, depth; level = 14, bisect = 30, xinv = true, d1 = 12, host = gethostname())

The block `L_lo, U` written by `bench/tree_deepen.jl` for `map` at `depth`:
`dir/tree_deepen.<map>_d<depth>_level<level>_area<bisect>[_xinv]_t<d1>.<host>.jls`.
"""
block_file(dir::AbstractString, map::AbstractString, depth::Int; level::Int = 14, bisect::Int = 30,
           xinv::Bool = true, d1::Int = 12, host::AbstractString = gethostname()) =
    joinpath(dir, "tree_deepen.$(map)_d$(depth)_level$(level)_area$(bisect)$(xinv ? "_xinv" : "")_t$(d1).$host.jls")

"""
    record_file(dir, prefix, mod; host = gethostname()) -> path

`dir/<prefix>.<commit>.<host>.tsv`, `<commit>` the short hash of the package `mod`: the name
under which a driver writes a record of `CertifiedRecords` and under which `latest_record`
finds it.
"""
function record_file(dir::AbstractString, prefix::AbstractString, mod::Module; host::AbstractString = gethostname())
    commit = try readchomp(`git -C $(pkgdir(mod)) rev-parse --short HEAD`) catch; "unknown" end
    return joinpath(dir, "$prefix.$commit.$host.tsv")
end

# The names of record_file hold `a<p>-<q>`, which readers and the published dataset rely on, and the
# host name as gethostname() gives it; both may have a hyphen, which the default check of
# CertifiedRecords.open_record refuses.
_open_record(file, header, columns) = open_record(file, header, columns; dataverse_safe = false)

"""
    grid_constants(sys, depth, a) -> (; k, h, var12ρ, area)

For the map `sys` on the grid of depth `depth` and the uniform noise on `[-a, a]²`: `k = 2^depth`
cells a side, the side `h` of a cell (a dyadic fraction, exact), `var₁₂(ρ_ξ) = var₁(ρ_ξ) + var₂(ρ_ξ) = 2/a`
(computed in the paper) rounded upward, and the area of the domain.
"""
function grid_constants(sys, depth::Int, a::Rational)
    Float64(a) == a || throw(ArgumentError("a = $a is not a double"))
    side = sup(sys.domain[1]) - inf(sys.domain[1])    # 1 or 2, exact
    k = 2^depth
    h = side / k
    return (; k, h, var12ρ = div_up(2.0 * denominator(a), Float64(numerator(a))),
            area = side * side)
end

"""
    noisy_ulam_operator(sys, blk, depth, a) -> (; info, n, k, h, var12ρ, area, N, normP)

The noisy Ulam operator `P_h = π N_ξ π L π` of the map `sys` (`ulam_system`) on the grid of
depth `depth`, from a block `blk` of `bench/tree_deepen.jl` (`L_lo ≤ L ≤ L_lo + U`, indexed as
`build_uniform_partition`, permuted here to `grid_order`), with `N_ξ` the Ulam-projected uniform
noise on `[-a, a]²`, periodic, `a` a dyadic rational: `noisy_operator` of `L_lo, U` and
`SquareNoise`; with the constants of `grid_constants` and `normP ≥ ‖L_lo + U‖₁ ≥ ‖P_h‖₁`, upward.
"""
function noisy_ulam_operator(sys, blk, depth::Int, a::Rational)
    g = grid_constants(sys, depth, a)
    perm = grid_order(sys.domain, depth)
    L_lo, U = blk.L_lo[perm, perm], blk.U[perm, perm]
    N = SquareNoise(sys.domain, depth, Float64(a); bc = :periodic, slots = Threads.nthreads())
    info = noisy_operator(L_lo, U, N)
    normP = _max_colsum_up(dropzeros!(add_up.(L_lo, U)))           # ≥ ‖L‖₁ ≥ ‖P_h‖₁, ‖N‖₁ ≤ 1
    return (; info, n = size(L_lo, 1), g..., N, normP)
end

"""
    record_column_sweep(powers, summary, map, depth, a, C, header, environment, seconds; h, var12ρ, n)

What `bench/l1_mixing.jl` and `bench/l1_mixing_merge.jl` record of a whole column sweep: the
bounds `C[j] ≥ ‖P_h^j|_{V_h}‖₁`, refined by submultiplicativity, in the record `powers`
(columns `j`, `C`, `C_refined`, `bits`, exact doubles), and one row of the record `summary`:
`sigma_from_norms` of the refined bounds, the a priori defect `(3h/2) var₁₂(ρ_ξ)`
(`defect_apriori`) and `Σ_V` times it.  The two paths are the driver's, named by `record_file`
when the run starts, and `header` is the `run_header` of that start: a commit read at the end of
a long run would name whatever the checkout had moved to meanwhile.  Returns the
`sigma_from_norms` result, or `nothing` when no bound is below 1.
"""
function record_column_sweep(powers::AbstractString, summary::AbstractString, map, depth, a::Rational,
                             C::Vector{Float64}, header, environment, seconds; h, var12ρ, n)
    M = length(C)
    Cr = refine_norms_of_powers(C, M)
    _open_record(powers, header * "# environment = $environment\n", ["j", "C", "C_refined", "bits"])
    for j in 1:M
        append_record(powers, [j, write_endpoint(C[j])[1], write_endpoint(Cr[j])[1], 53])
    end
    return _append_sweep_summary(summary, header, map, depth, a, n, powers, Cr, seconds, environment; h, var12ρ)
end

# the summary row of a sweep whose refined bounds are Cr: sigma_from_norms, the defect and Σ_V times it
function _append_sweep_summary(summary, header, map, depth, a::Rational, n, powers, Cr, seconds, environment; h, var12ρ)
    s = any(<(1), Cr) ? sigma_from_norms(Cr) : nothing
    defect = defect_apriori(h, var12ρ)
    err = s === nothing ? Inf : mul_up(s.V, defect)
    _open_record(summary, header,
        ["map", "depth", "a", "n", "M", "powers_file", "Sigma_grid", "Sigma_V", "k", "defect", "err_apriori",
         "seconds", "environment"])
    append_record(summary, [map, depth, a, n, length(Cr), basename(powers),
        s === nothing ? "Inf" : write_endpoint(s.grid)[1], s === nothing ? "Inf" : write_endpoint(s.V)[1],
        s === nothing ? 0 : s.k, write_endpoint(defect)[1], err === Inf ? "Inf" : write_endpoint(err)[1],
        seconds isa Real ? round(seconds; digits = 1) : seconds, environment])
    return s
end

"""
    header_param(header_lines, key) -> String

The value of `key` in the parameter lines `# k = v, k = v, …` of a record's header (as
`run_header` writes them, and `read_record` returns them); an error if it is absent.
"""
function header_param(hdr, key::AbstractString)
    lines = [lstrip(l, ['#', ' ']) for l in hdr if occursin(" = ", l)]
    m = match(Regex("(?:^|, )" * key * " = ([^,]+)"), join(lines, ", "))
    m === nothing && error("no $key in the header")
    return String(strip(m.captures[1]))
end

"""
    summarise_column_sweep(powers; datadir, script) -> sigma_from_norms result or nothing

The summary row of a column sweep, rebuilt from its record of bounds `powers` alone, for a sweep
whose summary row was not written (the summary record of its run could not be opened, being
an annexed read-only file).  The map, depth, amplitude, `n` and the environment are read from the
header of `powers`, and its refined bounds are checked to be `refine_norms_of_powers` of its
`C_j`, bit for bit; the row is appended to `datadir/l1_mixing.<commit>.<host>.tsv` of this
package's commit, under a header naming this script and `powers`, with `seconds` written
`unknown` (it was not recorded with the bounds).  A configuration already summarised in that
record is not written again.
"""
function summarise_column_sweep(powers::AbstractString; datadir::AbstractString,
                                 script::AbstractString = "bench/l1_mixing_summary.jl")
    hdr, rows = read_record(powers)
    map = header_param(hdr, "map"); depth = parse(Int, header_param(hdr, "depth"))
    ps = parse.(Int, split(header_param(hdr, "a"), "//")); a = ps[1] // ps[2]
    n = parse(Int, header_param(hdr, "n")); environment = header_param(hdr, "environment")
    rows = sort(rows; by = r -> parse(Int, r["j"]))
    rd(s) = Float64(read_endpoint(s, 53), RoundUp)
    C = [rd(r["C"]) for r in rows]; Cr = [rd(r["C_refined"]) for r in rows]
    refine_norms_of_powers(C, length(C)) == Cr || error("$powers: C_refined is not refine_norms_of_powers of C")
    summary = record_file(datadir, "l1_mixing", RigorousUlam2D)
    (map, string(depth), string(a)) in recorded_keys(summary, "map", "depth", "a") && return nothing
    g = grid_constants(ulam_system(map), depth, a)
    header = run_header(RigorousUlam2D, script; powers = basename(powers))
    return _append_sweep_summary(summary, header, map, depth, a, n, powers, Cr, "unknown", environment;
                                 h = g.h, var12ρ = g.var12ρ)
end
