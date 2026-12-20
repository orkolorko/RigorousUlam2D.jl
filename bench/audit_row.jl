# The steps behind one row of Table 1 that test/test_records.jl does not recompute, checked against
# the records of the row (an element of `PAPER_RECORDS`):
#
#   1. the paper's formulas in exact rational and 256-bit arithmetic, from the recorded C_j and ε₁, ε₂:
#      the coarse-fine recursion (Proposition "coarsefine") with θ₁ = θ₂ = 2δ₀/ξ, each F_{n+1}
#      capped by F_n (F_1 = 1) and the F_k refined by F_{i+j} ≤ F_i F_j, Σ = Σ_{i<k} F_i/(1 − F_k) at
#      the k that makes it smallest, and the direct and swapped bounds (Proposition "l1error") with
#      θ = 2δ/ξ at depth 12.  Written here from the statements, not through the routines of
#      src/l1_error.jl: each recorded bound must be at least the value found here, and larger by less
#      than 1e-10 of it.  The recorded bounds use the C_i as they are, also those above 1; the values
#      with every C_i replaced by min(1, C_i), which the paper allows and which are smaller, are printed
#      beside them, and a recorded bound must be at least those too;
#   2. the density on the coarse grid, the vector u of the column sweep: the power iteration from its
#      block gives the stored vector, bit for bit;
#   3. SAMPLE columns of the sweep, in three groups of consecutive columns at the start, the middle
#      and the end of the grid, iterated for all the powers of the record: each maximum over the
#      sample is at most the recorded C_j, the maximum over all the columns.
#   4. the residuals ε₁, ε₂ at depth 12: one product of the operator with the stored density, from
#      the block the density record names, gives the recorded values, bit for bit;
#
# Check 3 is a sample: it does not recompute the sweep.  Nothing is written to the data directory.
#
# Env: MAP, A (rational such as 51//512), SAMPLE (24), DATADIR.
#
#   julia --project=. -t 8 bench/audit_row.jl

using RigorousUlam2D, CertifiedRecords
using IntervalArithmetic: inf, sup
using LinearAlgebra: BLAS
import Serialization

const DATADIR = expanduser(get(ENV, "DATADIR", "~/ResearchData/RigorousUlam2D_Data/data"))
const MAP = get(ENV, "MAP", "henon")
const A = (p = parse.(Int, split(get(ENV, "A", "51//512"), "//")); p[1] // p[2])
const SAMPLE = parse(Int, get(ENV, "SAMPLE", "24"))
const FINE = 12

rd(s) = s == "Inf" ? Inf : Float64(read_endpoint(s, 53), RoundUp)
wr(x) = write_endpoint(x)[1]
load(f) = Serialization.deserialize(joinpath(DATADIR, f))
failed = String[]
function check(name, ok)
    println(ok ? "  pass  " : "  FAIL  ", name); flush(stdout)
    ok || push!(failed, name)
end

e = only(filter(e -> e.map == MAP && e.a == A, PAPER_RECORDS))
t0 = time()
print(run_header(RigorousUlam2D, "bench/audit_row.jl"; map = MAP, a = A, coarse = e.coarse, fine = FINE,
                 powers = e.powers_record, densities = e.density_record, sample = SAMPLE))
println("# $(BLAS.get_num_threads()) BLAS threads")
hdr, prow = read_record(joinpath(DATADIR, e.powers_record))
sort!(prow; by = r -> parse(Int, r["j"]))
C = [rd(r["C"]) for r in prow]
M = length(C)
sys = ulam_system(MAP)
side = Rational{Int}(sup(sys.domain[1])) - Rational{Int}(inf(sys.domain[1]))
dens = last(read_record(joinpath(DATADIR, e.density_record)))
drow(d) = only(filter(r -> r["map"] == MAP && r["depth"] == string(d) && r["a"] == string(A), dens))
tr = only(filter(r -> r["powers_file"] == e.powers_record && r["densities_file"] == e.density_record &&
                      r["fine_depth"] == string(FINE), latest_transfer_rows(DATADIR)))

println("1. the formulas of the paper")
setprecision(BigFloat, 256) do
    ξ = 2A
    θ(d) = BigFloat(2 * (side // 2^d) // ξ)                     # θ_δ = 2δ/ξ
    c = [BigFloat(rd(r["C_refined"])) for r in prow]
    ε1, ε2 = BigFloat(rd(drow(FINE)["eps1"])), BigFloat(rd(drow(FINE)["eps2"]))
    function bounds(c)
        Ci(i) = i == 0 ? big(1.0) : c[i]
        F = [big(1.0), big(1.0)]                                # F[i+1] = F_i: F_0, F_1
        for n in 1:M
            s = Ci(n) * F[2] + θ(e.coarse) * F[n+1]
            for i in 0:n-1
                s += Ci(i) * θ(e.coarse) * (F[n-i] + F[n-i+1])
            end
            push!(F, min(F[n+1], s))
        end
        for k in 2:M+1, i in 1:k-1                              # F_k ≤ F_i F_{k−i}
            F[k+1] = min(F[k+1], F[i+1] * F[k-i+1])
        end
        Σ = minimum(sum(F[1:k]) / (1 - F[k+1]) for k in 1:M+1 if F[k+1] < 1)
        res = Σ * ε1 / (1 - ε2) + ε2
        return (Σ, 3 * θ(FINE) * Σ + res, 2 * θ(FINE) * Σ + res)
    end
    as_recorded, capped = bounds(c), bounds(min.(c, 1))
    for (name, col, x, y) in zip(("Σ", "direct bound", "swapped bound"), ("Sigma", "err", "err_swapped"), as_recorded, capped)
        r = BigFloat(rd(tr[col]))
        check("$name: recorded $(tr[col]), formula $(Float64(x)), with min(1, C_i) $(Float64(y))",
              0 <= r - x < 1e-10 * x && r >= y)
    end
end

println("2. the density at depth $(e.coarse)")
r = drow(e.coarse)
P = noisy_ulam_operator(sys, load(r["blockfile"]), e.coarse, A)
u = load(r["density_file"]).density
tp = @elapsed fp = ulam_fixed_point(P.info.Amul, P.n; tol = 1e-14, maxiter = 20_000)
check("power iteration, $(fp.iterations) iterations ($(round(tp; digits = 1)) s)", string(fp.iterations) == r["iterations"] && fp.v == u)
check("the sweep read this density", occursin("u = $(r["density_file"])", join(hdr, "\n")))
check("the sweep read this block", occursin("blockfile = $(r["blockfile"])", join(hdr, "\n")))

println("3. $SAMPLE columns of the sweep at depth $(e.coarse), $M powers")
g = cld(SAMPLE, 3)
tc = @elapsed for s in (1, P.n ÷ 2 + 1, P.n - g + 1)
    Cs = norms_of_powers_columns(P.info.Bmul!, P.n, M; η1 = P.info.η1, eta1A = P.info.eta1A,
                                 normP = P.normP, u, block = 1, cols = s:s+g-1)
    check("columns $s:$(s + g - 1), largest ratio to the recorded C_j $(round(maximum(Cs ./ C); digits = 4))", all(Cs .<= C))
end
println("    $(round(tc; digits = 1)) s")
P = nothing; GC.gc()

println("4. the residuals at depth $FINE")
r = drow(FINE)
tf = @elapsed begin
    Pf = noisy_ulam_operator(sys, load(r["blockfile"]), FINE, A)
    res = fixed_point_residual(Pf.info.Amul, load(r["density_file"]).density, Pf.info.η1, Pf.info.eta1A)
end
check("ε₁ = $(r["eps1"]), ε₂ = $(r["eps2"]) ($(round(tf; digits = 1)) s)", (wr(res.ε1), wr(res.ε2)) == (r["eps1"], r["eps2"]))

println(isempty(failed) ? "all checks passed" : "FAILED: $(join(failed, "; "))", " in $(round(time() - t0; digits = 1)) s")
isempty(failed) || exit(1)
