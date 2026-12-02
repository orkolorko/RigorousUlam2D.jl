# The summary row of a column sweep (bench/l1_mixing.jl), rebuilt from its record of bounds alone:
# for a sweep whose summary row was not written, the summary record of its run being an annexed,
# read-only file when the sweep ended.  See `summarise_column_sweep`.
#
# Env: POWERS (the file name of the record of bounds, in the data directory).
# Record: ~/ResearchData/RigorousUlam2D_Data/data/l1_mixing.<commit>.<host>.tsv, one row.
#
#   julia --project=. bench/l1_mixing_summary.jl

using RigorousUlam2D
datadir = expanduser(get(ENV, "DATADIR", "~/ResearchData/RigorousUlam2D_Data/data"))
s = summarise_column_sweep(joinpath(datadir, ENV["POWERS"]); datadir)
println(s === nothing ? "already summarised, or no bound below 1" : "Σ_grid ≤ $(s.grid) at k = $(s.k), Σ_V ≤ $(s.V)")
