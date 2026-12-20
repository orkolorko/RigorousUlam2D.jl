# Audits

The commits named here are those before the history was rewritten on 2026-11-27 to remove four
PDFs; `docs/commit-map.txt` gives the new hash of each (the code is unchanged).

One entry per audit that passed: the commit audited, the date, what was checked, against what,
and how. A change to audited code says in its commit message whether the entry still holds.
Failures are listed under the audit that found them and are not passes.

## 2026-11-23, at ae95e23: the chain behind the L¹ column sweep

By reading the code against the statements below, on nighthawk. Dependencies at
RigorousInvariantMeasures 87aed84, RigorousPseudospectra 268225c, BallArithmetic 19c6924.

Passed:

- `norms_of_powers_columns` (`src/spectral_analysis.jl`): for `v ∈ V_h` and any `u`,
  `P^j v = Σ_i v_i (P^j e_i − u)`, so `max_i ‖P^j e_i − u‖₁ ≥ ‖P^j|_{V_h}‖₁`; every column is
  iterated; `|x − u|`, the sums and the maxima are rounded upward; the error recursion
  `ε_j = η₁‖x_{j−1}‖₁ + η₁ᴬ + ‖P‖₁ ε_{j−1}` is the one for `x_j − P^j e_i`. Since ca2a2c3 the
  maxima are merged under a lock; the depth 6 C_j of the stored records are reproduced bit for
  bit (Lorenz 77/256, Hénon 13/256).
- `noisy_operator` (`src/noisy_operator.jl`), the ℓ¹ model `η1`: with `L_lo ≤ L ≤ L_lo + U`,
  `E = max(L̂ − L_lo, L_lo + U − L̂)` upward, `γ_w` the a priori bound of the sparse product and
  `γ_N` that of the noise, `fl(N fl(L̂x)) − NLx` splits into the rounding of `N`, `N` applied to
  the rounding of `L̂x`, and `N(L̂ − L)x`, which gives
  `(‖E‖₁ + ‖L̂‖₁(γ_w + γ_N(1 + γ_w)))‖x‖₁ + η₁ᴬ` with `‖N‖₁ ≤ 1`. The value of `γ_N` is taken
  from the docstring of `UlamProjectedUniformKernel` in RigorousInvariantMeasures, whose code
  was not audited here.
- `ulam_matrices`, `_read_cell!`, `_area`, `_windows!`, `_range_in`, `_cell_range`,
  `_down`, `_up` (`src/transition_graph.jl`), periodic boundary condition only: the masses
  placed exactly are dyadic and summed exactly; the enclosed fractions are intersected with
  `1 − Σ(others)` and `[0, 1]`, their lower ends summed downward into `L_lo`, their upper ends
  upward, and `U = (lo + uhi) − L_lo` upward; TwoSum gives the directed sums; a window with
  interval endpoints is read between the inner and the outer window.
- `fibred_area` (`src/transition_graph.jl`), after ae95e23: the three stages and the cut at
  `xinv`, given the hypotheses of its docstring (monotone fibres, `xinv` enclosing every
  crossing in the piece).
- `var(ρ_ξ) = 2/a` (`bench/*.jl`): the variation of the paper (§ "The space of functions of
  bounded variation") of `ξ⁻² 1_{[-ξ/2, ξ/2]²}` is `4/ξ` (lem:square_variation), and `ξ = 2a`;
  the value is the same for the Euclidean and the coordinatewise norm of the test field, so it
  does not depend on which one Theorem D is proved for.
- `fixed_point_residual`, `fixed_point_distance`, `sigma_from_norms` (`src/l1_error.jl`):
  against the derivations in the file docstring; `v ≥ 0` is checked since ae95e23, and holds
  for every stored stationary density.

Failed or not auditable:

- The blocks `tree_deepen.*` and `tree_stream.*` in `~/ResearchData/RigorousUlam2D_Data` were
  made by drivers `tree_deepen.jl` and `tree_stream.jl` that are in no commit and on no machine
  (nighthawk, ibis, albatross searched). The maps `F`, the enclosure method, and the `xcomp`,
  `yof`, `yint` and `xinv` passed to `fibred_area` for them cannot be checked.
- `_cut!` before ae95e23 started the last gap at `sup(C2)` after sorting the crossing
  enclosures, which is wrong when `C2` lies inside `C1`; shown on a test case with a lower end
  above the true fraction. Whether the stored `xinv` blocks met that case depends on the lost
  driver's `xinv`; with the single-branch inverses of the tests in `test_transition_graph.jl`
  and grid lines at `x = 0` it does not arise.

Not audited: `UlamTree`, `refine!`, `_children!`, `_targets!`, `_descend!` (the candidate
lists), the reflecting boundary condition, the code of `UlamProjectedUniformKernel`, and the
coarse-fine transfer, which is not yet committed.

## 2026-11-25, at 5876bb9: the rounding of every bound routine

By reading each routine and by tests against 256-bit evaluations (test/test_l1_error.jl,
"rounding: …", "swapped_error against BigFloat", "the constants against BigFloat"), on nighthawk.
RigorousInvariantMeasures at ceae111, CertifiedRecords at 26bd9a4.

Passed, every operation in the direction that keeps a bound:

- `grid_constants` (`src/experiments.jl`): `h` exact (a dyadic side over `2^d`); `var(ρ_ξ) = 2q/p`
  by `div_up` with `2q` exact.  `noisy_ulam_operator`: `normP` by `_max_colsum_up` of
  `add_up.(L_lo, U)`.
- `defect_apriori` `(3h/2) var(ρ_ξ)`, `mul_up`; `coarse_fine_norms`: `(h/2) var(ρ_ξ)` with `h/2`
  exact and `mul_up`, inputs converted to doubles upward, the recursion of RigorousInvariantMeasures
  `norms_of_powers_recursive_noise(a, b, C)` in `⊕₊`, `⊗₊`, and its extension
  `refine_norms_of_powers` in `⊗₊`; checked against the recursion in BigFloat.
- `sigma_from_norms`: the partial sums upward, `1 − C_k` downward as `−sub_up(C_k, 1)`, the
  quotient upward, a bound given above double precision converted upward (this was a
  conversion to nearest before this commit); checked against BigFloat.
- `fixed_point_residual` (`|·|` by `_absdiff_up`, sums `add_up`, `Σf̃` both ways),
  `fixed_point_distance` and `swapped_error` (`1 − ε₂` downward, quotients and sums upward, the
  mass term `ε₂`); checked against BigFloat.
- `grid_variation` (since renamed `coordinate_variations`, returning `var₁` and `var₂` apart): edge
  differences and their sums upward, divided by `h` upward; checked against
  BigFloat.
- `norms_of_powers_columns`: as in the entry above.
- The records: bounds written by `write_endpoint` (the shortest decimal of the double, exact) and
  read back by `read_endpoint` at 53 bits, converted upward in `l1_transfer` and
  `l1_mixing_merge`.

Not covered by this entry: `noisy_operator`'s `η` and `epsA` (the ℓ² model, used by the spectral
routines and not by the L¹ chain), and the code of RigorousInvariantMeasures and BallArithmetic
beyond the two routines named.

## 2026-11-25: the variations renamed after the notation of the paper

`Var` is the isotropic variation and `var₁`, `var₂` the variations in the coordinate directions;
the code computes only the latter. `grid_variation` (which returned `var₁ + var₂`) is now
`coordinate_variations`, returning `(; var1, var2)`; `noise_variation` is now
`noise_coordinate_variations` (each `2/ξ_i`, with `ξ_i` taken downward from the ends of the box,
where `diam` had been used, which rounds the width up and so the variation down) and
`noise_var12`, their sum upward; `varρ` is `var12ρ` throughout the L¹ chain, and the
stationary_density record has columns `var1f`, `var2f` for `varf`. Checked by reading and by the
tests of test/test_l1_error.jl and test/test_spectral_analysis.jl against the edge sums, against
256-bit sums, and on functions of one coordinate alone (whose other variation is 0). The values
the L¹ chain used are unchanged: `var₁₂(ρ_ξ) = 2/a` was already computed from `a`.

## 2026-11-27, at 5e19fc5: the publication cleanup leaves the certified numbers unchanged

On nighthawk (128 cores; runs on 4 to 32 Julia threads).  The cleanup (2b4d0df to 5e19fc5) removed
the API the paper does not use, moved three private helpers of RigorousPseudospectra
(`_stencil_width`, `_max_colsum_up`, `_eta_stored`, src/operator.jl at 283c1b2) into
`src/noisy_operator.jl`, and moved the bodies of the drivers tree_deepen, stationary_density,
l1_mixing and l1_transfer into the package (`src/stages.jl`).  Checked by comparison, bit for bit:

Passed:

- `noisy_ulam_operator` (`w`, `colL`, `colE`, `γN`, `η1`, `eta1A`, `normP`) and
  `norms_of_powers_columns` (the 150 `C_j` of every column sweep) and `refine_norms_of_powers`,
  against the eight records `l1_mixing.<map>_d6_a<p>-<q>.nighthawk.jls` of 2026-11-16 (b1f7625,
  Hénon and Lorenz-like, a = 77/256, 51/256, 51/512, 13/256), recomputed whole from their blocks
  and densities: equal as doubles (test/test_records.jl, second testset, 24 tests).
- The drivers before and after the move into stages: bench/tree_deepen.jl (Lorenz-like, depths
  2 to 7, level 8, 12 bisections), stationary_density.jl (depths 6 and 7, a = 3/8), l1_mixing.jl
  (depth 6, 40 powers) and l1_transfer.jl (to depth 7), run into empty data directories at 96d8bf0
  and at 5e19fc5: every column of every record up to `seconds` and `environment` is the same
  string, and the blocks (`L_lo`, `U`, graph) and densities written are equal.

Not covered: the records of the paper's table (on ibis and albatross; test/test_records.jl, first
testset, recomputes their cheap parts and has not yet been run there), the column sweeps at depths
8 and 9, and the trees at depth 12.  The entries above still hold for the code they name: the
operations of the audited routines are unchanged.

## 2026-11-27, at 70dd5b0 (after the history rewrite): the records of Table 1, recomputed on ibis

`test/test_records.jl` in a fresh clone on ibis (32 cores, load about 34 from a running sweep;
4 Julia threads, 16 BLAS threads), against the records in ~/ResearchData/RigorousUlam2D_Data/data
there; log `logs/test_records.70dd5b0.ibis.log`.  Every comparison is of strings, the shortest
decimal of each double, so bit for bit.

Passed, 154 tests over the nine rows of Table 1 (`PAPER_RECORDS`, the records of
figures.sources.2a75ede.ibis.txt; old hashes, see docs/commit-map.txt):

- the refined `C_j` of each column sweep from its `C_j` (`refine_norms_of_powers`), and `Σ_grid`,
  `Σ_V`, `k` of its l1_mixing summary row (`sigma_from_norms`);
- the latest l1_transfer row of each (map, coarse depth, a, fine depth) from that sweep
  (`latest_transfer_rows`): the defect `3θ_h`, `Σ`, `k`, the a priori bound, `‖f̃ − f_h‖₁`, the direct
  and the swapped bound (`coarse_fine_norms`, `transfer_bounds`), and the same at depth 12 through
  `recertify_from_records`;
- `η₁`, `η₁ᴬ` and the bound on `‖P_h‖₁` of `noisy_ulam_operator` on the block each sweep read,
  against its header, and the block's SHA-256 where the header has one;
- the density of the coarsest depth of each density record (8, or 10 for Lorenz-like a = 13/256),
  recomputed from its block: the iterations, the density itself, `ε₁`, `ε₂`, and `var₁`, `var₂`
  where the record has them.

Passed also, 24 tests: the eight depth-6 sweeps of 2026-11-16, recomputed whole (as in the entry
above, now on ibis).  And the three examples of docs/literate in `MODE=records` on ibis print the
nine rows of figures.table_bounds.d0b864a.ibis.tex with every digit equal, each "(as recorded)"
(run by Isaia, 2026-11-27).

Not covered: the column sweeps at depths 8 and 9 and the depth-12 densities, which were not
recomputed; the rows of l1_transfer that later runs replaced (those of d78ed9d and d0b430a), which
the current code does not reproduce and the paper does not read.

## 2026-12-01, at 52303aa: the records of the paper's table recomputed at the release code

On ibis (32 cores, load about 34; Julia 1.13.4, 8 Julia threads, 16 BLAS threads with OpenBLAS
ConsistentFPCSR, its rounding check passed), `julia --project=. -t 8 test/test_records.jl` at
52303aa (main before v0.1.0, whose src/ is that of the release), 282 s wall clock with
precompilation.  The records of all nine `PAPER_RECORDS` entries and the eight depth-6 sweeps of
2026-11-16 were present, so nothing was skipped.

Passed:

- "the records of the paper, recomputed": 154 tests, 45.7 s.  The refined `C_j`, `Σ`, `k`, the
  defects, the residuals `ε₁`, `ε₂`, the densities at depth ≤ 10 and the l1_transfer bounds
  (`err`, `err_swapped`) of every row of Table 1 recomputed by the code of this commit from the
  records written at d78ed9d, 9b89758, bde4b2c, 172fde7 and 07efe52 (old hashes) are equal, as
  strings, to the recorded ones.
- "the depth-6 sweeps of 2026-11-16, recomputed": 24 tests, 3 min 23 s.

This closes the "Not covered" item of the entry of 2026-11-27 for the cheap parts of the table's
records; the column sweeps at depths 8 and 9 and the trees at depth 12 are not recomputed.

## 2026-12-20, at da524cd: the three rows added to Table 1 after d0b864a

Hénon a = 51/512 (ξ = 51/256) from coarse depth 10, Lorenz-like a = 13/256 (ξ = 13/128) from coarse
depth 10, contracting Lorenz a = 13/256 from coarse depth 9; the table is
figures.table_bounds.37da9f4.ibis.tex, the records those of `PAPER_RECORDS` at da524cd.  On ibis (32
cores, Julia 1.13.5, 16 BLAS threads); logs `logs/{audit_row.<map>_a<p>-<q>,test_records,
<example>.records}.da524cd.ibis.log` in ~/ResearchData/RigorousUlam2D_Data.

Passed, for each of the three rows, by `bench/audit_row.jl` (8 Julia threads, 23 to 62 s a row):

- `Σ`, the direct and the swapped bound at depth 12 against the statements of the paper, written out
  in 256-bit arithmetic apart from src/l1_error.jl: the recursion
  `F_{n+1} = C_n F_1 + θF_n + Σ_{i<n} C_i θ(F_{n−1−i} + F_{n−i})` of Proposition coarsefine with `θ = 2δ₀/ξ`,
  `F_0 = F_1 = 1`, `F_{n+1} ≤ F_n` and `F_{i+j} ≤ F_i F_j`; `Σ = min_k Σ_{i<k} F_i/(1 − F_k)`; and
  `3θ_δ Σ + Σε₁/(1 − ε₂) + ε₂`, `Σ(2θ_δ + ε₁/(1 − ε₂)) + ε₂` of Proposition l1error with `θ_δ = 2δ/ξ`.  Each
  recorded value is above the one found, by less than 1e-10 of it.
- The reference density `u` of the column sweep: the power iteration from the block the sweep read
  gives the stored vector, bit for bit.
- 24 columns of the sweep (8 at the start, 8 in the middle, 8 at the end of the grid) iterated for the
  150 powers: none exceeds the recorded `C_j`.
- `ε₁`, `ε₂` at depth 12, by one product with the stored density: equal to the recorded ones.

Passed, over all eleven rows: `test/test_records.jl`, 188 tests of the records and 24 of the depth-6
sweeps (8 Julia threads; 15.3 s and 1 min 23 s); the three examples of docs/literate in `MODE=records`,
every row "(as recorded)".

The recorded `Σ` uses the `C_i` above 1 as they are.  The paper allows `min(1, C_i)` in the recursion
(section "Certified computation", "The bound Σ"); with it `Σ` is smaller, 16.5 against 20.5 for the Hénon row, so the
recorded bounds hold and are not the smallest these `C_i` give.

Not covered: the column sweeps beyond the sample; the trees and blocks of `bench/tree_deepen.jl`;
the records of the three sweeps (bde4b2c twice, 172fde7), of the Hénon transfer (2a75ede) and of the
contracting Lorenz transfer (172fde7) carry the flag "working tree dirty", and what differed from the commit is not on record.

## 2026-12-20, at e88a6a3 and 462c7ab: the recursion with min(1, C_i), all eleven rows of Table 1

Until e88a6a3 `coarse_fine_norms` gave the recursion the `C_i` above 1 as they are, where the paper
(section "Certified computation", "The bound Σ") takes `min(1, C_i)`.  The l1_transfer records made before
it hold, and their `Σ` and bounds are larger; the entries above describe those.  The table is now
figures.table_bounds.e88a6a3.ibis.tex, from l1_transfer.e88a6a3.ibis.tsv (every sweep on record, run on
ibis, 1 thread).  The sweeps, the densities and the coarse depths of the rows are unchanged.  Logs in
~/ResearchData/RigorousUlam2D_Data/logs: `l1_transfer.all_sweeps.e88a6a3.ibis.log`,
`audit_row.<map>_a<p>-<q>.<commit>.ibis.log`, `test_records.e88a6a3.ibis.log`, `<example>.records.462c7ab.ibis.log`.

Passed, for each of the eleven rows, by `bench/audit_row.jl` on ibis (Julia 1.13.5, 8 threads, 16 BLAS
threads, 20 to 63 s a row): the four checks listed in the entry above, the first with `min(1, C_i)` in the
recursion.  Six rows ran at e88a6a3; the five whose sweep is of d78ed9d (Lorenz-like a = 77/256,
51/256, 51/512, Hénon a = 77/256, 51/256) ran at 462c7ab, after the check of the header field `u` was
corrected to accept the density record, which those sweeps name in place of the density file.  The
source code of the two commits differs in a docstring only.

Passed, over all eleven rows: `test/test_records.jl` at e88a6a3, 188 tests of the records and 24 of the
depth-6 sweeps (4 threads, 155 s); the three examples of docs/literate in `MODE=records` at 462c7ab,
every row "(as recorded)"; `Pkg.test()` at e88a6a3 on nighthawk, 1125 and 6 tests.

Not covered: what the entry above lists as not covered.

## 2026-12-20, at 59d9fb9: the records of the paper's table recomputed at the release code of 0.2.0

On ibis (32 cores; Julia 8 threads, 16 BLAS threads with OpenBLAS ConsistentFPCSR, its rounding check
passed), `julia --project=. -t 8 test/test_records.jl` at 59d9fb9, whose `src/` is that of v0.2.0,
1 min 24 s wall clock.  The records of all eleven `PAPER_RECORDS` entries and the eight depth-6 sweeps
of 2026-11-16 were present, so nothing was skipped.

Passed:

- "the records of the paper, recomputed": 188 tests, 12.9 s.  The refined `C_j`, `Σ`, `k`, the
  defects, the residuals `ε₁`, `ε₂`, the densities at depth ≤ 10 and the l1_transfer bounds
  (`err`, `err_swapped`) of every row of Table 1, the last from the records written at e88a6a3.
- "the depth-6 sweeps of 2026-11-16, recomputed": 24 tests, 1 min 4 s.

From e88a6a3 to 59d9fb9 `src/` changes only in how the run records are opened (`_open_record`), so the
entry above, at e88a6a3 and 462c7ab, still holds.  Not recomputed: the column sweeps at depths 8 to 10
and the trees at depth 12.
