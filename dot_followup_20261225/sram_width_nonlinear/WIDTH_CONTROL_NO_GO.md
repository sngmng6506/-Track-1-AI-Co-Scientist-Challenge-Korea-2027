# Fixed-area direct write-node controls: structural feasibility gate

This is a narrow calculator-contract finding, not a new search, physical safety claim, or proof that arbitrary geometry cannot improve SRAM.

The supplied kit defines `sram_area(WPU,WPD,WPG)` as
`2*CPP*(2*max(WPD,WPG)+2*WPU+3*S_SP)*1e-6`.
The prospective five-cell control has WPU at the nominal width lower bound (15 nm) and WPG=WPD=M, with M determined by its fixed area. Hence the entire legal isosized width set satisfies
`max(WPD,WPG)+WPU=M+15`, `WPU>=15`, and consequently `WPG<=M`.
Increasing access width or lowering pull-up width beyond the control cannot be performed within this area and width-domain constraint. Raising WPU necessarily lowers the admissible max n width; the completed two-variant nonlinear experiment rejects this specific equal-n width tradeoff.

Direct write-node balance is determined solely by the PG and PU compact parameters via the supplied 22-step bisection:
`F_w(v)=ids(pg,VDD,v)-ids(pu,VDD,VDD-v)`.
Neither PD nor PD2 enters. With a fixed geometry/width PG and PU and matching random seed, changing only WPD leaves every computed `vw` draw exactly unchanged (the same RNG draw order, five independent role arrays, and deterministic predictor), including its realized mean and SD. The kit's WPD controls both PD (read-side) and PD2 (opposite inverter), so a WPD change is a legitimate control of `v0` and `vm`, but not an independent way to improve `vw`. Similarly, reducing WPG at WPU=15 and fixed WPD changes `vw` while leaving `vm` unchanged; this is precisely the already investigated smaller-PG width family, rather than new evidence for increasing direct PG drive.

With pointwise nondecreasing current as width increases at fixed bias (a physical conditional assumption, **not** a globally established property of the learned geometry-to-CP surrogate), any alternative's WPG no larger than the control and WPU no smaller implies `F_w,alt(v)<=F_w,base(v)` at every v, for matching non-clipped valid local perturbations. The bisection comparison is then order preserving: the alternative cannot lower `vw`. Even without this monotonicity assumption, the feasible set and exact WPD independence above hold. Pointwise ordering does not by itself order a mean-minus-six-SD functional, and no universal variance or surrogate numerical no-go is claimed.

Under the independent local role law in `sram_mc`, `vm` depends on PD2/PU2 and `vw` depends on PG/PU. They have independent population distributions. Thus, whenever the moments exist,
`E(WM)=E(vm)-E(vw)`,
`Var(WM)=Var(vm)+Var(vw)`.
A finite 2000-sample kit estimate may have nonzero realized covariance; the corresponding sample variance is `Var_n(vm)+Var_n(vw)-2 Cov_n(vm,vw)`. It is not legitimate to infer a population variance reduction from finite sample covariance or to use a shared random local Vt shift instead of the stipulated independent draws.

For fixed Lg/Tsh and proper fixed AVT, the predictor's local threshold coefficient is proportional to `1/sqrt((W+Tsh)*Lg)`. The access-transistor coefficient cannot be reduced by widening at the baseline's fixed area. A larger pull-up does reduce its own nominal coefficient but causes a narrower maximum n width and can also change the DC-balance sensitivity. A lowered PD can modify the opposite-inverter component `vm` and read margin/current, without reducing `vw` uncertainty. The nonlinear width-arm rejection quantitatively illustrates why support and a single-device mismatch improvement are insufficient for the cell-level write constraint.

The public kit `sram_mc(devfn,d,wpu,wpd,wpg,...)` supplies the same seven nominal geometry/work-function keys to all five independent role instances, differing only in W and polarity. The PG/PU cannot independently change Lg, Tsh, Tsp, Tis, ksp, logN, or Vth0. Local variation law, WL/BL/VDD, and write-assist/bias are not allowed per-role design controls. A common geometry intervention could change both PG and PU currents and their sensitivities differently, but is not a selectively controlled PG/PU mechanism; prior fixed common Lg/Tsh/Tsp perturbation and threshold studies already addressed orthogonal practical directions. Relaxing the area target can create PG width headroom, but changes the objective and the earlier area levels already expose this tradeoff. Role-specific control, write assist, or a separate independently tunable process could create a genuine direct control in another contract, not in the current supplied one.

**Decision:** do not treat width asymmetry as an untried direct PG/PU strengthening mechanism. No new width MC justified by this contract alone. A larger direct-control design space would require organizer-confirmed permitted control knobs; actual robust improvement requires independent scorer-compatible evidence or the missing historical archives. Maintain all current thresholds and candidates.

## Contract cross-check
The authorized kit's `submission_templates/task5_sram.csv` header and README both expose one seven-Knob vector plus exactly W_PU, W_PD, W_PG (the other fields are rank/predicted results). `data/spec.json` states SRAM W range 15–25 nm, fixed area formula, mean−6 SD margin and median read-current numerical contract; the supplied MC source and compact evaluator implement the balances described above. No role-specific geometry or voltage control field exists in this submission interface.
