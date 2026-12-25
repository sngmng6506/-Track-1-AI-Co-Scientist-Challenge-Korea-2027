# Task5: physical effective-area variance reduction at fixed kit cell footprint

**Verdict: useful modeled mechanism, strict acceptance FAIL, no candidate promoted.** Origin: the fixed 480-cell local FD attribution showed WM6 penalty, particularly zvt threshold mismatch and geometry sensitivity, limits design despite passing nominal read/write/current. Check only two prelocked physically motivated geometry shifts on the earlier 96 uniform controls, holding transistor widths/input Vth0 and total kit cell area fixed. No variance law change, AVT adjustment, clipping, optimization, true MC or hidden SRAM measurements.

## Fixed matched outcomes
Legal nominal geometry/contact match: Lg+1 nm/Tsh+.5 nm 54/96; +2/+1 nm 24/96. Multiple bounds violations overlap, Lg and Tsh each violate 24/48 rows and contact 6/12, respectively. Every legal pair has exactly same width and area reduction. Nominal Pelgrom sigma relation independently verified through mapped CP additive zvt shift (<1e−12 V), fixed coefficients.

| Mode and joint shift | RM6 gain (mV), mean | WM6 gain (mV), mean | balanced min(RM6,WM6) gain (mV), mean | strict joint pass |
|---|---:|---:|---:|---:|
| kit_area +1/.5 |+10.038|+8.520|+9.211|0→0/54|
| kit_area +2/1 |+20.246|+17.242|+18.586|0→0/24|
| R19 +1/.5 |+9.776|+8.155|+8.877|0→0/54|
| R19 +2/1 |+19.691|+16.475|+17.870|0→0/24|

All54 and all24 pairs improve min margin by ≥3mV (both modes); nominal Iread not lower in only12/54 and3/24 respectively. Mean nominal read-current shifts −.740 and −1.594 µA. No joint strict guard acceptance in either mode, paired old criterion likewise 0. Under separate raw point FD proxy RM6/WM6≥0, nominal Iread≥30µA, kit remains0; R19 stronger shift 0→1/24 (at 2.5% area), **not true MC median/safety, not an adoption**.

## Mechanism
Greater effective transistor gate area 2 NSH (W+Tsh) Lg reduces the model Pelgrom threshold standard deviation without changing the kit footprint formula. Mean nominal sigma reductions (n roles/p roles): +1/.5 gives 4.41%/4.67%, +2/1 gives 8.65%/9.14%. Model read/write sensitivities and geometry variance also change:
- WM zvt squared FD variance reduced by 8.38%/16.10% (mean relative reduction across matched cells, both AVT modes).
- WM geometry FD variance decreases by mean 59.20/118.47 mV², independent of AVT mode.
- Nominal WM actually falls 2.151/4.202mV; kit FD SD falls 1.779/3.574mV (R19 1.718/3.446mV), net 6σ margin gains above.
- Nominal RM changes only +.164/+.428mV; variance compensation is dominant.

This is a practical controlled design mechanism within the supplied evaluator, not synthetic variance removal; however margin improvement remains inadequate to meet prelocked requirements. Increasing Lg and Tsh further was not explored: it would reduce legal geometry coverage, change current/mean response, and cannot establish hidden truth. Stop this follow-up; preserve prior portfolio and separate model-dependent mechanism evidence. Full aggregate local; public summary only per-group counts/moments with no individual geometries/CP/gradient arrays/weights. Reproduce with authorized starterkit and preceding variance diagnostics/delivery source.
