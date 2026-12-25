# Task5: final fixed joint area + shorter-spacer mechanism

**Verdict:** significant complementary model-proxy gains, one R19-only near-boundary pass, no robust acceptance under both conventions and no promotion. This is the last prelocked pair of combinations, not an optimizer or repeat of historical width search. No MC or hidden SRAM truth.

The variance decomposition motivated larger transistor effective gate area (reduces fixed Pelgrom mismatch) and preceding effective-area paired experiment improved modeled margins but lowered read current. Check shorter spacer to recover drive: exactly (+1,+.5,−.75) and (+2,+1,−1) nm to Lg,Tsh,Tsp, same fixed widths, input Vth0, kit footprint area, local variation contract and offset model. Original 96 uniform controls, matching exact same parent indices where each prelocked arm legal. Independent prior area-only aggregate parity max1.33e−15 numerical.

Nominal legal controls: original96, area-only54/24, Tsp-only78/72, combined45/18. Joint shift removes contact violations (previous6/12 area-only) but creates Tsp-bound exclusions; no previously ineligible area-only row becomes newly legal. No clipping or new shape choice. All scores below are model-proxy local FD, strict guard RM6/WM6 ≥8mV and nominal Iread≥31µA. Raw point FD proxy (both≥0, nominal current≥30) is not actual MC median. Strong paired gate additionally min(RM6,WM6) gain≥3mV, RM6 and nominal Iread nondegradation.

| Mode and combined shift | Matched | mean RM6 gain | mean WM6 gain | mean min margin gain | nominal Iread mean change | strict / strong paired |
|---|---:|---:|---:|---:|---:|---:|
|kit +1/.5/−.75|45|12.464mV|11.043mV|11.892mV|+1.298µA|0/0|
|kit +2/1/−1|18|23.750mV|20.844mV|22.478mV|+1.377µA|0/0|
|R19 +1/.5/−.75|45|12.237mV|10.837mV|11.692mV|+1.298µA|0/0|
|R19 +2/1/−1|18|23.260mV|20.299mV|21.897mV|+1.377µA|1/1|

Compared original, all matched balanced gains≥3mV, 42/45 and18/18 also preserve RM6/read-current (both AVT). Compared exactly matched area-only arms, additional balanced mean gain +2.972/+4.124mV kit and +3.109/+4.312mV R19, nominal Iread +2.131/+3.005µA (all nondegraded). Original→Tsp-only arms yield nominal Iread +2.021/+2.688µA but smaller balanced mean gain +2.768/+3.663mV kit (+2.891/+3.827 R19). The combined changes exploit both modeled nominal and variance improvements. WM nominal change +.806/−.331mV for two combos (positive or near flat) with kit FD SD change −1.706/−3.529mV (R19 −1.672/−3.438mV). This addresses area-only read-current loss without pretending threshold AVT is adjustable.

## Why not adopt
The sole strict pass occurs in stronger shift at 2.5% area target under the historical **R19 variance sensitivity convention only**; max WM6 8.1357mV, only 0.1357mV above threshold. Under kit-area fixed convention, *no* stronger-shift member passes and max WM6 −11.6677mV. Therefore robust joint intersection is zero. R19 raw-point diagnostic 2/45 and1/18, kit0; no actual MC median or official score. Keep earlier candidate/variance conventions/guards intact, preserve one controlled modeled mechanism as hypothesis, stop exploration after these prelocked pairs. No candidate coordinates, per-row values, raw labels or fitted weights exported. Source requires prior variance-diagnostic and exact area-only aggregate locally for parity.
