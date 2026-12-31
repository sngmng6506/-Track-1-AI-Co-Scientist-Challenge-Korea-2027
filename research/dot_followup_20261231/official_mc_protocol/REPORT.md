# Official MC clarification and paired-portfolio audit protocol

The [2026-12-31 organizer notice](https://aifactory.space/ko/competitions/9332/posts/notice/287)
clarifies that 2,000 is the maximum samples **per kit call** and the official
scoring sample size, not a lifetime cap per design. Repeated seeds and
importance sampling are permitted. The older cumulative guard is a
conservative historical engineering policy, not the official interpretation.
Keep its past receipts for provenance; do not infer a rule violation from a
cumulative count alone.

The notice permits connecting a model trained on supplied data to the kit,
refitting supplied curves, and derived inputs. It does not permit generating
new device data with a separate external device simulator. The hidden truth
simulator and Pelgrom coefficient remain undisclosed.

Task weights in order are 12.5%, 12.5%, 6.25%, 25%, 25%, 18.75%. For Task 4 and
Task 5, up to five candidates share the same hidden fixed-seed MC samples;
infeasible candidates score zero. Do not model the five outcomes as independent.
Task 4 uses between-die variation (shared geometry, independent n/p work
functions); Task 5 uses independent within-die variation for the five
transistors. Task 5 uses sample mean minus six sample standard deviations.

## Prospective comparison

1. Freeze candidate portfolios, model and seed plan before evaluating.
2. Use the official kit, at most 2,000 draws per call. Compare like with like
   using the same underlying random variates where supported; check coupling
   rather than assuming a matching seed proves it.
3. Record feasibility and the score under the applicable rule per candidate
   and seed. Compare the best feasible score per portfolio, with zero if none
   pass. Separate development and held-out seeds. Report paired differences
   across seeds and their standard errors; these do not reveal the single
   hidden official score or remove device-model bias.
4. The helper in `src/paired_portfolio.py` checks a complete fixed grid and
   summarizes supplied scores. Optional tape IDs check metadata consistency
   only, not authenticity. It neither evaluates circuits nor generates draws.
   Its standard errors require independent representative seeds.

## Verification

`python -B -m unittest discover -s tests -p 'test_paired_portfolio.py' -v`
uses handwritten numeric fixtures only. No device training, circuit evaluation,
or actual contest results are included here.
