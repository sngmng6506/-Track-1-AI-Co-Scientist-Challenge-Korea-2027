# Explanation-only reported parasitic composition head — held nominal validation

**Substantial improvement in auxiliary component fractions, not a new curve/circuit carrier or physical component-identification result.** Earlier R5 recovered aggregate Rs/Cside and used fixed mean reported training shares; R23 compared seven versus eleven curve heads and did not establish low-budget benefit. This different task holds the aggregate carrier untouched and estimates three-part reported component shares from the eight geometry inputs. Scoped prior source/report search found no equivalent ALR composition-only held analysis. Generic composition log-ratio modeling is established; no algorithmic novelty claim. Data are 2,400 supplied simulator-generated nominal rows (not measurement, not hidden test) and CP labels have extraction-like noise (kit states 1–2%). Strong agreement with such labels cannot establish true physical component recovery, causal effect or circuit safety/performance.

## Prelocked method and fair split
Exact existing n/p Task1 ID hash rank mod5 folds, 960 train/240 held, 1200 distinct held designs each polarity, per-polarity and per-budget fitting. Exact train arithmetic mean of rowwise component fractions baseline. For each 3-part Rs=[Rc,Rv,Rx] and Cside=[Cgc,Cfr,Cis], regress ALR targets log(c0/c2),log(c1/c2) (natural logs, no target standardization) separately: standardize eight known input features (positive raw geometry logged, logN/Vth0 unlogged), degree2 nonbias polynomial, second train standardization, fixed Ridge alpha1, softmax [two predicted logits,0]. Fixed degree1 ALR comparator is secondary; no tuning or selecting by output. All eligible labels and outputs finite positive, no clipping/drop. Primary mean absolute fraction error (MAF) across rows×3 components, pp of fraction. Gate ≥20% relative reduction vs fixed shares in all 4 pooled cells and each of 20 fold/budget/polarity errors no more than 1.01× baseline.

|Polarity / budget|Fixed mean MAF pp|Linear ALR MAF pp|Quadratic ALR MAF pp|Quad relative reduction|
|--|--:|--:|--:|--:|
|n Rs|3.11977|.36344|.27557|91.17%|
|p Rs|3.47458|.38257|.28627|91.76%|
|n Cside|4.22208|.37467|.37762|91.06%|
|p Cside|4.09525|.38501|.39207|90.43%|

Primary **4/4 cells and 20/20 fold gates pass**. Minimum per-fold relative improvement across locked quadratic cells 89.41%. Linear is actually slightly better in both Cside cells; higher degree is not generally warranted by these results. Quadratic improves Rs versus the fixed linear comparator. Do not posthoc choose a deployed head.

|Polarity / budget|Fixed → quad p95 row MAF pp|Fixed → quad mean Aitchison L2|
|--|--:|--:|
|n Rs|6.36452 → .60688|.40681 → .02634|
|p Rs|6.77424 → .64276|.39924 → .02563|
|n Cside|9.54972 → .85272|.23192 → .02528|
|p Cside|9.21824 → .85292|.22515 → .02573|

Every component absolute mean fraction deviation improves vs fixed mean. Quadratic component MAF n/p pp: Rc .371/.379, Rv .272/.269, Rx .184/.210; Cgc .496/.522, Cfr .167/.168, Cis .470/.486. These are fraction percentage-point errors, not the raw noisy component level percentage errors.

## Held explanation contrast — component direction/rank, no total prediction claim
Within each held fold compare high vs low quartiles of each of seven official input variables (raw increasing direction; ksp official decrease is the opposite), using the same input-only group memberships for observed and predicted fractions. Material direction when observed component share contrast ≥1pp in magnitude; top absolute material unique component/rank assessments prelocked. Counts are overlapping fold×knob×component memberships, not independent tests. Fixed mean shares are constant within held fold and abstain in share-direction/top-component comparisons.

|Held fraction share contrast, 420 component memberships|Fixed mean|Linear ALR|Quadratic ALR|
|--|--:|--:|--:|
|Mean abs contrast error pp|3.32823|.07442|.06450|
|Material direction matches|0/267|267/267|267/267|
|Unique top material component matches|0/116|115/116|116/116|
|Strict pair magnitude rank agreement|0/420|414/420|419/420|

Additional **oracle total** allocation diagnostic supplies each method with the identical true reported held row total (never used as a head input). Reconstruct first two components as total×share, last as residual total−(first+second); compare high-low means of those reconstructed raw components to observed reported raw component means, normalized by same held fold observed mean total. This isolates composition at a correct total; not deployable raw component accuracy and not a score of frozen total prediction.

|Held common-true-total component change, 420 memberships|Fixed mean|Linear ALR|Quadratic ALR|
|--|--:|--:|--:|
|Mean abs contrast error pp|3.42924|.07922|.06498|
|Material direction matches|245/287|287/287|287/287|
|Unique top material component matches|84/136|136/136|136/136|
|Strict pair magnitude rank agreement|292/420|413/420|413/420|

All 14,400 reconstruction rows (3 methods ×2 budgets ×2 polarities ×1200) finite positive, left-associative sums of reconstructed components exactly equal supplied total in 14,396; remaining four numerical differences max2.22e−16 relative, within locked 1e−15 tolerance. Actual frozen carrier not called or modified (parent's pre-output scope correction delegates separate invariant source audit). This arithmetic proves preservation to machine precision of a given total, not that inserting new components into arbitrary circuit/WAC code preserves behavior or actual identifiability. Existing curve and circuit calculations remain based on their unchanged CP carrier. In particular downstream component-specific transforms are out of scope.

## Practical decision
A simple geometry-dependent compositional explanation layer can reproduce the supplied reported nominal CP split much better than fixed shares while retaining an unchanged total in an explanation-only report. It can aid component-level interpretation of provided-data association analyses; common true-total held contrast shows real explanatory value relative to fixed allocations within the observed panel. But fixed shares' failure on composition does not mean carrier curve predictions fail; component ratios are not identified solely by aggregate curve laws. No deployment, model/candidate/guard/submission changes or new optimizer. OOF rows are historical reused TRAIN, not independent hidden source; no proof of field data generalization, source CP truth, causal same-leak sensitivity, or circuit/score gain. Independent core replay and boundary robustness are separate audit slots; do not adopt a new head based on primary descriptive pass alone.

Provenance: LOCK.md, head.py, aggregate.json, run.log, replay.log. Fresh same-lock process exactly reproduces all aggregate by_pol fields. No raw component/fraction labels, predicted per-row fractions, geometry coordinates, candidate inputs, or checkpoint files published.
