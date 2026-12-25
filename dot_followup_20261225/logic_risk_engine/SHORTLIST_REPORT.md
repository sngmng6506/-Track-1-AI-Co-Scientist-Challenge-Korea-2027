# Independent exact cached reproduction of fixed support-first shortlist
No new search. Sixteen previously selected fixed geometries, offset-only adapter, both fixed q4096 scrambles (271208, 271220), three original stress/raw/scenario caps. Independently read exact legacy conditional source and compare repeated whole calculation to accelerated cache. All offset-only aggregate fields match previous search within declared tolerance. Strict criteria unchanged.

| quantity | result |
|---|---:|
| max absolute risk difference | 2.71e−19 |
| threshold decision flips | 0 |
| interior threshold nodes, two seeds/three caps | 392,940 |
| fallback nodes | 0 |
| stress, raw, scenario both-seed pass counts | 16/16 each |
| old speed guard and stress joint (A or B) | 0/16 or 0/12 |
| repeated 3-cap speedup | 2.89–3.08× |

Relative delay is only the **same offset model 13-node delay proxy** against the documented geometry reference under identical model, not official score or actual FO3. The reference delay proxy is 7.96386085 ps; official reference delay is undisclosed. Among the frozen stress+support passing shortlist, A 16 and B 12, respectively 13 and 9 are faster by this proxy, and best A 7.46030535 ps (6.323% relative proxy reduction), best B 7.57589336 ps (4.872% relative proxy reduction). Do not relax actual internal 6.60/6.85 ps speed guard: no joint pass. No candidate promotion or new simulator observations.

Reproduce with authorized local starterkit and original existing `logic_supported_search/private_shortlist.npz`; public source alone intentionally omits those coordinates. Run `python track1_private/logic_risk_engine/shortlist_audit.py`.
