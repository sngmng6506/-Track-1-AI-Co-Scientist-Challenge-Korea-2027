"""Independent stdlib aggregate integrity check; no model fit or source data."""
from pathlib import Path
import json,math
HERE=Path(__file__).resolve().parent
def read(name): return json.loads((HERE/name).read_text())
def main():
    baseline=read('../sram_nonlinear_mc/PRIVATE_seed_cell_metrics.json')
    vals=read('PRIVATE_seed_cell_metrics.json'); out=read('public_summary.json')
    total=0
    for width,modes in vals.items():
        count_strict_all_four=0;count_raw_all_four=0
        strict_by_cell_all=[True]*out['fixed_cell_count'];raw_by_cell_all=[True]*out['fixed_cell_count']
        for mode,tapes in modes.items():
            p=out['alternatives'][width]['arms'][mode]
            assert len(tapes)==len(out['seeds'])
            strict_cell=[True]*out['fixed_cell_count'];raw_cell=[True]*out['fixed_cell_count']
            strict_seed=[];raw_seed=[];wmdelta=[];mean_delta=[];penalty_delta=[];support_delta=[]
            for tape_i,tape in enumerate(tapes):
                nstrict=0;nraw=0
                for cell,r in enumerate(tape):
                    if not r['valid']: raise RuntimeError('invalid row: no complete-case claim')
                    b=baseline[mode][tape_i][cell]
                    val=[r['metrics'][k] for k in ('RM6_mV','WM6_mV','median_Iread_uA')]
                    strict=all(a>=b for a,b in zip(val,[8,8,31]));raw=all(a>=b for a,b in zip(val,[0,0,30]))
                    assert r['strict']==strict and r['raw']==raw
                    strict_cell[cell]&=strict;raw_cell[cell]&=raw
                    nstrict+=strict;nraw+=raw;total+=out['nmc']
                    wmdelta.append(val[1]-b['metrics']['WM6_mV'])
                    mean_delta.append(r['wm_mean_mV']-b['wm_mean_mV'])
                    penalty_delta.append(6*(b['wm_sd_mV']-r['wm_sd_mV']))
                    assert math.isclose(wmdelta[-1],mean_delta[-1]+penalty_delta[-1],rel_tol=0,abs_tol=1e-10)
                    support_delta.append(100*(r['support_box_exit_count']-b['support_box_exit_count'])/out['nmc'])
                strict_seed.append(nstrict);raw_seed.append(nraw)
            assert strict_seed==p['strict_by_seed'] and raw_seed==p['raw_by_seed']
            assert sum(strict_cell)==p['all_four_strict'] and sum(raw_cell)==p['all_four_raw']
            strict_by_cell_all=[a and b for a,b in zip(strict_by_cell_all,strict_cell)]
            raw_by_cell_all=[a and b for a,b in zip(raw_by_cell_all,raw_cell)]
            for z,target in [(wmdelta,p['paired_delta']['WM6_mV']['mean']),
                             (mean_delta,p['wm_mean_delta_mV']['mean']),(penalty_delta,p['wm_sd_penalty_delta_mV']['mean']),
                             (support_delta,p['support_box_exit_delta_percentage_points']['mean'])]:
                assert math.isclose(sum(z)/len(z),target,rel_tol=0,abs_tol=1e-10)
        assert sum(strict_by_cell_all)==out['alternatives'][width]['all_modes_all_four']['strict']
        assert sum(raw_by_cell_all)==out['alternatives'][width]['all_modes_all_four']['raw']
    assert total==out['alternative_draws_attempted']
    print('PASS aggregate independent reconstruction:',total,'model draws')
if __name__=='__main__':main()
