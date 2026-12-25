"""Private export of all 5 previously locked full-residual strict FD passes only."""
from evaluate import *
def main():
    groups,G,W,R,geo=setup(); N=len(W)
    prior=json.loads((HERE/'aggregate.json').read_text());assert prior['geometry_summary']==geo
    ds=[dict(G,W=W[:,i]) for i in range(5)];model=fit_model('kit_area');base=[model(d,p) for d,p in zip(ds,POL)]
    nom=sram_metrics(*base);mu={m:nom[m] for m in METRICS};iread=nom['iread'];geom=calc(model,ds,base,list(range(4)))
    modes=('full_geometry_residual','upper_marginal_nested_bc_p95_scenario')
    masks={}; margins={}
    for mode in modes:
        a=copy.copy(model);a.avt=prior['results'][mode]['avt_V_um'].copy();a.avt_mode=mode
        b=[a(d,p) for d,p in zip(ds,POL)];assert all(np.array_equal(base[i][k],b[i][k]) for i in range(5) for k in base[i])
        zvt=calc(a,ds,b,[4]);grads={m:np.concatenate((geom[m],zvt[m]),axis=2) for m in METRICS}
        sd={m:np.linalg.norm(grads[m].reshape(N,25),axis=1) for m in METRICS}
        m6={m:mu[m]-6*sd[m] for m in METRICS};strict=(m6['rm']>=M)&(m6['wm']>=M)&(iread>=I)
        for name,v in groups.items():
            j=v['newidx'];assert int(strict[j].sum())==prior['results'][mode]['arms'][name]['strict']
            for m in METRICS:
                assert summary(m6[m][j]*1e3)==prior['results'][mode]['arms'][name][m+'6_mV']
        masks[mode]=strict;margins[mode]=np.column_stack([m6['rm'],m6['wm'],iread])
    J=np.flatnonzero(masks[modes[0]]);assert len(J)==5
    arm=np.concatenate([np.repeat(name,len(v['newidx'])) for name,v in groups.items()]);ids=np.concatenate([v['keep'] for v in groups.values()]);nn=np.concatenate([v['support_nn_both'] for v in groups.values()])
    assert nn[J].all() and np.sum(masks[modes[1]][J])==1
    np.savez(HERE/'private_full_residual_fd_passes.npz',geometry=np.column_stack([G[k][J] for k in DEV_KEYS]),geometry_keys=np.asarray(DEV_KEYS),widths=W[J],roles=np.asarray(ROLES),polarity=np.asarray(POL),area_savings=R[J],arm=arm[J],nominal_pool_cell_idx=ids[J],both_nn_supported=nn[J],full_fd_strict=masks[modes[0]][J],upper_fd_strict=masks[modes[1]][J],full_fd_metrics=margins[modes[0]][J],upper_fd_metrics=margins[modes[1]][J],metric_keys=np.array(['RM6_V','WM6_V','nominal_Iread_A']))
    print('private_export_count_by_arm',{name:int(np.sum(arm[J]==name)) for name in groups},'upper_overlap_count',int(masks[modes[1]][J].sum()))
if __name__=='__main__':main()
