"""Descriptive supplied-label threshold offsets, no model tuning or held selection."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'pilot'))
from root_pilot import KIT,GEO
def main():
    out={}
    for p in 'np':
        d=pd.read_csv(KIT/'data'/f'device_train_{p}.csv');assert len(d)==1200
        x=d.Vth0.to_numpy();y=(d.Vtlin+.05*(d.Vtlin-d.Vtsat)/.6).to_numpy();raw=d.Vt0.to_numpy()
        z=d[[k for k in GEO if k!='Vth0']].to_numpy(float);z=(z-z.mean(0))/z.std(0)
        X=np.column_stack([np.ones(len(d)),x,z])
        slope=np.linalg.lstsq(X,y,rcond=None)[0][1]
        def stats(v):
            return dict(mean=float(v.mean()),sd=float(v.std()),q05_q95=[float(t)for t in np.quantile(v,[.05,.95])])
        out[p]={'input_Vth0_volts':stats(x),'curve_recovered_Vt0_volts':stats(y),'provided_CP_Vt0_volts':stats(raw),
                'curve_recovered_minus_input_volts':stats(y-x),'provided_CP_minus_input_volts':stats(raw-x),
                'correlation_input_recovered':float(np.corrcoef(x,y)[0,1]),'geometry_adjusted_linear_slope':float(slope),
                'sd_offset_over_sd_recovered':float((y-x).std()/y.std())}
    print(json.dumps({'scope':'descriptive same supplied TRAIN data; post-hypothesis mechanism diagnostic, not prediction validation or true law','polarity':out},indent=2,allow_nan=False))
if __name__=='__main__':main()
