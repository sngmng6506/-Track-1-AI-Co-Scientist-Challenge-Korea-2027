"""Redact fitted AVT coefficients; preserve aggregate-only width gate outcomes."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def main():
    data=json.loads((HERE/'public_summary.json').read_text())
    del data['AVT_V_um']
    # Keep summary and gate counts, remove input hashes of private calibration/model records.
    # Separate lock manifest remains available to a participant with authorized assets.
    del data['input_hashes']
    payload=json.dumps(data,separators=(',',':'),allow_nan=False)+'\n'
    assert len(payload.encode())<20000
    (HERE/'public_compact.json').write_text(payload)
    print('PUBLIC_COMPACT_BYTES',len(payload.encode()))
if __name__=='__main__':main()
