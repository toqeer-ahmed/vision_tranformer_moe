"""Strict standard-library CSV decoder for tiny per-scan localizer caches.

Avoid the pandas C tokenizer observed in the repeated native crash. Preserve
the original bytes, row order, numeric fields and missing metric values.
"""
import csv
import math
from pathlib import Path
import pandas as pd
from selective_research.policy import METRICS
from .policy import require

READER_ID="stdlib_csv_typed_localizer_v1"
BASE=("dataset","seed","fold","image","loc_probability","loc_pred_area","loc_pred_frac")
INTS={"seed","fold","loc_pred_area","loc_tp","loc_fp","loc_fn","loc_tn"}
STRINGS={"dataset","image"}
REQUIRED_FLOATS={"loc_probability","loc_pred_frac"}

def read_localizer(path,scored):
    path=Path(path)
    columns=list(dict.fromkeys([*BASE,*("loc_"+x for x in METRICS)] if scored else BASE))
    with path.open("r",encoding="utf-8",newline="") as f:
        reader=csv.reader(f,strict=True)
        require(next(reader,None)==columns,"Invalid localizer CSV header: "+str(path))
        rows=[]
        for line in reader:
            require(len(line)==len(columns),"Invalid localizer CSV row width: "+str(path))
            row={}
            for k,v in zip(columns,line):
                if k in STRINGS:
                    require(bool(v),"Missing string identity")
                    row[k]=v
                elif k in INTS:
                    row[k]=int(v)
                    require(row[k]>=0,"Negative localizer count")
                elif not v:
                    require(k not in REQUIRED_FLOATS,"Missing required localizer value")
                    row[k]=float("nan")
                else:
                    row[k]=float(v)
                    require(math.isfinite(row[k]),"Nonfinite nonempty localizer value")
            require(0<=row["loc_probability"]<=1 and 0<=row["loc_pred_frac"]<=1,"Localizer probability/fraction out of bounds")
            if scored:
                require(row["loc_tp"]+row["loc_fp"]==row["loc_pred_area"],"Localizer predicted area mismatch")
            rows.append(row)
    require(bool(rows),"Empty localizer cache")
    return pd.DataFrame(rows,columns=columns)
