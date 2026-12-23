"""Distances A/B/C and the export file writers, adapted from the original Granite analysis.

The formulas and the file formats are those of the original code, so every stored CSV file is reproduced byte for byte.

``RID`` is the run ID (digest) of the frozen experimental design in ``data/protocol``.
"""
import bisect
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

RID='03473f2875b447f77273de536b3b8af4c9d94293380a5cabe8b2cd0a1bf5fd9e'
METRICS=('A_primary','B_secondary','C_canonical')
CONDITIONS=('canonical','labels_swapped','order_reversed','both_reversed')


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def sigmoid(delta):
    return 1/(1+math.exp(-delta)) if delta>=0 else math.exp(delta)/(1+math.exp(delta))


def calculate(p):
    if p.ndim!=3 or p.shape[0]!=4 or p.shape[-1]<1 or not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all():
        raise ValueError('Complete finite probabilities in [0,1] required')
    q=p.mean(axis=0);n=p.shape[-1]
    summed={'A_primary':np.abs(q[:,None,:]-q[None,:,:]).sum(-1),
            'B_secondary':np.abs(p[:,:,None,:]-p[:,None,:,:]).sum(-1).mean(0),
            'C_canonical':np.abs(p[0,:,None,:]-p[0,None,:,:]).sum(-1)}
    if not np.all(summed['A_primary']<=summed['B_secondary']+1e-12):raise ValueError('A must be <= B')
    max_scalar=0.;triangle={}
    # Independent scalar fsum reconstruction checks every matrix cell.
    for name,d in summed.items():
        if not (np.array_equal(d,d.T) and np.all(d.diagonal()==0) and (d>=0).all()):raise ValueError(f'{name}: not a symmetric nonnegative matrix with a zero diagonal')
        for i in range(p.shape[1]):
            for j in range(p.shape[1]):
                if name=='A_primary':v=math.fsum(abs(math.fsum(float(p[k,i,s]) for k in range(4))/4-math.fsum(float(p[k,j,s]) for k in range(4))/4) for s in range(n))
                elif name=='B_secondary':v=math.fsum(abs(float(p[k,i,s])-float(p[k,j,s])) for k in range(4) for s in range(n))/4
                else:v=math.fsum(abs(float(p[0,i,s])-float(p[0,j,s])) for s in range(n))
                max_scalar=max(max_scalar,abs(v-d[i,j]))
                if not abs(v-d[i,j])<1e-12:raise ValueError(f'{name}: distance differs from its scalar reconstruction')
        triangle[name]=max(0.,max(float(d[i,j]-d[i,k]-d[k,j])/n for i in range(p.shape[1]) for j in range(p.shape[1]) for k in range(p.shape[1])))
        if not triangle[name]<1e-12:raise ValueError(f'{name}: triangle inequality violated')
    return q,summed,{'maximum_independent_scalar_error':max_scalar,'maximum_normalized_triangle_violations':triangle,
                     'probabilities_complete_in_range':True,'symmetry_exact_zero_diagonals_nonnegative':True,'A_le_B':True}


def ranked_pairs(d, ids):
    pairs=sorted((float(d[i,j]),ids[i],ids[j]) for i in range(len(ids)) for j in range(i+1,len(ids)))
    values=[r[0] for r in pairs]
    return [{'constitution_a':a,'constitution_b':b,'normalized_distance':v,
             'rank_closest_first':1+bisect.bisect_left(values,v),'rank_max_if_tied':bisect.bisect_right(values,v),
             'ordinal_rank_id_tiebreak':k} for k,(v,a,b) in enumerate(pairs,1)]


def matrix(path, a, rows, columns):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['constitution']+list(columns));w.writerows([[c]+list(v) for c,v in zip(rows,a)])


def table(path, rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)


def read_matrix(path):
    with Path(path).open(encoding='utf-8',newline='') as f:r=list(csv.reader(f))
    return [x[0] for x in r[1:]],r[0][1:],np.asarray([[float(x) for x in row[1:]] for row in r[1:]])
