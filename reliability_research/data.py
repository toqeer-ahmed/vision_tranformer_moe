"""Patient/near-duplicate grouped reverse split; score-blind and frozen on first run."""
import numpy as np
from sklearn.model_selection import GroupKFold


def group_folds(samples, cases, near, outer=5, inner=8):
    # Patient membership and screened similar scans are indivisible components.
    parent=list(range(len(samples)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def merge(i,j):
        x,y=find(i),find(j)
        parent[max(x,y)]=min(x,y)
    first={}
    for i,s in enumerate(samples):
        case=cases[s.sample_id]
        if case in first:
            merge(first[case],i)
        else:
            first[case]=i
    for i,j in near:
        merge(i,j)
    groups=np.array([find(i) for i in range(len(samples))])
    ids=np.array([s.sample_id for s in samples])
    folds=[]
    for k,(pool,test) in enumerate(GroupKFold(outer).split(ids,groups=groups)):
        itrain,ival=next(GroupKFold(inner).split(ids[pool],groups=groups[pool]))
        parts={"train":pool[itrain],"val":pool[ival],"test":test}
        seen=set()
        for idx in parts.values():
            local=set(groups[idx])
            if not local or seen&local:
                raise ValueError("Patient/group partition leakage")
            seen|=local
        folds.append(dict(fold=k,**{p:sorted(ids[idx].tolist()) for p,idx in parts.items()}))
    if sorted(x for f in folds for x in f["test"])!=sorted(ids.tolist()):
        raise ValueError("Incomplete reverse outer partition")
    return {"folds":folds,"groups":{s.sample_id:int(g) for s,g in zip(samples,groups)},
            "near_duplicate_pairs":len(near),"n_groups":int(len(set(groups))),
            "patient_grouped":True,"human_review":False}


def reverse_split(samples,cases):
    from sam_research.public_split import features,candidate_pairs
    f=features(samples)
    near=list(candidate_pairs(f,f,same=True))
    return group_folds(samples,cases,near)
