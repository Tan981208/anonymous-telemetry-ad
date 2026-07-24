from __future__ import annotations
import numpy as np

def contiguous_events(labels: np.ndarray):
    events=[]; inside=False; st=0
    for i,v in enumerate(labels.astype(int)):
        if v and not inside: st=i; inside=True
        if inside and not v: events.append((st,i-1)); inside=False
    if inside: events.append((st,len(labels)-1))
    return events
