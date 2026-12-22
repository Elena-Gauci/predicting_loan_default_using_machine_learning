# Same bootstrap, same draws, same formulas; AUROC/PR-AUC computed from integer ranks (ties kept) instead of sorting again.
import numpy as np
from sklearn.metrics import roc_auc_score as _R, average_precision_score as _A
def codes(p): return np.unique(np.asarray(p),return_inverse=True)[1].astype(np.int64)
def _pn(y,c):
    y=np.asarray(y).astype(bool); L=int(c.max())+1
    pos=np.bincount(c[y],minlength=L); return pos,np.bincount(c,minlength=L)-pos
def auc(y,p):
    p=np.asarray(p)
    if p.dtype!=np.int64: return _R(y,p)
    pos,neg=_pn(y,p); cn=np.cumsum(neg)
    return float((pos*(2*cn-neg)).sum())/(2.0*pos.sum()*neg.sum())
def ap(y,p):
    p=np.asarray(p)
    if p.dtype!=np.int64: return _A(y,p)
    pos,neg=_pn(y,p); pos,neg=pos[::-1],neg[::-1]; tp=np.cumsum(pos); n=tp+np.cumsum(neg); k=pos>0
    return float((pos[k]*(tp[k]/n[k])).sum()/tp[-1])
