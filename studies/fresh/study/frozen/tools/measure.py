"""Post-service audits. Compute separation on the actual float32 addresses."""
from hashlib import sha256
import numpy as np
from rayguard.endpoint import rounded_endpoint_flags
from rayguard.profiles import endpoint_pixels
from rayguard.sample import sample as reference_sample,quantize
from service import T

def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def bitcount(x):
    return sum(int(np.count_nonzero(x & (1<<j))) for j in range(4))

def complete_blocks(mask,size):
    m=mask[32:96,32:96]
    return int(m.reshape(64//size,size,64//size,size).all(axis=(1,3)).sum())

def gap_squared(xyz):
    sq=[]
    for axis in (0,1):
        delta=np.diff(xyz.astype(np.float64),axis=axis)
        sq.append(np.einsum('...i,...i->...',delta,delta).ravel())
    return np.concatenate(sq)

def mark(endangered,wide,mask):
    a=mask[:(endangered.shape[0]-1)*wide].reshape(endangered.shape[0]-1,wide)
    b=mask[a.size:].reshape(endangered.shape[0],wide-1)
    endangered[:-1]|=a
    endangered[1:]|=a
    endangered[:,:-1]|=b
    endangered[:,1:]|=b

def evaluate(name,result,baseline,vol,origin,baseline_info=None):
    p,d,v,flags,lim,status,stack=[result[k] for k in ('p','d','v','flags','lim','status','stack')]
    before=baseline['flags']
    old=baseline['lim']
    a,b=d.astype(float),baseline['d'].astype(float)
    angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b),axis=-1),np.einsum('...i,...i->...',a,b)))
    initial=np.sqrt(gap_squared(p))
    if (initial==0).any():
        # A ratio relative to a zero center gap is undefined; keep counts for absolute gaps.
        den=np.where(initial>0,initial,np.nan)
    else:
        den=initial
    endangered=np.zeros_like(v)
    stats=[]
    squared_ref=[]
    for j,t in enumerate(T):
        squared=gap_squared(p+t*d)
        if baseline_info is None:
            squared_ref.append(squared)
            ref=squared
        else:
            ref=baseline_info[-1][j]
        values=np.sqrt(squared)
        violation_count=int((squared<np.minimum(ref,.25**2)).sum())
        newly_near=int(((squared<.25**2)&(ref>=.25**2)).sum())
        close=values<.25
        mark(endangered,v.shape[1],close)
        relative=values/den
        stats.append(dict(offset=float(t),pairs=len(values),near=int(close.sum()),
                          gap_violations=violation_count,newly_near=newly_near,
                          large=int((values>1.5).sum()),compressed=int((relative<.25).sum()),
                          expanded=int((relative>1.1).sum()),median=float(np.median(values)),
                          p95=float(np.percentile(values,95)),relative_p95=float(np.nanpercentile(relative,95))))
    rounded=rounded_endpoint_flags(p,d,T,v)
    incident=endpoint_pixels(rounded[0]|rounded[1])
    positive=(status==3)
    full=positive.all(axis=0)
    spaced=full&~endangered
    accepted=spaced&~incident
    base_bits,base_full,base_spaced,base_kept=(rounded,full,spaced,accepted) if baseline_info is None else baseline_info[:4]
    born=np.any((rounded&~base_bits)!=0,axis=0)
    previously_clear=~base_bits.any(axis=0)
    new_tip=previously_clear & rounded.any(axis=0)
    loss=np.maximum(np.minimum(old,13.5)-np.minimum(lim,13.5),0)
    metrics=dict(
        geometry_only=vol is None,
        profiles=v.size,total_samples=status.size,
        supported=status.size if vol is not None else None,
        analytic_cells=int(np.count_nonzero(flags)),analytic_triangles=bitcount(flags),
        core_cells=int(np.count_nonzero(flags[32:96,32:96])),
        new_analytic_cells=int(((flags>0)&(before==0)).sum()),
        new_analytic_sites=int(np.count_nonzero(flags&~before)),
        new_analytic_triangles=bitcount(flags&~before),
        new_tip_sites=int(born.sum()),new_tip_cells=int(new_tip.sum()),
        new_tip_cells_prior_model_clear=int((new_tip&(before==0)).sum()),
        new_tip_triangles=bitcount(rounded&~base_bits),
        rounded_tip_cells=int(rounded.any(axis=0).sum()),
        rounded_tip_failed_rays=int(incident.sum()),
        center_max=float(np.linalg.norm(p.astype(float)-baseline['p'],axis=-1).max()),
        max_tilt=float(angle.max()),mean_tilt=float(angle.mean()),above10=int((angle>10).sum()),
        signed_intervals_shorter=int(((lim<old)&(lim<=13.5)).sum()),
        max_interval_loss=float(loss.max()),
        positive=int(positive.sum()),
        gained=int((positive&(baseline['status']==1)).sum()),
        lost=int((~positive&(baseline['status']==3)).sum()),
        full=int(full.sum()),new_full=int((full&~base_full).sum()),lost_full=int((~full&base_full).sum()),
        full_spaced=int(spaced.sum()),spaced_gained=int((spaced&~base_spaced).sum()),
        spaced_lost=int((~spaced&base_spaced).sum()),
        accepted=int(accepted.sum()),accepted_gained=int((accepted&~base_kept).sum()),
        accepted_lost=int((~accepted&base_kept).sum()),
        inner_accepted=int(accepted[32:96,32:96].sum()),
        blocks_16=complete_blocks(accepted,16),blocks_32=complete_blocks(accepted,32),
        center_gap_median=float(np.median(initial)),center_gap_zero=int((initial==0).sum()),
        near_pairs=sum(r['near'] for r in stats),near_rays=int(endangered.sum()),
        gap_violations=sum(r['gap_violations'] for r in stats),
        newly_near=sum(r['newly_near'] for r in stats),
        per_layer=stats,diagnostics=result['diagnostics'],rays_sha=digest(d),
        stack_sha=digest(stack) if stack is not None else None,
        model_status_sha=digest(status),accepted_mask_sha=digest(accepted))
    if vol is not None:
        raw,ok=reference_sample(vol,origin,p,d,T,v)
        if not ok.all(): raise ValueError('Reference sampler incomplete')
        metrics['different_integer_samples']=int(np.count_nonzero(quantize(raw,vol.dtype)!=stack))
        if metrics['different_integer_samples']:
            raise ValueError('Fast sampler failed exact uint8 parity')
    return metrics,(rounded,full,spaced,accepted,squared_ref)
