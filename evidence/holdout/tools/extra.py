"""Additional exploratory continuous-interval safety diagnostics, separate from locked score.

Compare signed side lengths of the component containing zero, clipped to the
requested half depth. Preserve the distinction between a root exactly at an
endpoint and an open interval spanning the full requested range.
"""
import numpy as np

def interval_changes(ref,other,half=13.5):
    assert ref.shape==other.shape and ref.shape[-1]==2 and (ref>=0).all() and (other>=0).all()
    # Lengths are clipped. A closed point at depth==half remains unsafe, hence
    # track full-span status separately even if interval length has not changed.
    delta=np.minimum(other,half)-np.minimum(ref,half)
    newly_closed=(ref>half)&(other<=half)
    lost=(delta<0)|newly_closed
    gained=(delta>0)|((ref<=half)&(other>half))
    return dict(clipped_sides_shorter=int(lost.sum()),
                clipped_sides_longer=int(gained.sum()),
                clipped_rays_any_shorter=int(lost.any(-1).sum()),
                clipped_sides_shorter_above_1e_9=int(((delta < -1e-9)|newly_closed).sum()),
                newly_closed_sides=int(newly_closed.sum()),
                worst_side_loss=float(np.maximum(-delta,0).max()),
                max_side_gain=float(np.maximum(delta,0).max()),
                total_lost_length=float(np.maximum(-delta,0).sum()),
                total_gained_length=float(np.maximum(delta,0).sum()))


def compare_independent(limits,independent,depth):
    half=float(np.abs(depth).max())
    error=np.abs(np.minimum(limits,half)-np.minimum(independent,half))
    side=(depth>=0).astype(np.intp)
    valid_v1=(limits[...,side]>np.abs(depth))
    valid_direct=(independent[...,side]>np.abs(depth))
    return dict(independent_length_error_max=float(error.max()),
                independent_length_mismatch_above_1e_8=int((error>1e-8).sum()),
                independent_full_side_mismatch=int(((limits>half)!=(independent>half)).sum()),
                independent_depth_disagreement=int((valid_v1!=valid_direct).sum()))
