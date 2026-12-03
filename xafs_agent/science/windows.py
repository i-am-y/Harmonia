from .integrity import finite

def checked_window(requested, support, tolerance=0.2):
    lo,hi=requested; dlo,dhi=support
    if not all(finite(v) for v in (lo,hi,dlo,dhi)) or lo<0 or hi<=lo or dhi<=dlo:
        raise ValueError('Invalid k window or data support')
    if hi>dhi+tolerance or lo<dlo-tolerance:
        raise ValueError(f'Requested k window {requested} exceeds data support {support}; choose a supported window')
    effective=[max(lo,dlo),min(hi,dhi)]
    if effective[1]<=effective[0]: raise ValueError('No usable k interval')
    return {'requested_k_window':list(requested),'data_k_support':list(support),
            'effective_k_window':effective,'small_endpoint_clamp':effective!=list(requested)}
