"""Describe observed failures without assigning an untested physical cause."""
import re
from .integrity import finite


def describe_failures(fit, verdict):
    rows=fit.get('shells') or [];rows=rows if isinstance(rows,list) else [];nearest={}
    for s in rows:
        if not isinstance(s,dict): continue
        if finite(s.get('R_eff_crystal')):
            site=s.get('site_index',0);nearest[site]=min(nearest.get(site,float('inf')),s['R_eff_crystal'])
    findings=[]
    issues=verdict.get('integrity_issues') or []
    for issue in issues:
        findings.append(dict(code=issue['code'],scope='input_integrity',path=issue['path'],
            observed_message=issue['message'],cause_status='not_identified',site_index=None,path_label=None))
    for text in ([] if issues else (verdict.get('diagnostics') or {}).get('all_hard_failures',verdict.get('hard_failures') or [])):
        match=re.match(r'shell(\d+)\b',text);row=None;scope='global_or_input'
        if match and 0<int(match[1])<=len(rows) and isinstance(rows[int(match[1])-1],dict):
            row=rows[int(match[1])-1];r=row.get('R_eff_crystal');n=nearest.get(row.get('site_index',0))
            scope='nearest_site_sphere' if finite(r) and n is not None and r<=n+.3 else 'outer_selected_path'
        lower=text.lower()
        code=next((code for token,code in [('r-factor','residual_above_profile'),('amplitude/','amplitude_outside_profile'),
            ('de0','energy_shift_outside_profile'),('sigma2','disorder_outside_profile'),('bond length','distance_reference_mismatch'),
            ('|dr|','distance_shift_outside_profile'),('under-determined','insufficient_information'),('optimizer','optimizer_failure')]
            if token in lower),fit.get('error_code','other_gate_failure'))
        findings.append(dict(code=code,scope=scope,path_label=row.get('path_label') if row else None,
                             site_index=row.get('site_index') if row else None,observed_message=text,
                             cause_status='not_identified'))
    summary=fit.get('quantity_summary')
    summary=summary if isinstance(summary,dict) else {}
    cal=summary.get('calibration')
    cal=cal if isinstance(cal,dict) else {}
    return dict(version='failure-attribution-1.1',findings=findings,
        calibration_required_for_CN=cal.get('status')!='declared_reviewed_external',
        intervention_limits=dict(model_controls=['kmin','kmax','rmin','rmax','kweight','rbkg'],
             host_controls=['CIF/sample identity','distance/disorder model','site weights','independent calibration','reference definitions'],
             coupling='kweight is used both in autobk preprocessing and in the fitted Fourier transform.'),
        note='These are observed violations under the configured reference profile, not proof of a wrong window, wrong edge, wrong phase or bad normalization. Outer paths are still part of the fitted model and cannot be silently discarded.')
