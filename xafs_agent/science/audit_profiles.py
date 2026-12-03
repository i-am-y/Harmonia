"""Explicit applicability of legacy empirical priors; no fitted-data tuning."""
VERSION = 'audit-applicability-1.0'
PROFILES = {'legacy_standard_reference_v2', 'reference_structure_v1'}


def resolve_profile(fit):
    cfg = fit.get('scientific_model') or {}
    legacy = fit.get('schema_version') != 'xafs-fit-v4'
    name = cfg.get('audit_profile', 'legacy_standard_reference_v2' if legacy else 'reference_structure_v1')
    if name not in PROFILES:
        raise ValueError('Unknown audit_profile: ' + str(name))
    role = cfg.get('audit_role', 'target_sample')
    if role not in {'target_sample', 'calibration_standard'}:
        raise ValueError('Unknown audit_role')
    if role == 'calibration_standard' and cfg.get('standard_cn_fixed') is not True:
        raise ValueError('Interpreting amplitude as standard S02 requires explicit fixed standard CN')
    temperature = cfg.get('temperature')
    # This is model temperature, never an inferred experimental measurement.
    room_temperature_prior = temperature is None or (isinstance(temperature, (int, float)) and not isinstance(temperature, bool) and 250 <= temperature <= 350)
    return dict(version=VERSION, name=name, role=role,
        amplitude_is_standard_S02=name == 'legacy_standard_reference_v2' or role == 'calibration_standard',
        apply_room_temperature_disorder_floor=name == 'legacy_standard_reference_v2' or room_temperature_prior,
        model_temperature_K=temperature,
        temperature_provenance='Configured model assumption; experimental temperature not independently established.',
        threshold_provenance=dict(status='legacy_empirical_priors_not_independently_revalidated',
            source='xafs_agent/science/gate.py; archived pre-repair source in SI/S090_20261001_PhysicalDecisionCodeAudit/sources',
            independent_material_specific_validation=False),
        applicability='Reference-structure comparison, not a universal test of physical possibility. No material/bond-specific thresholds have been inferred.',
        missing_environment_metadata='Bond class, phase, experimental temperature, orientation and transferability require separate review.')
