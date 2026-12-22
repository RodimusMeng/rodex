"""Canonical source index with separate material and RGB availability.

This references existing verified release artifacts; it copies no raw data and
does not alter any downloader ledger. Material evidence is not robot success.
"""
from pathlib import Path
import hashlib, json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_registry(data_root, reports_root):
    data_root, reports_root = Path(data_root), Path(reports_root)
    reports = {name: json.loads((reports_root / (name + '.json')).read_text())
               for name in ('MATERIAL', 'READER_AUDIT')}
    catalog = json.loads((data_root / 'catalog/sources.json').read_text())['rows']
    count = len(catalog)
    if len({r['source_sequence'] for r in catalog}) != count: raise ValueError('Duplicate source identity')
    if not reports['MATERIAL'].get('complete') or reports['MATERIAL']['completed_sources'] != count:
        raise ValueError('Complete released motion material required')
    if reports['READER_AUDIT'].get('status') != 'complete' or reports['READER_AUDIT']['verified_sources'] != count:
        raise ValueError('Full-source reader audit required')
    window_index = data_root / 'catalog/full_release_training_windows.json'
    windows = json.loads(window_index.read_text())
    if not windows.get('material_complete'): raise ValueError('Incomplete window catalog')
    material = {r['source_sequence']: r for r in reports['MATERIAL']['records']}
    rgb_path = reports_root / 'RGB_OBSERVATION.json'
    rgb_report = json.loads(rgb_path.read_text()) if rgb_path.exists() else {}
    rgb = {r['source_sequence']: r for r in rgb_report.get('records', [])}
    historical_path = data_root / 'catalog/cohort.json'
    historical = {r['source_sequence'] for r in json.loads(historical_path.read_text())['rows']} if historical_path.exists() else set()
    # Prior full-source optimization is exposure even when absent from the old
    # short-clip cohort. Scan provenance, never infer exposure from success.
    for path in (data_root.resolve().parents[1] / 'outputs').glob('oakink2_long_horizon*/*/protocol.json'):
        prior=json.loads(path.read_text())
        if prior.get('source_sequence'):historical.add(prior['source_sequence'])
    roles = dict(motion='motion.npz', hand_geometry='hand_geometry.npz', camera='camera.npz',
                 camera_metadata='camera.json', body_context='body_context.npz',
                 task_context='release_task_context.json', source_windows='release_training_windows.json')
    sources = []
    for row in catalog:
        source = row['source_sequence']; folder = data_root / 'sequences' / source
        record = material[source]; files = {}; hashes = {}; modalities = {}
        for role, name in roles.items():
            path = folder / name
            expected = record['output_hashes'].get(name)
            if not path.is_file() or not expected: raise ValueError(f'Material missing: {source}/{name}')
            files[role] = str(path.relative_to(data_root)); hashes[role] = expected
            if role not in ('camera_metadata', 'source_windows'):
                modalities[role] = dict(verified=True, file=files[role], sha256=expected,
                    verification_scope='Existing complete material and full-source reader audit')
        image_index = folder / 'rgb_archive_index.json'; image_record = rgb.get(source, {})
        verified = image_index.exists() and image_record.get('image_index_sha256') == sha(image_index)
        if verified:
            files['rgb_image_index'] = str(image_index.relative_to(data_root))
            hashes['rgb_image_index'] = image_record['image_index_sha256']
        modalities['rgb'] = dict(verified=bool(verified), status='verified_original_images' if verified else 'not_yet_verified',
                                 optional=True, evidence_record=bool(image_record))
        sources.append(dict(source_sequence=source, split=row['split'], files=files, file_hashes=hashes,
            source_frames=record['frames'], operation_count=record['operations'], modalities=modalities,
            historical_exposure=source in historical or row.get('debug_only', False),
            all_modalities_verified=all(m['verified'] for m in modalities.values())))
    rgb_count = sum(s['modalities']['rgb']['verified'] for s in sources)
    return dict(schema_version='oakink2-source-dataset-v2', material_complete=True,
        complete=bool(rgb_count == count), all_modalities_complete=bool(rgb_count == count),
        default_required_modalities=['motion'], source_count=count, rgb_source_count=rgb_count,
        window_count=len(windows['rows']), window_index='catalog/full_release_training_windows.json',
        window_index_sha256=sha(window_index), source_index='catalog/sources.json',
        source_index_sha256=sha(data_root / 'catalog/sources.json'), sources=sources,
        evidence_hashes={name: sha(reports_root / (name + '.json')) for name in reports},
        source_frames=reports['MATERIAL']['source_frames'],
        unit='Original source episode; windows and source splits are metadata views.',
        physical_functional_success_established=False, models_trained=False)
