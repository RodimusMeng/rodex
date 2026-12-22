"""Reopen original inputs from a versioned, portable OakInk2 source identity."""
import hashlib
import json


def locator(revision, row):
    fields=('motion','hand_geometry','camera','body_context','task_context','rgb','annotation','assets')
    if not row['all_modalities_verified'] or any(row['modalities'].get(k,{}).get('verified') is not True for k in fields):
        raise ValueError('OakInk2 source has incomplete input verification')
    assets=json.dumps(row['remote_assets'],sort_keys=True,separators=(',',':')).encode()
    return dict(schema='oakink2-remote-source-v1',release=revision,source=row['source_sequence'],
                split=row['split'],source_frames=row['source_frames'],file_hashes=row['file_hashes'],
                annotation_sha256=row['modalities']['annotation']['sha256'],
                asset_index_sha256=hashlib.sha256(assets).hexdigest())


def open_original(binding, *, dataset=None):
    from .oakink2_dataset import OakInk2InteractionDataset
    source=binding['source']
    if dataset is None:
        dataset=OakInk2InteractionDataset('oakink2',binding['split'],[source],remote=True)
    if not dataset.remote or source not in dataset.source_sequences:
        raise ValueError('Remote source or split is unavailable')
    registry=dataset._registry
    expected=locator(registry['official_release_revision'],dataset._records_by_source[source])
    if binding!=expected:
        raise ValueError('OakInk2 release, split, identities or file hashes changed')
    return dataset,source
