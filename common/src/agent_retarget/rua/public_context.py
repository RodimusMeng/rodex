"""Restrict host refreshes to teacher hints and public semantic snapshots."""
SEMANTIC_FIELDS={
    'episode_semantic_card','semantic_card_revision_count',
    'semantic_card_current_reference_version','semantic_claims_require_current_recheck',
    'semantic_card_is_not_acceptance',
}


def validate_public_update(update):
    if not isinstance(update,dict) or not update or set(update)-({'coach_guidance'}|SEMANTIC_FIELDS):
        raise ValueError('Public refresh may contain only coach guidance and public semantic snapshot fields')
    present=set(update)&SEMANTIC_FIELDS
    if present and present!=SEMANTIC_FIELDS:
        raise ValueError('Semantic snapshot must be a complete attributed group')
    if present:
        card=update['episode_semantic_card']
        if not isinstance(card,dict) or card.get('schema')!='dex-episode-semantics-v1':
            raise ValueError('Public episode semantic card schema required')
        if update['semantic_card_is_not_acceptance'] is not True or card.get('semantic_card_is_not_reference_acceptance') is not True:
            raise ValueError('Semantic claims cannot grant acceptance')
        count=update['semantic_card_revision_count']
        version=update['semantic_card_current_reference_version']
        if type(count)is not int or count<0 or not isinstance(version,str) or not version:
            raise ValueError('Current semantic version and cumulative revision count required')
        if update['semantic_claims_require_current_recheck'] is not (card.get('reference_version')!=version):
            raise ValueError('Semantic revision freshness flag is inconsistent')
        if 'source_observation' in card or 'revisions' in card:
            raise ValueError('Refresh uses compact claims; detailed evidence stays in explicit inspection tools')
    return update
