"""Continue the exact USDCraft work order after a validated transport interruption."""
from pathlib import Path

from agent_retarget.common import verified_digest
from .author_continuation import resume_validated_author
from .prelude_delivery import read
from .scene_work_order_routes import InterruptedSceneAuthor, reconstruct_object


def reconstruct_with_recovery(source, image, *, functional_context, **options):
    packet = functional_context
    seen = set()
    previous_remaining = None
    while True:
        try:
            return reconstruct_object(source, image, functional_context=packet, **options)
        except InterruptedSceneAuthor as interruption:
            receipt = read(interruption.receipt)
            folder = Path(options['workspace']).resolve() / interruption.handle
            request = read({'path': str(folder/'INPUT.json'), 'sha256': verified_digest(folder/'INPUT.json')})
            failed = receipt['failed_author']
            if (Path(interruption.receipt['path']).resolve() != folder/'AUTHOR_INTERRUPTED.json'
                    or Path(failed['path']).resolve() != folder/'author.json'
                    or receipt['source'] != packet['source'] or receipt['target'] != options['object_id']
                    or request['functional_context'] != packet or request['object_id'] != receipt['target']
                    or verified_digest(source) != request['released_mesh_sha256']
                    or verified_digest(image) != request['source_image_sha256'] or failed['sha256'] in seen):
                raise ValueError('Interrupted USDCraft work order changed or repeated') from interruption
            resumed = resume_validated_author(failed)
            checkpoint = resumed['notes']['author_continuation']
            remaining = checkpoint['remaining_turns']
            if (resumed['order'] != functional_context['order'] or checkpoint != receipt['checkpoint']
                    or remaining <= 0 or (previous_remaining is not None and remaining >= previous_remaining)):
                raise ValueError('USDCraft continuation lost its order or made no progress') from interruption
            seen.add(failed['sha256'])
            previous_remaining = remaining
            packet = resumed
