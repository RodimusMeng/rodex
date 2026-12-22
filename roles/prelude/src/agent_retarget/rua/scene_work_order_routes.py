"""Route source-grounded scene work without replacing released inputs."""
import fcntl
import hashlib
import json
from pathlib import Path

from agent_retarget.common import digest, dump

from .scene_reconstruction_artifacts import (compiled_reconstruction, reconstruction_prompt,
                                             reconstruction_response, reconstruction_terminal, retained_reconstruction)
from .prelude_semantic_handoff import SourceOperation
from .program import InfrastructureToolError, ToolFeedbackError
from .prelude_usdcraft import USDCraftGeneration, record_dispatch


def _asset_lookup(finding):
    return {"tool": "query_scene_assets", "arguments": {"query": finding},
            "use": "Start with verified candidate geometry; compare actual function and dimensions."}


def retained_routes_compatible(retained, current):
    """Retain legacy route identity when only a deterministic display hint was added.

    Original work order files remain immutable. In particular, a changed
    finding, action, asset identity, source binding, or arbitrary extra field
    may not pass as a legacy route.
    """
    if retained == current:
        return True
    if not isinstance(current, dict) or not isinstance(retained, dict):
        return False
    findings = current.get("review_findings")
    if not isinstance(findings, list) or not all(isinstance(row, dict) for row in findings):
        return False
    projected = []
    additions = 0
    for row in findings:
        candidate = dict(row)
        if "asset_lookup" in candidate:
            finding = candidate.get("finding")
            if (not isinstance(finding, str)
                    or "query_scene_assets" not in candidate.get("available_actions", [])
                    or candidate["asset_lookup"] != _asset_lookup(finding)):
                return False
            del candidate["asset_lookup"]
            additions += 1
        projected.append(candidate)
    # The previous format had no asset_lookup on any finding. A partial or
    # edited projection still fails the exact whole-order equality check.
    return additions > 0 and retained == dict(current, review_findings=projected)


def order_routes(operation, findings, body_bindings, objects, *, usdcraft_geometry_only=False):
    body_owner = {row["body_name"]: row["object_id"] for row in body_bindings}
    routes = []
    for handle, finding in findings.items():
        owners = {body_owner[body] for body in finding.get("model_bodies", []) if body in body_owner}
        if finding.get("task_relevant") is False:
            choices = ["assess_scene_relevance"]
        elif owners:
            choices = ["audit_scene_geometry", "rebuild_source_collision",
                       "reconstruct_scene_usdcraft_asset"]
        else:
            choices = ["reconstruct_observed_surface", "create_scene_template",
                       "generate_scene_usdcraft_asset"]
        member_order = finding.get("construction_order")
        if member_order and not owners:
            choices = ["query_scene_assets","inspect_asset_geometry","create_scene_template",
                       "generate_scene_usdcraft_asset","register_scene_background"]
        if usdcraft_geometry_only:
            choices = [choice for choice in choices if choice not in (
                "rebuild_source_collision", "reconstruct_observed_surface", "create_scene_template")]
        routes.append({
            "finding_handle": handle, "finding": finding["entity"], "status": finding["status"],
            **({"card_entity":finding["card_entity"]} if finding.get("construction_order") else {}),
            "bound_objects": sorted(owners), "available_actions": choices,
            **({"asset_lookup": _asset_lookup(finding["entity"])}
               if "query_scene_assets" in choices and isinstance(finding["entity"], str) else {}),
            **({"dispatch": "Reuse a source-supported catalogue asset after checking working geometry and placement. "
                "Fit independent instances for separately handled rigid targets. For bulk materials verify the rigid donor, receiving region and transfer orientation. "
                "Put a single measured block under a resting object if it only needs an initial support height. Use USDCraft for a missing functional shape."}
                if member_order and not owners else {}),
        })
    return {
        "source_task_card": operation.binding,
        "released_assets": sorted(objects),
        "scene_entities": [{"id": entry["id"], "name": entry["name"],
                            "disposition": entry["disposition"]}
                           for entry in operation.card["entities"]],
        "review_findings": routes,
        "criteria": {
            "reuse": "Retain qualified released assets and frozen state.",
            "collision_only": "If the released surface has the structure, rebuild source-local collision.",
            "functional": "If cited source shows absent structure, reconstruct from released mesh and original view.",
            "missing": "Use the formal USDCraft author for missing assets. Reuse a measured registered plane when only horizontal support matters; reconstruct an edge or multiple levels only if the operation uses them.",
        },
        **({"geometry_author": "usdcraft"} if usdcraft_geometry_only else {}),
        "authorization": "Routing suggestions carry no scene, dynamics, or semantic acceptance.",
    }


def source_geometry_input(source, workspace):
    """Make a geometry-only OBJ derivative for releases with unresolved texture libraries."""
    source = Path(source)
    if source.suffix.lower() != ".obj":
        return source
    from .scene_appearance import released_texture
    if released_texture(source):
        return source
    lines = source.read_bytes().splitlines(keepends=True)
    remove = {b"mtllib", b"usemtl"}
    present = [line.lstrip().split(None, 1)[0] for line in lines if line.strip()]
    if not remove.intersection(present):
        return source
    copy = workspace / "source_geometry_only.obj"
    geometry = b"".join(
        line for line in lines if not line.strip() or line.lstrip().split(None, 1)[0] not in remove
    )
    if copy.is_file():
        if copy.read_bytes() != geometry:
            raise ValueError("Changed material-free source derivative")
    else:
        copy.write_bytes(geometry)
    return copy


class InterruptedSceneAuthor(InfrastructureToolError):
    def __init__(self,folder,receipt):
        super().__init__('Validated reconstruction checkpoint available in '+folder.name)
        self.handle=folder.name
        self.receipt=receipt


def reconstruction_blocker(receipt, expected_provider):
    """Return the author's recorded diagnostic for a completed blocked work order."""
    path = Path(receipt)
    try:
        row, noisy = reconstruction_terminal(path.read_text())
        terminal_log = path.with_suffix('.log').read_text().rstrip().splitlines() if noisy else []
    except (OSError, ValueError):
        return None
    if not isinstance(row, dict) or (row.get('status'), row.get('pipeline'), row.get('provider')) != (
            'failed', 'reconstruction', expected_provider):
        return None
    error = row.get('error')
    if not isinstance(error, str):
        return None
    kind, _, detail = error.partition(': ')
    if noisy and (not terminal_log or not terminal_log[-1].endswith(f'error_type={kind}')):
        return None
    if kind == 'ReconstructionBlockedError' and detail:
        return detail.splitlines()[0]
    if kind == 'RuntimeError' and detail.startswith('Generation assets must export a floating root; '):
        return ('The native installer expects an exported floating root (BaseMode.FLOATING). '
                'Keep the observed bearing function and internal attachments. Choose a fixed scene '
                'placement at installation when the source shows a stationary support.')


def reconstruct_object(source, image, *, object_id, requirement, up_axis, front_axis, config, workspace, functional_context=None):
    from .author_detail import DETAIL_POLICY
    from .functional_pair_author import EFFORT
    if front_axis is not None and up_axis[-1:] == front_axis[-1:]:
        raise ToolFeedbackError(
            f'USDCraft source axes must be orthogonal: up_axis={up_axis}, front_axis={front_axis}. '
            'Choose an evidenced perpendicular axis or leave front_axis unspecified.')
    worker = USDCraftGeneration(**config)
    src_sig, img_sig = digest(source), digest(image)
    serial = dict(object_id=object_id, released_mesh_sha256=src_sig,
                  source_image_sha256=img_sig, metric_units=1.0,
                  up_axis=up_axis, front_axis=front_axis, requirement=requirement,
                  model=worker.model, reasoning_effort=EFFORT, detail_policy=DETAIL_POLICY, launcher_sha256=digest(worker.command[0]),
                  adapter_sha256=digest(__file__), artifact_verifier_sha256=digest(Path(__file__).with_name('scene_reconstruction_artifacts.py')),
                  provider_sha256=digest(worker.checkout/'usdcraft/reconstruction/provider_command.py'),
                  geometry_tool_sha256=digest(worker.checkout/'usdcraft/pipeline/provider/harness.py'))
    from .scene_appearance import released_texture
    if texture := released_texture(source):
        serial['source_material_sha256'] = texture['input_sha256']
    if worker.route:
        serial['account_route']=worker.route
    if functional_context is not None:
        serial['functional_context'] = functional_context
        serial['continuation_implementation'] = digest(Path(__file__).with_name('author_continuation.py'))
        serial['functional_adapter_sha256'] = digest(Path(__file__).with_name('functional_pair_author.py'))
    key = hashlib.sha256(json.dumps(serial, sort_keys=True).encode()).hexdigest()
    folder = workspace / ("usdcraft_mesh_" + key[:20])
    folder.mkdir(parents=True, exist_ok=True)
    # A retry after transport failure and a second dispatcher must observe the same
    # completed receipt before either can launch the paid author.
    with (folder/'claim.lock').open('a') as claim:
        fcntl.flock(claim,fcntl.LOCK_EX)
        try:
            return _run_claimed(worker,folder,serial,source,image,object_id,requirement,up_axis,
                                front_axis,functional_context,key,src_sig,img_sig)
        except InfrastructureToolError as exc:
            author_receipt = folder/'author.json'
            if blocker := reconstruction_blocker(author_receipt, worker.provider):
                raise ToolFeedbackError(f'USDCraft returned an unresolved work order. {blocker} Receipt {author_receipt}') from exc
            if functional_context is not None and author_receipt.is_file():
                from .prelude_delivery import bind
                from .author_continuation import resume_validated_author
                ref=bind(folder/'author.json')
                try: checkpoint=resume_validated_author(ref)
                except (OSError,ValueError,KeyError,StopIteration): raise exc
                proof=folder/'AUTHOR_INTERRUPTED.json'
                dump(proof,dict(failed_author=ref,checkpoint=checkpoint['notes']['author_continuation'],
                                target=object_id,source=functional_context['source']))
                raise InterruptedSceneAuthor(folder,bind(proof)) from exc
            raise


def _prior_committed_author(folder, evidence, checkout, provider):
    # Reuse a completed sibling when only the host transport implementation
    # changed. The original asset, RGB, author model and all work-order fields
    # must still match.
    implementation = {'launcher_sha256', 'adapter_sha256', 'artifact_verifier_sha256',
                      'geometry_input', 'continuation_implementation'}
    def identity(value):
        result = {key: item for key, item in value.items() if key not in implementation}
        if 'account_route' in result:
            result['account_route'] = {key: item for key, item in result['account_route'].items()
                                       if key != 'max_concurrent_requests'}
        return result

    requested = identity(evidence)
    for prior in folder.parent.glob('usdcraft_mesh_*/INPUT.json'):
        if prior.parent == folder or not (prior.parent/'author.json').is_file():
            continue
        value = json.loads(prior.read_bytes())
        if identity(value) != requested or digest(value['geometry_input']) != value['geometry_input_sha256']:
            continue
        output = prior.parent/'author.json'
        candidate = retained_reconstruction(output, checkout, provider)
        if candidate is not None:
            return candidate, dict(input=dict(path=str(prior),sha256=digest(prior)),
                                   author=dict(path=str(output),sha256=digest(output)))
        try:
            terminal,_=reconstruction_terminal(output.read_text())
        except (OSError,ValueError,TypeError):
            continue
        if (terminal.get('pipeline'),terminal.get('status'),terminal.get('provider')) != ('reconstruction','failed',provider):
            continue
        # An implementation change can alter the work-order key without a
        # changed requested asset. Continue the exact retained vendor draft via
        # the existing recovery consumer before any new author dispatch.
        from .prelude_delivery import bind,read
        from .author_continuation import resume_validated_author
        with (prior.parent/'claim.lock').open('a') as previous_claim:
            try:fcntl.flock(previous_claim,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise InfrastructureToolError('The exact prior author work order still owns its claim') from exc
            if read(bind(prior))!=value or (prior.parent/'RESULT.json').exists():
                raise InfrastructureToolError('The exact prior author work order changed')
            failed=bind(output)
            try:checkpoint=resume_validated_author(failed)
            except (OSError,ValueError,KeyError,StopIteration) as exc:
                raise InfrastructureToolError('The retained original author has no verified resumable draft') from exc
            proof=prior.parent/'AUTHOR_INTERRUPTED.json'
            receipt=dict(failed_author=failed,checkpoint=checkpoint['notes']['author_continuation'],
                         target=value['object_id'],source=value['functional_context']['source'])
            if proof.is_file():
                if read(bind(proof))!=receipt:raise InfrastructureToolError('Changed retained author continuation receipt')
            else:dump(proof,receipt)
            raise InterruptedSceneAuthor(prior.parent,bind(proof))
    return None


def _run_claimed(worker,folder,serial,source,image,object_id,requirement,up_axis,front_axis,
                 functional_context,key,src_sig,img_sig):
    geometry = source_geometry_input(source, folder)
    receipt = folder / "INPUT.json"
    evidence = dict(serial, source=str(source), geometry_input=str(geometry),
                    geometry_input_sha256=digest(geometry), source_image=str(image))
    if receipt.exists() and json.loads(receipt.read_text()) != evidence:
        raise ValueError("Changed Reconstruction inputs")
    dump(receipt, evidence)
    existing = folder / "RESULT.json"
    if existing.is_file():
        result = json.loads(existing.read_text())
        for path, sha in result["compiled_sha256"].items():
            if digest(path) != sha:
                raise ValueError("Retained Reconstruction result changed")
        if result.get("compiled_urdf") and result.get("promotion_transaction_id"):
            return result
    author = folder / "author.json"
    reused = None if author.is_file() else _prior_committed_author(folder, evidence, worker.checkout, worker.provider)
    if author.is_file():
        result = reconstruction_response(author, worker.checkout, worker.provider)
    elif reused is not None:
        result, provenance = reused
        dump(folder/'RETAINED_AUTHOR.json', provenance)
    else:
        options = [f"--up-axis={up_axis}"]
        if front_axis is not None:
            options.append(f"--front-axis={front_axis}")
        if functional_context is not None:
            import os
            packet = folder/'FUNCTIONAL_PAIR.json'
            dump(packet, functional_context)
            worker.environment = dict(os.environ, DEX_USDCRAFT_FUNCTIONAL_PAIR=str(packet),
                                      DEX_USDCRAFT_FUNCTIONAL_PAIR_SHA256=digest(packet))
            profile = list(functional_context['profile'])
            effort = profile.index('--reasoning') + 1
            profile[effort] = serial['reasoning_effort']
            options.extend(profile)
        else:
            options.extend(['--reasoning',serial['reasoning_effort'],'--api-style','responses'])
        requirement = reconstruction_prompt(requirement, functional_context, serial.get('detail_policy'))
        record_dispatch("usdcraft_reconstruction", key)
        result = worker._invoke(
            ["reconstruction", str(geometry), "--image", str(image),
             "--repo-root", str(worker.checkout), "--model", worker.model,
             "--meters-per-unit", "1", "--timeout", str(worker.timeout_s),
             "--label", object_id, "--keep-workspace", "--json", *options,
             "--prompt", requirement,
             "--guidance", "Preserve verified external source geometry and real scale. "
             "Use the original RGB to constrain functional surfaces. Report uncertain hidden geometry. "
             "This is a candidate; official mesh, GT, dynamics and source inputs remain frozen."],
            folder, "author",
        )
    if (result.get("status"), result.get("pipeline"), result.get("provider")) != (
        "reconstruction_ready", "reconstruction", worker.provider
    ):
        raise InfrastructureToolError("Reconstruction has no completed artifact from the assigned provider")
    record = Path(result["record_dir"]).resolve(strict=True)
    if not record.is_relative_to(worker.checkout):
        raise InfrastructureToolError("Reconstruction result leaves the installed checkout")
    compiled = compiled_reconstruction(result, worker.checkout)
    result = dict(candidate_handle=folder.name, source_object_id=object_id,
                  source_mesh_sha256=src_sig, original_rgb_sha256=img_sig,
                  compile_record=str(record), **compiled,
                  source_gt_unchanged=True, independently_reviewed=False,
                  scene_installation="Qualify source-local functional collision and check actual full scene.")
    dump(existing, result)
    return result


def reconstruct_from_review(work, object_id, finding_handle, image_handle, up_axis, front_axis, reason, *, scene_handle=None, repair_scope=None, measurement=None):
    work.verify()
    operation = SourceOperation(work.plan["source_task_card"], Path(work.plan["manifest"]))
    raw_owner = work.plan.get('prelude_raw_origin') and work.cfg.get('prelude_mainline_v1')
    if measurement and not raw_owner:raise ToolFeedbackError('Use the installed raw owner scene for a bound repair measurement.')
    member = next((entity for entity in operation.card["entities"] if entity["id"] == object_id), None)
    if object_id not in work.source.meshes or member is None:
        choices=[entity['id'] for entity in operation.card['entities'] if entity['id'] in work.source.meshes]
        raise ToolFeedbackError("Choose the released component to be repaired, not a mechanism group or guessed name. "
                                "Available source components: "+str(choices)+
                                ". For a fixed authored fixture use its exact parent_registration.")
    if raw_owner and scene_handle is not None:
        from .prelude_delivery import bind, read

        scene = work.scenes.get(scene_handle)
        if not scene:
            raise ToolFeedbackError("Select the installed scene on which you measured the object defect.")
        revision = read(dict(path=scene["revision"], sha256=scene["sha256"]))
        handoff = read(bind(revision["handoff"]))
        bindings = bind(Path(handoff["prepared"])/"BINDINGS.json")
        if (handoff["source_task_card"] != operation.binding
                or handoff["input_sha256"].get(bindings["path"]) != bindings["sha256"]):
            raise ValueError("The selected scene does not bind the current card and actual objects.")
        bound = next((row for row in read(bindings) if row["object_id"] == object_id), None)
        if not bound:
            raise ToolFeedbackError("The source object has no installed body on this scene.")
        finding = dict(entity=member["name"], card_entity=object_id, status="incorrect",
                       authority="Prelude owner diagnosis on the selected actual scene",
                       model_bodies=[bound["body_name"]], geometry_function=reason, required_change=reason)
    else:
        finding = work.entity(finding_handle)
        qualified = next((order for order in work.scene_work_order_routes["review_findings"]
                          if order["finding_handle"] == finding_handle), None)
        eligible = ("incorrect", "uncertain") if raw_owner else ("incorrect",)
        if qualified is None or object_id not in qualified["bound_objects"] or finding["status"] not in eligible:
            raise ToolFeedbackError("Use the released object bound to this scene finding. Describe the observed geometry failure.")
    original = {row["image_handle"]: row for row in work.observations.image_records()}
    for bundle in work.views.values():
        for handle in bundle["image_handles"]:
            original[handle] = work.images[handle]["record"]
    if image_handle not in original or (image_handle not in work.seen() and (
            not raw_owner or image_handle not in work.received_originals(original))):
        raise ToolFeedbackError("Cite an original RGB handle received by this Prelude role.")
    image, = work.image_paths([image_handle])
    if digest(image) != original[image_handle]["image_sha256"]:
        raise ValueError("Changed source RGB")
    if raw_owner:
        from .prelude_oakink_raw import repair_reviewed_asset

        return repair_reviewed_asset(work,operation,object_id,finding,image,up_axis,front_axis,reason,
                                     scene_handle=scene_handle, repair_scope=repair_scope, measurement=measurement)
    work.reserve("asset_queries")
    requirement = (
        f"Reviewed finding: {finding['entity']}. {finding.get('required_change') or finding['geometry_function']}\n"
        "Use the observed object relations, input RGB and source GT to identify the required interface motion "
        "and intended contacts. Choose a repair that preserves them in the compiled MuJoCo collision model."
    )
    if work.plan.get('prelude_raw_origin'):
        from .prelude_oakink_raw import repair_reviewed_asset
        return repair_reviewed_asset(work,operation,object_id,finding,image,up_axis,front_axis,reason)
    pair = None
    if pair_order := work.cfg.get('functional_pair_order'):
        from .functional_pair_author import context
        reviews=[item for item in work.scenes.values() if item.get('review')]
        previous=({'path':reviews[-1]['review'],'sha256':reviews[-1]['review_sha256']} if reviews else None)
        pair = context(pair_order,work.source.original_source_id,object_id,work.source.meshes[object_id],parent_scene_review=previous)
    else:
        from .functional_pair_author import scene_pair_context
        pair = scene_pair_context(operation, work.source, object_id, finding)
    if pair is None:
        requirement += f"\nBuilder diagnosis and suggested repair for investigation: {reason}"
    else:
        pair['notes']['builder_observation'] = {
            'reported_defect_and_suggested_repair': reason,
            'authority': 'Prior diagnosis and proposed edit; choose the smallest function-preserving repair.',
        }
    try:
        return reconstruct_object(Path(work.source.meshes[object_id]),Path(image),object_id=object_id,
            requirement=requirement,up_axis=up_axis,front_axis=front_axis,config=work.cfg["usdcraft_generation"],
            workspace=work.root,functional_context=pair)
    except InterruptedSceneAuthor as stopped:
        return dict(status='author_interrupted',author_handle=stopped.handle,checkpoint=stopped.receipt,
                    next_tool='resume_interrupted_scene_author',compiled_candidate=False)


def resume_from_work_order(work,author_handle,reason):
    import re
    from .prelude_delivery import bind,read
    from .author_continuation import resume_validated_author
    if re.fullmatch(r'usdcraft_mesh_[0-9a-f]{20}',author_handle) is None:
        raise ToolFeedbackError('Use the author_handle returned for this case.')
    folder=work.root/author_handle
    stopped=read(bind(folder/'AUTHOR_INTERRUPTED.json'))
    original=read(bind(folder/'INPUT.json'))
    context = original.get('functional_context') or {}
    if work.cfg.get('prelude_mainline_v1') and context.get('notes', {}).get('parent_registration'):
        from .scene_asset_patch import resume_patch

        return resume_patch(work, stopped, original, reason)
    if (stopped['source']!=work.source.original_source_id or original['functional_context']['order']!=work.cfg['functional_pair_order']
        or stopped['target'] not in work.source.meshes or digest(work.source.meshes[stopped['target']])!=original['released_mesh_sha256']
        or digest(original['source_image'])!=original['source_image_sha256']):
        raise ValueError('The interrupted author belongs to a changed source, image or work order')
    prior=[s for s in work.scenes.values() if s.get('review')]
    feedback=None
    if prior:
        feedback={'path':prior[-1]['review'],'sha256':prior[-1]['review_sha256']}
        read(feedback)
    packet=resume_validated_author(stopped['failed_author'],feedback=feedback)
    try:
        return reconstruct_object(work.source.meshes[stopped['target']],original['source_image'],
            object_id=stopped['target'],requirement=original['requirement']+'\nReason to resume: '+reason,
            up_axis=original['up_axis'],front_axis=original['front_axis'],config=work.cfg['usdcraft_generation'],
            workspace=work.root,functional_context=packet)
    except InterruptedSceneAuthor as later:
        return dict(status='author_interrupted',author_handle=later.handle,checkpoint=later.receipt,
                    next_tool='resume_interrupted_scene_author',compiled_candidate=False)
