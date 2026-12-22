"""Bind a USDCraft Reconstruction to its promoted physics materialization."""
import json
from pathlib import Path
from xml.etree import ElementTree

from agent_retarget.common import verified_digest as digest


def compiled_asset(result, checkout, pipeline):
    checkout = Path(checkout).resolve(strict=True)
    record = Path(result["record_dir"]).resolve(strict=True)
    if record.parent != (checkout / "data/records").resolve() or record.name != result["record_id"]:
        raise ValueError("USDCraft returned a different record")
    header_path = record / "record.json"
    header = json.loads(header_path.read_bytes())
    rev_id = header["active_revision_id"]
    if not rev_id or Path(rev_id).name != rev_id:
        raise ValueError("Invalid revision identifier")
    revision = record / "revisions" / rev_id
    manifest = revision / (pipeline + ".json")
    data = json.loads(manifest.read_bytes())
    model = (revision / "model.py").resolve(strict=True)
    if (data["record_id"], data["revision_id"], data["run_id"], data["pipeline"], data["status"]) != (
        record.name, rev_id, result["run_id"], pipeline, pipeline + "_ready"
    ) or Path(result["model_path"]).resolve(strict=True) != model or digest(model) != data["model_sha256"]:
        raise ValueError("Changed reconstruction author or revision")
    material = (checkout / "data/cache/record_materialization" / record.name).resolve(strict=True)
    report_path = (revision / data["compile_report"]).resolve(strict=True)
    if report_path != material / "compile_report.json":
        raise ValueError("Reconstruction points outside its compiled materialization")
    report = json.loads(report_path.read_bytes())
    if (report["record_id"] != record.name or (checkout / report["model_path"]).resolve() != model
            or report["usdcraft"]["promotion_transaction_id"] != data["usdcraft"]["promotion_transaction_id"]):
        raise ValueError("Compiler and author promotion differ")
    if report.get("status") != "success":
        raise ValueError(f'USDCraft compile failed for {rev_id}: {report_path}')
    published = report["artifacts"]
    names = [name for name in published if Path(name).suffix.lower() == ".urdf"]
    if len(names) != 1:
        raise ValueError(f'Expected one published URDF in {report_path}, got {names}')
    urdf = (material / names[0]).resolve(strict=True)
    if not urdf.is_relative_to(material) or digest(urdf) != published[names[0]]:
        raise ValueError(f'Compiled URDF differs from {report_path}')
    root = ElementTree.parse(urdf).getroot()
    if root.tag != "robot" or root.find("./link/collision/geometry") is None:
        raise ValueError("Compiled asset has no physical collision geometry")
    paths = {header_path, manifest, model, report_path, urdf}
    for ref in root.findall(".//mesh") + root.findall(".//texture[@filename]"):
        asset = (urdf.parent / ref.attrib["filename"]).resolve(strict=True)
        if not asset.is_relative_to(material) or not asset.is_file():
            raise ValueError("Compiled dependency leaves asset directory")
        key = str(asset.relative_to(material))
        if published.get(key) != digest(asset):
            raise ValueError(f'Compiled dependency {key} differs from {report_path}')
        paths.add(asset)
    return dict(compiled_urdf=str(urdf), compiled_sha256={str(p): digest(p) for p in sorted(paths)},
                promotion_transaction_id=data["usdcraft"]["promotion_transaction_id"])


def compiled_reconstruction(result, checkout):
    return compiled_asset(result, checkout, 'reconstruction')


def reconstruction_prompt(requirement, functional_context, detail_policy=None):
    from .author_detail import author_prompt
    requirement = author_prompt(requirement, detail_policy)
    if functional_context is None:
        return requirement
    files = functional_context['files']
    sdk_meshes = (' For a signed OBJ needed in model.py, read pair/sdk_asset_paths.json and use its '
                  'mesh_filename with Mesh and AssetContext.from_script(__file__).'
                  if any(name.lower().endswith('.obj') for name in files) else '')
    return (requirement + '\n' + json.dumps(functional_context['notes'], ensure_ascii=False)
            + '\nRead the actual mating meshes, measured installed-scene feedback and prior author code with read_file: '
            + ', '.join(files) + sdk_meshes)


def reconstruction_terminal(text):
    """Read one terminal record after any non-JSON author diagnostics."""
    try:
        return json.loads(text), False
    except json.JSONDecodeError:
        lines = text.rstrip().splitlines()
        if len(lines) < 2:
            raise
        for line in lines[:-1]:
            if not line.lstrip().startswith(('{', '[')):
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                continue
            raise ValueError('ambiguous terminal result')
        return json.loads(lines[-1]), True


def reconstruction_response(path, checkout, expected_provider):
    """Recover a noisy CLI publication only when it belongs to this exact work order."""
    from .program import InfrastructureToolError

    try:
        result, noisy = reconstruction_terminal(path.read_text())
    except (OSError, ValueError) as exc:
        raise InfrastructureToolError(f'Unverified Reconstruction result at {path}: {exc}') from exc
    if noisy:
        try:
            if (result['pipeline'], result['status'], result['provider']) != (
                    'reconstruction', 'reconstruction_ready', expected_provider):
                raise ValueError('no published result for the assigned provider')
            rid = result['run_id']
            if Path(rid).name != rid or not rid.startswith('recon_'):
                raise ValueError('invalid run identifier')
            local = checkout / 'data/local'
            work = (local / 'reconstruction_author_runs' / rid).resolve(strict=True)
            vendor = (local / 'reconstruction_runs' / rid).resolve(strict=True)
            if (work.parent != (local / 'reconstruction_author_runs').resolve() or
                    vendor.parent != (local / 'reconstruction_runs').resolve() or
                    Path(result['workspace_dir']).resolve(strict=True) != work):
                raise ValueError('invalid author workspace')
            request = json.loads((vendor / 'request.json').read_bytes())
            order = json.loads(path.with_name('INPUT.json').read_bytes())
            frozen = vendor / 'approved_inputs'
            manifest = json.loads((frozen / 'manifest.json').read_bytes())
            geometry = request['source']
            if (request['run_id'] != rid or request['pipeline'] != 'reconstruction' or
                    request['approved_fingerprint'] != manifest['approved_fingerprint'] or
                    request['label'] != order['object_id'] or
                    request['request_text'] != reconstruction_prompt(order['requirement'], order.get('functional_context'), order.get('detail_policy')) or
                    geometry['up_axis'] != order['up_axis'] or geometry['front_axis'] != order['front_axis'] or
                    geometry['meters_per_unit'] != order['metric_units'] or
                    digest(order['source']) != order['released_mesh_sha256']):
                raise ValueError('author work order differs from the frozen request')
            entry, = (x for x in manifest['source']['files'] if x.get('entry'))
            for row, actual, original, signature in (
                    (entry, geometry['path'], order['geometry_input'], order['geometry_input_sha256']),
                    (manifest['semantic_image'], request['semantic_image']['path'], order['source_image'], order['source_image_sha256'])):
                staged = (frozen / row['frozen_path']).resolve(strict=True)
                if (Path(actual).resolve() != Path(original).resolve() or
                        Path(row['original_path']).resolve() != Path(original).resolve() or
                        not staged.is_relative_to(frozen) or
                        row['sha256'] != signature or digest(staged) != signature or digest(original) != signature):
                    raise ValueError('source mesh or RGB differs from the bound input')
            # The caller verifies the promoted model, compiler transaction and all loaded
            # dependencies before exposing any candidate. Bind the terminal to this process too.
            import re
            end = path.with_suffix('.log').read_text().rstrip().splitlines()[-1]
            matched = re.search(r"activity=completed \| status=reconstruction_ready \| record_id='([^']+)'$", end)
            if not matched or matched[1] != result['record_id']:
                raise ValueError('author process has no matching completion receipt')
        except (OSError, TypeError, KeyError, IndexError, ValueError) as exc:
            raise InfrastructureToolError(f'Unverified Reconstruction result at {path}: {exc}') from exc
    if not isinstance(result, dict) or result.get('provider') != expected_provider:
        raise InfrastructureToolError(f'Unexpected Reconstruction status or provider at {path}')
    return result




def retained_reconstruction(path, checkout, provider):
    """Read the exact output committed before the subprocess reported a cleanup error."""
    try:
        result = reconstruction_response(path, checkout, provider)
        log = path.with_suffix('.log').read_text()
        record = result.get('record_id')
        activity = f"activity=completed | status=reconstruction_ready | record_id={record!r}"
        if (result.get('status') != 'reconstruction_ready' or not record
                or not any(line.endswith(activity) for line in log.splitlines())
                or 'OSError: [Errno 39] Directory not empty' not in log
                or 'playwright_chromiumdev_profile-' not in log):
            return None
        compiled_reconstruction(result, checkout)
        return result
    except (OSError, KeyError, ValueError, TypeError, RuntimeError):
        return None
