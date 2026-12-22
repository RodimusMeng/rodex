"""Reuse Prelude's calibrated RGB support tools in a reference repair role."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from agent_retarget.common import digest, dump
from .image_delivery import verify_received_images
from .prelude_rgb_support import support_tools
from .program import Tool, ToolFeedbackError


def bind(output, manifest, camera, metric, gravity, register_scene, *, scenes=None, allowed_tools=None):
    root=Path(output)
    ledger=root/'RGB_EVIDENCE.json'
    images=json.loads(ledger.read_text()) if ledger.is_file() else {}
    for entry in images.values():
        if digest(entry['path'])!=entry['record']['image_sha256']:
            raise ValueError('Retained calibrated scene evidence changed')
    received=set()

    def record(kind, value):
        return hashlib.sha256(json.dumps([kind,value],sort_keys=True,default=str).encode()).hexdigest()

    def publish(path, row):
        root.mkdir(parents=True,exist_ok=True)
        entry=dict(path=str(path),record=row)
        previous=images.setdefault(row['image_handle'],entry)
        if previous!=entry:
            raise ValueError('Calibrated scene evidence handle changed')
        dump(ledger,images)

    state=SimpleNamespace(root=root,manifest=manifest,received_handles=received,
        _record=record,_publish_image=publish,
        perception=SimpleNamespace(plan=dict(rgb_support_map=dict(path=camera['receipt'],
            sha256=camera['receipt_sha256'])),metric_manifest=metric,gravity_path=gravity))
    inspect, fit, round_support, rectangular_support = support_tools(state)

    def propose(patches,reason):
        result=fit.function(patches,reason)
        scene=root/'supports'/result['scene_candidate']
        return register_scene(scene,result)

    def receive(rows):
        received.update(row['image_handle'] for row in rows if row['image_handle'] in images)

    if images:
        for receipt in sorted((root.parent/'session').glob('round_*/model/RECEIVED_IMAGES.json')):
            receive(verify_received_images(receipt))

    tools = [inspect, Tool(fit.name,fit.description,propose,fit.arguments,fit.returns)]
    if scenes is not None and (allowed_tools is None or round_support.name in allowed_tools):
        def fit_round(scene_handle, component_id, fit_views, holdout_views, physical_rim, reason,
                      visual_style='plain', effective_working_scope=None):
            if scene_handle not in scenes:
                raise ToolFeedbackError('Choose a current calibrated support scene handle')
            result = round_support.function(component_id, fit_views, holdout_views, physical_rim, reason,
                                            parent=Path(scenes[scene_handle]), visual_style=visual_style,
                                            effective_working_scope=effective_working_scope)
            return register_scene(root/'supports'/result['scene_candidate'], result)

        schema = dict(round_support.arguments,
            properties=dict(round_support.arguments['properties'], scene_handle=dict(type='string')),
            required=[*round_support.arguments['required'], 'scene_handle'])
        tools.append(Tool(round_support.name, round_support.description,
                          fit_round, schema, round_support.returns))
    if scenes is not None and (allowed_tools is None or rectangular_support.name in allowed_tools):
        def fit_rectangle(scene_handle, component_id, fit_edges, holdout_edges, reason):
            if scene_handle not in scenes:
                raise ToolFeedbackError('Choose a current calibrated support scene handle')
            result = rectangular_support.function(component_id, fit_edges, holdout_edges, reason,
                                                  parent=Path(scenes[scene_handle]))
            return register_scene(root/'supports'/result['scene_candidate'], result)

        schema = dict(rectangular_support.arguments,
            properties=dict(rectangular_support.arguments['properties'], scene_handle=dict(type='string')),
            required=[*rectangular_support.arguments['required'], 'scene_handle'])
        tools.append(Tool(rectangular_support.name, rectangular_support.description,
                          fit_rectangle, schema, rectangular_support.returns))
    return tools, images, receive
