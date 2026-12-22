"""Validate and apply privately scoped object/hand goals for target-hand IK."""
from pathlib import Path
import hashlib
import json

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def _bound(record, name, hashes):
    binding=record[name]
    path=Path(binding["path"]).resolve(strict=True)
    expected=binding["sha256"]
    if hashes.get(str(path))!=expected or digest(path)!=expected:
        raise ValueError(f"Unbound kinematic objective dependency: {name}")
    return path,expected


def load_objectives(source, model_sha256, initialization_sha256):
    record=source.get("kinematic_objective_artifacts")
    if record is None:
        return None
    hashes=source["input_sha256"]
    spec,spec_sha=_bound(record,"object_right_hand_wipe_target_binding",hashes)
    data,data_sha=_bound(record,"object_right_hand_wipe_targets",hashes)
    receipt,receipt_sha=_bound(record,"same_candidate_contact_geometry_verification",hashes)
    read_binding=json.loads(spec.read_text())
    verification=json.loads(receipt.read_text())
    original=source["reference_artifact"]
    identity={
        "model_sha256":model_sha256,
        "initialization_sha256":initialization_sha256,
        "original_motion_sha256":original["source_motion_sha256"],
        "original_hand_geometry_sha256":original["source_geometry_sha256"],
    }
    if (any(read_binding.get(k)!=v for k,v in identity.items()) or
        read_binding["kinematic_targets_sha256"]!=data_sha or
        read_binding["calibration_receipt_sha256"]!=receipt_sha or
        verification.get("same_mjb_board_normal_motion_geometry_passed") is not True or
        verification.get("model_sha256")!=model_sha256 or
        verification.get("initialization_sha256")!=initialization_sha256 or
        verification.get("source_motion_sha256")!=original["source_motion_sha256"]):
        raise ValueError("Kinematic objective is not verified on the original source and accepted scene")
    return {
        "binding":{"path":str(spec),"sha256":spec_sha},
        "target":{"path":str(data),"sha256":data_sha},
        "identity":identity,
        "source_interval_s":read_binding["first_and_last_affected_source_time_s"],
        "affected_frames":read_binding["affected_frames"],
    }


def solve_arrays(motion, geometry, objectives, active_hands):
    if objectives is None:
        return motion,geometry
    if "right" not in active_hands:
        raise ValueError("The supplied right-hand kinematic target needs the active right hand")
    with np.load(objectives["target"]["path"],allow_pickle=False) as target:
        frame_ids=motion["frame_ids"]
        clock=motion["source_time_s"]
        if (not np.array_equal(frame_ids,target["frame_ids"]) or
            not np.array_equal(frame_ids,geometry["frame_ids"]) or
            not np.array_equal(clock,target["source_time_s"])):
            raise ValueError("Source, hand and local retarget objectives must share the original source clock")
        shell=target["wipe_target_mask"]
        selected=np.flatnonzero(shell)
        if (shell.dtype!=np.bool_ or shell.shape!=clock.shape or len(selected)!=objectives["affected_frames"] or
            len(selected)==0 or 0 in selected or
            [float(clock[selected[0]]),float(clock[selected[-1]])]!=objectives["source_interval_s"]):
            raise ValueError("Local kinematic override must be confined to the verified contact interval")
        eraser=str(target["eraser_object_id"].item())
        board=str(target["board_object_id"].item())
        objects=list(motion["object_ids"])
        if eraser==board or not {eraser,board}<=set(objects):
            raise ValueError("Both target objects must be source-bound and distinct")
        moved=objects.index(eraser);stationary=objects.index(board)
        world_from_source=motion["world_from_source"]
        original_eraser=world_from_source @ motion["object_transforms"][:,moved]
        original_board=world_from_source @ motion["object_transforms"][:,stationary]
        eraser_target=target["eraser_world_T_target"]
        hand_target=target["right_hand_world_joint_targets_m"]
        source_rotation=world_from_source[:3,:3]
        original_hand=geometry["right_joints"] @ source_rotation.T+world_from_source[:3,3]
        if (eraser_target.shape!=original_eraser.shape or hand_target.shape!=original_hand.shape or
            not np.isfinite(eraser_target).all() or not np.isfinite(hand_target).all() or
            not np.array_equal(target["board_world_T_source_unchanged"],original_board) or
            not np.array_equal(eraser_target[:,:3,:3],original_eraser[:,:3,:3]) or
            not np.array_equal(eraser_target[:,3],original_eraser[:,3]) or
            not np.array_equal(eraser_target[~shell],original_eraser[~shell]) or
            not np.array_equal(hand_target[~shell],original_hand[~shell])):
            raise ValueError("Kinematic objective changed a source prefix, body rotation or other object")
        delta_world=eraser_target[selected,:3,3]-original_eraser[selected,:3,3]
        if not np.allclose(hand_target[selected]-original_hand[selected],delta_world[:,None,:],rtol=0,atol=1e-12):
            raise ValueError("The supplied right-hand target must preserve the actual carried-object grasp")
        delta_source=delta_world @ source_rotation

    private_motion=dict(motion)
    private_geometry=dict(geometry)
    private_motion["object_transforms"]=motion["object_transforms"].copy()
    private_motion["object_transforms"][selected,moved,:3,3]+=delta_source
    wrist_key="right_wrist_positions" if "right_wrist_positions" in motion else "rh__tsl"
    private_motion[wrist_key]=motion[wrist_key].copy()
    private_motion[wrist_key][selected]+=delta_source
    private_geometry["right_joints"]=geometry["right_joints"].copy()
    private_geometry["right_joints"][selected]+=delta_source[:,None,:]
    return private_motion,private_geometry
