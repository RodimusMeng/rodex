"""Explicit binding between a released mesh frame and an installed body.

Matrices use column vectors, metres, and passive coordinate-map naming.
A body_from_source transform maps a point from a released object's local
coordinates into the native body which carries its visual and collision meshes.
"""

from pathlib import Path
import hashlib
import json
import re

import numpy as np


SCHEMA = "dex-native-source-frame-registration-v1"
_HASH = re.compile(r"[0-9a-f]{64}")
_LINK_ORIGIN = "registered_source_origin_in_link_m"
_LINK_RPY = "raw_axes_in_link_rpy"
_ASSET_AXES = "source_xyz_to_link_xyz"


def _digest(value, label):
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"Source-frame registration requires a SHA-256 for {label}")
    return value


def _rigid(value):
    pose = np.asarray(value, dtype=float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-9, rtol=0)
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-9, rtol=0)
        or np.linalg.det(pose[:3, :3]) <= 0
    ):
        raise ValueError("Source-to-body registration must be a proper metric rigid transform")
    return pose


def _asset_basis(metadata):
    if _ASSET_AXES not in metadata:
        return None
    rows = metadata[_ASSET_AXES]
    allowed = {axis: vector for axis, vector in zip("xyz", np.eye(3), strict=True)}
    allowed.update({f"-{axis}": -vector for axis, vector in zip("xyz", np.eye(3), strict=True)})
    if not isinstance(rows, (list, tuple)) or len(rows) != 3 or any(
        not isinstance(axis, str) or axis not in allowed for axis in rows
    ):
        raise ValueError("Author asset axes must give a signed permutation of x, y and z")
    result = np.eye(4)
    result[:3, :3] = [allowed[axis] for axis in rows]
    return _rigid(result)


def _link_transform(metadata):
    if _LINK_ORIGIN not in metadata and _LINK_RPY not in metadata:
        return None
    if _LINK_ORIGIN not in metadata or _LINK_RPY not in metadata:
        raise ValueError("A source-to-link author declaration needs both its origin and its axes")
    from scipy.spatial.transform import Rotation

    origin = np.asarray(metadata[_LINK_ORIGIN], dtype=float)
    rpy = np.asarray(metadata[_LINK_RPY], dtype=float)
    if origin.shape != (3,) or rpy.shape != (3,) or not np.isfinite(rpy).all():
        raise ValueError("Source-to-link origin and RPY must each have three finite coordinates")
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    result[:3, 3] = origin
    return _rigid(result)


def declared_source_frame_transforms(body_mapping, model_metadata, link_metadata):
    """Read metric source-to-link transforms from the checked author declarations."""
    default = _asset_basis(model_metadata)
    matrices = {
        object_id: _link_transform(link_metadata.get(body, {}))
        for object_id, body in body_mapping.items()
    }
    if default is None and all(matrix is None for matrix in matrices.values()):
        return {}
    resolved = {}
    for object_id, matrix in matrices.items():
        declared = default if matrix is None else matrix
        if declared is None:
            raise ValueError(f"Incomplete author source-frame registration for {object_id}")
        resolved[object_id] = declared
    return resolved


def make_source_frame_registration(
    *,
    author_model_sha256,
    compiled_urdf_sha256,
    native_model_sha256,
    body_mapping,
    source_mesh_sha256,
    model_metadata,
    link_metadata,
):
    """Normalize the checked author's declarations into a hash-bound install record.

    link_metadata is keyed by the native/URDF link name in body_mapping.
    A per-link transform takes precedence over a declared asset-wide basis.
    Lack of any declaration preserves compatibility for an existing asset.
    """
    matrices = declared_source_frame_transforms(body_mapping, model_metadata, link_metadata)
    if not matrices:
        return None
    components = {
        object_id: {
            "body_name": body_mapping[object_id],
            "source_mesh_sha256": _digest(source_mesh_sha256.get(object_id), object_id),
            "body_from_source_m": matrix.tolist(),
        }
        for object_id, matrix in matrices.items()
    }
    return {
        "schema": SCHEMA,
        "author_model_sha256": _digest(author_model_sha256, "author model"),
        "compiled_urdf_sha256": _digest(compiled_urdf_sha256, "compiled URDF"),
        "native_model_sha256": _digest(native_model_sha256, "emitted native model"),
        "components": components,
    }


def source_frame_bindings(record, *, source_mesh_sha256=None):
    """Validate the installed asset identity and get the per-object transforms."""
    registration = record.get("source_frame_registration")
    if registration is None:
        return {}
    if registration.get("schema") != SCHEMA:
        raise ValueError("Unknown native source-frame registration schema")
    if registration.get("native_model_sha256") != record["model_sha256"]:
        raise ValueError("Source-frame registration belongs to a different native model")
    evidence = record.get("evidence") or {}
    native = evidence.get("native") or {}
    hashes = native.get("input_sha256", {})
    author = _digest(registration.get("author_model_sha256"), "author model")
    urdf = _digest(registration.get("compiled_urdf_sha256"), "compiled URDF")
    if evidence.get("source_frame_author_model_sha256") != author:
        raise ValueError("Source-frame declaration is not bound to the imported author model")
    if not any(value == urdf and Path(path).suffix == ".urdf" for path, value in hashes.items()):
        raise ValueError("Source-frame declaration is not bound to the imported URDF")
    components = registration.get("components", {})
    body_mapping = record["body_mapping"]
    if components.keys() != body_mapping.keys():
        raise ValueError("Every tracked component must have an explicit source-frame binding")
    matrices = {}
    for object_id, body in body_mapping.items():
        component = components[object_id]
        if component["body_name"] != body:
            raise ValueError(f"Source-frame registration names the wrong body for {object_id}")
        source_hash = _digest(component.get("source_mesh_sha256"), object_id)
        if source_mesh_sha256 is not None and source_hash != source_mesh_sha256.get(object_id):
            raise ValueError(f"Source-frame registration belongs to another released mesh for {object_id}")
        matrices[object_id] = _rigid(component["body_from_source_m"])
    return matrices


def native_body_targets(record, source_poses, *, bindings=None):
    if bindings is None:
        bindings = source_frame_bindings(record)
    return {
        key: np.asarray(pose) @ np.linalg.inv(bindings[key]) if key in bindings else pose
        for key, pose in source_poses.items()
    } if bindings else source_poses


def source_pose_from_body(world_from_body, body_from_source=None):
    if body_from_source is None:
        return world_from_body
    return np.asarray(world_from_body) @ np.asarray(body_from_source)


def native_free_velocity(world_from_source, source_linear, world_angular, body_from_source=None):
    """Shift world linear velocity to the native free origin, then rotate angular velocity."""
    if body_from_source is None:
        return source_linear, world_from_source[:3, :3].T @ world_angular
    world_from_body = world_from_source @ np.linalg.inv(np.asarray(body_from_source))
    source_to_body_world = world_from_body[:3, 3] - world_from_source[:3, 3]
    linear_at_body = source_linear + np.cross(world_angular, source_to_body_world)
    return linear_at_body, world_from_body[:3, :3].T @ world_angular


def _transform_pose_vectors(body_poses, bindings, *, to_native):
    active = [(i, row["body_from_source_m"]) for i, row in enumerate(bindings)
              if "body_from_source_m" in row]
    if not active:
        return body_poses
    from scipy.spatial.transform import Rotation

    result = np.asarray(body_poses, dtype=float).copy()
    if result.ndim < 2 or result.shape[-2:] != (len(bindings), 7):
        raise ValueError("Expected one native xyz+wxyz observation per object binding")
    for i, transform in active:
        frame = _rigid(transform)
        if to_native:
            frame = np.linalg.inv(frame)
        native = result[..., i, :]
        quaternion = native[..., 3:].reshape(-1, 4)
        rotation = Rotation.from_quat(quaternion[:, [1, 2, 3, 0]])
        offset = rotation.apply(frame[:3, 3]).reshape(native[..., :3].shape)
        native[..., :3] += offset
        source = (rotation * Rotation.from_matrix(frame[:3, :3])).as_quat()
        native[..., 3:] = source[:, [3, 0, 1, 2]].reshape(native[..., 3:].shape)
    return result



def source_pose_observations(body_poses, bindings):
    """Return observed released-object xyz+wxyz from native body xyz+wxyz."""
    return _transform_pose_vectors(body_poses, bindings, to_native=False)


def native_pose_targets(source_poses, bindings):
    """Map canonical object xyz+wxyz targets into native body pose targets."""
    return _transform_pose_vectors(source_poses, bindings, to_native=True)

def source_frame_point_world(data, binding, point_source_m):
    body = int(binding["body_id"])
    point = np.asarray(point_source_m, dtype=float)
    frame = binding.get("body_from_source_m")
    if frame is not None:
        frame = np.asarray(frame)
        point = frame[:3, :3] @ point + frame[:3, 3]
    return data.xmat[body].reshape(3, 3) @ point + data.xpos[body]


def authored_install_registration(author_result, native, body_mapping, source_mesh_sha256):
    """Read source-frame values from the real checked compiler, when present."""
    artifact_hashes = author_result["compiled_sha256"]
    reports = [path for path in artifact_hashes if Path(path).name == "compile_report.json"]
    if not reports:
        return None
    if len(reports) != 1:
        raise ValueError("Ambiguous compiler receipt for source-frame registration")
    report_path, = reports
    report_data = Path(report_path).read_bytes()
    if hashlib.sha256(report_data).hexdigest() != artifact_hashes[report_path]:
        raise ValueError("Source-frame compiler receipt changed after author promotion")
    declarations = json.loads(report_data).get("source_frame_metadata")
    if declarations is None:
        return None
    author_paths = [path for path in artifact_hashes if Path(path).name == "model.py"]
    if len(author_paths) != 1:
        raise ValueError("Source-frame metadata requires one checked author model")
    author_path, = author_paths
    author_hash = artifact_hashes[author_path]
    if hashlib.sha256(Path(author_path).read_bytes()).hexdigest() != author_hash:
        raise ValueError("Author model changed after source-frame metadata was compiled")
    urdf_hash = artifact_hashes[author_result["compiled_urdf"]]
    if (declarations["author_model_sha256"] != author_hash
            or declarations["compiled_urdf_sha256"] != urdf_hash):
        raise ValueError("Source-frame metadata does not describe the promoted author compilation")
    registration = make_source_frame_registration(
        author_model_sha256=author_hash,
        compiled_urdf_sha256=urdf_hash,
        native_model_sha256=native["sha256"],
        body_mapping=body_mapping,
        source_mesh_sha256=source_mesh_sha256,
        model_metadata=declarations.get("model_meta", {}),
        link_metadata=declarations.get("link_meta", {}),
    )
    if registration is not None:
        registration["author_artifact_sha256"] = {
            report_path: artifact_hashes[report_path],
            author_path: author_hash,
        }
    return registration


def source_body_transform(data, binding):
    body = int(binding["body_id"])
    transform = np.eye(4)
    transform[:3, :3] = data.xmat[body].reshape(3, 3)
    transform[:3, 3] = data.xpos[body]
    return source_pose_from_body(transform, binding.get("body_from_source_m"))
