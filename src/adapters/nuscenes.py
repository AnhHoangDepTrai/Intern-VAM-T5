"""Ingest nuScenes v1.0-mini from a TGZ or an extracted devkit directory."""

import json
import tarfile
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

try:
    from isal import igzip as gzip
except ImportError:
    import gzip

from src.adapters.base import BaseDatasetAdapter, run_cli
from src.adapters.store import blob, checked_member, ingest_snapshot
from src.utils.security import safe_resolve_path, sha256_file

VERSION = "v1.0-mini"
PREFIX = f"nuscenes:{VERSION}:"
METADATA = {
    "scene",
    "sample",
    "sample_data",
    "ego_pose",
    "calibrated_sensor",
    "sensor",
    "sample_annotation",
    "instance",
    "category",
}


def transforms_wxyz(rotations, translations):
    """Batch T_parent_from_child from the native nuScenes quaternion order."""
    q = np.asarray(rotations, dtype=np.float64)
    norms = np.linalg.norm(q, axis=1)
    if not np.isfinite(norms).all() or (norms < 1e-12).any():
        raise ValueError("Invalid nuScenes rotation")
    w, x, y, z = (q / norms[:, None]).T
    result = np.zeros((len(q), 4, 4))
    result[:, 0, :3] = np.column_stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y))
    )
    result[:, 1, :3] = np.column_stack(
        (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x))
    )
    result[:, 2, :3] = np.column_stack(
        (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    )
    result[:, :3, 3] = translations
    result[:, 3, 3] = 1
    if not np.isfinite(result).all():
        raise ValueError("Invalid nuScenes transform")
    return result


def _index(rows):
    indexed = {row["token"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate nuScenes token")
    return indexed


def _matrices(rows):
    poses = transforms_wxyz([r["rotation"] for r in rows], [r["translation"] for r in rows])
    return dict(zip(_index(rows), poses))


def _read_source(root: Path):
    metadata, payloads = {}, {}
    if root.is_dir():
        for name in METADATA:
            with safe_resolve_path(root, f"{VERSION}/{name}.json").open("rb") as file:
                metadata[name] = json.load(file)
        return metadata, payloads

    # Metadata có thể nằm sau payload. Băm ngay khi gặp file để chỉ quét TGZ một lượt.
    with gzip.open(root, "rb") as stream, tarfile.open(fileobj=stream, mode="r:") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            member = checked_member(entry.name)
            parent, _, filename = member.rpartition("/")
            name = filename.removesuffix(".json")
            if parent == VERSION and name in METADATA and filename.endswith(".json"):
                if name in metadata:
                    raise ValueError(f"Duplicate metadata: {member}")
                metadata[name] = json.load(archive.extractfile(entry))
            elif member.startswith(("samples/", "sweeps/")):
                if member in payloads:
                    raise ValueError(f"Duplicate payload: {member}")
                with archive.extractfile(entry) as file:
                    digest = sha256()
                    while chunk := file.read(1024 * 1024):
                        digest.update(chunk)
                payloads[member] = digest.hexdigest(), entry.size
    if missing := METADATA.difference(metadata):
        raise ValueError(f"Missing nuScenes tables: {sorted(missing)}")
    return metadata, payloads


def _frames(metadata, max_scenes):
    scenes = metadata["scene"][:max_scenes]
    selected = {s["token"] for s in scenes}
    grouped = defaultdict(list)
    for sample in metadata["sample"]:
        if sample["scene_token"] in selected:
            grouped[sample["scene_token"]].append(sample)
    frames = {}
    for scene in scenes:
        samples = sorted(grouped[scene["token"]], key=lambda s: s["timestamp"])
        if len(samples) != scene["nbr_samples"]:
            raise ValueError(f"Incomplete scene: {scene['name']}")
        for index, sample in enumerate(samples):
            token = sample["token"]
            if token in frames:
                raise ValueError("Duplicate nuScenes sample")
            frames[token] = {
                "dataset": "nuscenes",
                "source_version": VERSION,
                "scene_id": PREFIX + scene["token"],
                "frame_id": PREFIX + token,
                "frame_index": index,
                "source_frame_id": token,
                # Nguồn dùng µs. Nhân số nguyên để giữ chính xác mốc Unix khi đổi sang ns.
                "timestamp_ns": sample["timestamp"] * 1000,
                "clock_id": "unix_utc",
                "source_timestamp": str(sample["timestamp"]),
                "world_frame_id": PREFIX + scene["log_token"],
            }
    return frames


def _sensor(calibration, sensor, transform, data):
    row = {
        "calibration_id": PREFIX + calibration["token"],
        "sensor_id": PREFIX + sensor["token"],
        "modality": sensor["modality"],
        "sensor_frame": sensor["channel"],
        "extrinsic_t_ego": transform.ravel().tolist(),
    }
    if sensor["modality"] == "camera":
        intrinsic = np.asarray(calibration["camera_intrinsic"]).reshape(3, 3)
        row.update(
            intrinsic_k=intrinsic.ravel().tolist(),
            width=data["width"],
            height=data["height"],
            camera_model="pinhole",
            image_state="rectified",
        )
    return row


def _annotations(metadata, frames, frame_poses):
    instances = _index(metadata["instance"])
    categories = _index(metadata["category"])
    rows = []
    selected = [a for a in metadata["sample_annotation"] if a["sample_token"] in frames]
    for ann in selected:
        key = ann["sample_token"]
        instance = instances[ann["instance_token"]]
        label = categories[instance["category_token"]]["name"]
        width, length, height = ann["size"]
        rows.append(
            {
                "annotation_id": PREFIX + ann["token"],
                "annotation_type": "box_3d",
                "frame_id": frames[key]["frame_id"],
                "track_id": PREFIX + instance["token"],
                "class_name": label,
                "source_class": label,
                "size_lwh": [length, width, height],
                "num_points": ann["num_lidar_pts"],
                "source_annotation_id": ann["token"],
                "source_fields": json.dumps(ann, separators=(",", ":")),
            }
        )
    if not rows:
        return rows
    # Box ở hệ global. Dùng pose nghịch đảo để đưa về base_link, còn frame thiếu
    # pose giữ nguyên tọa độ và tên hệ global để tránh gán nhầm hệ quy chiếu.
    inverse = np.array(
        [frame_poses.get(a["sample_token"], [1, 0, 0, 0]) for a in selected], dtype=np.float64
    )
    inverse[:, 1:] *= -1
    inverse /= np.linalg.norm(inverse, axis=1)[:, None]
    boxes = np.asarray([a["rotation"] for a in selected], dtype=np.float64)
    scalar = inverse[:, 0] * boxes[:, 0] - (inverse[:, 1:] * boxes[:, 1:]).sum(axis=1)
    vector = (
        inverse[:, :1] * boxes[:, 1:]
        + boxes[:, :1] * inverse[:, 1:]
        + np.cross(inverse[:, 1:], boxes[:, 1:])
    )
    # nuScenes đặt w trước, schema chung đặt w cuối để downstream dùng cùng quy ước.
    xyzw = np.column_stack((vector, scalar))
    norms = np.linalg.norm(xyzw, axis=1)
    if not np.isfinite(norms).all() or (norms < 1e-12).any():
        raise ValueError("Invalid nuScenes box quaternion")
    quaternions = (xyzw / norms[:, None]).tolist()
    identity = np.eye(4).ravel().tolist()
    references = [frames[a["sample_token"]] for a in selected]
    poses = np.array([f.get("ego_pose_4x4", identity) for f in references]).reshape(-1, 4, 4)
    offsets = np.array([a["translation"] for a in selected]) - poses[:, :3, 3]
    centers = np.einsum("nji,nj->ni", poses[:, :3, :3], offsets).tolist()
    for row, frame, center, quaternion in zip(rows, references, centers, quaternions):
        row["coordinate_frame"] = "base_link" if "ego_pose_4x4" in frame else frame["world_frame_id"]
        row.update(center_xyz=center, quaternion_xyzw=quaternion)
    return rows


class NuScenesAdapter(BaseDatasetAdapter):
    """Read all camera, lidar and radar sweeps associated with selected samples."""

    def ingest(self, max_scenes: int | None = 1, *, force: bool = False) -> None:
        if max_scenes is not None and max_scenes < 1:
            raise ValueError("max_scenes must be positive or None")
        root = self.raw_dir
        if (root / "nuscenes" / VERSION).is_dir():
            root = root / "nuscenes"
        elif (root / "nuscenes.tgz").is_file():
            root = root / "nuscenes.tgz"
        archives = [root] if root.is_file() else []
        ingest_snapshot(
            self.store_dir,
            "nuscenes",
            max_scenes,
            archives,
            lambda: self._collect(root, max_scenes),
            force=force,
        )

    def _collect(self, root, max_scenes):
        metadata, payloads = _read_source(root)
        frames = _frames(metadata, max_scenes)
        sensors = _index(metadata["sensor"])
        calibrations = _index(metadata["calibrated_sensor"])
        extrinsics = _matrices(metadata["calibrated_sensor"])
        poses = _index(metadata["ego_pose"])
        matrices = _matrices(metadata["ego_pose"])
        used, frame_poses = {}, {}
        samples, blobs = [], []
        encoding = {"camera": "jpeg", "radar": "pcd", "lidar": "nuscenes_f32x5"}
        archive_ref = self.raw_ref(root) if root.is_file() else None
        for data in metadata["sample_data"]:
            key = data["sample_token"]
            if key not in frames:
                continue
            frame = frames[key]
            cal_id = data["calibrated_sensor_token"]
            calibration = calibrations[cal_id]
            sensor = sensors[calibration["sensor_token"]]
            if cal_id not in used:
                used[cal_id] = _sensor(calibration, sensor, extrinsics[cal_id], data)
            pose_id = data["ego_pose_token"]
            pose = matrices[pose_id].ravel().tolist()
            # Mỗi sweep có pose riêng. Chỉ keyframe LiDAR TOP làm mốc cho box của frame.
            if data["is_key_frame"] and sensor["channel"] == "LIDAR_TOP":
                frame["ego_pose_4x4"] = pose
                frame_poses[key] = poses[pose_id]["rotation"]
            sample_id = PREFIX + data["token"]
            samples.append(
                {
                    "sample_id": sample_id,
                    "frame_id": frame["frame_id"],
                    "scene_id": frame["scene_id"],
                    "stream_id": sensor["channel"],
                    "sensor_id": used[cal_id]["sensor_id"],
                    "calibration_id": PREFIX + cal_id,
                    "timestamp_ns": data["timestamp"] * 1000,
                    "timestamp_kind": "capture",
                    "clock_id": "unix_utc",
                    "source_timestamp": str(data["timestamp"]),
                    "source_sample_id": data["token"],
                    "is_key_frame": data["is_key_frame"],
                    "ego_pose_4x4": pose,
                    "world_frame_id": frame["world_frame_id"],
                    "source_ego_pose_id": pose_id,
                }
            )
            filename = checked_member(data["filename"])
            if archive_ref:
                if filename not in payloads:
                    raise FileNotFoundError(filename)
                digest, size = payloads[filename]
                ref = dict(archive_ref, archive_member=filename)
            else:
                path = safe_resolve_path(root, filename)
                digest, size = sha256_file(path), path.stat().st_size
                ref = self.raw_ref(path)
            blobs.append(blob(sample_id, encoding[sensor["modality"]], ref, digest, size))
        samples.sort(key=lambda s: (s["scene_id"], s["timestamp_ns"], s["stream_id"]))
        return {
            "frames": list(frames.values()),
            "sensors": list(used.values()),
            "sensor_samples": samples,
            "blobs": blobs,
            "annotations": _annotations(metadata, frames, frame_poses),
        }


if __name__ == "__main__":
    run_cli(NuScenesAdapter, "nuscenes")
