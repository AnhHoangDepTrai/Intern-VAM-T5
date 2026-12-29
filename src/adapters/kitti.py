"""KITTI Raw synced + rectified, from official ZIPs or extracted dates."""

import json
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from src.adapters.base import BaseDatasetAdapter, run_cli
from src.adapters.store import blob, ingest_snapshot
from src.utils.security import safe_resolve_path

STREAMS = {
    **{f"image_0{i}": ("camera", "png", "png") for i in range(4)},
    "velodyne_points": ("lidar", "bin", "kitti_f32x4"),
    "oxts": ("imu", "txt", "kitti_oxts"),
}


class _Files:
    """Keep an archive open while reading a drive or its calibration."""

    def __init__(self, stack, root, archive_name):
        path = safe_resolve_path(root, archive_name)
        self.root = root
        self.archive = stack.enter_context(ZipFile(path)) if path.is_file() else None
        self.path = path

    def exists(self, member):
        if self.archive:
            return member in self.archive.NameToInfo
        return safe_resolve_path(self.root, member).is_file()

    def read(self, member):
        if self.archive:
            return self.archive.read(member)
        return safe_resolve_path(self.root, member).read_bytes()


def _calib(files, name):
    values = {}
    for line in files.read(name).decode().splitlines():
        key, _, text = line.partition(":")
        if key and key != "calib_time":
            values[key] = np.array(text.split(), dtype=np.float64)
    return values


def _rigid(values):
    result = np.eye(4)
    result[:3, :3] = values["R"].reshape(3, 3)
    result[:3, 3] = values["T"]
    return result


def _calibration(files, date, streams):
    sensors = {}
    for stream in streams:
        sensor = {
            "calibration_id": f"kitti:{date}:{stream}",
            "sensor_id": f"kitti:{stream}",
            "sensor_frame": stream,
            "modality": STREAMS[stream][0],
        }
        sensors[stream] = sensor
    if "velodyne_points" in sensors:
        sensors["velodyne_points"]["extrinsic_t_ego"] = np.eye(4).ravel().tolist()
    if "oxts" in sensors:
        velo_from_imu = _rigid(_calib(files, f"{date}/calib_imu_to_velo.txt"))
        sensors["oxts"]["extrinsic_t_ego"] = velo_from_imu.ravel().tolist()

    cameras = [s for s in sensors if s.startswith("image_")]
    if cameras:
        cam = _calib(files, f"{date}/calib_cam_to_cam.txt")
        cam0_from_velo = _rigid(_calib(files, f"{date}/calib_velo_to_cam.txt"))
        rect0_from_velo = cam["R_rect_00"].reshape(3, 3) @ cam0_from_velo[:3]
        for stream in cameras:
            ix = stream[-2:]
            projection = cam[f"P_rect_{ix}"].reshape(3, 4)
            intrinsic = projection[:, :3]
            # P_rect dùng gốc camera 0. Đưa độ lệch K⁻¹p₄ vào extrinsic để
            # khi chiếu bằng K, mỗi camera chỉ nhận phần dịch chuyển đúng một lần.
            optical_from_velo = np.eye(4)
            optical_from_velo[:3] = rect0_from_velo
            optical_from_velo[:3, 3] += np.linalg.solve(intrinsic, projection[:, 3])
            width, height = cam[f"S_rect_{ix}"]
            sensors[stream].update(
                sensor_frame=stream + "_optical",
                camera_model="pinhole",
                image_state="rectified",
                width=int(width),
                height=int(height),
                extrinsic_t_ego=np.linalg.inv(optical_from_velo).ravel().tolist(),
                intrinsic_k=intrinsic.ravel().tolist(),
                rectification_r=cam[f"R_rect_{ix}"].tolist(),
                projection_p=projection.ravel().tolist(),
            )
    return sensors


def oxts_poses(packets):
    """Project OXTS to local Mercator and rotate IMU axes by Rz @ Ry @ Rx."""
    lat, lon, alt, roll, pitch, yaw = np.asarray(packets, dtype=np.float64)[:, :6].T
    scale = 6378137.0 * np.cos(np.deg2rad(lat[0]))
    x = scale * np.deg2rad(lon)
    y = scale * np.log(np.tan(np.deg2rad(90 + lat) / 2))
    positions = np.column_stack((x, y, alt))
    sr, sp, sy = np.sin([roll, pitch, yaw])
    cr, cp, cy = np.cos([roll, pitch, yaw])
    result = np.zeros((len(lat), 4, 4))
    result[:, 0, :3] = np.column_stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr))
    result[:, 1, :3] = np.column_stack((sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr))
    result[:, 2, :3] = np.column_stack((-sp, cp * sr, cp * cr))
    result[:, :3, 3] = positions - positions[0]
    result[:, 3, 3] = 1
    if not np.isfinite(result).all():
        raise ValueError("Invalid KITTI OXTS pose")
    return result


def _tracklets(xml, scene, frames):
    tracks = ET.fromstring(xml).findall("tracklets/item")
    for index, track in enumerate(tracks):
        first = int(track.findtext("first_frame"))
        length, width, height = (float(track.findtext(k)) for k in ("l", "w", "h"))
        label = track.findtext("objectType")
        for offset, pose in enumerate(track.findall("poses/item")):
            i = first + offset
            if not 0 <= i < len(frames):
                raise ValueError(f"Tracklet outside {scene}: {i}")
            fields = {child.tag: child.text for child in pose}
            center = np.array([float(fields[k]) for k in ("tx", "ty", "tz")])
            angles = np.array([float(fields[k]) for k in ("rx", "ry", "rz")])
            sr, sp, sy = np.sin(angles / 2)
            cr, cp, cy = np.cos(angles / 2)
            x, y, z, w = (
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
                cr * cp * cy + sr * sp * sy,
            )
            # KITTI đặt mốc ở đáy hộp. Dịch nửa chiều cao theo trục Z đã xoay để lấy tâm.
            center += height * np.array([x * z + w * y, y * z - w * x, 0.5 - x * x - y * y])
            yield {
                "annotation_id": f"{scene}:track:{index}:{i}",
                "annotation_type": "box_3d",
                "track_id": f"{scene}:track:{index}",
                "source_annotation_id": f"{index}:{i}",
                "frame_id": frames[i]["frame_id"],
                "coordinate_frame": "base_link",
                "class_name": label,
                "source_class": label,
                "center_xyz": center.tolist(),
                "size_lwh": [length, width, height],
                "quaternion_xyzw": [x, y, z, w],
                "source_fields": json.dumps(fields, separators=(",", ":")),
            }


def _times(files, name):
    original = files.read(name).decode().splitlines()
    times = np.asarray(original, dtype="datetime64[ns]")
    if not original or any(text and np.isnat(stamp) for text, stamp in zip(original, times)):
        raise ValueError(f"Invalid timestamps: {name}")
    return original, times.astype(np.int64)


class KittiAdapter(BaseDatasetAdapter):
    """Read synced drives with per-stream timestamps and optional tracklet labels."""

    def _drive(self, drive):
        date = drive[:10]
        scene = f"kitti:{drive}"
        prefix = f"{date}/{drive}"
        root = self.raw_dir / "kitti" if (self.raw_dir / "kitti").is_dir() else self.raw_dir
        with ExitStack() as stack:
            files = _Files(stack, root, drive + ".zip")
            calib = _Files(stack, root, date + "_calib.zip")
            labels = _Files(stack, root, drive.removesuffix("_sync") + "_tracklets.zip")
            times = {}
            for stream in STREAMS:
                name = f"{prefix}/{stream}/timestamps.txt"
                if files.exists(name):
                    times[stream] = _times(files, name)
            if not times:
                raise ValueError(f"No sensor timestamps: {drive}")
            sensors = _calibration(calib, date, times)
            # Drive 0009 thiếu bốn scan Velodyne. Dùng OXTS để không dịch chỉ số frame.
            reference = "oxts" if "oxts" in times else next(iter(times))
            original, stamps = times[reference]
            if not all(original):
                raise ValueError(f"Incomplete reference timeline: {drive}")
            intervals = {}
            for bound in ("start", "end"):
                name = f"{prefix}/velodyne_points/timestamps_{bound}.txt"
                if files.exists(name):
                    intervals[bound + "_ns"] = _times(files, name)[1]
            if any(
                len(v) != len(stamps) for v in [*(t[1] for t in times.values()), *intervals.values()]
            ):
                raise ValueError(f"Inconsistent synced stream lengths: {drive}")
            missing = np.iinfo(np.int64).min
            clocks = [values for _, values in times.values()] + list(intervals.values())
            # KITTI chưa xác nhận UTC. Lấy chung gốc tương đối, kể cả lúc bắt đầu quét,
            # để giữ nguyên độ lệch giữa các luồng và tránh timestamp âm ở scan đầu.
            origin = min(int(v) for clock in clocks for v in clock if v != missing)
            frames = [
                {
                    "frame_id": f"{scene}:{i:010}",
                    "source_frame_id": f"{i:010}",
                    "scene_id": scene,
                    "dataset": "kitti",
                    "source_version": "raw-sync",
                    "frame_index": i,
                    "timestamp_ns": int(stamp) - origin,
                    "clock_id": scene,
                    "source_timestamp": original[i],
                    "world_frame_id": scene + ":local",
                }
                for i, stamp in enumerate(stamps)
            ]
            samples, blobs, packets = [], [], []
            archive_ref = self.raw_ref(files.path) if files.archive else None
            for stream, (raw_times, stream_times) in times.items():
                _, extension, encoding = STREAMS[stream]
                sensor = sensors[stream]
                for i, stamp in enumerate(stream_times):
                    member = f"{prefix}/{stream}/data/{i:010}.{extension}"
                    if stamp == missing:
                        if files.exists(member):
                            raise ValueError(f"Payload without timestamp: {member}")
                        continue
                    data = files.read(member)
                    if stream == "velodyne_points" and len(data) % 16:
                        raise ValueError(f"Invalid KITTI point size: {member}")
                    if stream == "oxts":
                        packets.append([float(x) for x in data.split()[:6]])
                    sample_id = f"{scene}:{stream}:{i:010}"
                    row = {
                        "sample_id": sample_id,
                        "frame_id": frames[i]["frame_id"],
                        "scene_id": scene,
                        "stream_id": stream,
                        "sensor_id": sensor["sensor_id"],
                        "calibration_id": sensor["calibration_id"],
                        "timestamp_ns": int(stamp) - origin,
                        "clock_id": scene,
                        "timestamp_kind": "capture",
                        "source_sample_id": member,
                        "source_timestamp": raw_times[i],
                    }
                    if stream == "velodyne_points":
                        for field, values in intervals.items():
                            if values[i] != missing:
                                row[field] = int(values[i]) - origin
                    samples.append(row)
                    ref = (
                        dict(archive_ref, archive_member=member)
                        if archive_ref
                        else self.raw_ref(root / member)
                    )
                    blobs.append(blob(sample_id, encoding, ref, sha256(data).hexdigest(), len(data)))
            if packets:
                velo_from_imu = np.array(sensors["oxts"]["extrinsic_t_ego"]).reshape(4, 4)
                # OXTS cho T_world_from_imu, còn base_link của drive đặt tại Velodyne.
                poses = oxts_poses(packets) @ np.linalg.inv(velo_from_imu)
                oxts = [s for s in samples if s["stream_id"] == "oxts"]
                for frame, sample, pose in zip(frames, oxts, poses):
                    frame["ego_pose_4x4"] = pose.ravel().tolist()
                    sample.update(
                        ego_pose_4x4=frame["ego_pose_4x4"], world_frame_id=frame["world_frame_id"]
                    )
            xml_path = f"{prefix}/tracklet_labels.xml"
            annotations = []
            if labels.exists(xml_path):
                annotations = list(_tracklets(labels.read(xml_path), scene, frames))
            samples.sort(key=lambda s: (s["timestamp_ns"], s["stream_id"]))
            return frames, sensors, samples, blobs, annotations

    def ingest(self, max_scenes: int | None = 1, *, force: bool = False) -> None:
        if max_scenes is not None and max_scenes < 1:
            raise ValueError("max_scenes must be positive or None")
        root = self.raw_dir / "kitti" if (self.raw_dir / "kitti").is_dir() else self.raw_dir
        drives = {p.stem for p in root.glob("*_drive_*_sync.zip")}
        extracted = [p for p in root.glob("*/*_drive_*_sync") if p.is_dir()]
        drives.update(p.name for p in extracted)
        if not drives:
            raise FileNotFoundError(f"No KITTI Raw synced drives in {root}")
        archives = [] if extracted or any(root.glob("*/calib*.txt")) else sorted(root.glob("*.zip"))
        ingest_snapshot(
            self.store_dir,
            "kitti",
            max_scenes,
            archives,
            lambda: self._collect(sorted(drives)[:max_scenes]),
            force=force,
        )

    def _collect(self, drives):
        tables = {"frames": [], "sensor_samples": [], "annotations": [], "blobs": []}
        calibration = {}
        with ThreadPoolExecutor(max_workers=3) as workers:
            for frames, sensors, samples, blobs, annotations in workers.map(self._drive, drives):
                tables["frames"].extend(frames)
                tables["sensor_samples"].extend(samples)
                tables["blobs"].extend(blobs)
                tables["annotations"].extend(annotations)
                for sensor in sensors.values():
                    calibration[sensor["calibration_id"]] = sensor
        tables["sensors"] = list(calibration.values())
        return tables


if __name__ == "__main__":
    run_cli(KittiAdapter, "kitti")
