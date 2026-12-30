"""Unit tests độc lập cho export_mcap (chạy trên mock store trong tmp_path)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from mcap.reader import make_reader

from src.export_mcap import export_mcap, rot_matrix_to_quat_xyzw
from src.export_mcap import main as mcap_main
from tests.test_qa import _build_valid_store


def _quat_to_rot(q: tuple[float, float, float, float]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def test_rot_matrix_to_quat_roundtrip_all_branches():
    angles = [0.0, np.pi / 2, np.pi, -np.pi / 3]
    for theta in angles:
        c, s = np.cos(theta), np.sin(theta)
        for rot in (
            np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64),
            np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64),
            np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64),
        ):
            q = rot_matrix_to_quat_xyzw(rot)
            assert np.isclose(np.linalg.norm(q), 1.0, atol=1e-9)
            assert np.allclose(_quat_to_rot(q), rot, atol=1e-9)


def test_export_mcap_writes_valid_topics_and_payloads(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    out_mcap = tmp_path / "demo.mcap"

    summary = export_mcap(store_dir, out_mcap, raw_root=raw_root)

    assert out_mcap.is_file()
    assert summary["scene_id"] == "s1"
    assert summary["frames"] == 2
    assert summary["skipped_blobs"] == 0
    assert set(summary["topics"].keys()) == {
        "/tf",
        "/camera/cam_0",
        "/lidar/lidar_top",
        "/annotations/boxes3d",
    }

    seen_schemas: dict[str, str] = {}
    log_times: list[int] = []
    lidar_decoded: bytes | None = None
    cam_decoded: bytes | None = None
    box_entities_count = 0

    with out_mcap.open("rb") as f:
        reader = make_reader(f)
        for schema, channel, message in reader.iter_messages():
            assert schema is not None
            seen_schemas[channel.topic] = schema.name
            log_times.append(message.log_time)
            body = json.loads(message.data.decode("utf-8"))
            if channel.topic == "/lidar/lidar_top":
                lidar_decoded = base64.b64decode(body["data"])
                assert body["point_stride"] == 16
                assert body["frame_id"] == "velodyne"
            elif channel.topic == "/camera/cam_0":
                cam_decoded = base64.b64decode(body["data"])
                assert body["format"] == "png"
            elif channel.topic == "/annotations/boxes3d":
                assert body["deletions"][0]["type"] == 1
                box_entities_count += len(body["entities"])

    assert seen_schemas == {
        "/tf": "foxglove.FrameTransform",
        "/camera/cam_0": "foxglove.CompressedImage",
        "/lidar/lidar_top": "foxglove.PointCloud",
        "/annotations/boxes3d": "foxglove.SceneUpdate",
    }
    assert log_times == sorted(log_times)
    assert lidar_decoded == (raw_root / "kitti" / "scene_01" / "000000.bin").read_bytes()
    assert cam_decoded == (raw_root / "kitti" / "scene_01" / "000000.png").read_bytes()
    assert box_entities_count == 1


def test_export_mcap_cli_runs_cleanly(tmp_path: Path):
    store_dir, raw_root = _build_valid_store(tmp_path)
    out_mcap = tmp_path / "cli_demo.mcap"
    code = mcap_main(
        [
            "--store",
            str(store_dir),
            "--out",
            str(out_mcap),
            "--raw-root",
            str(raw_root),
            "--max-frames",
            "1",
        ]
    )
    assert code == 0
    assert out_mcap.is_file()
