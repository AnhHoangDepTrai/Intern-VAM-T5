# av-data-foundation (Team 5 – Data Engineering & Quality)

Khung dự án chuẩn **Parquet + blob gốc hoặc blob nén → Hybrid MCAP** cho dữ liệu xe tự hành (nuScenes, KITTI Raw, Waymo, PHENIKAA, KITScenes). Py123D là thư viện tham khảo cho việc chuẩn hóa dữ liệu đa nguồn. MCAP được xuất từ dữ liệu chuẩn hóa để phát lại trên Foxglove.

## Schema chuẩn hóa gồm 6 bảng (v0.1)

Schema logic chuyển từ **5 lên 6 bảng**, bổ sung **`sensor_samples.parquet`** để lưu từng lần thu của cảm biến. `frames` lưu mốc tham chiếu của scene, `sensor_samples` lưu lần thu, còn `blobs` lưu các biểu diễn payload của lần thu đó.

| Bảng | Một dòng đại diện cho | Trường chính |
| :--- | :--- | :--- |
| `frames.parquet` | Một mốc tham chiếu trong scene | `frame_id`, `scene_id`, `frame_index`, `timestamp_ns`, `clock_id`, pose tham chiếu nếu có |
| `sensors.parquet` | Một phiên bản cấu hình hoặc calibration của cảm biến | `sensor_id`, `calibration_id`, `modality`, hệ tọa độ, extrinsic, mô hình camera, intrinsic, distortion, rectification và projection khi áp dụng |
| `sensor_samples.parquet` | Một lần thu của cảm biến hoặc luồng dữ liệu | `sample_id`, `scene_id`, `sensor_id`, `stream_id`, `calibration_id`, `frame_id`, `timestamp_ns`, `clock_id`, `timestamp_kind`, `start_ns` / `end_ns` nếu nguồn cung cấp, pose tại lúc thu và ID nguồn |
| `blobs.parquet` | Một biểu diễn của một thành phần payload | `blob_id`, `sample_id`, `component_key`, `encoding`, `codec`, `codec_params`, `storage_ref`, `sha256`, `payload_schema_id`, `derived_from_blob_id` nếu có |
| `annotations.parquet` | Một nhãn hoặc đối tượng dẫn xuất | `annotation_id`, `annotation_type`, tham chiếu `frame_id` hoặc `sample_id`, `coordinate_frame`, dữ liệu theo loại như box 3D, box 2D hoặc tham chiếu mask, `source_fields` |
| `qa_reports.parquet` | Một kết quả kiểm tra trong một lần chạy | `qa_result_id`, `run_id`, `rule_id`, `stage`, `severity`, `status`, tham chiếu tới đối tượng được kiểm tra, giá trị quan sát, ngưỡng và thông báo |

`sensor_samples.frame_id` có thể để trống khi nguồn chưa gán lần thu vào một frame. `calibration_id` có thể để trống khi chưa xác định được calibration. Timestamp dùng `int64` nanosecond theo miền đồng hồ được ghi trong `clock_id`. `timestamp_kind` phân biệt thời điểm thu với mốc đồng bộ hoặc tham chiếu do nguồn cung cấp.

- `calibration_id` là khóa chính của `sensors` và duy nhất trong toàn kho. Các khóa chính còn lại là `frame_id`, `sample_id`, `blob_id`, `annotation_id` và `qa_result_id`. ID chuẩn hóa giữ ổn định và có namespace theo dataset nguồn. Adapter giữ riêng chỉ số hoặc token nguồn khi có. QA kiểm tra khóa chính và khóa ngoại trên dữ liệu đã ingest.
- `base_link` theo REP-103, dùng mét và trục `+X` tiến, `+Y` trái, `+Z` lên. Ma trận lưu row-major với `p_target = T_target_from_source @ p_source`. `extrinsic_t_ego` là `T_base_link_from_sensor`, `ego_pose_4x4` là `T_world_from_base_link`. Ma trận cứng có `RᵀR ≈ I`, `det(R) ≈ +1` và hàng cuối `[0, 0, 0, 1]`. Ma trận là 16 phần tử, `intrinsic_k` và `rectification_r` là 9, `projection_p` là 12.
- Box 3D lưu tâm và kích thước `l, w, h` với 3 phần tử mỗi trường. Hướng chuẩn là quaternion đơn vị `quaternion_xyzw` có 4 phần tử. Tính `yaw` khi downstream cần. Box 2D dùng 4 phần tử `xyxy`.
- Với nuScenes, đổi Unix microsecond sang nanosecond bằng phép nhân số nguyên. Với KITTI Raw, giữ timestamp gốc và dùng nanosecond theo đồng hồ tương đối của drive nếu mốc UTC chưa được xác minh. Chỉ so timestamp trực tiếp khi cùng `clock_id` hoặc đã có ánh xạ. Các trường ngoài MVP như `start_ns`, `end_ns`, `rectification_r`, `projection_p`, `mask_ref`, `bbox_2d_xyxy` và `payload_schema_id` có thể để `null`.
- `storage_ref` định vị blob theo `root` (`raw` hoặc `blobs`) và `relative_path` tính từ `data_raw/` hoặc `data_unified/blobs/`. `archive_member` và `record_index` dùng khi cần định vị bên trong archive hoặc container. `codec_params` và `source_fields` chứa JSON khi có dữ liệu bổ sung.

Ví dụ, một lần thu LiDAR Waymo có cùng `sample_id` cho hai return, với `component_key` lần lượt là `return_1` và `return_2`. Bản nén lại của `return_1` giữ `sample_id` và `component_key`, nhận `blob_id` mới và trỏ về blob gốc qua `derived_from_blob_id`.

## Phân quyền module & Git branch

| Thành viên | Branch | Module sở hữu |
| :--- | :--- | :--- |
| **TV1 – Schema & Adapters** | `feat/tv1-*` | `src/schema.py`, `src/adapters/` |
| **TV2 – Codecs & Benchmark** | `feat/tv2-*` | `src/codecs/`, `src/benchmark.py`, `tests/` |
| **TV3 – QA, Pipeline & Viz** | `feat/tv3-*` | `src/qa/`, `src/export_mcap.py`, `dvc.yaml`, `reports/` |

Xem toàn bộ quy tắc code, bảo mật và checklist 30 test case trong [`SKILL.md`](./SKILL.md).

## Cài đặt nhanh (Ubuntu - Windows - PowerShell)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```


## Khởi tạo kho Parquet cho KITTI và nuScenes

`store_dir` là thư mục chứa trực tiếp sáu file Parquet của một dataset, theo mẫu `data_unified/tables/<dataset>/`. Dùng tên `kitti` hoặc `nuscenes` cho cả bốn đường dẫn đầu ra.

| Đầu ra | Đường dẫn |
| :--- | :--- |
| Bảng Parquet | `data_unified/tables/<dataset>/` |
| Blob dẫn xuất | `data_unified/blobs/<dataset>/` |
| Báo cáo QA JSON | `reports/qa/<dataset>/qa_report.json` |
| MCAP | `data_unified/mcap/<dataset>/<scene_id>.mcap` |

```bash
python -m src.schema --dataset kitti
python -m src.schema --dataset nuscenes
```

Lệnh tạo các bảng rỗng có schema v0.1 và giữ nguyên bảng đã có nếu khớp schema. Hai adapter cũng tự tạo kho khi chạy lần đầu.

## Nhập dữ liệu KITTI Raw và nuScenes mini

Chạy từ thư mục gốc dự án để nhập tất cả scene.

```bash
python -m src.adapters.kitti --max-scenes 0
python -m src.adapters.nuscenes --max-scenes 0
```

Mỗi lần nhập tạo lại năm bảng dữ liệu cho đúng tập scene đã chọn. Bước QA sở hữu `qa_reports.parquet`. Mặc định CLI lấy một scene. Khi thử một tập nhỏ, dùng `--store-dir` riêng để giữ kho đầy đủ.

```bash
python -m src.adapters.kitti --max-scenes 1 --store-dir data_unified/tables/kitti_demo
python -m src.adapters.nuscenes --max-scenes 1 --store-dir data_unified/tables/nuscenes_demo
```

- **KITTI Raw** đọc ZIP `*_sync.zip`, `*_calib.zip` và `*_tracklets.zip` trong `data_raw/kitti/` hoặc cấu trúc đã giải nén theo ngày. Mỗi drive dùng đồng hồ tương đối tính từ mốc sớm nhất, kể cả đầu scan. OXTS làm mốc frame khi có dữ liệu, gốc `base_link` ở Velodyne. Khi thiếu cả scan và timestamp, adapter giữ nguyên chỉ số frame và các luồng còn lại. Để chiếu điểm Velodyne sang camera đã rectified, dùng `intrinsic_k @ inverse(extrinsic_t_ego)[:3, :]`. `projection_p` giữ ma trận nguồn với baseline từ camera 0.
- **nuScenes** đọc `data_raw/nuscenes.tgz` hoặc `data_raw/nuscenes/v1.0-mini/` cùng `samples/` và `sweeps/`. Mỗi `sample_data` giữ pose và timestamp riêng. Pose của keyframe LiDAR TOP xác định phép đổi box từ hệ global về `base_link`. Đọc TGZ cần duyệt tuần tự cả archive. Có thể cài thêm `isal` để tăng tốc giải nén.
- **Payload** giữ ở nguồn. `blobs.sha256` băm byte của từng file bên trong archive. Với nguồn ZIP/TGZ, adapter kiểm tra thông tin file nguồn, phiên bản mã và checksum các bảng trước khi dùng lại kết quả. Dùng `--force` để đọc và băm lại payload. Trong Python, `ingest(max_scenes=None)` tương ứng với `--max-scenes 0`.

### Đọc dữ liệu chung cho codec, QA và MCAP

Sau ingest, mở `DatasetReader(store_dir)` với thư mục chứa trực tiếp sáu bảng. Reader kiểm tra schema v0.1, kích thước các trường hình học, khóa chính và liên kết khi mở kho. Mở lại reader sau khi ghi thêm blob hoặc kết quả QA để thấy dữ liệu mới.

```python
from src.io import DatasetReader
from src.schema import canonical_store_dir

with DatasetReader(canonical_store_dir("kitti")) as reader:
    scene = reader.list_scenes()[0]
    streams = ["image_02", "velodyne_points"]
    for sample, payload in reader.iter_payloads(scene, streams=streams):
        print(sample["stream_id"], sample["timestamp_ns"], len(payload))
```

Với nuScenes, dùng `canonical_store_dir("nuscenes")` và `["CAM_FRONT", "LIDAR_TOP"]`. Nếu nguồn nằm ngoài cấu trúc chuẩn, truyền `raw_root=` và `blobs_root=` đúng với gốc của các `relative_path`.

- `iter_samples(scene_id, streams=None, version="original")` chỉ đọc metadata. `iter_payloads(...)` trả từng cặp `(sample, bytes)`. Chọn `version="derived"` để lấy các bản dẫn xuất hoặc `"all"` để lấy cả hai. Mỗi dòng tương ứng một blob. Nếu thiếu blob gốc, truy vấn mặc định giữ mẫu với `blob_id=None` để QA phát hiện, còn đọc payload báo `FileNotFoundError`.
- `read_blob(blob_id)` đọc một blob. Khi đã có dòng từ `blobs.parquet`, có thể dùng trực tiếp `with PayloadReader() as reader` từ `src.io` và gọi `reader.read(row["storage_ref"], row["sha256"])`. Reader kiểm tra SHA-256 của từng payload, giữ nguyên byte nén để codec giải mã. Sai checksum báo `ValueError`.
- File rời, ZIP, TAR và TGZ dùng chung giao diện. Với TGZ, ưu tiên `iter_payloads` để quét một lần cho cả nhóm mẫu đã chọn. Cache tạm chiếm dung lượng bằng các file con đã chọn sau khi mở archive và được xóa khi thoát `with`. Nên mở một phiên cho mỗi scene lớn. Container cần `record_index` chưa được hỗ trợ.

#### Quy tắc ghép sáu bảng

| Bảng | Cách tra cứu |
| :--- | :--- |
| `sensor_samples` | Dùng `sample_id` làm gốc. Sắp theo `clock_id` rồi `timestamp_ns` của lần thu. Chỉ so thời gian trong cùng miền đồng hồ. |
| `frames` | LEFT JOIN theo `frame_id` và `scene_id`. Giữ riêng `frame_timestamp_ns`, `frame_clock_id` và `frame_ego_pose_4x4`. Dùng `iter_frames(scene_id)` để xem theo `frame_index` nguồn. |
| `sensors` | LEFT JOIN theo `calibration_id` và đối chiếu `sensor_id`. Có thể tra riêng bằng `get_calibration(calibration_id)`. |
| `blobs` | Ghép theo `sample_id`. Mỗi bản dẫn xuất trỏ đến blob gốc cùng `sample_id` và `component_key` qua `derived_from_blob_id`. |
| `annotations` | `get_annotations(frame_id)` gồm nhãn của frame và nhãn của mẫu thuộc frame. `get_annotations(sample_id=...)` chỉ lấy nhãn gắn trực tiếp với mẫu đó. |
| `qa_reports` | `iter_qa_reports(scene_id=..., run_id=...)` lọc theo phạm vi ghi nhận hoặc theo liên kết blob → mẫu → frame. Đọc riêng QA và nhãn để một payload không bị lặp theo số lỗi hoặc số box. |

### Kiểm tra hiệu năng và thêm adapter

Để so sánh riêng phép tính pose, cài `pykitti==0.3.1` và `nuscenes-devkit==1.2.0` trong môi trường benchmark có NumPy, PyArrow, Pillow và PyQuaternion. Chạy `python -m benchmarks.adapter_poses` trên các archive P0. Chương trình kiểm tra sai số ma trận và lấy trung vị 7 lượt sau khi nạp dữ liệu. Để đo toàn bộ quá trình nhập, chạy hai lệnh nhập ở trên với `--force`.

Adapter mới kế thừa `BaseDatasetAdapter` và dùng `canonical_store_dir(dataset)` với tên riêng, ví dụ `kitscenes`. Dùng `ingest_snapshot` trong `src/adapters/store.py` để ghi năm bảng theo `TABLE_SCHEMAS`. Truyền danh sách archive nguồn đầy đủ hoặc danh sách rỗng để tắt cache. Mỗi module tự khai báo CLI qua `run_cli` và hỗ trợ `ingest(max_scenes=1, *, force=False)`.

DVC hiện có stage khởi tạo schema cho hai dataset. Chạy trong repo đã được khởi tạo DVC.

```bash
dvc repro
```
