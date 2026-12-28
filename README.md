# av-data-foundation (Team 5 – Data Engineering & Quality)

Khung dự án chuẩn **Parquet + blob gốc hoặc blob nén → Hybrid MCAP** cho dữ liệu xe tự hành (nuScenes, KITTI Raw, Waymo, PHENIKAA, KITScenes). Py123D là thư viện tham khảo cho việc chuẩn hóa dữ liệu đa nguồn. MCAP được xuất từ dữ liệu chuẩn hóa để phát lại trên Foxglove.

## Schema chuẩn hóa gồm 6 bảng

Schema logic chuyển từ **5 lên 6 bảng**, bổ sung **`sensor_samples.parquet`** để lưu từng lần thu của cảm biến. `frames` lưu mốc tham chiếu của scene, `sensor_samples` lưu lần thu, còn `blobs` lưu các biểu diễn payload của lần thu đó.

| Bảng | Một dòng đại diện cho | Trường chính |
| :--- | :--- | :--- |
| `frames.parquet` | Một mốc tham chiếu trong scene | `frame_id`, `scene_id`, `frame_index`, `timestamp_ns`, `clock_id`, pose tham chiếu nếu có |
| `sensors.parquet` | Một phiên bản cấu hình hoặc calibration của cảm biến | `sensor_id`, `calibration_id`, `modality`, hệ tọa độ, extrinsic, mô hình camera, intrinsic, distortion, rectification và projection khi áp dụng |
| `sensor_samples.parquet` | Một lần thu của cảm biến hoặc luồng dữ liệu | `sample_id`, `scene_id`, `sensor_id`, `stream_id`, `calibration_id`, `frame_id`, `timestamp_ns`, `clock_id`, `timestamp_kind`, `start_ns` / `end_ns` nếu nguồn cung cấp, pose tại lúc thu và ID nguồn |
| `blobs.parquet` | Một biểu diễn của một thành phần payload | `blob_id`, `sample_id`, `component_key`, `encoding`, `codec`, `storage_ref`, `sha256`, `payload_schema_id`, `derived_from_blob_id` nếu có |
| `annotations.parquet` | Một nhãn hoặc đối tượng dẫn xuất | `annotation_id`, `annotation_type`, tham chiếu `frame_id` hoặc `sample_id`, `coordinate_frame`, dữ liệu theo loại như box 3D, box 2D hoặc tham chiếu mask, `source_fields` |
| `qa_reports.parquet` | Một kết quả kiểm tra trong một lần chạy | `qa_result_id`, `run_id`, `rule_id`, `stage`, `severity`, `status`, tham chiếu tới đối tượng được kiểm tra, giá trị quan sát, ngưỡng và thông báo |

`sensor_samples.frame_id` có thể để trống khi nguồn chưa gán lần thu vào một frame. `calibration_id` có thể để trống khi chưa xác định được calibration. Timestamp dùng `int64` nanosecond theo miền đồng hồ được ghi trong `clock_id`. `timestamp_kind` phân biệt thời điểm thu với mốc đồng bộ hoặc tham chiếu do nguồn cung cấp.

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
cp .env.example .env
pytest -v
```


## Chạy pipeline tái lập (khi hoàn thiện code)

```bash
dvc repro
```
