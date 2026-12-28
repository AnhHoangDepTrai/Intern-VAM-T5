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

## Quy ước Git & phối hợp nhóm

Repo hoạt động ở chế độ **Public** — **tuyệt đối không commit dữ liệu thô, file nén/MCAP nặng, secret hoặc thông tin cá nhân (PII)**.

- Nhánh tích hợp chính là **`develop`**, nhánh phát hành là **`main`** (không push thẳng vào `main` hoặc `develop`).
- Quy ước đặt tên nhánh theo dạng **`<type>/<tên>-<task>`**:
  - `feat/<tên>-<task>` — tính năng mới (ví dụ: `feat/hoangda-schema-adapters`)
  - `fix/<tên>-<task>` — sửa lỗi
  - `docs/<tên>-<task>` — tài liệu / spec
  - `chore/<tên>-<task>` — cấu hình repo, CI, DVC
  - `exp/<tên>-<task>` — thử nghiệm / benchmark đối chiếu
- Không khóa cứng module cho từng cá nhân: các thành viên có thể phối hợp và đối chiếu phương án trên cùng data contract, nhưng **mọi PR vào `develop` cần ≥ 1 review** (thay đổi schema 6 bảng cần cả nhóm thống nhất) và **CI xanh**.

Xem toàn bộ quy tắc code, bảo mật và checklist 30 test case trong [`SKILL.md`](./SKILL.md).

## Cài đặt nhanh (Ubuntu / macOS / Windows PowerShell)

Khuyến nghị dùng [`uv`](https://docs.astral.sh/uv/):

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env
pytest -v
```

Hoặc dùng `venv` + `pip` truyền thống:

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
