# Roadmap 4 tuần · Team 5 – Data Engineering & Quality

**Dự án E2E Data Foundation & Scenario Intelligence** · [Intern-VAM-T5](https://github.com/AnhHoangDepTrai/Intern-VAM-T5)  
**Nhóm** Đỗ Anh Hoàng, Nguyễn Huy Tấn, Nguyễn Thanh Tùng  
**Thời gian** 28/12/2026 – 24/01/2027, tương ứng tuần 2–5 của kỳ thực tập.

**Cập nhật ngày 29/12/2026.** Nhóm đã nhập KITTI Raw và nuScenes mini theo schema v0.1. Việc tiếp theo để đạt M1 là đọc payload từ `storage_ref`, ghép codec với QA và xuất một scene của mỗi dataset sang MCAP để kiểm tra trên Foxglove hoặc Lichtblick.

| Tuần | Thời gian | Mốc nghiệm thu | Điều phối | Trạng thái |
| :--- | :--- | :--- | :--- | :--- |
| 2 | 28/12/2026 – 03/01/2027 | M1 · Demo từ dữ liệu thô đến playback | Hoàng | Đang thực hiện |
| 3 | 04/01 – 10/01/2027 | M2 · Chuyển đổi hai chiều và benchmark | Tấn | Kế hoạch |
| 4 | 11/01 – 17/01/2027 | M3 · QA, tích hợp, đóng băng tính năng và schema | Tùng | Kế hoạch |
| 5 | 18/01 – 24/01/2027 | M4 · Chạy lại trên môi trường sạch và bàn giao v1.0 | Cả nhóm | Kế hoạch |

## 1. Hiện trạng và cách chạy

### Kết quả trên dữ liệu mẫu

Đã đối chiếu schema của 12 file Parquet trong `data_unified/tables/` với [TABLE_SCHEMAS](./src/schema.py). Số liệu dưới đây áp dụng cho toàn bộ mẫu P0 tại thời điểm cập nhật, trước khi bổ sung các phiên bản blob nén.

| Dataset | Scene / drive | `frames` | `sensors` | `sensor_samples` | `blobs` | `annotations` | `qa_reports` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| KITTI Raw | 3 | 895 | 6 | 5.366 | 5.366 | 5.297 | 0 |
| nuScenes v1.0-mini | 10 | 404 | 120 | 31.206 | 31.206 | 18.538 | 0 |

- **KITTI Raw** có 891 scan Velodyne. Drive `0009` thiếu cả file và timestamp LiDAR tại chỉ số 177–180. Adapter giữ đủ frame, ảnh, OXTS và nhãn liên quan. Dùng trường hợp này để kiểm tra QA phát hiện thiếu modality mà vẫn giữ đúng chỉ số.
- **nuScenes** có 404 frame tham chiếu và 31.206 lần thu, gồm cả sweep ngoài keyframe. Đếm theo `sample_id` khi kiểm tra độ phủ cảm biến. Cột `sensors` trong bảng trên đếm các phiên bản calibration.
- **Kiểm thử** có 53 test đạt khi chạy `python -m pytest -q`. Hai bảng `qa_reports` hiện có 0 dòng vì bước QA đầy đủ đang chờ tích hợp. Trạng thái nghiệm thu QA là `NOT RUN`.

### Lệnh đang dùng được

Sau khi [cài môi trường](./README.md), chạy từ thư mục gốc repo. Hai lệnh sau tạo kho demo riêng để thử một scene của mỗi dataset.

```bash
python -m src.adapters.kitti --max-scenes 1 --store-dir data_unified/tables/kitti_demo
python -m src.adapters.nuscenes --max-scenes 1 --store-dir data_unified/tables/nuscenes_demo
python -m pytest -q
```

Để nhập toàn bộ mẫu P0 vào kho mặc định, chạy các lệnh sau.

```bash
python -m src.adapters.kitti --max-scenes 0
python -m src.adapters.nuscenes --max-scenes 0
```

Mặc định CLI đọc một scene. Mỗi lần nhập tạo lại năm bảng dữ liệu cho đúng tập scene đã chọn. Khi kho đã có blob dẫn xuất, chọn `--store-dir` khác để nhập lại. Thêm `--force` để đo lượt đọc và băm lại payload từ archive. Trong Python, `ingest(max_scenes=None)` tương ứng với `--max-scenes 0`.

Hai adapter tự khởi tạo kho. Khi chỉ cần tạo bảng rỗng, dùng `python -m src.schema --dataset kitti` hoặc `python -m src.schema --dataset nuscenes`. [DVC](./dvc.yaml) hiện có stage `init_schema` cho hai dataset. CLI chạy trọn luồng là đầu việc của M1.

## 2. Phạm vi và phân công

Kho mẫu chung trên Drive riêng của nhóm có khoảng 19 GB. Trên máy Ubuntu 100 GB, ưu tiên tải khoảng 7,4 GB dữ liệu P0 và dự trù 15–20 GB trống khi chạy thử. Py123D và `phenikaa-devkit` là thư viện tham khảo. Nhóm tập trung vào chuẩn hóa dữ liệu, tích hợp codec và kiểm chứng bằng thực nghiệm.

| Ưu tiên | Dữ liệu | Đầu ra |
| :--- | :--- | :--- |
| **P0 · Bắt buộc** | KITTI Raw synced + rectified và nuScenes v1.0-mini | Sáu bảng Parquet, blob gốc hoặc blob nén, chuyển đổi hai chiều trong phạm vi công bố, benchmark bốn trục, QA năm nhóm, chèn lỗi và chặn phát hành, MCAP, CLI, Docker, kiểm thử và bốn bộ tài liệu bàn giao |
| **P1 · Nên có** | PHENIKAA Mini + Calib | Adapter forward, kiểm chứng LAZ và calibration, thử codec mở rộng, WebSocket, báo cáo HTML, tích hợp liên nhóm và mở rộng DVC |
| **P2 · Mở rộng** | Waymo Perception v1.4.3 và KITScenes Sample | Thử adapter bổ sung và KEDec khi có điều kiện kiểm chứng. Ghi `NOT RUN` kèm lý do cho thử nghiệm chưa chạy |

| Phụ trách | Module | Việc cần bàn giao để ghép MVP |
| :--- | :--- | :--- |
| TV1 · Schema & Adapters | [Schema](./src/schema.py), [adapters](./src/adapters/) | Hai kho mẫu theo cùng schema, quy ước khóa, thời gian, calibration và cách định vị payload |
| TV2 · Codecs & Benchmark | [Codecs](./src/codecs/), [benchmark](./src/benchmark.py), [tests](./tests/) | Đọc payload mẫu cùng TV1, đo nén và giải nén, kiểm tra sai số, xuất CSV |
| TV3 · QA, Pipeline & Viz | [QA](./src/qa/), [MCAP](./src/export_mcap.py), [DVC](./dvc.yaml), [reports](./reports/) | QA trước và sau nén, báo cáo theo dataset, MCAP theo scene, CLI và demo |

Các thành viên có thể thử song song trên cùng tập mẫu. Khi đổi schema hoặc giao diện chung, cả nhóm thống nhất trước khi tích hợp. Mỗi PR vào `develop` cần ít nhất một thành viên khác review. Dùng PR để phát hành từ `develop` sang `main`. Tuân thủ [quy tắc kỹ thuật và bảo mật](./SKILL.md) khi xử lý dữ liệu, log và file đầu ra.

## 3. Hợp đồng dữ liệu v0.1

### Luồng xử lý mục tiêu

```mermaid
flowchart TD
  R["data_raw · ZIP, TGZ hoặc thư mục đã giải nén"] --> I["Adapter theo dataset"]
  I --> C["frames · sensors · sensor_samples · blobs · annotations"]
  C --> Q1["QA trước nén"]
  C --> E["Codec và benchmark"]
  E --> B["Blob dẫn xuất và bản ghi trong blobs"]
  B --> Q2["QA sau giải nén"]
  Q1 --> Q["qa_reports.parquet"]
  Q2 --> Q
  Q --> J["qa_report.json theo dataset"]
  C --> M["Xuất MCAP theo scene"]
  B --> M
  Q --> M
  M --> F["Foxglove hoặc Lichtblick"]
  C --> X["Xuất ngược theo phạm vi đã công bố"]
  B --> X
  X --> T["So sánh độc lập với nguồn"]
  J --> H["Báo cáo tổng hợp"]
  T --> H
  E --> H
```

### Thư mục dùng chung

`store_dir` là thư mục chứa trực tiếp sáu file Parquet. Dùng [canonical_store_dir](./src/schema.py) với tên dataset viết thường, ví dụ `kitti` hoặc `nuscenes`. Các bước xử lý cùng một tập mẫu phải nhận cùng `store_dir`.

| Nội dung | Đường dẫn | Bước phụ trách |
| :--- | :--- | :--- |
| Nguồn P0 | `data_raw/kitti/`, `data_raw/nuscenes.tgz` hoặc `data_raw/nuscenes/` | Adapter đọc nguồn |
| Kho chuẩn | `data_unified/tables/<dataset>/` | Adapter ghi dữ liệu, QA ghi kết quả |
| Blob dẫn xuất | `data_unified/blobs/<dataset>/` | Codec |
| Báo cáo QA | `reports/qa/<dataset>/qa_report.json` | QA xuất từ cùng kết quả với bảng Parquet |
| Playback | `data_unified/mcap/<dataset>/<scene_id>.mcap` | MCAP exporter |

### Sáu bảng Parquet

[Schema PyArrow](./src/schema.py) quy định tên cột, kiểu và khả năng nhận `null`. Bảng sau mô tả các khóa và trường cần dùng khi ghép module.

| File | Khóa chính | Ý nghĩa và liên kết |
| :--- | :--- | :--- |
| `frames.parquet` | `frame_id` | Mốc tham chiếu theo `dataset`, `source_version`, `scene_id`, `frame_index`. Lưu `timestamp_ns`, `clock_id`, `source_frame_id` và `ego_pose_4x4` khi có |
| `sensors.parquet` | `calibration_id` | Một cấu hình của `sensor_id`. Lưu `modality`, `sensor_frame`, `extrinsic_t_ego` và các trường camera như `intrinsic_k`, `image_state`, `distortion_coeffs`, `rectification_r`, `projection_p` |
| `sensor_samples.parquet` | `sample_id` | Một lần thu theo `scene_id`, `sensor_id`, `stream_id`. Giữ `timestamp_ns`, `clock_id`, `timestamp_kind`, `source_sample_id`, pose lúc thu và `is_key_frame`. Cho phép `frame_id` hoặc `calibration_id` trống khi nguồn thiếu liên kết |
| `blobs.parquet` | `blob_id` | Một biểu diễn của thành phần `component_key` thuộc `sample_id`. Lưu `storage_ref`, `encoding`, `sha256`, thông tin codec và `derived_from_blob_id` khi có |
| `annotations.parquet` | `annotation_id` | Nhãn gắn với `frame_id` hoặc `sample_id`. Giữ `annotation_type`, `track_id`, `class_name`, `source_class`, `coordinate_frame`, `center_xyz`, `size_lwh`, `quaternion_xyzw` và `source_fields` khi áp dụng |
| `qa_reports.parquet` | `qa_result_id` | Một kết quả theo `run_id`, `rule_id`, `stage`, `severity`, `status`. Truy vết qua `scene_id`, `frame_id`, `sample_id`, `calibration_id` hoặc `blob_id`. Ghi `observed`, `threshold`, `message`, `evidence_ref` khi cần |

Để tìm payload của một frame, nối `frames → sensor_samples` bằng `frame_id`, rồi nối `sensor_samples → blobs` bằng `sample_id`. Tra `sensors` theo `calibration_id`. Khi kiểm tra độ phủ, bắt đầu từ `sensor_samples` để giữ cả lần thu chưa gắn frame. Một lần thu có thể có nhiều phiên bản blob.

### Tọa độ, đồng hồ và lưu trữ

- **Hình học.** Dùng `base_link` theo REP-103, mét, trục +X tiến, +Y trái, +Z lên. Camera giữ hệ optical. Ma trận row-major tuân theo `p_target = T_target_from_source @ p_source`. `extrinsic_t_ego` là `T_base_link_from_sensor`, `ego_pose_4x4` là `T_world_from_base_link`. Kiểm tra `RᵀR ≈ I`, `det(R) ≈ +1` và hàng cuối `[0, 0, 0, 1]`.
- **Box 3D.** Dùng tâm hình học, kích thước theo thứ tự dài, rộng, cao và quaternion đơn vị `xyzw`. Hai dấu `q` và `-q` tương đương. Tính `yaw` khi cần. Trường tùy chọn như `bbox_2d_xyxy`, `mask_ref`, `start_ns`, `end_ns` và `payload_schema_id` có thể nhận `null`.
- **Thời gian.** Dùng `timestamp_ns` kiểu `int64` cùng `clock_id`. Chỉ so trực tiếp các mốc cùng miền đồng hồ. KITTI dùng thời gian tương đối từ mốc sớm nhất trong drive, kể cả đầu scan. Giá trị 0 hợp lệ tại gốc. nuScenes đổi Unix microsecond sang nanosecond bằng phép nhân số nguyên.
- **KITTI Raw.** Khi có OXTS, adapter dùng timestamp OXTS làm mốc frame và đặt gốc `base_link` tại Velodyne. Giữ timestamp riêng từng camera, LiDAR và khoảng quét. Dùng phép chiếu trong [README](./README.md) để tránh cộng baseline hai lần.
- **nuScenes.** Mỗi `sample_data` giữ một lần thu cùng pose nguồn. Pose của keyframe `LIDAR_TOP` dùng để đưa box global về `base_link`. Nếu thiếu pose tham chiếu, kiểm tra `coordinate_frame` trước khi hiển thị box.
- **Payload.** `storage_ref.root` nhận `raw` hoặc `blobs`. Giải quyết `relative_path` dưới thư mục gốc tương ứng bằng [safe_resolve_path](./src/utils/security.py). Dùng `archive_member` hoặc `record_index` khi cần. SHA-256 của payload trong archive tính trên byte của từng file thành viên. Bản nén mới có `blob_id` riêng, giữ `sample_id`, `component_key` và liên kết về bản gốc.
- **Mở rộng.** Adapter mới kế thừa [BaseDatasetAdapter](./src/adapters/base.py), dùng kho riêng và [ingest_snapshot](./src/adapters/store.py). Kiểm tra khả năng chạy lại, xung đột giữa hai tiến trình ghi và phục hồi sau lỗi trước khi ghép vào pipeline.

## 4. Kế hoạch theo tuần

### Tuần 2 · 28/12/2026 – 03/01/2027 · M1

**Mục tiêu** là chạy một lệnh từ dữ liệu nguồn đến playback cho ít nhất một scene KITTI và một scene nuScenes. Ưu tiên tích hợp sớm trước kỳ nghỉ ngày 01/01.

- [x] Chốt schema sáu bảng v0.1, `store_dir`, khóa, hệ tọa độ, timestamp và quy ước calibration.
- [x] Chạy [KITTI Raw](./src/adapters/kitti.py) và [nuScenes mini](./src/adapters/nuscenes.py) trên archive thật. Kiểm tra từng scene mẫu và toàn bộ dữ liệu P0.
- [x] Kiểm tra schema, liên kết bảng, chạy lại, xử lý thiếu scan và phục hồi sau lỗi ghi. Có [test adapter](./tests/test_adapters.py) và [test schema](./tests/test_schema.py).
- [x] Có [benchmark pose](./benchmarks/adapter_poses.py) đối chiếu với pykitti và nuScenes devkit.
- [ ] **28–30/12** · Chốt `configs/sample_manifest.yaml` gồm scene, frame và checksum đầu vào. Thống nhất cách đọc ZIP/TGZ qua `storage_ref`, giao diện codec, QA, MCAP và ngưỡng lỗi ban đầu.
- [ ] **31/12–03/01** · Ghép [benchmark LiDAR](./src/codecs/lidar_codecs.py) và [benchmark camera](./src/codecs/camera_codecs.py) vào dữ liệu mẫu. Thử Zstd, PNG và WebP. Đo dung lượng, thời gian và sai số. Giữ blob dẫn xuất cần cho demo.
- [ ] Hoàn thiện [QA cơ bản](./src/qa/validator.py) cho schema, liên kết, checksum, giá trị bất thường và timestamp theo stream. Ghi kết quả vào Parquet và JSON theo dataset.
- [ ] Hoàn thiện [xuất MCAP](./src/export_mcap.py) cho camera, LiDAR, TF và box 3D. Thử xuất ngược một scene KITTI.
- [ ] **Nghiệm thu M1** · Ghép CLI một lệnh, mở hai scene trên Foxglove hoặc Lichtblick, kiểm tra tua thời gian, đồng bộ và phép chiếu. Cả nhóm ghi lại lỗi cùng giả thuyết tối ưu cho M2.

### Tuần 3 · 04/01 – 10/01/2027 · M2

**Mục tiêu** là kiểm chứng chuyển đổi hai chiều trong phạm vi công bố và chọn phương án nén cho từng nhu cầu sử dụng.

- [ ] Lập `reports/coverage.csv` cho từng trường, nguồn, chiều chuyển đổi và dung sai. Đối chiếu ID, số frame, số lần thu, timestamp, pose, calibration, box 3D và phép chiếu 3D → 2D.
- [ ] Viết exporter chiều ngược cho KITTI Raw và nuScenes. Để chạy độc lập với `data_raw/`, đóng gói đủ payload gốc hoặc lossless cùng metadata cần khôi phục. Thử chạy khi đã ngắt mount nguồn.
- [ ] Dùng bộ so sánh độc lập để kiểm tra round-trip. Cố tình sửa ID, đơn vị thời gian hoặc chiều transform và xác nhận bộ so sánh phát hiện sai lệch.
- [ ] Chốt `configs/benchmark.yaml`. Dùng cùng máy, cùng tập mẫu và điều kiện cache. Ghi cấu hình, phiên bản thư viện, lượt làm nóng, ít nhất ba lượt đo và trung vị.

| Phép đo | P0 | Mở rộng |
| :--- | :--- | :--- |
| LiDAR | Dữ liệu gốc và Zstd | LAZ, Cloudini, SoA kết hợp quantization/delta và Zstd, KEDec nếu khả dụng |
| Camera | PNG, JPEG, WebP | AVI/video và độ trễ truy cập frame bất kỳ |
| Bảng và container | Parquet và Feather trên cùng truy vấn | MCAP với `none`, LZ4 và Zstd |

Đo bốn trục gồm dung lượng, tốc độ mã hóa và giải mã, độ trễ truy cập ngẫu nhiên, độ chính xác. So byte hoặc pixel khi lossless. Dùng RMSE, sai số lớn nhất, PSNR hoặc SSIM theo loại dữ liệu khi lossy.

Để kiểm tra mục tiêu tăng tốc 10×, báo riêng thời gian tính pose, nhập đầy đủ với `--force` và chạy lại khi cache hợp lệ. Lệnh `python -m benchmarks.adapter_poses` chỉ đo phép tính pose sau khi nạp dữ liệu, lấy trung vị bảy lượt. Xem [phụ thuộc benchmark](./README.md). Tốc độ toàn luồng cần đối chứng cùng đầu vào, đầu ra và bước kiểm tra toàn vẹn.

- [ ] P1 · Thêm PHENIKAA sau khi kiểm tra calibration, đồng hồ, các trường `ring` và `point_timestamp` trong LAZ.
- [ ] **Nghiệm thu M2** · Hai dataset P0 đạt round-trip theo phạm vi đã chốt. Bàn giao `reports/roundtrip.csv` và `reports/benchmark_full.csv`. Cả nhóm review và chọn cấu hình cho lưu trữ, huấn luyện perception và neural rendering.

### Tuần 4 · 11/01 – 17/01/2027 · M3

**Mục tiêu** là hoàn thiện QA, trực quan hóa, tích hợp và đóng băng tính năng cùng schema v1.0.

| Nhóm QA | Kiểm tra trước nén và sau giải mã |
| :--- | :--- |
| Schema và toàn vẹn | Sáu bảng, khóa, kiểu, nullable, đường dẫn an toàn, SHA-256 và quan hệ giữa các phiên bản blob |
| Thời gian và đồng bộ | Trùng hoặc lùi thời gian theo scene, stream và đồng hồ. Kiểm tra lệch đồng bộ theo tần số từng cảm biến và các khoảng thiếu dữ liệu |
| Calibration và hình học | Ma trận cứng, quaternion, TF, camera raw/rectified, chiều biến đổi và phép chiếu |
| Dữ liệu cảm biến | NaN, Inf, point cloud rỗng, ảnh hỏng, payload thiếu hoặc sai định dạng |
| Nhãn | Kích thước âm, nhãn thiếu liên kết, hệ tọa độ không phù hợp và cảnh báo box bất thường |

- [ ] Chèn lỗi có nhãn trên bản sao. Đo TP, FP và FN. Lỗi chặn phát hành phải trả mã thoát khác 0.
- [ ] Hoàn thiện layout Foxglove/Lichtblick với camera, LiDAR, cây TF, FoV, box 3D, timestamp, playback, seek và lớp cảnh báo QA.
- [ ] Hoàn thiện CLI và Docker. Gắn nguồn ở chế độ chỉ đọc, cố định phiên bản phụ thuộc và kiểm tra đường dẫn đầu ra trên máy khác.
- [ ] P1 · Mở rộng DVC, thử Foxglove WebSocket và tổng hợp CSV/JSON thành `reports/summary_report.html`.
- [ ] P1 · Ghép kết quả HDMap, VAM, Neural Rendering và Scene Intelligence theo cùng hệ tọa độ và đồng hồ. Gắn nhãn `REAL` hoặc `MOCK` cho từng nguồn.
- [ ] **Nghiệm thu M3** · Bắt đủ lỗi blocking đã cài, không báo lỗi blocking giả trên mẫu sạch. Chạy Docker từ đầu đến cuối, mở layout, review kết quả tích hợp và đóng băng schema v1.0.

### Tuần 5 · 18/01 – 24/01/2027 · M4

- [ ] **18–20/01** · Review chéo bảo mật, tính đúng đắn, RAM và dung lượng đĩa. Sửa lỗi hồi quy. Chạy `python -m pytest --junitxml=reports/pytest_full.xml`.
- [ ] **21–22/01** · Một thành viên khác clone repo, build Docker từ đầu, chạy độc lập hai lần trên cùng manifest P0. Đối chiếu số dòng, khóa, checksum và kết quả logic. Hoàn thiện bốn bộ bàn giao ở mục 7.
- [ ] **23–24/01** · Diễn tập luồng từ nguồn đến playback, chèn lỗi để QA chặn phát hành, truy vết lỗi trên timeline và trình bày số liệu benchmark. Cả ba thành viên tập trả lời câu hỏi về schema, đồng bộ, codec và giới hạn thực nghiệm.
- [ ] **Nghiệm thu M4** · Cả nhóm ký duyệt khi toàn bộ P0 đạt, không còn lỗi blocking và hai lần chạy sạch cho kết quả nhất quán. Merge `develop` vào `main` qua PR và gắn tag `v1.0`. Nếu còn blocker, phát hành bản RC kèm danh sách giới hạn.

## 5. Nhịp phối hợp

- **Đầu tuần, 30 phút** · Chốt đầu việc, người phụ trách, người review và tập mẫu dùng chung.
- **Cuối ngày, 10–15 phút** · Báo phần đã xong kèm commit hoặc số liệu, việc ngày mai và điểm cần hỗ trợ.
- **Cuối tuần, 45–60 phút** · Chạy demo thật, đối chiếu kết quả trên cùng dữ liệu và chốt các quyết định cho tuần tiếp theo.

## 6. Kiểm thử và bằng chứng nghiệm thu

| Lớp kiểm chứng | Phương pháp | Bằng chứng |
| :--- | :--- | :--- |
| Cấu trúc | Đọc lại sáu bảng, kiểm tra khóa, nullable, đường dẫn, checksum và khả năng chạy lại | `pytest_full.xml`, `qa_final.json` |
| Chuyển đổi | So dữ liệu dựng lại với nguồn và kiểm tra hình học độc lập | `coverage.csv`, `roundtrip_final.csv` |
| Chất lượng | Chèn lỗi có nhãn và đo QA trước/sau nén | `fault_final.csv` |
| Vận hành | Hai lượt Docker sạch và kiểm tra playback | `repro_run_1.json`, `repro_run_2.json`, ảnh hoặc video demo |

Đối chiếu từng trường hợp trong [checklist kiểm thử](./SKILL.md). Mục tiêu tối thiểu là 30 test thực chạy, ít nhất sáu trường hợp mỗi nhóm. Khi review, kiểm tra cả phạm vi bao phủ vì nhiều test tham số hóa có thể cùng kiểm tra một quy tắc.

- [ ] A · Schema và đầu vào, gồm khóa của `sensor_samples`, cột bắt buộc, dữ liệu thiếu và nhãn lạ.
- [ ] B · Hình học, calibration, ma trận phản xạ, quaternion, giá trị bất thường và phép chiếu hai chiều.
- [ ] C · Timestamp theo miền đồng hồ, tần số khác nhau, frame bị thiếu, scene một frame và đồng bộ camera–LiDAR.
- [ ] D · Codec, payload hỏng, độ chính xác lossless/lossy và round-trip của hai nguồn P0.
- [ ] E · Kiểm tra checksum, đường dẫn, Unicode, lỗi ghi, phục hồi khi nhập lại và an toàn khi gọi công cụ ngoài.

Kiểm thử tích hợp cần bao phủ thêm topic MCAP, timestamp, TF, seek và mã thoát CLI khi có lỗi blocking. Dùng `PASS`, `FAIL`, `WARN`, `N/A` hoặc `NOT RUN` theo kết quả thực tế. Ghi lý do cho mục chưa chạy và đánh dấu riêng dữ liệu mô phỏng.

## 7. Bàn giao v1.0

| Bộ bàn giao | Nội dung dự kiến |
| :--- | :--- |
| 1. Đặc tả định dạng | `docs/common_format_spec.md` mô tả sáu bảng, khóa, nullable, phiên bản và tham chiếu payload |
| 2. Quy ước | `docs/conventions.md` mô tả hệ tọa độ, timestamp, calibration, box và ánh xạ từng nguồn |
| 3. PoC chạy được | CLI, Docker, README, các file bằng chứng, demo Foxglove/Lichtblick và báo cáo HTML nếu triển khai P1 |
| 4. Kiểm soát chất lượng và phát hành | `docs/data_quality_checklist.md`, `reports/integration_report.md`, `docs/release_guidelines.md` |

### Cấu trúc báo cáo dự kiến

```text
reports/
├── qa/<dataset>/qa_report.json   # Kết quả QA theo dataset
├── run_manifest.json             # run_id, commit, schema, config, hash đầu vào
├── coverage.csv                  # Ánh xạ forward/reverse và dung sai
├── roundtrip_final.csv           # expected, actual, abs_error, tolerance, status
├── benchmark_final.csv           # Dung lượng, thời gian, RAM, sai số, số lượt đo
├── qa_final.json                 # Tổng hợp theo run_id, dataset, stage và rule
├── fault_final.csv               # Lỗi đã chèn, kết quả phát hiện, TP/FP/FN
├── pytest_full.xml
├── repro_run_1.json
├── repro_run_2.json
├── figures/
├── summary_report.html           # P1
├── benchmark_report.md
├── integration_report.md         # Nguồn REAL / MOCK và mức độ tích hợp
└── release_checklist.md          # Kết quả M1–M4 và xác nhận của ba thành viên
```

### Checklist phát hành

- [ ] M1 · Demo E2E chạy được trên mẫu của cả hai dataset.
- [ ] M2 · Round-trip đạt trong phạm vi công bố. Benchmark đủ bốn trục, có khuyến nghị theo mục đích sử dụng.
- [ ] M3 · Schema và conventions v1.0 đã được review. QA bắt đủ lỗi blocking đã chèn, playback và lớp QA hoạt động.
- [ ] M4 · Đủ độ phủ kiểm thử, hai lượt Docker sạch tái lập được và có đủ bốn bộ bàn giao.
- [ ] Mỗi số liệu truy vết được về lần chạy, đầu vào và file kết quả. Ghi rõ độ phủ P1/P2, các mục chưa chạy và giới hạn còn lại.
- [ ] Git sạch dữ liệu thô, blob lớn và thông tin nhạy cảm. Cả ba thành viên đã ký duyệt.
