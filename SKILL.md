---
name: team5-hard-engineering-rules
description: Quy tắc kỹ thuật cho Team 5 (Data Engineering & Quality) trên dự án av-data-foundation (Parquet + blob gốc hoặc blob nén → Hybrid MCAP).
---

# Team 5 – Hard Engineering Rules (`SKILL.md`)

Tài liệu này là **quy tắc bắt buộc** cho cả 3 thành viên trước khi viết code, tạo Pull Request (PR) hoặc báo cáo hoàn thành bất kỳ task nào trên dự án `av-data-foundation`.

## 0. Khung dự án & Chuẩn dữ liệu đa dataset

Kiến trúc chuẩn của dự án là **`data_raw/` → Adapters (`src/adapters/`) → 6 bảng Parquet + blob gốc hoặc blob nén (`data_unified/`) → QA (`src/qa/`) → Hybrid MCAP (`src/export_mcap.py`)**.

* **Dataset P0:** KITTI Raw và nuScenes. Các nguồn mở rộng gồm Waymo, PHENIKAA và KITScenes. Py123D là thư viện tham khảo.
* **Quy ước hệ trục & đơn vị thống nhất (`src/schema.py`):**
  * Hệ tọa độ chuẩn: `base_link` (`+X` hướng trước xe, `+Y` sang trái, `+Z` hướng lên), đơn vị **mét (m)**.
  * Thời gian chuẩn dùng **nanosecond (`timestamp_ns: int64`)** đi cùng `clock_id`. Giữ mốc tương đối khi UTC chưa được xác minh.
  * Sáu bảng Parquet gồm `frames`, `sensors`, `sensor_samples`, `blobs`, `annotations`, `qa_reports`. `store_dir` là `data_unified/tables/<dataset>/`. Xem khóa và quy ước kiểu dữ liệu trong [README](./README.md#schema-chuẩn-hóa-gồm-6-bảng-v01).
* **Xử lý đặc thù từng dataset khi viết Adapter / Codec / QA:**
  * **nuScenes:** Multi-camera + LiDAR + quaternion pose; phải chuyển đổi chính xác chuỗi `sensor → ego → global` về `extrinsic_t_ego` và `ego_pose_4x4`.
  * **KITTI Raw:** Camera đã rectified, Velodyne `.bin` (`float32` gồm `x, y, z, intensity`), OXTS và tracklet. Dùng calibration Raw, gồm `calib_velo_to_cam.txt`, `R_rect_*` và `P_rect_*`.
  * **waymo:** Multi-camera + multi-LiDAR (`TOP`, `FRONT`, `SIDE`, `REAR`) đóng gói trong `.tfrecord` / range image; lưu ý giải mã range image sang point cloud `base_link`, xử lý đa cảm biến và 3D bounding boxes.
  * **PHENIKAA:** Dữ liệu thực tế nội bộ; lưu ý đường dẫn/tên file có thể chứa khoảng trắng hoặc tiếng Việt có dấu, kiểm tra chặt calibration và timestamp thực tế.
  * **Py123D:** Dùng làm tài liệu tham khảo cho mapping đa nguồn sang schema chung.

## 1. Code ngắn gọn – Nhanh nhất – Nhẹ nhất – Dễ hiểu

* **Tối giản code & thư viện:** Không cài thêm thư viện nặng nếu Python stdlib hoặc stack trong `requirements.txt` (`numpy`, `pyarrow`, `duckdb`, `pandas`, `pandera`, `opencv-python-headless`, `zstandard`, `mcap`, `dvc`, tùy chọn `laspy[laszip]`, `open3d`) đã làm được.
* **Ưu tiên vectorized & streaming:**
  * Dùng **NumPy / PyArrow / DuckDB** thay cho vòng lặp `for` thuần Python trên từng điểm LiDAR hoặc từng dòng bảng.
  * Xử lý dữ liệu lớn theo **chunk / generator**; giải phóng bộ nhớ tạm ngay sau khi ghi xong để không tràn RAM/SSD.
* **Không lưu trùng file nén thử:** Khi benchmark codec, giải mã ra RAM → nén đo `comp_bytes`, `encode_ms`, `decode_ms`, sai số → xóa file tạm ngay.
* **Tái sử dụng helper chung:** Dùng các hàm bảo mật/hash sẵn có trong `src/utils/security.py` (`safe_resolve_path`, `sha256_file`) thay vì tự viết lại.
* **Comment dễ hiểu:** Viết comment ngắn gọn giải thích **vì sao (why)** cho các bước không hiển nhiên (quy đổi hệ trục tọa độ giữa nuScenes/KITTI/waymo/PHENIKAA/py123d về `base_link`, đơn vị nanosecond, công thức sai số, workaround thư viện). Không comment lặp lại tên hàm hiển nhiên.

## 2. Kiểm thử bắt buộc: Ít nhất 30 trường hợp thực tế trước khi báo cáo xong task

Mọi task/module trước khi báo cáo hoàn thành **phải chạy `pytest` đạt tối thiểu 30 test case thực tế**, phủ đủ 5 nhóm sau:

### Nhóm A – Schema & dữ liệu đầu vào (tối thiểu 6 test)

1. Thiếu cột bắt buộc trong bảng/file nguồn (`frames`, `sensors`, `sensor_samples`, `blobs`, `annotations`, `qa_reports`).
2. Sai kiểu dữ liệu (ví dụ `timestamp_ns` là chuỗi thay vì `int64`, `ego_pose_4x4` sai độ dài 16).
3. File/dataset đầu vào rỗng (0 byte hoặc 0 dòng).
4. Giá trị `null` / `None` ở các trường khóa (`frame_id`, `sensor_id`, `scene_id`, `dataset`).
5. Trùng khóa chính của bảng, như `sample_id` hoặc `calibration_id`.
6. Nhãn class lạ, frame thiếu một modality (camera-only / lidar-only), hoặc chuỗi Unicode/ký tự đặc biệt trong tên/ghi chú (`PHENIKAA`).

### Nhóm B – Hình học 3D, Calibration & Giá trị bất thường (tối thiểu 6 test)

7. Point cloud chứa `NaN` hoặc `+Inf / -Inf`.
8. Point cloud rỗng (0 điểm) hoặc chỉ có 1 điểm.
9. Tọa độ vượt ngưỡng vật lý cảm biến (ví dụ > 500 m).
10. Ma trận `extrinsic_t_ego` hoặc `ego_pose_4x4` sai kích thước, sai hàng cuối, hoặc phần quay không thỏa `RᵀR ≈ I` và `det(R) ≈ +1`.
11. Ma trận `intrinsic_k` có tiêu cự `fx <= 0` hoặc `fy <= 0` (hoặc sai kích thước 3×3 / 9 phần tử).
12. Quy đổi hệ tọa độ 2 chiều (`nguồn -> base_link -> nguồn`) cho nuScenes / KITTI / waymo / PHENIKAA / py123d lệch quá ngưỡng cho phép (`pytest.approx`).

### Nhóm C – Đồng bộ thời gian & Frame (tối thiểu 6 test)

13. Timestamp nằm ngoài miền thời gian hoặc sai đơn vị. `0` hợp lệ ở mốc đầu của đồng hồ tương đối.
14. Timestamp không tăng đơn điệu (nhảy lùi thời gian trong cùng 1 `scene_id`).
15. Mất/thiếu frame giữa chuỗi (`delta_t` vượt ngưỡng).
16. Lệch đồng bộ Camera – LiDAR trong cùng `frame_id` vượt ngưỡng (> 50 ms).
17. Tần số lấy mẫu không đều giữa các cảm biến (10 Hz LiDAR vs 20–30 Hz Camera, hoặc multi-LiDAR `waymo`).
18. Scene chỉ có duy nhất 1 frame (biên dưới).

### Nhóm D – Nén, Giải nén & Round-trip (tối thiểu 6 test)

19. Round-trip lossless khớp bit-exact (`raw -> compress -> decompress == raw`).
20. Round-trip lossy nằm trong ngưỡng sai số chấp nhận được (Chamfer / max error / PSNR / SSIM).
21. Dữ liệu nén bị cắt cụt (truncated) hoặc hỏng header (corrupted magic bytes).
22. File đầu vào không đúng định dạng phần mở rộng (ví dụ file text đổi đuôi `.laz` / `.bin` / `.jpg`).
23. Dữ liệu cực lớn (stress test kiểm tra RAM/thời gian chạy).
24. Ảnh đen hoàn toàn / trắng hoàn toàn / kích thước lẻ hoặc khác chuẩn độ phân giải giữa các dataset (KITTI vs nuScenes vs waymo).

### Nhóm E – Bảo mật, Đường dẫn & Lỗi hệ thống (tối thiểu 6 test)

25. File blob trỏ tới không tồn tại (`FileNotFoundError`).
26. Mã băm `sha256` không khớp với giá trị ghi trong `blobs.parquet`.
27. Đường dẫn chứa path traversal (`../../etc/passwd`) bị `safe_resolve_path` từ chối.
28. Tên file chứa khoảng trắng, ký tự đặc biệt hoặc tiếng Việt có dấu.
29. Thư mục đầu ra chưa tồn tại (tự tạo an toàn) hoặc không có quyền ghi (bắt lỗi rõ ràng).
30. Input đầu vào chứa payload độc hại/chuỗi bất thường khi gọi công cụ ngoài (ví dụ `ffmpeg` hoặc CLI nén không dùng `shell=True`).

> **Quy tắc cứng:** Không được dùng test giả (`assert True`), không bỏ qua test lỗi bằng `@pytest.mark.skip` khi báo cáo hoàn thành.

## 3. Chuẩn bảo mật dữ liệu

* **Cấm hardcode thông tin nhạy cảm:** API key, token, mật khẩu, credential Google Cloud/Drive/HuggingFace **tuyệt đối không** viết trong code hay commit lên Git. Chỉ đọc qua biến môi trường hoặc file `.env` (phải nằm trong `.gitignore`).
* **Cấm deserialization không an toàn:** Không dùng `pickle`, `eval()`, `exec()`, `yaml.load()`. Chỉ dùng **Parquet, JSON, Protobuf, `yaml.safe_load()`**.
* **An toàn khi gọi lệnh hệ thống:** Khi gọi `ffmpeg` hoặc CLI ngoài bằng `subprocess.run(...)`, luôn truyền **danh sách đối số (`list`)** và **tuyệt đối không dùng `shell=True`**.
* **Chống Path Traversal & validate input:** Luôn dùng `safe_resolve_path` (kiểm tra `Path.resolve()` + `is_relative_to(base_dir)`) để đảm bảo đường dẫn nằm trong thư mục dữ liệu cho phép.
* **Kiểm tra toàn vẹn dữ liệu:** Luôn tính bằng `sha256_file`, lưu và xác minh mã băm **`sha256`** cho file blob sau khi chuyển đổi/tải về.
* **Bảo vệ dữ liệu cá nhân (PII):** Không in email cá nhân, token, đường dẫn máy cá nhân nhạy cảm hoặc tọa độ GPS thô nhạy cảm (đặc biệt với dữ liệu thực tế `PHENIKAA`) vào log công khai hay báo cáo commit trên GitHub.

## 4. Phân quyền module & Kỷ luật Git (Chống loãng repo)

### Quyền sở hữu module (KHÔNG sửa chéo)

| Thành viên | Nhánh làm việc | Thư mục / File ĐƯỢC phép sửa | CẤM tự ý sửa |
| :--- | :--- | :--- | :--- |
| **TV1 – Schema & Adapters** | `feat/tv1-*` | `src/schema.py`, `src/adapters/` (`nuscenes`, `kitti`, `waymo`, `phenikaa`, `py123d`) | `src/codecs/`, `src/qa/`, `src/export_mcap.py` |
| **TV2 – Codecs & Benchmark** | `feat/tv2-*` | `src/codecs/`, `src/benchmark.py`, `tests/` | `src/adapters/`, `src/qa/`, `src/export_mcap.py` |
| **TV3 – QA, Pipeline & Viz** | `feat/tv3-*` | `src/qa/`, `src/export_mcap.py`, `dvc.yaml`, `reports/` | `src/adapters/`, `src/codecs/` |

* Nếu cần thay đổi tên cột của **6 bảng Parquet** hoặc sửa `src/utils/`, phải thống nhất trước với cả nhóm rồi mới sửa trên nhánh `feat/tv1-*`.
* Mỗi lần code xong, chỉ tạo PR từ nhánh `feat/tvX-*` về **`develop`**. Tuyệt đối không push thẳng vào `main` hoặc `develop`.

### Danh sách CẤM push lên GitHub (bắt buộc trong `.gitignore`)

```gitignore
# Dữ liệu & file đầu ra nặng
data_raw/
data_unified/blobs/
data_unified/mcap/
data_unified/tables/**/*.parquet
*.laz
*.zst
*.cloudini
*.mcap
*.tfrecord
*.pcd
*.bin
*.avi
*.mp4
*.mov
*.png
*.jpg
*.jpeg
*.webp

# File tạm, môi trường & bảo mật
.env
*.tmp
*.bak
*.cache
*.log
__pycache__/
*.py[cod]
.pytest_cache/
.venv/
.vscode/
.idea/
.DS_Store
```

## 5. Checklist bắt buộc trước khi báo cáo "Hoàn thành task"

Chạy đủ các kiểm tra sau và chỉ báo cáo xong khi tất cả đều đạt:

```bash
# 1. Kiểm tra không sửa nhầm module thành viên khác & không dính file rác
git status
git diff --stat origin/develop

# 2. Kiểm tra chạy tối thiểu 30 test case thực tế
pytest -v

# 3. Kiểm tra không rò rỉ file data/secret trước khi push
git ls-files | grep -E '\.(parquet|laz|zst|mcap|tfrecord|bin|pcd|env|tmp|log|avi|mp4|mov)$' || echo "Clean"

# 4. Kiểm tra pipeline DVC (nếu task có đụng dvc.yaml hoặc stage đầu ra)
dvc status
```

Báo cáo ngắn gọn kèm: **link PR**, **số test passed (≥ 30)**, và **bảng số liệu/kết quả chính** (dung lượng, tốc độ MB/s hoặc số lỗi QA phát hiện được).
