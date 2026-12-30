---
name: team5-hard-engineering-rules
description: Quy tắc kỹ thuật bắt buộc cho Team 5 (Data Engineering & Quality) trên dự án av-data-foundation (6 bảng Parquet + Blob gốc/nén → Hybrid MCAP) với 5 bộ dataset (nuScenes, KITTI Raw, Waymo, PHENIKAA, KITScenes; Py123D là thư viện tham khảo).
---

# Team 5 – Hard Engineering Rules (`SKILL.md`)

Tài liệu này là **quy tắc bắt buộc** cho cả nhóm trước khi viết code, tạo Pull Request (PR) hoặc báo cáo hoàn thành bất kỳ task nào trên dự án `av-data-foundation`. Repo đang ở chế độ **Public**, vì vậy phải kiểm soát chặt dữ liệu, secret và PII trước mỗi lần push.

## 0. Khung dự án & Chuẩn dữ liệu đa dataset

Kiến trúc chuẩn của dự án: **`data_raw/` → Adapters (`src/adapters/`) → 6 bảng Parquet + Blob gốc hoặc blob nén (`data_unified/`) → QA (`src/qa/`) → Hybrid MCAP (`src/export_mcap.py`)**.

* **5 bộ dataset mục tiêu:** `nuScenes`, `KITTI Raw`, `Waymo`, `PHENIKAA`, `KITScenes`.
* **Thư viện tham khảo:** `Py123D` (tham khảo chuẩn Apache Arrow và ánh xạ đa nguồn, không coi là dataset thô thứ 6).
* **Quy ước hệ trục & đơn vị thống nhất (`src/schema.py`):**
  * Hệ tọa độ chuẩn: `base_link` right-handed REP-103 (`+X` hướng trước xe, `+Y` sang trái, `+Z` hướng lên), đơn vị **mét (m)**.
  * Chiều phép biến đổi: `T_target_from_source` (`p_target = T_target_from_source × p_source`).
  * Thời gian chuẩn: **`int64` nanosecond (`timestamp_ns`)** theo miền đồng hồ ghi trong **`clock_id`**. Chỉ gắn UTC khi nguồn có mốc UTC đáng tin cậy; `timestamp_kind` phân biệt thời điểm thu với mốc đồng bộ/tham chiếu.
  * **6 bảng Parquet cốt lõi:** `frames`, `sensors`, `sensor_samples`, `blobs`, `annotations`, `qa_reports`.
* **Xử lý đặc thù từng dataset khi viết Adapter / Codec / QA:**
  * **nuScenes:** Multi-camera + LiDAR + quaternion pose; phải chuyển đổi chính xác chuỗi `sensor → ego → global` về `extrinsic_t_ego` và `ego_pose_4x4` tại thời điểm thu (`sensor_samples`).
  * **KITTI Raw:** Camera + Velodyne `.bin` (float32 `x, y, z, intensity`); quy đổi `Tr_velo_to_cam`, `R0_rect`, `P2` về `base_link` và `intrinsic_k` / `rectification_r` / `projection_p`.
  * **Waymo:** Multi-camera + multi-LiDAR (`TOP`, `FRONT`, `SIDE`, `REAR`) đóng gói trong `.tfrecord` / range image; lưu ý `return_1` và `return_2` dùng chung `sample_id` và phân biệt bằng `component_key` trong `blobs.parquet`.
  * **PHENIKAA:** Dữ liệu thực tế nội bộ; lưu ý đường dẫn/tên file có thể chứa khoảng trắng hoặc tiếng Việt có dấu, kiểm tra chặt calibration và timestamp thực tế.
  * **KITScenes:** Khảo sát ở mức mở rộng (`P2`), ghi rõ coverage và không chặn tiến độ `P0` (`KITTI Raw` + `nuScenes`).

## 1. Code ngắn gọn – Nhanh nhất – Nhẹ nhất – Dễ hiểu

* **Tối giản code & thư viện:** Không cài thêm thư viện nặng nếu Python stdlib hoặc stack trong `requirements.txt` (`numpy`, `pyarrow`, `duckdb`, `pandas`, `pandera`, `opencv-python-headless`, `zstandard`, `mcap`, `pytest`, `dvc`, tùy chọn `laspy[laszip]`, `open3d`) đã làm được.
* **Ưu tiên vectorized & streaming:**
  * Dùng **NumPy / PyArrow / DuckDB** thay cho vòng lặp `for` thuần Python trên từng điểm LiDAR hoặc từng dòng bảng.
  * Xử lý dữ liệu lớn theo **chunk / generator**; giải phóng bộ nhớ tạm ngay sau khi ghi xong để không tràn RAM/SSD.
* **Không lưu trùng file nén thử:** Khi benchmark codec, giải mã ra RAM → nén đo `comp_bytes`, `encode_ms`, `decode_ms`, sai số → xóa file tạm ngay. Bản nén dẫn xuất trong `blobs.parquet` giữ `sample_id` + `component_key`, tạo `blob_id` mới và trỏ về blob gốc qua `derived_from_blob_id`.
* **Tái sử dụng helper chung:** Dùng các hàm bảo mật/hash sẵn có trong `src/utils/security.py` (`safe_resolve_path`, `sha256_file`) thay vì tự viết lại.
* **Comment dễ hiểu:** Viết comment ngắn gọn giải thích **vì sao (why)** cho các bước không hiển nhiên (quy đổi hệ trục tọa độ về `base_link`, đơn vị nanosecond/`clock_id`, công thức sai số, workaround thư viện).

## 2. Kiểm thử bắt buộc: Ít nhất 30 trường hợp thực tế trước khi báo cáo xong task

Mọi task/module trước khi báo cáo release **phải chạy `pytest` đạt tối thiểu 30 test case thực tế**, phủ đủ 5 nhóm sau:

### Nhóm A – Schema & dữ liệu đầu vào (tối thiểu 6 test)

1. Thiếu cột bắt buộc trong 6 bảng chuẩn (`frames`, `sensors`, `sensor_samples`, `blobs`, `annotations`, `qa_reports`).
2. Sai kiểu dữ liệu (ví dụ `timestamp_ns` là chuỗi thay vì `int64`, `ego_pose_4x4` sai độ dài 16).
3. File/dataset đầu vào rỗng (0 byte hoặc 0 dòng).
4. Giá trị `null` / `None` ở các trường khóa bắt buộc (`frame_id`, `sensor_id`, `sample_id`, `blob_id`, `scene_id`, `dataset`).
5. Trùng lặp bản ghi (ví dụ trùng `sample_id`, hoặc trùng `sample_id + component_key + encoding + codec`).
6. Nhãn class lạ, `sensor_samples.frame_id` / `calibration_id` nullable hợp lệ, hoặc chuỗi Unicode/ký tự đặc biệt (`PHENIKAA`).

### Nhóm B – Hình học 3D, Calibration & Giá trị bất thường (tối thiểu 6 test)

7. Point cloud chứa `NaN` hoặc `+Inf / -Inf`.
8. Point cloud rỗng (0 điểm) hoặc chỉ có 1 điểm.
9. Tọa độ vượt ngưỡng vật lý cảm biến (ví dụ > 500 m).
10. Ma trận `extrinsic_t_ego` hoặc `ego_pose_4x4` suy biến, phản xạ (`det(R) = -1`), không trực giao (`RᵀR ≠ I`), hoặc hàng cuối khác `[0, 0, 0, 1]`.
11. Ma trận `intrinsic_k` có tiêu cự `fx <= 0` hoặc `fy <= 0` (hoặc sai kích thước 3×3 / 9 phần tử).
12. Quy đổi hệ tọa độ 2 chiều (`nguồn -> base_link -> nguồn`) cho `KITTI` / `nuScenes` (và dataset mở rộng nếu có) lệch quá ngưỡng cho phép (`pytest.approx`).

### Nhóm C – Đồng bộ thời gian & Frame (tối thiểu 6 test)

13. Timestamp bị âm, bằng `0` hoặc sai đơn vị (giây/micro-giây/mili-giây lẫn với nanosecond).
14. Timestamp không tăng đơn điệu (nhảy lùi thời gian trong cùng `stream_id` / `scene_id`).
15. Mất/thiếu frame giữa chuỗi (`delta_t` vượt ngưỡng).
16. Lệch đồng bộ Camera – LiDAR trong cùng `frame_id` vượt ngưỡng (> 50 ms khi chung `clock_id`).
17. Tần số lấy mẫu không đều giữa các cảm biến (10 Hz LiDAR vs 20–30 Hz Camera, hoặc multi-LiDAR `Waymo`).
18. Scene chỉ có duy nhất 1 frame (biên dưới).

### Nhóm D – Nén, Giải nén & Round-trip (tối thiểu 6 test)

19. Round-trip lossless khớp bit-exact (`raw -> compress -> decompress == raw`).
20. Round-trip lossy nằm trong ngưỡng sai số chấp nhận được (Chamfer / max error / PSNR / SSIM).
21. Dữ liệu nén bị cắt cụt (truncated) hoặc hỏng header (corrupted magic bytes).
22. File đầu vào không đúng định dạng phần mở rộng (ví dụ file text đổi đuôi `.laz` / `.bin` / `.jpg`).
23. Dữ liệu cực lớn (stress test kiểm tra RAM/thời gian chạy).
24. Ảnh đen hoàn toàn / trắng hoàn toàn / kích thước lẻ hoặc khác chuẩn độ phân giải giữa các dataset.

### Nhóm E – Bảo mật, Đường dẫn & Lỗi hệ thống (tối thiểu 6 test)

25. File blob trỏ tới không tồn tại (`FileNotFoundError`).
26. Mã băm `sha256` không khớp với giá trị ghi trong `blobs.parquet`.
27. Đường dẫn chứa path traversal (`../../etc/passwd`) bị `safe_resolve_path` từ chối.
28. Tên file chứa khoảng trắng, ký tự đặc biệt hoặc tiếng Việt có dấu.
29. Thư mục đầu ra chưa tồn tại (tự tạo an toàn) hoặc không có quyền ghi (bắt lỗi rõ ràng).
30. Input đầu vào chứa payload độc hại/chuỗi bất thường khi gọi công cụ ngoài (ví dụ `ffmpeg` hoặc CLI nén không dùng `shell=True`).

> **Quy tắc cứng:** Không được dùng test giả (`assert True`), không bỏ qua test lỗi bằng `@pytest.mark.skip` khi báo cáo hoàn thành.

## 3. Chuẩn bảo mật dữ liệu (bắt buộc với repo Public)

* **Cấm hardcode thông tin nhạy cảm:** API key, token, mật khẩu, credential Google Cloud/Drive/HuggingFace **tuyệt đối không** viết trong code hay commit lên Git. Chỉ đọc qua biến môi trường hoặc file `.env` (nằm trong `.gitignore`).
* **Cấm deserialization không an toàn:** Không dùng `pickle`, `eval()`, `exec()`, `yaml.load()`. Chỉ dùng **Parquet, JSON, Protobuf, `yaml.safe_load()`**.
* **An toàn khi gọi lệnh hệ thống:** Khi gọi `ffmpeg` hoặc CLI ngoài bằng `subprocess.run(...)`, luôn truyền **danh sách đối số (`list`)** và **tuyệt đối không dùng `shell=True`**.
* **Chống Path Traversal & validate input:** Luôn dùng `safe_resolve_path` (kiểm tra `Path.resolve()` + `is_relative_to(base_dir)`) để đảm bảo đường dẫn nằm trong thư mục dữ liệu cho phép.
* **Kiểm tra toàn vẹn dữ liệu:** Luôn tính bằng `sha256_file`, lưu và xác minh mã băm **`sha256`** cho file blob sau khi chuyển đổi/tải về.
* **Bảo vệ dữ liệu cá nhân (PII):** Không in email cá nhân, token, đường dẫn máy cá nhân nhạy cảm hoặc tọa độ GPS thô nhạy cảm (đặc biệt với dữ liệu thực tế `PHENIKAA`) vào log công khai hay báo cáo commit trên GitHub.

## 4. Quy ước Git & Phối hợp nhóm

* **Không khóa cứng module:** Cả nhóm làm việc linh hoạt theo mục tiêu tuần và tinh thần **Compare & Align** (có thể thử nghiệm song song trên cùng contract & tập dữ liệu mẫu để đối chiếu bằng số liệu).
* **Quy ước đặt tên nhánh: `<type>/<tên>-<task>`**
  * `feat/<tên>-<task>` — tính năng mới (ví dụ: `feat/hoangda-schema-adapters`)
  * `fix/<tên>-<task>` — sửa lỗi
  * `docs/<tên>-<task>` — tài liệu / spec
  * `chore/<tên>-<task>` — cấu hình repo, CI, DVC
  * `exp/<tên>-<task>` — thử nghiệm / benchmark đối chiếu
* **Quy trình Pull Request:**
  * Tách nhánh từ **`develop`** và mở PR về **`develop`**. Tuyệt đối không push thẳng vào `main` hoặc `develop`.
  * Mọi PR cần **≥ 1 thành viên còn lại review** và **CI pass** trước khi merge.
  * Nếu thay đổi **schema 6 bảng (`src/schema.py`)** hoặc contract chung, cần thảo luận và được cả nhóm đồng thuận trước khi merge.
  * Chỉ merge `develop → main` khi đạt mốc release.

### Danh sách CẤM push lên GitHub (bắt buộc trong `.gitignore`)

```gitignore
# Dữ liệu & file đầu ra nặng
data_raw/*
!data_raw/.gitkeep
data_unified/blobs/**
!data_unified/blobs/.gitkeep
!data_unified/blobs/*/.gitkeep
data_unified/mcap/*
!data_unified/mcap/.gitkeep
data_unified/tables/*.parquet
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
.venv-*/
.vscode/
.idea/
.DS_Store
```

## 5. Checklist bắt buộc trước khi báo cáo "Hoàn thành task"

Chạy đủ các kiểm tra sau và chỉ báo cáo xong khi tất cả đều đạt:

```bash
# 1. Kiểm tra trạng thái & phạm vi thay đổi so với develop
git status
git diff --stat origin/develop

# 2. Kiểm tra lint & chạy test (tối thiểu 30 test case khi release)
ruff check src tests
pytest -v

# 3. Kiểm tra không rò rỉ file data/secret trước khi push
git ls-files | grep -E '\.(parquet|laz|las|zst|cloudini|mcap|tfrecord|bin|pcd|avi|mp4|mov|env)$' | grep -v '\.env\.example$' || echo "Clean"

# 4. Kiểm tra pipeline DVC (nếu đã khởi tạo DVC và task có đụng dvc.yaml)
dvc status
```

Báo cáo ngắn gọn kèm: **link PR**, **số test passed**, và **bảng số liệu/kết quả chính** (dung lượng, tốc độ MB/s, độ trễ random access hoặc số lỗi QA phát hiện được).
