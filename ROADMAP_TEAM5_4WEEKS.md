d# ROADMAP 4 TUẦN — TEAM 5: DATA ENGINEERING & QUALITY

**Dự án:** E2E Data Foundation & Scenario Intelligence  
**Repository:** [Intern-VAM-T5](https://github.com/AnhHoangDepTrai/Intern-VAM-T5)  
**Thành viên:** Đỗ Anh Hoàng, Nguyễn Huy Tấn, Nguyễn Thanh Tùng  
**Thời gian thực hiện:** 4 tuần (`28/12/2026 – 24/01/2027`, tương ứng **Week 2 → Week 5** của kỳ thực tập; kế thừa tuần 1 khảo sát ban đầu)  
**Mục tiêu cốt lõi:** Chốt **MVP chạy được luồng demo E2E ngay cuối Week 2**, sau đó dùng **Week 3–5** để đào sâu kỹ thuật, đối chiếu đa góc nhìn, tối ưu nén/chất lượng, sửa lỗi và bàn giao bản `v1.0` tái lập được.

---

## 1\. Triết lý làm việc & cơ chế phối hợp nhóm

Thay vì chia cứng từng module khép kín cho từng cá nhân (dễ lệch tải, sinh góc nhìn chủ quan và mất bức tranh tổng thể), nhóm vận hành theo cơ chế **Mục tiêu chung – Thực thi linh hoạt – Đối chiếu đa chiều**:

1. **Chung mục tiêu theo chặng, không ép cách làm chi tiết:**  
   Mỗi tuần có mục tiêu, đầu ra và tiêu chí nghiệm thu rõ ràng cho **cả 3 thành viên**. Nhóm chủ động chia nhỏ việc theo sức thực tế ở từng chặng, hỗ trợ chéo ngay khi có khâu chậm tiến độ.  
2. **Đa góc nhìn & tranh biện bằng số liệu (`Compare & Align`):**  
   Với các bài toán có nhiều cách tiếp cận (thiết kế schema, chiến lược nén/tối ưu, ngưỡng QA), các thành viên đều có thể đề xuất hoặc thử nghiệm song song trên **cùng bộ khung & cùng tập dữ liệu mẫu**, sau đó họp đối chiếu để chọn phương án tốt nhất dựa trên số đo thực tế thay vì cảm tính.  
3. **Mọi thành viên đều nắm toàn cảnh hệ thống:**  
   - Mọi Pull Request vào `develop` cần **ít nhất 1–2 thành viên còn lại review** (vừa bắt lỗi sớm, vừa đảm bảo cả 3 đều hiểu code toàn hệ thống).  
   - **Luân phiên vai trò Điều phối tích hợp (Integrator)** mỗi tuần để đảm bảo bản demo/merge cuối tuần chạy trơn tru, tránh "cha chung không ai quản" và tránh dồn gánh nặng lên một người.  
4. **Quy tắc Git & an toàn dữ liệu:**  
   - Dùng nhánh `develop` làm nhánh tích hợp, chỉ merge vào `main` khi đạt chuẩn release; không push thẳng `main`.  
   - Không commit dữ liệu thô, file `.mcap`/blob lớn, hay secret lên Git.  
   - Đánh giá trung thực theo 5 trạng thái: **`PASS` / `FAIL` / `WARN` / `N/A` / `NOT RUN`** (không đánh dấu `PASS` cho phần chưa chạy hoặc mock).

---

## 2\. Phạm vi, Dữ liệu sẵn có & Phân tầng ưu tiên

- **Nguyên tắc kỹ thuật:** Không huấn luyện mô hình AI; không tự chế thuật toán nén lõi hay container nhị phân từ con số 0 — tập trung **chuẩn hóa schema, phối hợp/tối ưu trên chuẩn công nghiệp có sẵn và chứng minh bằng thực nghiệm**.  
- **Kho dữ liệu chung (\~19 GB đã gom sẵn trên Google Drive Private):**  
  Nhóm đã chuẩn bị sẵn đầy đủ 5 bộ dữ liệu mẫu: `KITTI Raw` (\~3.5 GB), `nuScenes v1.0-mini` (\~3.9 GB), `Waymo Perception v1.4.3` (\~3.9 GB), `KITScenes Sample` (\~4.9 GB), `PHENIKAA Mini + Calib` (\~3.5 GB), cùng mã nguồn tham khảo `phenikaa-devkit` và `Py123d` *(lưu ý: `Py123d` là thư viện/chuẩn Arrow tham khảo, không phải dataset thô)*.  
  - Cả nhóm dùng chung **1 file `configs/sample_manifest.yaml`** có đường dẫn chuẩn, danh sách scene/frame và checksum SHA-256.  
  - Trên máy Ubuntu 100 GB, mỗi thành viên chỉ tải về local đúng bộ đang cần chạy (ưu tiên `KITTI + nuScenes` \~7.4 GB trước), luôn giữ trống tối thiểu 15–20 GB.

| Mức ưu tiên | Phạm vi cụ thể |
| :---- | :---- |
| **Bắt buộc (`P0`)** | • **2 dataset chuẩn hóa hai chiều hoàn chỉnh:** `KITTI` \+ `nuScenes` (trong phạm vi trường đã công bố).<br>• **Canonical Schema (`Parquet` 5 bảng \+ sensor blobs/refs)** & **Conventions** (tọa độ, timestamp, calibration).<br>• **Nén & Benchmark 4 trục:** `Zstd` (LiDAR), `PNG`/`JPEG`/`WebP` (Camera) \+ so sánh `Parquet`/`Feather`.<br>• **QA Engine** (5 nhóm rule) \+ **Fault Injection** \+ **Release Gate** (`exit code != 0` khi có lỗi blocking).<br>• **Trực quan hóa:** xuất `.mcap` mở trên **Foxglove Studio** *(hoặc **Lichtblick** open-source)* gồm Camera, LiDAR, TF, FoV, 3D box, timestamps, playback & QA overlay.<br>• **Đóng gói & tái lập:** CLI, Docker (mount raw `read-only`), ≥30 test cases tự động, 4 Deliverables tài liệu. |
| **Nên có (`P1`)** | • Codec mở rộng: **`LAZ`**, **`Cloudini`**, **`AVI`** (video camera), **`MCAP` chunk compression** (`none/LZ4/Zstd`), và thử nghiệm tối ưu đối chứng (**tách cột `SoA` \+ quantization/delta \+ `Zstd`**).<br>• **Adapter bổ sung:** ưu tiên **`PHENIKAA`** (forward \+ kiểm chứng `.laz`/calibration).<br>• **Real-time streaming cơ bản** (Foxglove WebSocket phát lại `.mcap`) & **1 trang Summary Report tĩnh (`reports/summary_report.html`)** gộp kết quả QA \+ biểu đồ nén.<br>• **Tích hợp liên team** (`HDMap`, `VAM`, `Neural Rendering`, `Scene Intelligence` — dữ liệu thật nếu có, hoặc mock gắn nhãn `MOCK` minh bạch) \+ `DVC` pipeline tối giản. |
| **Mở rộng (`P2`)** | • **`KEDec`** (nếu cài đặt và kiểm chứng hợp lệ; nếu không thì ghi rõ lý do & trạng thái `NOT RUN`).<br>• Mở rộng đọc/convert thêm **`Waymo`** và **`KITScenes`** *(không để chặn tiến độ `P0`)*. |

---

## 3\. Kiến trúc tổng thể & Hợp đồng dữ liệu (Data Contract)

### 3.1. Luồng xử lý End-to-End

```mermaid
flowchart TD
  R["Raw Datasets (P0: KITTI, nuScenes | P1/P2: PHENIKAA, Waymo, KITScenes)"] --> I["Ingestion & Normalization Adapters"]
  I --> C["Canonical Store: 5 bang Parquet + Immutable Blobs / Refs"]
  C --> Q1["QA Pre-Compression (Schema, Time, Calib, Sensor, Annotation)"]
  C --> E["Compression & Multi-Approach Benchmark (4 truc)"]
  E --> B["Compressed Blobs + Params + SHA-256"]
  B --> Q2["QA Post-Decode & Fidelity Check"]
  C --> X["Reverse Exporter (Canonical -> Source Format)"]
  X --> RT["Independent Round-Trip Comparator"]
  C --> M["MCAP Exporter (Sensors, TF, FoV, 3D Boxes, QA Overlay)"]
  B --> M
  M --> F["Foxglove Studio / Lichtblick (Playback + Real-time Stream)"]
  Q1 --> REP["Reports: QA JSON/CSV + Benchmark CSV + summary_report.html"]
  Q2 --> REP
  E --> REP
  RT --> REP
```

&nbsp;

### 3.2. Khung Data Contract (5 bảng `Parquet` cốt lõi)

| Bảng Parquet | Các trường cốt lõi | Yêu cầu bắt buộc |
| :---- | :---- | :---- |
| **`frames`** | `dataset_name`, `source_version`, `scene_id`, `frame_id`, `timestamp_ns`, `time_reference`, `ego_pose` | ID duy nhất theo namespace; `timestamp_ns` kiểu `int64`; không tự gán UTC giả cho đồng hồ tương đối |
| **`sensors`** | `sensor_id`, `sensor_type`, `parent_frame`, `intrinsic_k`, `distortion_coeffs`, `image_state`, `extrinsic_t`, `calibration_id` | Ghi rõ chiều transform (`T_target_from_source`), trạng thái `raw`/`rectified`, nullable theo loại sensor |
| **`blobs`** | `blob_id`, `frame_id`, `sensor_id`, `timestamp_ns`, `blob_uri`, `dtype`, `shape`, `codec`, `codec_params`, `sha256` | URI tương đối an toàn, checksum SHA-256 đầy đủ, không ghi đè dữ liệu gốc bằng bản lossy |
| **`annotations`** | `annotation_id`, `frame_id`, `coordinate_frame`, `category`, `center`, `dimensions_lwh`, `quaternion_xyzw`, `track_id`, `source_fields` | Bảo toàn class/ID nguồn và frame tham chiếu; kích thước theo chuẩn `l, w, h` (mét) |
| **`qa_reports`** | `run_id`, `rule_id`, `stage`, `severity`, `status`, `frame_id`, `sensor_id`, `observed`, `threshold`, `message`, `evidence_ref` | Phân biệt rõ `pre`/`post`, `PASS/FAIL/WARN/N/A`, truy vết thẳng tới frame lỗi |

**Quy ước kỹ thuật thống nhất (`Conventions`):**

- **Hệ tọa độ ego:** right-handed REP-103 (`+X` trước, `+Y` trái, `+Z` lên, đơn vị mét); Camera optical frame giữ quy ước riêng và liên kết qua transform; kiểm tra `RᵀR ≈ I`, `det(R) ≈ +1`, quaternion `xyzw` chuẩn hóa (`q` và `-q` tương đương).  
- **Thời gian:** `int64` nanosecond, giữ riêng capture timestamp từng sensor và reference timestamp; không ép mọi cảm biến về chung 1 thời điểm nếu phần cứng thực tế có độ lệch.  
- **Lưu trữ:** `Parquet` là nguồn chuẩn chính; `MCAP` là định dạng xuất phục vụ playback/Foxglove; `Feather` là cache tùy chọn để benchmark truy vấn.

---

## 4\. Lộ trình 4 tuần (Đạt MVP ngay Week 2 — Tối ưu & hoàn thiện ở Week 3–5)

```mermaid
flowchart LR
  W2["Week 2 (28/12 - 03/01): MVP & Luong Demo E2E"]
  W3["Week 3 (04/01 - 10/01): Round-trip & Dau truong Nen 4 truc"]
  W4["Week 4 (11/01 - 17/01): QA Full, Viz/Report, Tich hop & Docker"]
  W5["Week 5 (18/01 - 24/01): Freeze, Fix bug, Repro & Release v1.0"]

  W2 -->|"Gate M1: Demo MVP"| W3
  W3 -->|"Gate M2: Round-trip & Benchmark"| W4
  W4 -->|"Gate M3: Feature Freeze"| W5
```

&nbsp;

---

### WEEK 2 (`28/12/2026 – 03/01/2027`): Xây dựng MVP & Luồng Demo E2E

> **Mục tiêu chung:** Kết thúc tuần này, cả 3 thành viên cùng dựng xong **1 bản MVP chạy thông suốt từ đầu đến cuối** trên tối thiểu 1–2 cảnh mẫu thật (`KITTI` và `nuScenes`), mở demo trực quan được trên **Foxglove / Lichtblick** để từ Week 3 trở đi chỉ tập trung đào sâu, tối ưu và sửa lỗi.  
> *(Lưu ý linh hoạt quanh ngày nghỉ lễ `01/01/2027` — ưu tiên chốt contract sớm trong 2 ngày đầu để có thời gian ghép luồng demo.)*

#### Hướng triển khai gợi ý

- **Nửa đầu tuần (28/12 – 30/12) — Đồng bộ dữ liệu & chốt khung MVP:**  
  - Cả nhóm kéo chung subset mẫu từ kho Drive, chốt `configs/sample_manifest.yaml` (gồm ít nhất 1 scene `KITTI` \+ 1 scene `nuScenes`).  
  - Thảo luận chung để khóa nhanh **Schema v0.1** (5 bảng Parquet), **Conventions v0.1**, **Interface chung** (`Adapter`, `Codec`, `QA`, `MCAP Exporter`) và danh sách lỗi QA/ngưỡng cơ bản.  
  - Thử cài nhanh môi trường: Python, `pyarrow`, `zstandard`, `mcap`, `Foxglove/Lichtblick`.  
- **Nửa cuối tuần (31/12 – 03/01) — Dựng luồng chạy E2E & Demo MVP:**  
  - Viết bản chạy được đầu tiên cho từng mắt xích:  
    1. Đọc & chuẩn hóa **Forward** `KITTI` \+ `nuScenes` → ghi ra 5 bảng `Parquet` \+ tham chiếu blob.  
    2. Chạy nén cơ bản (`Zstd` cho LiDAR, `PNG`/`WebP` cho Camera) và đo thử baseline dung lượng/tốc độ.  
    3. Chạy bộ **QA cơ bản** (schema, khóa ngoại, `NaN`, timestamp đơn điệu) xuất `qa_report.json`.  
    4. Export file **`.mcap`** (Camera \+ LiDAR \+ TF \+ 3D box cơ bản) và mở playback trên **Foxglove / Lichtblick**.  
    5. Ghép vào 1 lệnh CLI chạy thông suốt toàn luồng (`run_mvp`) và thử xuất ngược bước đầu cho `KITTI` (hoặc 1 scene mẫu).

#### Phiên đối chiếu & nghiệm thu cuối Week 2 (**Gate M1 — MVP Demo**)

- [ ] **Chạy được 1 lệnh E2E** từ dữ liệu thô (`KITTI` và `nuScenes` mẫu) → Canonical Parquet → nén cơ bản → báo cáo QA → xuất `.mcap`.  
- [ ] **Mở được file `.mcap` trên Foxglove / Lichtblick**, thấy Camera \+ LiDAR \+ TF/3D box khớp nhau ở mức trực quan và tua được timeline.  
- [ ] Cả 3 thành viên cùng review kết quả MVP, ghi lại toàn bộ **danh sách bug / hạn chế / giả thuyết tối ưu** để giải quyết ở Week 3\.

---

### WEEK 3 (`04/01 – 10/01/2027`): Hoàn thiện Chuyển đổi 2 chiều & Đối chiếu phương án Nén

> **Mục tiêu chung:** Khóa chặt độ chính xác của trục chuyển đổi **2 chiều (`round-trip`)** không phụ thuộc nguồn thô, tổ chức **thực nghiệm đối chứng nhiều phương pháp nén** để chọn ra khuyến nghị tốt nhất theo số liệu, và mở rộng dữ liệu đã có sẵn.

#### Hướng triển khai gợi ý

- **Hoàn thiện Bidirectional Conversion & Kiểm chứng độc lập:**  
  - Hoàn thiện exporter chiều ngược (`Canonical → KITTI` và `Canonical → nuScenes`) hoạt động **độc lập với thư mục raw** (theo đúng profile công bố).  
  - Xây **Independent Round-trip Comparator** kiểm tra từng trường (count, ID, `timestamp_ns`, `ego_pose`, calibration, 3D bbox, projection 3D→2D) và tự kiểm chứng comparator bằng cách cố tình sửa lệch dữ liệu (mutation check).  
  - Sửa triệt để các lỗi lệch trục, lệch tọa độ, sai `raw/rectified` phát hiện từ bản MVP.  
- **Đấu trường Nén & Lưu trữ (Multi-Perspective Benchmark):**  
  - Cả 3 thành viên cùng thống nhất **1 Benchmark Protocol** (`configs/benchmark.yaml`: cùng tập frame mẫu, warm-up, ≥3 lần lặp, ghi cấu hình máy).  
  - Tự do đề xuất & chạy song song các phương án nén để đối chiếu công bằng trên **4 trục** *(Dung lượng – Tốc độ encode/decode – Độ trễ random access – Độ chính xác RMSE/MaxError/PSNR/SSIM)*:  
    - **LiDAR:** Raw vs `Zstd` vs `LAZ` vs `Cloudini` vs phương án tối ưu tiền xử lý (**tách cột `SoA` \+ quantization/delta \+ `Zstd`**); đánh dấu `NOT RUN` kèm lý do nếu `KEDec` không khả dụng.  
    - **Camera:** `PNG` (lossless) vs `JPEG` vs `WebP` vs **`AVI`/video** *(chú trọng đo random-access latency)*.  
    - **Container/Bảng:** `Parquet` vs `Feather` và `MCAP` chunk compression (`none` / `LZ4` / `Zstd`).  
- **Mở rộng có điều kiện (`P1`):**  
  - Viết adapter forward (và kiểm chứng `.laz` \+ calibration) cho **`PHENIKAA`** từ kho dữ liệu đã tải sẵn.

#### Phiên đối chiếu & nghiệm thu cuối Week 3 (**Gate M2 — Round-trip & Benchmark Review**)

- [ ] `KITTI` và `nuScenes` **PASS round-trip** trên toàn bộ trường trong phạm vi P0 (có bảng `reports/roundtrip.csv` ghi rõ `expected`, `actual`, `error`, `tolerance`).  
- [ ] Cả 3 thành viên **đối chiếu kết quả các phương án nén trên cùng 1 máy chuẩn**, thảo luận trade-off và chốt khuyến nghị theo từng use-case (*Archive* vs *Perception Training* vs *Neural Rendering*).  
- [ ] Có bảng `reports/benchmark_full.csv` sạch sẽ, minh bạch (tách biệt lossless vs lossy, không gộp hay giấu kết quả thất bại).

---

### WEEK 4 (`11/01 – 17/01/2027`): Hoàn thiện QA Engine, Visualization/Streaming, Tích hợp & Đóng gói

> **Mục tiêu chung:** Biến MVP thành **sản phẩm PoC đầy đủ tính năng** theo đúng 4 mảng ngoài trục chính (Automated QA \+ Fault Injection, Foxglove \+ Streaming \+ Summary Report, Tích hợp liên team, Docker/CLI/Orchestration) và **đóng băng tính năng (Feature Freeze)** cuối tuần.

#### Hướng triển khai gợi ý

- **Automated QA Engine đầy đủ & Fault Injection:**  
  - Hoàn thiện cả **5 nhóm rule** (chạy cả `pre-compression` và `post-decode`):  
    1. *Schema & Integrity:* khóa chính/ngoại, kiểu dữ liệu, URI path-traversal safety, SHA-256.  
    2. *Time & Sync:* đơn điệu theo từng stream, duplicate/out-of-order, ngưỡng `sync_drift` không báo lỗi giả giữa các sensor khác tần số.  
    3. *Calibration & Geometry:* `RᵀR ≈ I`, `det(R) ≈ +1`, quaternion chuẩn hóa, nhất quán `raw`/`rectified` và TF.  
    4. *Sensor Validity:* `NaN`/`Inf`, empty point cloud, ảnh hỏng, thiếu frame kỳ vọng.  
    5. *Annotation:* kích thước âm, orphan annotation, heuristic cảnh báo (`WARN`) cho box bất thường.  
  - Xây bộ **Fault Injection có nhãn** (chạy trên bản copy dữ liệu) đo `TP / FP / FN`, đảm bảo lỗi `blocking` chặn release (`exit code != 0`) và dữ liệu sạch không dính false-positive blocking.  
- **Visualization hoàn chỉnh & Summary Report:**  
  - Hoàn thiện `MCAP` \+ **Foxglove/Lichtblick Layout JSON**: đầy đủ Camera, LiDAR, **TF tree**, **sensor FoV frustum**, 3D bounding box, timestamps, playback/seek mượt và **QA diagnostic overlay**.  
  - Bổ sung **Foxglove WebSocket streamer** phát lại `.mcap` giả lập real-time (`P1`).  
  - Tạo **1 trang `reports/summary_report.html`** tự động tổng hợp bảng Pass/Fail, danh sách lỗi kèm timestamp và biểu đồ so sánh nén từ CSV/JSON để phục vụ demo.  
- **Tích hợp liên team & Đóng gói vận hành:**  
  - Tích hợp sample outputs của 4 team (**HDMap, VAM, Neural Rendering, Scene Intelligence**) vào cùng hệ tọa độ/timestamp trên Foxglove *(nếu chưa có output thật hoặc làm độc lập thì dựng mock theo contract và gắn nhãn `MOCK` rõ ràng)*.  
  - Hoàn thiện **CLI chuẩn**, **Dockerfile** (mount `/data` chế độ `read-only`, pin dependencies) và khung chạy tự động tái lập (**`DVC`** tối giản hoặc pipeline runner).

#### Phiên đối chiếu & nghiệm thu cuối Week 4 (**Gate M3 — Feature Freeze**)

- [ ] **Đóng băng Schema `v1.0` & toàn bộ tính năng** — từ đầu Week 5 chỉ sửa bug, tối ưu và hoàn thiện tài liệu.  
- [ ] QA Engine bắt 100% lỗi blocking cài cắm trong Fault Injection; sạch không báo lỗi giả.  
- [ ] Chạy được Docker build & run đầu cuối; mở được Foxglove layout hoàn chỉnh (kèm FoV, QA overlay, integration layer) và `reports/summary_report.html`.

---

### WEEK 5 (`18/01 – 24/01/2027`): Tối ưu, Sửa lỗi, Audit Tái lập & Bàn giao `v1.0`

> **Mục tiêu chung:** Rà soát chéo toàn bộ code/số liệu, chứng minh **khả năng tái lập 100% trên môi trường sạch**, hoàn thiện 4 bộ tài liệu bàn giao và đảm bảo **cả 3 thành viên đều sẵn sàng trả lời mọi câu hỏi chuyên sâu của mentor**.

#### Hướng triển khai gợi ý

- **Đầu tuần (18/01 – 20/01) — Audit chéo, tối ưu & Full Test Regression:**  
  - **Code review chéo toàn diện:** người này kiểm tra phần người kia vừa làm (bảo mật path/secret, xử lý lỗi không nuốt exception, không hardcode đường dẫn cá nhân, không bias số liệu benchmark).  
  - Tối ưu bộ nhớ RAM/disk khi chạy batch để không vượt trần ổ Ubuntu 100 GB.  
  - Chạy trọn bộ **≥30 test cases bắt buộc** (`pytest --junitxml=reports/pytest_full.xml`), sửa sạch mọi lỗi blocking và regression.  
- **Giữa tuần (21/01 – 22/01) — Reproducibility Run & Hoàn thiện 4 Deliverables:**  
  - **Chạy kiểm chứng môi trường sạch:** 1 thành viên clone mới repo theo đúng `README.md`, build Docker từ đầu và chạy 2 lần độc lập trên tập `KITTI + nuScenes` để chứng minh output/checksum/report tái lập được mà không cần chỉnh tay.  
  - Hoàn thiện và liên kết chặt chẽ **4 Deliverables chính thức**:  
    1. `docs/common_format_spec.md` (`v1.0`)  
    2. `docs/conventions.md` (`v1.0` — coordinate-frame, timestamp, calibration)  
    3. Runnable PoC (CLI \+ Docker \+ `README.md` Quick Start \+ Evidence CSV/JSON \+ Foxglove Demo \+ `summary_report.html`)  
    4. `docs/data_quality_checklist.md` \+ `reports/integration_report.md` \+ `docs/release_guidelines.md` (hạn chế, khuyến nghị và hướng dẫn phát hành dataset).  
- **Cuối tuần (23/01 – 24/01) — Diễn tập Q\&A 3 người & Release `v1.0`:**  
  - Chạy thử trọn kịch bản demo cuối kỳ: *dữ liệu thô → chạy pipeline 1 lệnh → chèn lỗi & QA chặn release → soi lỗi trên Foxglove/Lichtblick → xem `summary_report.html` & bảng khuyến nghị nén → xem bản tích hợp liên team*.  
  - **Hỏi đáp chéo nội bộ (Mock Q\&A):** giả lập câu hỏi của mentor cho cả 3 người về mọi mảng (*tại sao chọn Parquet \+ MCAP, xử lý lệch timestamp thế nào, tại sao chọn codec X cho use-case Y, round-trip chứng minh ra sao, hạn chế hiện tại là gì*).  
  - Cả 3 ký duyệt (`sign-off`), merge `develop → main` và gắn tag **`v1.0`** *(chỉ gắn `v1.0` khi toàn bộ `P0` đạt; nếu còn blocker thì công bố bản `RC` kèm hạn chế minh bạch)*.

#### Nghiệm thu cuối dự án (**Gate M4 — Final Release**)

- [ ] Toàn bộ mục `P0` **PASS**, ≥30 test cases thực chạy & PASS, lỗi blocking \= 0\.  
- [ ] 2 lần chạy sạch bằng Docker cho kết quả logic & checksum tái lập nhất quán.  
- [ ] Đủ 4 Deliverables sạch sẽ, mọi con số trong báo cáo truy vết trực tiếp về file CSV/JSON/log.  
- [ ] Cả 3 thành viên đều trình bày và trả lời mượt về kiến trúc chung lẫn chi tiết kỹ thuật.

---

## 5\. Nhịp làm việc hàng tuần (Team Cadence)

Để giữ đúng tinh thần **cùng bàn – cùng làm – không tách rời**, nhóm duy trì nhịp gọn nhẹ sau:

- **Đầu mỗi tuần (30 phút — Sprint Planning):** Thống nhất danh sách task của tuần, phân chia linh hoạt theo tải thực tế của 3 người và chọn **1 Integrator của tuần** *(luân phiên: Week 2 → Hoàng, Week 3 → Tấn, Week 4 → Tùng, Week 5 → cả nhóm cùng tổng duyệt)*.  
- **Cuối mỗi ngày (10–15 phút — Sync nhanh):** Mỗi người báo ngắn 3 ý: *Hôm nay xong gì (kèm commit/evidence) – Ngày mai làm gì – Có gì đang nghẽn cần người khác đỡ không*.  
- **Cuối mỗi tuần (45–60 phút — Demo & Compare Checkpoint):** Chạy demo thật, **so sánh trực tiếp các phương án/số liệu của từng thành viên**, phản biện chéo và chốt phương án thắng cuộc cho tuần tiếp theo.

---

## 6\. Bốn lớp bằng chứng nghiệm thu & Checklist Test tối thiểu

Hệ thống được chứng minh bằng **4 lớp bằng chứng độc lập** (không chỉ bằng demo trực quan):

| Lớp kiểm chứng | Cách chứng minh | Bằng chứng bàn giao |
| :---- | :---- | :---- |
| **1\. Đúng cấu trúc** | Kiểm tra schema 5 bảng, khóa chính/ngoại, nullable, SHA-256, chống path traversal | `pytest` log, `qa_final.json` |
| **2\. Đúng chuyển đổi** | Round-trip `Raw → Canonical → Reconstructed` bằng comparator độc lập \+ golden geometry fixtures | `reports/roundtrip_final.csv`, `coverage.csv` |
| **3\. Đúng chất lượng** | Fault Injection có nhãn (lỗi blocking \+ warning) \+ kiểm định trước/sau nén | `reports/fault_final.csv` (`TP/FP/FN`) |
| **4\. Đúng vận hành** | Clean Docker run với `/data:ro`, chạy lại 2 lần độc lập \+ kiểm tra trực quan Foxglove/Lichtblick | `repro_run_1.json`, `repro_run_2.json`, screenshots/demo |

**Bộ test bắt buộc tối thiểu (≥30 test cases có ý nghĩa, không tính skip):**

- *Schema & Geometry (≥10 cases):* unique ID, foreign key, `int64` timestamp lớn, relative clock, transform direction & inverse, `raw`/`rectified`, bbox `l/w/h` & anchor, missing optional fields, bảo toàn source metadata.  
- *Codecs & Round-trip (≥10 cases):* `Zstd` exact bytes, `PNG` exact pixels, dtype/shape, corrupted bytes, checksum mismatch, unavailable codec error, quantization bound / lossless LiDAR attributes, round-trip `KITTI` & `nuScenes`, comparator mutation test.  
- *QA, Security & Visualization (≥10 cases):* duplicate/out-of-order timestamp theo stream, missing frame, `NaN`/`Inf`, empty LiDAR, sai `det(R)`, quaternion lỗi, bbox âm, orphan annotation, MCAP topic/time/TF consistency, path traversal & CLI non-zero exit code.

---

## 7\. Cấu trúc Evidence & Bàn giao cuối kỳ

```
reports/
├── run_manifest.json          # run_id, git commit, schema/config version, input hashes
├── coverage.csv               # mapping từng trường forward/reverse, tolerance, lý do
├── roundtrip_final.csv        # expected, actual, abs_error, tolerance, status
├── benchmark_final.csv        # dataset/codec/profile, size, encode/decode/seek ms, RAM, fidelity, repeats
├── qa_final.json              # stage (pre/post), rule_id, severity, observed/threshold, evidence
├── fault_final.csv            # fault case, expected rule, detected status (TP/FP/FN)
├── pytest_full.xml            # kết quả chạy thực tế ≥30 test cases
├── repro_run_1.json           # kết quả chạy Docker sạch lần 1
├── repro_run_2.json           # kết quả chạy Docker sạch lần 2
├── figures/                   # biểu đồ sinh tự động từ CSV
├── summary_report.html        # trang báo cáo tổng hợp trực quan cho buổi demo
├── benchmark_report.md        # phân tích trade-off & khuyến nghị codec theo use-case
├── integration_report.md      # báo cáo tích hợp liên team (ghi rõ REAL / MOCK)
└── release_checklist.md       # bảng nghiệm thu cuối có sign-off 3 thành viên
```

### Checklist Definition of Done (Release `v1.0`)

- [ ] **Week 2 MVP** chạy được luồng E2E demo trên Foxglove/Lichtblick.  
- [ ] **Spec `v1.0` & Conventions `v1.0`** được cả 3 thành viên đồng thuận và kiểm chứng bằng test.  
- [ ] **`KITTI` \+ `nuScenes`** đạt round-trip PASS trong phạm vi công bố; bộ dữ liệu mở rộng (`PHENIKAA`...) ghi rõ mức coverage.  
- [ ] **Benchmark 4 trục** hoàn chỉnh, minh bạch (`lossless` tách riêng `lossy`, mục chưa chạy ghi `NOT RUN`), có khuyến nghị theo từng bài toán.  
- [ ] **QA Engine \+ Fault Injection** bắt 100% lỗi blocking, không báo lỗi giả blocking trên tập sạch.  
- [ ] **Foxglove / Lichtblick \+ `summary_report.html`** hiển thị đầy đủ Camera, LiDAR, TF, FoV, 3D box, timestamps, playback và lỗi QA.  
- [ ] **≥30 test cases** chạy thật & PASS; **Docker clean run** tái lập thành công bởi thành viên khác.  
- [ ] Đủ **4 Deliverables**, không có raw data/secret trong Git, cả 3 thành viên đều sẵn sàng trả lời Q\&A toàn dự án.
