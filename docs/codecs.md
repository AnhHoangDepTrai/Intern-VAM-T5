# Nén, giải nén và benchmark (Luồng B)

Phần này nén payload của từng blob, ghi bản nén vào kho và đo các cách nén trên dữ liệu thật. Dữ liệu gốc trong `data_raw/` không bị sửa.

## Các codec

| Tên | Dùng cho | Mất dữ liệu | Tham số mặc định |
| :--- | :--- | :--- | :--- |
| `raw` | LiDAR, làm mốc so sánh | Không | |
| `zstd` | LiDAR | Không | `level: 3` |
| `kedec` | LiDAR | Có, dưới 2 cm tới khoảng 175 m | mặc định của py123d |
| `png` | Ảnh | Không | `compression: 3` |
| `webp_lossless` | Ảnh | Không | |
| `webp_lossy`, `jpeg` | Ảnh | Có | `quality: 90` |

KEDec là thư viện tùy chọn. Cài bằng hai lệnh, vì cài đủ `py123d` kéo theo khoảng 180 gói:

```bash
pip install msgpack
pip install --no-deps py123d==0.8.0
```

## Cách dùng

```python
from pathlib import Path

import pyarrow.parquet as pq

from src.codecs.derived import save_derived
from src.codecs.registry import get_codec

store, blobs_root = Path("data_unified/tables/kitti"), Path("data_unified/blobs")
raw_root = Path("data_raw")

# 1. Lấy một blob gốc và đọc file của nó.
rows = pq.read_table(store / "blobs.parquet").to_pylist()
row = next(r for r in rows if r["encoding"] == "kitti_f32x4" and not r["derived_from_blob_id"])
payload = (raw_root / row["storage_ref"]["relative_path"]).read_bytes()

# 2. Nén. meta là dòng blobs gốc, thêm tên dataset.
codec = get_codec("zstd")
encoded, record = codec.encode(payload, {**row, "dataset": "kitti"}, {"level": 3})

# 3. Ghi file nén và thêm dòng vào blobs.parquet. Truyền cả danh sách trong một lần gọi.
save_derived(store, blobs_root, [(encoded, record)])

# 4. Giải nén theo dòng blobs của bản nén.
assert codec.decode(encoded, record) == payload
```

- LiDAR nhận byte của file gốc và trả byte cùng định dạng. Ảnh nhận byte của file hoặc mảng ảnh, và trả mảng ảnh BGR hoặc ảnh xám.
- Dữ liệu hỏng, sai SHA-256 hoặc sai tham số báo `ValueError`. Chưa cài KEDec báo `CodecUnavailableError`, là một loại `RuntimeError`.

## Dòng `blobs` của bản nén

| Cột | Giá trị |
| :--- | :--- |
| `encoding` | LiDAR giữ `kitti_f32x4` hoặc `nuscenes_f32x5`. Ảnh ghi định dạng mới: `png`, `webp`, `jpeg` |
| `codec`, `codec_params` | Tên codec và tham số dạng JSON. Với mảng, JSON có thêm `dtype` và `shape` vì schema không có hai cột này |
| `raw_bytes`, `comp_bytes` | Số byte sau giải nén và số byte của file nén |
| `derived_from_blob_id` | `blob_id` của bản gốc. Không nén tiếp từ một bản đã nén |

Khi đọc LiDAR phải kiểm cột `codec` trước: `encoding` là `kitti_f32x4` nhưng `codec` là `zstd` thì byte trong file vẫn đang nén.

## Benchmark

```bash
python -m src.benchmark --config configs/benchmark.yaml --out reports/benchmark_mvp_baseline.csv
```

Cần nhập KITTI và nuScenes vào `data_unified/tables/` trước. Cảnh, luồng và profile nằm trong [`configs/benchmark.yaml`](../configs/benchmark.yaml). Lệnh trả mã 1 nếu có dòng `FAIL`.

Kết quả ngày 30/12/2026, 20 mẫu mỗi luồng, đo trên Windows. Phần trăm giảm so với file gốc, số âm là nặng hơn. Thời gian là trung vị mỗi mẫu:

| Dữ liệu | Profile | Giảm | Nén | Giải nén | Chất lượng |
| :--- | :--- | ---: | ---: | ---: | :--- |
| LiDAR KITTI | `zstd_l3` | 36,1% | 15,6 ms | 4,6 ms | Đúng từng byte |
| LiDAR KITTI | `kedec_default` | 89,7% | 381 ms | 18,9 ms | Lệch tối đa 1,21 cm |
| LiDAR nuScenes | `zstd_l3` | 41,8% | 3,8 ms | 1,0 ms | Đúng từng byte |
| LiDAR nuScenes | `kedec_default` | 90,2% | 101 ms | 5,7 ms | Lệch tối đa 1,30 cm |
| Ảnh màu KITTI | `webp_lossless` | 12,8% | 344 ms | 12,7 ms | Đúng từng pixel |
| Ảnh màu KITTI | `webp_q75` | 91,8% | 47 ms | 6,2 ms | 36,6 dB (độ sáng) |
| Ảnh nuScenes | `webp_lossless` | -431% | 784 ms | 22,1 ms | Đúng từng pixel |
| Ảnh nuScenes | `webp_q75` | 56,8% | 109 ms | 10,4 ms | 40,7 dB (độ sáng) |

Bảng đủ 23 dòng: [`reports/benchmark_mvp_baseline.csv`](../reports/benchmark_mvp_baseline.csv).

- Ảnh nuScenes đã là JPEG nên nén không mất dữ liệu chỉ làm nặng thêm. Nên giữ file gốc.
- JPEG và WebP có mất dữ liệu lưu màu ở nửa độ phân giải. Với ảnh màu KITTI, `psnr_db` chỉ khoảng 28 dB, còn `psnr_gray_db` đo riêng độ sáng.
- `peak_ram_mb` chỉ đo được trên Linux, nơi khác ghi `NOT RUN`.

## Hạn chế

- Benchmark mới đọc file đã giải nén, chưa đọc ZIP/TGZ. Sẽ chuyển sang `PayloadReader` khi `src/io` có trong `develop`.
- Kho đã có bản nén thì adapter từ chối nhập lại dataset đó.
- KEDec mặc định có thể lệch quá 2 cm với điểm xa hơn 175 m, ví dụ KITScenes.
- Tắt máy giữa lúc ghi có thể để lại thư mục `.ingest.lock` trong kho. Kiểm tra không còn tiến trình nào đang ghi rồi xóa nó.
