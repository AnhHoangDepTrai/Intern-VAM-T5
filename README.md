# av-data-foundation (Team 5 – Data Engineering & Quality)

Khung dự án chuẩn **Parquet + Compressed Blob → Hybrid MCAP** cho dữ liệu xe tự hành (nuScenes, KITTI, bdd100k, PHENIKAA, py123d).

## Phân quyền module & Git branch

| Thành viên | Branch | Module sở hữu |
| :--- | :--- | :--- |
| **TV1 – Schema & Adapters** | `feat/tv1-*` | `src/schema.py`, `src/adapters/` |
| **TV2 – Codecs & Benchmark** | `feat/tv2-*` | `src/codecs/`, `src/benchmark.py`, `tests/` |
| **TV3 – QA, Pipeline & Viz** | `feat/tv3-*` | `src/qa/`, `src/export_mcap.py`, `dvc.yaml`, `reports/` |

Xem toàn bộ quy tắc code, bảo mật và checklist 30 test case trong [`SKILL.md`](./SKILL.md).

## Cài đặt nhanh (Ubuntu)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
pytest -v
```

## Cài đặt nhanh (Windows - PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
pytest -v
```

## Chạy pipeline tái lập (khi hoàn thiện code)

```bash
dvc repro
```
