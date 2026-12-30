## Mục tiêu & phạm vi PR

- Mô tả ngắn gọn PR này giải quyết việc gì:

## Loại thay đổi

- [ ] `feat` (tính năng mới)
- [ ] `fix` (sửa lỗi)
- [ ] `docs` (tài liệu / spec / README)
- [ ] `chore` (cấu hình repo / CI / DVC)
- [ ] `exp` (thử nghiệm / benchmark đối chiếu)

## Checklist bắt buộc trước khi merge

- [ ] Nhánh tách từ `develop` và đặt đúng quy ước `<type>/<tên>-<task>` (PR về `develop`).
- [ ] Đã chạy `pytest -v` tại local và tất cả test liên quan đều **PASS**.
- [ ] Đã chạy `ruff check src tests` không có lỗi.
- [ ] Không commit dữ liệu thô, file `.parquet`/`.mcap`/`.laz`/`.zst`/`.bin`, thông tin cá nhân (PII) hay secret (`.env`, API key/token).
- [ ] Không dùng `pickle`, `eval()`, `exec()`, `yaml.load()`, hay `subprocess(..., shell=True)`.
- [ ] Nếu có thay đổi **schema 6 bảng / contract** (`src/schema.py`), đã ghi rõ ảnh hưởng và được cả nhóm duyệt.

## Bằng chứng / Kết quả kiểm tra

- Lệnh đã chạy & kết quả (số test passed, bảng số liệu CSV/log hoặc screenshot nếu có):
- Lưu ý / hạn chế còn lại cho reviewer (nếu có):
