"""[TV2] Chạy benchmark codec tổng hợp và xuất CSV vào reports/."""

import csv
from pathlib import Path


def write_benchmark_csv(rows: list[dict], out_path: Path) -> None:
    if not rows:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    print("TV2 chạy benchmark tại đây sau khi có dữ liệu mẫu.")
