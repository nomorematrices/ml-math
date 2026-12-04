# Đóng góp nội dung

## Quy ước bài học

Mỗi thư mục bài học phải có:

- `notes.md`: mục tiêu, trọng tâm, tự kiểm tra và checklist.
- `practice.ipynb`: mục tiêu, code tái lập với seed 42, bài tập/TODO, assertion và tổng kết.

Mọi công thức cần nhất quán với `docs/notation.md`. Code phải ghi rõ shape ở nơi dễ nhầm và tránh nghịch đảo tường minh khi có thể dùng linear solve.

Notebook chỉ commit source cell, không lưu execution count hoặc output. Các ví dụ và bài tập phải chạy trong kernel sạch; TODO chưa làm phải được checker bỏ qua có chủ đích.

## Kiểm tra trước khi commit

```bash
make check
```

`make check` chạy unit test, lint, kiểm tra cấu trúc notebook và thực thi toàn bộ notebook trong kernel riêng. Cài bộ công cụ phát triển bằng `make dev-install` trước khi chạy.

Notebook không commit dữ liệu lớn, secret hoặc checkpoint. Dependency cần cho người học nằm trong `requirements.txt` và `environment.yml`; công cụ phát triển nằm trong `requirements-dev.txt`.

