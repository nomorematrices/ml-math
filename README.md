# ML Math — Lộ trình Toán học

Lộ trình tự học gồm **4 chương, 26 bài**. Mỗi bài có:

- `notes.md`: lý thuyết, công thức, trực giác, ví dụ và câu hỏi tự kiểm tra.
- `practice.ipynb`: ví dụ hướng dẫn, bài tập NumPy, tự kiểm tra và tổng kết.

## Cấu trúc

```text
ml-math/
├── chapters/
│   ├── 01-linear-algebra/       # Bài 01–12
│   ├── 02-matrix-calculus/      # Bài 13–17
│   ├── 03-probability/          # Bài 18–23
│   └── 04-applied-ml/           # Bài 24–26
├── docs/                        # Ký hiệu, công thức, hướng dẫn học
├── scripts/                     # Kiểm tra cấu trúc notebook
├── src/ml_math/                 # Hàm dùng chung cho notebook
├── tests/                       # Kiểm thử tiện ích
├── environment.yml             # Môi trường Conda
├── requirements.txt            # Môi trường pip
├── requirements-dev.txt        # Công cụ phát triển và chạy notebook
└── Makefile                     # Lệnh cài đặt/kiểm tra
```

Mỗi chương có một `README.md` làm mục lục: [đại số tuyến tính](chapters/01-linear-algebra/README.md), [giải tích ma trận](chapters/02-matrix-calculus/README.md), [xác suất](chapters/03-probability/README.md) và [thực hành ML](chapters/04-applied-ml/README.md). Các bài nằm trong thư mục `lesson-XX-...`; phụ lục được liên kết riêng trong mục lục chương.

## Bắt đầu nhanh

Yêu cầu Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
jupyter lab
```

Để chạy toàn bộ kiểm tra dành cho người đóng góp, cài thêm `python -m pip install -r requirements-dev.txt`.

Hoặc với Conda:

```bash
conda env create -f environment.yml
conda activate ml-math
python -m pip install -e .
jupyter lab
```

Chạy kiểm tra:

```bash
make test
make lint
make notebooks
make notebook-smoke
```

Hoặc chạy toàn bộ cổng kiểm tra bằng `make check`. `make notebooks` kiểm tra cấu trúc và cú pháp; `make notebook-smoke` thực thi từng notebook trong kernel tách biệt nhưng không ghi output vào file.

## Cách học đề xuất

1. Đọc mục tiêu và phần ký hiệu trong `notes.md`.
2. Tự làm ví dụ trên giấy trước khi xem lời giải.
3. Chạy `practice.ipynb` từ trên xuống dưới.
4. Hoàn thành các ô `TODO` và chạy lại checker trong notebook.
5. Trả lời đúng ít nhất 80% câu tự kiểm tra và ghi lại những câu còn sai.

Xem [hướng dẫn học](docs/study-guide.md), [quy ước ký hiệu](docs/notation.md) và [bảng công thức](docs/formula-cheatsheet.md).

## Lộ trình

| Chương | Bài | Trọng tâm |
|---|---:|---|
| Đại số tuyến tính | 01–12 | Vector, ma trận, không gian vector, phân rã, norm |
| Giải tích ma trận và tối ưu hóa | 13–17 | Gradient, Jacobian, Hessian, hồi quy tuyến tính, backpropagation |
| Xác suất và thống kê | 18–23 | Biến ngẫu nhiên, Bayes, phân phối, MLE/MAP, entropy và KL |
| Tối ưu hóa ngẫu nhiên và thực hành ML | 24–26 | SGD, bất định khi đánh giá, logistic regression end-to-end |

## Quy ước notebook

- Seed mặc định: `42` để kết quả có thể tái lập.
- Dùng `numpy.ndarray`; vector 1D có shape `(n,)`, vector cột cần ghi rõ `(n, 1)`.
- Mỗi notebook có các phần: mục tiêu, khởi tạo, ví dụ, bài tập, kiểm tra, tổng kết.
- `assert` là phản hồi tức thời, không thay thế việc giải thích bằng lời.
- Dữ liệu minh họa được tạo trực tiếp trong notebook; không cần tải tệp dữ liệu hay hình ảnh bên ngoài.

