# Bài 26 — Capstone: Logistic Regression từ dữ liệu đến đánh giá

Bài tổng hợp này nối vector hóa dữ liệu, xác suất Bernoulli, cross-entropy, gradient, tối ưu hóa và đánh giá trên dữ liệu chưa dùng để huấn luyện. Dữ liệu được sinh tổng hợp để bài tập tái lập; một điểm số tốt ở đây không chứng minh mô hình dùng được trên sản phẩm thật.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Tạo train/test split có seed và giữ đúng ghép cặp giữa feature với label.
- Chuẩn hóa feature bằng thống kê train, không rò rỉ thông tin test.
- Dẫn xuất gradient của logistic regression từ Bernoulli cross-entropy.
- Huấn luyện bằng mini-batch SGD và kiểm tra gradient bằng sai phân hữu hạn.
- Báo cáo baseline, accuracy, log loss và khoảng bất định trên test.

## 1. Mô hình và likelihood

Với $x_i\in\mathbb R^d$, logistic regression tạo logit $z_i=x_i^Tw+b$ và xác suất lớp dương $p_i=\sigma(z_i)$, trong đó $\sigma(z)=1/(1+e^{-z})$. Với $y_i\in\{0,1\}$, negative log-likelihood trung bình là

$$L(w,b)=-\frac1N\sum_i[y_i\log p_i+(1-y_i)\log(1-p_i)].$$

Gradient là $\nabla_wL=X^T(p-y)/N$ và $\partial L/\partial b=\operatorname{mean}(p-y)$. Tính loss ổn định trực tiếp từ logits bằng $\operatorname{mean}(\log(1+e^z)-yz)$; trong NumPy dùng `logaddexp` thay vì lấy log của sigmoid đã làm tròn về 0 hoặc 1.

## 2. Chia dữ liệu và chuẩn hóa

Chia chỉ số thành train và test trước khi ước lượng mean/std. Tính các thống kê chuẩn hóa chỉ trên train, rồi áp dụng đúng mean/std đó lên test. Tính chúng trên toàn bộ dữ liệu làm lộ thông tin test vào quá trình huấn luyện, dù không dùng nhãn test.

Với bài toán thật, cần chọn hyperparameter bằng validation hoặc cross-validation; không lặp lại quyết định sau khi xem test score. Split ngẫu nhiên chỉ phù hợp khi giả định mẫu độc lập và cùng phân phối hợp lý. Dữ liệu theo thời gian, người dùng hoặc nhóm thường cần cách chia khác.

## 3. Huấn luyện và gradient check

Mỗi mini-batch tính xác suất từ logits, lấy gradient trung bình rồi cập nhật $w,b$. Ghi loss theo epoch để phát hiện learning rate xấu. Trên một batch nhỏ, so gradient giải tích với sai phân hữu hạn; dùng cùng objective và kiểm tra shape trước khi so sánh.

Đặt ngưỡng phân lớp 0.5 chỉ là mặc định. Ngưỡng phù hợp phụ thuộc chi phí false positive/false negative và phải chọn trên validation, không chọn trên test.

## 4. Đánh giá

So sánh với majority-class baseline. Accuracy hữu ích nhưng bỏ qua độ tự tin; log loss đánh giá xác suất dự báo và phạt dự báo sai nhưng quá chắc. Báo cáo metric trên test một lần sau khi quy trình đã chốt. Bootstrap theo cặp các dự đoán test có thể mô tả bất định lấy mẫu của accuracy hoặc chênh lệch metric.

Một workflow gọn chưa bao gồm kiểm tra calibration, fairness, drift, giám sát sau triển khai hay quy định dữ liệu. Những kiểm tra đó phụ thuộc bối cảnh và không được suy ra từ một notebook tổng hợp.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Chuẩn hóa trước khi tách train/test | Fit mean/std trên train rồi transform các phần còn lại. |
| Tính BCE bằng `log(sigmoid(z))` trực tiếp | Dùng biểu thức `logaddexp` theo logits. |
| Dùng test để chọn ngưỡng hoặc learning rate | Dành validation cho mọi lựa chọn. |
| Chỉ báo cáo accuracy | Thêm log loss và baseline phù hợp. |
| Tuyên bố mô hình thực tế từ dữ liệu tổng hợp | Nêu giới hạn và kiểm định trên dữ liệu đại diện trước triển khai. |

## Tự kiểm tra

1. Vì sao gradient trọng số có dạng $X^T(p-y)/N$?
2. Vì sao chuẩn hóa bằng mean/std của toàn bộ dữ liệu gây leakage?
3. Log loss bổ sung thông tin gì so với accuracy?
4. Vì sao cần baseline?
5. Có thể kết luận mô hình dùng được ngoài thực tế chỉ từ capstone này không?

<details>
<summary>Đáp án ngắn</summary>

1. Chain rule qua logits và sigmoid/Bernoulli NLL cho residual $p-y$, rồi cộng đóng góp feature.
2. Thống kê test đã ảnh hưởng biến đổi đầu vào trong train.
3. Nó đánh giá xác suất dự báo và mức độ tự tin của dự báo sai.
4. Để biết mô hình có cải thiện so với chiến lược đơn giản hay không.
5. Không; cần dữ liệu đại diện và các kiểm tra triển khai theo bối cảnh.

</details>

## Checklist

- [ ] Tôi tách dữ liệu trước khi fit preprocessing.
- [ ] Tôi kiểm tra gradient và shape trên batch nhỏ.
- [ ] Tôi theo dõi loss và dùng validation cho lựa chọn.
- [ ] Tôi so sánh với baseline và báo cáo nhiều metric.
- [ ] Tôi nêu giới hạn trước khi diễn giải khả năng áp dụng.
