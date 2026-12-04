# Bài 25 — Bootstrap và bất định khi đánh giá

Một metric trên một tập mẫu là ước lượng, không phải chân lý chính xác về hiệu năng tổng thể. Bài này dùng sai số chuẩn và bootstrap để mô tả độ bất định do lấy mẫu, đồng thời chỉ ra những gì khoảng tin cậy không thể khắc phục.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Phân biệt độ lệch chuẩn của quan sát với sai số chuẩn của một ước lượng.
- Tạo khoảng bootstrap percentile cho trung bình hoặc metric.
- So sánh hai mô hình bằng bootstrap ghép cặp trên cùng ví dụ.
- Diễn giải đúng một khoảng tin cậy và nhận biết giới hạn của bootstrap.
- Tránh dùng tập test để chọn mô hình hoặc điều chỉnh quy trình.

## 1. Độ phân tán và độ bất định của trung bình

Với mẫu $x_1,\ldots,x_n$, độ lệch chuẩn mẫu $s$ mô tả độ phân tán giữa các quan sát. Sai số chuẩn của trung bình là

$$SE(\bar x)=\frac{s}{\sqrt n}.$$

Sai số chuẩn giảm khi cỡ mẫu tăng, nếu các quan sát độc lập và cùng phân phối. Khoảng xấp xỉ $\bar x\pm1.96SE$ có diễn giải gần mức 95% khi điều kiện xấp xỉ chuẩn hợp lý; với mẫu nhỏ hoặc phân phối lệch mạnh, không nên xem đây là bảo đảm chính xác.

## 2. Bootstrap percentile

Bootstrap lấy mẫu lại có hoàn lại từ dữ liệu quan sát. Mỗi lần lấy lại $n$ quan sát, tính statistic quan tâm, rồi dùng các phân vị của những statistic đó làm khoảng percentile:

$$[q_{0.025}(\hat\theta^*),q_{0.975}(\hat\theta^*)].$$

Đây là cách xấp xỉ độ biến thiên do lấy mẫu từ quần thể gần với dữ liệu quan sát. Seed cố định giúp tái lập mô phỏng, nhưng tăng số lần bootstrap không loại bỏ sai lệch do dữ liệu không đại diện.

## 3. So sánh mô hình theo cặp

Nếu hai mô hình được đánh giá trên cùng ví dụ, giữ cặp kết quả khi bootstrap. Với metric per-example $a_i$ và $b_i$, tạo $d_i=b_i-a_i$ rồi lấy lại các chỉ số $i$ để tính trung bình $\bar d^*$. Khoảng của $\bar d^*$ phản ánh bất định của chênh lệch trên tập đánh giá. Bootstrap riêng hai mô hình sẽ làm mất tương quan theo từng ví dụ và thường trả lời câu hỏi khác.

Nếu khoảng chênh lệch bao gồm 0, dữ liệu chưa cho thấy chênh lệch rõ theo thủ tục này; điều đó không chứng minh hai mô hình bằng nhau. Độ rộng khoảng và chất lượng thiết kế đánh giá vẫn quan trọng.

## 4. Giới hạn thực tế

Bootstrap không sửa selection bias, data leakage, nhãn sai hoặc distribution shift. Đơn vị resampling phải khớp với cách dữ liệu được thu: nếu nhiều hàng thuộc cùng một người, có thể cần resample theo người thay vì theo hàng. Không lặp lại việc chọn mô hình trên test set; dùng validation để phát triển và giữ test cho đánh giá cuối.

Khoảng tin cậy mô tả độ bất định của một thủ tục dưới các giả định lấy mẫu. Nó không nói rằng tham số cố định có 95% xác suất nằm trong khoảng đã tính, và không thay thế kiến thức miền hay kiểm tra dữ liệu.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Dùng độ lệch chuẩn thay cho sai số chuẩn của trung bình | Chia $s$ cho $\sqrt n$ khi mục tiêu là độ bất định của mean. |
| Bootstrap nhầm trên hai nhóm độc lập | Resample cùng indices khi so metric trên cùng ví dụ. |
| Coi khoảng percentile là bảo đảm phổ quát | Nêu rõ thiết kế mẫu và giả định. |
| Diễn giải khoảng chứa 0 là hai mô hình bằng nhau | Nói rằng bằng chứng chưa phân biệt rõ trong độ phân giải hiện có. |
| Resample từng hàng của dữ liệu nhóm | Chọn đơn vị resampling theo đơn vị lấy mẫu độc lập. |

## Tự kiểm tra

1. $s$ và $SE(\bar x)$ trả lời hai câu hỏi nào?
2. Bootstrap percentile lấy các đầu mút từ đâu?
3. Vì sao nên giữ nguyên cặp khi so hai mô hình trên cùng tập test?
4. Khoảng bootstrap rộng hoặc chứa 0 có chứng minh hai mô hình tương đương không?
5. Bootstrap không sửa được những vấn đề dữ liệu nào?

<details>
<summary>Đáp án ngắn</summary>

1. $s$ mô tả độ phân tán quan sát; $SE$ mô tả độ biến thiên lấy mẫu của estimator.
2. Từ các phân vị của statistic tính trên mẫu bootstrap.
3. Vì hiệu năng trên cùng ví dụ có tương quan; resample cặp giữ tương quan đó.
4. Không; cần đánh giá độ rộng, công suất và thiết kế, không kết luận tương đương chỉ từ việc chứa 0.
5. Selection bias, leakage, nhãn sai, dữ liệu không đại diện và distribution shift.

</details>

## Checklist

- [ ] Tôi phân biệt được độ lệch chuẩn và sai số chuẩn.
- [ ] Tôi tạo khoảng bootstrap với seed rõ ràng.
- [ ] Tôi resample theo cặp khi so hai mô hình trên cùng mẫu.
- [ ] Tôi ghi rõ giới hạn của khoảng và nguồn dữ liệu.
