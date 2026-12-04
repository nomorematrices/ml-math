# Bài 21 — Định lý Bayes và Suy luận Bayes

Bayes cập nhật xác suất giả thuyết khi có dữ liệu mới. Prior diễn tả niềm tin
trước dữ liệu; likelihood mô tả khả năng quan sát dữ liệu theo giả thuyết;
posterior là kết quả cập nhật.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Tính posterior từ prior, likelihood và evidence.
- Dùng luật xác suất toàn phần để tính evidence.
- Giải thích base-rate effect.
- Cập nhật Beta-Bernoulli đơn giản.
- Phân biệt posterior distribution, posterior mean và MAP estimate.

## 1. Định lý Bayes

Với $p(B)>0$,

$$p(A\mid B)=\frac{p(B\mid A)p(A)}{p(B)}.$$

Nếu $A_i$ tạo thành phân hoạch các giả thuyết,

$$p(B)=\sum_i p(B\mid A_i)p(A_i).$$

Với tham số $\theta$ và dữ liệu $D$:

$$p(\theta\mid D)=\frac{p(D\mid\theta)p(\theta)}{p(D)},$$

trong đó evidence $p(D)=\int p(D\mid\theta)p(\theta)d\theta$ chuẩn hóa
posterior. Khi so sánh các giá trị $\theta$, evidence không phụ thuộc $\theta$,
nhưng vẫn quan trọng khi so sánh mô hình khác nhau.

## 2. Base-rate effect

Một test có sensitivity và specificity cao vẫn có thể tạo posterior thấp nếu
sự kiện hiếm. Cần nhân likelihood với prior rồi chuẩn hóa bằng evidence; không
được đọc $p(D\mid\theta)$ như $p(\theta\mid D)$.

**Ví dụ.** Gọi $D$ là sự kiện có tình trạng cần kiểm tra và $+$ là kết quả
dương tính. Prevalence là 1%, sensitivity là 99% và specificity là 95%.
Với kết quả dương tính,

$$P(D\mid+)=\frac{0.99\cdot0.01}
{0.99\cdot0.01+0.05\cdot0.99}
=\frac16\approx16.7\%.$$

Mẫu số gồm cả dương tính thật và dương tính giả. Vì tình trạng hiếm, một test
khá tốt vẫn không làm posterior bằng sensitivity.

## 3. Cập nhật Beta-Bernoulli

Với prior $p\sim\operatorname{Beta}(\alpha,\beta)$ và quan sát $k$ thành
công trong $n$ phép thử Bernoulli, posterior là
$\operatorname{Beta}(\alpha+k,\beta+n-k)$. Posterior mean là
$(\alpha+k)/(\alpha+\beta+n)$. MAP trong miền nội là
$(\alpha+k-1)/(\alpha+\beta+n-2)$ khi hai tham số hậu nghiệm lớn hơn 1.

**Ví dụ.** Với prior $\operatorname{Beta}(2,2)$ và 3 thành công trong 5
lần thử, posterior là $\operatorname{Beta}(5,4)$, có mean $5/9$.

MAP là mode của posterior, còn posterior mean là kỳ vọng posterior; hai đại
lượng này không luôn bằng nhau. Bài 22 sẽ so sánh MAP với MLE như các estimator.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Đảo likelihood thành posterior | Ghi đủ prior × likelihood / evidence. |
| Bỏ base rate | Tính mẫu số bằng luật xác suất toàn phần. |
| Gọi posterior mean là MAP | So định nghĩa kỳ vọng và mode. |
| Tích các xác suất rất nhỏ trực tiếp | Cộng log-probabilities rồi chuẩn hóa ổn định. |

## Tự kiểm tra

1. Evidence có vai trò gì?
2. Vì sao test tốt vẫn có thể cho posterior thấp?
3. Posterior Beta sau k successes trên n lần là gì?
4. MAP có luôn bằng posterior mean không?
5. Với số liệu ở ví dụ base-rate, posterior sau kết quả dương tính bằng bao nhiêu?

<details>
<summary>Đáp án ngắn</summary>

1. Chuẩn hóa posterior và cho xác suất marginal của dữ liệu.
2. Prior/base rate của sự kiện nhỏ.
3. Beta(α+k, β+n−k).
4. Không; mode và kỳ vọng là đặc trưng khác nhau.
5. $1/6\approx16.7\%$.

</details>

## Checklist

- [ ] Tôi tính posterior và evidence chính xác.
- [ ] Tôi giải thích được base-rate effect.
- [ ] Tôi cập nhật Beta-Bernoulli và phân biệt mean/MAP.

