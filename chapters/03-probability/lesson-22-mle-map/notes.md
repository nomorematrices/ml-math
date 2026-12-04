# Bài 22 — Ước lượng cực đại khả hàm (MLE) và cực đại hậu định (MAP)

MLE chọn tham số làm dữ liệu quan sát có likelihood cao nhất. MAP thêm prior,
nhờ đó dữ liệu ít hoặc bài toán ill-posed có thể được regularize. Nhiều hàm
loss quen thuộc là negative log-likelihood của một mô hình xác suất.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Viết likelihood và log-likelihood cho dữ liệu i.i.d.
- Suy ra MLE Bernoulli và Gaussian đơn giản.
- Phân biệt MLE, MAP và posterior mean.
- Suy ra squared error, binary cross-entropy và categorical cross-entropy từ likelihood.
- Suy ra penalty L2/L1 từ Gaussian/Laplace prior.

## 1. Likelihood và MLE

Với dữ liệu độc lập $D=\{x_i\}_{i=1}^n$:

$$L(\theta)=\prod_{i=1}^np(x_i\mid\theta),\qquad
\hat\theta_{MLE}=\arg\max_\theta L(\theta).$$

Log đơn điệu nên tối đa hóa log-likelihood cho cùng nghiệm và đổi tích thành
tổng:

$$\ell(\theta)=\sum_i\log p(x_i\mid\theta).$$

Tối thiểu hóa negative log-likelihood (NLL) thường ổn định số hơn.

## 2. Bernoulli và Gaussian

Với $k$ successes trong $n$ Bernoulli trials, log-likelihood bỏ hằng số tổ
hợp là

$$\ell(p)=k\log p+(n-k)\log(1-p).$$

Đạo hàm là $k/p-(n-k)/(1-p)$. Với $0<k<n$, đặt đạo hàm bằng 0:
$k/p=(n-k)/(1-p)$, suy ra $k(1-p)=p(n-k)$ và $\hat p=k/n$. Nếu mọi
quan sát cùng một lớp, nghiệm nằm ở biên $p=0$ hoặc $p=1$.

Với $x_i\sim\mathcal N(\mu,\sigma^2)$ và variance cố định,

$$\ell(\mu)=C-\frac{1}{2\sigma^2}\sum_i(x_i-\mu)^2,
\qquad \frac{d\ell}{d\mu}=\frac{1}{\sigma^2}\sum_i(x_i-\mu).$$

Đặt đạo hàm bằng 0 cho $\hat\mu=\bar x$. Khi cả mean và variance được
ước lượng bằng MLE, log-likelihood theo $\sigma^2$ có dạng

$$\ell(\sigma^2)=C-\frac n2\log\sigma^2-
\frac{1}{2\sigma^2}\sum_i(x_i-\bar x)^2.$$

Đặt $S=\sum_i(x_i-\bar x)^2$. Đạo hàm là
$-n/(2\sigma^2)+S/(2\sigma^4)$. Cho đạo hàm bằng 0 thu được
$\hat\sigma^2_{MLE}=n^{-1}\sum_i(x_i-\bar x)^2$, khác sample variance
không chệch.

## 3. MAP và prior

$$\hat\theta_{MAP}=\arg\max_\theta\left[\log p(D\mid\theta)+\log p(\theta)\right].$$

MAP chọn mode posterior, còn Bayesian inference giữ cả phân phối posterior.
Nếu $w\sim\mathcal N(0,\tau^2I)$ thì
$-\log p(w)=\|w\|_2^2/(2\tau^2)+C$, tạo penalty L2. Prior Laplace tạo
penalty tỷ lệ với $\|w\|_1$. Hệ số regularization phụ thuộc scale của prior
và cách chuẩn hóa data loss.

## 4. Nguồn gốc của một số hàm mục tiêu

- **MSE:** Gaussian observation model với variance cố định cho
 $-\log p(y\mid x)=\frac{(y-\hat y)^2}{2\sigma^2}+C$.
- **BCE:** Bernoulli likelihood cho nhãn nhị phân cho
 $-[y\log q+(1-y)\log(1-q)]$.
- **CCE:** Categorical likelihood cho nhãn one-hot cho
 $-\sum_k y_k\log q_k$.
- **L1/L2 regularization:** negative log-prior của Laplace/Gaussian trên
 parameters, với hệ số theo convention.

Loss trung bình hay tổng ảnh hưởng scale của learning rate và regularization;
phải nêu convention khi so công thức.

## 5. Tính toán ổn định

Likelihood có thể underflow khi nhân nhiều xác suất; log-likelihood tránh việc đó. Khi đổi NLL tổng sang NLL trung bình, cần ghi rõ hệ số chia cho số quan sát để so sánh các công thức nhất quán.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Dùng likelihood thay cho xác suất tham số | Likelihood xem dữ liệu cố định, là hàm theo tham số. |
| Tối ưu tích xác suất trực tiếp | Tối ưu log-likelihood. |
| Nhầm MLE Gaussian variance với sample variance | MLE dùng n; unbiased estimate dùng n−1. |
| Gọi MAP là toàn bộ Bayesian inference | MAP chỉ là một point estimate của posterior. |
| Bỏ scale khi đổi summed loss sang mean loss | Viết rõ NLL tổng/trung bình và prior penalty. |

## Tự kiểm tra

1. Vì sao argmax likelihood bằng argmax log-likelihood?
2. MLE của Bernoulli p là gì?
3. Prior Gaussian tạo penalty nào?
4. Mô hình nào sinh ra BCE?
5. MLE của variance Gaussian khi cả mean và variance đều chưa biết dùng mẫu số nào?

<details>
<summary>Đáp án ngắn</summary>

1. Log tăng đơn điệu.
2. Số successes chia số trials.
3. L2.
4. Bernoulli likelihood.
5. $n$, với độ lệch bình phương quanh MLE mean.

</details>

## Checklist

- [ ] Tôi lập được likelihood và log-likelihood.
- [ ] Tôi suy ra được MLE Bernoulli/Gaussian.
- [ ] Tôi phân biệt MLE, MAP và posterior mean.
- [ ] Tôi giải thích nguồn gốc xác suất của MSE/BCE/CCE.
- [ ] Tôi liên hệ prior với L1/L2 theo đúng scale.
