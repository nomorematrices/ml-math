# Bài 20 — Các phân phối xác suất cốt lõi

Chọn phân phối phù hợp với support và kiểu dữ liệu giúp viết đúng xác suất và likelihood. Bài này tập trung vào Bernoulli, Categorical, Gaussian 1D/đa
biến, Beta và Dirichlet.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Chọn phân phối theo kiểu biến và support.
- Tính/kiểm tra PMF, PDF, moments và log-probability.
- Diễn giải Gaussian đa biến qua mean và covariance.
- Dùng Beta/Dirichlet làm prior cho tham số xác suất.
- Mô phỏng và so moments mẫu với lý thuyết.

## 1. Bernoulli và Categorical

Bernoulli$(p)$ mô hình một kết quả 0/1:
$P(X=1)=p$, $\mathbb E[X]=p$, $\operatorname{Var}(X)=p(1-p)$.
Categorical$(\pi)$ chọn một trong $K$ lớp với $\pi_k\ge0$ và
$\sum_k\pi_k=1$. One-hot encoding biểu diễn kết quả bằng vector có đúng một
thành phần bằng 1. Các PMF tương ứng là

$$p_X(x)=p^x(1-p)^{1-x},\quad x\in\{0,1\};\qquad
P(X=k)=\pi_k,\quad k\in\{1,\ldots,K\}.$$

Nếu $Y$ là one-hot vector của biến Categorical, thì
$\mathbb E[Y]=\pi$ và
$\operatorname{Cov}(Y)=\operatorname{diag}(\pi)-\pi\pi^T$.

**Ví dụ.** Với Bernoulli$(0.2)$, $P(X=1)=0.2$, $P(X=0)=0.8$,
mean bằng $0.2$ và variance bằng $0.16$. Nếu Categorical có
$\pi=(0.2,0.3,0.5)$, xác suất chọn lớp 3 bằng $0.5$ và mean của one-hot
vector là $(0.2,0.3,0.5)^T$.

## 2. Gaussian 1D và đa biến

Gaussian một chiều $\mathcal N(\mu,\sigma^2)$ có support $\mathbb R$,
mean $\mu$ và variance $\sigma^2$. Gaussian đa biến
$X\sim\mathcal N(\mu,\Sigma)$ có vector mean và covariance matrix
$\Sigma=\mathbb E[(X-\mu)(X-\mu)^T]$. Ma trận covariance đối xứng PSD; phần
tử đường chéo là variance còn ngoài đường chéo là covariance.

Nếu $\Sigma$ diagonal, tọa độ không tương quan; với jointly Gaussian, zero
covariance tương đương independence. Covariance khác 0 không nhất thiết có
nghĩa là quan hệ nhân quả.

Các mật độ, khi $\sigma^2>0$ và $\Sigma$ positive definite, là

$$f(x)=\frac{1}{\sqrt{2\pi\sigma^2}}
\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right),$$

$$f(\mathbf{x})=\frac{\exp\!\left[-\tfrac12(\mathbf{x}-\mu)^T\Sigma^{-1}(\mathbf{x}-\mu)\right]}
{(2\pi)^{d/2}\det(\Sigma)^{1/2}}.$$

Mật độ đa biến này giả sử covariance không suy biến; covariance PSD suy biến
cần được hiểu trên một không gian con.

## 3. Beta và Dirichlet

Với $\alpha,\beta>0$, Beta$(\alpha,\beta)$ có support $[0,1]$, phù hợp làm prior cho xác suất
Bernoulli. Mật độ là

$$f(x)=\frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)},
\qquad B(\alpha,\beta)=
\frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha+\beta)}.$$

Mean và variance:

$$\mathbb E[X]=\frac{\alpha}{\alpha+\beta},\qquad
\operatorname{Var}(X)=\frac{\alpha\beta}
{(\alpha+\beta)^2(\alpha+\beta+1)}.$$

Khi $\alpha=\beta=1$, mật độ đều trên $[0,1]$.

Với mọi $\alpha_k>0$, Dirichlet$(\alpha_1,\ldots,\alpha_K)$ có support là simplex xác suất
và là prior liên hợp cho vector Categorical. Đặt $\alpha_0=\sum_k\alpha_k$
và $B(\alpha)=\prod_k\Gamma(\alpha_k)/\Gamma(\alpha_0)$. Mật độ là

$$f(\pi)=\frac{1}{B(\alpha)}\prod_{k=1}^K\pi_k^{\alpha_k-1}.$$

Các moments thành phần là

$$\mathbb E[\pi_i]=\frac{\alpha_i}{\alpha_0},\quad
\operatorname{Var}(\pi_i)=\frac{\alpha_i(\alpha_0-\alpha_i)}
{\alpha_0^2(\alpha_0+1)},\quad
\operatorname{Cov}(\pi_i,\pi_j)=
-\frac{\alpha_i\alpha_j}{\alpha_0^2(\alpha_0+1)}\ (i\ne j).$$

Các phân phối này đưa ra prior có cấu trúc; Bài 21 dùng chúng trong cập nhật Bayes, còn Bài 22 dùng để suy ra các ước lượng.

## 4. Tham số hóa và mô phỏng

Thư viện có thể nhận standard deviation hoặc variance tùy API. Đọc chữ ký hàm,
đối chiếu moment lý thuyết và dùng seed cố định. Sai lệch mẫu hữu hạn là bình
thường; sai lệch giảm theo cỡ mẫu nhưng không bằng 0 trong một lần mô phỏng.
Để so likelihood hoặc cộng xác suất của nhiều mẫu, tính log-PMF/log-PDF để
tránh underflow; với mật độ, log-density không phải log của xác suất tại một điểm.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Truyền variance vào API đòi standard deviation | Kiểm tra tham số API và moment mô phỏng. |
| Quên tổng xác suất Categorical bằng 1 | Kiểm tra vector probability và axis mẫu. |
| Dùng covariance matrix không PSD | Kiểm tra đối xứng và eigenvalues trong sai số số. |
| Nhầm covariance với correlation | Correlation đã chuẩn hóa về [-1,1]. |

## Tự kiểm tra

1. Phân phối nào mô hình hóa một biến nhận giá trị 0 hoặc 1?
2. Support của Beta và Dirichlet là gì?
3. Ý nghĩa đường chéo của covariance matrix?
4. Điều gì đặc biệt đúng với Gaussian jointly khi covariance bằng 0?
5. Với Bernoulli$(0.2)$, $P(X=0)$ và variance bằng bao nhiêu?
6. Log-probability của kết quả $X=1$ ở ví dụ Bernoulli trên, dùng log tự nhiên, là gì?

<details>
<summary>Đáp án ngắn</summary>

1. Bernoulli.
2. Beta trên [0,1]; Dirichlet trên probability simplex.
3. Variance của từng tọa độ.
4. Các biến tương ứng độc lập.
5. $0.8$ và $0.16$.
6. $\log(0.2)$.

</details>

## Checklist

- [ ] Tôi chọn phân phối theo support và kiểu dữ liệu.
- [ ] Tôi phân biệt variance và standard deviation trong API.
- [ ] Tôi mô phỏng được các phân phối cốt lõi và kiểm tra moments.
- [ ] Tôi diễn giải được covariance matrix và simplex.
