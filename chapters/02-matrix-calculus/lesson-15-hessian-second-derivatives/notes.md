# Bài 15 — Đạo hàm cấp hai và Ma trận Hessian

Gradient cho biết hướng thay đổi bậc nhất; Hessian đo gradient thay đổi ra sao
theo từng hướng. Nó mô tả độ cong, phân loại điểm dừng và tạo bước Newton.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Tính Hessian của hàm scalar nhiều biến và ghi đúng shape.
- Dùng Taylor bậc hai để diễn giải curvature.
- Phân loại local minimum, maximum và saddle point bằng eigenvalues.
- Dẫn xuất Newton step và hiểu các giới hạn số học.

## 1. Định nghĩa và shape

Với $f:\mathbb R^n\to\mathbb R$, Hessian là Jacobian của gradient:

$$H_f(x)=\nabla^2f(x)=\left[\frac{\partial^2f}{\partial x_i\partial x_j}\right]_{ij}\in\mathbb R^{n\times n}.$$

Nếu các đạo hàm bậc hai liên tục quanh điểm, Hessian đối xứng. Với
$f(x)=x^TAx$, gradient là $(A+A^T)x$ và Hessian là $A+A^T$; nếu $A$ đối
xứng thì Hessian bằng $2A$.

## 2. Curvature và Taylor bậc hai

Gần $x$, với bước nhỏ $p$:

$$f(x+p)\approx f(x)+\nabla f(x)^Tp+\tfrac12p^TH_f(x)p.$$

Directional curvature theo hướng đơn vị $u$ là $u^THu$. Eigenvectors của
Hessian là các hướng chính; eigenvalues cho biết cong lên hay xuống theo từng
hướng. Trị riêng lớn về trị tuyệt đối báo độ cong mạnh và có thể làm bài toán
tối ưu khó điều kiện.

## 3. Phân loại điểm dừng

Tại điểm dừng $\nabla f(x^*)=0$:

- Hessian positive definite: strict local minimum.
- Hessian negative definite: strict local maximum.
- Hessian có cả trị riêng dương lẫn âm: saddle point.
- Hessian semidefinite: kiểm tra bậc hai chưa đủ kết luận.

Đây là điều kiện cục bộ. Một local minimum không tự động là global minimum
nếu hàm không lồi. Với hàm lồi hai lần khả vi trên miền lồi, Hessian PSD ở mọi
điểm là điều kiện tương đương cho convexity.

**Ví dụ.** Với $f(x)=3x_1^2+2x_1x_2+4x_2^2$, Hessian là
$\begin{bmatrix}6&2\\2&8\end{bmatrix}$, có eigenvalues $7\pm\sqrt5>0$;
gốc là strict local minimum. Với $g(x)=x_1^2-x_2^2$, Hessian
$\operatorname{diag}(2,-2)$ có hai dấu trái nhau nên gốc là saddle point.

## 4. Bước Newton

Tối thiểu hóa xấp xỉ quadratic tại $x_t$ cho hệ
$H_t p_t=-g_t$, với $g_t=\nabla f(x_t)$. Cập nhật Newton là

$$x_{t+1}=x_t+p_t.$$

Trong code, giải hệ $H_tp_t=-g_t$ thay vì tính inverse. Nếu Hessian suy biến,
indefinite hoặc bước quá lớn, Newton nguyên bản có thể không giảm hàm mục tiêu. Damping, trust region hoặc line search thường được dùng để cải thiện độ ổn định.

## 5. Kiểm tra Hessian số

Có thể finite-difference từng gradient column hoặc kiểm tra directional
curvature:

$$u^THu\approx\frac{f(x+hu)-2f(x)+f(x-hu)}{h^2}.$$

Hessian check nhạy với step size hơn gradient check; dùng hàm trơn, float64,
và nhiều hướng đơn vị. So ma trận chỉ khi quy ước lưu Hessian thống nhất.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Gọi Hessian là vector | Hessian có shape $(n,n)$. |
| Phân loại điểm chỉ bằng trace | Dùng toàn bộ eigenvalues hoặc quadratic form theo nhiều hướng. |
| Semidefinite được kết luận cực trị nghiêm ngặt | Xét bậc cao hơn hoặc cấu trúc hàm. |
| Newton luôn giảm hàm mục tiêu | Theo dõi giá trị hàm mục tiêu và dùng line search/damping nếu cần. |

## Tự kiểm tra

1. Hessian của $3x_1^2+2x_1x_2+4x_2^2$ là gì?
2. Eigenvalues $(2,5)$ nói gì về một điểm dừng?
3. Eigenvalues $(-2,3)$ cho loại điểm nào?
4. Với $f(x)=x^TAx$, khi nào Hessian positive definite?

<details>
<summary>Đáp án ngắn</summary>

1. $\begin{bmatrix}6&2\\2&8\end{bmatrix}$.
2. Strict local minimum nếu gradient tại đó bằng 0.
3. Saddle point.
4. Khi $A+A^T$ xác định dương.

</details>

## Checklist

- [ ] Tôi tính Hessian bằng cách đạo hàm gradient.
- [ ] Tôi giải thích curvature qua $u^THu$.
- [ ] Tôi phân loại được các điểm dừng với Hessian xác định/indefinite.
- [ ] Tôi suy ra và cài Newton step bằng giải hệ tuyến tính.
- [ ] Tôi nêu được giới hạn của Newton và Hessian check.
