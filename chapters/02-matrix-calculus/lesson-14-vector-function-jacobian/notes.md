# Bài 14 — Đạo hàm hàm vector và Ma trận Jacobian

Khi một hàm nhận vector và trả về nhiều đầu ra, một gradient đơn không đủ để
mô tả tất cả thay đổi. Jacobian gom đạo hàm của mỗi output theo từng input;
nó cũng là phép xấp xỉ tuyến tính tốt nhất ở lân cận điểm đang xét.

## Mục tiêu

- Xác định shape của Jacobian theo output và input.
- Tính Jacobian cho hàm vector và ánh xạ affine.
- Diễn giải best linear approximation.
- Ghép Jacobian qua vector chain rule.
- Đổi từ chain rule xuôi sang vector-Jacobian product khi truyền ngược.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## 1. Định nghĩa và quy ước shape

Với $g:\mathbb R^n\to\mathbb R^m$, dùng quy ước output-by-input:

$$J_g(x)\in\mathbb R^{m\times n},\qquad (J_g)_{ij}=\frac{\partial g_i}{\partial x_j}.$$

Mỗi hàng tương ứng một output; mỗi cột tương ứng một input. Vi phân và xấp xỉ
bậc nhất:

$$dg=J_g(x)dx,\qquad g(x+\Delta x)\approx g(x)+J_g(x)\Delta x.$$

Nếu $m=1$, Jacobian là một hàng còn gradient theo quy ước cột là chuyển vị
của nó. Hãy kiểm tra shape bằng phương trình $dg=J_gdx$.

## 2. Ví dụ nonlinear và affine

Cho

$$g(x_1,x_2)=\begin{bmatrix}x_1x_2\\\sin x_1+x_2^2\\x_1+x_2\end{bmatrix},$$

thì

$$J_g(x)=\begin{bmatrix}x_2&x_1\\\cos x_1&2x_2\\1&1\end{bmatrix}\in\mathbb R^{3\times2}.$$

Với ánh xạ affine $g(x)=Ax+b$, Jacobian bằng $A$ tại mọi điểm. Nếu ghép các hàm khả vi, ta có thể xấp xỉ từng hàm cục bộ bằng một ánh xạ affine rồi nhân các Jacobian theo chain rule.

## 3. Best linear approximation

Jacobian không chỉ là bảng đạo hàm. Trong lân cận điểm $x$, biến thiên nhỏ
$dx$ được ánh xạ gần như $J_g(x)dx$. Sai số còn lại nhỏ hơn bậc nhất theo
$\|dx\|$ khi $g$ khả vi. Đây là cách hiểu local linearization của một hàm phi tuyến; mỗi ánh xạ khả vi
có thể được xấp xỉ bằng một phép affine cục bộ.

## 4. Chain rule cho hàm vector

Nếu $z=g(x)\in\mathbb R^k$ và $y=f(z)\in\mathbb R^m$, thì

$$J_{f\circ g}(x)=J_f(g(x))J_g(x).$$

Shape kiểm tra: $(m,k)(k,n)=(m,n)$. Jacobian của phép biến đổi ngoài đứng
bên trái vì $dx\mapsto J_gdx\mapsto J_fJ_gdx$.

Với hàm vô hướng $\phi(y)$, gradient cột truyền ngược theo

$$\nabla_x\phi=J_g(x)^T\nabla_y\phi.$$

Tích này là vector-Jacobian product; không cần tạo Jacobian đầy đủ khi chỉ cần
gradient của một hàm vô hướng.

**Ví dụ.** Đặt $g(x_1,x_2)=(x_1^2,x_1+x_2)^T$ và
$\phi(z_1,z_2)=z_1z_2$. Tại $x=(1,2)^T$, ta có $z=(1,3)^T$,
$J_g=\begin{bmatrix}2&0\\1&1\end{bmatrix}$ và
$\nabla_z\phi=(3,1)^T$. Vì vậy

$$\nabla_x(\phi\circ g)=J_g^T\nabla_z\phi=(7,1)^T.$$

Kết quả khớp với đạo hàm trực tiếp của $x_1^2(x_1+x_2)$ tại $(1,2)$.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Đảo shape Jacobian thành $(n,m)$ | Thử $Jdx$ và xem output có shape $(m,)$ không. |
| Ghép chain rule theo thứ tự ngược | Viết lần lượt $dx\to dz\to dy$. |
| Nhân gradient cột với $J$ khi truyền ngược | Suy ra từ $dy=Jdx$ để được $J^T\nabla_yL$. |
| Tạo Jacobian khổng lồ khi đầu ra chỉ là một số | Dùng vector-Jacobian product nếu chỉ cần gradient. |

## Tự kiểm tra

1. Jacobian của $f:\mathbb R^4\to\mathbb R^2$ có shape nào?
2. Nếu $z=A x$ và $y=Bz$, Jacobian tổng hợp là gì?
3. Với $g(x)=Ax+b$, Jacobian theo $x$ là gì?
4. Vì sao gradient truyền ngược dùng chuyển vị Jacobian?

<details>
<summary>Đáp án ngắn</summary>

1. $(2,4)$.
2. $BA$.
3. Ma trận $A$.
4. Bảo toàn tích vô hướng vi phân: $\nabla_x^Tdx=\nabla_y^T(Jdx)$.

</details>

## Checklist

- [ ] Tôi ghi đúng output-by-input Jacobian.
- [ ] Tôi dùng Jacobian cho xấp xỉ tuyến tính cục bộ.
- [ ] Tôi ghép vector chain rule với shape khớp.
- [ ] Tôi suy ra được vector-Jacobian product.
