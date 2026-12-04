# Bài 16 — Đạo hàm ma trận trong Hồi quy tuyến tính và Phương trình chuẩn

Bài này dùng differential để suy ra gradient và Hessian của least squares,
rồi dùng điều kiện stationary để tìm nghiệm đóng. Ridge cho thấy regularization
thay đổi phương trình thế nào khi feature phụ thuộc hoặc bài toán kém điều kiện.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Dẫn xuất gradient của batch least-squares theo vector trọng số.
- Dẫn xuất Hessian và kiểm tra tính PSD.
- Suy ra phương trình chuẩn từ điều kiện gradient bằng 0.
- Nêu điều kiện để nghiệm đóng dùng nghịch đảo tồn tại và là duy nhất.
- Dẫn xuất Ridge normal equation, phân biệt lý thuyết với cách giải số ổn định.

## 1. Bài toán và quy ước

Cho $X\in\mathbb R^{N\times d}$, $w\in\mathbb R^d$ và $y\in\mathbb R^N$.
Dùng objective

$$L(w)=\frac{1}{2N}\|Xw-y\|_2^2.$$

Đặt $r=Xw-y$. Hệ số $1/2$ triệt tiêu hệ số 2 khi lấy đạo hàm; hệ số $1/N$
giúp loss và gradient là trung bình theo batch.

## 2. Gradient bằng differential

Khi $w$ đổi một lượng $dw$, $dr=Xdw$. Do đó

$$dL=\frac1N r^Tdr=\frac1N r^TXdw
=\left(\frac1N X^Tr\right)^Tdw,$$

nên

$$\nabla_wL=\frac1N X^T(Xw-y)\in\mathbb R^d.$$

Transpose xuất hiện vì residual nằm trong sample space $\mathbb R^N$ và
gradient phải trở về parameter space $\mathbb R^d$. Nếu loss không có $1/2$,
gradient tăng hệ số 2.

Với intercept $b$, đặt một cột toàn 1 trong design matrix hoặc suy ra riêng
$\partial L/\partial b=\mathbf1^Tr/N$.

## 3. Hessian và điều kiện stationary

Đạo hàm gradient theo $w$:

$$H_L=\nabla_w^2L=\frac1N X^TX.$$

Với mọi $v$, $v^TH_Lv=\|Xv\|_2^2/N\ge0$, nên objective convex. Đặt gradient
bằng 0 cho

$$X^TXw^*=X^Ty.$$

Đây là phương trình chuẩn. Nếu $X$ full column rank, $X^TX$ positive definite
và nghiệm duy nhất có dạng

$$w^*=(X^TX)^{-1}X^Ty.$$

Công thức nghịch đảo là dạng giải tích, không nên triển khai bằng cách tạo
inverse. Dùng `np.linalg.solve` khi hệ ổn định; dùng `np.linalg.lstsq(X,y)`
hoặc QR/SVD khi rank deficiency hay conditioning là mối lo.

## 4. Ridge regression

Với penalty $\lambda\|w\|_2^2/2$, objective là

$$L_\lambda(w)=\frac{1}{2N}\|Xw-y\|_2^2+\frac\lambda2\|w\|_2^2.$$

Gradient và Hessian:

$$\nabla L_\lambda=\frac1N X^T(Xw-y)+\lambda w,$$
$$H_\lambda=\frac1N X^TX+\lambda I.$$

Stationary condition cho

$$\left(X^TX+N\lambda I\right)w^*=X^Ty.$$

Nếu định nghĩa loss không chia cho $N$, regularization matrix sẽ là
$X^TX+\lambda I$. Hãy giữ nhất quán convention. Với $\lambda>0$, Hessian
positive definite ngay cả khi $X$ không full column rank. Nếu không regularize
intercept, dùng penalty matrix $R$ có phần tử đầu đường chéo bằng 0.

## 5. Kiểm tra bằng NumPy

So sánh gradient giải tích với central difference trên bộ dữ liệu nhỏ. Kiểm tra
gradient norm gần 0 tại nghiệm, loss không lớn hơn sau một bước gradient descent
đủ nhỏ, và nghiệm `solve` khớp `lstsq` trong ví dụ full-rank. Khi feature gần
trùng nhau, theo dõi condition number của $X$ và $X^TX$.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Thiếu $X^T$ trong gradient | Residual có shape $(N,)$; gradient cần shape $(d,)$. |
| Quên hệ số $N$ ở phương trình Ridge | Viết rõ loss có chia $N$ hay không. |
| Dùng inverse trong code | Dùng solve/lstsq và kiểm tra residual. |
| Kết luận nghiệm duy nhất khi $X$ rank-deficient | Kiểm tra rank hoặc singular values. |
| Regularize intercept ngoài ý muốn | Dùng penalty matrix có phần tử intercept bằng 0. |

## Tự kiểm tra

1. Shape gradient và Hessian theo $w$ là gì?
2. Vì sao $X^TX$ PSD?
3. Khi nào phương trình chuẩn cho nghiệm duy nhất?
4. Với objective chia $N$ ở trên, hệ Ridge có hệ số nào trước $\lambda I$?

<details>
<summary>Đáp án ngắn</summary>

1. $(d,)$ và $(d,d)$.
2. $v^TX^TXv=\|Xv\|_2^2\ge0$.
3. Khi $X$ full column rank.
4. $N\lambda$.

</details>

## Checklist

- [ ] Tôi suy ra gradient bằng differential, không chỉ học thuộc.
- [ ] Tôi xác định được Hessian và chứng minh convexity.
- [ ] Tôi suy ra phương trình chuẩn từ gradient bằng 0.
- [ ] Tôi nêu điều kiện nghiệm inverse-form tồn tại và duy nhất.
- [ ] Tôi cài Ridge nhất quán với cách chuẩn hóa loss.
- [ ] Tôi chọn solve/lstsq thay cho inverse trong code.
