# Bài 17 — Backpropagation và Đồ thị tính toán

Backpropagation áp dụng chain rule nhiều lần theo chiều ngược trên một
computational graph. Mỗi phép toán cung cấp local derivative; upstream gradient
được nhân với đạo hàm cục bộ và cộng khi nhiều nhánh gặp nhau.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Vẽ forward computation thành các node và cạnh phụ thuộc.
- Tính local gradient cho cổng Add, Multiply và Max.
- Lan truyền gradient ngược và cộng đóng góp tại node dùng chung.
- Tính tay backprop cho affine layer và mạng hai lớp.
- Giải thích vector-Jacobian product và vai trò của autograd.
- Kiểm tra gradient bằng central finite difference.

## 1. Quy tắc truyền ngược

Nếu $y=f(x)$ và loss $L$ phụ thuộc vào $y$, upstream gradient là
$\bar y=\partial L/\partial y$. Khi đó

$$\bar x=J_f(x)^T\bar y.$$

Trong cài đặt reverse mode, lưu giá trị forward cần thiết, bắt đầu ở loss,
duyệt graph theo thứ tự ngược và tích lũy gradient ở mỗi node. Một scalar loss
có thể phụ thuộc hàng triệu parameters; reverse mode thường tính gradient của
loss theo tất cả parameters trong một lượt backward.

## 2. Các cổng cơ bản

- **Add:** $z=x+y$; upstream $\bar z$ được gửi nguyên vẹn tới cả $x$ và $y$.
- **Multiply:** $z=xy$; $\bar x=\bar z\,y$, $\bar y=\bar z\,x$.
- **Max:** $z=\max(x,y)$; gradient đi về đầu vào đạt max. Khi hòa, subgradient
 có thể được chia hoặc framework chọn một quy ước.

Nếu một biến đi tới nhiều nhánh, cộng mọi đóng góp. Ví dụ
$L=x_1x_2+(x_1+x_2)^2$ có

$$\partial_{x_1}L=x_2+2(x_1+x_2),\quad
\partial_{x_2}L=x_1+2(x_1+x_2).$$

Bỏ một nhánh sẽ làm gradient thiếu hạng.

## 3. Product rule và affine layer

Product rule ma trận giữ nguyên thứ tự:
$d(AB)=(dA)B+A(dB)$. Với $z=Wx+b$, $dz=(dW)x+Wdx+db$. Khi $x$ cố định,
gradient weight của scalar loss là outer product $\bar z x^T$; gradient input
là $W^T\bar z$.

## 4. Backprop cho mạng hai lớp

Với $z_1=W_1x+b_1$, $a_1=\tanh z_1$, $z_2=W_2a_1+b_2$ và
$L=(z_2-y)^2/2$, đặt $\delta_2=z_2-y$. Khi đó

$$\delta_1=(W_2^T\delta_2)\odot(1-a_1\odot a_1),$$
$$\nabla_{W_2}L=\delta_2a_1^T,\quad
\nabla_{W_1}L=\delta_1x^T.$$

Gradient mỗi parameter có shape tương đương parameter. Batch training cộng
hoặc lấy trung bình các đóng góp từng sample theo cách định nghĩa loss.

## 5. Autograd

Autograd ghi lại phép toán trong forward pass cùng local derivatives, rồi chạy
reverse pass để tính vector-Jacobian product. Các framework cộng gradient ở
node dùng chung. Trong code thực tế, cần chủ động reset gradient giữa các lần
backward, phân biệt tensor cần gradient và tensor chỉ dùng làm dữ liệu, và
kiểm tra gradient khi sửa custom operation.

Notebook cài một reverse pass nhỏ bằng NumPy, sau đó so sánh gradient với
finite difference. Mục tiêu là hiểu cơ chế, không thay thế autograd framework.

## 6. Gradient check

Với scalar loss $L(\theta)$, kiểm tra từng parameter bằng central difference.
Dùng input nhỏ, deterministic, double precision, và tránh điểm không khả vi.
Relative error

$$\frac{\|g_a-g_n\|_2}{\|g_a\|_2+\|g_n\|_2+\epsilon}$$

giúp so sánh khi gradient có scale khác nhau. Gradient check tốt không chứng
minh toàn bộ training loop đúng, nhưng thường tìm được bug dấu, transpose và
thiếu nhánh.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Dùng $J$ thay cho $J^T$ khi backprop vector cột | Suy ra từ $dy=Jdx$. |
| Không cộng gradient ở nhánh chung | Viết upstream contribution cho từng cạnh. |
| Nhân ma trận đổi thứ tự | Kiểm tra từng shape và giữ thứ tự phép forward. |
| Bỏ qua tie của Max | Nêu rõ subgradient hoặc quy ước framework. |
| Tái dùng gradient cũ trong autograd | Reset/zero gradient trước backward mới. |

## Tự kiểm tra

1. Cổng add gửi upstream gradient về hai input như thế nào?
2. Đạo hàm của $xy$ theo $x$ và $y$ là gì?
3. Vì sao gradient của weight affine có dạng outer product?
4. Reverse mode tính hiệu quả đạo hàm của đại lượng nào?
5. Nêu hai nguyên nhân khiến numerical gradient check không ổn định.

<details>
<summary>Đáp án ngắn</summary>

1. Gửi nguyên upstream gradient tới cả hai.
2. $y$ và $x$.
3. Mỗi output error kết hợp với mọi input activation.
4. Một scalar loss theo nhiều inputs/parameters.
5. Step quá lớn/nhỏ, điểm kink, randomness, precision thấp.

</details>

## Checklist

- [ ] Tôi truyền ngược được qua Add, Multiply và Max.
- [ ] Tôi cộng gradient của mọi nhánh.
- [ ] Tôi tính được backprop của mạng hai lớp và đúng shape.
- [ ] Tôi giải thích được vector-Jacobian product và autograd.
- [ ] Tôi kiểm tra được gradient số và nêu được giới hạn.
