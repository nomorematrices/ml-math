# Bài 13 — Đạo hàm hàm vô hướng và Vector Gradient

Bài này mô tả cách một đại lượng vô hướng thay đổi khi nhiều tọa độ đầu vào
thay đổi. Gradient là nền tảng cho hướng giảm giá trị hàm mục tiêu trong gradient descent.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Phân biệt đạo hàm một biến, partial derivative và gradient.
- Dùng column-gradient convention và ghi đúng shape.
- Tính đạo hàm theo hướng và xấp xỉ tuyến tính cục bộ.
- Suy ra gradient bằng differential cho các hàm tuyến tính và quadratic.
- Kiểm tra gradient bằng central finite difference.

## 1. Từ đạo hàm đến gradient

Với $f:\mathbb R^n\to\mathbb R$, gradient theo quy ước vector cột là

$$\nabla f(x)=\begin{bmatrix}\partial f/\partial x_1&\cdots&\partial f/\partial x_n\end{bmatrix}^T\in\mathbb R^n.$$

Nó gom mọi đạo hàm riêng tại cùng một điểm. Vi phân và xấp xỉ bậc nhất:

$$df=\nabla f(x)^Tdx,\qquad f(x+\Delta x)\approx f(x)+\nabla f(x)^T\Delta x.$$

Trong NumPy vector thường là array shape `(n,)`; đó là cách lưu, còn công thức
toán học hiểu gradient là vector cột.

## 2. Đạo hàm theo hướng và hướng giảm nhanh nhất

Với vector đơn vị $u$, đạo hàm theo hướng là
$D_uf(x)=\nabla f(x)^Tu$. Theo Cauchy–Schwarz, giá trị lớn nhất trên mọi
hướng $L_2$ đơn vị là $\|\nabla f(x)\|_2$, đạt tại hướng gradient. Vì thế
$-\nabla f$ là hướng giảm nhanh nhất cho một bước nhỏ theo metric Euclidean.
Nếu gradient bằng 0, bậc nhất không phân biệt cực tiểu, cực đại hay saddle.

Ví dụ $f(x_1,x_2)=x_1^2+3x_1x_2+\sin x_2$ có

$$\nabla f=\begin{bmatrix}2x_1+3x_2\\3x_1+\cos x_2\end{bmatrix}.$$

Gradient vuông góc với đường mức tại điểm regular. Cách hiểu này phụ thuộc
metric: đổi cách đo độ dài bước có thể đổi hướng giảm nhanh nhất.

## 3. Suy ra gradient bằng differential

Với $f(x)=x^Tx$, áp dụng product rule:

$$df=dx^Tx+x^Tdx=2x^Tdx\quad\Longrightarrow\quad\nabla f=2x.$$

Với quadratic form tổng quát $f(x)=x^TAx$,

$$df=dx^TAx+x^TA\,dx=((A+A^T)x)^Tdx,$$

nên $\nabla f=(A+A^T)x$. Chỉ khi $A$ đối xứng mới rút gọn thành $2Ax$.
Ghi shape trước khi đọc hệ số của $dx$ để tránh bỏ mất một chuyển vị.

## 4. Central finite difference

Theo tọa độ $i$, xấp xỉ trung tâm là

$$g_i(x)\approx\frac{f(x+he_i)-f(x-he_i)}{2h}.$$

Sai số truncation thường nhỏ hơn forward difference; bước $h$ quá lớn làm
xấp xỉ tuyến tính kém, còn bước quá nhỏ gây cancellation floating point. So
sai số tương đối trên một vài điểm trơn và deterministic. Điểm gấp khúc của
ReLU cần xử lý riêng vì đạo hàm tại kink không duy nhất.

Với hàm ở mục 2 tại $(0,0)$, gradient giải tích là $(0,1)^T$. Xấp xỉ trung
tâm theo tọa độ thứ hai cho

$$\frac{f(0,h)-f(0,-h)}{2h}=\frac{\sin h}{h}\longrightarrow1,$$

còn theo tọa độ thứ nhất cho 0. Đây là một kiểm tra số tại một điểm; cần thử
nhiều $h$ để nhận ra sai số do truncation và làm tròn.

## 5. Gradient descent

Với learning rate $\eta>0$, cập nhật cơ bản là

$$x_{t+1}=x_t-\eta\nabla f(x_t).$$

Đây là xấp xỉ cục bộ, không bảo đảm mọi learning rate đều làm giá trị hàm mục tiêu giảm.
Scale các tọa độ, độ cong và conditioning đều ảnh hưởng lựa chọn bước. Notebook
dùng hàm bình phương hai chiều để quan sát giá trị hàm mục tiêu qua từng cập nhật.

Chẳng hạn, với $f(x)=\tfrac12(x_1^2+4x_2^2)$, gradient là $(x_1,4x_2)^T$.
Từ $x_0=(2,1)^T$ và $\eta=0.1$, một bước cho
$x_{\text{new}}=(1.8,0.6)^T$ và loss giảm từ 4 xuống 2.34. Kết quả này
minh họa một lựa chọn bước cụ thể; không phải mọi $\eta$ đều làm loss giảm.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Nhầm gradient với Jacobian | Đầu ra là scalar nên gradient có một đạo hàm trên mỗi input. |
| Dùng $2Ax$ cho mọi quadratic form | Suy ra differential để giữ cả $A$ và $A^T$. |
| Gọi gradient là hướng giảm | Gradient là hướng tăng; gradient descent trừ gradient. |
| Chọn tùy ý một finite-difference step | Quét vài $h$ và theo dõi sai số tương đối. |

## Tự kiểm tra

1. Shape gradient của $f:\mathbb R^7\to\mathbb R$ là gì?
2. Tính gradient của $x^TAx$ nếu $A$ không đối xứng.
3. Đạo hàm theo hướng đơn vị nào có giá trị lớn nhất?
4. Vì sao gradient bằng 0 chưa đủ kết luận cực tiểu?

<details>
<summary>Đáp án ngắn</summary>

1. $(7,)$ trong NumPy, được hiểu là vector cột trong công thức.
2. $(A+A^T)x$.
3. $u=\nabla f/\|\nabla f\|$ nếu gradient khác 0.
4. Cần xét đạo hàm bậc hai hoặc lân cận; điểm dừng có thể là cực đại hoặc saddle.

</details>

## Checklist

- [ ] Tôi tính được partials, gradient và directional derivative.
- [ ] Tôi đọc được gradient từ $df=\nabla f^Tdx$.
- [ ] Tôi giữ đúng $A+A^T$ trong quadratic form.
- [ ] Tôi kiểm tra được gradient bằng central difference.
- [ ] Tôi giải thích được một bước gradient descent.
