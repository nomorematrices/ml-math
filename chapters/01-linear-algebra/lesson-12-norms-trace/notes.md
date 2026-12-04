# Bài 12 — Norm của vector, Frobenius norm và trace

Norm đo vector hoặc ma trận lớn đến đâu, còn trace rút gọn một phép toán ma trận thành một vô hướng. Bài này so sánh các norm thường dùng và rút ra các
đồng nhất thức nối norm với trace.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Tính và diễn giải $L_1$, $L_2$, $L_p$ và $L_\infty$.
- Kiểm tra ba tính chất của norm và phân biệt norm với squared $L_2$.
- Dùng Frobenius norm để đo độ lớn ma trận và phân biệt nó với spectral norm.
- Dùng trace trong đồng nhất thức Frobenius và tích ma trận.
- So sánh cách các norm đo độ lớn và thay đổi theo số chiều.
- Tính norm theo đúng axis trong NumPy và kiểm tra bất đẳng thức tam giác.

## 1. Norm đo độ lớn theo một quy tắc

Một norm $\|x\|$ phải thỏa ba tính chất với mọi vector $x,y$ và vô hướng
$\alpha$:

1. **Không âm và xác định:** $\|x\|\ge0$, và $\|x\|=0$ khi, chỉ khi, $x=0$.
2. **Đồng nhất tuyệt đối:** $\|\alpha x\|=|\alpha|\,\|x\|$.
3. **Bất đẳng thức tam giác:** $\|x+y\|\le\|x\|+\|y\|$.

Với vector $x\in\mathbb R^d$ và $p\ge1$,

$$\|x\|_p=\left(\sum_{i=1}^d|x_i|^p\right)^{1/p},\qquad
\|x\|_\infty=\max_i|x_i|.$$

Ba lựa chọn thường gặp:

| Norm | Công thức | Cách đọc |
|---|---|---|
| $L_1$ | $\sum_i|x_i|$ | Tổng độ lớn theo từng tọa độ |
| $L_2$ | $\sqrt{\sum_i x_i^2}$ | Khoảng cách Euclid từ gốc |
| $L_\infty$ | $\max_i|x_i|$ | Độ lớn của tọa độ lớn nhất |

Ví dụ $x=(3,-4)^T$ có $\|x\|_1=7$, $\|x\|_2=5$ và
$\|x\|_\infty=4$. Với mọi vector, $\|x\|_1\ge\|x\|_2\ge\|x\|_\infty$;
hai norm đầu bằng nhau khi có nhiều nhất một phần tử khác 0.

Khoảng cách giữa hai điểm theo norm là $d_p(x,y)=\|x-y\|_p$. Trong mặt
phẳng, $L_1$ đo quãng đường theo trục (Manhattan), còn $L_2$ đo đoạn thẳng.
Hai norm có thể xếp láng giềng gần nhất khác nhau, nhất là khi các trục có
đơn vị hoặc scale khác nhau. Vì vậy khi so khoảng cách, cần ghi rõ đơn vị và scale của từng tọa độ.

Các công thức $p<1$ không thỏa bất đẳng thức tam giác; số lượng phần tử khác 0 thường ký hiệu $L_0$ nhưng cũng không phải norm.

## 2. Norm theo axis trong NumPy

`np.linalg.norm(x, ord=1)`, `ord=2` và `ord=np.inf` tính các vector norm.
Nếu $X$ có shape `(N, d)` và mỗi hàng là một mẫu, `axis=1` tính một norm
cho mỗi mẫu; `keepdims=True` giữ trục kích thước 1 để broadcasting đúng.

```python
import numpy as np

X = np.array([[3., -4.], [1., 2.]]) # (2, 2), mỗi hàng là một vector
row_l2 = np.linalg.norm(X, axis=1) # (2,)
row_l2_keep = np.linalg.norm(X, axis=1, keepdims=True) # (2, 1)
```

`np.linalg.norm` chọn cách tính tùy kích thước và loại đầu vào. Với bài học,
có thể đối chiếu với định nghĩa bằng `np.sum(np.abs(x)**p)**(1/p)`, nhưng
trong code thật tránh tự viết tổng bình phương nếu dữ liệu có trị số rất lớn
hoặc rất nhỏ.

## 3. Frobenius norm đo độ lớn toàn ma trận

Với $A\in\mathbb R^{m\times n}$, Frobenius norm là

$$\|A\|_F=\sqrt{\sum_{i=1}^{m}\sum_{j=1}^{n}A_{ij}^2}
=\sqrt{\operatorname{tr}(A^TA)}.$$

Ta có thể xem ma trận như vector hóa tất cả phần tử rồi lấy $L_2$ norm. Với
$A=\begin{bmatrix}1&2\\3&4\end{bmatrix}$,
$\|A\|_F=\sqrt{30}$. Frobenius norm không đổi nếu nhân bên trái/phải với
ma trận trực giao có shape tương thích; phép quay không làm thay đổi tổng
bình phương phần tử trong không gian ma trận.

Frobenius norm khác **spectral norm** (matrix $L_2$ norm):

$$\|A\|_2=\max_{\|x\|_2=1}\|Ax\|_2=\sigma_{\max}(A).$$

Frobenius norm tổng hợp năng lượng trên mọi singular direction, còn spectral
norm chỉ giữ singular value lớn nhất. Trong NumPy, dùng
`np.linalg.norm(A, ord="fro")` và `np.linalg.norm(A, ord=2)` để phân biệt.

## 4. Trace và các phép đổi thứ tự hợp lệ

Với ma trận vuông $A$, trace là tổng các phần tử trên đường chéo:

$$\operatorname{tr}(A)=\sum_i A_{ii}.$$

Trace tuyến tính: $\operatorname{tr}(A+B)=\operatorname{tr}(A)+\operatorname{tr}(B)$
và $\operatorname{tr}(\alpha A)=\alpha\operatorname{tr}(A)$. Tính chất
cyclic cho phép quay vòng các thừa số khi tích hợp shape:

$$\operatorname{tr}(AB)=\operatorname{tr}(BA),\qquad
\operatorname{tr}(ABC)=\operatorname{tr}(BCA)=\operatorname{tr}(CAB).$$

Không được đổi thứ tự tùy ý: nói chung $\operatorname{tr}(ABC)$ không bằng
$\operatorname{tr}(ACB)$. Các ma trận vuông trong những biểu thức cyclic cũng
có thể có kích thước khác nhau, miễn các tích đều xác định và kết quả trace
được lấy trên ma trận vuông tương ứng.

Đồng nhất thức Frobenius suy ra trực tiếp:

$$\|A\|_F^2=\sum_{ij}A_{ij}^2
=\operatorname{tr}(A^TA)=\operatorname{tr}(AA^T).$$

Với ma trận đối xứng $A=Q\Lambda Q^T$, tính chất cyclic cho ta
$\operatorname{tr}(A)=\operatorname{tr}(\Lambda)=\sum_i\lambda_i$.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Dùng `np.linalg.norm(X)` mà không xét axis | Kết quả thường là norm của toàn mảng; xác định trục mẫu/đặc trưng rồi đặt `axis`. |
| Nhầm Frobenius norm với spectral norm | Frobenius gộp bình phương các singular value, spectral lấy singular value lớn nhất; so với `ord="fro"` và `ord=2`. |
| Đổi chỗ thừa số trong trace tùy ý | Trace chỉ có tính cyclic, không giao hoán; giữ thứ tự vòng tròn và kiểm tra shape từng tích. |
| Gọi squared $L_2$ là norm | Nó vi phạm tính đồng nhất tuyệt đối bậc 1; thử nhân vector với 2. |
| So sánh độ lớn mà không ghi đơn vị | Đơn vị khác nhau không thể so trực tiếp; ghi đơn vị và quy ước đo trước khi tính norm. |
| Cho rằng $L_1$ và $L_2$ luôn cho thứ tự độ lớn giống nhau | Tính cả hai trên vector cụ thể để kiểm tra. |

## Tự kiểm tra

1. Tính $L_1,L_2,L_3,L_\infty$ của $x=(1,-2,2)^T$.
2. Khi nào $\|x\|_1=\|x\|_2$? Hãy nêu một vector khác 0 đạt dấu bằng.
3. Vì sao squared $L_2$ không thỏa đồng nhất tuyệt đối của norm?
4. Viết $\|A\|_F^2$ bằng trace. Kích thước của $A^TA$ và $AA^T$ là gì?
5. Với $A$ shape $(2,3)$, $B$ shape $(3,4)$, $C$ shape $(4,2)$, những tích cyclic nào có trace xác định?
6. Nếu ma trận đối xứng có eigenvalues $5,2,0$, trace của nó bằng bao nhiêu?
7. Nếu $X$ shape $(N,d)$, NumPy tính chuẩn Euclid mỗi hàng bằng axis nào?

<details>
<summary>Đáp án ngắn</summary>

1. $L_1=5$, $L_2=3$, $L_3=\sqrt[3]{17}$, $L_\infty=2$.
2. Khi có nhiều nhất một phần tử khác 0; ví dụ $(0,3,0)^T$.
3. Nhân vector với 2 làm squared $L_2$ tăng 4 lần, không phải 2 lần.
4. $\operatorname{tr}(A^TA)=\operatorname{tr}(AA^T)$; shape lần lượt $(n,n)$ và $(m,m)$ nếu $A$ là $(m,n)$.
5. $ABC$ là $(2,2)$, $BCA$ là $(3,3)$, $CAB$ là $(4,4)$; ba trace bằng nhau.
6. Trace bằng tổng trị riêng: 7.
7. `axis=1`.

</details>

## Checklist

- [ ] Tôi tính được $L_1,L_2,L_p,L_\infty$ và kiểm tra ba tính chất norm.
- [ ] Tôi phân biệt vector norm, Frobenius norm và spectral norm.
- [ ] Tôi tính được $\|A\|_F^2$ bằng tổng phần tử hoặc trace.
- [ ] Tôi dùng trace cyclic mà không hoán đổi thứ tự tùy ý.
- [ ] Tôi chọn đúng axis và shape khi tính norm một batch.
- [ ] Tôi phân biệt được $L_1$, $L_2$ và squared $L_2$.
- [ ] Tôi dùng trace để tính tổng các trị riêng của ma trận vuông.
