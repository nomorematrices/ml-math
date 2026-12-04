# Bài 03 — Ma trận đơn vị, Ma trận nghịch đảo và Giải hệ tuyến tính

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

Sau bài này, bạn có thể:

- Nhận biết và tạo identity, diagonal, triangular, symmetric và permutation matrix.
- Giải thích nghịch đảo là phép biến đổi “hoàn tác” và nêu đúng điều kiện tồn tại.
- Phân biệt ma trận khả nghịch, suy biến và gần suy biến.
- Giải một hay nhiều hệ tuyến tính bằng `np.linalg.solve` và kiểm tra phần dư.
- Giải thích vì sao không nên tính `inv(A) @ b` chỉ để giải $A\mathbf{x}=\mathbf{b}$.
- Dùng `np.linalg.cond`, `np.linalg.lstsq` và `np.linalg.pinv` đúng ngữ cảnh cơ bản.
- Chọn cấu trúc ma trận phù hợp khi tạo, sắp xếp và giải hệ tuyến tính.

## 1. Ma trận đơn vị: phần tử trung hòa của phép nhân

Ma trận đơn vị cấp $n$ là ma trận vuông có số 1 trên đường chéo chính và 0 ở nơi khác:

$$
I_n=
\begin{bmatrix}
1&0&\cdots&0\\
0&1&\cdots&0\\
\vdots&\vdots&\ddots&\vdots\\
0&0&\cdots&1
\end{bmatrix}.
$$

Với $A\in\mathbb{R}^{m\times n}$:

$$
I_mA=A,
\qquad
AI_n=A.
$$

Kích thước của hai ma trận đơn vị không nhất thiết giống nhau. Ở bên trái cần $I_m$ để giữ
nguyên $m$ hàng; ở bên phải cần $I_n$ để giữ nguyên $n$ cột.

```python
A = np.arange(6).reshape(2, 3)
left_identity = np.eye(2)
right_identity = np.eye(3)

np.testing.assert_allclose(left_identity @ A, A)
np.testing.assert_allclose(A @ right_identity, A)
```

Trong tính toán số, cộng một lượng nhỏ vào đường chéo có thể giúp hệ gần suy biến ổn định hơn; đây là một thay đổi của bài toán và cần được ghi rõ.

## 2. Nghịch đảo: phép biến đổi hoàn tác

Với ma trận vuông $A\in\mathbb{R}^{n\times n}$, nếu tồn tại $A^{-1}$ sao cho

$$
AA^{-1}=A^{-1}A=I_n,
$$

thì $A$ được gọi là **khả nghịch**. Có thể hiểu $A$ thực hiện một phép biến đổi tuyến tính,
còn $A^{-1}$ hoàn tác phép biến đổi đó:

$$
\mathbf{y}=A\mathbf{x}
\quad\Longrightarrow\quad
\mathbf{x}=A^{-1}\mathbf{y}.
$$

Không phải ma trận vuông nào cũng khả nghịch. Ma trận không có nghịch đảo gọi là **suy
biến** (singular). Một ma trận không vuông không có nghịch đảo hai phía theo định nghĩa
thông thường, dù có thể có giả nghịch đảo ở Phần 11.

### 2.1. Nghịch đảo của ma trận $2\times2$

Với

$$
A=\begin{bmatrix}a&b\\c&d\end{bmatrix},
$$

nếu $ad-bc\ne0$ thì

$$
A^{-1}=\frac{1}{ad-bc}
\begin{bmatrix}
d&-b\\-c&a
\end{bmatrix}.
$$

Đại lượng $ad-bc$ là định thức, sẽ được học kỹ ở Bài 04. Ở đây chỉ cần ghi nhớ: nếu nó
bằng 0, công thức phải chia cho 0 và nghịch đảo không tồn tại.

Ví dụ:

$$
A=\begin{bmatrix}2&1\\1&1\end{bmatrix},
\qquad
A^{-1}=\begin{bmatrix}1&-1\\-1&2\end{bmatrix}.
$$

Khi kiểm tra bằng số thực dấu phẩy động, dùng so sánh gần đúng:

```python
A_inv = np.linalg.inv(A)
np.testing.assert_allclose(A @ A_inv, np.eye(A.shape[0]))
```

Không nên kiểm tra bằng `(A @ A_inv == I).all()` vì sai số làm tròn có thể khiến các giá trị
đáng lẽ bằng 0 lại thành một số rất nhỏ.

## 3. Các tính chất quan trọng của nghịch đảo

Với các ma trận vuông khả nghịch, có cùng kích thước:

$$
(A^{-1})^{-1}=A,
\qquad
(A^T)^{-1}=(A^{-1})^T,
$$

$$
(AB)^{-1}=B^{-1}A^{-1}.
$$

Thứ tự bị đảo vì muốn hoàn tác $AB$ phải hoàn tác phép biến đổi tác động sau cùng trước:

$$
(AB)(B^{-1}A^{-1})
=A(BB^{-1})A^{-1}
=I.
$$

Nói chung:

$$
(A+B)^{-1}\ne A^{-1}+B^{-1}.
$$

Không được “phân phối” phép nghịch đảo qua phép cộng.

## 4. Giải hệ tuyến tính: dùng `solve`, không tạo nghịch đảo

Xét hệ:

$$
A\mathbf{x}=\mathbf{b},
$$

với $A\in\mathbb{R}^{n\times n}$ và $\mathbf{b}\in\mathbb{R}^n$. Nếu $A$ khả nghịch,
nghiệm duy nhất về mặt toán học là

$$
\mathbf{x}=A^{-1}\mathbf{b}.
$$

Trong code, nên viết:

```python
x = np.linalg.solve(A, b)
```

thay vì:

```python
x = np.linalg.inv(A) @ b
```

`solve` thể hiện đúng ý định, thường nhanh hơn và tránh tạo toàn bộ nghịch đảo không cần
thiết. Nghịch đảo tường minh còn thêm sai số làm tròn trước bước nhân với $b$.

Luồng shape:

```text
A: (n, n)
b: (n,)
x: (n,)
```

Nếu có $k$ vế phải, xếp chúng thành các cột của $B\in\mathbb{R}^{n\times k}$:

```text
A: (n, n)
B: (n, k)
X = solve(A, B): (n, k)
```

Mỗi cột của $X$ là nghiệm ứng với cột cùng vị trí trong $B$.

### Kiểm tra nghiệm bằng phần dư

Phần dư của nghiệm $\hat{\mathbf{x}}$ là:

$$
\mathbf{r}=A\hat{\mathbf{x}}-\mathbf{b}.
$$

Với một hệ được giải chính xác về mặt số học, $\|\mathbf{r}\|_2$ phải rất nhỏ:

```python
residual = A @ x - b
assert np.linalg.norm(residual) < 1e-10
```

Phần dư nhỏ xác nhận nghiệm thỏa hệ đã cho; nó không tự động bảo đảm bài toán có độ điều
kiện tốt.

## 5. Một vài ma trận thường gặp

Các cấu trúc này giúp chọn phép tính phù hợp; QR và Cholesky sẽ được học sâu hơn ở Bài 07 và Bài 11.

| Loại | Dấu hiệu | Ví dụ NumPy |
|---|---|---|
| Chéo | Chỉ đường chéo khác 0 | Scale từng tọa độ; `np.diag(v)`. |
| Tam giác | Một nửa ma trận bằng 0 | Giải hệ sau phân rã; `np.triu(A)`, `np.tril(A)`. |
| Đối xứng | $S=S^T$ | Gram, covariance; kiểm tra bằng `np.allclose`. |
| Hoán vị | Mỗi hàng/cột có một số 1 | Đổi thứ tự hàng/cột; dùng indexing hoặc `np.eye(n)[p]`. |

Không cần tạo ma trận chéo hoặc hoán vị dày đặc nếu nhân/chọn hàng trực tiếp
đã rõ nghĩa và tiết kiệm hơn.

## 6. Suy biến và hệ không có nghiệm duy nhất

Nếu các hàng hoặc cột của $A$ phụ thuộc tuyến tính, $A$ suy biến. Ví dụ:

$$
A=
\begin{bmatrix}
1&2\\2&4
\end{bmatrix}.
$$

Hàng thứ hai bằng hai lần hàng thứ nhất, nên hai phương trình không cung cấp hai ràng buộc
độc lập.

- Với $\mathbf{b}=[3,6]^T$, hệ có vô số nghiệm.
- Với $\mathbf{b}=[3,7]^T$, hệ vô nghiệm vì hai phương trình mâu thuẫn.

Trong cả hai trường hợp, `np.linalg.solve(A, b)` thường báo `LinAlgError: Singular matrix`.
Thông báo này không cho biết hệ thuộc trường hợp vô số nghiệm hay vô nghiệm; muốn phân tích
sâu hơn cần dùng rank hoặc least squares.

## 7. Ma trận gần suy biến và độ điều kiện

Một ma trận có thể khả nghịch về mặt toán học nhưng rất nhạy với sai số dữ liệu. Số điều
kiện đo mức khuếch đại sai số tương đối trong trường hợp xấu nhất:

```python
kappa = np.linalg.cond(A)
```

- $\kappa(A)\ge1$ với norm 2;
- gần 1 thường là điều kiện tốt;
- rất lớn nghĩa là bài toán nhạy;
- `inf` thường báo hiệu suy biến theo độ chính xác đang dùng.

Ví dụ:

$$
A_\varepsilon=
\begin{bmatrix}
1&1\\1&1+\varepsilon
\end{bmatrix}.
$$

Khi $\varepsilon$ rất nhỏ, hai hàng gần trùng nhau. Một thay đổi rất nhỏ trong $b$ có thể
làm nghiệm thay đổi lớn dù phần dư vẫn nhỏ. Vì vậy:

> “Giải được” không đồng nghĩa với “nghiệm ổn định”.

Không có một ngưỡng condition number đúng cho mọi bài toán; phải xét `dtype`, độ nhiễu và
độ chính xác ứng dụng cần.

## 8. Least squares và giả nghịch đảo

Với $A\in\mathbb{R}^{m\times n}$ không vuông hoặc hệ không có nghiệm chính xác, ta thường
tìm nghiệm least squares:

$$
\hat{\mathbf{x}}
=\arg\min_{\mathbf{x}}\|A\mathbf{x}-\mathbf{b}\|_2^2.
$$

NumPy cung cấp:

```python
x_lstsq, residuals, rank, singular_values = np.linalg.lstsq(A, b, rcond=None)
```

Giả nghịch đảo Moore–Penrose $A^+$ mở rộng ý tưởng nghịch đảo cho ma trận chữ nhật hoặc suy
biến:

```python
x_pinv = np.linalg.pinv(A) @ b
```

Với một bài toán least squares thông thường, nên ưu tiên `lstsq(A, b)` vì nó nói rõ mục đích
và không cần tạo toàn bộ giả nghịch đảo. `pinv` hữu ích khi thật sự cần toán tử giả nghịch
đảo hoặc cần áp dụng nó cho nhiều bước sau.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Tính nghịch đảo chỉ để giải hệ | Dùng `np.linalg.solve(A, b)` thay cho `np.linalg.inv(A) @ b`. |
| So sánh số thực bằng `==` | Dùng `np.allclose` hoặc `np.testing.assert_allclose` cho các đẳng thức gần đúng. |
| Cho rằng mọi ma trận vuông đều khả nghịch | Kiểm tra phụ thuộc tuyến tính hoặc hạng; ma trận vuông suy biến không có nghịch đảo. |
| Dùng `det(A) == 0` để chẩn đoán ổn định số | Xét hạng, condition number và phần dư; determinant không phải phép kiểm tra số đáng tin cậy. |
| Xem phần dư nhỏ là bảo đảm nghiệm ổn định | Kiểm tra condition number vì ma trận gần suy biến vẫn có thể khuếch đại nhiễu. |
| Hoán vị hàng mà không giữ nguyên các đại lượng cùng mẫu | Áp dụng cùng một permutation cho toàn bộ cột gắn với mỗi quan sát. |
| Tạo ma trận chéo hoặc hoán vị lớn không cần thiết | Dùng broadcasting để scale và indexing để hoán vị khi không cần ma trận tường minh. |

## Quy trình giải và kiểm tra một hệ tuyến tính

1. Ghi shape và ý nghĩa của $A$, $b$ và nghiệm cần tìm.
2. Nếu $A$ vuông và kỳ vọng khả nghịch, dùng `np.linalg.solve`.
3. Nếu $A$ chữ nhật hoặc cần nghiệm xấp xỉ, dùng `np.linalg.lstsq`.
4. Kiểm tra `np.isfinite` trên dữ liệu đầu vào.
5. Tính phần dư $A\hat{x}-b$ và norm của nó.
6. Nếu nghiệm bất thường, xem `np.linalg.cond(A)` và kiểm tra các cột phụ thuộc hoặc gần phụ thuộc.

## Tự kiểm tra

1. Với $A\in\mathbb{R}^{4\times7}$, cần ma trận đơn vị kích thước nào ở bên trái và bên phải?
2. Ma trận vuông có hai hàng giống nhau có thể khả nghịch không? Vì sao?
3. Vì sao `solve(A, b)` thường tốt hơn `inv(A) @ b`?
4. Shape của nghiệm khi `A.shape == (5, 5)` và `B.shape == (5, 3)` là gì?
5. Tại sao $(AB)^{-1}=B^{-1}A^{-1}$ phải đảo thứ tự?
6. Nhân ma trận chéo bên phải của `X(N, d)` có tác dụng gì lên các cột?
7. `P @ A` và `A @ P` lần lượt hoán vị gì?
8. Ma trận đối xứng có nhất thiết khả nghịch không? Cho một phản ví dụ.
9. Phần dư rất nhỏ có đủ để kết luận nghiệm ổn định không?
10. Khi nào nên chuyển từ `solve` sang `lstsq`?
11. `np.linalg.pinv(A) @ b` khác `np.linalg.inv(A) @ b` về phạm vi áp dụng như thế nào?
12. Khi hoán vị các hàng của một bảng nhiều cột, vì sao phải dùng cùng một permutation cho mọi cột?


<details>
<summary>Đáp án ngắn</summary>

1. Bên trái cần $I_4$; bên phải cần $I_7$.
2. Không. Hai hàng giống nhau làm các hàng phụ thuộc nên ma trận suy biến.
3. `solve` tránh tạo nghịch đảo tường minh, nhờ đó giảm chi phí và sai số tính toán phụ thêm.
4. `(5, 3)`.
5. Thứ tự đảo vì $(AB)(B^{-1}A^{-1})=I$.
6. Nó scale từng cột của $X$ theo phần tử đường chéo tương ứng.
7. `P @ A` hoán vị hàng; `A @ P` hoán vị cột theo thứ tự do `P` xác định.
8. Không. Ví dụ $\operatorname{diag}(1,0)$ đối xứng nhưng suy biến.
9. Không; residual nhỏ đo mức thỏa phương trình, còn condition number phản ánh độ nhạy của nghiệm.
10. Khi hệ không vuông, cần nghiệm least-squares, hoặc khi hệ suy biến/không nhất quán cần nghiệm xấp xỉ phù hợp.
11. Pseudoinverse áp dụng cho ma trận chữ nhật/suy biến và cho nghiệm norm nhỏ nhất; inverse chỉ tồn tại với ma trận vuông không suy biến.
12. Mỗi hàng là một quan sát; dùng cùng permutation để các giá trị cùng quan sát vẫn đi cùng nhau.

</details>

## Checklist

- [ ] Tôi tạo đúng identity và chọn đúng kích thước khi nhân bên trái/bên phải.
- [ ] Tôi giải thích được nghịch đảo như một phép biến đổi hoàn tác.
- [ ] Tôi kiểm tra $AA^{-1}\approx I$ bằng so sánh gần đúng.
- [ ] Tôi dùng `solve` thay cho nghịch đảo tường minh khi giải hệ vuông.
- [ ] Tôi giải được nhiều vế phải trong một lần gọi `solve`.
- [ ] Tôi nhận biết diagonal, triangular, symmetric và permutation matrix.
- [ ] Tôi phân biệt được suy biến với gần suy biến.
- [ ] Tôi tính và diễn giải được residual norm và condition number.
- [ ] Tôi biết khi nào dùng `lstsq` hoặc `pinv`.
