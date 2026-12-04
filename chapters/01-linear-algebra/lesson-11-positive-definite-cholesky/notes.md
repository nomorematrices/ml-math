# Bài 11 — Ma trận xác định dương và Cholesky

Bài 09 dùng trị riêng để hiểu một phép biến đổi. Ở đây ta dùng cùng phổ để
trả lời câu hỏi: quadratic form có dương theo mọi hướng không? Tính chất đó
quyết định nghiệm của hàm bậc hai và khả năng phân tích Cholesky.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Phân biệt ma trận xác định dương (PD), nửa xác định dương (PSD) và indefinite.
- Dùng quadratic form, eigenvalues và rank để phân loại ma trận đối xứng.
- Giải thích vì sao Gram matrix là PSD, và khi nào nó là PD.
- Tái tạo ma trận từ Cholesky và giải hệ bằng hai phép thế tam giác.
- Tính log-determinant từ factor Cholesky.
- Phân biệt thêm một lượng dương trên đường chéo với thay đổi ma trận tùy ý.

## 1. Quadratic form đo độ cong

Với ma trận đối xứng thực $A\in\mathbb R^{d\times d}$, quadratic form tại
$x$ là số

$$q(x)=x^TAx.$$

Ma trận **xác định dương** (*positive definite*, PD) nếu
$x^TAx>0$ với mọi $x\ne0$. Nó **nửa xác định dương** (*positive
semidefinite*, PSD) nếu $x^TAx\ge0$ với mọi $x$. Nếu có hướng cho kết quả
dương và hướng khác cho kết quả âm thì ma trận **indefinite**.

Với $A=\begin{bmatrix}2&0\\0&1\end{bmatrix}$, ta có
$q(x)=2x_1^2+x_2^2$: mọi hướng khác 0 đều cho giá trị dương. Với
$A=\operatorname{diag}(2,0)$, vector $(0,1)^T$ cho $q(x)=0$ nên ma trận
chỉ PSD. Với $A=\operatorname{diag}(2,-1)$, hai trục cho dấu trái ngược;
hàm có cả vùng cong lên và cong xuống.

Nếu $A$ là Hessian của hàm bậc hai $f(w)=\tfrac12w^TAw-b^Tw$, thì PD
nghĩa là hàm cong lên theo mọi hướng và có một cực tiểu toàn cục duy nhất.
PSD chỉ bảo đảm không cong xuống; có thể tồn tại cả một tập nghiệm cực tiểu.

## 2. Đọc tính xác định dương bằng eigenvalues

Theo định lý phổ, ma trận đối xứng có phân rã
$A=Q\Lambda Q^T$ với $Q$ trực giao. Đặt $z=Q^Tx$:

$$x^TAx=z^T\Lambda z=\sum_{j=1}^{d}\lambda_jz_j^2.$$

Do đó, với ma trận đối xứng thực:

| Điều kiện trên eigenvalues | Tính chất | Ý nghĩa với $q(x)$ |
|---|---|---|
| Mọi $\lambda_j>0$ | PD | Dương trên mọi hướng khác 0 |
| Mọi $\lambda_j\ge0$, có ít nhất một số 0 | PSD, không PD | Không âm nhưng có hướng phẳng |
| Có cả trị riêng dương lẫn âm | Indefinite | Có hướng cong lên và hướng cong xuống |
| Mọi $\lambda_j<0$ | Negative definite | Cong xuống trên mọi hướng khác 0 |

Các trị riêng của ma trận đối xứng không nhất thiết phải tính bằng tay:
`np.linalg.eigvalsh(A)` trả về chúng theo thứ tự tăng dần. Nên kiểm tra
$A\approx A^T$ trước. Khi kết quả rất gần 0, dấu của một trị riêng có thể
phụ thuộc vào sai số dấu phẩy động; cần xét thang đo và tolerance thay vì
so sánh chính xác với 0.

Với ma trận $2\times2$ đối xứng
$A=\begin{bmatrix}a&b\\b&c\end{bmatrix}$, điều kiện PD tương đương
$a>0$ và $ac-b^2>0$. Đây là trường hợp nhỏ của tiêu chuẩn Sylvester: mọi
định thức con chính đầu đều dương. Riêng `det(A) > 0` không đủ để kết luận
PD; chẳng hạn $-I_2$ có định thức dương nhưng hai trị riêng âm. Định thức
dương chỉ nói rằng ma trận không suy biến khi kết hợp với các điều kiện khác.

## 3. Gram matrix là PSD

Cho $X\in\mathbb R^{n\times d}$. Gram matrix là $G=X^TX$. Với mọi $v$,

$$v^TGv=v^TX^TXv=\|Xv\|_2^2\ge0,$$

nên $G$ luôn PSD. Nó PD khi và chỉ khi $X$ có đủ hạng cột, tức
$\operatorname{rank}(X)=d$. Nếu một đặc trưng là tổ hợp tuyến tính của các
cột khác, có một hướng $v\ne0$ sao cho $Xv=0$ và khi đó $v^TGv=0$.

Với ma trận đối xứng PSD $C$, thêm $\lambda I$ với $\lambda>0$ làm mọi trị
riêng dịch lên $\lambda$, nên $C+\lambda I$ là PD. Với ma trận đối xứng bất
kỳ, cần chọn $\lambda>-\lambda_{\min}(C)$ để ma trận sau khi dịch là PD.

## 4. Cholesky: phân rã ma trận PD

Nếu $A$ đối xứng PD thì tồn tại duy nhất ma trận tam giác dưới $L$ có đường
chéo dương sao cho

$$A=LL^T.$$

Ví dụ

$$
A=\begin{bmatrix}4&2\\2&3\end{bmatrix},\qquad
L=\begin{bmatrix}2&0\\1&\sqrt2\end{bmatrix},\qquad LL^T=A.
$$

Cholesky chỉ phân rã một nửa ma trận đối xứng và thường rẻ hơn các phân rã
tổng quát. Trong NumPy, `L = np.linalg.cholesky(A)` mặc định trả về tam giác
dưới và dùng phần tam giác đó; hàm không xác nhận toàn ma trận có đối xứng
hay không. Hãy kiểm tra `np.allclose(A, A.T)` trước khi phân rã. Với số phức,
công thức dùng chuyển vị liên hợp $L^H$ thay cho $L^T$.

Cholesky đòi hỏi ma trận đối xứng PD. Ma trận PSD suy biến như
$\operatorname{diag}(1,0)$ không có factor Cholesky chuẩn với đường chéo
dương; ma trận indefinite cũng không dùng được phân rã này.

## 5. Giải hệ bằng hai phép thế tam giác

Muốn giải $Ax=b$, thay $A=LL^T$ và lần lượt giải

$$Ly=b,\qquad L^Tx=y.$$

Trong NumPy, dùng `np.linalg.solve` cho từng hệ tam giác; không tạo
$A^{-1}$. Với nhiều vế phải xếp theo cột của $B$, cùng hai lời gọi solve
giải $AX=B$:

```python
L = np.linalg.cholesky(A) # A: (d, d), L: (d, d)
y = np.linalg.solve(L, B) # B: (d, k), y: (d, k)
X = np.linalg.solve(L.T, y) # X: (d, k)
residual = A @ X - B
```

Factor $L$ có thể tái sử dụng khi giải nhiều hệ với cùng $A$. Kiểm tra phần
dư $\|AX-B\|$; nếu cần đánh giá độ nhạy nghiệm, xem thêm
`np.linalg.cond(A)`. Cholesky thành công không đảm bảo hệ được điều kiện tốt.

## 6. Log-determinant qua Cholesky

Từ $A=LL^T$ suy ra

$$\det(A)=\det(L)^2=\left(\prod_iL_{ii}\right)^2,\qquad
\log\det(A)=2\sum_i\log L_{ii}.$$

Với ma trận lớn hoặc trị số rất nhỏ/lớn, tính log-determinant từ đường chéo
của $L$ thường an toàn hơn tính `np.linalg.det(A)` rồi lấy log.



## 7. Quy trình làm việc với ma trận xác định dương

1. Xác nhận shape vuông và đối xứng; không âm thầm ép một ma trận sai dữ liệu
 thành đối xứng.
2. Kiểm tra eigenvalues hoặc cấu trúc Gram trước khi gọi Cholesky.
3. Dùng `np.linalg.cholesky`, tái tạo $LL^T$ và kiểm tra phần dư.
4. Giải bằng hai lần `solve`, không dùng inverse tường minh.
5. Nếu ma trận chỉ PSD hoặc gần suy biến, kiểm tra rank/condition number rồi
 cân nhắc một diagonal shift có độ lớn được giải thích rõ.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| `cholesky` báo ma trận không xác định dương | Ma trận có thể indefinite, PSD suy biến hoặc không đối xứng; kiểm tra đối xứng, eigenvalues và rank. |
| Cholesky chạy nhưng nghiệm nhạy | Condition number có thể lớn dù ma trận PD; xem residual và độ nhạy khi đổi dữ liệu. |
| Eigenvalue hiện là $-10^{-14}$ | Có thể là sai số làm tròn trên ma trận PSD; chọn tolerance theo scale thay vì xét dấu máy móc. |
| Thêm diagonal shift quá lớn | So sánh nghiệm và residual trước/sau shift để tránh biến sai số nhỏ thành thay đổi lớn của bài toán. |
| Dùng `det(A) > 0` làm kiểm tra PD | Định thức dương chưa đảm bảo mọi eigenvalue dương; kiểm tra đối xứng cùng eigenvalues, tiêu chuẩn Sylvester hoặc Cholesky. |


## Tự kiểm tra

1. Vì sao $X^TX$ PSD ngay cả khi $X$ không vuông?
2. Điều kiện nào khiến $X^TX$ PD? Điều gì xảy ra nếu hai cột của $X$ trùng nhau?
3. Ma trận $\operatorname{diag}(3,0)$ thuộc loại nào? Nó có Cholesky chuẩn không?
4. Ma trận $-I_2$ có định thức dương. Vì sao nó không PD?
5. Nếu $A=LL^T$, viết hai hệ tam giác cần giải để tìm $x$ từ $Ax=b$.
6. Vì sao $C+\lambda I$ PD khi $C$ PSD và $\lambda>0$?
7. Khi nào Cholesky thành công nhưng nghiệm vẫn có thể không đáng tin?

<details>
<summary>Đáp án ngắn</summary>

1. $v^TX^TXv=\|Xv\|^2\ge0$ với mọi $v$.
2. $X$ phải có hạng cột đầy đủ. Nếu hai cột trùng nhau thì tồn tại hướng khác 0 trong kernel của $X$.
3. PSD nhưng không PD; trị riêng 0 làm ma trận suy biến nên Cholesky chuẩn thất bại.
4. Hai eigenvalues đều âm; định thức chỉ là tích eigenvalues nên tích dương không cho biết từng số dương.
5. Giải $Ly=b$ rồi $L^Tx=y$.
6. Eigenvalues mới là $\lambda_j(C)+\lambda>0$.
7. Khi ma trận PD nhưng condition number lớn; làm tròn có thể khuếch đại sai số trong nghiệm.

</details>

## Checklist

- [ ] Tôi phân biệt PD, PSD và indefinite bằng quadratic form hoặc eigenvalues.
- [ ] Tôi chứng minh được Gram matrix là PSD và nêu điều kiện để nó PD.
- [ ] Tôi giải thích vì sao determinant dương chưa đủ để kết luận PD.
- [ ] Tôi tái tạo ma trận bằng $LL^T$ và kiểm tra residual của phép giải.
- [ ] Tôi dùng hai lần solve thay cho inverse tường minh.
- [ ] Tôi tính log-determinant từ factor Cholesky.
- [ ] Tôi phân biệt được diagonal shift dùng để xử lý trị riêng không dương với việc sửa ma trận tùy ý.
