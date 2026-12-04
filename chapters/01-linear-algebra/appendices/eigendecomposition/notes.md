# Phụ lục — Chéo hóa ma trận

Bài 09 tìm từng cặp riêng $Av_j=\lambda_jv_j$. Nếu gom đủ $n$ vector riêng
độc lập của một ma trận $n\times n$ thành một cơ sở, phép biến đổi có dạng gì
trong hệ tọa độ đó? Câu trả lời cho phép tính lũy thừa ma trận bằng cách chỉ
nâng từng trị riêng lên lũy thừa.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Viết các phương trình riêng theo cột thành $AV=V\Lambda$ và suy ra phép chéo hóa.
- Giải thích chéo hóa như đổi sang tọa độ riêng, co giãn từng tọa độ rồi đổi lại.
- Tính và kiểm tra $A^k$ bằng eigendecomposition khi có đủ vector riêng độc lập.
- Phân biệt điều kiện chéo hóa với định lý phổ cho ma trận đối xứng.
- Nhận ra ma trận defective và hiểu vì sao eigenvalues lặp chưa đủ kết luận.
- Đọc phổ để phân tích một hệ trạng thái lặp và kiểm tra sai số số học bằng NumPy.

## 1. Ghép eigenpairs thành một cơ sở

Giả sử $A\in\mathbb R^{n\times n}$ có $n$ vector riêng độc lập tuyến tính
$v_1,\ldots,v_n$, với $Av_j=\lambda_jv_j$. Đặt các vector riêng theo cột
của $V$ và đặt trị riêng tương ứng lên đường chéo của $\Lambda$:

$$
V=[v_1\;\cdots\;v_n],\qquad
\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_n).
$$

Nhân từng cột cho ta

$$AV=[Av_1\;\cdots\;Av_n]=[\lambda_1v_1\;\cdots\;\lambda_nv_n]=V\Lambda.$$

Các cột của $V$ độc lập nên $V$ khả nghịch. Nhân bên phải với $V^{-1}$ được

$$A=V\Lambda V^{-1}.$$

Đây là **chéo hóa** (*diagonalization*). Thứ tự cột trong $V$ phải luôn khớp
với thứ tự trị riêng trên đường chéo $\Lambda$. Mỗi cột có thể nhân với một
hằng số khác 0 mà vẫn là vector riêng, nên bản thân $V$ không duy nhất.

Ví dụ

$$
A=\begin{bmatrix}4&1\\2&3\end{bmatrix},\quad
v_1=\begin{bmatrix}1\\1\end{bmatrix},\quad
v_2=\begin{bmatrix}1\\-2\end{bmatrix},\quad
\lambda_1=5,\quad\lambda_2=2.
$$

$$
V=\begin{bmatrix}1&1\\1&-2\end{bmatrix},\qquad
\Lambda=\begin{bmatrix}5&0\\0&2\end{bmatrix},\qquad
V^{-1}=\begin{bmatrix}2/3&1/3\\1/3&-1/3\end{bmatrix}.
$$

Hai hướng riêng không vuông góc, nhưng độc lập. Thay vào công thức vẫn thu
được $A=V\Lambda V^{-1}$. Ví dụ này tách hai khái niệm: **chéo hóa được**
không đồng nghĩa với **đối xứng** hay **có cơ sở riêng trực chuẩn**.

## 2. Chéo hóa là đổi tọa độ

Mọi vector $x$ có thể viết duy nhất dưới dạng $x=Vc$, trong đó $c=V^{-1}x$
là tọa độ của $x$ theo cơ sở gồm các cột của $V$. Khi tác động lên $x$,

$$Ax=AVc=V\Lambda c.$$

Vì vậy có thể đọc thao tác theo ba bước:

1. Đổi tọa độ: $c=V^{-1}x$.
2. Co giãn từng trục riêng: $c'=\Lambda c$.
3. Đổi về hệ ban đầu: $Ax=Vc'$.

Trong ví dụ trên, nếu $x=(2,1)^T$ thì $c=(5/3,1/3)^T$. Ma trận giữ nguyên
hai hướng riêng và nhân tọa độ theo hướng thứ nhất với 5, theo hướng thứ hai
với 2. Dựng lại cho $Ax=(9,7)^T$.

Khi $V$ không trực giao, $V^{-1}$ nói chung **không bằng** $V^T$. Nếu các
cột gần phụ thuộc, tọa độ theo cơ sở riêng có thể rất nhạy với sai số nhỏ.
Số điều kiện `np.linalg.cond(V)` giúp nhận ra trường hợp đó.

## 3. Ma trận đối xứng có dạng đặc biệt

Định lý phổ đảm bảo rằng với ma trận đối xứng thực $A=A^T$, tồn tại một cơ
sở riêng trực chuẩn. Khi ấy

$$A=Q\Lambda Q^T,\qquad Q^TQ=I,\qquad Q^{-1}=Q^T.$$

Các trị riêng đều thực. Nếu một trị riêng lặp, ta vẫn chọn được các trục
trực chuẩn bên trong không gian riêng đó. Đây là trường hợp ổn định, dễ diễn
giải hơn dạng tổng quát $V\Lambda V^{-1}$.

Trong NumPy, `np.linalg.eigh(A)` dành cho ma trận đối xứng (hoặc Hermitian)
và trả về các trị riêng theo thứ tự tăng dần, cùng vector riêng tương ứng
trong các cột. Hàm này dùng một tam giác của đầu vào; hãy xác nhận ma trận
thật sự đối xứng thay vì dựa vào `eigh` để phát hiện dữ liệu nhập sai.
Với ma trận vuông tổng quát, `np.linalg.eig(A)` có thể trả về trị riêng và
vector riêng phức; thứ tự kết quả không được đảm bảo.

Chéo hóa cũng khác với SVD. Eigendecomposition dùng các vector riêng của
một ma trận vuông và có thể không tồn tại trên $\mathbb R$. SVD
$A=U\Sigma W^T$ áp dụng cho cả ma trận chữ nhật; hai phía dùng hai hệ vector
khác nhau. Với ma trận đối xứng nửa xác định dương, các hướng riêng của Bài 09 đồng thời
là các hướng phải của SVD.

## 4. Khi nào chéo hóa được?

Một ma trận $n\times n$ chéo hóa được khi và chỉ khi nó có $n$ vector riêng
độc lập tuyến tính. Nếu có $n$ trị riêng phân biệt thì điều kiện này tự động
đúng. Trị riêng lặp không tự cho biết câu trả lời: cần xét số chiều của từng
không gian riêng.

Hai ma trận sau đều có trị riêng 2 với bội đại số 2:

$$
2I=\begin{bmatrix}2&0\\0&2\end{bmatrix},\qquad
J=\begin{bmatrix}2&1\\0&2\end{bmatrix}.
$$

Với $2I$, mọi vector khác 0 là vector riêng nên có thể chọn hai hướng độc
lập. Với $J$, phương trình $(J-2I)v=0$ buộc $v_2=0$, chỉ còn một hướng
độc lập. Ma trận $J$ là **defective** và không thể viết thành
$V\Lambda V^{-1}$.

Vẫn có thể tính lũy thừa của ví dụ này trực tiếp. Viết $J=2I+N$ với
$N^2=0$, khai triển nhị thức cho

$$J^k=\begin{bmatrix}2^k&k2^{k-1}\\0&2^k\end{bmatrix},\qquad k\ge1.$$

Thừa số $k$ minh họa vì sao khi có block Jordan, chỉ nhìn các trị riêng có
thể bỏ sót cách các thành phần biến đổi. Ma trận thực có trị riêng phức có
thể chéo hóa trên $\mathbb C$ nếu có đủ vector riêng phức, nhưng không nhất
thiết có một cơ sở riêng thực.

## 5. Dùng chéo hóa để tính lũy thừa

Nếu $A=V\Lambda V^{-1}$ thì các thừa số giữa triệt tiêu:

$$A^k=(V\Lambda V^{-1})^k=V\Lambda^kV^{-1},\qquad
\Lambda^k=\operatorname{diag}(\lambda_1^k,\ldots,\lambda_n^k).$$

Với $k<0$, công thức chỉ dùng được nếu $A$ khả nghịch, tức mọi trị riêng đều khác 0.

Thay vì nhân một ma trận dày $k-1$ lần, ta lũy thừa từng trị riêng. Với
$x_t=A^t x_0$, nếu $c_0=V^{-1}x_0$ thì

$$x_t=V\Lambda^t c_0
=\sum_{j=1}^n c_{0,j}\lambda_j^t v_j.$$

Mỗi mode riêng tiến hóa độc lập trong tọa độ $c_0$:

| Trị riêng thực | Tác động sau mỗi bước | Xu hướng khi lặp |
|---|---|---|
| $0<\lambda<1$ | Giữ chiều, co lại | Mode tắt dần |
| $-1<\lambda<0$ | Đổi dấu và co lại | Mode luân phiên rồi tắt dần |
| $\lambda>1$ hoặc $\lambda<-1$ | Tăng độ lớn | Mode tăng; dấu có thể luân phiên |
| $\lambda=1$ hoặc $\lambda=-1$ | Giữ độ lớn | Mode giữ nguyên hoặc luân phiên |
| $\lambda=0$ | Bị xóa ở bước kế tiếp | Thành phần đó biến mất |

Bán kính phổ $\rho(A)=\max_j|\lambda_j|$ cho biết hành vi tiệm cận của
$A^t$ trong trường hợp chéo hóa được: nhỏ hơn 1 thì mọi mode giảm về 0; lớn
hơn 1 thì có mode tăng nếu trạng thái ban đầu chứa thành phần theo hướng đó.
Với ma trận defective, các thừa số đa thức như $k$ trong mục trước cũng
tham gia. Với ma trận không chuẩn, chuẩn của trạng thái có thể tăng tạm thời
ngay cả khi mọi trị riêng nằm trong đường tròn đơn vị.

Trong NumPy, `np.linalg.matrix_power(A, k)` là cách trực tiếp để tính lũy
thừa nguyên. Dùng công thức eigendecomposition giúp hiểu cơ chế và hữu ích
khi phân tích nhiều bước trên cùng một ma trận, nhưng không mặc nhiên chính
xác hơn phép nhân trực tiếp. Với một ma trận nhỏ, ta có thể minh họa bằng
`V @ np.diag(values**k) @ np.linalg.inv(V)`; trong code số học cần quan sát
độ dư tái tạo và `cond(V)`. Không dùng công thức này khi $V$ gần suy biến.

## 6. Quy trình kiểm tra bằng NumPy

1. Ghi rõ $A$ vuông và chọn `eigh` chỉ sau khi xác nhận đối xứng; nếu không,
 dùng `eig`.
2. Đặt mỗi vector riêng theo một cột. Kiểm tra `A @ V` với `V * values`;
 broadcasting ở đây nhân trị riêng thứ $j$ vào cột thứ $j$.
3. Kiểm tra $A\approx V\Lambda V^{-1}$ và `np.linalg.cond(V)`. Với `eigh`,
 kiểm tra thêm $Q^TQ\approx I$.
4. So sánh $A^k$ trực tiếp và qua phân rã với `np.testing.assert_allclose`.
 Chú ý độ lớn của lũy thừa và dtype nếu trị riêng phức.
5. Nếu trị riêng lặp, xét rank của ma trận vector riêng hoặc nullity của
 $A-\lambda I$; không kết luận chỉ từ danh sách trị riêng.

## Lỗi thường gặp

| Lỗi | Vì sao sai | Cách kiểm tra |
|---|---|---|
| Xếp trị riêng nhưng quên xếp các cột tương ứng | $AV=V\Lambda$ không còn đúng | Tính phần dư theo từng cột sau khi sắp xếp. |
| Dùng $V^T$ thay cho $V^{-1}$ | Chỉ đúng khi $V$ trực giao | Kiểm tra $V^TV=I$ trước khi thay. |
| Cho rằng eigenvalue lặp luôn làm ma trận defective | Không gian riêng có thể đủ chiều, như $2I$ | Tính số vector riêng độc lập. |
| Cho rằng ma trận nào cũng chéo hóa được trên số thực | Một số ma trận có trị riêng phức hoặc thiếu vector riêng | Kiểm tra trị riêng và rank của $V$. |
| Nghĩ eigendecomposition luôn cho phép tính số ổn định hơn | $V$ có thể điều kiện kém; lũy thừa có thể quá lớn/nhỏ | So sai số tái tạo, `cond(V)` và kết quả trực tiếp. |
| So hai ma trận gần đúng bằng `==` | Sai số dấu phẩy động làm phép so chính xác thất bại | Dùng `np.allclose` hoặc `assert_allclose`. |

## Tự kiểm tra

1. Từ $AV=V\Lambda$, vì sao cần $V$ khả nghịch để suy ra công thức chéo hóa?
2. Nếu $A=Q\Lambda Q^T$, tính chất nào của $Q$ cho phép thay $Q^{-1}$ bằng $Q^T$?
3. Một ma trận $3\times3$ có trị riêng 4 lặp ba lần. Thông tin gì còn thiếu để kết luận nó chéo hóa được?
4. Nếu $A=V\Lambda V^{-1}$ và $x_0$ chỉ có thành phần theo vector riêng ứng với $\lambda=-0.5$, mô tả $x_t$.
5. Vì sao $J$ ở mục 4 có thêm hệ số $k$ trong $J^k$?
6. Khi `np.linalg.eigh` trả các trị riêng tăng dần, cần đổi những gì để xếp theo thứ tự giảm dần?
7. Một ma trận có trị riêng phức có nhất thiết không chéo hóa được không?

<details>
<summary>Đáp án ngắn</summary>

1. Để nhân phải với $V^{-1}$; điều này tương đương các cột của $V$ độc lập.
2. $Q^TQ=I$, tức các cột của $Q$ trực chuẩn.
3. Số chiều các không gian riêng, hay tổng số vector riêng độc lập; bội đại số chưa đủ.
4. $x_t=(-0.5)^t x_0$: đổi dấu mỗi bước và độ dài giảm theo $0.5^t$.
5. Phần ngoài đường chéo của $J$ là ma trận nilpotent $N$ với $N^2=0$; các hạng nhị thức chỉ còn $2^kI+k2^{k-1}N$.
6. Cả mảng trị riêng lẫn các cột vector riêng phải được hoán vị bằng cùng một chỉ số.
7. Không. Nó có thể chéo hóa trên $\mathbb C$ nếu có đủ vector riêng độc lập, nhưng có thể không có cơ sở riêng thực.

</details>

## Checklist

- [ ] Tôi biến các phương trình riêng thành $AV=V\Lambda$ và suy ra $A=V\Lambda V^{-1}$.
- [ ] Tôi giải thích được phép đổi tọa độ và vì sao $V^{-1}$ thường không phải $V^T$.
- [ ] Tôi phân biệt chéo hóa tổng quát với dạng phổ của ma trận đối xứng.
- [ ] Tôi kiểm tra được điều kiện đủ vector riêng độc lập, kể cả khi eigenvalue lặp.
- [ ] Tôi so sánh được $A^k$ trực tiếp và qua các lũy thừa trị riêng.
- [ ] Tôi dùng phổ để mô tả mode co, tăng hoặc đổi dấu trong một hệ lặp.
- [ ] Tôi hoàn thành notebook và giải thích một giới hạn số học của phân rã.
