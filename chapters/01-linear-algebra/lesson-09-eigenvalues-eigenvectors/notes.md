# Bài 09 — Trị riêng, vector riêng và chéo hóa ma trận

Ở cuối Bài 08, ta đã viết cùng một phép biến đổi trong hai cơ sở. Bây giờ hãy
chọn các trục sao cho mỗi trục chỉ bị kéo dãn, đảo chiều hoặc co về gốc. Nếu biết
những trục ấy cùng hệ số tác động lên từng trục, ta đọc được gì về ma trận?

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Nhận ra một cặp trị riêng – vector riêng bằng hình học và phép nhân ma trận.
- Tính tay trị riêng của ma trận $2\times2$ rồi tìm cơ sở cho từng không gian riêng.
- Giải thích các trường hợp trị riêng bằng 0, âm, lặp và phức.
- Chọn hàm NumPy phù hợp, giữ đúng cặp khi sắp xếp và kiểm tra kết quả khi dấu có thể đổi.
- Dùng quadratic form theo cơ sở riêng để tìm giá trị cực đại và cực tiểu.

## 1. Một phép biến đổi, hai hướng đặc biệt

Với ma trận vuông $A\in\mathbb R^{d\times d}$, một vector **khác 0** $v$ và
một vô hướng $\lambda$ tạo thành một cặp riêng (*eigenpair*) nếu

$$Av=\lambda v.$$

Khi $v,\lambda$ thực, đường thẳng $\operatorname{span}(v)$ được ánh xạ vào
chính nó. Với $\lambda>0$, mũi tên giữ chiều và độ dài được nhân với
$\lambda$. Với $\lambda<0$, nó đảo chiều và độ dài được nhân với
$|\lambda|$. Với $\lambda=0$, toàn bộ đường thẳng co về gốc. Loại $v=0$ vì
$A0=\lambda 0$ đúng với mọi $\lambda$.

Xét $A=\begin{bmatrix}3&1\\1&3\end{bmatrix}$. Hãy nhân tay từng hàng
với $v$ trước khi đọc cột cuối.

| $v$ | $Av$ | Điều xảy ra |
|---|---|---|
| $(1,1)^T$ | $(4,4)^T$ | Mọi vector trên đường $y=x$ được nhân với 4. |
| $(1,-1)^T$ | $(2,-2)^T$ | Mọi vector trên đường $y=-x$ được nhân với 2. |
| $(1,0)^T$ | $(3,1)^T$ | Thành phần thứ hai từ 0 thành 1, nên $Av$ rời trục ngang. |

Bài 05 cho phép viết $(1,0)^T$ thành một nửa tổng của hai vector đầu.
Mỗi phần chịu một hệ số khác nhau. Ghép chúng lại cho $(3,1)^T$ và giải
thích được vì sao hướng ban đầu thay đổi.

## 2. Từ định thức đến không gian riêng

Đưa hai vế về cùng một phía để được $(A-\lambda I)v=0$. Theo Bài 06, hệ này
có nghiệm khác 0 khi ma trận có null space khác $\{0\}$. Theo Bài 04, với
ma trận vuông, điều đó tương đương $\det(A-\lambda I)=0$. Áp dụng cho $A$ trên,

$$
\det(A-\lambda I)=(3-\lambda)^2-1
=(\lambda-4)(\lambda-2).
$$

Mỗi nghiệm cho một hệ khác nhau.

- Với $\lambda=4$, hàng đầu của $A-4I$ cho $-v_1+v_2=0$. Không gian
 riêng $E_4=\ker(A-4I)=\operatorname{span}((1,1)^T)$.
- Với $\lambda=2$, hàng đầu của $A-2I$ cho $v_1+v_2=0$. Do đó
 $E_2=\operatorname{span}((1,-1)^T)$.

Không gian riêng chứa cả gốc. Mỗi phần tử khác gốc trong đó là một vector riêng
ứng với cùng $\lambda$. Thật vậy, $A(cv)=cAv=\lambda(cv)$ với mọi $c\ne0$.
Chuẩn hóa $v$ về độ dài 1 vẫn cho phép hai dấu đối nhau trong trường hợp thực.

Hai phép kiểm tra nhanh cho ma trận vuông là
$\sum_j\lambda_j=\operatorname{tr}(A)$ và $\prod_j\lambda_j=\det(A)$,
đếm nghiệm theo bội đại số và kể cả nghiệm phức. Ở đây $4+2=3+3$ và
$4\cdot2=3\cdot3-1$. Hai phép kiểm tra ấy chỉ dùng danh sách trị riêng.
Muốn kiểm tra một vector đi với trị riêng nào, hãy dùng $Av=\lambda v$.

## 3. Khi nào một trị riêng không xác định một trục duy nhất?

Xét hai ma trận có cùng đa thức đặc trưng $(2-\lambda)^2$.

| Ma trận | Phương trình cho $\lambda=2$ | Số chiều của $E_2$ |
|---|---|---:|
| $2I_2$ | $0v=0$ | 2 |
| $J=\begin{bmatrix}2&1\\0&2\end{bmatrix}$ | $v_2=0$ | 1 |

Trị riêng 2 có **bội đại số** 2 ở cả hai hàng. **Bội hình học** là số
chiều của không gian riêng, bằng $2-\operatorname{rank}(A-2I)$ trong hai
ví dụ này. Ở hàng đầu, xoay cả hai trục của một cơ sở trực chuẩn vẫn cho hai
vector riêng hợp lệ. Ở hàng sau, hai lần xuất hiện của số 2 chỉ cho một đường
riêng. Phần sau của bài này dùng các eigenpairs để diễn giải chéo hóa.

Hai trường hợp khác giúp đọc kết quả của NumPy.

- Ma trận $\operatorname{diag}(-2,0)$ đảo chiều trục ngang và nhân độ dài lên
 2 lần. Nó xóa trục dọc. Tổng quát, 0 là trị riêng khi và chỉ khi $A$ suy biến,
 vì $E_0=\ker(A)$.
- Phép xoay $R=\begin{bmatrix}0&-1\\1&0\end{bmatrix}$ đưa mọi mũi tên thực
 khác 0 sang hướng vuông góc. Phương trình $\lambda^2+1=0$ cho hai trị riêng
 $i,-i$ trên $\mathbb C$. Có thể kiểm tra bằng $R(1,-i)^T=i(1,-i)^T$.

## 4. Chọn hàm NumPy và kiểm tra từng cột

Với ma trận **đối xứng thực** $A=A^T$, mọi trị riêng đều thực và tồn tại một
cơ sở trực chuẩn gồm các vector riêng. Chẳng hạn, nếu $Au=\lambda u$ và
$Av=\mu v$, từ $u^TAv=(Au)^Tv$ suy ra $(\mu-\lambda)u^Tv=0$. Hai trị riêng
phân biệt vì thế cho hai hướng vuông góc. Trong một không gian riêng nhiều
chiều, ta có thể chọn các trục trực chuẩn như ở Bài 07.

| Đầu vào | Hàm | Cách đọc kết quả |
|---|---|---|
| Vuông tổng quát | `np.linalg.eig(A)` | Trị riêng có thể phức và có thứ tự bất kỳ. Các vector riêng phải nằm theo cột của ma trận trả về, có thể xiên hoặc phụ thuộc nhau. |
| Đối xứng thực (hoặc Hermitian phức) | `np.linalg.eigh(A)` | Trị riêng theo thứ tự tăng dần, các vector riêng trực chuẩn nằm theo cột. |

`eigh` dùng một tam giác của đầu vào. Hãy xác nhận tính đối xứng trước khi gọi
nó nếu chưa biết ma trận đến từ đâu. Với ví dụ thực ở mục 1, sắp từ lớn đến
nhỏ như sau.

```python
import numpy as np

A = np.array([[3., 1.], [1., 3.]])
np.testing.assert_allclose(A, A.T)
values, V = np.linalg.eigh(A)
order = np.argsort(values)[::-1]
values, V = values[order], V[:, order]

# (2, 2) * (2,) nhân từng cột v_j với trị riêng tương ứng
np.testing.assert_allclose(A @ V, V * values, atol=1e-12)
np.testing.assert_allclose(V.T @ V, np.eye(2), atol=1e-12)
v_hand = np.array([1., 1.]) / np.sqrt(2)
np.testing.assert_allclose(abs(v_hand @ V[:, 0]), 1.)
```

Nếu hai kết quả dùng hai cơ sở trực chuẩn $U,W$ cho cùng một không gian riêng
lặp, từng cặp cột có thể tạo góc bất kỳ. Kiểm tra hai ma trận chiếu
$UU^T$ và $WW^T$ (Bài 07). Chúng bằng nhau khi hai cơ sở sinh cùng không gian.

## 5. Đo mức độ thỏa phương trình

Với một cặp ước lượng $(t,u)$, phần dư là $r=Au-tu$. Chẳng hạn ở mục 1,
ghép $u=(1,1)^T$ với $t=2$ cho $r=(2,2)^T$. Chỉ cần đo độ dài của $r$ để
phát hiện việc ghép nhầm cột. Chuẩn hóa $u$ trước khi so sánh để một vector
quá ngắn không tự làm cho phần dư nhỏ. Với ma trận có thang đo rất lớn hoặc
nhỏ, so độ dài phần dư với $(\|A\|_2+|t|)\|u\|_2$ khi đại lượng này dương.

Một cách ước lượng hướng riêng là lặp $u\gets Au/\|Au\|_2$, gọi là *lặp
lũy thừa*. Với $A$ ở mục 1, sau $m$ lần nhân, hai thành phần của vector ban
đầu dọc theo các hướng riêng nhận hệ số $4^m$ và $2^m$. Nếu ban đầu có thành
phần trên hướng thứ nhất, tỷ lệ thành phần thứ hai so với thứ nhất giảm theo
$(2/4)^m$. Với $u$ đơn vị, $t=u^TAu$ cho lại đúng $\lambda$ khi $u$ là
vector riêng. Dùng $Au-tu$ để theo dõi xấp xỉ trong notebook.

Với ma trận đối xứng, phép lặp này ưu tiên trị riêng có **trị tuyệt đối** lớn
nhất khi nó vượt hẳn các trị còn lại và vector khởi đầu có thành phần theo
hướng ấy. Trị riêng trội âm khiến dấu của vector luân phiên ở các lần lặp.

## 6. Quadratic form theo cơ sở riêng

Cho ma trận đối xứng $A=Q\Lambda Q^T$, trong đó các cột $q_j$ của $Q$ tạo
một cơ sở trực chuẩn và $\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_d)$.
Với vector đơn vị $u=Qa$, ta có $\sum_j a_j^2=1$ và

$$u^TAu=\sum_j a_j^2\lambda_j.$$

Giá trị này là một trung bình có trọng số của các trị riêng. Vì vậy nó nằm
giữa trị riêng nhỏ nhất và lớn nhất. Hai biên đạt được trên các vector riêng
tương ứng; nếu trị riêng cực trị lặp, toàn bộ không gian riêng tương ứng đạt
biên đó. Đặc biệt, $A$ nửa xác định dương khi và chỉ khi mọi $\lambda_j\ge0$.

## 7. Chéo hóa

Nếu $A\in\mathbb R^{n\times n}$ có đủ $n$ vector riêng độc lập, đặt chúng
thành các cột của $V$ và đặt trị riêng tương ứng trên đường chéo của $\Lambda$.
Khi đó

$$AV=V\Lambda,\qquad A=V\Lambda V^{-1}.$$

Đây là cách biểu diễn một phép biến đổi trong cơ sở riêng: đổi tọa độ bằng
$V^{-1}$, co giãn từng trục bằng $\Lambda$, rồi đổi lại bằng $V$. Nếu $A$ đối
xứng thực, định lý phổ đảm bảo $V$ có thể chọn trực chuẩn, nên
$A=Q\Lambda Q^T$. Chéo hóa cho phép tính lũy thừa bằng
$A^k=V\Lambda^kV^{-1}$; điều kiện và sai số số học vẫn cần được xem xét.
Phần suy diễn và ví dụ dài được giữ trong [phụ lục chéo hóa](../appendices/eigendecomposition/notes.md).


## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Hai vế của phương trình đều bằng 0 với mọi $t$ | Kiểm tra chuẩn của vector ứng viên trước khi chấp nhận cặp riêng. |
| Trị riêng đúng nhưng phần dư lớn | Lấy `V[:, j]` và dùng cùng chỉ mục sắp xếp cho cả trị riêng lẫn cột. |
| Hai lời giải cho vector trái dấu | Chuẩn hóa cả hai rồi lấy trị tuyệt đối của tích vô hướng khi so một trục thực. |
| Hai bộ trục ứng với trị riêng lặp trông khác nhau | So không gian qua ma trận chiếu khi các cột đã trực chuẩn. |
| Ma trận thực cho kết quả phức | Kiểm tra tính đối xứng và thử lại phương trình với kiểu số phức. |

## Quy trình kiểm tra bằng NumPy

1. Ghi shape, xét đối xứng và chọn `eig` hoặc `eigh`.
2. Đối chiếu một ma trận nhỏ bằng định thức, trace và tích các trị riêng.
3. Giữ cặp $(\lambda_j,v_j)$ khi sắp xếp. Kiểm tra `A @ V`, chuẩn cột và, với `eigh`, độ trực chuẩn.

## Tự kiểm tra

1. Nếu $Av=-3v$, sau hai lần áp dụng $A$ thì hướng và độ dài của $v$ thay đổi thế nào?
2. Với $A$ ở mục 1, hãy tìm mọi vector riêng có tọa độ đầu bằng 2.
3. Vì sao một ma trận có trị riêng 0 thì không có nghịch đảo?
4. Ma trận $J$ ở mục 3 có thể cung cấp hai trục độc lập cho một cơ sở của mặt phẳng không?
5. Vì sao trace và determinant vẫn đúng khi bạn hoán đổi nhầm hai cột của `V`?
6. Với $A=5I_2$ và $u=(3,4)^T/5$, $u^TAu$ bằng bao nhiêu? Hướng tối đa có duy nhất không?
7. Nếu hai trị riêng của ma trận đối xứng là 8 và 2, giá trị $u^TAu$ với $u$ tạo góc $45^\circ$ với mỗi vector riêng bằng bao nhiêu?

<details>
<summary>Đáp án ngắn</summary>

1. $A^2v=9v$. Mũi tên cùng chiều ban đầu, dài gấp 9 lần.
2. $(2,2)^T$ và $(2,-2)^T$, lần lượt ứng với 4 và 2.
3. Tồn tại $v\ne0$ với $Av=A0=0$. Phép biến đổi không thể hoàn tác duy nhất.
4. Không. Mọi vector trong $E_2$ có dạng $(t,0)^T$.
5. Hai đại lượng ấy chỉ phụ thuộc vào danh sách trị riêng. Kiểm tra phương trình theo cột để phát hiện ghép nhầm.
6. Bằng 5 trên mọi hướng đơn vị. Mọi trục qua gốc đều đạt cực đại.
7. Hai hệ số có bình phương bằng $1/2$, nên phương sai bằng $(8+2)/2=5$.

</details>

## Checklist

- [ ] Tôi tìm được trị riêng và một cơ sở cho từng không gian riêng của ma trận nhỏ.
- [ ] Tôi giải thích được dấu của trị riêng, ý nghĩa của số 0 và trường hợp trị riêng lặp.
- [ ] Tôi kiểm chứng được một cặp riêng bằng phần dư, kể cả khi kết quả đổi dấu.
- [ ] Tôi sắp xếp đúng các cột của `eigh` và kiểm tra được cơ sở trực chuẩn.
- [ ] Tôi chặn được quadratic form đối xứng bằng trị riêng nhỏ nhất và lớn nhất.
- [ ] Tôi giải thích được điều kiện chéo hóa và vai trò của cơ sở riêng.
