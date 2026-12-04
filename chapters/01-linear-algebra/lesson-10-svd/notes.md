# Bài 10 — Phân rã giá trị đơn lẻ (SVD)

Bài 09 dùng eigenvectors để tìm những hướng đặc biệt của ma trận vuông. SVD
mở rộng ý tưởng đó cho mọi ma trận, kể cả ma trận chữ nhật, và cho ta cách
xấp xỉ một ma trận bằng một số ít hướng trực chuẩn.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Đọc đúng shape của full, reduced và truncated SVD.
- Diễn giải singular values như mức co giãn theo các hướng trực chuẩn.
- Tái tạo ma trận và kiểm tra phần dư bằng Frobenius norm.
- Tính sai số xấp xỉ hạng thấp khi chỉ giữ một số singular values.
- Chọn rank dựa trên sai số tái tạo hoặc số scalar cần lưu.

## 1. Phân rã cho mọi ma trận

Với $A\in\mathbb R^{m\times n}$, tồn tại các ma trận trực chuẩn $U,V$ và
ma trận đường chéo không âm $\Sigma$ sao cho

$$A=U\Sigma V^T.$$

Đặt $r=\min(m,n)$. Reduced SVD có $U_r\in\mathbb R^{m\times r}$,
$s\in\mathbb R^r$ và $V_r^T\in\mathbb R^{r\times n}$:

$$A=U_r\operatorname{diag}(s)V_r^T,\qquad s_1\ge s_2\ge\cdots\ge s_r\ge0.$$

Mỗi singular value $s_i$ co giãn một hướng phải $v_i$ thành hướng trái
$u_i$: $Av_i=s_i u_i$. Các hướng này trực chuẩn. Với dữ liệu số, singular
values rất nhỏ có thể phản ánh nhiễu hoặc giới hạn precision, nên numerical
rank luôn gắn với tolerance.

## 2. Hình học và liên hệ với eigenvalues

Phép biến đổi có thể được đọc thành ba bước: $V^T$ xoay/đổi tọa độ đầu vào,
$\Sigma$ co giãn từng trục, rồi $U$ xoay tọa độ đầu ra. Vì vậy SVD giữ được
thông tin co giãn lớn nhất ngay cả khi đầu vào và đầu ra có số chiều khác nhau.

Các cột của $V$ là eigenvectors của $A^TA$, còn các cột của $U$ ứng với
eigenvectors của $AA^T$. Eigenvalues không âm này bằng $s_i^2$. Với ma trận
vuông đối xứng PSD, eigendecomposition và SVD có liên hệ rất chặt; SVD vẫn
áp dụng khi ma trận không vuông hoặc không đối xứng. Dấu của từng cặp $u_i,v_i$
có thể đồng thời đảo mà tích $u_i s_i v_i^T$ không đổi.

## 3. Truncated SVD và xấp xỉ hạng thấp

Giữ $k$ singular values đầu:

$$A_k=U_k\Sigma_kV_k^T.$$

Đây là ma trận hạng không quá $k$ gần $A$ nhất theo Frobenius norm và spectral
norm. Sai số bình phương Frobenius chính xác là

$$\|A-A_k\|_F^2=\sum_{i>k}s_i^2.$$

Tỷ lệ năng lượng giữ lại là $\sum_{i\le k}s_i^2/\sum_i s_i^2$. Nó giúp so
sánh các giá trị $k$, nhưng không thay thế việc tính sai số theo chuẩn đã chọn.

**Ví dụ.** Cho $A=\operatorname{diag}(3,1,0)$. Một reduced SVD là
$U=I_3$, $s=(3,1,0)$ và $V^T=I_3$. Giữ singular value lớn nhất cho

$$A_1=\operatorname{diag}(3,0,0),\qquad
\|A-A_1\|_F=1,\qquad \|A-A_1\|_2=1.$$

Xấp xỉ này lưu $1(3+3+1)=7$ scalar thay vì 9 scalar của $A$. Ví dụ cho thấy
cần cân bằng sai số tái tạo với dung lượng lưu, thay vì chọn $k$ chỉ theo một
ngưỡng năng lượng.

## 4. Thực hành và kiểm tra

NumPy trả về $(U,s,V^T)$ qua np.linalg.svd. Với full_matrices=False, kết
quả thường gọn hơn và đủ để tái tạo ma trận. Hãy kiểm tra:

- Shape của ba kết quả theo $m,n,r$.
- $U^TU\approx I$, $V^TV\approx I$.
- $U\operatorname{diag}(s)V^T\approx A$.
- Singular values giảm dần và không âm.
- Tính phần dư theo Frobenius norm cho nhiều giá trị $k$.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Dùng $V$ thay cho $V^T$ | Kiểm tra shape của tích tái tạo. |
| Sắp xếp singular values mà không sắp xếp cột tương ứng | Kiểm tra $Av_i=s_i u_i$. |
| So sánh trực tiếp vector singular giữa hai lần chạy | So subspace hoặc tái tạo; dấu có thể đổi. |
| Chọn $k$ chỉ theo phần trăm năng lượng | Tính trực tiếp sai số xấp xỉ theo chuẩn quan tâm. |
| Dùng SVD dày khi chỉ cần một phần singular values | Chọn truncated solver phù hợp với kích thước ma trận. |

## Tự kiểm tra

1. Với $A$ shape $(8,5)$, reduced SVD có shape nào?
2. Công thức sai số Frobenius khi giữ $k$ hướng là gì?
3. Khi nào một xấp xỉ truncated SVD dùng ít scalar hơn ma trận gốc?
4. Vì sao singular vector có thể đổi dấu mà ma trận tái tạo vẫn không đổi?
5. Khi tăng rank của xấp xỉ, sai số Frobenius thay đổi thế nào?

<details>
<summary>Đáp án ngắn</summary>

1. $U:(8,5)$, $s:(5,)$, $V^T:(5,5)$.
2. $\|A-A_k\|_F^2=\sum_{i>k}s_i^2$.
3. Khi $k(m+n+1)<mn$, chưa tính overhead.
4. $u_i$ và $v_i$ cùng đổi dấu nên outer product không đổi.
5. Sai số không tăng; nó giảm hoặc giữ nguyên khi thêm một singular direction.

</details>

## Checklist

- [ ] Tôi ghi đúng shape full/reduced SVD.
- [ ] Tôi tái tạo ma trận từ reduced SVD và đo phần dư.
- [ ] Tôi tính truncated SVD và giải thích phần năng lượng bị bỏ.
- [ ] Tôi ước lượng được số scalar cần lưu cho một xấp xỉ hạng thấp.
- [ ] Tôi giải thích được cách truncated SVD tạo xấp xỉ hạng thấp.
