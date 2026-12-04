# Bài 23 — Entropy, Cross-Entropy và KL Divergence

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).
Entropy đo độ bất định trung bình; cross-entropy đo chi phí mã hóa dữ liệu
theo một phân phối dự đoán; KL divergence đo phần thông tin thừa khi dùng
phân phối gần đúng thay cho phân phối mục tiêu.

## Mục tiêu

- Tính lượng thông tin và Shannon entropy.
- Tính cross-entropy và phân rã nó thành entropy cộng KL divergence.
- Tính KL divergence và chứng minh không âm.
- Phân biệt KL(p||q) với KL(q||p).
- Diễn giải điều kiện để KL hữu hạn và bằng 0.

## 1. Lượng thông tin và entropy

Với outcome có xác suất $p(x)>0$, lượng thông tin là
$I(x)=-\log p(x)$; outcome hiếm mang nhiều thông tin hơn. Dùng log cơ số 2
đo bằng bits; dùng log tự nhiên đo bằng nats.

Entropy Shannon:

$$H(p)=-\sum_xp(x)\log p(x)=\mathbb E_p[-\log p(X)].$$

Quy ước $0\log0=0$. Entropy lớn khi phân phối trải đều hơn trên nhiều kết
quả; entropy nhỏ khi xác suất tập trung.

## 2. Cross-entropy

Cross-entropy từ target $p$ sang dự đoán $q$:

$$H(p,q)=-\sum_xp(x)\log q(x).$$

Nếu $p$ tập trung xác suất 1 tại một outcome $y$, cross-entropy còn $-\log q(y)$. Với phân phối Bernoulli, công thức là $-[p\log q+(1-p)\log(1-q)]$.

**Ví dụ.** Với $p=(0.75,0.25)$ và $q=(0.5,0.5)$, dùng log tự nhiên:

$$H(p,q)=\log2\approx0.6931,\qquad H(p)\approx0.5623,$$

nên $D_{KL}(p\|q)=H(p,q)-H(p)\approx0.1308$ nats.

## 3. KL divergence

$$D_{KL}(p\|q)=\sum_xp(x)\log\frac{p(x)}{q(x)}=H(p,q)-H(p)\ge0.$$

Với log tự nhiên, để thấy KL không âm, dùng $-\log t\ge1-t$ với
$t=q(x)/p(x)$ trên những
$x$ có $p(x)>0$. Khi $q(x)>0$ trên support của $p$, cộng theo $p(x)$ cho
$D_{KL}(p\|q)\ge1-\sum_{x:p(x)>0}q(x)\ge0$. Nếu có $p(x)>0$ nhưng
$q(x)=0$, KL bằng vô hạn. Với log cơ số 2, bất đẳng thức có thêm hệ số
$1/\ln2$; dấu bằng hữu hạn vẫn chỉ xảy ra khi $p=q$.

KL không đối xứng và không phải metric. Hướng KL xác định
phân phối nào làm trọng số kỳ vọng; đổi hướng có thể thay đổi nghiệm xấp xỉ.

## 4. Tính toán ổn định

Dùng log-probability để tránh nhân nhiều xác suất rất nhỏ. Nếu một xác suất bằng 0 tại nơi phân phối mục tiêu dương, cross-entropy là vô hạn; clipping hay thêm epsilon làm thay đổi phân phối nên cần được khai báo.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Nói KL là khoảng cách đối xứng | Kiểm tra hai hướng trên một ví dụ. |
| So cross-entropy mà quên entropy target | $H(p,q)=H(p)+D_{KL}(p\|q)$. |
| Tính log của probability bằng 0 | Xét support hoặc dùng log-probability ổn định. |


## Tự kiểm tra

1. Outcome xác suất nhỏ có lượng thông tin lớn hay nhỏ?
2. Quan hệ giữa cross-entropy, entropy và KL là gì?
3. KL có đối xứng không?
4. Khi nào $D_{KL}(p\|q)$ là vô hạn?
5. Với $p=(0.75,0.25)$ và $q=(0.5,0.5)$, KL xấp xỉ bao nhiêu nats?
6. Bất đẳng thức nào trong notes chứng minh KL không âm khi dùng log tự nhiên?

<details>
<summary>Đáp án ngắn</summary>

1. Lớn.
2. $H(p,q)=H(p)+D_{KL}(p\|q)$.
3. Không.
4. Khi tồn tại $x$ sao cho $p(x)>0$ nhưng $q(x)=0$.
5. Khoảng $0.1308$ nats.
6. $-\log t\ge1-t$.

</details>

## Checklist

- [ ] Tôi tính lượng thông tin và entropy theo đúng log base.
- [ ] Tôi tính cross-entropy cho hai PMF hữu hạn.
- [ ] Tôi tính được KL và nêu được tính bất đối xứng.
- [ ] Tôi xác định được trường hợp KL bằng 0 hoặc vô hạn.
