# Bài 19 — Joint, Marginal, Conditional và Quy tắc nhân

Joint distribution ghi xác suất nhiều biến xảy ra đồng thời; marginal và conditional cho ta cách xem từng biến hoặc cập nhật khi đã quan sát biến khác.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Kiểm tra joint probability table và lấy marginal.
- Tính conditional probability đúng theo trục.
- Dùng quy tắc nhân để phân tích chuỗi sự kiện.
- Phân biệt independence và conditional independence.

## 1. Joint và marginal

Với biến rời rạc $X,Y$, joint PMF là $p(x,y)=P(X=x,Y=y)$. Nó không âm và
tổng trên mọi cặp bằng 1. Lấy marginal bằng cách cộng chiều không quan tâm:

$$p(x)=\sum_y p(x,y),\qquad p(y)=\sum_xp(x,y).$$

Cho joint table dạng NumPy, phải ghi rõ hàng/cột là biến nào trước khi dùng
sum theo axis.

## 2. Conditional distribution

Nếu $p(y)>0$,

$$p(x\mid y)=\frac{p(x,y)}{p(y)}.$$

Giữ cố định $y$, conditional PMF trên mọi $x$ phải tổng bằng 1. Tương quan
giữa hai biến có thể làm conditional khác marginal.

## 3. Quy tắc nhân

Từ định nghĩa conditional:

$$p(x,y)=p(x\mid y)p(y)=p(y\mid x)p(x).$$

Với nhiều biến, chain rule xác suất là
$p(x_1,\ldots,x_d)=p(x_1)\prod_{j=2}^dp(x_j\mid x_1,\ldots,x_{j-1})$.
Đây là đồng nhất thức chính xác; các mô hình dùng giả định độc lập để đơn giản hóa.

Hai biến $X,Y$ **độc lập có điều kiện theo $Z$** nếu, với mọi giá trị $z$
có xác suất dương,

$$p(x,y\mid z)=p(x\mid z)p(y\mid z).$$

Ví dụ, chọn ngẫu nhiên một đồng xu công bằng hoặc một đồng xu có xác suất
ngửa $0.9$, rồi tung đồng xu đó hai lần. Hai lần tung độc lập khi đã biết
loại đồng xu $Z$, nhưng có thể phụ thuộc khi chưa biết $Z$ vì cả hai cùng
chịu ảnh hưởng của loại xu được chọn. Thật vậy, $P(H)=0.7$ cho mỗi lần tung,
nhưng $P(H,H)=0.5(0.5^2)+0.5(0.9^2)=0.53\ne0.7^2$.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Marginalize sai axis | Ghi tên biến cho từng hàng/cột trước khi sum. |
| Conditional không tổng bằng 1 | Chia joint slice cho đúng marginal của điều kiện. |
| Pairwise independence bị coi là mutual independence | Kiểm tra joint factorization đầy đủ. |


## Tự kiểm tra

1. Joint table phải thỏa hai điều kiện nào?
2. Từ joint, tính $p(x\mid y)$ bằng cách nào?
3. Independence kiểm tra bằng joint hay conditional?
4. Với ví dụ chọn đồng xu ở trên, hai lần tung có độc lập khi đã biết loại xu không? Còn khi chưa biết loại xu?

<details>
<summary>Đáp án ngắn</summary>

1. Mọi ô không âm và tổng bằng 1.
2. Chia mỗi ô trong cột/nhóm y cho marginal $p(y)$.
3. Joint factor thành tích marginal; conditional tương đương nếu marginal dương.
4. Có, hai lần tung độc lập khi đã biết loại xu; khi chưa biết, chúng phụ thuộc vì lần tung đầu cung cấp thông tin về loại xu.

</details>

## Checklist

- [ ] Tôi lấy marginal và conditional đúng trục.
- [ ] Tôi dùng quy tắc nhân theo chiều đúng.
- [ ] Tôi phân biệt independence và conditional independence.

