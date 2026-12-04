# Bài 18 — Biến ngẫu nhiên, PMF/PDF và các đại lượng đặc trưng

Xác suất cho ngôn ngữ để mô tả biến thiên và độ bất định. Bài này
định nghĩa biến ngẫu nhiên, phân biệt PMF/PDF/CDF, rồi tóm tắt phân phối bằng
kỳ vọng, phương sai và Z-score.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Phân biệt biến ngẫu nhiên rời rạc và liên tục.
- Đọc PMF, PDF, CDF và support.
- Tính kỳ vọng, phương sai và độ lệch chuẩn.
- Chuẩn hóa một quan sát bằng Z-score và diễn giải giới hạn của nó.
- Ước lượng moments từ samples bằng NumPy.

## 1. Biến ngẫu nhiên và support

Biến ngẫu nhiên ánh xạ kết quả thí nghiệm sang một giá trị số. Support là tập
giá trị mà biến có thể nhận. Biến rời rạc có support đếm được; biến liên tục
thường được mô hình hóa bằng khoảng trên trục thực.

## 2. PMF, PDF và CDF

Với biến rời rạc $X$, PMF là $p(x)=P(X=x)$, không âm và
$\sum_xp(x)=1$. Xác suất một tập giá trị là tổng các PMF tương ứng.

Với biến liên tục, PDF $f(x)$ không âm và tích phân trên toàn support bằng 1.
Xác suất một khoảng là diện tích dưới đường cong:
$P(a\le X\le b)=\int_a^bf(x)dx$. PDF có thể lớn hơn 1; giá trị mật độ tại
một điểm không phải xác suất tại điểm đó.

CDF áp dụng cho cả hai loại:

$$F(x)=P(X\le x).$$

CDF không giảm, giới hạn ở âm vô cực bằng 0 và ở dương vô cực bằng 1.

**Ví dụ.** Nếu $X\sim\operatorname{Uniform}(0,2)$ thì mật độ trên $(0,2)$
là $1/2$. Do đó $f(1)=1/2$, nhưng xác suất tại đúng điểm 1 bằng 0; còn
$P(0.5\le X\le1.5)=\int_{0.5}^{1.5}\tfrac12\,dx=0.5$.

## 3. Kỳ vọng và phương sai

Với biến rời rạc, $\mathbb E[X]=\sum_xxp(x)$; với biến liên tục,
$\mathbb E[X]=\int xf(x)dx$. Kỳ vọng là trung bình theo phân phối, không
nhất thiết là giá trị phổ biến nhất hoặc một kết quả có thể xảy ra.

Phương sai và độ lệch chuẩn:

$$\operatorname{Var}(X)=\mathbb E[(X-\mu)^2]=\mathbb E[X^2]-\mu^2,
\qquad \sigma=\sqrt{\operatorname{Var}(X)}.$$

Biến đổi tuyến tính cho $\mathbb E[aX+b]=a\mathbb E[X]+b$ và
$\operatorname{Var}(aX+b)=a^2\operatorname{Var}(X)$.

**Ví dụ.** Cho $P(X=0)=0.2$, $P(X=1)=0.5$ và $P(X=2)=0.3$. Khi đó
$\mathbb E[X]=0(0.2)+1(0.5)+2(0.3)=1.1$ và
$\mathbb E[X^2]=1.7$, nên $\operatorname{Var}(X)=1.7-1.1^2=0.49$.

## 4. Z-score

Z-score của $x$ là $z=(x-\mu)/\sigma$. Nó biểu diễn khoảng cách theo đơn vị
độ lệch chuẩn nếu $\sigma>0$. Z-score không tự chứng minh dữ liệu tuân theo
Gaussian, không xử lý outlier robust, và cần dùng mean/scale được ước lượng
từ các quan sát được chọn làm tham chiếu.

**Ví dụ.** Nếu điểm tham chiếu có mean 50 và standard deviation 10, quan sát
70 có Z-score bằng 2, tức cao hơn mean hai độ lệch chuẩn. Cách diễn giải này
không yêu cầu phân phối phải Gaussian.

## 5. Ước lượng từ samples

Với observations $x_1,\ldots,x_n$, sample mean là trung bình số học. Sample
variance không chệch thường chia cho $n-1$; variance của toàn bộ tập đang
được xem là population thường chia cho $n$. Trong NumPy dùng ddof=1 hoặc 0
tương ứng. Phải nêu rõ quy ước khi so kết quả.

Với mẫu $(1,2,3)$, mean bằng 2; phương sai chia cho $n-1$ bằng 1, còn
phương sai chia cho $n$ bằng $2/3$. NumPy lần lượt cho hai kết quả đó bằng
`np.var([1, 2, 3], ddof=1)` và `np.var([1, 2, 3], ddof=0)`.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Xem PDF tại x là xác suất | Tích phân PDF trên khoảng để có xác suất. |
| Cho rằng PDF không thể lớn hơn 1 | Chỉ tích phân tổng thể phải bằng 1. |
| Dùng n thay cho n−1 khi cần sample variance không chệch | Ghi rõ sample hay population. |
| Không ghi rõ mean/scale dùng cho Z-score | Nêu rõ các thống kê tham chiếu trước khi chuẩn hóa. |

## Tự kiểm tra

1. PDF có thể lớn hơn 1 không? Vì sao?
2. $\mathbb E[aX+b]$ và $\operatorname{Var}(aX+b)$ bằng gì?
3. Z-score bằng 0 nói gì về quan sát?
4. Vì sao Z-score không chứng minh phân phối Gaussian?
5. Với mẫu $(1,2,3)$, phương sai tính theo `ddof=0` và `ddof=1` lần lượt bằng bao nhiêu?

<details>
<summary>Đáp án ngắn</summary>

1. Có; xác suất là diện tích, không phải độ cao tại một điểm.
2. $a\mathbb E[X]+b$ và $a^2\operatorname{Var}(X)$.
3. Quan sát bằng mean dùng để chuẩn hóa.
4. Đây là phép đổi vị trí/scale, có thể áp dụng cho nhiều phân phối.
5. $2/3$ và $1$.

</details>

## Checklist

- [ ] Tôi phân biệt PMF/PDF/CDF và xác định support.
- [ ] Tôi tính moments từ phân phối và từ samples.
- [ ] Tôi giải thích được ddof=0 và ddof=1.
- [ ] Tôi chuẩn hóa và diễn giải Z-score.
