# Bài 24 — SGD, Mini-batch, Momentum và Adam

Các bài trước suy ra gradient cho một objective. Trong huấn luyện mô hình, objective thường là trung bình loss trên nhiều mẫu; tính gradient toàn bộ dữ liệu ở mỗi bước có thể tốn kém. Bài này dùng một mẫu hoặc một mini-batch để xấp xỉ gradient, rồi so sánh ba cách cập nhật tham số.

Tài liệu đi kèm: [thực hành NumPy](practice.ipynb).

## Mục tiêu

- Phân biệt full-batch gradient, stochastic gradient và mini-batch gradient.
- Viết một vòng lặp huấn luyện có shuffle, batch cuối và seed rõ ràng.
- Giải thích vai trò của learning rate và batch size.
- Cài và so sánh SGD, momentum và Adam trên cùng bài toán.
- Đọc loss để phát hiện learning rate quá lớn hoặc cập nhật không ổn định.

## 1. Gradient từ một phần dữ liệu

Với $N$ mẫu, empirical risk là

$$L(w)=\frac1N\sum_{i=1}^N\ell_i(w),\qquad
\nabla L(w)=\frac1N\sum_{i=1}^N\nabla\ell_i(w).$$

Full-batch gradient dùng toàn bộ $N$ mẫu ở mỗi bước. Với chỉ số $i$ lấy đều từ tập dữ liệu, gradient của một mẫu $\nabla\ell_i(w)$ là một ước lượng không chệch của gradient đầy đủ. Mini-batch $B$ cho

$$g_B(w)=\frac1{|B|}\sum_{i\in B}\nabla\ell_i(w).$$

Batch lớn thường giảm nhiễu của gradient nhưng tăng chi phí mỗi bước và bộ nhớ. Batch nhỏ cho nhiều bước cập nhật hơn trên cùng số mẫu, song loss từng bước dao động nhiều hơn. Khi shuffle từng epoch và giữ cả batch cuối, mỗi mẫu vẫn được dùng.

## 2. SGD và learning rate

SGD cập nhật $w_{t+1}=w_t-\eta g_B(w_t)$, với $\eta>0$ là learning rate. Nếu $\eta$ quá nhỏ, loss giảm chậm; nếu quá lớn, loss có thể dao động hoặc tăng. Một epoch là một lượt xử lý hết dữ liệu, không phải một bước gradient.

Khi so hai cấu hình, giữ nguyên cách chia train/validation, seed và objective. Theo dõi loss trên dữ liệu huấn luyện và đánh giá riêng trên validation. Không chọn learning rate bằng cách nhìn vào test set.

## 3. Momentum

Momentum làm trơn hướng cập nhật qua thời gian:

$$v_t=\beta v_{t-1}+g_t,\qquad w_{t+1}=w_t-\eta v_t,$$

với $0\le\beta<1$. $v_0=0$ là khởi tạo thường dùng. Momentum có thể giảm dao động ở những hướng có độ cong khác nhau, nhưng không sửa một objective sai hoặc một learning rate bất hợp lý.

## 4. Adam

Adam duy trì trung bình động của gradient và bình phương gradient:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2.$$

Do các trung bình bắt đầu từ 0, dùng hiệu chỉnh độ chệch

$$\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad
\hat v_t=\frac{v_t}{1-\beta_2^t},\qquad
w_{t+1}=w_t-\eta\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}.$$

Các phép bình phương, căn và chia ở đây được thực hiện theo từng tọa độ. $\epsilon$ giữ mẫu số khác 0. Adam là lựa chọn thực dụng, không bảo đảm luôn tốt hơn SGD; cần theo dõi validation và nêu rõ cách regularize.

## Lỗi thường gặp

| Lỗi thường gặp | Cách nhận biết / khắc phục |
|---|---|
| Coi mỗi batch là một epoch | Đếm số mẫu đã xử lý trong một lượt dữ liệu. |
| Bỏ sót phần dư khi $N$ không chia hết cho batch size | Dùng `range(0, N, batch_size)` và batch cuối ngắn hơn. |
| Shuffle dữ liệu nhưng không ghép lại $X$ với $y$ | Shuffle chỉ số rồi lấy cả hai bằng cùng chỉ số. |
| So loss giữa optimizer khác nhau trên batch khác nhau | Đo full training/validation loss tại cùng nhịp. |
| Chọn cấu hình bằng test set | Dành validation cho lựa chọn; chỉ báo cáo test sau cùng. |

## Tự kiểm tra

1. Khi lấy đều một mẫu, vì sao gradient mẫu là ước lượng không chệch?
2. Batch size ảnh hưởng thế nào đến nhiễu và chi phí mỗi bước?
3. Momentum lưu đại lượng nào?
4. Vì sao Adam hiệu chỉnh $m_t$ và $v_t$ trong các bước đầu?
5. Nếu training loss tăng mạnh sau mỗi bước, tham số nào cần kiểm tra trước?

<details>
<summary>Đáp án ngắn</summary>

1. Kỳ vọng theo chỉ số mẫu bằng trung bình gradient trên toàn bộ dữ liệu.
2. Batch lớn giảm nhiễu nhưng tăng chi phí; batch nhỏ rẻ hơn mỗi bước nhưng dao động hơn.
3. Trung bình động của gradient.
4. Vì moment bắt đầu từ 0 nên bị lệch về 0 trong giai đoạn đầu.
5. Learning rate, sau đó kiểm tra gradient, scale dữ liệu và objective.

</details>

## Checklist

- [ ] Tôi tính batch gradient từ đúng cặp dữ liệu và nhãn.
- [ ] Tôi không bỏ batch cuối và dùng seed có thể tái lập.
- [ ] Tôi giải thích được SGD, momentum và Adam bằng công thức cập nhật.
- [ ] Tôi chọn cấu hình bằng validation thay vì test.
