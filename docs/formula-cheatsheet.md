# Bảng công thức nhanh

## Đại số tuyến tính

- Dot product: $\mathbf{x}^T\mathbf{y}=\sum_i x_i y_i$.
- Matrix product: $(\mathbf{A}\mathbf{B})_{ij}=\sum_k A_{ik}B_{kj}$.
- Determinant: $\det(\mathbf{A}\mathbf{B})=\det(\mathbf{A})\det(\mathbf{B})$.
- Rank-nullity: $\mathrm{rank}(\mathbf{A})+\mathrm{nullity}(\mathbf{A})=n$ với $\mathbf{A}\in\mathbb{R}^{m\times n}$.
- Eigendecomposition: $\mathbf{A}=\mathbf{V}\mathbf{\Lambda}\mathbf{V}^{-1}$ khi chéo hóa được. Nếu $\mathbf{A}$ đối xứng, có thể chọn $\mathbf{Q}$ trực giao và viết $\mathbf{A}=\mathbf{Q}\mathbf{\Lambda}\mathbf{Q}^T$.
- SVD: $\mathbf{A}=\mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$; truncated error $\|A-A_k\|_F^2=\sum_{i>k}\sigma_i^2$.
- Cholesky: $\mathbf{A}=\mathbf{L}\mathbf{L}^T$ khi $\mathbf{A}$ đối xứng xác định dương.
- Norm: $\|\mathbf{x}\|_p=(\sum_i|x_i|^p)^{1/p}$ với $p\ge1$; $\|\mathbf{A}\|_F=\sqrt{\sum_{ij}A_{ij}^2}$.

## Giải tích ma trận

- $\nabla_{\mathbf{x}}(\mathbf{a}^T\mathbf{x})=\mathbf{a}$.
- $\mathbf{J}_{\mathbf{A}\mathbf{x}}=\mathbf{A}$.
- $\nabla_{\mathbf{x}}\|\mathbf{A}\mathbf{x}-\mathbf{b}\|_2^2=2\mathbf{A}^T(\mathbf{A}\mathbf{x}-\mathbf{b})$.
- $\nabla_w\frac{1}{2N}\|Xw-y\|_2^2=X^T(Xw-y)/N$; $H=X^TX/N$.
- Jacobian chain rule: $J_{f\circ g}=J_fJ_g$; reverse gradient: $\nabla_xL=J_g^T\nabla_yL$.
- Newton step: solve $Hp=-g$, then $x_{new}=x+p$.
- $\nabla_{\mathbf{X}}\mathrm{tr}(\mathbf{A}\mathbf{X})=\mathbf{A}^T$.
- Central difference: $f'(x)\approx [f(x+h)-f(x-h)]/(2h)$.
- Mini-batch gradient: $g_B(w)=|B|^{-1}\sum_{i\in B}\nabla\ell_i(w)$; update $w\leftarrow w-\eta g_B(w)$.
- Momentum: $v_t=\beta v_{t-1}+g_t$, $w_{t+1}=w_t-\eta v_t$.
- Adam: $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, then bias-correct and divide by $\sqrt{\hat v_t}+\epsilon$.

## Xác suất và ước lượng

- Bayes: $p(\theta\mid x)=p(x\mid\theta)p(\theta)/p(x)$.
- $\mathrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$.
- $H(p)=-\sum_xp(x)\log p(x)$; $H(p,q)=H(p)+D_{KL}(p\|q)$.
- $D_{KL}(p\|q)=\sum_xp(x)\log\frac{p(x)}{q(x)}\ge0$.
- MLE (quan sát độc lập): $\hat\theta=\arg\max_\theta\sum_i\log p(x_i\mid\theta)$.
- MAP: $\hat\theta=\arg\max_\theta[\log p(D\mid\theta)+\log p(\theta)]$.
- Standard error of the sample mean: $SE(\bar x)=s/\sqrt n$.
- Bootstrap percentile interval: quantiles of $\hat\theta^*$ computed from resamples with replacement.
- Logistic regression NLL from logits: $N^{-1}\sum_i[\log(1+e^{z_i})-y_i z_i]$; implement the first term with `np.logaddexp(0, z)`.

