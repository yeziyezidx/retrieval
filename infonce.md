```python
# [B, neg+2, D]
sentences = torch.stack(split_tensors, dim=0)
# base q->d similarities (includes own positive and all in-batch documents)
queries = sentences[:, 0].squeeze(1)  # [B, D]
docs_all = sentences[:, 1:].reshape(-1, sentences.size(2))  # [B*(neg+1), D]
qd_matrix = torch.matmul(queries, docs_all.T)  # [B, B*(neg+1)]
# target indices: start of each group's document block (its positive)
labels = torch.tensor(range(0,
                            sentences.size(0) * (sentences.size(1) - 1),
                            sentences.size(1) - 1)).view(-1).to(sentences.device)

logits_list = [qd_matrix]+[qq_matrix] + [dd_matrix]
```


### 1. similarity_matrix 的 shape

假设：
- 全局 batch size = 8（8 个 query，每个 query 有 1 个 positive + 2 个 hard negative）
- 每个 query 参与的 doc 数 = 1（pos）+ 2（neg）= 3
- 你启用了 qd、qq、dd 三个分数块

#### 1.1 qd_matrix
- shape: (8, 24)  
  - 8 个 query，每个 query 对所有 8 组 doc（每组 3 个 doc）做点积
  - 8 * 3 = 24

#### 1.2 qq_matrix
- shape: (8, 8)  
  - 8 个 query，两两点积（排除自己时对角线为 -inf）

#### 1.3 dd_matrix
- shape: (8, 24)  
  - 8 个 positive doc，对所有 24 个 doc 做点积

#### 1.4 总的 similarity_matrix
- shape: (8, 24 + 8 + 24) = (8, 56)

---

### 2. labels 的构造

`labels = torch.tensor(range(0, sentences.size(0) * (sentences.size(1) - 1), sentences.size(1) - 1))`

- `sentences.size(0)` = 8（batch size）
- `sentences.size(1)` = 4（query, pos, neg1, neg2）
- `sentences.size(1) - 1` = 3（每组 doc 数）

所以 `range(0, 24, 3)` 得到 `[0, 3, 6, 9, 12, 15, 18, 21]`，长度为 8。

#### 2.1 这是什么意思？
- 这表示每个 query 的正样本在 qd_matrix（前 24 列）中的位置。
- 例如，第 0 个 query 的正样本在第 0 列，第 1 个 query 的正样本在第 3 列，以此类推。

#### 2.2 为什么 labels 只有 8 个？
- 因为 batch size 是 8，每个 query 只对应一个正样本 label。
- 交叉熵损失会把每一行的 label 作为该行的“正确类别”索引。

---

### 3. shape 不一致的原因

- `similarity_matrix` shape 是 (8, 56)
- `labels` shape 是 (8,)

这其实是对的，`nn.CrossEntropyLoss()` 期望 input 是 (N, C)，target 是 (N,)，即每个样本一个类别索引。

---

### 4. 总结

- `labels` 里的每个值，指明了该 query 在 similarity_matrix 这一行中，哪个位置是正样本（通常在 qd_matrix 的 block 起始位置）。
- 其余位置（包括 hard negative、in-batch negative、qq、dd）都作为负样本。
- 这样可以实现“每个 query 只把自己的 positive doc 作为正，其余全部为负”的 InfoNCE 训练目标。

---

### 5. 直观例子

假设只用 qd_matrix，`similarity_matrix` shape 就是 (8, 24)，labels 就是 `[0, 3, 6, 9, 12, 15, 18, 21]`，每个 label 指向自己 positive doc 的列。

加上 qq、dd 后，sim matrix 列数变多，但 label 依然指向 qd block 的正样本位置。

---


### 6. 推导以及关系梳理

关系梳理如下：

1. **logit**  
   - 是模型输出的“未归一化分数”，可以是任意实数。  
   - 例如：`logits = model(x)`，shape 通常为 (batch, num_classes)。

2. **softmax**  
   - 将 logits 转换为概率分布，归一化到 [0, 1]，且所有类别概率和为 1。  
   - 公式：$\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_j e^{x_j}}$  
   - 代码：`probs = F.softmax(logits, dim=1)`

3. **prob**  
   - 就是 softmax 后的结果，表示每个类别的概率。  
   - 例如：`probs[i, k]` 是第 i 个样本属于第 k 类的概率。

4. **log_prob**  
   - 概率的对数，常用于交叉熵等损失。  
   - 代码：`log_probs = F.log_softmax(logits, dim=1)`  
   - 公式：$\log p_i = x_i - \log \sum_j e^{x_j}$

5. **loss (KL散度)**  
   - 对比预测概率分布和理想概率分布之间的信息熵的差值（互信息） 

KL 散度（Kullback-Leibler Divergence）和交叉熵的推导如下：
logit → softmax → prob → log(prob) → cross entropy loss

即：
1. logits（模型输出）
2. softmax 得到概率分布
3. log_softmax 得到 log 概率
4. cross entropy 只取 label 指定的 log 概率并取负均值

---

**PyTorch 代码示例：**

```python
logits = model(x)  # (N, C)
probs = F.softmax(logits, dim=1)  # (N, C)
log_probs = F.log_softmax(logits, dim=1)  # (N, C)
loss = F.cross_entropy(logits, labels)  # 标准分类/InfoNCE损失
#等价于loss = 1*log_probs(p_pred_label=1) = 1*log_probs(p_pred_pos) + sum(0*log_probs(p_pred_neg))
```

---
## Loss关系梳理
### 1. 定义

- 理想概率分布（真实分布）：$p_{\text{true}} = [p_{\text{true},1}, ..., p_{\text{true},C}]$
- 预测概率分布（模型输出）：$p_{\text{pred}} = [p_{\text{pred},1}, ..., p_{\text{pred},C}]$

#### KL 散度
KL 散度衡量预测分布和真实分布的“距离”(也就是预测概率分布编码和理想编码之间的距离）（也就是预测概率分布和理想概率分布之间的信息熵的差值（互信息))

$$
D_{KL}(p_{\text{true}} \parallel p_{\text{pred}}) = \sum_{i=1}^C p_{\text{true},i} \log \frac{p_{\text{true},i}}{p_{\text{pred},i}}
$$

$$
D_{KL}(p_{\text{true}} \parallel p_{\text{pred}}) = H(p_{\text{true}}, p_{\text{pred}}) - H(p_{\text{true}})
$$
由于 $$H(p_{\text{true}}) $$ 是固定值，不涉及到梯度优化，所以通常只保留交叉熵，也就是$$D_{KL}(p_{\text{true}} \parallel p_{\text{pred}}) = H(p_{\text{true}}, p_{\text{pred}})$$


#### 交叉熵公式

$$
H(p_{\text{true}}, p_{\text{pred}}) = -\sum_{i=1}^C p_{\text{true},i} \log p_{\text{pred},i}
$$

#### 熵公式

$$
H(p_{\text{true}}) = -\sum_{i=1}^C p_{\text{true},i} \log p_{\text{true},i}
$$

---


---

### 2. One-hot 情况（分类）

对于分类任务，$p_{\text{true}}$ 是 one-hot 向量（比如第 $k$ 类为 1，其余为 0）：

$$
p_{\text{true},i} =
\begin{cases}
1, & i = k \\
0, & i \neq k
\end{cases}
$$

此时：

$$
H(p_{\text{true}}, p_{\text{pred}}) = -\log p_{\text{pred},k}
$$

KL 散度也简化为：

$$
D_{KL}(p_{\text{true}} \parallel p_{\text{pred}}) = -\log p_{\text{pred},k} - ( -\log 1 ) = -\log p_{\text{pred},k}
$$

也就是 $$-\log p_{\text{pred},k}=-\log softmax_{\text{pred},label=1}$$
也就是 PyTorch 的 `F.cross_entropy(logits, labels)`
---

### 3. InfoNCE
Dense Retrieval/InfoNCE 的 loss 形式
$$
\text{loss} = -\log \frac{e^{\text{pos}}}{e^{\text{pos}} + \sum e^{\text{neg}}}
$$
而softmax 的公式如下：

$$
\text{softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^C e^{x_j}}
$$

这正是
$$
\text{lossInfoNCE} = -\log softmax{\text{ pos}}$$
也就是 CrossEntropy

在 PyTorch 的 dense retrieval/InfoNCE 场景下，每一行 logits 都会用这个公式归一化，参与分母的可以是 qd/qq/dd 拼接后的所有分数。
这正是 cross entropy 的 softmax 形式。  
- logits 的每一行：第 $i$ 行是第 $i$ 个 query 对所有 doc（正+负）的相似度
- label 的每一行：指明正样本在 logits 这一行的哪一列

---

### 4. 多分块拼接（qd, qq, dd）时

- 你把 qd、qq、dd 拼到一起，logits 变成 (N, C)，C=qd+qq+dd
- label 只指向 qd block 里正样本的那一列
- 计算 loss 时，softmax 会对所有列（qd+qq+dd）归一化
- 但 loss 只会取 label 指定的那一列的概率（即正样本）

**所以：**
- qq、dd 只是作为“额外负样本”参与 softmax 分母
- loss 只关心 label 指定的那一列（正样本）的概率

---


### 5. 总结

- cross entropy 只会对 label 指定的那一列做 $p \log p$，其它列只参与 softmax 分母
- dense retrieval/InfoNCE 的 loss 本质就是 softmax over all candidates，label 指定正样本
- qq、dd 只是“扩充了负样本池”，不会被当作正样本

---


