# VCI Benchmark Evaluation Methodology

本文档说明当前 VCI benchmark 的测评算法过程和统计逻辑，重点覆盖当前正在使用的 **pairwise evaluation + Bradley-Terry (BT)** 流程，同时说明它和原有 checklist scalar evaluation 的关系。

## 1. 评估目标

本 benchmark 的目标不是只判断某个模型单条输出“好不好”，而是比较不同模型在同一批 visual concept generation 任务上的相对能力。

当前核心比较维度包括：

- **usefulness**：输出是否符合任务目标、约束、受众、媒介、概念要求等。
- **expressiveness**：输出是否把自己的视觉概念表达得具体、清楚、可视化，而不是停留在抽象描述。
- **novelty**：输出是否提出有辨识度、不明显、非模板化的视觉创意。当前 pairwise prompt 已支持该维度，但本轮主要跑了 usefulness 和 expressiveness。

目前系统中同时存在两套评估流程：

1. **Scalar checklist evaluation**  
   每条输出按 checklist item 打 0-3 分，得到绝对分数或归一化分数。

2. **Pairwise BT evaluation**  
   对同一道题的两个模型输出进行成对比较，由 judge 判断 A/B/tie，然后用 BT 模型推断模型的相对能力。

这两套流程互相独立，pairwise 结果写入：

```text
data/runs/<run_id>/pairwise/<dimension>/
```

不会覆盖 scalar evaluation 的结果。

## 2. 输入数据结构

Pairwise 流程需要三类输入。

### 2.1 Task + checklist

路径：

```text
data/runs/<run_id>/tasks_with_checklists/<task_type>/<task_id>.json
```

每个 task JSON 通常包含：

- `task_id`
- `task_type`
- `task_subtype`
- `task_properties`
- `constraints`
- `checklists.usefulness.usefulness_checklist`
- `checklists.expressiveness.expressiveness_checklist`

其中 usefulness 和 expressiveness 的 checklist 来自前置 checklist generation 流程。

### 2.2 Extracted model outputs

路径：

```text
data/runs/<run_id>/extracted/<subject_model>/<task_id>.json
```

Pairwise 会根据维度选择不同字段作为被评估文本：

| Dimension | Evaluated field |
|---|---|
| `usefulness` | `idea` |
| `expressiveness` | `visual_description` |
| `novelty` | `idea` |

这点很重要：expressiveness 不再评估 `idea`，而是评估更具体的 `visual_description`。

### 2.3 Model pool

本轮小规模测试使用 3 个模型：

```text
gpt-4o-mini-20240718-openrouter
gpt-5.4-openrouter
qwen3-8b-openrouter
```

完整设计支持：

- 20 个 target models
- 2 个 anchor models

Anchor models 用于把相对 BT skill 映射到 0-100 的绝对量尺；如果没有 anchor，则只能输出相对排名、tier、win rate、Borda、rank probability，不能输出 anchor-calibrated absolute score。

## 3. Pairwise Judge Prompt 逻辑

Pairwise prompt 位于：

```text
prompts/evaluation/pairwise.py
```

每次 judge 比较两个响应：

```text
Response A
Response B
```

并针对一个固定 dimension 输出 JSON：

```json
{
  "dimension": "expressiveness",
  "winner": "A",
  "confidence": 0.95,
  "overall_rationale": "one or two sentences",
  "per_item_outcomes": [
    {
      "item_index": 1,
      "item": "verbatim checklist item text",
      "winner": "A",
      "confidence": 0.95,
      "evidence_a": "short quote or null",
      "evidence_b": "short quote or null",
      "rationale": "one sentence"
    }
  ]
}
```

Judge 只能输出：

- `winner = "A"`
- `winner = "B"`
- `winner = "tie"`

并且必须给出：

- overall confidence
- per-item winner
- evidence quotes
- rationale

### 3.1 Dimension-specific context

不同维度的 prompt 使用不同上下文。

#### Usefulness

Usefulness 使用 brief，因为它评估的是任务适配性：

- 是否满足 communication goal
- 是否符合 constraints
- 是否适配 audience / medium / format
- 是否保留 required source concepts

#### Expressiveness

Expressiveness **不使用 brief 来评估 task-fit**。它只比较 response 自身是否把视觉概念说清楚：

- 是否有具体 physical carrier
- 是否有清楚空间关系
- 是否有明确颜色、光线、构图
- 是否能让读者形成明确画面

这样做是为了避免 expressiveness 和 usefulness 混在一起。

#### Novelty

Novelty 使用 brief 作为“什么是 obvious”的上下文，但重点奖励 response 文本中显式呈现的新颖视觉想法。

## 4. 比较生成策略

### 4.1 模型对

对同一道题，如果有 `M` 个模型，则无序模型对数量为：

```text
C(M, 2) = M * (M - 1) / 2
```

本轮 3 个模型：

```text
C(3, 2) = 3
```

所以每道题有 3 个模型对。

### 4.2 Single judge vs double judge

当前默认策略：

| Dimension | Position-bias handling |
|---|---|
| `usefulness` | single direction + random swap |
| `expressiveness` | double judging |
| `novelty` | double judging |

#### Usefulness

每个模型对只判一次，但 A/B 顺序会随机交换。

例如某题上：

```text
gpt-5.4 vs qwen3-8b
```

可能提交为：

```text
Response A = qwen3-8b
Response B = gpt-5.4
```

记录中会保留：

- `presented_a`
- `presented_b`
- `swap_flag`

#### Expressiveness

每个模型对判两次：

```text
A vs B
B vs A
```

这样可以检测 judge 是否因为位置偏差偏向 Response A 或 Response B。

在后续图表中，expressiveness 会把这两个方向合并成一个 task-pair outcome：

- 两个方向都支持同一个模型：稳定胜利。
- 两个方向冲突、出现 tie、或不能形成一致结论：`tie_uncertain`。

## 5. Missing Output Policy

在正式 judge 前会做 preflight 检查：

```text
preflight.json
```

记录：

- missing outputs
- empty evaluated text

如果某模型在某题上的 evaluated text 为空：

- 空 response 自动输给非空 response。
- 如果两边都空，则记为 tie，confidence = 0。
- 不调用 judge，以节省成本并避免无意义比较。

## 6. Resume 与去重

所有 comparison 写入：

```text
comparisons.jsonl
```

每条 comparison 有 deterministic key：

```text
comparison_key
```

key 由以下信息生成：

- dimension
- task_id
- unordered model pair
- presented order
- repeat index
- judge model

这允许中断后 resume。

后续聚合时会按 `comparison_key` 去重，避免中断/续跑导致重复记录污染 BT 拟合和图表。

## 7. Bradley-Terry 模型

Pairwise comparison 得到一组胜负记录：

```text
winner beats loser
```

BT 模型假设每个模型有一个 latent skill：

```text
theta_i
```

模型 `i` 战胜模型 `j` 的概率为：

```text
P(i beats j) = sigmoid(theta_i - theta_j)
```

其中：

```text
sigmoid(x) = 1 / (1 + exp(-x))
```

如果 `theta_i > theta_j`，模型 `i` 更可能赢。

## 8. BT 拟合过程

当前实现位于：

```text
src/runner/pairwise_bt.py
```

BT 使用 Newton / Laplace 近似更新。

### 8.1 Loss intuition

对每条胜负记录：

```text
winner = i
loser = j
```

模型希望：

```text
theta_i - theta_j
```

越大越好。

### 8.2 Confidence weighting

Judge 输出 `confidence`，当前作为胜负样本权重：

```text
weight = confidence
```

confidence 越高，该 comparison 对 BT 参数的影响越大。

### 8.3 Prior

实现中使用一个弱高斯先验，对应：

```text
prior_precision = 1 / 10
```

它防止极端分离时 Hessian 不稳定。

### 8.4 Gauge fixing

BT 模型有一个不可识别性：

```text
theta_i -> theta_i + c
```

对所有模型同时加同一个常数 `c`，不会改变任何 pairwise 概率。

因此每轮 Newton 更新后会做：

```text
theta -= mean(theta)
```

这相当于固定：

```text
sum(theta) = 0
```

## 9. Sigma 协方差矩阵与不确定性解释

BT 拟合后，使用 Hessian 的伪逆得到 full covariance：

```text
Sigma = pinv(Hessian)
```

### 9.1 为什么 marginal SE 会虚高

以前 leaderboard 中的：

```text
bt_se = sqrt(Sigma_ii)
```

是模型 `theta_i` 的边际标准差。

但由于 BT 的整体位置不可识别，`Sigma_ii` 会包含整体平移方向的不确定性。这会导致：

```text
bt_se ≈ 1.8
```

看起来非常大，但这并不代表模型间差异不确定。

### 9.2 正确的不确定性：差值方差

模型比较真正关心的是：

```text
theta_i - theta_j
```

所以应计算：

```text
Var(theta_i - theta_j)
  = Sigma_ii + Sigma_jj - 2 * Sigma_ij
```

差值标准误为：

```text
diff_se = sqrt(Var(theta_i - theta_j))
```

当前输出已经新增：

```text
pairwise_uncertainty
```

包含：

- `theta_diff_i_minus_j`
- `diff_var`
- `diff_se`
- `z`
- `p_two_sided_normal_approx`
- `win_prob_i_beats_j`
- `corr`
- `distinguishable_95`

因此解释模型差异时，应看 `pairwise_uncertainty.diff_se`，不要看 `bt_se`。

### 9.3 当前字段兼容性

为了不破坏旧图或旧分析，`leaderboard.json` 里仍保留：

```text
bt_se
```

但同时新增：

```text
marginal_se_unidentifiable
bt_se_note
```

明确说明该 SE 包含不可识别的整体漂移，不应用于模型差异判断。

## 10. Tier 分层逻辑

旧的 tier 使用 SCC 胜负环逻辑，容易把存在少量循环胜负的模型放到同一 tier。

现在 tier 改为基于 theta 差值不确定性。

对每对模型 `(i, j)`：

```text
diff = abs(theta_i - theta_j)
threshold = 1.96 * diff_se
```

如果：

```text
diff <= threshold
```

则认为两模型在 95% 正态近似下不可区分。

然后把“不可区分”的模型连成无向图，取 connected components 作为 tier。

因此：

- 如果两个模型差异显著，它们不会在同一 tier。
- 如果一组模型两两或连通地不可区分，则放入同一 tier。

当前小规模三模型结果中，usefulness 和 expressiveness 都分成三层：

```text
Tier 1: gpt-5.4-openrouter
Tier 2: qwen3-8b-openrouter
Tier 3: gpt-4o-mini-20240718-openrouter
```

## 11. Rank Probability

Rank probability 从 full covariance 中采样：

```text
theta_sample ~ MultivariateNormal(theta, Sigma)
```

然后统计每个模型在采样中排名第 1、第 2、第 3 的频率。

虽然 Sigma 有整体漂移方向，但排名只依赖差值：

```text
theta_i - theta_j
```

所以 full covariance 采样对 rank probability 是合理的。

## 12. Bootstrap CI

Bootstrap 按 question 重采样：

1. 抽样 task/question。
2. 收集这些 question 下的 comparisons。
3. 重新 fit BT。
4. 记录每个模型的 `theta`。
5. 取分位数：

```text
p05, p50, p95
```

由于每次 fit 后都固定：

```text
mean(theta) = 0
```

bootstrap CI 不包含任意整体漂移，因此比 marginal SE 更贴近相对能力波动。

当前 BT summary 图也改为使用 bootstrap interval，而不是 marginal `bt_se`。

## 13. Anchor Calibration

如果提供：

```text
anchor_low
anchor_high
```

系统会尝试把 raw relative score 映射到 0-100。

校验规则包括：

- `anchor_low` 和 `anchor_high` 必须不同。
- anchor 不应出现在 target_models 内。
- `raw_S(anchor_high) > raw_S(anchor_low)`。
- spread 必须大于 20。

如果没有 anchor，就只输出相对指标：

- BT skill
- tier
- raw winrate
- Borda
- rank probability
- pairwise uncertainty

不输出 anchor-calibrated absolute score。

## 14. 输出文件说明

每个 dimension 的核心输出目录：

```text
data/runs/<run_id>/pairwise/<dimension>/
```

### 14.1 `comparisons.jsonl`

Raw pairwise judge records。

每行是一条 comparison，包括：

- `comparison_key`
- `task_id`
- `task_type`
- `task_subtype`
- `candidate_left`
- `candidate_right`
- `presented_a`
- `presented_b`
- `swap_flag`
- `winner`
- `confidence`
- `per_item_outcomes`
- `raw_judge_text`

### 14.2 `leaderboard.json`

聚合后的主结果，包括：

- `leaderboard`
- `tiers`
- `tier_method`
- `pairwise_uncertainty`
- `anchor_calibration`
- `comparison_count`
- `judge_call_count`

### 14.3 `bt_state.json`

BT 内部状态：

- `models`
- `theta`
- `sigma`
- `pairwise_uncertainty`
- `expected_winrate`

### 14.4 `metadata.json`

记录运行参数：

- judge model
- json repair model
- workers
- seed
- budget_per_question
- double_judge
- task count
- model pool

### 14.5 `preflight.json`

记录 missing / empty outputs。

## 15. 图表分析口径

重新设计后的图表输出到：

```text
analysis/figures/<run_id>_pairwise_<dimension>_win_dist/
```

### 15.1 `01_head_to_head_matrix.png`

主模型对比矩阵。

行是 focal model，列是 opponent。

每格显示：

```text
wins-losses-uncertain
win_rate
```

其中：

```text
win_rate = (wins + 0.5 * uncertain) / total
```

### 15.2 `02_head_to_head_by_task_type.png`

按 task_type 分面展示 head-to-head 结果。

用于回答：

```text
哪个模型在哪类任务上输给谁？
```

### 15.3 `03_task_type_win_share.png`

按 task_type 展示 winner 分布。

每个 task_type 内，所有 task-pair outcome 被分成：

- gpt-5.4 win
- qwen3-8b win
- gpt-4o-mini win
- uncertain

其中 `uncertain` 表示：

- usefulness 中：judge tie、重复续跑冲突、或没有稳定胜者。
- expressiveness 中：双向 judge 不一致、出现 tie、或无法合并成稳定胜负。

`uncertain` 越高，说明这个 task_type 下模型差异更小，或者 judge 对顺序/表述更敏感。

### 15.4 `04_subtype_win_heatmap.png`

按 task_subtype 展示更细粒度的 winner share。

用于发现：

```text
某模型是不是只在特定子任务上强？
```

### 15.5 `05_dominant_model_by_task.png`

每个 task 有 3 个模型对。

统计某个模型在该 task 的 pairwise wins 是否最多。

如果一个模型赢得最多 pair，则该 task 的 dominant model 是它。

如果多个模型并列或全部不确定，则记为 tie/uncertain。

### 15.6 `06_bt_vs_observed_summary.png`

左侧展示 BT skill 和 bootstrap interval。

右侧展示 observed task-pair win rate。

它用于检查：

```text
BT 排名是否和直接观察到的胜率一致？
```

### 15.7 `07_expressiveness_double_judge_diagnostics.png`

仅 expressiveness 有。

展示：

- 不同模型对的双向 judge agreement rate。
- 不同 task_type 的 conflict / uncertain share。

用于检测：

- position bias
- judge instability
- 模型差异是否过于接近

## 16. CSV Summary

每个 win_dist 图表目录还输出 CSV：

### 16.1 `task_pair_results.csv`

每行一个 task-pair：

```text
(dimension, task_id, model_i, model_j)
```

包括：

- winner_model
- loser_model
- outcome
- raw_call_count
- model_i_call_wins
- model_j_call_wins
- tie_calls
- mean_confidence
- stable_agreement

这是最重要的分析表。

### 16.2 `head_to_head_summary.csv`

每行一个有向模型对：

```text
row_model vs column_model
```

包括：

- wins
- losses
- ties_uncertain
- total_task_pairs
- win_rate_with_ties_half

### 16.3 `task_type_summary.csv`

按 task_type 统计各模型 win share 和 uncertain share。

### 16.4 `subtype_summary.csv`

按 task_subtype 统计各模型 win share 和 uncertain share。

### 16.5 `pairwise_uncertainty.csv`

BT 差值不确定性表：

- theta difference
- diff SE
- z
- approximate p-value
- covariance correlation
- distinguishability flag

这是解释 tier 和模型差异显著性的关键表。

### 16.6 `dominant_model_by_task.csv`

每行一个 task，记录该 task 上哪个模型是 dominant winner。

## 17. 当前小规模测试的解释

本轮三模型、400 task、两个维度的结果可以这样读：

### 17.1 Usefulness

BT tier：

```text
Tier 1: gpt-5.4-openrouter
Tier 2: qwen3-8b-openrouter
Tier 3: gpt-4o-mini-20240718-openrouter
```

说明在 usefulness 上，三个模型的相对差异都超过了 `1.96 * diff_se` 阈值。

### 17.2 Expressiveness

BT tier：

```text
Tier 1: gpt-5.4-openrouter
Tier 2: qwen3-8b-openrouter
Tier 3: gpt-4o-mini-20240718-openrouter
```

Expressiveness 的 pairwise uncertainty 表明：

- gpt-5.4 明显强于另外两个模型。
- qwen3-8b 与 gpt-4o-mini 的差距较小，但仍达到当前 95% 正态近似下的 distinguishable 标准。

同时 expressiveness 的 `uncertain` task-pair 比 usefulness 更高，因为它使用 double judging；双向结果一旦冲突就会记为 uncertain。

## 18. 推荐汇报口径

如果要在论文/报告中描述这套算法，可以用以下口径：

> We evaluate generated visual-concept responses using a pairwise comparison protocol. For each task and evaluation dimension, responses from two models are compared by a judge model under a dimension-specific rubric. Usefulness comparisons are judged once with randomized presentation order, while expressiveness and novelty use double judging in both A/B and B/A orders to diagnose position bias. Pairwise outcomes are aggregated with a weighted Bradley-Terry model, where judge confidence is used as the comparison weight. Since BT skills are identifiable only up to an additive constant, uncertainty is reported for skill differences, using `Var(theta_i - theta_j) = Sigma_ii + Sigma_jj - 2 Sigma_ij`, rather than marginal `sqrt(Sigma_ii)`. Model tiers are defined by pairwise indistinguishability under a normal approximation. We additionally report raw win rates, Borda scores, rank probabilities, bootstrap intervals, task-type win distributions, and double-judge agreement diagnostics.

## 19. 主要注意事项

1. **不要用 marginal `bt_se` 判断模型差异。**  
   它包含 BT 位置漂移，应使用 `pairwise_uncertainty.diff_se`。

2. **不要把 uncertain 当作模型失败。**  
   它表示 judge 没有形成稳定胜负，尤其在 expressiveness 的 double judging 中很常见。

3. **没有 anchor 时不能说绝对分数。**  
   当前三模型小测试只支持相对排名和相对 skill。

4. **图表主口径是 task-pair，不是 raw judge call。**  
   Raw judge call 可用于诊断，但模型胜负分布应看合并后的 `task_pair_results.csv`。

5. **完整 20+2 模型池需要更高预算。**  
   小规模三模型每题只有 3 个 pair；完整 22 模型每题有 231 个 pair，若 expressiveness 双向 judge，则一轮全覆盖需要 462 次 judge/题。
