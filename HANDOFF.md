# 项目交接：WSB 晒单贪婪/恐惧指数（CISC 5800）

更新于 2026-12-05 · Rongda Kang
在线版（带图，可编辑和评论）：https://claude.ai/artifact/QmavWHCFeczFjAkpyVyJfb

## 1. 项目概况与当前状态

本项目检验"别人贪婪我恐惧"：用 r/wallstreetbets（WSB）的晒单帖构建分方向的贪婪/恐惧指数，预测个股和大盘的大跌与反弹。代码已放进本仓库并发布到 GitHub。整条流程已在 2024 年 10 月至 2025 年 10 月的窗口上用真实数据跑通（PoC，结果见第 3 节，它只验证流程，不下结论）。全量抓取（329,020 条）和全量 OCR 都已完成。

| 项目 | 内容 |
| --- | --- |
| 课程 | CISC 5800 Machine Learning，Fordham University |
| 作者 | Rongda Kang（rkang11@fordham.edu），个人项目 |
| 提交方式 | 只交 GitHub repo，所有材料放在里面 |
| 期末报告 | IEEE 格式，至少 6 页，12 月 14 日截止 |
| 展示 | 学期最后一节课（预计 12 月 7 日，待确认） |
| 当前阶段 | 第 5 周（11 月 30 日–12 月 6 日），比原计划晚约一周半 |

- 已完成：选题、IEEE 格式提案、仓库框架、帖子抓取脚本和测试；一个月试抓（接口格式已确认）；OCR 可行性测试。
- PoC 已跑通（31,289 条帖子，大盘加 9 只股票）：代码提取和交易日对齐、12 个标的的价格、24,386 条带图帖子的 OCR、VADER 和 FinBERT、每日指数、领先还是回声的检验、走步模型，只用文字和加上 OCR 各跑一遍。
- 金标准改成 50 条核对（12 月 2 日，作者没有时间标 300–500 条）：12 月 5 日作者已标完，结果见下面"50 条核对已打分"和第 2 节。方向分类器（`src/train_direction.py`，只用模拟数据测过）因此不用，列为后续工作。做法见第 2 节"标签准确率怎么测"。
- 全量抓取已完成（11 月 2 日）：714 个窗口全部完成，329,020 条（Gain 217,048，Loss 111,972），没有重复 id，没有作者字段。代码提取和交易日对齐也跑完了，留下 329,015 条。
- 全量 OCR 已完成（11 月 3 日）：180,372 条带图的帖子全部有记录，没有重复，没有遗漏（24,386 条沿用 PoC 的结果）。第一次运行有 41 条因网络问题没读到，重跑一次后全部读完。197,324 张图（每条最多 3 张）里读出 120,184 张（60.9%）；至少读出一张图的帖子占 60.2%，按年 52–69%，2020 年最低。所以图片失效不只是年代久远造成的，被删的帖子很可能占了大头（见第 3 节的小样本）。全量的覆盖率要等标注后重算。
- 股票代码核对已完成（11 月 5 日）：补了停用词、退市和改名清单，规则改过两轮，最后一轮抽查 93 条完全正确（见第 6 节第 1 步）。股票池里 `LINE`、`TD` 被移出，`SNAP`、`ZOM` 补进来。找到代码的帖子从 30.9% 升到 34.0%，大盘帖从 7,713 条增加到 8,567 条。PoC 用的是旧规则，没有重跑。
- 全量价格已下载（12 月 2 日，到 12 月 2 日为止，所以 2026 年 10 月的帖子也有完整的未来 20 个交易日）：
    - 股票池 50 只里 48 只有价格，另有 SPY、QQQ、VIX。
    - NAKD、WISH、ZOM 在雅虎上用现在的代码（CENN、LOGC、ZOMDF）接上了历史价格，人工核对过（WISH 的上市首日收盘价对得上）。
    - 没有价格的两只：BBBY（代码被另一家公司重新启用）和 APHA（2021 年并入 Tilray）。这两只都是崩盘或并购的股票，属于幸存者偏差，要写进局限。
    - COIN、HOOD、WISH 上市比第一次被提到晚，价格从上市日算起。
- 全量方向标注已完成（12 月 2 日）：
    - 329,015 条帖子里判断出方向的有 16.4%（押涨 11.5%，押跌 4.9%）。由截图决定的 29,570 条，标题 20,097 条，正文 4,344 条。文字和截图都能判断的 5,659 条里，91.4% 结论一致。
    - 大盘帖（包括截图读出的代码）有 12,047 条，其中 60.1% 有方向。
    - 2021 年只有 10.8% 有方向，大量 GameStop 帖只表态不写仓位。其余年份是 17–29%。
- 核对样本已生成（12 月 2 日）：50 条，打开 `data\interim\gold_check.html` 标注（见第 5 节）。之前生成的 500 条金标准页 `gold_labeler.html` 不再使用。
- 全量 VADER 和 FinBERT 已完成（12 月 2 日）：VADER 有 45.3% 的帖子完全中性，FinBERT 把 84.7% 判成中性。FinBERT 读不懂 WSB 的俚语，报告里要写明。
- 每日指数已建（12 月 2 日）：大盘加 48 只有价格的股票，共 1,718 个交易日。
    - 大盘在测试年之前 95.8% 的交易日有帖子，z 分数只有前 60 天的预热期是空的（3.5%）。
    - 个股很稀疏。测试年之前，有帖子的交易日达到四成的只有 8 只：TSLA 86%、NVDA 59%、AAPL 54%、AMD 50%、GME 47%、AMZN 46%、PLTR 41%、AMC 41%。其余 40 只都在 36% 以下。
    - 作者已决定个股面板只用这 8 只，按日计算（见第 2 节"全量分析前定下的设置"）。
- 测试年之前的探索已跑完（12 月 2 日）：领先/回声检验和走步模型，大盘和 8 只股票的面板。初步结果：分方向的指数是跟着价格走的回声，没有增量预测力。详见第 3 节开头。
- 测试年已跑，只跑了一次（12 月 2 日）：大盘主检验的 8 个区间全部覆盖 0，和探索结果一致。250 天在领先/回声检验里最多只能得到 Holm 后 0.061，所以 greed 和 fear 判为 none，方向仍和回声一致。详见第 3 节。
- 图和展示稿已做（12 月 5 日）：
    - `src/make_figures.py` 从已保存的结果画 5 张图到 `results/figures/`：2025 年 4 月的押涨/押跌 Gain 帖、指数和前后 SPY 收益的相关、主检验的 AUC 差（探索和测试年）、只用价格的模型逐年 AUC、消融实验（价格加全部 Reddit vs 只用价格，6 个模型）。逐年那张会在测试年之前的数据上重跑一次走步模型，测试年只读已保存的分数，不重跑。
    - 展示要在 5 分钟左右讲完（12 月 5 日作者确认）。展示稿共 23 页，页面英文、讲稿中文：https://claude.ai/artifact/B5pLX5qb1SmUFHBtzL9Av5 。前 9 页是正式讲解（封面、Gain 不等于贪婪、四类、数据怎么来的、两个检验、回声、没有增量、还探索了什么、结论），讲稿标了每页的秒数，合计约 4 分 55 秒；之后是一页"Backup"分隔页和 13 页备用页，回答问题时用（12 月 5 日晚上又加了"更深入的检验"和校准图两页）。12 月 5 日深夜按作者要求，把数据流程页从备用页挪进正式讲解并简化成 5 步（抓取、对齐、读截图、判方向、建指数），新加"What else we explored"一页，用 6 格汇总其他持有期、四组稳健性检验、六个模型、截图时效、文本模型和反馈循环（后四项标了星号，是看完主结果后加的探索性分析）。要交的 PowerPoint 版在 `reports/presentation.pptx`：同样 23 页、同样的图，中文讲稿放在每页的备注里，前 9 页一节（Talk），备用页另一节（Backup）；它是 12 月 5 日晚上按展示稿内容用 pptxgenjs 重新排的，以后改了展示稿要同步改它。12 月 5 日按评审意见加了 4 页：防泄露的时间线、稳健性检验、消融实验、为什么没有预测力（误差分析，只是和数据一致的解释，不是正式检验）；备用页最后一页“next-steps”加了反馈循环这个未来方向。50 条核对的结果在"label-quality"那页。
- 50 条核对已打分（12 月 5 日，`src/score_label_check.py`，结果在 `results/direction/`）：加权精确率 90.8%（95% 区间 79.6%–95.9%），高于事先定的 80% 线，按事先的读法标签够用。严格版（"看不出"算错）69.7%（56.4%–79.1%）。押涨 21/21 全对，押跌 9/13。详见第 2 节"核对结果"。
- 稳健性检验已跑（12 月 5 日，只用测试年之前的数据，大盘）：去掉 2021 年 1–2 月 GameStop、只用文字标签、只用截图标签（探索性）、按波动率调整的阈值。greed 和 fear 在每一组都还是回声；主检验 32 个区间里 30 个覆盖 0，一个偏正一个偏负。零结果不变。详见第 3 节"稳健性检验"。
- 消融实验（12 月 5 日，看过结果后才加，算探索性，只用测试年之前的数据）：只用价格、只用 Reddit、价格加全部 Reddit、价格加 Reddit 但每次去掉一组，6 个模型（原来 4 个加随机森林和梯度提升树）。详见第 3 节"消融实验"。
- 更深入的检验（12 月 5 日晚上，作者要求，全部探索性，只用测试年之前的数据）：8 只股票面板上的四组稳健性检验、去掉旧截图、只用新截图、用文本模型扩大方向标签、反馈循环初探，加上校准图。零结果都没有变。详见第 3 节"更深入的检验"。
- 未开始：校准图、回测、报告正文。

## 2. 研究设计（已定）

核心检验：扣掉价格本身的信息后，分方向的晒单指数能不能多预测出未来 20 个交易日的大跌和大反弹。

**假设**

- H1（贪婪）：某只股票的"押涨赚钱"晒单异常多时，未来 20 个交易日大跌的概率更高。
- H2（恐惧）："押涨亏钱"和"押跌赚钱"的晒单异常多时，大反弹的概率更高。
- 两个假设都在个股层面和大盘层面（SPY、QQQ 的晒单）各检验一次。结果为零（晒单只是跟着价格走）也是有效结论。

**四类晒单**：盈亏由 flair 直接给出，只有方向需要模型判断。

| 方向 | Gain（赚钱） | Loss（亏钱） |
| --- | --- | --- |
| 押涨（看涨期权、持有正股） | 贪婪、狂欢 | 多头投降 |
| 押跌（看跌期权、做空、反向 ETF） | 恐慌中的赢家 | 空头被轧 |

**指数**：按"股票 × 交易日"和"大盘 × 交易日"统计四类数量，除以当天帖子总数，再相对过去 60 天做标准化。总讨论量单独保留，用来控制"热度"。我们只抓了 Gain/Loss 帖，所以"帖子总数"和"总讨论量"都指这两类。判断不了方向的帖子单独算"未知"：四类占比只在判断出方向的帖子里算，覆盖率另作控制变量，否则覆盖率的变化会被当成情绪变化。

**`fear` 的两个部分（2026-11-02 定，当时全量结果还没出来）**

- 问题：把押跌赚钱算作恐惧没有直接的文献依据，是本项目的假设。文献研究的是开仓：买 put 可能是防护，也可能是押下跌，或者出于恐惧。Pan & Poteshman 2006 发现买方开仓的 put/call 比越高，股票之后越弱，这和"恐惧之后反弹"的方向相反；Lakonishok 等人的工作稿说买入 put 只占期权活动的一小部分。我们量的是赚到钱之后才发的帖子，所以它可能代表恐惧、空头判断对了，或者只是大盘刚跌过。
- 做法：H2 和主检验不变，`fear` 仍是主列，主检验的 Holm 范围也不变。另加 `bull_loss_share` 和 `bear_gain_share` 两列，它们相加等于 `fear`。这两列作为次要检验，单独一组 Holm，结果写到 `*_fear_parts_*` 文件。模型里多一组 `tone_gain_split_fear`（把 `fear` 换成这两列），也算次要对比。
- 不预设符号：检验本来就是双向的，报告要写明对立假设"空头判断对了，之后继续跌"。
- 必须如实披露：这个决定是看过 PoC 之后做的。当时看过 PoC 里两个部分和 VIX、过去收益的同期关系（大盘，加 OCR，Spearman）：`bear_gain` 占比和 VIX 相关 +0.36，和过去 5 天收益相关 −0.43；`bull_loss` 占比分别是 −0.05 和 −0.03。合成的 `fear` 是 +0.32 和 −0.43，几乎就是 `bear_gain`。之前也看过 `fear` 在 PoC 上的正向检验（经 Holm 校正都不显著），但没有看过这两个部分的预测结果。PoC 窗口也在全量的探索样本里，所以报告不能把它当成独立验证。
- 核对（PoC，只比主结果，两个部分的预测结果没有打开）：领先/回声的 25 个文件逐字相同；模型的 36 个文件里，`logit_l2`、MLP、SVM 的差异都是 0，只有 `logit_l1` 有差别，最大 0.0049，没有区间因此改变是否覆盖 0。`logit_l1` 的差别来自之前没有固定种子，同样的输入跑两遍也会不同，现在已固定，并有测试。固定后，TSLA 模型用加列前后的指数表各跑一遍，主结果逐字相同。
- 局限：截图同时出现多空方向的帖子记为未知，所以一部分防护已被排除，但只露出 put 的帖子还是算押跌。金标准不区分防护和押下跌，这个比例目前测不出来。

**结果为零时怎么下结论（2026-11-02 预先定好）**

预测不出来是很可能的结果：Bradley 等人 2024 发现，连 WSB 的研究帖在 GameStop 事件后也失去了预测力。结论按检验结果分三种：

| 检验结果 | 结论 |
| --- | --- |
| 反向显著，正向不显著 | 回声：帖子反映散户对价格的反应，但不能预测未来 |
| 两边都不显著，置信区间较窄 | 噪音：和价格没有可检测的联系 |
| 置信区间很宽 | 数据说不清：只能说没测出来，不能说没用 |

- 要说得可信，必须同时报告：AUC 提升的 bootstrap 区间（说明最多能提升多少），以及标签准确率（否则可能只是标签太差）。标签准确率 12 月 2 日改成 50 条核对加两条现有证据，见下面"标签准确率怎么测"。
- 后备方向按优先顺序：（1）散户对行情的反应：什么行情让谁来晒单、隔多久发，用现有的反向检验和发帖延迟；（2）未来 20 天的已实现波动率，控制过去的波动率；（3）极端日、散户主导的股票、GameStop 前后对比。
- 规矩：后备方向都算探索性分析，只用测试年之前的数据，试过的全部如实报告，不能一直换到显著为止。测试年不用来挑选方向，只确认一次。
- 之后的探索（12 月 5 日作者提出，报告里列为未来工作，不改变"回声"的主张）：晒单情绪会不会带动下一批散户买入，形成反馈循环（涨 → 晒单 → 更多人跟着买 → 再涨）。我们看不到真实的买单，只能用近似：
    - 指数能否预测下一个交易日的异常成交量（控制过去的收益、成交量和 VIX）；
    - 指数能否预测下一批帖子里押涨的占比或发帖量（自我激发）；
    - 个股（GME、AMC 这类散户主导的股票）比 SPY 更可能有这种效应。
    - 现有结果说明 SPY 的收益上看不到可预测的反馈；成交量或发帖上的循环仍可能存在，但它说的是注意力，不是价格。

**标签准确率怎么测（12 月 2 日改：作者没有时间标 300–500 条金标准）**

金标准原本有两个用处：训练第三层分类器，和证明标签不是噪音。前者砍掉，列为后续工作；后者用三条证据代替。

1. **文字和截图互相印证**（不用标注，`src/score_label_check.py` 会重算）：测试年之前两者都能判断的 4,970 条帖子里，91.4% 结论一致。假如两边的错误互不相关、出错概率相同，相当于每个来源约 95.5% 准确。两边可能一起犯错，所以 95.5% 偏乐观，只能当参考。
2. **标签带着真实的方向信息**（已有的探索结果，不用标注）：大盘上，不分方向的 Gain 占比不跟过去的涨跌走（反向 p = 0.83），分了方向的 `greed`、`fear` 和押跌赚钱都明显跟着走（反向 p = 0.002），符号也对。假如方向标签是随机的，分了方向的指数应该和 Gain 占比一样不跟价格。必须如实披露：这条论证是看到结果之后才想到的；它只说明标签有信息，给不出准确率的数字；在个股面板上 Gain 占比本身也跟着价格走，所以这条只在大盘上成立。
3. **作者核对 50 条**（约 15 分钟）：从测试年之前规则判出方向的帖子里，押涨、押跌各随机抽 25 条，顺序打乱。页面不显示规则的判断，也不要求填股票代码（代码已另外抽查过）。只测精确率（判出的方向有多少是对的），因为指数只用判出方向的帖子；判不出方向的比例（83.6%）已经知道。

核对的读法（标注之前写下；阈值是建议，作者开始标之前可以改，标完不能再改）：

- 主指标：作者能判断的帖子里，规则判对的比例。"看不出"（比如截图已失效）不算，因为它说明不了对错；"两边都有"和"不是持仓"算错，因为指数不该把它们计入。另报严格版："看不出"也算错，作为下限。
- 两类按测试年之前判出方向的帖子里的比例加权：押涨 70.2%、押跌 29.8%。每类给 Jeffreys 区间，加权后的区间从两类的 Beta 后验抽样得到。每类只有 25 条，区间大约 ±10–15 个百分点，加权后约 ±10 个百分点。
- 加权精确率 ≥ 80%：标签够用，零结果可以按上面的表读成回声或噪音。65%–80%：标签错得不少，零结果要打折，报告写明"可能有一部分来自标签噪音"。低于 65%：标签太差，零结果只能读成"数据说不清"。
- 局限：作者知道这 50 条都是规则判出了方向的帖子，这可能让人更少选"看不出"；50 条里只有 7 条是大盘帖，所以大盘帖的准确率没有单独估计。

**核对结果（12 月 5 日标完，按上面的读法）**

- 50 条全部标完：押涨 22、押跌 9、看不出 16、不是持仓 2、两边都有 1。能判断的 34 条里规则对了 30 条。
- 主指标：加权精确率 90.8%（95% 区间 79.6%–95.9%），高于 80% 线：标签够用，零结果按回声或噪音读，不必归因于标签太差。区间下限刚好碰到 80%，要如实写。
- 严格版（"看不出"算错）：69.7%（56.4%–79.1%），落在 65%–80% 那一档，作为下限报告。
- 分类：押涨 21/21 全对（Jeffreys 区间 88.9%–100%），押跌 9/13（42.3%–88.6%）。押跌错的 4 条：1 条其实押涨，1 条两边都有，2 条不是持仓。
- 分来源（看完结果才拆的，只作描述）：截图判出的 31 条对了 29 条；标题判出的 18 条里 15 条作者判断不了（多半截图已失效），能判断的 3 条只对 1 条。所以标题标签的准确率基本不知道，而全量里约 37% 的方向来自标题（20,097 / 54,011）。这一点写进局限。

**预测目标**

- 二分类：未来 20 个交易日最大回撤（或最大涨幅）是否超过阈值，个股 15%、SPY 5%（12 月 2 日定下，见下面"全量分析前定下的设置"）。
- 连续值：未来 20 个交易日收益率。

**特征组（对照设计）**

1. 只用价格：过去收益、波动率、成交量、RSI、MACD，以及 VIX。
2. 价格 + 通用文本情绪，VADER（Kaggle notebook 的典型做法）和 FinBERT（`ProsusAI/finbert`，分数为 P(正面) − P(负面)）各一组。TextBlob 不再单列，以减少比较次数。
3. 价格 + 不分方向的朴素 Gain 占比。
4. 价格 + 分方向的贪婪/恐惧指数。第 3 组和第 4 组的差距，直接检验"分方向有没有用"。
5. 主检验（嵌套）：价格 + FinBERT + 朴素 Gain 占比，对比再加上分方向指数。它回答"扣掉语气和盈亏之后，方向还有没有增量"，其余对比都算次要结果。

比较要公平：所有组在相同的日子上比较，用相同的聚合和 60 天标准化；OCR 认出的股票代码所有组共用，否则方向特征可能只是因为对应到股票的帖子更多才赢。FinBERT 只读标题和正文。它不是用 WSB 俚语训练的，所以就算赢了，也只能说"胜过现成的金融情绪模型"；还要报告它把多少标题判成中性。基线要在看测试年结果之前定死。

**领先还是回声（必须检验）**

帖子常在行情走完后才发，所以情绪高涨可能只是过去行情的回声。收盘时间的对齐只防止用到未来信息，防不了因果倒置。`src/lead_lag.py` 对每个指数列做双向检验：

- 正向：指数的滞后项能否预测未来收益，控制过去 1、5、20、60 天收益、波动率和 VIX。60 天的控制是必需的：模拟中，滞后几周的回声只控制 1 天收益时会被误判成领先。
- 反向：收益的滞后项能否预测指数，控制指数自身的滞后项。
- 滞后阶数取 1、5、10、20，同一样本上比较 BIC，每列每个方向只用 BIC 选中的那一阶。收益检验的预测期取 1、5、10、20 天。
- 判定标准预先定好：只有正向显著是 leading，两边都显著是 feedback，只有反向显著是 echo，都不显著是 none。判定用 Holm 校正后的 p 值，校正范围是所有指数列。
- 反向显著本身不算失败：逆向假设本来就预期指数跟着价格走。结论要看三点：控制之后正向是否显著，符号是否符合 H1/H2，走步验证的样本外是否有增量。只满足前两点不够。
- 统计细节：p 值一律来自循环平移指数得到的零分布（同一条序列移动时间，保留自相关，切断和价格的真实联系）。不能只靠 Newey-West：模拟两个无关序列，名义 5% 的检验在 189 天、20 阶时反向假阳性率是 100%、正向 71%；1,700 天、20 阶时反向仍有 23%。回撤和反弹是是非题，用同样的办法。多个预测期之间也做 Holm 校正。平移不重复抽：209 天只有 89 种不同的平移，最小的 p 值就是 1/90，经 8 列 Holm 校正后是 0.089，所以这么短的窗口原则上判不出任何结果。重复抽曾让它报出 0.003，那是假精度。
- 个股面板用市场调整后的收益，标准误按日期聚类，p 值来自所有股票同步平移，这样保留了股票之间的相关。不用按日期和股票双重聚类：9 只股票时它的协方差不正定，Wald 值出现 −15 和 690。模拟的假阳性率（名义 5%）：9 只、209 天时正向 7.5%、反向 5.5%（200 次）；10 只和 50 只、250 天时都是正向 10%、反向 5%（100 次）；50 只、1,700 天时正向 0%、反向 2.5%（只有 40 次）。短窗口的正向略偏松，全量跑之前要用更多次模拟确认。
- 只在 2025 年 11 月之前的数据上探索，测试年只确认一次。
- 局限：Granger 检验的是预测上的先后，不是因果。共同驱动因素仍可能解释显著结果，所以报告只能说"有增量预测力"，不能说"证明了因果"。结果也可能是回声，那同样是有效结论。

**模型与验证**

- 模型：L1/L2 正则化逻辑回归、RBF 核 SVM、多层感知机，用 Python 的 scikit-learn。
- 验证：按时间滚动扩展的交叉验证；最后一年（2025 年 11 月至 2026 年 10 月）留作测试集。标签看未来 20 个交易日，相邻样本的窗口是重叠的，所以训练集和验证集、测试集之间要空出 20 个交易日，否则会泄漏。
- 指标：ROC-AUC、PR-AUC、校准曲线，特征组之间的差异用 bootstrap 置信区间。样本有时间相关性，bootstrap 要按时间分块抽。
- 稳健性：去掉 2021 年 1–2 月 GameStop 时段、区分期权和正股、换阈值和时间窗口；去掉被删除的帖子；只用文字、不用 OCR（见第 3 节的图片偏差）；只用截图判出的方向。
    - 最后一项是 12 月 5 日看完 50 条核对才加的（作者确认），报告里标成探索性：标题判出的 18 条里 15 条作者核对不了，截图判出的 31 条对了 29 条，所以要看去掉标题和正文标签后结论变不变。它和"只用文字"正好对称，两组一起报告。
    - 所有稳健性检验只用测试年之前的数据，不碰测试年。
- 解释：LASSO 系数；另做一个扣除交易成本的简单逆向回测，只用来说明结果，不作投资建议。

**范围**：核心是大盘（SPY、QQQ）加讨论最多的 50 只股票，用标题和 OCR 文字分类。加分项是用 CNN 直接看截图，以及加密货币扩展。

**全量分析前定下的设置（12 月 2 日，作者确认）**

这些设置都是在看到任何全量的检验或模型结果之前定的，依据只有价格的历史分布和测试年之前的发帖覆盖率。

- **阈值**：SPY 5%、个股 15%，作为主结果。按波动率调整的阈值只做稳健性检验。
- **个股面板**：只用测试年之前有帖子的交易日达到四成的 8 只股票（TSLA、NVDA、AAPL、AMD、GME、AMZN、PLTR、AMC），按日计算。其余 40 只太稀疏，大多数交易日没有帖子。按周汇总 48 只股票是另一种做法，因为时间不够没有采用，在报告里列为局限。
- **主次**：大盘是主结果。个股面板是次要结果，因为 8 只股票的面板没有专门做过假阳性模拟（见上面"领先还是回声"的统计细节）。
- **测试年**：在 12 月 7 日展示前只跑一次，跑完之后不再改设计。
- **砍掉的部分**：加密货币扩展和用 CNN 直接读截图，列为后续工作。金标准原定至少标 300 条，12 月 2 日改成 50 条核对，方向分类器也砍掉（见上面"标签准确率怎么测"）。

## 3. 试点发现与数据核查

**全量探索结果（测试年之前，2020-03 至 2025-10，12 月 2 日）**

这些是探索样本上的结果，还不是结论：写这一段时测试年还没跑，标签准确率也还不知道。表格在 `results/lead_lag/` 和 `results/models/`。

- **领先还是回声（大盘，1,387 天）**：
    - `greed`、`fear`、`greed − fear` 都判为回声：反向 p = 0.002（Holm 后 0.016），正向 p 在 0.88 以上。符号符合直觉：大盘涨过之后 greed 升，跌过之后 fear 升。
    - `log_posts`（发帖量）和 FinBERT 也是回声；朴素 Gain 占比、覆盖率、VADER 两边都不显著。朴素 Gain 占比的正向 p 是 0.050，Holm 后 0.40。
    - `fear` 的两个部分（次要检验）都是回声：大盘跌过之后，押涨亏钱和押跌赚钱都变多。也就是说，押跌赚钱更像"大盘刚跌过"，不一定是恐惧。
    - 大跌、大反弹事件：校正后没有一列显著。未校正时，发帖量对反弹 p = 0.02。
- **领先还是回声（8 只股票的面板，约 11,000 行，市场调整后的收益）**：除覆盖率外都是回声，反向 Holm 后都是 0.016，正向 Holm 后都在 0.22 以上。FinBERT 正向未校正 p = 0.028，Holm 后 0.224。
- **走步模型（大盘，阈值 5%，1,135 个打分日，大跌 212 次、大反弹 228 次）**：
    - 主检验（价格 + FinBERT + 朴素 Gain 占比，再加分方向指数）的 AUC 差：大跌 L2 逻辑回归 −0.003 [−0.010, 0.003]，L1 −0.003 [−0.008, 0.002]，SVM 0.014 [−0.010, 0.041]，MLP −0.012 [−0.052, 0.024]；大反弹 L2 −0.004 [−0.011, 0.003]，L1 −0.003 [−0.008, 0.002]，SVM 0.004 [−0.017, 0.025]，MLP −0.037 [−0.080, −0.002]。
    - 线性模型的区间很窄，说明方向带来的提升最多约 0.003 个 AUC，属于"噪音/回声"一栏，不是"数据说不清"。
    - 大反弹只用价格就有 AUC 约 0.74。大跌的逻辑回归 AUC 只有 0.41–0.44，低于随机，下面单独解释。
- **走步模型（8 只股票的面板，阈值 15%，9,062 行，大跌 2,009 次、大反弹 2,505 次）**：大跌 AUC 0.57–0.65，大反弹 0.59–0.63。主检验的差都接近 0，比如大跌 L2 −0.001 [−0.004, 0.002]，大反弹 L2 0.001 [−0.004, 0.004]。
- **大盘大跌的 AUC 为什么低于 0.5（查过，不是代码错误）**：单看波动率的 AUC 是 0.654，VIX 是 0.60，全样本样本内拟合 0.629，所以特征本身有信息。走步验证按年看：2021 年 0.536、2022 年 0.361、2023 年 0.42、2024 年 0.319、2025 年 0.625。模型最早是在 2020 年疫情后的行情上训练的，后来的大跌和波动率的关系变了（非平稳）。报告里要写明，并说明各特征组在同样的日子上比较，所以对比仍然公平。
- **初步解读**：分方向的指数跟着价格走，扣掉价格、语气和朴素 Gain 占比之后，没有可检测的增量。还缺两样才能下结论：测试年的确认，和标签准确率（标签太差也会得到零结果）。

**测试年结果（2025-11-03 至 2026-10-30，250 个交易日，12 月 2 日跑了一次，之后不再跑）**

表格在 `results/lead_lag_test/` 和 `results/models_test/`。命令和读法见第 5 节，都是跑之前写下的。

- **领先还是回声（大盘）**：
    - `greed`、`fear`、`greed − fear` 的反向 p 都是 0.008，正向 p 在 0.41–0.84。判定是 none，因为 Holm 后是 0.061。
    - 这是窗口长度决定的：每边至少平移 60 天，250 天只有 130 种平移，最小的 p 是 1/131 ≈ 0.0076，8 列做 Holm 后最小只能是 0.061。所以主检验这一族在测试年上原则上判不出 echo，也判不出 leading。这一点跑之前应该算出来，但没有算，报告里要写明。
    - 能说的是：这三列的反向 p 已经到了下限（没有一个平移副本的统计量比真实的大），系数方向和探索样本一样（`greed` +37，探索时 +28；`fear` −36，探索时 −34），正向都不显著。测试年和回声一致，但不能说测试年单独确认了回声。
    - `fear` 的两个部分（一族只有 2 列，最小 Holm p 是 0.015）：押跌赚钱是回声（Holm 后 0.015），押涨亏钱两边都不显著（反向 p 0.31）。
    - 其他列：VADER 正向 p 0.031，Holm 后 0.244，不显著。大跌（28 次）和大反弹（36 次）事件都不显著。
- **领先还是回声（8 只股票的面板，约 1,950 行）**：8 列都判为 none，原因相同（反向 p 多数是 0.008，Holm 后 0.061）；`fear` 的两个部分都是回声。
- **走步模型（大盘，250 天，大跌 28 次、大反弹 36 次）**：
    - 主检验 8 个区间（2 个目标 × 4 个模型）全部覆盖 0。大跌：L2 −0.004 [−0.028, 0.020]，L1 0.003 [−0.011, 0.019]，SVM 0.023 [−0.118, 0.169]，MLP −0.024 [−0.115, 0.055]。大反弹：L2 −0.004 [−0.015, 0.020]，L1 −0.007 [−0.019, 0.020]，SVM −0.015 [−0.038, 0.035]，MLP 0.024 [−0.051, 0.109]。
    - 区间比探索样本宽：线性模型的上限约 +0.02，SVM 和 MLP 的上限 0.04–0.17。按事先的读法，测试年本身对增量说不清，只能说和探索结果不矛盾。
    - 只用价格的逻辑回归 AUC 是 0.79（大跌，探索时是 0.43）和 0.79（大反弹）；SVM 和 MLP 的大跌 AUC 低于 0.5。表现在不同时期变化很大，和探索时查到的非平稳一致。
- **走步模型（8 只股票的面板，1,904 行，大跌 315 次、大反弹 409 次）**：
    - 大跌：L2 −0.005 [−0.010, −0.000]，L1 −0.005 [−0.009, 0.000]，方向略微变差；SVM −0.015 [−0.044, 0.011]，MLP 0.005 [−0.013, 0.023]。
    - 大反弹：线性模型约为 0 [−0.011, 0.010]；SVM +0.030 [0.011, 0.053]，MLP −0.031 [−0.049, −0.006]，两个方向相反。面板上 SVM 的大反弹 AUC 只有 0.50–0.55，接近随机。
- **汇总**：大盘和面板的主检验共 16 个区间，13 个覆盖 0，1 个偏向方向有用（面板大反弹的 SVM），2 个偏向没用（面板大跌的 L2，上限是 −0.0001，和面板大反弹的 MLP）。没有一致的增量。全部照实报告，不挑结果。
- **结论**：测试年和探索结果一致：分方向的指数没有可检测的增量预测力，领先/回声的方向和回声一致。50 条核对的加权精确率 90.8%，高于事先定的 80% 线，所以按事先的读法，零结果不能归咎于标签太差（第 2 节"核对结果"）。

**稳健性检验（测试年之前，大盘，12 月 5 日）**

表格在 `results/robustness/`（`summary_lead_lag.csv`、`summary_models.csv`，由 `src/summarize_robustness.py` 汇总）。命令见第 5 节第 8 步。

- **领先/回声**：`greed`、`fear`、`greed − fear` 在主结果和三组换输入的检验里都是回声（反向 Holm 0.016，正向 Holm 1.0）；朴素 Gain 占比都是 none。按波动率调整阈值只改模型的目标，领先/回声用的是连续收益，不受影响。
- **主检验（加分方向指数 vs 不加，8 个区间一组）**：

| 检验 | 覆盖 0 的区间 | 不覆盖 0 的 |
| --- | --- | --- |
| 主结果 | 7/8 | MLP 大反弹 −0.037 [−0.080, −0.002] |
| 去掉 2021 年 1–2 月 GameStop（1,097 天） | 8/8 | |
| 只用文字标签 | 8/8 | |
| 只用截图标签（探索性） | 7/8 | SVM 大跌 +0.027 [0.002, 0.057]，但加了之后 AUC 0.585 仍低于只用价格的 0.590 |
| 按波动率调整的阈值（1.25 × 过去 20 天波动率 × √20） | 7/8 | SVM 大反弹 −0.024 [−0.046, −0.003] |

- 四组检验共 32 个区间，30 个覆盖 0，一个偏正一个偏负。95% 区间下纯随机也会有 1–2 个不覆盖 0，所以和零结果一致。
- 按波动率调整的阈值下，大跌 230 天、大反弹 236 天（共 1,135 天），事件率和固定 5% 差不多；只用价格的 AUC 变成大跌约 0.52、大反弹约 0.57（固定 5% 时是 0.43–0.59 和 0.67–0.74）。可能的解释：固定阈值在高波动时期更容易触发，价格模型靠波动率就能猜中一部分；这只是推测，没有单独检验。
- "去掉被删的帖子""区分期权和正股"还没做，时间不够的话列为局限。

**消融实验（测试年之前，大盘，12 月 5 日，探索性）**

12 月 5 日作者转来的评审意见建议做"只用价格 vs 价格加 Reddit"的对比，并且多换几种模型，所以在看过主结果之后加了这一组，标成探索性。表格在 `results/ablation/`，图是 `results/figures/ablation.png`，命令见第 5 节第 9 步。1,135 个打分日，大跌 212 次、大反弹 228 次。

- **价格加全部 Reddit 特征 vs 只用价格**（12 个区间）：10 个覆盖 0，2 个在 0 以下（大跌的 L2 −0.015 [−0.027, −0.002]、L1 −0.012 [−0.022, −0.002]），没有一个在 0 以上。随机森林 −0.014 [−0.038, 0.005] 和 +0.000，梯度提升树 −0.002 和 +0.003。加上 Reddit 特征不会更好，线性模型还略差。
- **只用 Reddit vs 只用价格**：12 个区间里 11 个明显更差（只有 SVM 大跌覆盖 0）。只用 Reddit 的 AUC：大跌 0.36–0.51，大反弹 0.47–0.53，基本是随机或更差。
- **每次去掉一组**（语气、关注度、Gain 占比、方向，4 组 × 6 个模型 × 2 个目标 = 48 个区间）：45 个覆盖 0。不覆盖的 3 个：SVM 大跌去掉关注度后反而更好（−0.025）、MLP 大反弹去掉语气后变差（+0.050）、L1 大反弹去掉 Gain 占比（−0.001，几乎为 0）。方向不对称，数量和纯随机预期的 2–3 个差不多，看不出哪一组特征有稳定的贡献。
- 读法：这一组没有事先定好，只用来回应评审意见，不改变主结论。只报告 ROC-AUC 和 PR-AUC（不依赖阈值），没有报告 F1；连续收益的预测力由领先/回声检验的正向部分回答。

**更深入的检验（测试年之前，12 月 5 日晚上，探索性）**

作者在 12 月 5 日晚上要求往下深挖四个方向，都是看过主结果之后才加的，全部标成探索性，只用测试年之前的数据。命令见第 5 节第 10 步。

- **8 只股票面板的四组稳健性检验**（`results/robustness/panel/`）：greed、fear、greed − fear、Gain 占比每组都是回声（反向 Holm 0.016，正向 Holm ≥ 0.86）；主检验 32 个区间全部覆盖 0，主结果本身 8/8 也覆盖 0。重建的面板指数和保存的一模一样。
- **截图新旧**（`build_index.py --screenshot-age`，大盘）：
    - 去掉旧截图（截图日期比发帖早 7 天以上的帖子方向改成未知，大盘只涉及 127 条有方向的帖子）：和主结果几乎一样，回声，模型 8/8 覆盖 0。
    - 只用新截图（截图日期在 1 天以内，其余方向改成未知，大盘方向覆盖率从 58.9% 降到 10.8%）：仍是回声，模型 8/8 覆盖 0。但正向检验校正前的 p 值变小：fear 0.010（Holm 0.080）、greed − fear 0.016（Holm 0.112）、greed 0.080。系数方向是动量（恐惧高第二天略跌、贪婪高第二天略涨，每个标准差约 0.08% 的日收益），不是逆向反转，5 天以上就没有了。只算一个以后可以追的线索，不是结论。
- **文本模型扩大方向标签**（`src/extend_direction.py`）：用截图判出的方向当标签，只看文字规则判断不了的标题和正文（21,624 条），TF-IDF 加类别平衡的逻辑回归，5 折交叉验证。押跌对押涨的 AUC 0.68；押跌精确率在 0.6/0.7/0.8/0.9 四个阈值下是 33%/39%/49%/65%，都没到事先定的 80%，所以按事先的规则一条帖子都不加。结论：16.4% 的覆盖率是数据本身的限制（没有关键词的文字几乎看不出押跌），不是缺一个模型。结果在 `results/direction/text_model_cv.csv`。
- **反馈循环初探**（`src/feedback_loop.py`，`results/feedback/`）：8 只股票，今天的 greed、fear、Gain 占比、发帖量能不能预测第二天的异常成交量、第二天帖子押涨的比例、第二天相对 SPY 的收益。控制结果自己最近 5 天、过去 1/5/20/60 天收益、波动率、当天绝对收益，方向列另外控制发帖量。12 个检验 Holm 校正后都不显著（最小的是发帖量对成交量，校正前 p = 0.09，系数还是负的）；只看 GME 和 AMC 也一样。押涨比例那一项要求连续 5 天都有方向，只有 827 个股票日，比较单薄。日线可能太粗，日内数据也许能看到。第一次跑时，第二天收益那一项的控制变量重复了：结果自己最近 5 天的收益就是过去 1 天、5 天收益的组成部分（第 0 期滞后等于 1 天收益，5 期加起来等于 5 天收益），设计矩阵不满秩，statsmodels 每次都报警告。当晚去掉了重复的 1 天、5 天收益（加了测试），重跑后系数和 p 值完全不变（被检验的那一列本来就不在重复的部分里），只有 Wald 统计量在小数点后第四位变了（小样本校正里参数个数少了 2）。
- **校准图**（`results/figures/calibration.png`，L2 逻辑回归，测试年之前的走步验证）：大跌模型是反着的，预测越高实际越少（和 AUC 0.43 一致）；大反弹排序对，但过于自信，预测 0.95 的日子只有 63% 真的反弹。加了方向之后两条曲线几乎没变。所以这些概率不能直接拿来做决策。

数据拿得到，量也够；关键发现是"Gain 不等于贪婪"，这是整个设计的出发点。

- **数据量**：2020 年 3 月 Gain 帖 2,226 条、Loss 帖 1,384 条；2025 年 4 月 Gain 帖 1,613 条。平时每天 10–45 条，暴跌暴涨日 100–180 条。
- **Gain 不等于贪婪**：2025 年 4 月 3–4 日关税暴跌时 Gain 帖反而激增（110 和 180 条）。抽查 4 月 3 日开盘后的前 100 条：21 条提到看跌期权或做空，只有 5 条提到看涨期权或做多（其中有 VIX 看涨期权，实际也是押跌）。大多数标题看不出方向，至少 57% 是图片帖。
- **晒单跟着价格走**：2021 年 Kaggle 数据里，GME 的晒盈占比在顶部约 0.5，暴跌时降到约 0.32，第二次暴涨后跳到 0.77。所以模型必须先控制过去的涨跌。
- 试点的每日计数在 `results/pilot/wsb_gain_loss_daily_2025-03-24_2025-04-18.csv`（按 UTC 日切分），在线版里有对应的图。

**本机核查结果（2026-11-02，2025 年 4 月试抓 2,580 条）**

- **抓取完整**：Gain 1,613、Loss 967，没有重复，没有作者字段。按 UTC 午夜切日，能逐日逐 flair 复现试点 CSV（4 月 2–17 日共 16 天，误差为 0）。原来文档里"从美东前一天下午 6 点起算"和列名 `day_et` 是错的，列名已改成 `day_utc`。已交的提案第 1 张图的图注也写错了，报告不能照抄。报告里的每日数字要用纽约时间重算，比如 4 月 3 日的 110 条是 UTC 日的数。
- **Semenova 等人 2023**（在提取出的全文里按关键词查，不是逐字通读）：flair 只用了 DD，没有提到 Gain/Loss 帖；明确没有包含图片链接；看涨看跌来自文本情绪模型，是对未来的看法，不是已实现的盈亏；预测收益，没有回撤和反弹；样本是 2012 年 4 月到 2022 年 6 月。这支持"没人把持仓方向和已实现盈亏结合起来"的说法。
- **帖子被删得很多**：36.9% 有 `removed_by_category`（版主 30.0%、Reddit 5.7%、作者 1.2%）。标题和 flair 仍在，所以都留在主分析里并打标记，去掉它们作为稳健性检验。
- **文字信息不够**：只有 24.5% 的帖子能从标题和正文找到股票代码，26.4% 有方向关键词，两者都有的 14.9%；80.4% 的帖子带图。所以 OCR 不是可有可无。
- **OCR 可用，但图片在消失**（抽 50 条带图的帖子，2020 年 1–3 月和 2025 年 4 月各 25 条）：27 条还能下载（2020 年 11 条，2025 年 16 条），全部读出了文字，其中 14 条读出了持仓类型。对照原图，读出的文字准确。按帖子状态的可下载比例：未删除 15/19、版主删除 7/13、automod 4/6、作者删除 1/11、Reddit 删除 0/1。有预览图的 7 条失效帖预览图也都是 404，存预览链接救不回来。这个样本很小：2020 年的都是 Gain 帖（当时只抓到这部分），2021–2024 年还没测，全量抓完后要补。
- **合起来的覆盖率**：2025 年 4 月那 25 条里，文字加 OCR 能同时知道代码和方向的有 10 条（40%）。样本很小，全量后要重算。
- **图片偏差**：作者是否删帖可能取决于后来的盈亏，所以"图片还在"本身可能带有未来信息。文字和 flair 不受影响，因此要拿只用文字的结果做对照。
- **发帖有多晚**：27 张能读的截图里有 7 张带完整日期，全部和发帖同一天。这是 2025 年 4 月的极小样本，而且只覆盖已实现盈亏的页面，其余截图看不出日期。发帖快不等于没有回声：账户总览里的盈亏可能累积了几个月（比如 Past 3 Months），庆祝的行情仍可能很久以前就走完了。OCR 解析时要把截图日期也读出来，用来做"新帖与旧帖"的稳健性检验。
- **FinBERT 读的是语气，不是持仓**（2025 年 4 月 2,580 条，其中 491 条有文字规则判出的方向）：分数和 Gain flair 的相关系数是 +0.31，和押涨方向只有 +0.03；VADER 分别是 +0.19 和 +0.05。"SPY puts printed, up 500% on the crash" 被判为 94% 正面。这符合"语气分不出方向"的预期，但只有一个月，而且方向标签还没用金标准验证。78.6% 的帖子被判成中性，所以它作为基线偏弱，报告里要写明。CPU 上每秒约 87 条，全量约一小时。
- **帖子量和 SPY 的早期观察**（2020-01-30 至 2021-01-13，242 天，只有 Gain 帖数量，未分方向）：和 SPY 带符号收益的相关都接近零。和收益绝对值的相关，k=−20 约为 −0.19，k=+20 约为 +0.23，主要由 2020 年 3 月这一次事件驱动，不能当结论。

**PoC 结果（2026-11-02；窗口 2024-10-02 至 2025-10-29，31,289 条帖子，其中 24,386 条带图）**

这些只验证流程，不是结论：只有一年，一次大跌，方向标签还没用金标准验证。

| 只用文字和加上 OCR | 帖子数 | 文字有方向 | 加 OCR 有方向 | 读出至少一张图 |
| --- | --- | --- | --- | --- |
| 全部 | 31,289 | 14.4% | 28.9% | 46.9% |
| 未删除 | 17,066 | 20.9% | 39.9% | 56.9% |
| 被删除 | 14,223 | 6.5% | 15.6% | 35.0% |
| Gain | 22,048 | 15.5% | 30.7% | 48.0% |
| Loss | 9,241 | 11.6% | 24.5% | 44.3% |

- **OCR 带来的**：已知方向的帖子翻了一倍。大盘帖从 1,644 条变成 2,679 条，大盘已知方向的比例从 43.3% 到 64.6%。TSLA、NVDA 没有帖子的交易日从 14.5%、16.0% 降到 7.8%，其余 7 只仍有 31.6–71.0%。
- **文字和截图的一致性**：两者都判出方向的 1,392 条里 94.0% 一致。
- **样本外抽查**（我看 OCR 文字，不是作者看原图，所以只是初筛）：随机抽 50 条由截图决定的帖子（押涨、押跌各 25 条），读出的持仓都和判定一致。这些文字看不出卖出开仓，真正的精确率要等金标准。再抽 25 条文字和截图相反的：21 条明确是截图对，4 条看不准（比如标题说 calls，截图却是 puts），没有一条明确是文字对。所以"截图优先"有依据。
- **只用文字可能高估押跌**：Gain 帖押涨的比例，由标题判定的是 56.7%，由截图判定的是 77.4%。两者不一致时，文字判押跌、截图判押涨的有 55 条，反过来只有 29 条。一个可能的解释是人们更爱在标题里写 puts，还有反讽（比如"rainbow bears"）。要等金标准确认，确认了就值得写进报告。
- **卖出开仓是解析规则的结构性弱点**：规则默认持有看涨就是押涨，卖出看涨会判反。由截图决定的 6,046 条里，出现"sell to open"或"STO"的只有 4 条，出现"short"的 106 条（1.8%），出现 spread 类词的 129 条（2.1%）。占比不大，但这是词频，不是错误率。
- **被删帖子**：带图的比例低得多（60.3% 对 92.7%），能读出图的比例差不多（58.0% 对 61.4%），但读出的图里有方向的少得多（21.9% 对 41.2%）。有方向的帖子中 75.4% 来自未删除的帖子。方向的构成差别不大（Gain 押涨 72.5% 对 73.9%）。
- **发帖有多晚**：3,052 条截图能读出日期，中位数 0 天，71.6% 在 1 天以内，但 90 分位是 45 天、95 分位是 123 天。这个数只是"截图上最晚的过去日期"到发帖的距离，可能是开仓日而不是平仓日，所以长尾的含义还要再看。它已经够用来做"新帖与旧帖"的稳健性检验。
- **领先还是回声**：所有列的判定都是 none，但这是窗口太短造成的。209 天的 p 值最低 1/90，经 8 列 Holm 校正后是 0.089，原则上判不出 echo。不看 Holm，TSLA 和面板的 greed、fear、greed−fear 反向 p 值都在下限 0.011（TSLA 的 greed 加 OCR 后是 0.022）。大盘只用文字时在下限，加 OCR 后是 0.056–0.100。正向检验在任何列、任何预测期经 Holm 后都不显著。时间模式比检验更清楚：大盘 greed 和 SPY 收益的相关，加 OCR 后 k=−1 是 .276，k=0 是 .310，k=+1 是 .016；fear 是 −.353、−.297、+.021（95% 区间约 ±.136）。大盘的朴素 Gain 占比基本没有这个模式（加 OCR 后 k=−2 到 +2 都在 ±.1 以内）；面板上它的反向 p 值也在下限，但统计量明显更小（约 5–6，greed、fear 是 9–16）。也就是说，分方向的指数跟着当天和前一天的收益走，这只是描述，不是检验结果。
- **模型**：看不出任何东西。大盘的回撤在验证集只有 8 个事件。主检验（tone_gain_direction 对 tone_gain）加上 OCR 后的区间，在逻辑回归和 SVM 上都覆盖 0。MLP 不稳定，差值可以到 0.3，不要解读。
- **修掉的两个统计错误**：一是面板按日期和股票双重聚类时协方差不正定，9 只股票时 Wald 值出现 −15 和 690，于是 p 值是 1.000 和 0.000。二是平移有放回地抽，209 天时把最小 p 值报成 0.003，真实下限是 0.011。修复之前报告的"MARKET 和 TSLA 是 echo"已作废。

**回撤和反弹阈值的历史分布**（2019-10 至 2025-10 的价格，不含测试年）

| 标的 | 阈值 | 回撤发生率（独立事件数） | 反弹发生率（独立事件数） |
| --- | --- | --- | --- |
| SPY | 5% | 17.9%（14） | 24.0%（21） |
| SPY | 7.5% | 9.5%（7） | 7.8%（15） |
| QQQ | 5% | 26.2%（14） | 43.6%（19） |
| QQQ | 7.5% | 15.0%（10） | 19.1%（21） |
| TSLA | 15% | 27.5%（17） | 37.2%（20） |
| PLTR | 15% | 22.6%（17） | 41.3%（11） |
| AMD | 15% | 14.9%（13） | 32.3%（21） |
| NVDA | 15% | 14.6%（12） | 33.1%（22） |
| AAPL | 15% | 4.2%（7） | 6.9%（15） |
| MSFT | 15% | 1.8%（4） | 4.0%（12） |

独立事件指间隔至少 20 个交易日的一段连续事件日。SPY 5% 够用。个股统一 15% 的问题是：对 TSLA 这是平常波动，对 MSFT 六年只有 4 次，所以它测的更多是波动率而不是大跌。

**实际计算开销（2026-11-02 实测和估算）**

帖子总量不是几百万条：我们只抓 Gain/Loss 帖。全量实测 329,020 条，其中 2021 年有 174,268 条，单周最多是 2021 年 1 月 27 日那一周（Gain 41,571 条，Loss 17,716 条）。带图的 180,372 条（54.8%）。

| 环节 | 开销 | 依据 |
| --- | --- | --- |
| 帖子存储 | 约 0.5 KB 一条 | 实测 |
| 抓取 | 2021 年上半年每周几分钟到几十分钟（服务器频繁超时），2022 年以后每周不到 1 分钟；最重的 3 个周窗口要按天抓（约 2.5 小时）；全部在一天内抓完 | 实测 |
| OCR（含下载） | PoC 窗口 24,386 条带图帖子用了 2.5 小时，每条 0.37 秒，约占 14 个 CPU 核；全量其余 155,986 条用了 835 分钟（约 14 小时），每条 0.32 秒，没有被限速 | 实测 |
| OCR 结果存储 | 只存文字，PoC 窗口的文件 6.8 MB | 实测 |
| 个股面板模型 | 50 只 × 约 1,700 天 = 8.5 万行，RBF SVM 可能最慢 | 未测 |

结论：全量做得到，但跑一次要一两天，所以先用 PoC 找出设计问题，再付这笔时间。

**已评估并排除的数据和题目**

| 对象 | 问题 | 处理 |
| --- | --- | --- |
| Kaggle：WSB Consensus Stocks（2025，10 只股票） | 只有 2025 年价格；选股偏差（平均涨 76%）；250 行标签错填成 0；没有帖子数据 | 不用，只借用它的价格特征清单 |
| Kaggle：Reddit WallStreetBets Posts（2021） | 50,070 条，2021 年 1 月 28 日到 6 月 22 日；没有 flair；抽样不均 | 只作原型沙盒 |
| Kaggle：crypto sentiment CSV | 合成数据：2025 年 6 月比特币价格 3.8–5.2 万美元（实际超过 10 万），反推流通量差 40–200 倍 | 不用 |
| Hugging Face：Sentdex、SocialGrep、arrmlet 的 WSB 数据 | 只有评论、只有一个月，或没有 flair | 不用 |
| 爬 Yahoo、Robinhood、moomoo、TikTok、抖音 | 违反条款、没有历史数据、不能公开到 GitHub | 不做 |
| 其他候选题目 | 洛杉矶山火房屋损毁、AI 搜索与 Wikipedia 流量、PJM 数据中心负荷（PJM 已有准确度报告）、并网排队、预测市场内幕交易、AI 新闻事件研究，都已有研究 | 放弃 |

## 4. 已完成的交付物与位置

| 交付物 | 在仓库里的位置 | 说明 |
| --- | --- | --- |
| 项目提案 | `docs/proposal/` | IEEE 会议格式，3 页，有 PDF 和 Overleaf 可用的 .tex |
| 仓库说明 | `README.md`、`data/README.md` | 研究问题、流程和进度、运行方法、数据来源与字段、AI 协助声明 |
| 帖子抓取脚本 | `src/collect_posts.py` | 按周抓 2020-01 至 2026-10 的 Gain/Loss 帖；断点续传；限速和超时自动等待；太重的窗口自动对半拆分；不存用户名 |
| 重周合并 | `src/merge_heavy_weeks.py` | 把按天抓的 GameStop 3 个周窗口合并回周文件；有一天没完成就整周不合并 |
| 代码提取与对齐 | `src/extract_tickers.py` | 提取股票代码、把帖子对齐到交易日（含提前收盘和夏令时）、选股票池 |
| 价格下载 | `src/download_prices.py` | yfinance 日线；断点续传；列出缺失和代码被重新使用的股票 |
| OCR 测试 | `src/ocr_sample.py` | 抽样下载截图并用 RapidOCR 读取，判断 OCR 这一层可不可行 |
| OCR 批处理 | `src/ocr_posts.py` | 下载、识别、只存文字；断点续传；图片失效的记下来不再试，网络问题下次重试 |
| 截图解析 | `src/parse_screenshots.py` | 从 OCR 文字读出持仓和日期 |
| 方向标注 | `src/label_direction.py` | 截图、标题、正文三层合并 |
| 情绪分 | `src/text_sentiment.py` | VADER 和 FinBERT |
| 每日指数 | `src/build_index.py` | 四类占比、覆盖率、60 天 z 分数 |
| 领先还是回声 | `src/lead_lag.py` | 双向检验 |
| 模型对比 | `src/train_models.py` | 走步验证、空出 20 个交易日、分块 bootstrap |
| 金标准标注 | `src/make_gold_sample.py` | 抽样并生成标注页，模板是 `src/gold_labeler_template.html`；`--check-per-class` 生成 50 条核对页 |
| 标签核对打分 | `src/score_label_check.py` | 规则判出方向的精确率（每类和加权），文字和截图的一致率 |
| 图 | `src/make_figures.py`、`results/figures/` | 展示稿和报告用的 4 张图，从已保存的结果画 |
| 展示稿 | https://claude.ai/artifact/B5pLX5qb1SmUFHBtzL9Av5 | 14 页，页面英文、讲稿中文；图换了要重新上传 |
| 自动测试 | `tests/` | 不用联网，抓取、价格、OCR 都用模拟数据；数量和结果以 `pytest` 为准 |
| 试点数据 | `results/pilot/` | 2025 年 3 月 24 日至 4 月 18 日每日 Gain/Loss 帖数 |
| 本交接文档 | `HANDOFF.md`；在线版在 Claude 项目里 | 新的对话或本地 AI 工具读它就能接着做 |

测试时修好了一个缺陷：接口只能按时间翻页，同一秒超过 100 条帖子会漏。现在遇到这种情况会从两头各读一遍，同一秒最多 200 条也能抓全。

## 5. 在 Windows 电脑上运行

抓数据必须在本机跑：Claude 的云端环境连不上 Reddit、Arctic Shift 和 Yahoo。代码在 `Documents\GitHub\CS5800-FinalProject-MarketSentiment`（不再是 zip 里的 `wsb-greed-fear`），依赖装在仓库里的 `.venv`，用 Python 3.14 测过。在这个文件夹打开 PowerShell，按顺序运行。

**1. 安装（换电脑时才需要）**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. 全量抓取（已完成，换电脑重抓时才需要；2021 年上半年最慢）**

```powershell
.\.venv\Scripts\python.exe src\collect_posts.py
```

- 脚本运行时会阻止 Windows 空闲休眠，但合上盖子或手动休眠仍会中断。
- 中途按 Ctrl+C 可以停；再运行同一条命令会接着跑。
- 结果在 `data\raw\posts\Gain\` 和 `data\raw\posts\Loss\`，每周一个 .jsonl 文件。
- 进度记录在 `data\raw\posts\progress.json`；里面 `failed` 不为空就再运行一次同样的命令，失败的周会自动重试。
- GameStop 那 3 个周窗口（`Gain/2021-01-27`、`Loss/2021-01-27`、`Loss/2021-02-03`）重试也过不去：服务器在 6 小时的窗口上仍然超时，一段失败整周作废。这几周要按天抓再合并，命令写在 `src/merge_heavy_weeks.py` 开头，共 68,394 条。
- 接口的 flair 筛选按词匹配，所以也会返回 `Gain | NFLX`（967 条，主要在 2022 年 3–5 月）、`Verified Gain`（26 条）和 5 条自由写法。前两类在 `extract_tickers.py` 里归为 Gain/Loss，自由写法剔除。`build_index.py` 遇到未知类别会直接报错，不会静默丢帖。
- 想单独试跑一个月，要加 `--out data\raw\posts_trial`。试跑的周从别的日期算起，和全量放在同一个文件夹会重复计数。例外：起止日期正好落在全量的周边界上（从 2020-01-01 起每 7 天，比如 2024-10-02），可以放同一个文件夹，全量恢复时会跳过这些周。

**3. 抓完之后：定股票池、下价格**

```powershell
.\.venv\Scripts\python.exe src\extract_tickers.py
.\.venv\Scripts\python.exe src\download_prices.py
```

**4. 50 条核对（作者本人来标，约 15 分钟；已于 12 月 5 日标完并打分）**

核对页已经生成，不用重跑。标注导出在 `data\interim\gold_check_labels.csv`（只在本地）。重新生成的命令（会得到同样的 50 条）：

```powershell
.\.venv\Scripts\python.exe src\make_gold_sample.py --check-per-class 25
```

- 用浏览器打开 `data\interim\gold_check.html`。按 1–5 选标签，选完自动跳到下一条，左右方向键翻页。看帖子本身和截图判断仓位方向；截图打不开、又看不出方向，就选"看不出"。
- 页面不显示规则的判断，免得影响判断。样本不含测试年。
- 标注自动保存在这个浏览器里，但不够可靠：标完点"导出 CSV"，存成 `data\interim\gold_check_labels.csv`。
- 标完后运行下面的命令，结果写到 `results\direction\`：

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe src\score_label_check.py
```

- 页面含帖子内容，只留在本地，已被 `.gitignore` 排除。
- 原来 500 条的金标准页（`make_gold_sample.py --n 500`，`gold_labeler.html`）不再使用，代码保留。

**5. 探索分析（只用测试年之前的数据，各脚本默认 `--end 2025-11-01`）**

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --drawdown 0.05 --runup 0.05 --out results\lead_lag
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\index_daily_panel8.parquet --panel --drawdown 0.15 --runup 0.15 --out results\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --out results\models
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily_panel8.parquet --pool --threshold 0.15 --out results\models
```

**6. 测试年（2025-11-01 至 2026-10-31，只跑一次；已于 12 月 2 日跑过，不要再跑）**

设置和探索时完全相同，只换时间窗口和输出文件夹，所以不会覆盖探索结果。

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --drawdown 0.05 --runup 0.05 --start 2025-11-01 --end 2026-11-01 --out results\lead_lag_test
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\index_daily_panel8.parquet --panel --drawdown 0.15 --runup 0.15 --start 2025-11-01 --end 2026-11-01 --out results\lead_lag_test
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --end 2026-11-01 --test-start 2025-11-01 --out results\models_test
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily_panel8.parquet --pool --threshold 0.15 --end 2026-11-01 --test-start 2025-11-01 --out results\models_test
```

- 模型只训练一次：用测试年之前的全部日子，最后 20 个交易日空出来（它们的结果窗口伸进测试年），然后只给测试年打分。
- 领先/回声只在测试年的约 250 天上做。指数的 60 天标准化和价格控制变量用到测试年之前的历史，这不算泄漏，因为它们本来就只看过去。
- 测试年的读法（12 月 2 日跑之前写下）：
    - 主结果仍是大盘的主检验（价格 + FinBERT + 朴素 Gain 占比，再加分方向指数），4 个模型都报告；领先/回声主要看 `greed` 和 `fear` 的判定。个股面板是次要结果。
    - 测试年只有约 250 天，区间会比探索样本宽很多。宽区间只能读成"测试年本身说不清"，不能用来推翻或加强探索结果；也不能只挑测试年里对假设有利的模型或列来报告。
    - 250 天的面板检验在模拟中正向假阳性率约 10%（名义 5%），面板的正向显著要打折看。
    - 不管结果如何都如实写进报告，之后不再改阈值、股票、特征或模型。

**7. 图（展示稿和报告用）**

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -W ignore src\make_figures.py
```

- 读探索和测试年已保存的结果，写到 `results\figures\`，大约 1 分钟。不会重跑测试年。
- 如果 `results\ablation\` 里有消融结果，会多画一张 `ablation.png`。

**8. 稳健性检验（只用测试年之前的数据，大盘）**

```powershell
$env:PYTHONUTF8 = '1'
New-Item -ItemType Directory -Force data\processed\robustness
.\.venv\Scripts\python.exe -W ignore src\build_index.py --scopes MARKET --sentiment data\interim\post_sentiment.parquet --direction-column text_direction --out data\processed\robustness\index_text_only.parquet
.\.venv\Scripts\python.exe -W ignore src\build_index.py --scopes MARKET --sentiment data\interim\post_sentiment.parquet --direction-column screenshot_direction --out data\processed\robustness\index_screenshot_only.parquet
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --drawdown 0.05 --runup 0.05 --exclude 2021-01-01 2021-03-01 --out results\robustness\no_gme\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --exclude 2021-01-01 2021-03-01 --out results\robustness\no_gme\models
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\robustness\index_text_only.parquet --scope MARKET --price-ticker SPY --drawdown 0.05 --runup 0.05 --out results\robustness\text_only\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\robustness\index_text_only.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --out results\robustness\text_only\models
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\robustness\index_screenshot_only.parquet --scope MARKET --price-ticker SPY --drawdown 0.05 --runup 0.05 --out results\robustness\screenshot_only\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\robustness\index_screenshot_only.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --out results\robustness\screenshot_only\models
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --vol-threshold 1.25 --out results\robustness\vol_threshold\models
.\.venv\Scripts\python.exe src\summarize_robustness.py
```

- `--direction-column` 用 `text_direction` 或 `screenshot_direction` 代替合并后的方向，截图上两个方向都有的算未知；股票代码不变。
- `--exclude START END` 把这段日子的指数设成空，领先/回声和模型都不用这些天。
- `--vol-threshold 1.25`：门槛是 1.25 × 过去 20 天日收益的标准差 × √20。随机游走下事件率约 21%，和固定 5% 接近。
- 每条命令几分钟。`summarize_robustness.py` 只读结果，把主结果和四组汇总到 `results\robustness\summary_*.csv`。

**9. 消融实验（探索性，只用测试年之前的数据，大盘）**

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -W ignore src\ablation.py --index data\processed\index_daily.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --out results\ablation
```

- 特征组：只用价格、只用 Reddit、价格加全部 Reddit，再从价格加全部 Reddit 里每次去掉一组（语气：FinBERT 和 VADER；关注度：发帖量；Gain 占比；方向：greed、fear 和方向覆盖率）。
- 模型：原来的 4 个，加随机森林和梯度提升树（scikit-learn 的 `HistGradientBoostingClassifier`，和 XGBoost 同一类）。验证方法和主检验相同（走步、空出 20 天、分块 bootstrap）。
- 脚本拒绝 2025 年 11 月以后的日子，所以不会碰测试年。大约 6 分钟。

**10. 更深入的检验（探索性，只用测试年之前的数据）**

```powershell
$env:PYTHONUTF8 = '1'
# 8 只股票面板的四组稳健性检验（先建两张只用文字、只用截图的面板指数）
.\.venv\Scripts\python.exe -W ignore src\build_index.py --scopes TSLA NVDA AAPL AMD GME AMZN PLTR AMC --sentiment data\interim\post_sentiment.parquet --direction-column text_direction --out data\processed\robustness\index_text_only_panel8.parquet
.\.venv\Scripts\python.exe -W ignore src\build_index.py --scopes TSLA NVDA AAPL AMD GME AMZN PLTR AMC --sentiment data\interim\post_sentiment.parquet --direction-column screenshot_direction --out data\processed\robustness\index_screenshot_only_panel8.parquet
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\index_daily_panel8.parquet --panel --drawdown 0.15 --runup 0.15 --exclude 2021-01-01 2021-03-01 --out results\robustness\panel\no_gme\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily_panel8.parquet --pool --threshold 0.15 --exclude 2021-01-01 2021-03-01 --out results\robustness\panel\no_gme\models
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\robustness\index_text_only_panel8.parquet --panel --drawdown 0.15 --runup 0.15 --out results\robustness\panel\text_only\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\robustness\index_text_only_panel8.parquet --pool --threshold 0.15 --out results\robustness\panel\text_only\models
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\robustness\index_screenshot_only_panel8.parquet --panel --drawdown 0.15 --runup 0.15 --out results\robustness\panel\screenshot_only\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\robustness\index_screenshot_only_panel8.parquet --pool --threshold 0.15 --out results\robustness\panel\screenshot_only\models
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\index_daily_panel8.parquet --pool --threshold 0.15 --vol-threshold 1.25 --out results\robustness\panel\vol_threshold\models
.\.venv\Scripts\python.exe src\summarize_robustness.py --scope PANEL
# 截图新旧（大盘）
.\.venv\Scripts\python.exe -W ignore src\build_index.py --scopes MARKET --sentiment data\interim\post_sentiment.parquet --screenshot-age drop_stale --out data\processed\robustness\index_drop_stale.parquet
.\.venv\Scripts\python.exe -W ignore src\build_index.py --scopes MARKET --sentiment data\interim\post_sentiment.parquet --screenshot-age fresh_only --out data\processed\robustness\index_fresh_only.parquet
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\robustness\index_drop_stale.parquet --scope MARKET --price-ticker SPY --drawdown 0.05 --runup 0.05 --out results\robustness\drop_stale\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\robustness\index_drop_stale.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --out results\robustness\drop_stale\models
.\.venv\Scripts\python.exe src\lead_lag.py --index data\processed\robustness\index_fresh_only.parquet --scope MARKET --price-ticker SPY --drawdown 0.05 --runup 0.05 --out results\robustness\fresh_only\lead_lag
.\.venv\Scripts\python.exe src\train_models.py --index data\processed\robustness\index_fresh_only.parquet --scope MARKET --price-ticker SPY --threshold 0.05 --out results\robustness\fresh_only\models
.\.venv\Scripts\python.exe src\summarize_robustness.py
# 文本模型、反馈循环
.\.venv\Scripts\python.exe -W ignore src\extend_direction.py
.\.venv\Scripts\python.exe -W ignore src\feedback_loop.py
.\.venv\Scripts\python.exe -W ignore src\feedback_loop.py --stocks GME AMC --name gme_amc
```

- 面板的模型最慢（每组 15–20 分钟），可以几条同时跑。文本模型约 2 分钟，反馈循环每次约 5 分钟。
- 文本模型的阈值规则事先定好（0.6/0.7/0.8/0.9 里两类精确率都到 80% 的最低一档），这次没有一档过线，所以不会写出新的帖子表。

**常见问题**

- 长时间停在 `rate limited` 或 `retrying`：服务器在限速，脚本会自己等。全量抓取里 `Timeout` 很常见，也不用管。
- 跑测试：`.\.venv\Scripts\python.exe -m pytest -q tests`。
- `.gitignore` 已经排除了 `data\raw\`、`data\interim\` 和 `.venv`，帖子和截图不会被上传。

## 6. 接下来的步骤

按顺序列出剩下的工作，对应 README 流程表的第 2–7 步，最后是报告。这里把代码提取排到价格前面，因为要先算出前 50 只股票才知道下载哪些。

**先跑 PoC，再跑全量（PoC 已完成，结果见第 3 节）。** 窗口是 2024-10-02 至 2025-10-29，标的是大盘（SPY）和 9 只股票，只用文字和加上 OCR 各跑一遍。

- 为什么不是一个月：60 天标准化和 20 天目标至少要 80 个交易日，一个月连指数都算不出来。
- 为什么选这段而不是 GameStop：它包含 2025 年 4 月的关税暴跌，正是"Gain 不等于贪婪"的来源；GameStop 在 2021 年 1 月，本来就要在稳健性检验里去掉；这段也不碰测试年。
- PoC 只验证流程，不下结论：只有一次大跌，样本太小。
- 跑通之后，在同一窗口上加 OCR，量出它多带来多少覆盖率：已知方向的帖子翻了一倍，预测力看不出变化，但这个窗口本来也看不出来。全量 OCR 怎么跑还没定。

1. **股票代码与交易日对齐**（`src/extract_tickers.py`，脚本已写好，等全量数据）
    - 代码：匹配 `$TICKER` 和大写词，对照 Nasdaq Trader 的代码表（加上一份手写的退市和改名清单），再用停用词表去掉 A、IT、DD、YOLO、CEO 这类误伤。标题优先，正文只在标题没有代码时才用。
    - 时间：用 NYSE 每天的实际收盘时刻，收盘后或非交易日发的帖子算到下一个交易日。
    - 输出：`data/interim/posts_aligned.parquet`、`results/tickers/ticker_counts.csv`。
    - 全量抓完后要做：看 `ticker_counts.csv` 前 150 名和 `unmatched_tokens.csv`，补停用词和退市清单；用 `ticker_audit.csv` 随机抽 100 条人工核对，代码正确率至少 90%。试抓数据上有代码的 20 条里，改规则前 17 条全对。
    - 核对结果（11 月 5 日，已完成）：
        - **看名单**：前 450 名（再粗看到约 1,100 名）和 `unmatched_tokens.csv` 里可疑的代码，逐个看了测试年之前的帖子。
            - 68 个普通词和缩写改成只认 `$` 写法，比如 `HOLD THE LINE`、`HF`（hedge fund）、`RC`（Ryan Cohen）、`SI`（short interest）、`HELP`、`TIME`。
            - 13 个有歧义的真股票（`TD`、`MA`、`PI` 等）要后面跟着期权或股份字样才认。
            - `$ROPE`（自杀梗）和加密货币（`XRP`、`BTC` 等）一律不算。
            - `APPL` 归到 `AAPL`，`GNUS`、`FFIE`、`XSPA` 改名后归到新代码。
            - 补了 29 个退市或转去 OTC 的交易所股票，比如 `ZOM`、`FSR`、`SRNE`。
            - 只在 OTC 交易过的股票不收：WSB 的版规禁止，也没有一只接近前 50 名。
        - **抽查分三轮，每轮都从测试年之前随机抽 100 条，种子分别是 5800、5801、5802**：
            - 第 1 轮：按帖子算 89% 完全正确。找到代码的 31 条里只错 1 条（`WAY TO GO`）。漏判多是大小写混写（"Nakd"、"Spy"）和公司名。
            - 改规则：股票池里不会被当成普通单词的代码，接受小写和首字母大写的写法；补上股票池公司的无歧义名称。
            - 第 2 轮：90% 完全正确，但暴露出全大写标题里股票池代码被漏掉（"AMC TO THE MOON" 这类，5 条）。
            - 再改规则：全大写文本里也认这些代码。
            - 第 3 轮按事先说好的作为最终测量，之后不再根据抽查改规则：93% 完全正确，找到代码的 30 条全对。会影响分析的错误（股票池或大盘帖）有 3 条："GME/AMC" 斜杠后的 AMC、首字母大写的 "Wish"、复数的 "Blackberrys"。
        - **还要注意**：
            - 这是我（Claude）看标题和正文做的初筛，不是作者核对，最好由作者复核第 3 轮。
            - 第 3 轮和前两轮有 1 条帖子重复。
            - 只把标题当作比较对象提到的股票也会被算上（比如"想复制 GameStop 现象"的帖子）。
            - 每轮的样本和判断都存在 `data/interim/ticker_audit_round{1,2,3}*.csv`，只留在本地。
2. **价格数据**（`src/download_prices.py`，脚本已写好，等股票池）
    - 输入：SPY、QQQ，加上提到最多的 50 只股票（含已退市的）。
    - 输出：`data/raw/prices/`，每只一个日线 CSV（开高低收、复权价、成交量），2019 年 10 月起。用 yfinance，只在本地用，不上传。
    - 做完：每只都有数据，缺失或已退市的列在 `results/tickers/missing_prices.csv`，写进报告的局限里。
    - 12 月初要再下一次（加 `--force`）：2026 年 10 月的帖子要到 11 月 30 日才有完整的未来 20 个交易日。
3. **押涨/押跌标注**（`src/label_direction.py`，第一层已写好）
    - 第一层：关键词规则（puts/calls、short/long、反向 ETF、VIX 看涨期权算押跌）。在 2025 年 4 月判出押跌 12.6%、押涨 6.4%，其余 81% 是未知；准确率还没有用金标准验证。
    - 第二层：截图 OCR（`src/ocr_posts.py` 和 `src/parse_screenshots.py`，已写好），用 RapidOCR（`pip` 能装，不用 Tesseract）。流程是下载、识别、只存文字、不留图片。PoC 跑通后就开始，因为图片在持续失效。解析规则只从明确写出持仓的行取代码，所以不会把 `P/L (NOK)` 里的货币当成股票。在 27 张真实截图上方向全对、代码 25 张全对，但这些文字写规则时都看过，属于样本内结果。样本外的抽查结果见第 3 节，最终仍要用金标准验证。
    - 截图优先于标题和正文；截图上两个方向都有就算未知。截图读出的代码所有特征组共用。
    - 第三层（12 月 2 日砍掉，作者没有时间标 300–500 条金标准）：原计划用 `src/train_direction.py` 训练 TF-IDF 加逻辑回归和 SVM，只填前两层判断不了的帖子。代码留在仓库（只用模拟数据测过），列为后续工作。
    - 改为：作者核对 50 条（第 5 节），用 `src/score_label_check.py` 报告每类的精确率和加权精确率，再加文字和截图的一致率。读法见第 2 节"标签准确率怎么测"。
4. **贪婪/恐惧指数**（`src/build_index.py`，已写好；通用情绪分在 `src/text_sentiment.py`，VADER 和 FinBERT 都已接好）
    - 按股票和大盘统计每个交易日的四类数量，按研究设计里的办法归一化和标准化。
    - 输出：`data/processed/index_daily.parquet`，外加一张指数和 SPY 走势的对照图。
5. **领先还是回声**（`src/lead_lag.py`，已写好）
    - 对每个指数列做双向检验，判定标准见第 2 节。
    - 输出：`results/lead_lag/`。个股层面用 `--panel`（市场调整后的收益，标准误按日期聚类，所有股票同步平移）。`fear` 的两个部分单独写到 `*_fear_parts_*`。
    - 全量后要做：在测试年之前的数据上，重算两个部分和 VIX、过去收益的关系，检验它们是否真的像恐惧。
6. **建模与评估**（`src/train_models.py`，已写好；个股面板用 `--pool`，按日期切分；校准表已有，校准图还没画）
    - 各特征组 × 模型，按时间滚动验证并空出 20 个交易日，最后一年做测试。测试年用 `--test-start 2025-11-01 --end 2026-11-01`，模型只训练一次（命令见第 5 节）。
    - 做完：`results/` 里有 ROC-AUC、PR-AUC 表格（带分块 bootstrap 置信区间）、校准图和稳健性检验。
    - 稳健性检验（只用测试年之前的数据）：大盘的四组和 8 只股票面板的四组都已跑完（12 月 5 日，结果见第 3 节，命令见第 5 节第 8、10 步），校准图也画了。还没做：去掉被删的帖子、区分期权和正股。
    - 消融实验已跑完（12 月 5 日，探索性，第 5 节第 9 步）。
7. **加密货币扩展**（加分项，时间允许再做）
    - 抓 r/CryptoCurrency 和 r/SatoshiStreetBets。它们没有统一的 Gain/Loss flair，抓取脚本要加一个不按 flair 筛选的模式。
    - 用 WSB 训练好的分类器识别晒单，和 alternative.me 的 Crypto Fear & Greed Index 对比；价格从交易所公开接口拿。
8. **报告与展示**
    - IEEE 格式至少 6 页，放在 `reports/`；展示用试点图、指数图和模型对比表。
    - 框架在 `reports/main.tex`：方法部分已按实际设计写好，所有结果都标了 `\todo`。这台机器没装 LaTeX，要到 Overleaf 上编译，还没编译过。

## 7. 关键约定

**时间对齐**

- 一律用原始帖子的 `created_utc`（UTC 秒）对齐交易日，不要用按天汇总的数。试点 CSV 经核对是按 UTC 午夜切日的，美东时间是前一天晚上 8 点（冬令时 7 点）。
- 收盘后（美东下午 4 点以后，提前收盘日是下午 1 点）和非交易日的帖子算到下一个交易日。
- 预测目标只用当天收盘之后的价格，特征只用当天收盘及以前的信息。

**避免偷看未来**

- 股票池只用 2025 年 11 月之前的帖子来选（`--universe-end`）。用上测试年的帖子选股，等于让测试集提前影响样本。
- `score`、`num_comments` 是存档时的数，可能晚于发帖时间，不能直接当特征。

**数据合规**

- 只用于非商业研究；不存用户名；截图只在本地处理，不重新发布。
- 原始帖子和价格只留在本地（已在 `.gitignore` 里排除），GitHub 上只放代码、文档和按天汇总的统计。
- Arctic Shift 是免费的社区服务：不要把 `--pause` 调到 1.5 秒以下，不要同时开多个抓取窗口。

**AI 协助**

- 按课程政策，README 和提案的致谢里都写了 AI 协助声明，报告里也要保留。
- 代码可以由 AI 写，但要跑过、看懂，展示时能解释每一步。金标准标注和最终结论由作者自己判断。

## 8. 风险与待办问题

最大的风险是工作量和方向标注的覆盖率，而不是新颖性。

| 风险 | 影响 | 应对 |
| --- | --- | --- |
| 指数只是过去行情的回声 | 看起来能预测，其实只是过去收益的替身 | 双向检验，控制到 60 天的收益和 VIX；回声也是有效结论 |
| 全量跑一次要一两天 | 设计有问题时代价很大 | 先跑 PoC，再付全量的时间 |
| 判断得出方向的帖子偏少 | PoC 窗口加上 OCR 后 28.9% 有方向（未删除 39.9%，被删 15.6%），其余算"未知"；有方向的帖子有 75% 来自未删除的帖子 | 全量后重算覆盖率，和只用文字、去掉被删帖子的结果对照；原计划用金标准训练分类器再补一层，12 月 2 日已砍掉 |
| 截图持续失效 | 小样本里 46% 已经 404，作者删帖的几乎全没了；全量 OCR 时 39.8% 的带图帖子一张图都读不出 | 已跑完 OCR，只存了文字；报告里按帖子状态和年份写清缺口，并和只用文字的结果对照 |
| 个股数据稀疏 | PoC 窗口加上 OCR 后，TSLA、NVDA 只有 8% 的交易日没有帖子，其余 7 只有 32–71% | 只做讨论最多的 50 只，或按周汇总；全量后再定 |
| 幸存者偏差 | 退市股票价格拿不到；BBBY 这个代码在 Yahoo 上的历史从 2026-07-17 才开始，不是当年那家公司 | 列出缺失清单，写进局限；历史起点远晚于首次提及的股票会自动标出 |
| 工作量偏大 | 6 周做不完 | 先做核心范围，CNN 和加密货币放最后 |
| Arctic Shift 不稳定 | 抓取中断或超时 | 脚本自动重试和续传；实在不行用它的按版块打包下载 |

**待办**

- [x] 跑一个月的试抓，确认接口格式
- [x] 开始全量抓取（11 月 2 日启动）
- [x] 全量抓取完成，`failed` 已清空（11 月 2 日）
- [x] 决定全量 OCR 怎么跑：抓完直接跑，沿用 PoC 已读的结果（11 月 2 日启动）
- [x] 核对股票池：`LINE`、`TD` 是误判，已移出；`OPEN` 是真股票（94% 写成 `$OPEN`），留下。抽查结果见第 6 节第 1 步
- [ ] 作者复核第 3 轮代码抽查（`data/interim/ticker_audit_round3_sample.csv` 和 `ticker_audit_round3.csv`）
- [x] 在 GitHub 发布仓库并推送
- [ ] 提交前把私有仓库的访问权限开给老师
- [x] 查 Semenova 等人 2023 年论文，确认没用过 Gain/Loss flair（结果见第 3 节；提交前作者最好再亲自读一遍）
- [ ] 确认课程是否允许用 yfinance 拿价格
- [ ] 确认展示日期是不是 12 月 7 日
- [x] 定回撤阈值：SPY 5%、个股 15%（12 月 2 日），按波动率调整的阈值只做稳健性检验
- [ ] 提交报告前读完 Pan & Poteshman 2006、Lakonishok 等人 2007、Antweiler & Frank 2004 的全文（目前只看过摘要和二手介绍）

## 9. 时间表与参考资料

| 周 | 日期 | 里程碑 |
| --- | --- | --- |
| 1 | 11/2–11/8 | 抓数据、搭原型 |
| 2 | 11/9–11/15 | 对齐、OCR、开始标注 |
| 3 | 11/16–11/22 | 分类器和指数 |
| 4 | 11/23–11/29 | 建模与验证（核心分析完成） |
| 5 | 11/30–12/6 | 稳健性、回测、出图；有余力做加密货币 |
| 6 | 12/7–12/14 | 课堂展示（预计 12/7）；12/14 交期末报告 |

**参考资料**

- [Arctic Shift API 文档](https://github.com/ArthurHeitmann/arctic_shift/blob/master/api/README.md)：抓帖子用的接口、参数和限速说明
- [Sui & Wang 2025, Review of Finance](https://econpapers.repec.org/RePEc:oup:revfin:v:29:y:2025:i:6:p:1663-1697.)：社交传播偏差，理论锚点
- [Semenova 等人 2023, arXiv 2308.09485](https://ideas.repec.org/p/arx/papers/2308.09485.html)：最接近的 WSB 研究，待读全文
- [Semenova & Winkler 2021, arXiv 2104.01847](https://arxiv.org/abs/2104.01847v4)：WSB 社交传染与牛市
- [Bradley 等人 2024, Review of Financial Studies](https://econpapers.repec.org/RePEc:oup:rfinst:v:37:y:2024:i:5:p:1409-1459.)：WSB 投资研究的价值
- [Cookson & Niessner 2020, Journal of Finance](https://econpapers.repec.org/RePEc:bla:jfinan:v:75:y:2020:i:1:p:173-228)：StockTwits 自标看涨看跌，用来说明我们的区别
- [Pan & Poteshman 2006, Review of Financial Studies](https://econpapers.repec.org/RePEc:oup:rfinst:v:19:y:2006:i:3:p:871-908)：put/call 比越高，股票之后越弱，和 H2 的方向相反
- [Lakonishok 等人 2007, Review of Financial Studies](https://econpapers.repec.org/RePEc:oup:rfinst:v:20:y:2007:i:3:p:813-857.)：期权市场的实际交易，买入 put 占比很小
- [Antweiler & Frank 2004, Journal of Finance](https://www.econbiz.de/Record/is-all-that-talk-just-noise-the-information-content-of-internet-stock-message-boards/10005214323)：留言板是不是噪音，波动率这条后备方向的依据
- [Crypto Fear & Greed Index](https://alternative.me/crypto/fear-and-greed-index/)：加密货币扩展的对照指数
- 完整参考文献见 `docs/proposal/` 里的提案

## 10. 给本地 AI 助手的说明

如果用 Claude Code、Codex、Cursor 等工具在本机接手这个仓库：

- 先读本文件和 `README.md`，再动手。
- 不要提交 `data/` 下的原始数据，不要保存任何用户名或作者字段。
- 改了 `src/collect_posts.py` 之后，先跑 `python -m pytest -q tests`，全部通过再提交。
- 对 Arctic Shift 的请求间隔不低于 1.5 秒，不要并发抓取。
- 新脚本放在 `src/`，数据按 `data/raw → data/interim → data/processed` 流转，图表放 `results/`。
- 每完成一步，更新 `README.md` 里的流程状态表和本文件的"当前状态"。
