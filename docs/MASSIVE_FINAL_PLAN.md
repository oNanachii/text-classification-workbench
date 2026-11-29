# MASSIVE 中文意图对照实验预登记

本实验比较单用字符 TF-IDF 分类器、单用 DeepSeek Flash 与两者组合。既有小模型使用上游公开标注的 9,708 条训练记录，作为折外审核的起点。完整教师候选逐条标注这 9,708 行，三折按模板组互斥生成本地折外预测。两者一致时将教师标签作为弱监督；有分歧或教师答非所问时，裁决来源可以是预先存在的公开参考标签，也可以是新收集的真人盲审。一个版本须预先选定一种来源，明确记录新的人审数与历史参考标签的数量，然后再训练。公开参考裁决路线的新人工复核数为零。在打开测试分区前冻结最终候选权重和校准阈值。

完整版本的训练教师预算上限建议为 28 元，独立终测建议为 7 元；执行取决于当次预算授权。另可注册每个意图一条、合计 60 条的训练区试验并保留原模型单独测评。此小样不用于重训整套候选。训练教师标注、训练区复核以及测试期调用分别计量。

## 数据与规则

沿用已冻结的 MASSIVE 1.1 zh-CN 快照及官方来源分区。模型身份、快照身份、测试分区摘要、60 个标签及其顺序、提示与请求参数、软件版本、预算、代码摘要和本协议在实际推断前绑定。测试只使用该快照封存的 2,354 行。测试仅执行一次。开发集 778 行的既有结果独立保存。

预定目标误覆盖率为 0.10。在模型固定后，用独立校准区 811 行的真实类别分数计算不符合度 1−p。使用升序第 ceil((n+1)(1−alpha)) 个校准分数作阈值，若秩超过 n 则所有类别均入集。含等号。新样本满足阈值的类别恰有一个时采用该类别，空集或多类别集合时采用同一行大模型结果。报告各集合大小频数、实际覆盖率与转交率，分母为完整封存批次。同一模板的样本可能相关，不对线上分布或逐个类别作覆盖保证。

每种策略按相同的所有测试 ID 计算准确率。错误响应、未派发、用量未知、校验失败等情况单列；未得到有效标签的样本按未判对计入固定分母。小模型与大模型独立预测全部行，组合通过实测大模型输出回放，严格只累计转交集合中已实际派发的请求和对应已确认用量。报告总费用、每千条费用和相对纯大模型的比例，区分调用未计价导致的缺失；准确率差异使用同一批样本正确/错误的二乘二配对表和双侧精确 McNemar 检验。三组比较均列原始 p 值，作为探索性配对描述。

付费运行前须批准币种、各阶段上限与范围。仅使用官方 DeepSeek HTTPS 接口、固定别名 deepseek-flash、非思考模式、temperature=0、最多 32 个输出 token，无工具。每个请求只包含标签指南和本条指令，参考标签、样本 ID、槽位和数据集字段不外发。逐请求先储存按峰时未命中费率估计的保守预留，然后才发送。已知用量按请求时段、缓存命中和输出计价，用量未知保留预留并停止新增发送。中断后重启同一实验只能接续未派发的 ID，禁止重复发送曾预留的请求。公共材料仅发布聚合指标与内容摘要。


## 本机命令与证据

操作者从仓库根目录运行模块，root 指向包含 snapshot.json 的独立中文快照。费用凭据只从当前进程的 TEXTLAB_DEEPSEEK_API_KEY 注入。提交后的 plan_id 与 --confirm-plan 必须完全一致，缺失凭据会在创建尝试前终止。首个授权请求单独确认，再放行固定上限的并发。每个阶段的 SQLite 记录放在操作者本机 Library/Application Support/TextModelLab/chinese-studies 下；同一数据分区只绑定一份计划，重新复制计划或更换输出目录不会释放首次终测名额。

1. 先运行 `python -m textlab.chinese_study freeze --phase train-teacher --scope all --cap-yuan 28 --concurrency 8 --root "$SNAPSHOT" --plan "$TRAIN_PLAN"`，提交计划。经授权后用 `run --root "$SNAPSHOT" --plan "$TRAIN_PLAN" --confirm-plan "$PLAN_ID"` 执行同一模块。若留有未知用量则保留预留，报告该缺失并停发。已知终态绝不补发。只在费用和响应稳定、没有未知在途记录时可接续尚未派发的样本。
2. 用 `report --root "$SNAPSHOT" --plan "$TRAIN_PLAN" --teacher-export "$PRIVATE/teacher.json" --out "$PRIVATE/teacher-summary.json"` 核算训练阶段。临时模型响应文本不写入工件。导出的逐条标签、审核队列、模型和账本在私有目录保管。
3. 用 `python -m textlab.chinese review-queue --root "$SNAPSHOT" --teacher "$PRIVATE/teacher.json" --out "$PRIVATE/queue" --folds 3` 生成分歧。用 `python -m textlab.chinese_study fit-resolved --root "$SNAPSHOT" --queue "$PRIVATE/queue" --resolution published-reference --out "$PRIVATE/candidate"` 使用来源参考裁决。若已由人盲审，改用 `--resolution new-human --reviews "$PRIVATE/reviews.json"`。在前一条路线中，折外小模型也使用来源标签训练，不据此估计节省的人类标注量。
4. 候选确定后冻结终测 `freeze --phase final --cap-yuan 7 --concurrency 8 --root "$SNAPSHOT" --model "$PRIVATE/candidate" --plan "$FINAL_PLAN"`。这一步仅使用训练记录作金额估算、用校准区计算阈值。再提交预算与配置并验证授权，用 `run --root "$SNAPSHOT" --model "$PRIVATE/candidate" --plan "$FINAL_PLAN" --confirm-plan "$FINAL_ID"` 实施一次终测。最后以 `report --root "$SNAPSHOT" --plan "$FINAL_PLAN" --out "$PRIVATE/final-summary.json"` 从持久预测重算结果和逐次费用。本次代码由 AI 辅助实现，不计作所有者已亲手掌握。
