# 中文多分类任务的离线实验协议

中文任务有独立的任务 ID、标签表、数据版本、划分、训练快照与本地模型。当前在线工作台和英文短信的历史报告继续使用原入口。

## 数据与划分

先由项目所有者选定可用的来源、版本及许可。操作者把该版本转换成 UTF-8 JSONL，保留稳定样本 ID、原文、公开数据的参考标签，以及可用的来源分组和官方划分。任务定义固定来源名称、许可、不可变版本、标签集合、划分方式和随机种子。正式评估前还需冻结源归档摘要、转换脚本、外发条款、逐类指引、数据清单摘要和完整评估方案。自编的数据只用于软件验证。

规范化相同的文本及同一来源组的全部成员归到同一连通组。规范化使用 Unicode NFKC、大小写折叠与空白合并。规范化重复且参考标签矛盾时，先查来源再生成快照。相同文本仅保留一条代表，确定代表时按 ID 排序。该规则无法识别所有改写。来源自带划分时必须保留边界，任何组跨官方划分即拒绝准备，由操作者记录原因、作出预先声明的一致处理后另建数据版本。没有官方划分时按组 SHA-256 固定切到 70% 训练、15% 校准、15% 测试区间，比例为目标值；保留每个分区的实际行数。训练须覆盖所声明的类别。校准与测试须非空，各自按预定分组照实报告缺失类别。

## 本地基线与人工环节

基线固定为字符 1–3 gram 的 TF-IDF 加多项逻辑回归，最多 24,000 个特征，L2，C=1。仅在训练区拟合词表、IDF 和权重。校准区只输出每类概率和参考标签，供本人实现分割保形校准。当前 CLI 不提供测试区评分入口。请在单独私有路径保存文本、词表、数值权重与逐条结果。

后续使用大模型作标注时，须冻结提示与标签定义，用训练样本按组得到的折外小模型预测，与同一批训练 ID 的大模型预测对齐。两者在某一条记录上的分歧供人工复核。保留参考标签、大模型建议、小模型建议、最终人工标签与理由；一致的机器建议仍只算弱标签。区分公开参考标签监督的基线与使用模型建议、人审结果所得的候选。训练标注的调用量、人审工作量与测试期推断成本分别统计。

## 待冻结的最终评测

所有者亲自实现分割保形校准函数和 McNemar 精确检验。在训练与模型选择均已结束后，使用独立校准区确定预测集合阈值，冻结阈值、目标误覆盖率、类别顺序、实现版本，以及空集或多标签集合转交大模型的规则。报告预测集合的实际覆盖率与转交比例。基于独立新测试区，在事先确定的样本与失败处理口径上，以小模型、大模型、组合三行报告样本数、准确率、调用次数与费用。失败或未知调用不能从分母中消失。组合复用相同样本已有的大模型输出，依照实际转交 ID 核算费用。数据集、方案和软件版本需先冻结并提交，收费请求先 dry-run 报价并取得预算授权，一次执行新测试。英文短信指标不参与本表。

## 从自有数据运行

安装仓库现有的 requirements-backend.txt 依赖，从仓库根目录运行。下面的路径示例假定已把源文件放在仓库外的私有工作目录。任务文件声明所有类别，labels 的顺序也是后续概率向量的顺序。官方 dev 映射为 calibration；如需调参或查看模型表现，先按组单独拨出开发区。开发区和校准区的来源、分组、缺类情况应分别记录。

```json
{"task_id":"zh-sample-v1","source":"内部自编验证样本","revision":"v1","license":"自编测试","labels":["天气","出行","音乐"],"split_policy":"official","seed":42}
```

UTF-8 rows.jsonl 的每行形如下面的对象。ID 必须全局唯一，同一来源组使用相同的 group_id。group_id 可省略；没有官方划分时，task.json 的 split_policy 改为 group-hash，输入不带 split。三行示例说明字段，实际输入须覆盖所有训练类别，并有非空的校准区和测试区。

```jsonl
{"id":"train-01","text":"今天会下雨吗","label":"天气","group_id":"天气问法A","split":"train"}
{"id":"cal-01","text":"请播放一首轻音乐","label":"音乐","split":"calibration"}
{"id":"test-01","text":"查到北京的车次","label":"出行","split":"test"}
```

```sh
python -m textlab.chinese prepare --task "$LAB/task.json" --rows "$LAB/rows.jsonl" --out "$LAB/snapshot"
python -m textlab.chinese fit --root "$LAB/snapshot" --out "$LAB/baseline"
python -m textlab.chinese predict --model "$LAB/baseline" --text '明天北京会下雨吗'
python -m textlab.chinese predict --model "$LAB/baseline" --rows "$LAB/development.jsonl" --out "$LAB/dev-probabilities.json"
```

首次设置 LAB 时令其指向这个实验的私有目录。prepare 按分区生成 JSON、规范化后的源记录摘要、分区内容摘要及快照身份。修改来源需使用新路径。fit 仅读训练分区，保存非可执行的 JSON 词表、IDF、权重、类别顺序、训练来源和依赖版本。每个新候选模型使用独立目录。单条预测打印前三类和对应的原始概率分数。批量 predict 接受含 id 和 text 的 JSONL，输出包含 model_id、snapshot_id、labels 和按输入次序排列的 rows。每行有 id、predicted、probabilities。数据与词表均可能保留原文片段，私下保管。

## 训练标注与人工复核

大模型输出由操作者另行取得，文件格式为 JSON。model 写真实模型标识，prompt_sha256 绑定实际使用的完整提示，rows 覆盖快照全部训练 ID，每行有 id 和 label。以下示意省略其余训练 ID。缺少、重复或混入其他分区的 ID 都会在训练前报错。当前工具不会发起标注请求。

```json
{"snapshot_id":"<来自 snapshot.json>","model":"<实际提供方和模型版本>","prompt_sha256":"<64 个小写十六进制数>","rows":[{"id":"train-01","label":"天气"}]}
```

```sh
python -m textlab.chinese review-queue --root "$LAB/snapshot" --teacher "$LAB/teacher.json" --folds 3 --out "$LAB/review"
python -m textlab.chinese fit-reviewed --root "$LAB/snapshot" --queue "$LAB/review" --reviews "$LAB/human.json" --out "$LAB/reviewed-model"
```

review-queue 在训练区用 StratifiedGroupKFold 得到折外预测。每折独立拟合词表和权重，同组数据不同时出现在该折的训练与预测部分。review/review.json 含 queue_id、可用标签及分歧样本的盲审编号和原文。编号与排序均独立于上游 ID；其映射保留在操作者一侧。审核时只看这份文件，逐条阅读原文并写 human.json。其格式为 `{"queue_id":"…","rows":[{"id":"…","label":"…","reason":"阅读原文后的依据"}]}`。human.json 的 id 使用审核表给出的盲审编号。训练前会重新按冻结数据校对原文和编号。必须恰好覆盖分歧样本；当队列为空时使用空列表。其他操作者记录保存在 decisions.json。

fit-reviewed 对分歧样本使用人工复核的标签。两个模型达成一致且与公共参考标签一致时，使用来源参考标签；两个模型一致却与参考标签冲突时，从该候选训练集排除，并记录 excluded_joint_conflict。模型保存所用记录、复核结果的摘要及各来源计数。原有参考标签保留在来源快照中。通过保存的模拟大模型响应可验证流程，模拟响应的结果仅作工程检查。

## 估价与校准接口

budget 从已校验身份的 snapshot.json 取计数，逐条训练标注和一次全量大模型测试对照分开计价。调用前需按实际模型设置输入和输出 token 的每请求硬上限，填写对应时段的币种、每百万 token 的输入和输出价。下面的环境变量由操作者填写，命令仅读元数据。估算假设每条记录发一次，组合回放复用测试对照的结果，不另计请求。input-token-cap 表示包括系统提示、类别清单、用户指令与消息封装的整条请求输入预算。由于 budget 只读快照元数据，其输出以 input_cap_verified=false 标记这一假设。真实发送前需要按提供方对应模型的分词与请求模板逐条确认上限，并在生成参数里设置输出 token 限制。运行器还需记录每次发送前的预算预留和失败/未知状态。

如选 deepseek-flash，2026-11-28 核对的人民币高峰时段价格为每百万输入 token 2 元（缓存未命中）、每百万输出 token 8 元。空闲时段相应为 1 元和 4 元。保守场景填 INPUT_PRICE=2、OUTPUT_PRICE=8、CURRENCY=CNY；使用前核对当日费率。每条请求的实际费用据提供方返回的缓存命中与未命中输入、输出用量和所处时段核算。[DeepSeek 官方定价](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)

```sh
python -m textlab.chinese budget --root "$LAB/snapshot" --input-token-cap "$INPUT_CAP" --output-token-cap "$OUTPUT_CAP" --input-price-per-million "$INPUT_PRICE" --output-price-per-million "$OUTPUT_PRICE" --currency "$CURRENCY"
```

模型确定后再为本人导出校准数据。命令检查模型的 snapshot_id 与校准分区的内容摘要；每行的 label 是来源参考标签，group 是分组摘要，probabilities 各列依照顶层 labels 排列。

```sh
python -m textlab.chinese calibration --root "$LAB/snapshot" --model "$LAB/reviewed-model" --out "$LAB/calibration-probabilities.json"
```
