# MASSIVE 简体中文助手意图实验

2026-11-28 选定 Amazon MASSIVE 1.1 的 zh-CN，用单轮助手指令预测 intent。公开语料中有 60 个意图，能检验本地分类器能否区分相近的请求。数据从英文请求本地化而来；结果的适用范围是这个公开任务。作者、数据来源与许可见 [Amazon Science](https://www.amazon.science/code-and-datasets/massive)、[作者仓库](https://github.com/alexa/massive) 和[数据卡](https://huggingface.co/datasets/AmazonScience/massive)。

备选的 [SIB-200](https://huggingface.co/datasets/Davlan/sib200) 提供七类新闻主题，数据许可为 CC BY-SA 4.0。[作者仓库的简体中文目录](https://github.com/dadelani/sib-200/tree/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/annotated/zho_Hans) 含 train、dev、test。本轮选用 MASSIVE 是为了评估助手意图分流。

后续的教师标注、分歧裁决、校准与单次封存测试均已完成。2,354 条测试指令上，单用本地模型、单用 DeepSeek、使用组合策略的准确率分别为 75.06%、78.80%、79.35%。下文保留的是此前的开发集实验。[最终对照与费用](MASSIVE_FINAL_RESULTS.md)

## 开发集基线的预先约定

- 固定从作者提供的 [1.1 归档](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) 读取 zh-CN。核对归档 SHA-256、中文 JSONL 和随包 LICENSE。数据版权归 Amazon.com Inc. 或其关联公司，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目做字段转换、模板分组、去重和划分。Git 仅提供脚本、摘要和统计。
- 输入只使用指令正文。槽位、场景、金标签和官方划分仅用于准备或评分。先按 NFKC、去首尾空白、合并空白和小写折叠识别重复正文，再按标注模板连接同组指令。模板将每个槽值替换成槽位名，合并空白与中英文标点差异。按两类关系的连通分量处理跨分区传递关系。
- 保留官方 train/dev/test 的来源边界。整组跨官方区则整组排除，组内相同规范正文有冲突标签也整组排除。正文或标注模板缺失的数据单列。每个保留组里相同规范正文只保留 ID 字典序最小的一条。记录各类排除数量，公开报告只含聚合统计。
- 官方 dev 中的组按代表标签（组内 ID 字典序最小样本的标签）分桶。每桶依组 ID 的带版本盐 SHA-256 排序，交替分入 calibration 和 development，单组优先保留给 calibration。模型和分组规则固定后，只对 development 计算本次结果。calibration 留给单独的保形预测校准，官方 test 在本轮不作推断或评分。
- 训练仅使用保留的官方 train 及上游人工标签。固定字符 n-gram TF-IDF 与逻辑回归的首个配置，记录参数、依赖版本、快照和模型摘要。报告 development 上的样本数、覆盖标签数、准确率、全 60 类 macro-F1 和主要混淆。标签不足的类别须保留在分母中。本轮不根据分数选配置。
- 中文模型单独训练。大模型标注、分歧人工复核、真实大模型与组合策略的成本和准确率，均须按各自实验实际记录；本次小模型分数只进入“小模型”这一栏。

## 本地实测（2026-11-28）

| 划分 | 指令数 | 模板连通组 | 出现的意图数 | 用途 |
|---|---:|---:|---:|---|
| 训练 | 9,708 | 9,383 | 60 | 拟合词表、IDF 和逻辑回归 |
| 开发 | 778 | 777 | 58 | 本次模型质量报告 |
| 校准 | 811 | 807 | 59 | 预留给分割保形预测 |
| 测试 | 2,354 | 2,344 | 59 | 封存，等待完整实验方案 |

原始 16,521 条中，2,655 条属于跨官方分区的连通组，39 条属于含标签冲突的组，另有 176 条组内重复。这些数字按互斥原因计数。中文原文、分区和权重保存在操作者的实验目录。[来源与分组计数](../artifacts/massive-zh/source-audit.json)

**开发集准确率 75.84%（590/778），全 60 类 macro-F1 为 0.6711。** 特征为字符 1–3 gram TF-IDF，上限 24,000 个特征。逻辑回归使用 C=1、lbfgs 和 seed=42。开发集没有 audio_volume_other、general_greet 的参考样本；这两类按预登记规则计入 macro-F1，零分母记 0。最多的一种混淆是 6 条查询日程被预测为创建日程。模型的训练标签来自原始数据。组合模型后续在单独冻结的测试区完成评估。[完整混淆计数、模型参数与数据指纹](../artifacts/massive-zh/development.json)

本机单句试用中，“明天北京会下雨吗”被判为 weather_query，模型分数 0.823。这个分数尚未校准。单句试用未计入上述统计。

## 本地复现

以下命令在仓库根目录运行，使用已安装仓库训练依赖的 Python。exp 指向实验工作目录，原始数据与权重留在 Git 之外。最后两步分别重建开发集统计、试用新指令。

```sh
exp="$(mktemp -d)"
curl -fLsS 'https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz' -o "$exp/massive-1.1.tar.gz"
python -m textlab.massive_zh --archive "$exp/massive-1.1.tar.gz" --out "$exp/source"
python -m textlab.chinese prepare --task "$exp/source/task.json" --rows "$exp/source/rows.jsonl" --out "$exp/snapshot"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m textlab.chinese fit --root "$exp/snapshot" --out "$exp/model"
python -m textlab.massive_report --source "$exp/source" --model "$exp/model" --out "$exp/development-report.json"
python -m textlab.chinese predict --model "$exp/model" --text '明天北京会下雨吗'
```

开发集输入 SHA-256 与训练快照在首次推断之前已登记。报告程序检查这两个值，只读指定开发子集和模型。原始归档及其成员的摘要由转换器独立核对。[离线实验、训练标注与复核命令](CHINESE_TASK.md)
