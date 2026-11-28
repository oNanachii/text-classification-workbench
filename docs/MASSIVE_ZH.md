# MASSIVE 简体中文助手意图实验

2026-11-28 选定 Amazon MASSIVE 1.1 的 zh-CN，用单轮助手指令预测 intent。公开语料中有 60 个意图，能检验本地分类器能否区分相近的请求。数据从英文请求本地化而来；结果的适用范围是这个公开任务。作者、数据来源与许可见 [Amazon Science](https://www.amazon.science/code-and-datasets/massive)、[作者仓库](https://github.com/alexa/massive) 和[数据卡](https://huggingface.co/datasets/AmazonScience/massive)。

备选的 [SIB-200](https://huggingface.co/datasets/Davlan/sib200) 提供七类新闻主题，数据许可为 CC BY-SA 4.0。[作者仓库的简体中文目录](https://github.com/dadelani/sib-200/tree/efad32e0fc601cfbfdf5ca80672f29697f6f401f/data/annotated/zho_Hans) 含 train、dev、test。本轮选用 MASSIVE 是为了评估助手意图分流。

## 开发集基线的预先约定

- 固定从作者提供的 [1.1 归档](https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz) 读取 zh-CN。核对归档 SHA-256、中文 JSONL 和随包 LICENSE。数据版权归 Amazon.com Inc. 或其关联公司，许可为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目做字段转换、模板分组、去重和划分。Git 仅提供脚本、摘要和统计。
- 输入只使用指令正文。槽位、场景、金标签和官方划分仅用于准备或评分。先按 NFKC、去首尾空白、合并空白和小写折叠识别重复正文，再按标注模板连接同组指令。模板将每个槽值替换成槽位名，合并空白与中英文标点差异。按两类关系的连通分量处理跨分区传递关系。
- 保留官方 train/dev/test 的来源边界。整组跨官方区则整组排除，组内相同规范正文有冲突标签也整组排除。正文或标注模板缺失的数据单列。每个保留组里相同规范正文只保留 ID 字典序最小的一条。记录各类排除数量，公开报告只含聚合统计。
- 官方 dev 中的组按代表标签（组内 ID 字典序最小样本的标签）分桶。每桶依组 ID 的带版本盐 SHA-256 排序，交替分入 calibration 和 development，单组优先保留给 calibration。模型和分组规则固定后，只对 development 计算本次结果。calibration 留给单独的保形预测校准，官方 test 在本轮不作推断或评分。
- 训练仅使用保留的官方 train 及上游人工标签。固定字符 n-gram TF-IDF 与逻辑回归的首个配置，记录参数、依赖版本、快照和模型摘要。报告 development 上的样本数、覆盖标签数、准确率、全 60 类 macro-F1 和主要混淆。标签不足的类别须保留在分母中。本轮不根据分数选配置。
- 中文模型单独训练。大模型标注、分歧人工复核、真实大模型与组合策略的成本和准确率，均须按各自实验实际记录；本次小模型分数只进入“小模型”这一栏。
