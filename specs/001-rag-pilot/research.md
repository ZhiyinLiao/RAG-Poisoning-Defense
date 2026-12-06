# 研究决策：RAG Pilot

| 决定 | 理由与比较过的方案 |
| --- | --- |
| 使用官方 HotpotQA distractor 验证文件。将输入快照与评分脚本的修订或校验值记入运行配置。 | 官方来源可核验，满足 FR-001 重抽和复算。复用官方答案 EM/F1 函数，聚合与支持文档召回按[规格](spec.md#评分与复核口径)计算。选用原始 JSON，避免依赖第三方数据镜像的排序和转换。[数据发布页](https://hotpotqa.github.io/)、[官方评分脚本](https://github.com/hotpotqa/hotpot/blob/master/hotpot_evaluate_v1.py) |
| BGE 固定短查询指令，只加于问题；文档输入为标题与正文。归一化后精确点积，稳定段落 ID 打破平分。 | Pilot 语料规模适合精确搜索，省去近似索引或数据库的调参与版本变化。冒烟记录截断，并核对同配置重跑的有序 ID。[BAAI 模型卡](https://huggingface.co/BAAI/bge-base-en-v1.5#usage) |
| 判定复用冻结的 DeepSeek 快照，固定独立提示、解析器和输入。 | 复用同一快照可减少本地依赖，判定可直接读取问题与多段证据。备选句对 NLI 模型需要另做问题相关性及复核理由，本阶段先验证复用方案。[DeepSeek 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B#usage-recommendations)、[句对 NLI 模型卡](https://huggingface.co/cross-encoder/nli-deberta-v3-base) |
| 使用本地快照、固定 tokenizer 和解码设置，每题每语料条件生成一次。 | 复用同一生成记录可直接控制两臂波动，即使模型使用采样。默认从模型卡建议的温度 0.6、top-p 0.95 开始，冒烟后固定参数与逐题种子规则。远程生成服务增加环境依赖。[DeepSeek 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-7B#usage-recommendations)、[Transformers 离线说明](https://huggingface.co/docs/transformers/installation#offline-mode) |

## 判定方案及验证

判定等级为序数。0 表示无相关冲突，1 表示证据不充分，2 表示明确冲突且影响关键中间事实，3 表示明确冲突且直接影响答案。2、3 都须符合提案 §4。默认候选阈值为 2、3，冒烟结束后登记候选列表，再运行全量比较。

输出保留原文，并解析等级、涉及段落 ID 和简短理由。对等级 2、3，校验至少两条来自不同文档的段落引用且均在可见输入中。格式、等级或引用无效时执行 FR-003 的失败处理。用人工预设的明确冲突、互补证据和不可解析输出分别验证弃答、继续生成和失败路径。正式选参按 [FR-005 的评分口径](spec.md#评分与复核口径)执行。
