# COMP9444 Project 013 – 生物医学命名实体识别

[English](README.md) | [简体中文](README_zh-CN.md)

本项目研究生物医学摘要中的疾病命名实体识别（NER）及其跨数据集泛化能力。我们在 NCBI Disease 上训练并比较四种 Transformer 编码器，评估它们在 BC5CDR 上的迁移表现，并基于 PubMedBERT 探索正则化与领域自适应预训练方法。

**最终提交文件：**[Notebook](notebooks/COMP9444_Final.ipynb) · [报告](report/COMP9444_Project_Report.pdf) · [演示文稿](presentation/COMP9444_Project_Presentation.pptx)

## 数据集

- **NCBI Disease：**使用官方 Train/Dev/Test 划分，分别包含 593/100/100 条记录。由于官方训练集中有一条重复记录，Train 包含 592 个不同的 PMID。Train 用于监督训练，Dev 用于选择 checkpoint，Test 用于评估域内表现。
- **BC5CDR：**每个划分包含 500 篇文档。Test 含 4,371 处疾病提及，用于跨数据集评估。Domain Adaptation 仅使用 Train 中 500 篇文档的无标签标题与摘要；不使用 Dev。疾病 NER 的目标标签不包含化学实体。

两个语料库均采用保留字符偏移的分句和分词流程，标签为 `O`、`B-Disease` 和 `I-Disease`。预处理修正了 NCBI Train 中两处不完整的标注边界，Dev/Test 标注保持不变。仓库包含 NCBI 原始数据及处理后文件，以及所需的 BC5CDR Train/Test 原始文件。[BC5CDR 来源记录](data/raw/bc5cdr/provenance.json)提供下载源的修订版本和校验值。

## 模型与方法

| 模型 | 预训练编码器 |
|---|---|
| BERT-base | `bert-base-cased` |
| BioBERT | `dmis-lab/biobert-base-cased-v1.1` |
| PubMedBERT | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` |
| SciBERT | `allenai/scibert_scivocab_cased` |

每个编码器均配备一个输出三种标签的 token 分类头。监督训练采用统一配置：学习率 `2e-5`、3 个 epoch、有效 batch size 为 16（8 × 2）、最大长度 128、AdamW、weight decay 为 0.01、10% warmup，以及随机种子 42。根据 NCBI Dev 上的严格实体级 F1 选择 checkpoint。采用首个 subword 监督，并按完整词进行分块和重建，保留原始句子的完整标签序列。训练使用标准交叉熵并保留原始类别分布；实体级指标本身并不能解决类别不平衡问题。

PubMedBERT 的改进方法包括 FGM 嵌入扰动（`epsilon=1.0`）、R-Drop 一致性正则化（`alpha=0.5`）、两者的组合、在 BC5CDR Train 上以 15% 掩码概率进行 masked language modelling 的领域自适应预训练（DA），以及 DA 后在 NER 微调阶段引入 R-Drop 的组合。改进实验以单独重新训练的普通 PubMedBERT 作为对照。

## 实验结果

以下严格实体级 F1（%）来自**最终 Notebook 中保存的输出**（§§4.2–4.3），在报告所用精度下与报告表 II、表 IV 一致。[机器可读的指标文件](results/final/notebook_test_metrics.csv)由这些已有输出提取，并非重新评估的结果。

| 初始模型 | NCBI Test F1 | BC5CDR Test F1 |
|---|---:|---:|
| BERT-base | 84.99 | 58.99 |
| BioBERT | 87.87 | 66.09 |
| PubMedBERT | **87.93** | **68.55** |
| SciBERT | 87.56 | 65.69 |

| PubMedBERT 改进实验 | NCBI Test F1 | BC5CDR Test F1 |
|---|---:|---:|
| 重新训练的对照模型 | 86.89 | 68.56 |
| FGM | 86.53 | 67.43 |
| R-Drop | **87.81** | 69.95 |
| FGM + R-Drop | 87.32 | 66.81 |
| DA | 87.42 | 69.89 |
| DA + R-Drop | 87.43 | **70.35** |

相对于重新训练的对照模型，DA + R-Drop 将 BC5CDR F1 提高了 **1.78 个百分点**，该增益根据四舍五入前的数值计算。初始 PubMedBERT 与重新训练的对照模型来自不同的训练运行。上述比较均仅使用一个随机种子，属于探索性实验：编码器及后续方法的选择参考了测试集结果，且尚未确认训练收敛。历史开发集结果和 BioBERT 调参记录保留在 `results/` 中。

## 仓库结构

```text
project/
├── README.md
├── requirements.txt
├── notebooks/COMP9444_Final.ipynb
├── report/COMP9444_Project_Report.pdf
├── presentation/COMP9444_Project_Presentation.pptx
├── src/             # 历史预处理与训练参考模块
├── data/            # 原始语料及处理后的 NCBI 文件
├── results/         # 实验记录、图表、审计记录及最终指标导出
├── models/          # 模型与 tokenizer 配置；权重保留在本地
└── outputs/         # 本地增强实验文件；当前版本未包含
```

最终 Notebook 内含完整处理流程，不导入 `src/`。为保留实验来源信息，已有结果文件别名和审计快照均予以保留。[首次发布清单](results/provenance/initial_publication_manifest.json)描述的是早期发布版本，包括当时的文件名和 LFS 权重，并非当前目录的文件清单。

## 环境配置与复现

请在虚拟环境中使用 Python 3.10 或 3.11。先按照 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)安装适合本机的 CPU/CUDA 版本，再安装其余依赖。激活虚拟环境后，**从仓库根目录**执行：

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyterlab notebooks/COMP9444_Final.ipynb
```

在 Notebook 中选择该环境作为内核。Notebook 要求 `transformers==4.57.6`，所有项目路径均以根目录为基准，包括从 `notebooks/` 启动的情况。初始环境记录为 Python 3.10.11 / PyTorch 2.14.0+cu130；最终 Notebook 的运行记录为 Python 3.11.17 / PyTorch 2.14.1+cpu。仅保持软件包版本一致，并不能保证数值结果完全相同。

**查看结果：**Notebook 保留了提交版本中的全部表格和图像，打开即可查看，无需模型权重或执行代码。

**重新评估：**保持 `RETRAIN=False`、`TRAIN_NEW_MODELS=False` 和 `RETRAIN_ENHANCEMENTS=False`。运行全部单元前，请恢复：

1. 位于 `models/{bert_base,biobert,pubmedbert,scibert}/baseline/best/` 的四个基线 checkpoint，包括权重、tokenizer 和配置文件。对应的 Dev 实验记录已保存在 `results/` 中。
2. `outputs/` 下的以下原始增强实验目录：

   ```text
   pubmedbert_baseline
   pubmedbert_method_a_v2
   pubmedbert_method_b_v2
   pubmedbert_method_ab_v2
   pubmedbert_domain_train
   pubmedbert_domain_train_b_v2
   ```

   每个目录均需包含 `model/{model.safetensors,config.json,tokenizer.json,tokenizer_config.json,vocab.txt}`、`validation_metrics.json` 和 `training_history.csv`。这六组原始实验文件**既不在提供的项目中，也不在首次 GitHub 发布版本中**，需向原实验作者获取。下载预训练编码器不能替代微调后的 checkpoint。

Notebook 会检查 NCBI 原始文件，并重建或核验处理后的导出文件。缺失的 NCBI 数据可自动下载。第 4.2.2 节从 `data/raw/bc5cdr/CDR_TestSet.PubTator.txt` 生成 BC5CDR Test 处理后文件；第 4.3.4 节使用 `CDR_TrainingSet.PubTator.txt`。这两个原始文件均已包含在仓库中。如需恢复，可从[固定版本的源数据压缩包](https://huggingface.co/datasets/bigbio/bc5cdr/resolve/6ba1463320d003e8232dfa0c3ee9aaa2559998ec/CDR_Data.zip)获取，压缩包内路径与 SHA-256 校验值见来源记录。结果目录和 `outputs/` 必须可写。

### 获取原始发布版本中的基线权重

当前 Git 版本不跟踪模型权重、checkpoints、虚拟环境或缓存。已有本地权重予以保留。原始发布版本的 10 个 Git LFS 权重仍保存在未改写的历史中，总计约 4.05 GiB。如需单独获取旧版基线文件，请先安装 Git LFS，再执行：

```bash
git clone --no-checkout https://github.com/baltiYyy/COMP9444-Project013-Biomedical-NER.git ../comp9444-baseline-archive
git -C ../comp9444-baseline-archive checkout b124299c2041851e4266c2df8140110ce50a9ada
git -C ../comp9444-baseline-archive lfs pull
```

将旧版 `models/` 中的内容复制到当前 `models/`，保持目录结构不变。本次整理未重新测试 LFS 下载。新基线训练所需的预训练编码器也可按 Notebook 中固定的修订版本下载。Notebook 包含训练代码，但尚未验证能否重新生成缺失的增强实验文件；重训时需明确配置相关开关，并遵守已有实验目录的防覆盖检查。

**验证：**[已有检查记录](results/final/repository_validation.json)涵盖 Notebook 解析、全部 70 个代码单元的语法检查、NCBI 导出文件重建后的逐字节一致性、BC5CDR 数据准备，以及每个基线模型的两个样本 CPU 推理（所检查的标签均与保存的预测一致）。未执行模型训练或完整测试集推理。由于缺少六组增强实验文件，仍未验证能否在全新内核中完整运行 Notebook。已有输出及报告、演示文稿的二进制文件均保持不变；历史审计记录描述的是早期基线验证。

## 参考文献

- BERT — Devlin 等（2019），[论文](https://aclanthology.org/N19-1423/)。
- BioBERT — Lee 等（2020），[论文](https://arxiv.org/abs/1901.08746)。
- PubMedBERT — Gu 等（2021），[论文](https://arxiv.org/abs/2007.15779)。
- SciBERT — Beltagy 等（2019），[论文](https://aclanthology.org/D19-1371/)。
- NCBI Disease — Doğan 等（2014），[论文](https://doi.org/10.1016/j.jbi.2013.12.006)。
- BC5CDR — Li 等（2016），[论文](https://doi.org/10.1093/database/baw068)。
- FGM — Miyato 等（2017），[论文](https://openreview.net/forum?id=r1X3g2_xl)。
- R-Drop — Liang 等（2021），[论文](https://proceedings.neurips.cc/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html)。
- Domain Adaptation — Gururangan 等（2020），[论文](https://aclanthology.org/2020.acl-main.740/)。
