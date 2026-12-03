# OT-BERT 推理服务测试包

工业控制协议流量分类（10 类）的 FastAPI 推理服务，用于交付测试。
结构与仓库中的 `service/` 一致，可直接用 HTTP 接口或自带脚本验证。

- 模型：`models/finetune_diff.bin`（Diff-Transformer，10 分类，seq_length=128）
- 词表：`models/encryptd_vocab.txt`（wordpiece）
- 配置：`models/bert_diff_noise_config.json`

## 目录结构

```
otbert_service/
├── app.py                 # FastAPI 服务（模型加载 + /predict/text + /predict/pcap）
├── start.sh               # 启动脚本（默认端口 8002）
├── evaluate.py            # 测试客户端（TSV / PCAP 两种模式）
├── requirements.txt       # 依赖
├── test_samples/
│   └── test_samples.tsv   # 20 条标注样本（10 类各 2 条）
├── results/               # 测试结果输出目录
└── README.md
```

> **注意**：本仓库只包含服务代码与 20 条测试样本。
> `uer/`、`fine-tuning/run_classifier.py`、模型权重和词表**不在本仓库中**，
> 需要额外下载/放置，详见文末 [仓库内容与额外下载](#仓库内容与额外下载)。

## 快速开始

```bash
# 1. 启动服务（默认 0.0.0.0:8002，GPU 1）
bash otbert_service/start.sh

# 2. 另开终端，用 20 条样本自检
python otbert_service/evaluate.py \
    --mode tsv --dataset otbert_service/test_samples/test_samples.tsv

# 3. 完整测试集
python otbert_service/evaluate.py \
    --mode tsv --dataset datasets/industrial_remove_header/test_dataset.tsv \
    --output otbert_service/results/test_tsv.json
```

预期结果（20 条样本，服务器实测）：

```
准确率     : 0.7500 (15/20)
Macro-F1   : 0.7200
```

若与 15/20 不一致，先检查模型/词表路径。完整 15,458 条测试集上 `finetune_diff.bin`
的准确率应以 `eval_fcbf_otbert.py` 的输出为准。

## 环境变量（start.sh）

| 变量                     | 默认值                                       | 说明                                    |
| ------------------------ | -------------------------------------------- | --------------------------------------- |
| `MODEL_PATH`           | `models/finetune_diff.bin`                 | 检查点                                  |
| `VOCAB_PATH`           | `models/encryptd_vocab.txt`                | 词表                                    |
| `CONFIG_PATH`          | `models/bert_diff_noise_config.json`       | 模型结构配置                            |
| `LABELS_NUM`           | `10`                                       | 类别数                                  |
| `ENCODER`              | `diff_transformer`                         | 编码器                                  |
| `SEQ_LENGTH`           | `128`                                      | 序列长度                                |
| `CUDA_VISIBLE_DEVICES` | `1`                                        | 使用的 GPU（无 GPU 也会自动回落到 CPU） |
| `PORT`                 | `8002`                                     | 监听端口                                |
| `PYTHON`               | `/root/anaconda3/envs/ET-BERT/bin/python3` | Python 解释器                           |

## HTTP 接口

服务启动后可访问 `http://<host>:8002/docs` 查看交互式文档。

### `GET /health`

```json
{"status": "ok", "model_loaded": true}
```

### `POST /predict/text`

请求体为 `text_a` 列表（与数据集 TSV 的 `text_a` 列格式完全一致：空格分隔的 hex token）：

```json
{
  "texts": ["283d 3d04 0464 642b 2b31"]
}
```

响应：

```json
{
  "predictions": [
    {
      "index": 0,
      "label": 9,
      "label_name": "EtherCAT",
      "confidence": 0.9921,
      "probabilities": [0.0002, "...", 0.9921]
    }
  ],
  "total": 1
}
```

### `POST /predict/pcap`

上传 `.pcap` / `.pcapng`，逐包返回预测结果。查询参数 `header_len` 控制每个包去掉多少字节协议头：

| 输入类型                                                   | `header_len` |
| ---------------------------------------------------------- | -------------- |
| 原始抓包（以太网 + IP + TCP/UDP）                          | `60`（默认） |
| 已由 `remove_headers_industrial.py` 去头的 splitcap 文件 | `0`          |

```bash
curl -X POST "http://127.0.0.1:8002/predict/pcap?header_len=60" \
     -F "file=@/path/to/capture.pcap"
```

## 预处理说明

模型训练数据的 `text_a` 生成方式：

1. 每个数据包去掉固定 60 字节协议头（`remove_headers_industrial.py`）；
2. 剩余字节做 hex 编码；
3. 以步长 2 取 4 个 hex 字符作为一个 token（相邻 token 重叠 2 个字符），最多 128 个 token；
4. wordpiece 分词后取前 `seq_length-1` 个 token，前置 `[CLS]`，补 `0`。

`/predict/pcap` 已内置第 1–3 步；`/predict/text` 假定输入已经是 `text_a`，只做第 4 步。
**不要**对已去头的 pcap 重复去头，否则准确率会掉到随机水平。

## 标签映射

| label | 协议        |
| ----- | ----------- |
| 0     | CIP PCCC    |
| 1     | Delta       |
| 2     | DNP3        |
| 3     | Hollysys    |
| 4     | Modbus      |
| 5     | MQTT        |
| 6     | OPC UA      |
| 7     | S7comm      |
| 8     | S7comm_plus |
| 9     | EtherCAT    |

## PCAP 目录测试

`evaluate.py --mode pcap` 会扫描按协议命名的子目录，以目录名作为真实标签（大小写不敏感）：

```
datasets/industrial_data/packet/splitcap/
├── CIP PCCC/*.pcap
├── Delta/*.pcap
├── dnp3/*.pcap
├── ...
```

```bash
# 原始 pcap
python otbert_service/evaluate.py --mode pcap \
    --pcap-dir datasets/industrial_data/packet/splitcap --header-len 60

# 已去头 pcap
python otbert_service/evaluate.py --mode pcap \
    --pcap-dir datasets/industrial_remove_header/packet/splitcap --header-len 0
```

## 仓库内容与额外下载

本仓库**只包含**以下内容：

```
otbert_service/
├── app.py
├── start.sh
├── evaluate.py
├── requirements.txt
├── README.md
└── test_samples/test_samples.tsv
```

模型推理还依赖下列文件，**它们不在本仓库中**，需要从主项目/发布页额外获取并放到指定位置：

| 需要的文件                          | 放置位置                                          | 说明                       |
| ----------------------------------- | ------------------------------------------------- | -------------------------- |
| `uer/`（整个目录）                | `<工作目录>/uer/`                               | UER 框架代码，118 个文件   |
| `fine-tuning/run_classifier.py`   | `<工作目录>/fine-tuning/run_classifier.py`      | 提供 `Classifier` 类     |
| `finetune_diff.bin`（约 504 MB）  | `<工作目录>/models/finetune_diff.bin`           | OT-BERT 检查点，需单独下载 |
| `encryptd_vocab.txt`（约 294 KB） | `<工作目录>/models/encryptd_vocab.txt`          | wordpiece 词表             |
| `bert_diff_noise_config.json`     | `<工作目录>/models/bert_diff_noise_config.json` | 模型结构配置               |

推荐的工作目录布局：

```
workdir/
├── otbert_service/        # 本仓库（git clone 到这里）
├── uer/                   # 额外获取
├── fine-tuning/
│   └── run_classifier.py  # 额外获取
└── models/
    ├── finetune_diff.bin  # 额外下载（504 MB）
    ├── encryptd_vocab.txt
    └── bert_diff_noise_config.json
```

```bash
mkdir workdir && cd workdir
git clone <本仓库地址> otbert_service

# 把 uer/、fine-tuning/run_classifier.py、models/* 放到上述位置
# （模型权重请从主项目发布页下载，不要提交到 GitHub：
#   GitHub 单文件上限 100 MB，finetune_diff.bin 为 504 MB）

pip install -r otbert_service/requirements.txt
bash otbert_service/start.sh
```

模型权重的分发方式（任选其一）：

- GitHub Releases：在发布页上传 `finetune_diff.bin`，README 中给出下载链接和 SHA256；
- Hugging Face Hub：`huggingface-cli download <repo_id>`；
- 内网文件服务器 / 网盘。

> 若 `finetune_diff.bin` 缺失，服务启动时会报
> `FileNotFoundError: .../models/finetune_diff.bin`。
