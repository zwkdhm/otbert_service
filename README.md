# OT-BERT 推理服务测试包

工业控制协议流量分类（10 类）的 FastAPI 推理服务，用于交付测试。
模型、词表、配置和推理代码都在本仓库内，只需额外下载检查点权重即可运行。

- 模型结构：Diff-Transformer，10 分类，`seq_length=128`
- 词表：`models/encryptd_vocab.txt`（wordpiece）
- 配置：`models/bert_diff_noise_config.json`

## 目录结构

```
otbert_service/
├── app.py                        # FastAPI 服务
├── start.sh                      # 启动脚本（默认端口 8002）
├── evaluate.py                   # 测试客户端（TSV / PCAP）
├── requirements.txt
├── uer/                          # UER 框架（模型定义）
├── fine-tuning/
│   └── run_classifier.py         # Classifier 类
├── models/
│   ├── encryptd_vocab.txt
│   ├── bert_diff_noise_config.json
│   └── finetune_diff.bin         # 需自行下载，不随仓库提供
├── test_samples/
│   └── test_samples.tsv          # 20 条标注样本（10 类各 2 条）
└── results/                      # 测试结果输出目录
```

## 快速开始

```bash
# 1. 下载 finetune_diff.bin 放到 models/（见文末）

# 2. 安装依赖
pip install -r requirements.txt

# 3. 启动服务（默认 0.0.0.0:8002）
bash start.sh

# 4. 另开终端，用 20 条样本自检
python evaluate.py --mode tsv --dataset test_samples/test_samples.tsv

# 5. 完整测试集
python evaluate.py --mode tsv \
    --dataset /path/to/datasets/industrial_remove_header/test_dataset.tsv \
    --output results/test_tsv.json
```

预期结果（20 条样本，服务器实测）：

```
准确率     : 0.7500 (15/20)
Macro-F1   : 0.7200
```

若结果不一致，先检查 `models/finetune_diff.bin` 是否放置正确。

## 环境变量（start.sh）

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `MODEL_PATH` | `models/finetune_diff.bin` | 检查点 |
| `VOCAB_PATH` | `models/encryptd_vocab.txt` | 词表 |
| `CONFIG_PATH` | `models/bert_diff_noise_config.json` | 模型结构配置 |
| `LABELS_NUM` | `10` | 类别数 |
| `ENCODER` | `diff_transformer` | 编码器 |
| `SEQ_LENGTH` | `128` | 序列长度 |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU 编号；无 GPU 时自动回落到 CPU |
| `PORT` | `8002` | 监听端口 |
| `PYTHON` | `python3` | Python 解释器 |

## HTTP 接口

服务启动后可访问 `http://<host>:8002/docs` 查看交互式文档。

### `GET /health`

```json
{"status": "ok", "model_loaded": true}
```

### `POST /predict/text`

请求体为 `text_a` 列表（空格分隔的 hex token，与数据集 TSV 的 `text_a` 列一致）：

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

| 输入类型 | `header_len` |
|----------|--------------|
| 原始抓包（以太网 + IP + TCP/UDP） | `60`（默认） |
| 已去头的 splitcap 文件 | `0` |

```bash
curl -X POST "http://127.0.0.1:8002/predict/pcap?header_len=60" \
     -F "file=@/path/to/capture.pcap"
```

## 预处理说明

训练数据的 `text_a` 生成方式：

1. 每个数据包去掉固定 60 字节协议头；
2. 剩余字节做 hex 编码；
3. 以步长 2 取 4 个 hex 字符作为一个 token（相邻 token 重叠 2 个字符），最多 128 个；
4. wordpiece 分词后取前 `seq_length-1` 个 token，前置 `[CLS]`，补 `0`。

`/predict/pcap` 已内置第 1–3 步；`/predict/text` 假定输入已经是 `text_a`，只做第 4 步。
已去头的 pcap 不要重复去头，否则准确率会掉到随机水平。

## 标签映射

| label | 协议 |
|-------|------|
| 0 | CIP PCCC |
| 1 | Delta |
| 2 | DNP3 |
| 3 | Hollysys |
| 4 | Modbus |
| 5 | MQTT |
| 6 | OPC UA |
| 7 | S7comm |
| 8 | S7comm_plus |
| 9 | EtherCAT |

## PCAP 目录测试

`evaluate.py --mode pcap` 会扫描按协议命名的子目录，以目录名作为真实标签（大小写不敏感）：

```
datasets/industrial_data/packet/splitcap/
├── CIP PCCC/*.pcap
├── Delta/*.pcap
├── dnp3/*.pcap
└── ...
```

```bash
# 原始 pcap
python evaluate.py --mode pcap \
    --pcap-dir datasets/industrial_data/packet/splitcap --header-len 60

# 已去头 pcap
python evaluate.py --mode pcap \
    --pcap-dir datasets/industrial_remove_header/packet/splitcap --header-len 0
```

## 额外下载：模型权重

本仓库不包含 `models/finetune_diff.bin`（约 504 MB，超过 GitHub 单文件 100 MB 限制），
需要从发布页下载后放到 `models/` 目录：

```
models/finetune_diff.bin
```

分发方式任选其一：

- GitHub Releases：在发布页上传 `finetune_diff.bin`，并在此处补充下载链接和 SHA256；
- Hugging Face Hub：`huggingface-cli download <repo_id> --local-dir models`
- 内网文件服务器 / 网盘。

若权重缺失，服务启动时会报 `FileNotFoundError: .../models/finetune_diff.bin`。

## 第三方代码

`uer/` 与 `fine-tuning/run_classifier.py` 来自 UER-py / ET-BERT 项目，
其中部分文件带 Apache-2.0 声明；本仓库按原样保留，使用时请遵守其许可证。
