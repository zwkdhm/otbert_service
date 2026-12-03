"""OT-BERT 工业协议流量分类推理服务（FastAPI）。"""

import os
import sys
import argparse
import tempfile
import binascii
import asyncio
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from pydantic import BaseModel

# 复用仓库根目录下的 uer/ 和 fine-tuning/
SERVICE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.abspath(os.path.join(SERVICE_DIR, ".."))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "fine-tuning"))

from uer.utils.constants import CLS_TOKEN
from uer.utils import str2tokenizer
from uer.utils.config import load_hyperparam
from uer.opts import finetune_opts
from uer.model_loader import load_model
from run_classifier import Classifier

LABEL_NAMES = {
    0: "CIP PCCC",
    1: "Delta",
    2: "DNP3",
    3: "Hollysys",
    4: "Modbus",
    5: "MQTT",
    6: "OPC UA",
    7: "S7comm",
    8: "S7comm_plus",
    9: "EtherCAT",
}

DEFAULT_HEADER_LEN = 60
DEFAULT_MAX_BIGRAM_TOKENS = 128


def packet_bytes_to_text_a(raw, header_len=DEFAULT_HEADER_LEN,
                           max_tokens=DEFAULT_MAX_BIGRAM_TOKENS):
    """单包字节 -> text_a。

    训练数据的切法：去掉 header_len 字节协议头后做 hex 编码，以步长 2
    取 4 个 hex 字符作为一个 token，相邻 token 重叠 2 个字符，每包最多
    max_tokens 个。
    """
    if header_len and header_len > 0:
        raw = raw[header_len:]
    if not raw:
        return ""
    hex_str = binascii.hexlify(raw).decode()
    tokens = [hex_str[i:i + 4] for i in range(0, max(0, len(hex_str) - 3), 2)]
    return " ".join(tokens[:max_tokens])


def extract_texts_from_pcap(file_path, header_len=DEFAULT_HEADER_LEN,
                            max_packets=200000):
    """读取 PCAP/PCAPNG，返回非空数据包对应的 text_a 列表。"""
    import scapy.all as scapy

    packets = scapy.rdpcap(file_path)
    if len(packets) > max_packets:
        raise ValueError(
            f"PCAP 含 {len(packets)} 个数据包，超过上限 {max_packets}。"
            f"请拆分文件后重试。"
        )

    texts = []
    for packet in packets:
        text_a = packet_bytes_to_text_a(bytes(packet), header_len=header_len)
        if text_a:
            texts.append(text_a)
    return texts


class ModelService:
    def __init__(self):
        self.model = None
        self.args = None
        self.device = None

    def _build_args(self, model_path, vocab_path, config_path, labels_num,
                    encoder, embedding, seq_length, tokenizer_type):
        parser = argparse.ArgumentParser()
        finetune_opts(parser)
        parser.add_argument("--pooling", choices=["mean", "max", "first", "last"],
                            default="first")
        parser.add_argument("--tokenizer", choices=["bert", "char", "space"],
                            default="bert")
        parser.add_argument("--soft_targets", action="store_true")
        parser.add_argument("--soft_alpha", type=float, default=0.5)

        args = parser.parse_args([
            "--train_path", "/dev/null",
            "--dev_path", "/dev/null",
            "--output_model_path", model_path,
            "--vocab_path", vocab_path,
            "--config_path", config_path,
            "--encoder", encoder,
            "--embedding", embedding,
            "--seq_length", str(seq_length),
            "--pooling", "first",
            "--tokenizer", tokenizer_type,
        ])

        args = load_hyperparam(args)
        args.labels_num = labels_num
        args.tokenizer = str2tokenizer[tokenizer_type](args)
        return args

    def load(self, model_path, vocab_path, config_path, labels_num=10,
             encoder="diff_transformer", embedding="word_pos_seg",
             seq_length=128, tokenizer_type="bert"):
        args = self._build_args(model_path, vocab_path, config_path, labels_num,
                                encoder, embedding, seq_length, tokenizer_type)

        model = Classifier(args)
        model = load_model(model, model_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(self.device)
        model.eval()

        self.model = model
        self.args = args

    def predict(self, texts, batch_size=64):
        if self.model is None:
            raise RuntimeError("模型尚未加载")

        args = self.args
        seq_length = args.seq_length
        max_tokens = max(1, seq_length - 1)

        dataset = []
        for text_a in texts:
            tokens = args.tokenizer.tokenize(text_a)[:max_tokens]
            src = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + tokens)
            seg = [1] * len(src)
            if len(src) > seq_length:
                src = src[:seq_length]
                seg = seg[:seq_length]
            while len(src) < seq_length:
                src.append(0)
                seg.append(0)
            dataset.append((src, seg))

        results = []
        for start in range(0, len(dataset), batch_size):
            batch = dataset[start:start + batch_size]
            src_tensor = torch.LongTensor([s[0] for s in batch]).to(self.device)
            seg_tensor = torch.LongTensor([s[1] for s in batch]).to(self.device)

            with torch.no_grad():
                _, logits = self.model(src_tensor, None, seg_tensor)
            probs = nn.Softmax(dim=1)(logits).cpu().tolist()
            preds = torch.argmax(logits, dim=1).cpu().tolist()

            del src_tensor, seg_tensor, logits
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

            for i, (pred, prob) in enumerate(zip(preds, probs)):
                results.append({
                    "index": start + i,
                    "label": pred,
                    "label_name": LABEL_NAMES.get(pred, str(pred)),
                    "confidence": round(prob[pred], 4),
                    "probabilities": [round(p, 4) for p in prob],
                })

        return results


model_service = ModelService()
_executor = ThreadPoolExecutor(max_workers=2)
app = FastAPI(title="OT-BERT Industrial Protocol Classifier", version="1.0")


class TextRequest(BaseModel):
    texts: list[str]


class PredictionItem(BaseModel):
    index: int
    label: int
    label_name: str
    confidence: float
    probabilities: list[float]


class PredictionResponse(BaseModel):
    predictions: list[PredictionItem]
    total: int


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model_service.model is not None}


@app.post("/predict/text", response_model=PredictionResponse)
def predict_text(req: TextRequest):
    """输入为数据集 TSV 中的 text_a 格式（空格分隔的 hex token）。"""
    if not req.texts:
        raise HTTPException(status_code=400, detail="texts 列表为空")
    results = model_service.predict(req.texts)
    return {"predictions": results, "total": len(results)}


@app.post("/predict/pcap", response_model=PredictionResponse)
async def predict_pcap(
    file: UploadFile = File(...),
    header_len: int = Query(
        DEFAULT_HEADER_LEN,
        description="每个数据包去掉的协议头字节数；原始 PCAP 用 60，已去头的文件用 0。",
    ),
):
    """上传 PCAP/PCAPNG，逐包预测。"""
    suffix = os.path.splitext(file.filename or "upload.pcap")[1].lower()
    if suffix not in (".pcap", ".pcapng"):
        raise HTTPException(status_code=400, detail="仅支持 .pcap/.pcapng 文件")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    loop = asyncio.get_event_loop()
    try:
        try:
            texts = await loop.run_in_executor(
                _executor, extract_texts_from_pcap, tmp_path, header_len
            )
        except ValueError as e:
            raise HTTPException(status_code=413, detail=str(e))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    if not texts:
        raise HTTPException(status_code=400, detail="PCAP 中未提取到有效数据包")

    results = await loop.run_in_executor(_executor, model_service.predict, texts)
    return {"predictions": results, "total": len(results)}


@app.on_event("startup")
def startup_load_model():
    model_path = os.environ.get("MODEL_PATH", "models/finetune_diff.bin")
    vocab_path = os.environ.get("VOCAB_PATH", "models/encryptd_vocab.txt")
    config_path = os.environ.get("CONFIG_PATH", "models/bert_diff_noise_config.json")
    labels_num = int(os.environ.get("LABELS_NUM", "10"))
    encoder = os.environ.get("ENCODER", "diff_transformer")
    embedding = os.environ.get("EMBEDDING", "word_pos_seg")
    seq_length = int(os.environ.get("SEQ_LENGTH", "128"))
    tokenizer_type = os.environ.get("TOKENIZER", "bert")

    if not os.path.isabs(model_path):
        model_path = os.path.join(BASE_DIR, model_path)
    if not os.path.isabs(vocab_path):
        vocab_path = os.path.join(BASE_DIR, vocab_path)
    if not os.path.isabs(config_path):
        config_path = os.path.join(BASE_DIR, config_path)

    print(f"Loading OT-BERT model: {model_path}")
    print(f"  encoder={encoder}, labels={labels_num}, seq_length={seq_length}")
    model_service.load(
        model_path=model_path,
        vocab_path=vocab_path,
        config_path=config_path,
        labels_num=labels_num,
        encoder=encoder,
        embedding=embedding,
        seq_length=seq_length,
        tokenizer_type=tokenizer_type,
    )
    print("Model loaded successfully.")
