#!/usr/bin/env python3
"""OT-BERT 推理服务测试脚本。

    tsv 模式：读取 label/text_a TSV，调用 /predict/text 比对。
    pcap 模式：扫描按协议命名的 PCAP 子目录，上传到 /predict/pcap。

示例：
    python otbert_service/evaluate.py --mode tsv \
        --dataset otbert_service/test_samples/test_samples.tsv
    python otbert_service/evaluate.py --mode pcap \
        --pcap-dir datasets/industrial_data/packet/splitcap --header-len 60
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict

import requests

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

DIR_LABELS = {
    "cip pccc": 0,
    "delta": 1,
    "dnp3": 2,
    "hollysys": 3,
    "modbus": 4,
    "mqtt": 5,
    "opcua": 6,
    "opc ua": 6,
    "s7comm": 7,
    "s7comm_plus": 8,
    "s7commplus": 8,
    "ecat": 9,
    "ethercat": 9,
}

PCAP_EXTENSIONS = (".pcap", ".pcapng")


def load_tsv(path):
    labels, texts = [], []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if "label" not in reader.fieldnames or "text_a" not in reader.fieldnames:
            raise ValueError(f"{path} 缺少 label/text_a 列，实际列：{reader.fieldnames}")
        for row in reader:
            labels.append(int(row["label"]))
            texts.append(row["text_a"])
    return labels, texts


def _label_from_dir(dirname):
    return DIR_LABELS.get(dirname.strip().lower())


def discover_pcaps(pcap_dir):
    items = []
    for entry in sorted(os.listdir(pcap_dir)):
        sub = os.path.join(pcap_dir, entry)
        if not os.path.isdir(sub):
            continue
        label = _label_from_dir(entry)
        if label is None:
            continue
        for fname in sorted(os.listdir(sub)):
            if fname.lower().endswith(PCAP_EXTENSIONS):
                items.append((os.path.join(sub, fname), label))
    return items


def predict_text(url, texts, batch_size=256, timeout=600):
    endpoint = f"{url.rstrip('/')}/predict/text"
    preds = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        resp = requests.post(endpoint, json={"texts": batch}, timeout=timeout)
        resp.raise_for_status()
        for item in resp.json()["predictions"]:
            preds.append(item["label"])
    return preds


def predict_pcap(url, pcap_path, header_len=60, timeout=600):
    endpoint = f"{url.rstrip('/')}/predict/pcap"
    with open(pcap_path, "rb") as f:
        resp = requests.post(
            endpoint,
            files={"file": (os.path.basename(pcap_path), f, "application/octet-stream")},
            params={"header_len": header_len},
            timeout=timeout,
        )
    resp.raise_for_status()
    return [item["label"] for item in resp.json()["predictions"]]


def compute_metrics(true, pred):
    n = len(true)
    correct = sum(int(p == t) for p, t in zip(pred, true))
    acc = correct / n if n else 0.0

    tp, fp, fn = Counter(), Counter(), Counter()
    for p, t in zip(pred, true):
        if p == t:
            tp[t] += 1
        else:
            fp[p] += 1
            fn[t] += 1

    per_class = {}
    for c in sorted(LABEL_NAMES):
        prec = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rec = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[LABEL_NAMES[c]] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": tp[c] + fn[c],
        }
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(per_class)

    confusion = defaultdict(int)
    for t, p in zip(true, pred):
        confusion[f"{t}->{p}"] += 1

    return {
        "n": n,
        "correct": correct,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion": dict(sorted(confusion.items())),
    }


def print_report(result):
    print(f"\n样本数     : {result['n']}")
    print(f"准确率     : {result['accuracy']:.4f} "
          f"({result['correct']}/{result['n']})")
    print(f"Macro-F1   : {result['macro_f1']:.4f}")
    print("\n各类别：")
    for name, v in result["per_class"].items():
        print(f"  {name:<12s}  P={v['precision']:.4f}  R={v['recall']:.4f}  "
              f"F1={v['f1']:.4f}  n={v['support']}")


def run_tsv(args):
    if not os.path.exists(args.dataset):
        raise FileNotFoundError(args.dataset)
    print(f"读取 TSV: {args.dataset}")
    labels, texts = load_tsv(args.dataset)
    print(f"共 {len(labels)} 条样本，调用 {args.url}/predict/text ...")
    preds = predict_text(args.url, texts, batch_size=args.batch_size)
    return compute_metrics(labels, preds)


def run_pcap(args):
    if not os.path.isdir(args.pcap_dir):
        raise NotADirectoryError(args.pcap_dir)
    items = discover_pcaps(args.pcap_dir)
    if not items:
        raise RuntimeError(
            f"{args.pcap_dir} 下未找到可识别的协议子目录/PCAP 文件。"
            f"支持目录：{sorted(set(DIR_LABELS))}"
        )

    print(f"共 {len(items)} 个 PCAP 文件，调用 {args.url}/predict/pcap "
          f"(header_len={args.header_len}) ...")
    all_true, all_pred = [], []
    for path, label in items:
        try:
            preds = predict_pcap(args.url, path, header_len=args.header_len)
        except requests.HTTPError as e:
            print(f"  [跳过] {path}: {e}")
            continue
        if not preds:
            print(f"  [跳过] {path}: 无预测结果")
            continue
        all_true.extend([label] * len(preds))
        all_pred.extend(preds)
        majority = Counter(preds).most_common(1)[0][0]
        print(f"  {os.path.relpath(path, args.pcap_dir):<55s} "
              f"packets={len(preds):>5d}  majority={LABEL_NAMES[majority]}")

    if not all_true:
        raise RuntimeError("没有得到任何预测结果")
    return compute_metrics(all_true, all_pred)


def main():
    parser = argparse.ArgumentParser(description="OT-BERT 推理服务测试")
    parser.add_argument("--mode", choices=["tsv", "pcap"], default="tsv")
    parser.add_argument("--dataset", default="otbert_service/test_samples/test_samples.tsv")
    parser.add_argument("--pcap-dir", default="datasets/industrial_data/packet/splitcap")
    parser.add_argument("--header-len", type=int, default=60,
                        help="已去头的 PCAP 用 0")
    parser.add_argument("--url", default="http://127.0.0.1:8002")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    result = run_tsv(args) if args.mode == "tsv" else run_pcap(args)
    print_report(result)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n结果已保存: {args.output}")


if __name__ == "__main__":
    sys.exit(main())
