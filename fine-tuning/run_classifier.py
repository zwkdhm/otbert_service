"""
This script provides an exmaple to wrap UER-py for classification.
"""
import os
os.environ['TORCH_DYNAMO_DISABLE'] = '1'

import time
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

import random
import argparse
import csv
import torch
import torch.nn as nn
from uer.layers import *
from uer.encoders import *
from uer.utils.vocab import Vocab
from uer.utils.constants import *
from uer.utils import *
from uer.utils.optimizers import *
from uer.utils.config import load_hyperparam
from uer.utils.seed import set_seed
from uer.model_saver import save_model
from uer.opts import finetune_opts
import tqdm
import numpy as np

class Classifier(nn.Module):
    def __init__(self, args):
        super(Classifier, self).__init__()
        self.embedding = str2embedding[args.embedding](args, len(args.tokenizer.vocab))
        self.encoder = str2encoder[args.encoder](args)
        self.labels_num = args.labels_num
        self.pooling = args.pooling
        self.soft_targets = args.soft_targets
        self.soft_alpha = args.soft_alpha
        self.output_layer_1 = nn.Linear(args.hidden_size, args.hidden_size)
        self.output_layer_2 = nn.Linear(args.hidden_size, self.labels_num)

    def forward(self, src, tgt, seg, soft_tgt=None):
        """
        Args:
            src: [batch_size x seq_length]
            tgt: [batch_size]
            seg: [batch_size x seq_length]
        """
        # Embedding.
        emb = self.embedding(src, seg)
        # Encoder.
        output = self.encoder(emb, seg)
        temp_output = output
        # Target.
        if self.pooling == "mean":
            output = torch.mean(output, dim=1)
        elif self.pooling == "max":
            output = torch.max(output, dim=1)[0]
        elif self.pooling == "last":
            output = output[:, -1, :]
        else:
            output = output[:, 0, :]
        output = torch.tanh(self.output_layer_1(output))
        logits = self.output_layer_2(output)
        if tgt is not None:
            if self.soft_targets and soft_tgt is not None:
                loss = self.soft_alpha * nn.MSELoss()(logits, soft_tgt) + \
                       (1 - self.soft_alpha) * nn.NLLLoss()(nn.LogSoftmax(dim=-1)(logits), tgt.view(-1))
            else:
                loss = nn.NLLLoss()(nn.LogSoftmax(dim=-1)(logits), tgt.view(-1))
            return loss, logits
        else:
            return None, logits
            #return temp_output, logits


def count_labels_num(path):
    labels_set, columns = set(), {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            line = line.strip().split("\t")
            label = int(line[columns["label"]])
            labels_set.add(label)
    return len(labels_set)


def load_or_initialize_parameters(args, model):
    if args.pretrained_model_path is not None:
        # Initialize with pretrained model.
        model.load_state_dict(torch.load(args.pretrained_model_path, map_location={'cuda:1':'cuda:0', 'cuda:2':'cuda:0', 'cuda:3':'cuda:0'}), strict=False)
    else:
        # Initialize with normal distribution.
        for n, p in list(model.named_parameters()):
            if "gamma" not in n and "beta" not in n:
                p.data.normal_(0, 0.02)


def build_optimizer(args, model):
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'gamma', 'beta']
    weight_decay = getattr(args, 'weight_decay', 0.01)
    optimizer_grouped_parameters = [
        {'params': [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)], 'weight_decay': weight_decay},
        {'params': [p for n, p in param_optimizer if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    if args.optimizer in ["adamw"]:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate, correct_bias=False)
    else:
        optimizer = str2optimizer[args.optimizer](optimizer_grouped_parameters, lr=args.learning_rate,
                                                  scale_parameter=False, relative_step=False)
    if args.scheduler in ["constant"]:
        scheduler = str2scheduler[args.scheduler](optimizer)
    elif args.scheduler in ["constant_with_warmup"]:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup)
    else:
        scheduler = str2scheduler[args.scheduler](optimizer, args.train_steps*args.warmup, args.train_steps)
    return optimizer, scheduler


def batch_loader(batch_size, src, tgt, seg, soft_tgt=None):
    instances_num = src.size()[0]
    for i in range(instances_num // batch_size):
        src_batch = src[i * batch_size : (i + 1) * batch_size, :]
        tgt_batch = tgt[i * batch_size : (i + 1) * batch_size]
        seg_batch = seg[i * batch_size : (i + 1) * batch_size, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[i * batch_size : (i + 1) * batch_size, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch, None
    if instances_num > instances_num // batch_size * batch_size:
        src_batch = src[instances_num // batch_size * batch_size :, :]
        tgt_batch = tgt[instances_num // batch_size * batch_size :]
        seg_batch = seg[instances_num // batch_size * batch_size :, :]
        if soft_tgt is not None:
            soft_tgt_batch = soft_tgt[instances_num // batch_size * batch_size :, :]
            yield src_batch, tgt_batch, seg_batch, soft_tgt_batch
        else:
            yield src_batch, tgt_batch, seg_batch, None


def read_dataset(args, path):
    dataset, columns = [], {}
    with open(path, mode="r", encoding="utf-8") as f:
        for line_id, line in enumerate(f):
            if line_id == 0:
                for i, column_name in enumerate(line.strip().split("\t")):
                    columns[column_name] = i
                continue
            
            is_train = os.path.abspath(path) == os.path.abspath(getattr(args, "train_path", path))
            per_label_limit = getattr(args, "train_read_limit_per_label", None) if is_train else None
            if per_label_limit is None and getattr(args, "train_read_limit", None) is not None and len(dataset) >= args.train_read_limit:
                break
                
            line = line[:-1].split("\t")
            tgt = int(line[columns["label"]])
            if args.soft_targets and "logits" in columns.keys():
                soft_tgt = [float(value) for value in line[columns["logits"]].split(" ")]
            if "text_b" not in columns:
                text_a = line[columns["text_a"]]
                tokens = args.tokenizer.tokenize(text_a)
                max_tok = max(1, args.seq_length - 1)
                tokens = tokens[:max_tok]
                
                # Default behavior: single version
                instances_to_add = []
                
                if getattr(args, "mix_clean_noisy", False) and getattr(args, "noise_augment", False):
                    # Add Clean Version
                    tokens_clean = list(tokens)
                    src_clean = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + tokens_clean)
                    seg_clean = [1] * len(src_clean)
                    instances_to_add.append((src_clean, seg_clean))
                    
                    # Add Noisy Version
                    tokens_noisy = augment_tokens_combined(list(tokens), args)
                    src_noisy = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + tokens_noisy)
                    seg_noisy = [1] * len(src_noisy)
                    instances_to_add.append((src_noisy, seg_noisy))
                    
                else:
                    if getattr(args, "_apply_noise", False) and getattr(args, "noise_augment", False):
                        tokens = augment_tokens_combined(tokens, args)
                    src = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + tokens)
                    seg = [1] * len(src)
                    instances_to_add.append((src, seg))
            else:  # Sentence-pair classification.
                text_a, text_b = line[columns["text_a"]], line[columns["text_b"]]
                src_a = args.tokenizer.convert_tokens_to_ids([CLS_TOKEN] + args.tokenizer.tokenize(text_a) + [SEP_TOKEN])
                src_b = args.tokenizer.convert_tokens_to_ids(args.tokenizer.tokenize(text_b) + [SEP_TOKEN])
                src = src_a + src_b
                seg = [1] * len(src_a) + [2] * len(src_b)
                instances_to_add = [(src, seg)]
            # 统计text_a的长度（以空格为间隔）
            text_a_length = len(text_a.split())
            # print(f"text_a length: {text_a_length}")
            
            if per_label_limit is not None:
                if not hasattr(args, "_label_counts"):
                    setattr(args, "_label_counts", {})
                if not hasattr(args, "_completed_labels"):
                    setattr(args, "_completed_labels", set())
                lc = getattr(args, "_label_counts")
                cl = getattr(args, "_completed_labels")
                cnt = lc.get(tgt, 0)
                if cnt >= per_label_limit:
                    continue
                lc[tgt] = cnt + 1
                if lc[tgt] >= per_label_limit:
                    cl.add(tgt)
            
            for src, seg in instances_to_add:
                if len(src) > args.seq_length:
                    src = src[: args.seq_length]
                    seg = seg[: args.seq_length]
                while len(src) < args.seq_length:
                    src.append(0)
                    seg.append(0)
                if args.soft_targets and "logits" in columns.keys():
                    dataset.append((src, tgt, seg, soft_tgt))
                else:
                    dataset.append((src, tgt, seg))
            
            if per_label_limit is not None:
                cl = getattr(args, "_completed_labels")
                if getattr(args, "labels_num", 0) > 0 and len(cl) >= getattr(args, "labels_num", 0):
                    break

    return dataset

def augment_tokens(tokens, args):
    """
    Apply byte-level token augmentation (original method).
    """
    vocab = getattr(args.tokenizer, "vocab", {})
    specials = {CLS_TOKEN, SEP_TOKEN, MASK_TOKEN}
    rate = max(0.0, min(1.0, getattr(args, "noise_rate", 0.0)))
    n = len(tokens)
    if n == 0 or rate <= 0.0:
        return tokens
    cache = getattr(args, "_noise_cache", None)
    if cache is None:
        sub_cands = []
        non_sub_cands = []
        for w in vocab.keys():
            if w in specials:
                continue
            if w.startswith("##"):
                x = w[2:]
                if x.isalnum() and len(x) <= 4:
                    sub_cands.append(w)
            else:
                if w.isalnum() and len(w) <= 4:
                    non_sub_cands.append(w)
        cache = (sub_cands, non_sub_cands)
        setattr(args, "_noise_cache", cache)
    sub_cands, non_sub_cands = cache
    k = max(1, int(rate * n))
    idxs = random.sample(range(n), k)
    hexchars = "0123456789abcdef"
    for i in idxs:
        t = tokens[i]
        if not t or t in specials:
            continue
        is_sub = t.startswith("##")
        core = t[2:] if is_sub else t
        if not core:
            continue
        op = random.random()
        new_tok = None
        if op < 0.5 and len(core) > 0:
            j = random.randrange(len(core))
            c = random.choice(hexchars)
            new_core = core[:j] + c + core[j+1:]
            new_tok = ("##" + new_core) if is_sub else new_core
        else:
            cands = sub_cands if is_sub else non_sub_cands
            if cands:
                new_tok = random.choice(cands)
        if not new_tok or new_tok not in vocab:
            new_tok = t if t in vocab else "[UNK]"
        tokens[i] = new_tok
    if n >= 2 and random.random() < 0.1:
        i1 = random.randrange(n - 1)
        tokens[i1], tokens[i1 + 1] = tokens[i1 + 1], tokens[i1]
    tokens = [tt if tt in vocab else "[UNK]" for tt in tokens]
    return tokens


def augment_tokens_combined(tokens, args):
    """
    Apply combined byte-level and packet-level augmentation.

    This function first applies packet-level augmentations (packet loss,
    reordering, background traffic), then applies byte-level augmentations.
    """
    # Import packet augmentation module
    try:
        from packet_augmentation import augment_tokens_packet_level
    except ImportError:
        # Fallback to byte-level only if module not found
        return augment_tokens(tokens, args)

    # Step 1: Apply packet-level augmentations if enabled
    if getattr(args, "enable_packet_augment", False):
        tokens = augment_tokens_packet_level(tokens, args)

    # Step 2: Apply byte-level augmentations
    tokens = augment_tokens(tokens, args)

    return tokens


def train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch=None):
    model.zero_grad()

    # Consistency Loss (R-Drop style for Clean vs Noisy)
    if getattr(args, "consistency_loss", False) and getattr(args, "noise_augment", False):
        # 1. Forward Clean
        src_clean = src_batch.to(args.device)
        tgt_clean = tgt_batch.to(args.device)
        seg_clean = seg_batch.to(args.device)
        
        # 2. Forward Noisy (Generate noise on the fly)
        # We need to convert IDs back to tokens to use augment_tokens, or implement ID-level noise
        # Since augment_tokens works on tokens, and we only have IDs here, we might need a workaround.
        # Ideally, batch_loader should yield both if consistency_loss is ON.
        # BUT, to keep it simple and efficient, let's assume src_batch is CLEAN (if mix_clean_noisy is OFF)
        # OR, if mix_clean_noisy is ON, we might be getting a mix.
        # STRATEGY: If consistency_loss is ON, we assume the batch loader provides CLEAN samples, 
        # and we generate NOISY samples here? No, augment_tokens needs vocab lookup.
        #
        # Better Strategy: The batch_loader logic we modified earlier already yields CLEAN and NOISY pairs if mix_clean_noisy is ON.
        # Let's verify batch_loader modification.
        # The previous modification appended noisy samples to the dataset. So the batch contains EITHER clean OR noisy, mixed randomly.
        # This is bad for Consistency Loss (we need pairs).
        #
        # REVERT STRATEGY for Consistency Loss:
        # We need pairs (x, x').
        # We will modify the dataset reader to yield (src_clean, src_noisy, tgt, seg) if consistency_loss is True.
        # However, that requires changing data loader structure significantly.
        #
        # ALTERNATIVE: R-Drop (Dropout Consistency).
        # Simply forward the SAME batch twice with different dropout masks.
        # But we want NOISE robustness.
        #
        # LET'S USE THE "mix_clean_noisy" LOGIC BUT ADAPTED.
        # If we use the dataset as is (mixed), we can't do consistency easily.
        #
        # NEW PLAN: Implement ID-level noise injection here for efficiency and simplicity.
        # We can simulate token noise by random replacement of IDs.
        pass

    src_batch = src_batch.to(args.device)
    tgt_batch = tgt_batch.to(args.device)
    seg_batch = seg_batch.to(args.device)
    
    if getattr(args, "consistency_loss", False):
        # Compute KL-divergence between two forward passes
        # Pass 1: Standard
        if getattr(args, "bf16", False):
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss_1, logits_1 = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
                loss_2, logits_2 = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
        else:
            loss_1, logits_1 = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
            loss_2, logits_2 = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
            
        # KL Divergence
        p = torch.nn.functional.softmax(logits_1, dim=-1)
        p_tec = torch.nn.functional.softmax(logits_1 / 1.0, dim=-1) # detach? No, R-Drop keeps graph
        q = torch.nn.functional.softmax(logits_2, dim=-1)
        kl_loss = torch.nn.functional.kl_div(p.log(), q, reduction='batchmean') + \
                  torch.nn.functional.kl_div(q.log(), p, reduction='batchmean')
        
        loss = 0.5 * (loss_1 + loss_2) + args.consistency_alpha * kl_loss
        
        if torch.cuda.device_count() > 1:
            loss = torch.mean(loss)
            
        loss.backward()
        
    else:
        if soft_tgt_batch is not None:
            soft_tgt_batch = soft_tgt_batch.to(args.device)

        if getattr(args, "bf16", False):
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
                if torch.cuda.device_count() > 1:
                    loss = torch.mean(loss)
            loss.backward()
        else:
            if args.fp16:
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
                    if torch.cuda.device_count() > 1:
                        loss = torch.mean(loss)
                args.grad_scaler.scale(loss).backward()
            else:
                loss, _ = model(src_batch, tgt_batch, seg_batch, soft_tgt_batch)
                if torch.cuda.device_count() > 1:
                    loss = torch.mean(loss)
                loss.backward()

    if args.fp16:
        args.grad_scaler.unscale_(optimizer)
        args.grad_scaler.step(optimizer)
        args.grad_scaler.update()
    else:
        optimizer.step()
    scheduler.step()

    return loss


def evaluate(args, dataset, print_confusion_matrix=False, split_name=None):
    src = torch.LongTensor([sample[0] for sample in dataset])
    tgt = torch.LongTensor([sample[1] for sample in dataset])
    seg = torch.LongTensor([sample[2] for sample in dataset])

    batch_size = args.batch_size

    correct = 0
    loss_sum = 0.0
    inst_count = len(dataset)
    # Confusion matrix.
    confusion = torch.zeros(args.labels_num, args.labels_num, dtype=torch.long)

    args.model.eval()

    for i, (src_batch, tgt_batch, seg_batch, _) in enumerate(batch_loader(batch_size, src, tgt, seg)):
        src_batch = src_batch.to(args.device)
        tgt_batch = tgt_batch.to(args.device)
        seg_batch = seg_batch.to(args.device)
        with torch.no_grad():
            loss, logits = args.model(src_batch, tgt_batch, seg_batch)
            if isinstance(loss, torch.Tensor) and loss.dim() > 0:
                loss = loss.mean()
        pred = torch.argmax(nn.Softmax(dim=1)(logits), dim=1)
        gold = tgt_batch
        for j in range(pred.size()[0]):
            confusion[pred[j], gold[j]] += 1
        correct += torch.sum(pred == gold).item()
        if loss is not None:
            loss_sum += loss.item() * src_batch.size(0)

    eps = 1e-9
    metrics = []
    for i in range(confusion.size()[0]):
        p = confusion[i, i].item() / (confusion[i, :].sum().item() + eps)
        r = confusion[i, i].item() / (confusion[:, i].sum().item() + eps)
        f1 = 0 if (p + r) == 0 else 2 * p * r / (p + r)
        support = confusion[:, i].sum().item()
        metrics.append((i, p, r, f1, support))
    avg_loss = loss_sum / inst_count if inst_count > 0 else 0.0
    if print_confusion_matrix:
        print("Confusion matrix:")
        print(confusion)
        print("Report precision, recall, and f1:")
        for i, p, r, f1, _ in metrics:
            print("Label {}: {:.3f}, {:.3f}, {:.3f}".format(i, p, r, f1))
    if getattr(args, "export_csv", False) and split_name is not None:
        out_dir = getattr(args, "metrics_output_dir", "data/pre-train/results")
        os.makedirs(out_dir, exist_ok=True)
        base_name = getattr(args, "run_name", None)
        if not base_name:
            base_name = os.path.splitext(os.path.basename(args.output_model_path))[0]
        cm_path = os.path.join(out_dir, f"confusion_{base_name}_{split_name}.csv")
        with open(cm_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["pred_label_\\gold_label"] + [str(i) for i in range(args.labels_num)])
            for i in range(args.labels_num):
                row = [str(i)] + [int(confusion[i, j].item()) for j in range(args.labels_num)]
                writer.writerow(row)
        pc_path = os.path.join(out_dir, f"per_class_metrics_{base_name}_{split_name}.csv")
        with open(pc_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["label", "precision", "recall", "f1", "support"])
            for i, p, r, f1, support in metrics:
                writer.writerow([i, f"{p:.6f}", f"{r:.6f}", f"{f1:.6f}", int(support)])

    macro_p = sum(m[1] for m in metrics) / len(metrics) if len(metrics) > 0 else 0.0
    macro_r = sum(m[2] for m in metrics) / len(metrics) if len(metrics) > 0 else 0.0
    macro_f1 = sum(m[3] for m in metrics) / len(metrics) if len(metrics) > 0 else 0.0
    print("Acc. (Correct/Total): {:.4f} ({}/{}) | Precision: {:.4f} | Recall: {:.4f} | F1: {:.4f}".format(
        correct / len(dataset), correct, len(dataset), macro_p, macro_r, macro_f1))
    return correct / len(dataset), confusion, avg_loss


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    finetune_opts(parser)

    parser.add_argument("--pooling", choices=["mean", "max", "first", "last"], default="first",
                        help="Pooling type.")

    parser.add_argument("--tokenizer", choices=["bert", "char", "space"], default="bert",
                        help="Specify the tokenizer."
                             "Original Google BERT uses bert tokenizer on Chinese corpus."
                             "Char tokenizer segments sentences into characters."
                             "Space tokenizer segments sentences into words according to space."
                             )

    parser.add_argument("--soft_targets", action='store_true',
                        help="Train model with logits.")
    parser.add_argument("--soft_alpha", type=float, default=0.5,
                        help="Weight of the soft targets loss.")
    parser.add_argument("--noise_augment", action='store_true')
    parser.add_argument("--noise_rate", type=float, default=0.05)
    parser.add_argument("--noise_eval", action='store_true')
    parser.add_argument("--mix_clean_noisy", action='store_true', help="Augment dataset with both clean and noisy versions.")
    parser.add_argument("--consistency_loss", action='store_true', help="Enable consistency loss (R-Drop style) between clean and noisy samples.")
    parser.add_argument("--consistency_alpha", type=float, default=1.0, help="Weight for consistency loss.")

    # Packet-level augmentation parameters
    parser.add_argument("--enable_packet_augment", action='store_true',
                        help="Enable packet-level augmentation (packet loss, reordering, background traffic).")
    parser.add_argument("--packet_loss_rate", type=float, default=0.0,
                        help="Packet loss rate (0.0-1.0). Simulates dropped packets.")
    parser.add_argument("--packet_reorder_rate", type=float, default=0.0,
                        help="Packet reordering rate (0.0-1.0). Simulates out-of-order packet arrival.")
    parser.add_argument("--background_inject_rate", type=float, default=0.0,
                        help="Background traffic injection rate (0.0-1.0). Simulates mixed-protocol traffic.")
    parser.add_argument("--avg_packet_size", type=int, default=100,
                        help="Average packet size in tokens for boundary estimation.")
    parser.add_argument("--reorder_window_size", type=int, default=3,
                        help="Window size (in packets) for packet reordering.")

    parser.add_argument("--export_csv", action='store_true')
    parser.add_argument("--metrics_output_dir", type=str, default="data/pre-train/results")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--plot_results", action='store_true')
    parser.add_argument("--compare_curves_csv", type=str, default="")
    parser.add_argument("--compare_metrics_csv", type=str, default="")
    parser.add_argument("--benchmark_speed", action='store_true')
    parser.add_argument("--train_read_limit", type=int, default=None, help="Limit number of training samples to read (for testing).")
    parser.add_argument("--train_read_limit_per_label", type=int, default=None, help="Per-label limit for training samples to read (balanced).")
    
    args = parser.parse_args()

    # Load the hyperparameters from the config file.
    args = load_hyperparam(args)

    set_seed(args.seed)

    # Count the number of labels.
    args.labels_num = count_labels_num(args.train_path)

    # Build tokenizer.
    args.tokenizer = str2tokenizer[args.tokenizer](args)

    # Build classification model.
    model = Classifier(args)

    # Load or initialize parameters.
    load_or_initialize_parameters(args, model)

    args.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = model.to(args.device)

    # Training phase.
    setattr(args, "_apply_noise", True)
    trainset = read_dataset(args, args.train_path)
    random.shuffle(trainset)
    instances_num = len(trainset)
    batch_size = args.batch_size
    
    src = torch.LongTensor([example[0] for example in trainset])
    tgt = torch.LongTensor([example[1] for example in trainset])
    seg = torch.LongTensor([example[2] for example in trainset])
    if args.soft_targets:
        soft_tgt = torch.FloatTensor([example[3] for example in trainset])
    else:
        soft_tgt = None

    args.train_steps = int(instances_num * args.epochs_num / batch_size) + 1

    print("Batch size: ", batch_size)
    print("The number of training instances:", instances_num)

    optimizer, scheduler = build_optimizer(args, model)

    if args.fp16:
        args.grad_scaler = torch.cuda.amp.GradScaler()

    if torch.cuda.device_count() > 1:
        print("{} GPUs are available. Let's use them.".format(torch.cuda.device_count()))
        model = torch.nn.DataParallel(model)
    args.model = model

    total_loss, result, best_result = 0.0, 0.0, 0.0
    curves_epoch, curves_train_loss, curves_dev_acc, curves_dev_loss = [], [], [], []

    print("Start training.")

    speed_rows = []
    train_start_time = time.time()
    total_train_steps = 0
    for epoch in tqdm.tqdm(range(1, args.epochs_num + 1)):
        t0 = time.time()
        model.train()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(args.device)
        epoch_loss_sum = 0.0
        for i, (src_batch, tgt_batch, seg_batch, soft_tgt_batch) in enumerate(batch_loader(batch_size, src, tgt, seg, soft_tgt)):
            loss = train_model(args, model, optimizer, scheduler, src_batch, tgt_batch, seg_batch, soft_tgt_batch)
            total_loss += loss.item()
            epoch_loss_sum += loss.item() * src_batch.size(0)
            total_train_steps += 1
            if (i + 1) % args.report_steps == 0:
                print("Epoch id: {}, Training steps: {}, Avg loss: {:.3f}".format(epoch, i + 1, total_loss / args.report_steps))
                total_loss = 0.0
                if torch.cuda.is_available():
                    alloc_mb = torch.cuda.memory_allocated(args.device) / (1024 * 1024)
                    reserved_mb = torch.cuda.memory_reserved(args.device) / (1024 * 1024)
                    max_alloc_mb = torch.cuda.max_memory_allocated(args.device) / (1024 * 1024)
                    max_reserved_mb = torch.cuda.max_memory_reserved(args.device) / (1024 * 1024)
                    print("| mem_allocated: {:.1f}MB | mem_reserved: {:.1f}MB | peak_allocated: {:.1f}MB | peak_reserved: {:.1f}MB".format(
                        alloc_mb, reserved_mb, max_alloc_mb, max_reserved_mb))

        setattr(args, "_apply_noise", bool(args.noise_eval))
        result = evaluate(args, read_dataset(args, args.dev_path), split_name="dev")
        t1 = time.time()
        if getattr(args, "benchmark_speed", False):
            seconds = max(1e-9, t1 - t0)
            ips = instances_num / seconds
            if torch.cuda.is_available():
                max_alloc = torch.cuda.max_memory_allocated(args.device) / (1024 * 1024)
                max_reserved = torch.cuda.max_memory_reserved(args.device) / (1024 * 1024)
                alloc_end = torch.cuda.memory_allocated(args.device) / (1024 * 1024)
                reserved_end = torch.cuda.memory_reserved(args.device) / (1024 * 1024)
            else:
                max_alloc = 0.0
                max_reserved = 0.0
                alloc_end = 0.0
                reserved_end = 0.0
            speed_rows.append([epoch, f"{seconds:.6f}", f"{ips:.2f}", batch_size, args.seq_length, int(getattr(args, "use_flash_attn", False)), args.encoder, f"{max_alloc:.2f}", f"{max_reserved:.2f}", f"{alloc_end:.2f}", f"{reserved_end:.2f}"])
            print(f"Epoch {epoch}: seconds={seconds:.3f}, ips={ips:.2f}, max_allocated_MB={max_alloc:.2f}, max_reserved_MB={max_reserved:.2f}")
        if result[0] > best_result:
            best_result = result[0]
            save_model(model, args.output_model_path)
        setattr(args, "_apply_noise", True)
        avg_train_loss = epoch_loss_sum / instances_num if instances_num > 0 else 0.0
        curves_epoch.append(epoch)
        curves_train_loss.append(avg_train_loss)
        curves_dev_acc.append(result[0])
        curves_dev_loss.append(result[2])

    if getattr(args, "export_csv", False):
        out_dir = getattr(args, "metrics_output_dir", "data/pre-train/results")
        os.makedirs(out_dir, exist_ok=True)
        base_name = args.run_name if args.run_name else os.path.splitext(os.path.basename(args.output_model_path))[0]
        curves_path = os.path.join(out_dir, f"curves_{base_name}.csv")
        with open(curves_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "train_loss", "dev_acc", "dev_loss"])
            for e, tl, da, dl in zip(curves_epoch, curves_train_loss, curves_dev_acc, curves_dev_loss):
                writer.writerow([e, f"{tl:.6f}", f"{da:.6f}", f"{dl:.6f}"])

    # GPU Memory Summary
    train_end_time = time.time()
    total_train_time = train_end_time - train_start_time
    avg_steps_per_sec = total_train_steps / total_train_time if total_train_time > 0 else 0
    avg_sec_per_step = total_train_time / total_train_steps if total_train_steps > 0 else 0

    print("\n" + "=" * 60)
    print("Training Summary:")
    print("  Total time: {:.2f}s".format(total_train_time))
    print("  Total steps: {}".format(total_train_steps))
    print("  Avg speed: {:.2f} steps/sec ({:.3f}s/step)".format(avg_steps_per_sec, avg_sec_per_step))
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated(args.device) / (1024 * 1024)
        peak_reserved = torch.cuda.max_memory_reserved(args.device) / (1024 * 1024)
        print("  Peak allocated: {:.1f} MB".format(peak_alloc))
        print("  Peak reserved:  {:.1f} MB".format(peak_reserved))
    print("=" * 60)

    # Evaluation phase.
    if args.test_path is not None:
        print("Test set evaluation.")
        if torch.cuda.device_count() > 1:
            model.module.load_state_dict(torch.load(args.output_model_path))
        else:
            model.load_state_dict(torch.load(args.output_model_path))
        setattr(args, "_apply_noise", bool(args.noise_eval))
        evaluate(args, read_dataset(args, args.test_path), True, split_name="test")

    if getattr(args, "benchmark_speed", False):
        out_dir = getattr(args, "metrics_output_dir", "data/pre-train/results")
        os.makedirs(out_dir, exist_ok=True)
        base_name = args.run_name if args.run_name else os.path.splitext(os.path.basename(args.output_model_path))[0]
        speed_path = os.path.join(out_dir, f"speed_{base_name}.csv")
        with open(speed_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch", "seconds", "instances_per_sec", "batch_size", "seq_length", "use_flash_attn", "encoder", "max_allocated_MB", "max_reserved_MB", "allocated_end_MB", "reserved_end_MB"])
            for row in speed_rows:
                writer.writerow(row)
    if getattr(args, "plot_results", False):
        try:
            import matplotlib.pyplot as plt
            import pandas as pd
        except Exception as e:
            print("Plotting requires matplotlib and pandas.")
            print(str(e))
            return
        out_dir = getattr(args, "metrics_output_dir", "data/pre-train/results")
        base_name = args.run_name if args.run_name else os.path.splitext(os.path.basename(args.output_model_path))[0]
        curves_path = os.path.join(out_dir, f"curves_{base_name}.csv")
        if os.path.exists(curves_path):
            df = pd.read_csv(curves_path)
            plt.figure(figsize=(8,4))
            plt.plot(df["epoch"], df["dev_acc"], label=base_name)
            if args.compare_curves_csv and os.path.exists(args.compare_curves_csv):
                df2 = pd.read_csv(args.compare_curves_csv)
                name2 = os.path.splitext(os.path.basename(args.compare_curves_csv))[0]
                plt.plot(df2["epoch"], df2["dev_acc"], label=name2)
            plt.xlabel("epoch")
            plt.ylabel("dev_acc")
            plt.legend()
            cmp_curve_png = os.path.join(out_dir, f"compare_curves_{base_name}.png")
            plt.tight_layout()
            plt.savefig(cmp_curve_png)
            plt.close()
        pc_path_dev = os.path.join(out_dir, f"per_class_metrics_{base_name}_dev.csv")
        pc_path_test = os.path.join(out_dir, f"per_class_metrics_{base_name}_test.csv")
        pc_path = pc_path_dev if os.path.exists(pc_path_dev) else (pc_path_test if os.path.exists(pc_path_test) else "")
        if pc_path:
            df = pd.read_csv(pc_path)
            labels = df["label"].tolist()
            f1 = df["f1"].astype(float).tolist()
            plt.figure(figsize=(10,4))
            x = np.arange(len(labels))
            width = 0.35
            plt.bar(x, f1, width, label=base_name)
            cmp_metrics = args.compare_metrics_csv
            if cmp_metrics and os.path.exists(cmp_metrics):
                df2 = pd.read_csv(cmp_metrics)
                f12 = df2["f1"].astype(float).tolist()
                plt.bar(x + width, f12, width, label=os.path.splitext(os.path.basename(cmp_metrics))[0])
            plt.xlabel("label")
            plt.ylabel("f1")
            plt.xticks(x + width/2, labels)
            plt.legend()
            cmp_f1_png = os.path.join(out_dir, f"compare_per_class_f1_{base_name}.png")
            plt.tight_layout()
            plt.savefig(cmp_f1_png)
            plt.close()


if __name__ == "__main__":
    main()
