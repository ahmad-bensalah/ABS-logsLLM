import argparse
import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from customDataset import CustomCollator, CustomDataset
from metrics import compute_metrics, parse_prediction
from model import LogLLM

ROOT_DIR = Path(__file__).parent
DATASETS = ["BGL", "HDFS_v1", "Liberty", "Thunderbird"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a fine-tuned LogLLM model on a test set.")
    p.add_argument("--dataset", default="Liberty", choices=DATASETS)
    p.add_argument("--data-path", help="test.csv to score (default: /mnt/public/gw/SyslogData/<dataset>/test.csv)")
    p.add_argument("--bert-path", default=os.environ.get("BERT_PATH", "/mnt/public/gw/LLM_model/bert-base-uncased"))
    p.add_argument("--llama-path", default=os.environ.get("LLAMA_PATH", "/mnt/public/gw/LLM_model/Meta-Llama-3-8B"))
    p.add_argument("--ft-path", help="fine-tuned weights folder (default: ft_model_<dataset>)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-content-len", type=int, default=100)
    p.add_argument("--max-seq-len", type=int, default=128)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", help="write the metrics as JSON to this file")
    args = p.parse_args(argv)
    args.data_path = args.data_path or f"/mnt/public/gw/SyslogData/{args.dataset}/test.csv"
    args.ft_path = args.ft_path or str(ROOT_DIR / f"ft_model_{args.dataset}")
    return args


def evalModel(model, dataloader, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in tqdm(dataloader):
            outputs_ids = model(batch["inputs"].to(device), batch["seq_positions"])
            for text in model.Llama_tokenizer.batch_decode(outputs_ids):
                label = parse_prediction(text)
                if label is None:
                    print(f"error :{text}")
                preds.append(label)

    metrics = compute_metrics(dataloader.dataset.get_label(), preds)
    print(f"Number of anomalous seqs: {metrics['n_anomalous']}; number of normal seqs: {metrics['n_normal']}")
    print(f"Number of detected anomalous seqs: {metrics['n_pred_anomalous']}; "
          f"number of detected normal seqs: {metrics['n_pred_normal']}")
    print(f"precision: {metrics['precision']}, recall: {metrics['recall']}, "
          f"f1: {metrics['f1']}, acc: {metrics['accuracy']}")
    return metrics


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    print(f"dataset: {args.data_path}\nbatch_size: {args.batch_size}\n"
          f"max_content_len: {args.max_content_len}\nmax_seq_len: {args.max_seq_len}\ndevice: {device}")

    dataset = CustomDataset(args.data_path)
    model = LogLLM(args.bert_path, args.llama_path, ft_path=args.ft_path, is_train_mode=False, device=device,
                   max_content_len=args.max_content_len, max_seq_len=args.max_seq_len)
    collator = CustomCollator(model.Bert_tokenizer, max_seq_len=args.max_seq_len,
                              max_content_len=args.max_content_len)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, collate_fn=collator,
                            num_workers=4, shuffle=False, drop_last=False)

    metrics = evalModel(model, dataloader, device)
    if args.output:
        report = {"dataset": args.dataset, "data_path": args.data_path, **metrics}
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
        print(f"metrics written to {args.output}")


if __name__ == "__main__":
    main()
