#!/usr/bin/env python
"""Merge LoRA into base model and export q4_k_m GGUF."""
import argparse, yaml
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_config.yaml")
    ap.add_argument("--gguf", default="models/log2regex-1.5b-q4_k_m.gguf")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    model_name = cfg["model"]["name"]
    adapter = cfg["training"]["output_dir"]

    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(model_name=model_name, max_seq_length=cfg["model"]["max_seq_length"], dtype=None, load_in_4bit=True)
        model.load_adapter(adapter)
        model.save_pretrained_gguf(args.gguf, tokenizer, quantization_method="q4_k_m")
        print("Exported", args.gguf)
        return
    except Exception as e:
        print("Unsloth export failed:", e)

    # fallback: merge then use llama.cpp converter (manual)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="cpu")
    m = PeftModel.from_pretrained(base, adapter)
    merged = m.merge_and_unload()
    out_dir = Path("models/merged")
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir)
    AutoTokenizer.from_pretrained(model_name).save_pretrained(out_dir)
    print("Merged saved to", out_dir, "- convert to GGUF with llama.cpp manually.")

if __name__ == "__main__":
    main()
