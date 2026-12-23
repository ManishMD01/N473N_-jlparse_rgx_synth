#!/usr/bin/env python
import argparse, yaml, os
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_config.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    model_name = cfg["model"]["name"]
    max_seq = cfg["model"]["max_seq_length"]
    train_path = cfg["data"]["train_path"]
    out_dir = cfg["training"]["output_dir"]

    use_unsloth = True
    try:
        from unsloth import FastLanguageModel
    except Exception:
        use_unsloth = False

    from datasets import load_dataset
    ds = load_dataset("json", data_files=train_path, split="train")

    if use_unsloth:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_name, max_seq_length=max_seq, dtype=None, load_in_4bit=True)
        model = FastLanguageModel.get_peft_model(
            model, r=cfg["lora"]["r"], target_modules="all-linear",
            lora_alpha=cfg["lora"]["lora_alpha"], lora_dropout=cfg["lora"]["lora_dropout"],
            bias=cfg["lora"]["bias"], use_gradient_checkpointing="unsloth", random_state=cfg["training"]["seed"])
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=bnb, device_map="auto")
        lora = LoraConfig(r=cfg["lora"]["r"], lora_alpha=cfg["lora"]["lora_alpha"],
                          target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
                          lora_dropout=cfg["lora"]["lora_dropout"], bias=cfg["lora"]["bias"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lora)

    from trl import SFTTrainer, SFTConfig
    tcfg = SFTConfig(
        output_dir=out_dir,
        num_train_epochs=cfg["training"]["num_train_epochs"],
        per_device_train_batch_size=cfg["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["training"]["gradient_accumulation_steps"],
        learning_rate=cfg["training"]["learning_rate"],
        warmup_ratio=cfg["training"]["warmup_ratio"],
        logging_steps=cfg["training"]["logging_steps"],
        save_steps=cfg["training"]["save_steps"],
        fp16=cfg["training"]["fp16"],
        bf16=cfg["training"]["bf16"],
        optim=cfg["training"]["optim"],
        weight_decay=cfg["training"]["weight_decay"],
        lr_scheduler_type=cfg["training"]["lr_scheduler_type"],
        seed=cfg["training"]["seed"],
        max_seq_length=max_seq,
    )
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=ds, args=tcfg)
    trainer.train()
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print("Saved adapter to", out_dir)

if __name__ == "__main__":
    main()
