import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset, load_dataset
from trl import SFTTrainer
from huggingface_hub import login

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct" #"meta-llama/Llama-3.2-3B"  # or use 1B version
DATASET_PATH = "sample.json"
OUTPUT_DIR = "./llama3.1-8B-mammography"
HF_TOKEN = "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"

print("Loading dataset...")
def load_dataset_from_jsonl(file_path):
    f = open(file_path)
    reports = json.load(f)
    f.close()
    data = []
#    with open(file_path, 'r') as f:
#        for line in f:
#           item = json.loads(line)
#           text = f"### Human: {item['prompt']}\n### Assistant: {item['completion']}"
#           data.append({"text": text})
    for item in reports:
        text = f"### Human: {item['instruction']}\n### Assistant: {item['response']}"
        data.append({"text": text})
    return Dataset.from_list(data)

dataset = load_dataset_from_jsonl(DATASET_PATH)

login(HF_TOKEN)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

print("Loading base model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)

model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,                       # Rank of the update matrices (higher = more parameters, better quality)
    lora_alpha=32,              # Scaling factor (typically 2x the rank)
    target_modules=["q_proj", "v_proj"],  # Which attention layers to adapt
    lora_dropout=0.05,          # Dropout for regularization
    bias="none",                # Don't adapt bias terms
    task_type="CAUSAL_LM"
)


model = get_peft_model(model, lora_config)
model.print_trainable_parameters()



#f = open('sample.json')
#reports = json.load(f)
#f.close()

#dataset = Dataset.from_list(reports)

#def format_chat(example):
#    messages = [
#        {"role": "user", "content": example["instruction"]},
#        {"role": "assistant", "content": example["response"]},
#    ]
#    text = tokenizer.apply_chat_template(
#        messages,
#        tokenize=False,
#        add_generation_prompt=False,
#    )
#    return {"text": text}

#dataset = dataset.map(format_chat)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,  # Number of complete passes through the data
    per_device_train_batch_size=4,  # Adjust based on your GPU memory
    gradient_accumulation_steps=4,  # Simulate larger batch size
    learning_rate=2e-4,  # Learning rate for LoRA
    fp16=True,  # Use mixed precision training
    logging_steps=10,
    save_strategy="epoch",
    optim="paged_adamw_8bit",  # Memory-efficient optimizer
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
#    tokenizer=tokenizer,
#    max_seq_length=512,
#    dataset_text_field="text",
)

print("Starting training...")
trainer.train()
print("Saving model...")
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR+"_tokenizer")
print(f"Training complete! Model saved to {OUTPUT_DIR}")

# Load Llama 3.1 8B with 4-bit quantization (QLoRA)
#model, tokenizer = FastLanguageModel.from_pretrained(
#    model_name="unsloth/Meta-Llama-3.1-8B-Instruct",
#    max_seq_length=2048,
#    dtype=None,           # Auto-detect (float16 on T4, bfloat16 on A100)
#    load_in_4bit=True,    # QLoRA — reduces VRAM from ~16GB to ~5GB
#)

#model = FastLanguageModel.get_peft_model(
#    model,
#    r=16,                          # LoRA rank — 16 is the sweet spot
#    target_modules=[
#        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention layers
#        "gate_proj", "up_proj", "down_proj",      # MLP layers
#    ],
#    lora_alpha=32,                 # Alpha = 2x rank is standard
#    lora_dropout=0,                # Unsloth optimizes for dropout=0
#    bias="none",
#    use_gradient_checkpointing="unsloth",  # 30% less VRAM
#    random_state=42,
#)

# Load your dataset (ShareGPT / conversational format)
#dataset = load_dataset("./", data_files="sample.json", split="train")

# Example record structure:
# {
#   "messages": [
#     {"role": "system", "content": "You are a medical coding assistant."},
#     {"role": "user", "content": "Classify this diagnosis: chest pain"},
#     {"role": "assistant", "content": "ICD-10: R07.9 — Chest pain, unspecified"}
#   ]
# }

# The tokenizer.apply_chat_template handles Llama 3 formatting:
# <|begin_of_text|><|start_header_id|>system<|end_header_id|>
# You are a medical coding assistant.<|eot_id|>
# <|start_header_id|>user<|end_header_id|>
# Classify this diagnosis: chest pain<|eot_id|>
# <|start_header_id|>assistant<|end_header_id|>
# ICD-10: R07.9 — Chest pain, unspecified<|eot_id|>

#def format_chat(example):
#    """Apply Llama 3 chat template to a conversation."""
#    text = tokenizer.apply_chat_template(
#        example["messages"],
#        tokenize=False,
#        add_generation_prompt=False,
#    )
#    return {"text": text}

#dataset = dataset.map(format_chat)