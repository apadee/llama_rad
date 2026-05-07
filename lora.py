import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl import SFTTrainer, SFTConfig
import json

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

f = open('sample.json')
reports = json.load(f)
f.close()

dataset = Dataset.from_list(reports)

tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
tokenizer.pad_token = tokenizer.eos_token

def format_chat(example):
    messages = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}

dataset = dataset.map(format_chat)
#print(dataset[0]["text"])

sft_config = SFTConfig(completion_only_loss=True, use_cpu=True)
lora_config = LoraConfig(
    r=8,                           # Rank: controls adapter size
    lora_alpha=16,                 # Scaling factor (2× rank is the standard heuristic)
    target_modules=[               # Which weight matrices to adapt
        "q_proj",
        "v_proj",
        #"k_proj",
        #"o_proj"
    ],
    lora_dropout=0.05,             # Light regularisation on LoRA layers
    bias="none",                   # Do not train bias terms
    task_type=TaskType.CAUSAL_LM,  # Causal language modeling
)

base_model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    torch_dtype=torch.float16,
    device_map="auto",
)
base_model.config.pad_token_id = tokenizer.eos_token_id

model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters()

response_template = "<|assistant|>\n"

# Starter code — add k_proj and o_proj to target_modules
lora_config_v2 = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "v_proj",
        # Add "k_proj" and "o_proj" here
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model_v2 = get_peft_model(
    AutoModelForCausalLM.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        torch_dtype=torch.float16,
        device_map="auto",
    ),
    lora_config_v2,
)
model_v2.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir="./tinyllama-lora-output",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,    # Effective batch size: 2 × 4 = 8
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    fp16=True,                         # Mixed precision — halves activation memory
    logging_steps=10,
    save_steps=100,
    save_total_limit=2,
    remove_unused_columns=False,       # Critical: do not drop the "text" column
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
)

trainer.train()


model.save_pretrained("./tinyllama-lora-adapter")
tokenizer.save_pretrained("./tinyllama-lora-adapter")
print("Adapter saved.")
