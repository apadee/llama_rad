import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel


def generate_response(model, tokenizer, instruction, max_new_tokens=200):
    messages = [{"role": "user", "content": instruction}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    # Strip the input prompt from the output
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)

question = "Generate a synthetic mammography report."

base = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B", #"TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    torch_dtype=torch.float16,
    device_map="auto",
)

fine_tuned = PeftModel.from_pretrained(base, "./llama-mammography")
tokenizer_eval = AutoTokenizer.from_pretrained("./llama-mammography_tokenizer")
tokenizer_eval.pad_token = tokenizer_eval.eos_token


base_only = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-3B",
    torch_dtype=torch.float16,
    device_map="auto",
)
tokenizer_base = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
tokenizer_base.pad_token = tokenizer_base.eos_token

base_answer = generate_response(base_only, tokenizer_base, question)
ft_answer   = generate_response(fine_tuned, tokenizer_eval, question)

print("BASE MODEL:")
print(base_answer)
print("\nFINE-TUNED:")
print(ft_answer)