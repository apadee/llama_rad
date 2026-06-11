from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model_name = "meta-llama/Llama-3.1-8B-Instruct"  # or your exact HF model
lora_path = "/Users/admin/code/llama_rad/llama3.1-8B-mammography"
output_path = "./merged-llama3.1-mammo"

model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    torch_dtype="auto",
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(base_model_name)

model = PeftModel.from_pretrained(model, lora_path)

model = model.merge_and_unload()

model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)

print("Merge complete")