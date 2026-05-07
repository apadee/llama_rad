import json
from ollama import generate
from datetime import datetime
import random

model_name = "llama3-lora:latest"
batch_size = 5


instr = ("Generate an example of a mammography report. Include only the report in the answer.\n")
result = []

for i in range(batch_size):
    content = instr
    response = generate(model=model_name, prompt=content)
    res = response.response
    print(res)
    result.append(res)


with open(datetime.now().strftime("%Y%m%d_%H%M%S") +
          '_gen_batch{}_{}.json'.format(batch_size, model_name), 'w') as f:
    json.dump(result, f)