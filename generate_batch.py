import json
from ollama import generate
from datetime import datetime
import random

model_name = "llama3-lora"
batch_size = 2
epochs = 1

f = open('sample.json')
reports = json.load(f)
random.shuffle(reports)
f.close()

instr = ("You are given a series of mammography reports. Taking into account "
         "the given reports, generate a synthetic mammography report similar to the ones presented.\n")
result = []
for e in range(epochs):
    for i in range(len(reports)//batch_size):
        content = instr
        for j in range(batch_size):
            content += "\nReport #{}: \n".format(j) + reports[i+j]['response']
        print("Batch {}".format(e+i/10))
        response = generate(model=model_name, prompt=content)
        res = response.response
        print(res)
        result.append(res)
    random.shuffle(reports)

with open(datetime.now().strftime("%Y%m%d_%H%M%S") +
          '_gen_batch{}_epoch{}_{}.json'.format(batch_size, epochs, model_name), 'w') as f:
    json.dump(result, f)