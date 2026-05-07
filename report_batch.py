import json
from ollama import chat, generate
from ollama import ChatResponse
from datetime import datetime
import random

model_name = "llama3T0.1"
batch_size = 4
epochs = 3

f = open('sample.json')
reports = json.load(f)
random.shuffle(reports)
f.close()

instr = ("You are given a series of mammography reports and a generic template. Taking into account "
         "the given reports, improve the generic template. "
         "Do not include any information specific to the example reports. Include only the improved report in the answer\n ")
template = ""
result = []
for e in range(epochs):
    for i in range(len(reports)//batch_size):
        content = instr
        for j in range(batch_size):
            content += "\nReport #{}: \n".format(j) + reports[i+j]['output']
        content += "\nTemplate: \n" + template
#for r in reports:
#    prompt = {'role': 'user', 'content': instr + "\nReport: \n" +r['output'] + "\nTemplate: \n" + template,}
#    response: ChatResponse = chat(model='llama3', messages=[prompt], stream=False)
        response = generate(model=model_name, prompt=content)
        print(template)
        template = response.response #response['message']['content']
        result.append(template)
    random.shuffle(reports)

with open(datetime.now().strftime("%Y%m%d_%H%M%S") +
          '_report_batch{}_epoch{}_{}.json'.format(batch_size, epochs, model_name), 'w') as f:
    json.dump(result, f)