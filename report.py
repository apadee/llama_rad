import json
from ollama import chat, generate
from ollama import ChatResponse
from datetime import datetime
import random

f = open('sample.json')
reports = json.load(f)
random.shuffle(reports)
f.close()

instr = ("You are given a mammography report and a generic template. Taking into account "
         "the given report, improve the generic template. "
         "Do not include any information specific to the current report. Include only the improved report in the answer\n ")
template = ""
result = []
for r in reports:
    prompt = {'role': 'user', 'content': instr + "\nReport: \n" +r['output'] + "\nTemplate: \n" + template,}
#    response: ChatResponse = chat(model='llama3', messages=[prompt], stream=False)
    response = generate(model='llama3', prompt=prompt['content'])
    print(template)
    template = response.response #response['message']['content']
    result.append(template)

with open(datetime.now().strftime("%Y%m%d_%H%M%S") + 'report.json', 'w') as f:
    json.dump(result, f)