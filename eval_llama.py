from generate_functions import *
from ollama import generate

filepath = "20261015_133827_gen_real20_epoch50_llama3.1-lora_biradssort.txt.xlsx"
reports = pd.DataFrame()
reports = pd.read_excel(filepath, usecols="A", header=None, names=['text']).dropna()


with open("eval_prompt_ger.txt") as f:
    prompt = f.read()

model_name="llama3.1:8b-instruct-q8_0" #"llama3.1-lora",

output_file = (datetime.now().strftime("%Y%m%d_%H%M%S") +
                '_eval_{}'.format(model_name))

result = []

eval_num = 10
n_reports = reports.shape[0]
for i, report in reports.iterrows():
    content = prompt + "\n" + report['text']
    response = generate(model=model_name, prompt=content)
    res = response.response
    if int(i) >= eval_num:
        break

    print(res)
    result.append(res)

res = ""
for i, t in enumerate(result):
    res += f"Answer #{i}\n" + t + "\n\n\n"
with open(output_file + ".txt", "w") as f:
    f.write(res)
    f.close()