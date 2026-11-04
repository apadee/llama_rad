import pandas as pd
import json
import numpy as np
import re

from ollama import generate
from datetime import datetime

filepath = "/Users/admin/data_ap/Befunde_RIS_Keyword_Mammografie_GC erteilt_08032023 KN.xlsx"
reports = pd.read_excel(filepath, usecols="A").dropna()

def find_birads(text):
    return re.findall(r"BI-?RAD?S?\s*(\d?[abc]?)/?(\d?[abc]?)?", text, re.IGNORECASE)
def max_birads(scores):
    sc_dict = {str(i): 10 * i for i in range(0,7)}
    sc_dict['4a'] = 41
    sc_dict['4b'] = 42
    sc_dict['4c'] = 43
    inv_sc_dict = {v : k for k, v in sc_dict.items() }
    scores = np.array(scores).flatten()
    scores = scores[scores.astype(bool)]
    if len(scores) == 0:
        return None
    return inv_sc_dict[max([sc_dict[s] for s in scores])]

reports['score'] = reports['Befundtext (Mammografien)'].apply(lambda x: find_birads(x))
reports['maxscore'] = reports['score'].apply(lambda x: max_birads(x))
reports.sort_values(by='maxscore', ascending=False, inplace=True)
print(reports.head())

model_name = "llama3"
batch_size = 10
scores = ["2", "4", "6", "2", "5", "1", "0", "2", "4a"]

instr = ("You are given a series of mammography reports in german. Taking into account "
         "the given reports, generate a single synthetic mammography report similar to the ones presented. "
         "Include ONLY the generated report in the answer\n")
result = []
for i in range(len(scores)):
    in_reports = reports[reports.maxscore == scores[i]]['Befundtext (Mammografien)'].to_numpy().flatten()
    reports_perm = np.random.permutation(in_reports)
    content = instr
    for j in range(min(batch_size, len(reports_perm))):
        content += "\nReport #{}: \n".format(j) + reports_perm[j]
    response = generate(model=model_name, prompt=content)
    res = response.response
    print(res)
    result.append(res)

outfile_name = (datetime.now().strftime("%Y%m%d_%H%M%S") +
                '_gen_real_select_score{}_epoch{}_{}'.format(batch_size, len(scores), model_name))
with open(outfile_name + ".json", "w") as f:
    json.dump(result, f)
    f.close()

pd = pd.DataFrame(result)
pd.to_excel(outfile_name + ".xlsx", index=False)

#[]\
