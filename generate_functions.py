import pandas as pd
from ollama import generate
from datetime import datetime
import json
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import re

def read_dataset(ind = 1):
    reports = pd.DataFrame()
    if ind == 1:
        filepath = "/Users/admin/data_ap/Befunde_RIS_Keyword_Mammografie_GC erteilt_08032023 KN.xlsx"
        file = pd.read_excel(filepath, usecols="A").dropna()
        reports['text']= file['Befundtext (Mammografien)']

    if ind == 2:
        filepath = "/Users/admin/data_ap/Bonel set Mammographien Rö, US, MR.xlsx"
        file = pd.read_excel(filepath, sheet_name="Rö Mammographie", usecols="B:C", header=None).dropna()
        reports['text'] = file[[1, 2]].agg("\n".join, axis=1)
        for col in reports.select_dtypes(include='object'):
            reports[col] = (reports[col]
                            .str.replace('_x000D_', ' ', regex=False)
                            .str.replace('\xa0', ' ', regex=False)
                            .str.replace(r'\s+', ' ', regex=True)
                            .str.strip())
    return reports


def find_birads(text):
    return re.findall(r"BI-?RAD?S?\s*(\d?[abcVI]*)/?(\d?[abcVI]*)?", text, re.IGNORECASE)

def max_birads(scores):
    sc_dict = {str(i): 10 * i for i in range(0,7)}
    sc_dict['4a'] = 41
    sc_dict['4b'] = 42
    sc_dict['4c'] = 43
    inv_sc_dict = {v : k for k, v in sc_dict.items() }
    sc_dict['I'] = 10
    sc_dict['II'] = 20
    sc_dict['III'] = 30
    sc_dict['IV'] = 40
    sc_dict['IVa'] = 41
    sc_dict['IVb'] = 42
    sc_dict['IVc'] = 43
    sc_dict['V'] = 50
    sc_dict['VI'] = 60
    scores = np.array(scores).flatten()
    scores = scores[scores.astype(bool)]
    if len(scores) == 0:
        return None
    return inv_sc_dict[max([sc_dict[s] for s in scores])]


def generate_reports(reports,
                     n_reports = 5,
                     output_file=None,
                     model_name = "llama3",
                     batch_size=5,
                     rand_input = True,
                     output_format="text",
                     compare_input = False,
                     birads_sort = False,
                     birads_scores = None):
    """



    :param reports: pd.DataFrame with reports in column "text"
    :param n_reports:  Number of reports to generate
    :param output_file: Output file. If empty, will create a file based on timestamp and parameters
    :param model_name: ollama model to use
    :param batch_size: How many model reports to put in context
    :param rand_input: Randomly shuffle the model input reports
    :param output_format: Output format. Supported json, xlsx or txt
    :param compare_input: Compute tfidf score for each of the reports given in the context
    :param birads_sort: Divide initial reports by BIRADS and include only specific score in the prompt
    :param birads_scores: List of desired scores by default. If list is shorter than n_reports, it will be looped over.
    By default, ["0", "1", "2", "2" ,"2", "3", "4", "4a", "4c", "5", "6"]
    :return:
    """

    if birads_sort:
        reports['score'] = reports['text'].apply(lambda x: find_birads(x))
        reports['maxscore'] = reports['score'].apply(lambda x: max_birads(x))
        reports.sort_values(by='maxscore', ascending=False, inplace=True)
        if birads_scores is None:
            birads_scores = ["0", "1", "2", "2" ,"2", "3", "4", "4a", "4c", "5", "6"]
    else:
        reports_perm = reports
    if rand_input:
        reports = reports.sample(frac=1).reset_index(drop=True)

    instr = ("You are given a series of mammography reports in german. Taking into account "
             "the given reports, generate a synthetic mammography report similar to the ones presented. "
             "The description should be of an X-ray mammography only. Do not include ultrasound or any other modalities  "
             "Include only the generated report in the answer\n")
    result = []
    input_report = None
    if compare_input:
        vectorizer = TfidfVectorizer()
    offset = 0
    for i in range(n_reports):
        if not birads_sort:
            offset = i * batch_size
        if birads_sort:
            in_reports = reports[reports.maxscore == birads_scores[i%len(birads_scores)]]['text'].to_numpy().flatten()
            reports_perm = np.random.permutation(in_reports)

        content = instr
        for j in range(min(batch_size, len(reports_perm))):
            content += "\nReport #{}: \n".format(j) + reports_perm[offset+j]
        response = generate(model=model_name, prompt=content)
        res = response.response
        if compare_input:
            sim_score = np.zeros(batch_size)
            for j in range(min(batch_size, len(reports_perm))):
                tfidf = vectorizer.fit_transform([res, reports_perm[offset+j]])
                sim_score[j]  = (tfidf*tfidf.T)[0,1]
                input_report = reports_perm[offset+np.argmax(sim_score)]

        print(res)
        result.append([res, input_report])

    if output_file is None:
        output_file = (datetime.now().strftime("%Y%m%d_%H%M%S") +
                '_gen_real{}_epoch{}_{}'.format(batch_size, n_reports, model_name))
        if birads_sort:
            output_file += "_biradssort"
    if output_format == "json":
        with open(output_file + ".json", "w") as f:
            json.dump(result, f)
            f.close()

    elif output_format == "xlsx":
        df = pd.DataFrame(result)
        writer = pd.ExcelWriter(output_file + ".xlsx", engine='xlsxwriter')
        df.to_excel(writer, sheet_name='Sheet1', startrow=0, index=False, header=False)

        workbook = writer.book
        worksheet = writer.sheets['Sheet1']
        cell_format = workbook.add_format({'text_wrap': True, 'valign': "top"})

        #worksheet.set_default_row(250)
        worksheet.set_column(0, 1, 100, cell_format)
        writer.close()

    elif output_format == "text" or output_format == "txt":
        res = ""
        for i, t in enumerate(result):
            res += f"Answer #{i}\n" + t + "\n\n\n"
        with open(output_file + ".txt", "w") as f:
            f.write(res)
            f.close()