import pandas as pd
from ollama import generate
from datetime import datetime
import json
import numpy as np

def generate_reports(input_file,
                     n_reports = 5,
                     output_file=None,
                     model_name = "llama3",
                     batch_size=5,
                     rand_input = True,
                     output_format="text"):
    """

    :param input_file: Path to the file with mpdel reports (a single column in a xlsx file)
    :param n_reports:  Number of reports to generate
    :param output_file: Output file. If empty, will create a file based on timestamp and parameters
    :param model_name: ollama model to use
    :param batch_size: How many model reports to put in context
    :param rand_input: Randomly shuffle the model input reports
    :param output_format: Output format. Supported json, xlsx or txt
    :return:
    """
    reports = pd.read_excel(input_file, usecols="A").dropna().to_numpy().flatten()
    if rand_input:
        reports = np.random.permutation(reports)


    instr = ("You are given a series of mammography reports in german. Taking into account "
         "the given reports, generate a synthetic mammography report similar to the ones presented. "
         "Include only the generated report in the answer\n")
    result = []
    for i in range(n_reports):
        content = instr
        for j in range(batch_size):
            content += "\nReport #{}: \n".format(j) + reports[i*batch_size+j]
        response = generate(model=model_name, prompt=content)
        res = response.response
        print(res)
        result.append(res)

    if output_file is None:
        output_file = (datetime.now().strftime("%Y%m%d_%H%M%S") +
                '_gen_real{}_epoch{}_{}'.format(batch_size, n_reports, model_name))
    if output_format == "json":
        with open(output_file + ".json", "w") as f:
            json.dump(result, f)
            f.close()
    elif output_format == "xlsx":
        df = pd.DataFrame(result)
        df.to_excel(output_file + ".xlsx", index=False)
    elif output_format == "text" or output_format == "txt":
        res = ""
        for i, t in enumerate(result):
            res += f"Answer #{i}\n" + t + "\n\n\n"
        with open(output_file + ".txt", "w") as f:
            f.write(res)
            f.close()