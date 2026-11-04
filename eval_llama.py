from generate_functions import *
from ollama import generate
import json
import pandas as pd


def extract_json_to_dataframe(llm_response):
    """
    Extracts JSON from an LLM response and converts it into
    a flattened pandas DataFrame.
    """
    try:
        start = llm_response.find("{")
        if start == -1:
            raise ValueError("No JSON object found.")

        depth = 0
        end = None
        in_string = False
        escaped = False

        for i in range(start, len(llm_response)):
            char = llm_response[i]

            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue

            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1

                if depth == 0:
                    end = i + 1
                    break

        if end is None:
            raise ValueError("Incomplete JSON object.")

        json_string = llm_response[start:end]

    #Remove // comments outside JSON strings
        json_string = re.sub(r'("(?:\\.|[^"\\])*")|//[^\r\n]*', lambda m: m.group(1) if m.group(1) else "", json_string)
        data = json.loads(json_string)
        result = {
            "total_score": data.get("total_score"),
            "maximum_score": data.get("maximum_score"),
            "overall_assessment": data.get("overall_assessment"),
            "critical_errors": data.get("critical_errors", []),
            "suggested_improvements": data.get("suggested_improvements", []),
            "requires_human_review": data.get("requires_human_review")
        }

        for criterion, values in data.get("criteria", {}).items():
            result[f"{criterion}_score"] = values.get("score")
            result[f"{criterion}_issues"] = values.get("issues", [])

        df = pd.DataFrame([result])
    except (ValueError, TypeError, json.JSONDecodeError, AttributeError):
        return pd.DataFrame()

    except Exception:
        return pd.DataFrame()

    return df

filepath = "20261015_133827_gen_real20_epoch50_llama3.1-lora_biradssort.txt.xlsx"
reports = pd.DataFrame()
reports = pd.read_excel(filepath, usecols="A", header=None, names=['text']).dropna()

prompt_file = "eval_prompt_ger_short.txt"
with open(prompt_file) as f:
    prompt = f.read()

model_name="llama3.1:8b-instruct-q8_0" #"llama3.1-lora",

output_file = (datetime.now().strftime("%Y%m%d_%H%M%S") +
                '_eval_{}_{}'.format(model_name, prompt_file))

result = []
presult = pd.DataFrame()

eval_num = 10
n_reports = reports.shape[0]
for i, report in reports.iterrows():
    content = prompt + "\n" + report['text']
    response = generate(model=model_name, prompt=content)
    res = response.response
    if int(i) >= eval_num:
        break

    print(res)
    pres = extract_json_to_dataframe(res)
    pres["Report_text"] = report['text']
    pres["Evaluation"] = res
    pres["BIRADS"] = max_birads(find_birads(report['text']))
    result.append(res)
    presult = pd.concat([presult, pres], ignore_index=True)

res = ""
for i, t in enumerate(result):
    res += f"Answer #{i}\n" + t + "\n\n\n"

presult.to_pickle(output_file + ".pkl")
with open(output_file + ".txt", "w") as f:
    f.write(res)
    f.close()

#WICHTIGE ANFORDERUNGEN AN DIE AUSGABE:
#- Geben Sie genau ein gültiges JSON-Objekt zurück.
#- Fügen Sie keine Markdown-Code-Fences ein.
#- Fügen Sie vor oder nach dem JSON-Objekt keinen erklärenden Text ein.
#- Fügen Sie keine Kommentare innerhalb des JSON-Objekts ein.