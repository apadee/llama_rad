from generate_functions import *

filepath = "/Users/admin/data_ap/Befunde_RIS_Keyword_Mammografie_GC erteilt_08032023 KN.xlsx"
generate_reports(input_file=filepath, n_reports=50, model_name="llama3.1-lora", batch_size=20,
                 rand_input=False, output_format="xlsx", birads_sort=True)