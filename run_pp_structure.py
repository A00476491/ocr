import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

from pathlib import Path
from paddleocr import PPStructureV3

pipeline = PPStructureV3(
    use_table_recognition=True,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    use_seal_recognition=False,
    use_formula_recognition=False,
    use_chart_recognition=False,
    use_region_detection=False,
    # lang=None,
    layout_detection_model_dir="./PP-DocLayout_plus-L/",
    text_detection_model_dir="./PP-OCRv5_server_det/",
    text_recognition_model_dir="./PP-OCRv5_server_rec/",
    table_classification_model_dir="./PP-LCNet_x1_0_table_cls/",
    wired_table_cells_detection_model_dir="./RT-DETR-L_wired_table_cell_det/",
    wireless_table_cells_detection_model_dir="./RT-DETR-L_wireless_table_cell_det/",
    wired_table_structure_recognition_model_dir="./SLANeXt_wired/",
    wireless_table_structure_recognition_model_dir="./SLANet_plus/",
    textline_orientation_model_dir="./PP-LCNet_x1_0_textline_ori/",
    doc_orientation_classify_model_dir="./PP-LCNet_x1_0_doc_ori/",)
    # chart_recognition_model_dir="./PP-Chart2Table/")

# For Image
path = './Medical Exam-Zhao Pengyao.pdf'
output = pipeline.predict(
    input=path,
)

# Visualize the results and save the JSON results
for res in output:
    res.print() 
    res.save_to_json(save_path="output") 
    res.save_to_markdown(save_path="output")    