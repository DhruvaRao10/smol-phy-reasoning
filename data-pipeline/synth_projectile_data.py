import json
from projectile_motion_template import generate_dataset_row

rows = []
for i in range(1000):
    row = generate_dataset_row()
    row.pop("ground_truth")
    rows.append(row)

with open("data-pipeline/projectile_dataset.jsonl", "w") as f:
    for row in rows:
        f.write(json.dumps(row) + "\n")
