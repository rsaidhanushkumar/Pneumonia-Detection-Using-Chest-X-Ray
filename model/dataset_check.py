import os

base_dir = "../dataset"

for split in ["train", "test"]:
    for category in ["NORMAL", "PNEUMONIA"]:
        path = os.path.join(base_dir, split, category)
        print(f"{split}/{category} -> {len(os.listdir(path))} images")
