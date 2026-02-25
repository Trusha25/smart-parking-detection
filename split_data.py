import os
import random
import shutil

# Correct paths (your double nested structure)
src_pos = "positive/positive/img"
src_neg = "negative/negative/img"

dst = "dataset"
train_ratio = 0.8

# 🔥 CREATE REQUIRED FOLDERS AUTOMATICALLY
# for folder in [
#     "dataset/train/car",
#     "dataset/train/not_car",
#     "dataset/test/car",
#     "dataset/test/not_car"
# ]:
#     os.makedirs(folder, exist_ok=True)

def split_data(source_folder, class_name):
    files = os.listdir(source_folder)
    random.shuffle(files)

    train_size = int(len(files) * train_ratio)

    for i, file in enumerate(files):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            if i < train_size:
                target_folder = os.path.join(dst, "train", class_name)
            else:
                target_folder = os.path.join(dst, "test", class_name)

            shutil.copy(
                os.path.join(source_folder, file),
                os.path.join(target_folder, file)
            )

# Split data
split_data(src_pos, "car")
split_data(src_neg, "not_car")

print("Dataset successfully split!")