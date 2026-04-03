import kagglehub
import os
import shutil

path = kagglehub.dataset_download("ananthu017/emotion-detection-fer")

shutil.move(path, os.getcwd() + "/data")