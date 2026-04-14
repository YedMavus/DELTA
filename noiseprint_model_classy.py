
import torch
from DnCNN import make_net
import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from noiseprint_Class import NoiseprintModel

# Load the saved checkpoint
checkpoint_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/npp_checkpoint.pth'
npp = NoiseprintModel(checkpoint_path)
image_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training/Progan/fake/00000_horse_fake.png'
# image_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/DSO-1/1_fake/splicing-01.png'
# image_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training/IMD2020/fake/c9876y4_0.jpg'
# image_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training/IMD2020/fake/00050_fake.jpg'
img = npp.extract_noiseprint(image_path)
img.save("/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/npp_train_imgs/progan_horse.png")
# plt.axis('off')
# plt.savefig('/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/Coverage_2_Class.png')