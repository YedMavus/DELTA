import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import torch.optim as optim
import random
import numpy as np
import os
import random
from PIL import Image
import copy


seed = 1
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)  # If using multiple GPUs
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def mask_forgery_patches(mask1, patch_size=14):
    mask = mask1.detach().cpu().numpy()
    h, w = mask.shape[0], mask.shape[1] # 224, 224
    # grid_size = h//patch_size # 16
    patches = []
    patch_labels = [] # 1 if any white pixel, 0 otherwise

    for i in range(0, h, patch_size):
        for j in range(0, w, patch_size):
            patch = mask[i:i+patch_size, j:j+patch_size]
            patches.append(patch)
            patch_labels.append(1 if np.any(patch>0) else 0)
    
    return patches, torch.tensor(patch_labels)


    class FSDataset_with_Exemplars(Dataset):
        def __init__(self, k):
            self.k = k
            self.root_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training'
            self.data = []

            for dataset in ['CASIA2', 'IMD2020', 'Fantastic_Reality', 'Tampered_COCO', 'Progan']:
                if dataset == 'CASIA2':
                    path = os.path.join(self.root_path, dataset)
                    fake_path = os.path.join(path, 'fake')
                    mask_path = os.path.join(path, 'mask')
                    real_path = os.path.join(path, 'real')
                    image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
                    sampled_imgs = random.sample(image_files, self.k)
                    fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                    mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + "_gt.png") for img in sampled_imgs]

                    for i in range(self.k):
                        self.data.append((fake_imgs[i], mask_imgs[i], 1)) # label=1 (fake)

                    real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg'))]
                    sampled_real_imgs = random.sample(real_image_files, 2 * self.k)
                    real_imgs = [os.path.join(real_path, s_imgs) for s_imgs in sampled_real_imgs]

                    for i in range(2 * self.k):
                        self.data.append((real_imgs[i], None, 0)) # label=0 (real)

                elif dataset == 'IMD2020':
                    path = os.path.join(self.root_path, dataset)
                    fake_path = os.path.join(path, 'fake')
                    mask_path = os.path.join(path, 'mask')
                    real_path = os.path.join(path, 'real')
                    image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
                    sampled_imgs = random.sample(image_files, self.k)
                    fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                    mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + "_mask.png") for img in sampled_imgs]

                    for i in range(self.k):
                        self.data.append((fake_imgs[i], mask_imgs[i], 1)) # label=1 (fake)

                    real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg'))]
                    sampled_real_imgs = random.sample(real_image_files, self.k)
                    real_imgs = [os.path.join(real_path, s_imgs) for s_imgs in sampled_real_imgs]

                    for i in range(self.k):
                        self.data.append((real_imgs[i], None, 0)) # label=0 (real)

                elif dataset == 'Fantastic_Reality':
                    path = os.path.join(self.root_path, dataset)
                    fake_path = os.path.join(path, 'ColorFakeImages')
                    mask_path = os.path.join(path, 'SegmentationFake')
                    real_path = os.path.join(path, 'ColorRealImages')
                    image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
                    sampled_imgs = random.sample(image_files, self.k)
                    fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                    mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + ".npz") for img in sampled_imgs]

                    for i in range(self.k):
                        self.data.append((fake_imgs[i], mask_imgs[i], 1)) # label=1 (fake)

                    real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg'))]
                    sampled_real_imgs = random.sample(real_image_files, self.k)
                    real_imgs = [os.path.join(real_path, s_imgs) for s_imgs in sampled_real_imgs]

                    for i in range(self.k):
                        self.data.append((real_imgs[i], None, 0)) # label=0 (real)

                elif dataset == 'Tampered_COCO':
                    path = os.path.join(self.root_path, dataset)
                    fake_path = os.path.join(path, 'fake_25')
                    mask_path = os.path.join(path, 'mask_25')
                    
                    image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
                    sampled_imgs = random.sample(image_files, self.k)
                    fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                    mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + ".png") for img in sampled_imgs]

                    for i in range(self.k):
                        self.data.append((fake_imgs[i], mask_imgs[i], 1)) # label=1 (fake)

                elif dataset == 'Progan':
                    path = os.path.join(self.root_path, dataset)
                    fake_path = os.path.join(path, 'fake')
                    real_path = os.path.join(path, 'real')
                    image_files = [f for f in os.listdir(fake_path) if f.endswith(('.png'))]
                    sampled_imgs = random.sample(image_files, self.k)
                    fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                    

                    for i in range(self.k):
                        self.data.append((fake_imgs[i], 'FULLY_SYNTHESIZED', 1)) # label=1 (fake)

                    real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.png'))]
                    sampled_real_imgs = random.sample(real_image_files, self.k)
                    real_imgs = [os.path.join(real_path, s_imgs) for s_imgs in sampled_real_imgs]

                    for i in range(self.k):
                        self.data.append((real_imgs[i], None, 0)) # label=0 (real)

            random.shuffle(self.data) # To shuffle and ensure Progan data is present


        def __len__(self):
            return len(self.data)

        def __getitem__(self, idx):
            img_path, mask_path, label = self.data[idx]

            image = Image.open(img_path).convert("RGB") 
            image = image.resize((224, 224), resample=Image.BICUBIC)
            image = np.asarray(image)
            image = image.astype(np.float32) / 255.0
            image = torch.from_numpy(image)
            image = image.permute((2,0,1))
            normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            image = normalize(image)

            if mask_path == 'FULLY_SYNTHESIZED':
                mask = torch.ones((224,224))
                _, patch_labels = mask_forgery_patches(mask) # [256] patches
                # print(f"[DEBUG] Progan patch labels: {patch_labels.sum()} (Expected: 256)")
            
            else:
                mask = np.zeros((image.shape[0], image.shape[1]))
                if mask_path and mask_path.endswith(".png"):
                    mask_img = np.array(Image.open(mask_path).convert("L"))
                    mask_img[mask_img > 0] = 1
                    mask = mask_img
                elif mask_path and mask_path.endswith(".npz"):
                    matrix = np.load(mask_path)
                    mask = matrix['arr_0'].squeeze()
                    mask[mask > 0] = 1


                mask = Image.fromarray(mask)
                mask = mask.resize((224, 224), resample=Image.BICUBIC)
                mask = np.asarray(mask)
                mask = torch.from_numpy(mask.copy())
                _, patch_labels = mask_forgery_patches(mask) # [256] patches

            return image, patch_labels, torch.tensor(label),img_path



def create_train_val_dataloaders_with_exemplars():
    dataset = FSDataset_with_Exemplars(k=16) # 160 (80+80)

    real_indices = [i for i in range(len(dataset)) if dataset[i][2] == 0]  # Real images
    forged_indices = [i for i in range(len(dataset)) if dataset[i][2] == 1]  # Forged images

    # Select 64 real and 64 fake for training (total = 128)
    train_real = real_indices[:64]
    train_forged = forged_indices[:64]
    train_indices = train_real + train_forged
    # Select 16 real and 16 forged for validation (total = 32)
    val_real = real_indices[64:]
    val_forged = forged_indices[64:]
    val_indices = val_real + val_forged

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    return train_dataloader, val_dataloader