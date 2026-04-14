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

class FSDataset_test(Dataset):
    def __init__(self, k=800):
        self.k = k
        self.partial_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing'
        self.full_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/'
        self.data = []
        # taking datasets from partial
        for dataset in ['DSO-1', 'CASIA1']:
            path = os.path.join(self.partial_path, dataset)
            fake_path = os.path.join(path, '1_fake')
            real_path = os.path.join(path, '0_real')
            mask_path = os.path.join(path, 'mask')
            image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg')) or f.endswith(('.png'))]
            image_files = image_files[:self.k]  # Limit to k images
            fake_imgs = [os.path.join(fake_path, img) for img in image_files]
            mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + "_gt.png") for img in image_files]
            for i in range(len(fake_imgs)):
                self.data.append((fake_imgs[i], mask_imgs[i], 1)) # label=1 (fake)
            real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg')) or f.endswith(('.png'))]
            real_image_files = real_image_files[:self.k]  # Limit to k images
            real_imgs = [os.path.join(real_path, img) for img in real_image_files]
            for i in range(len(real_imgs)):
                self.data.append((real_imgs[i], None, 0)) # label=0 (real)
        # taking datasets from full
        for dataset in ['progan_merged']:
            path = os.path.join(self.full_path, dataset)
            fake_path = os.path.join(path, '1_fake')
            real_path = os.path.join(path, '0_real')
            image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg')) or f.endswith(('.png'))]
            image_files = image_files[:self.k]  # Limit to k images
            fake_imgs = [os.path.join(fake_path, img) for img in image_files]
            for i in range(len(fake_imgs)):
                self.data.append((fake_imgs[i], 'FULLY_SYNTHESIZED', 1)) # label=1 (fake)
            real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg')) or f.endswith(('.png'))]
            real_image_files = real_image_files[:self.k]  # Limit to k images
            real_imgs = [os.path.join(real_path, img) for img in real_image_files]
            for i in range(len(real_imgs)):
                self.data.append((real_imgs[i], None, 0)) # label=0 (real)
            
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, mask_path, label = self.data[idx]

        image = Image.open(img_path).convert("RGB")
        image = image.resize((224, 224), resample=Image.BICUBIC) #Default
        # image = image.resize((1024, 1024), resample=Image.BICUBIC) # For adaifl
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

class FSDataset_with_Exemplars(Dataset):
    def __init__(self, k):
        self.k = k
        self.root_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training'
        self.data = []

        for dataset in ['CASIA2', 'IMD2020', 'Fantastic_Reality', 'Tampered_COCO', 'Progan']:
            # if dataset == 'CASIA2':
            #     path = os.path.join(self.root_path, dataset)
            #     fake_path = os.path.join(path, 'fake')
            #     mask_path = os.path.join(path, 'mask')
            #     real_path = os.path.join(path, 'real')
            #     image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
            #     sampled_imgs = random.sample(image_files, self.k)
            #     fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
            #     mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + "_gt.png") for img in sampled_imgs]

            #     for i in range(self.k):
            #         self.data.append((fake_imgs[i], mask_imgs[i], 1)) # label=1 (fake)

            #     real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg'))]
            #     sampled_real_imgs = random.sample(real_image_files, 2 * self.k)
            #     real_imgs = [os.path.join(real_path, s_imgs) for s_imgs in sampled_real_imgs]

            #     for i in range(2 * self.k):
            #         self.data.append((real_imgs[i], None, 0)) # label=0 (real)
            if dataset == 'CASIA2':
                path = os.path.join(self.root_path, dataset)
                fake_path = os.path.join(path, 'fake')
                mask_path = os.path.join(path, 'mask')
                real_path = os.path.join(path, 'real')
                
                # First, find valid image files that have corresponding mask files
                image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
                valid_image_files = []
                
                # Check which images have corresponding mask files
                for img in image_files:
                    mask_file = os.path.join(mask_path, img.rsplit('.', 1)[0] + "_gt.png")
                    if os.path.exists(mask_file):
                        valid_image_files.append(img)
                
                # Only sample from images that have masks
                if len(valid_image_files) >= self.k:
                    sampled_imgs = random.sample(valid_image_files, self.k)
                    fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                    mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + "_gt.png") for img in sampled_imgs]
                    
                    for i in range(self.k):
                        self.data.append((fake_imgs[i], mask_imgs[i], 1))  # label=1 (fake)
                else:
                    print(f"Warning: Only {len(valid_image_files)} valid images with masks found in CASIA2 dataset, needed {self.k}")
                    # Use all available valid images
                    sampled_imgs = valid_image_files
                    fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                    mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + "_gt.png") for img in sampled_imgs]
                    
                    for i in range(len(sampled_imgs)):
                        self.data.append((fake_imgs[i], mask_imgs[i], 1))  # label=1 (fake)
                
                # Handle real images (which don't require masks)
                real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg'))]
                real_sample_size = min(2 * self.k, len(real_image_files))
                sampled_real_imgs = random.sample(real_image_files, real_sample_size)
                real_imgs = [os.path.join(real_path, s_imgs) for s_imgs in sampled_real_imgs]

                for i in range(len(sampled_real_imgs)):
                    self.data.append((real_imgs[i], None, 0))  # label=0 (real)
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

            # elif dataset == 'Tampered_COCO':
            #     path = os.path.join(self.root_path, dataset)
            #     fake_path = os.path.join(path, 'fake_25')
            #     # mask_path = os.path.join(path, 'mask_25')
                
            #     image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
            #     # Ensure we don't try to sample more than available
            #     k_to_use = min(self.k, len(image_files))
            #     sampled_imgs = random.sample(image_files, k_to_use)
            #     fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
            #     # mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + ".png") for img in sampled_imgs]
                
            #     for i in range(k_to_use):
            #         self.data.append((fake_imgs[i], mask_imgs[i], 1)) # label=1 (fake)
            elif dataset == 'Tampered_COCO':
                path = os.path.join(self.root_path, dataset)
                fake_path = os.path.join(path, 'fake_25')
                mask_path = os.path.join(path, 'mask_25')
                
                image_files = [f for f in os.listdir(fake_path) if f.endswith(('.jpg'))]
                # Ensure we don't try to sample more than available
                k_to_use = min(self.k, len(image_files))
                sampled_imgs = random.sample(image_files, k_to_use)
                fake_imgs = [os.path.join(fake_path, s_imgs) for s_imgs in sampled_imgs]
                
                # Either use a special marker for this dataset's masks or check if mask directory exists
                if os.path.exists(mask_path):
                    mask_imgs = [os.path.join(mask_path, img.rsplit('.', 1)[0] + ".png") for img in sampled_imgs]
                    
                    for i in range(k_to_use):
                        self.data.append((fake_imgs[i], mask_imgs[i], 1))  # label=1 (fake)
                else:
                    # Use None for mask_path if there are no masks
                    for i in range(k_to_use):
                        self.data.append((fake_imgs[i], None, 1))  # label=1 (fake)
                
                # Check if there's a real directory for Tampered_COCO
                real_path = os.path.join(path, 'real')
                if os.path.exists(real_path):
                    real_image_files = [f for f in os.listdir(real_path) if f.endswith(('.jpg'))]
                    if real_image_files:
                        num_real_to_sample = min(self.k, len(real_image_files))
                        sampled_real_imgs = random.sample(real_image_files, num_real_to_sample)
                        real_imgs = [os.path.join(real_path, s_imgs) for s_imgs in sampled_real_imgs]

                        for i in range(num_real_to_sample):
                            self.data.append((real_imgs[i], None, 0))  # label=0 (real)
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



def create_train_val_dataloaders_with_exemplars_plot():
    # dataset = FSDataset_with_Exemplars(k=40) # 320 (160+160)
    dataset = FSDataset_test(k=300)

    real_indices = [i for i in range(len(dataset)) if dataset[i][2] == 0]  # Real images
    forged_indices = [i for i in range(len(dataset)) if dataset[i][2] == 1]  # Forged images

    # Select 64 real and 64 fake for training (total = 256)
    train_real = real_indices[:]
    train_forged = forged_indices[:]
    train_indices = train_real + train_forged
    # Select 16 real and 16 forged for validation (total = 32)
    val_real = real_indices[200:]
    val_forged = forged_indices[200:]
    val_indices = val_real + val_forged

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    return train_dataloader, val_dataloader