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
from main_old import get_args_parser
from models import build_model
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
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


class FSDataset(Dataset):
    def __init__(self, k):
        self.k = k
        self.root_path = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training'
        self.data = []

        for dataset in ['CASIA2', 'IMD2020', 'Fantastic_Reality', 'Tampered_COCO']:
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
        _, patch_labels = mask_forgery_patches(mask) # [256]

        return image, patch_labels, torch.tensor(label)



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

        return image, patch_labels, torch.tensor(label)





def create_train_val_dataloaders():
    dataset = FSDataset(k=12)
    real_indices = [i for i in range(len(dataset)) if dataset[i][2] == 0]  # Real images
    forged_indices = [i for i in range(len(dataset)) if dataset[i][2] == 1]  # Forged images

    # Select 40 real and 40 fake for training (total = 80)
    train_real = real_indices[:40]
    train_forged = forged_indices[:40]
    train_indices = train_real + train_forged

    # Select 8 real and 8 forged for validation (total = 16)
    val_real = real_indices[40:]
    val_forged = forged_indices[40:]
    val_indices = val_real + val_forged

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_dataloader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    return train_dataloader, val_dataloader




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


def shuffle_patches(image, patch_labels, patch_size=14):
    h = image.shape[1] # 224
    w = image.shape[2] # 224
    num_patches = (h // patch_size) * (w // patch_size) # 256

    img_patches = image.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size) # sliding window patches row-majorwise # shape = [3,16,16,14,14]
    img_patches = img_patches.permute(1, 2, 0, 3, 4).reshape(-1, 3, patch_size, patch_size) # [256,3,14,14] # 256 rgb patches of shapes 14 * 14 each

    perm = torch.randperm(num_patches)
    shuffled_patches = img_patches[perm]
    shuffled_patch_labels = patch_labels[perm]

    # Reconstruct image
    rows = []
    for i in range(16):  # 16 patches per row
        row = torch.cat([shuffled_patches[i * 16 + j] for j in range(16)], dim=2) # each shuffled_patch[3,14,14] (row-wise) is concatenated (shape=[3,14,224])
        rows.append(row)
    shuffled_image = torch.cat(rows, dim=1)  # rows = list of 16 [3,14,224] patches row-wise output shape = [3,224,224]

    return shuffled_image, shuffled_patch_labels



# Start the training

# train_dataloader, val_dataloader = create_train_val_dataloaders()
train_dataloader, val_dataloader = create_train_val_dataloaders_with_exemplars()
fatformer_pretrained_path = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/pretrained/fatformer_4class_ckpt.pth"
checkpoint = torch.load(fatformer_pretrained_path, map_location='cpu')

parser = get_args_parser()
args = parser.parse_args()
model = build_model(args)
model = model.cuda()
model.load_state_dict(checkpoint['model'], strict=False)

# model_temp = copy.deepcopy(model) # zero-shot Fatformer model
# model_temp = model_temp.cuda()
# model_temp.eval()
# for params in model_temp.parameters():
#     params.requires_grad = False
# breakpoint()
# parameters_train = ["norm1.weight", "norm1.bias", "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias", "norm2.weight", "norm2.bias"]

# for name, params in model.named_parameters():
#     if "language_guided_alignment" in name or "text_guided_interactor" in name or "alpha" in name or name in parameters_train:
#         params.requires_grad = True
#     else:
#         params.requires_grad = False


for name, params in model.named_parameters():
    if "language_guided_alignment" in name or "text_guided_interactor" in name or "forgery_aware_adapter" in name:
    # if "language_guided_alignment" in name or "text_guided_interactor" in name or "forgery_aware_adapter" in name or "alpha" in name:
    # if "language_guided_alignment" in name or "text_guided_interactor" in name:
        params.requires_grad = True
    else:
        params.requires_grad = False

# print("Trainable Parameters:\n" + "-"*30)
# for name, param in model.named_parameters():
#     print(f"{name:60} requires_grad={param.requires_grad}")

# breakpoint()
criterion = nn.CrossEntropyLoss()
## Old values commented -------------- ##########
# num_epochs = 10

# optimizer = optim.Adam(model.parameters(), lr=1e-4)
# Old vals till here -------------- ##########

# New values after 70 benchmark
num_epochs = 11
# optimizer = optim.Adam(model.parameters(), lr=1e-4)
### Changing to AdamW optimizer with different learning rates for different parameter groups
adapter_params = []
new_params = []
for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    if "conv" in name or "feature_fusion" in name or "alpha" in name: 
        new_params.append(param)
    else:
        adapter_params.append(param)
# print(f'New Params: {new_params}')
# print(f'Adapter Params: {adapter_params}')
# optimizer = optim.AdamW([
#     {"params": adapter_params, "lr": 5e-4},       # pre-existing adapter
#     {"params": new_params, "lr": 2e-5},           # new modules
# ], weight_decay=0.0001)

optimizer = optim.AdamW([
    {"params": adapter_params, "lr": 5e-4, "weight_decay": 0.0005},
    {"params": new_params, "lr": 2e-5},  # Higher LR but stronger regularization
], weight_decay=0.0001)

# Add a proper scheduler for better convergence
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, 
    max_lr=[5e-4, 2e-5],  # Match the LRs for each param group
    steps_per_epoch=len(train_dataloader),
    epochs=num_epochs,
    pct_start=0.3  # Warm up for 30% of training
)

# warmup_epochs = 3
# def warmup(epoch):
#     return epoch / warmup_epochs if epoch < warmup_epochs else 1

# warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup)
# cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs)
# scheduler = [1,1,1,1,1,1,1,1,0,0]
# scheduler = [1,1,1,1,1,1,1,1,1,1,1,0,0,0,0]

for epoch in range(num_epochs):
    model.train()
    train_loss = 0

    for idx, batch in enumerate(train_dataloader):
        print(f"epoch {epoch} batch {idx}")
        images = batch[0].cuda() # [bs,3,224,224]
        patch_labels_batch = batch[1].cuda() # [bs,256] (each row is the gt of the image patches (0 if real, 1 if forged))
        labels = batch[2].cuda() # [bs] (global image label)
        bs = images.shape[0]
        # patch_labels_batch = []
        # breakpoint()

        # for i in range(bs):
        #     patches, patch_labels = mask_forgery_patches(masks[i])
        #     patch_labels_batch.append(patch_labels)

        # patch_labels_batch = np.array(patch_labels_batch) # [bs,256] (1 if the patch has forgery, 0 otherwise)

        # Patch shuffling
        # augmented_images = []
        # augmented_patch_labels = []

        # for i in range(images.shape[0]):
        #     image = images[i]
        #     patch_labels = patch_labels_batch[i]

        #     is_real = (patch_labels.sum() == 0)
        #     is_fake = (patch_labels.sum() == 256)
        #     is_partial = (0 < patch_labels.sum() < 256)

        #     if is_real and random.random() < 0.1:
        #         image, patch_labels = shuffle_patches(image, patch_labels)
        #     if is_fake and random.random() < 0.2:
        #         image, patch_labels = shuffle_patches(image, patch_labels)
        #     if is_partial and random.random() < 0.5:
        #         image, patch_labels = shuffle_patches(image, patch_labels)

        #     augmented_images.append(image)
        #     augmented_patch_labels.append(patch_labels)

        # images = torch.stack(augmented_images)
        # patch_labels_batch = torch.stack(augmented_patch_labels)
            



        # preds, _ = model(images, patch_labels_batch) # [bs,2] (now = [bs,256,2] for patchwise)
        preds, _ = model(images)
        # preds1, _ = model(images, patch_labels_batch) # [bs,2] (now = [bs,256,2]) # changed preds to preds1

        # logits = preds1[0]
        # aug_logits = preds1[1]
        # preds = logits + scheduler[epoch] * aug_logits




        # with torch.no_grad():
        #     zs_logits_lst, _ = model_temp(images) # sending no mask, because zero-shot Fatformer did not have [bs,2]
        #     zs_logits = zs_logits_lst[0] + zs_logits_lst[1]
        

        # real_probabilities = preds.softmax(dim=1)[:,0]
        # zs_real_probabilities = zs_logits.softmax(dim=1)[:,0]
        # l_real_reg = F.mse_loss(real_probabilities, zs_real_probabilities)

        # breakpoint() 

        loss = criterion(preds, labels)
        # loss_ce = criterion(preds, labels)
        # loss = loss_ce + 0.5 * l_real_reg
        # print(f"loss_ce={loss_ce}, l_real_reg={l_real_reg}")

        # preds = preds.view(-1, 2) # [bs*256, 2]
        # patch_labels_batch = patch_labels_batch.view(-1) # [bs*256]

        # real_indices = (patch_labels_batch == 0).nonzero(as_tuple=True)[0]
        # fake_indices = (patch_labels_batch == 1).nonzero(as_tuple=True)[0]

        # num_fake = len(fake_indices) # how many fake patches are there
        # num_real = len(real_indices) # how many real patches are there

        # if num_fake > 0 and num_real > 0:
        #     if num_real > num_fake:
        #         real_indices = real_indices[torch.randperm(num_real)[:num_fake]]
        #         # print(num_fake)
        #     else:
        #         fake_indices = fake_indices[torch.randperm(num_fake)[:num_real]]

        #     balanced_indices = torch.cat([real_indices, fake_indices]) # equal number of real and fake patch indices

        # elif num_fake == 0:
        #     balanced_indices = real_indices

        # elif num_real == 0:
        #     balanced_indices = fake_indices

        
        # # loss = criterion(preds.view(-1, 2), patch_labels_batch.view(-1))
        # # print(balanced_indices.shape)
        # balanced_indices = balanced_indices[torch.randperm(len(balanced_indices))]
        # loss = criterion(preds[balanced_indices], patch_labels_batch[balanced_indices])
        # # print("preds", preds[balanced_indices], "\ngt", patch_labels_batch[balanced_indices])
        # # breakpoint()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()  # Update the learning rate
        
        train_loss += loss.item()

    # if epoch < warmup_epochs:
    #     warmup_scheduler.step()
    # else:
    #     cosine_scheduler.step()
    
    avg_loss = train_loss / len(train_dataloader)
    print(f"Epoch {epoch}, train_loss = {avg_loss:.4f}")

    
    model.eval()
    correct, total = 0, 0
    val_losses = 0
    with torch.no_grad():
        for idx, batch in enumerate(val_dataloader):
            val_images = batch[0].cuda()
            # val_masks = batch[1].cuda()
            val_patch_labels = batch[1].cuda() # [bs,256]
            val_labels = batch[2].cuda()

            # patch_labels_b = []
            # for i in range(val_images.shape[0]):
            #     _, val_patch_labels = mask_forgery_patches(val_masks[i])
            #     patch_labels_b.append(val_patch_labels)

            # patch_labels_b = np.array(patch_labels_b)
            

            # val_preds, _ = model(val_images, val_patch_labels) # [bs,2] # [bs,256,2] for patchwise
            val_preds, _ = model(val_images)
            val_loss = criterion(val_preds, val_labels) # changed to val_preds[0]
            
            val_preds = torch.argmax(val_preds, dim=1)  # Get predicted class (0 or 1) # changed to val_preds[0]
            correct += (val_preds == val_labels).sum().item()

            # val_loss = criterion(val_preds.view(-1,2), val_patch_labels.view(-1))
            # val_preds = torch.argmax(val_preds, dim=-1) # [bs,256] (each row corresponds to an image with its patch predictions)
            # image_preds = (val_preds.sum(dim=1) >= 1).long() # [bs] (even if one patch is predicted forged, then image is fake) (e.g. [1,1,0,...])
            # correct += (image_preds == val_labels).sum().item()

            total += val_labels.size(0)
            val_losses += val_loss.item()

    accuracy = 100 * correct / total
    print(f"Val loss = {val_losses}, Validation Accuracy: {accuracy:.4f}%")


save_path = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/some_ablation_checkpoints/fatformer_ft_recheck.pth"
torch.save({
    'model': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': avg_loss,
}, save_path)

print(f"Checkpoint saved at {save_path}")
# SummaryWriter

# from validate import validate
# from data import create_dataloader
# from earlystop import EarlyStopping
# from models.trainer import Trainer
# from options.train_options import TrainOptions
# from datasets_shwetabh import *



# """Currently assumes jpg_prob, blur_prob 0 or 1"""
# def get_val_opt():
#     val_opt = TrainOptions().parse(print_options=False)
#     val_opt.isTrain = False
#     val_opt.no_resize = False
#     val_opt.no_crop = False
#     val_opt.serial_batches = True
#     val_opt.data_label = 'val'
#     val_opt.jpg_method = ['pil']
#     if len(val_opt.blur_sig) == 2:
#         b_sig = val_opt.blur_sig
#         val_opt.blur_sig = [(b_sig[0] + b_sig[1]) / 2]
#     if len(val_opt.jpg_qual) != 1:
#         j_qual = val_opt.jpg_qual
#         val_opt.jpg_qual = [int((j_qual[0] + j_qual[-1]) / 2)]

#     return val_opt



# if __name__ == '__main__':
#     opt = TrainOptions().parse()
#     val_opt = get_val_opt()
 
#     model = Trainer(opt)
#     dataloader = RealFakeDataset(opt)
#     data_loader = dataloader(opt)
#     val_loader = dataloader(val_opt)

#     train_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "train"))
#     val_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "val"))
        
#     early_stopping = EarlyStopping(patience=opt.earlystop_epoch, delta=-0.001, verbose=True)
#     start_time = time.time()
#     print ("Length of data loader: %d" %(len(data_loader)))
#     for epoch in range(opt.niter):
        
#         for i, data in enumerate(data_loader):
#             model.total_steps += 1

#             model.set_input(data)
#             model.optimize_parameters()

#             if model.total_steps % opt.loss_freq == 0:
#                 print("Train loss: {} at step: {}".format(model.loss, model.total_steps))
#                 train_writer.add_scalar('loss', model.loss, model.total_steps)
#                 print("Iter time: ", ((time.time()-start_time)/model.total_steps)  )

#             if model.total_steps in [10,30,50,100,1000,5000,10000] and False: # save models at these iters 
#                 model.save_networks('model_iters_%s.pth' % model.total_steps)

#         if epoch % opt.save_epoch_freq == 0:
#             print('saving the model at the end of epoch %d' % (epoch))
#             model.save_networks( 'model_epoch_best.pth' )
#             model.save_networks( 'model_epoch_%s.pth' % epoch )

#         # Validation
#         model.eval()
#         ap, r_acc, f_acc, acc = validate(model.model, val_loader)
#         val_writer.add_scalar('accuracy', acc, model.total_steps)
#         val_writer.add_scalar('ap', ap, model.total_steps)
#         print("(Val @ epoch {}) acc: {}; ap: {}".format(epoch, acc, ap))

#         early_stopping(acc, model)
#         if early_stopping.early_stop:
#             cont_train = model.adjust_learning_rate()
#             if cont_train:
#                 print("Learning rate dropped by 10, continue training...")
#                 early_stopping = EarlyStopping(patience=opt.earlystop_epoch, delta=-0.002, verbose=True)
#             else:
#                 print("Early stopping.")
#                 break
#         model.train()
