import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as transforms
import torch.optim as optim
import random
import numpy as np
import os
from PIL import Image
from main import get_args_parser
from models import build_model
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
import copy
from torchvision.utils import save_image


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
    # breakpoint()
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

def save_dataloader_images(train_dataloader, val_dataloader):
    """
    Saves all images from train_dataloader and val_dataloader in separate folders
    """
    # Create directories to save images
    save_dir = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/train_images"
    train_dir = os.path.join(save_dir, "train")
    val_dir = os.path.join(save_dir, "val")
    train_real_dir = os.path.join(train_dir, "real")
    train_fake_dir = os.path.join(train_dir, "fake")
    val_real_dir = os.path.join(val_dir, "real")
    val_fake_dir = os.path.join(val_dir, "fake")

    # Create directories if they don't exist
    for directory in [train_real_dir, train_fake_dir, val_real_dir, val_fake_dir]:
        os.makedirs(directory, exist_ok=True)

    # Function to denormalize images
    def denormalize(tensor):
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(tensor.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(tensor.device)
        return tensor * std + mean

    # Save training images
    print("Saving training images...")
    for i, batch in enumerate(train_dataloader):
        images, _, labels = batch
        for j, (image, label) in enumerate(zip(images, labels)):
            image = denormalize(image.clone())  # Denormalize the image
            
            # Clamp values to [0, 1] for proper saving
            image = torch.clamp(image, 0, 1)
            
            # Determine save path based on label
            save_path = os.path.join(train_real_dir if label == 0 else train_fake_dir, f"batch_{i}_img_{j}.png")
            save_image(image, save_path)
        
        print(f"Saved batch {i+1}/{len(train_dataloader)}")

    # Save validation images
    print("Saving validation images...")
    for i, batch in enumerate(val_dataloader):
        images, _, labels = batch
        for j, (image, label) in enumerate(zip(images, labels)):
            image = denormalize(image.clone())  # Denormalize the image
            
            # Clamp values to [0, 1] for proper saving
            image = torch.clamp(image, 0, 1)
            
            # Determine save path based on label
            save_path = os.path.join(val_real_dir if label == 0 else val_fake_dir, f"batch_{i}_img_{j}.png")
            save_image(image, save_path)
        
        print(f"Saved batch {i+1}/{len(val_dataloader)}")

    print(f"All images saved to {save_dir}")
    return save_dir


class SupConLoss(nn.Module):
    """Supervised Contrastive Learning: https://arxiv.org/pdf/2004.11362.pdf.
    It also supports the unsupervised contrastive loss in SimCLR"""
    def __init__(self, temperature=0.07, contrast_mode='all',
                 base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature

    def forward(self, features, labels=None, mask=None):
        """Compute loss for model. If both `labels` and `mask` are None,
        it degenerates to SimCLR unsupervised loss:
        https://arxiv.org/pdf/2002.05709.pdf

        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            labels: ground truth of shape [bsz].
            mask: contrastive mask of shape [bsz, bsz], mask_{i,j}=1 if sample j
                has the same class as sample i. Can be asymmetric.
        Returns:
            A loss scalar.
        """
        device = (torch.device('cuda')
                  if features.is_cuda
                  else torch.device('cpu'))

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...],'
                             'at least 3 dimensions are required')
        if len(features.shape) > 3:
            features = features.view(features.shape[0], features.shape[1], -1)

        batch_size = features.shape[0]
        if labels is not None and mask is not None:
            raise ValueError('Cannot define both `labels` and `mask`')
        elif labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError('Num of labels does not match num of features')
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == 'one':
            anchor_feature = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == 'all':
            anchor_feature = contrast_feature
            anchor_count = contrast_count
        else:
            raise ValueError('Unknown mode: {}'.format(self.contrast_mode))

        # compute logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        # modified to handle edge cases when there is no positive pair
        # for an anchor point. 
        # Edge case e.g.:- 
        # features of shape: [4,1,...]
        # labels:            [0,1,1,2]
        # loss before mean:  [nan, ..., ..., nan] 
        mask_pos_pairs = mask.sum(1)
        mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, 1, mask_pos_pairs)
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

        # loss
        loss = - (self.temperature / self.base_temperature) * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()


        return loss


def mixup_criterion(criterion, pred, y_real, y_fake, r):
    '''Here criterion is CELoss but sample wise
    r = tensor of ratios (fake/total) '''
    
    loss_real = criterion(pred, y_real)
    loss_fake = criterion(pred, y_fake)
    mixup_loss = (1-r)*loss_real + r*loss_fake
    
    return mixup_loss.mean()


def soft_ce(preds, targets):
    '''preds and targets are [bs,2]'''
    log_probs = F.log_softmax(preds, dim=1)
    return -(targets * log_probs).sum(dim=1).mean()
    


# Start the training

# train_dataloader, val_dataloader = create_train_val_dataloaders()
train_dataloader, val_dataloader = create_train_val_dataloaders_with_exemplars()
# direct_of_save = save_dataloader_images(train_dataloader, val_dataloader)
# print(f"train images Saved to {direct_of_save}")
# breakpoint()
fatformer_pretrained_path = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/pretrained/fatformer_4class_ckpt.pth"
checkpoint = torch.load(fatformer_pretrained_path, map_location='cpu')

parser = get_args_parser()
args = parser.parse_args()
model = build_model(args)
model = model.cuda()
model.load_state_dict(checkpoint['model'], strict=False) # COMMENTED

# model_temp = copy.deepcopy(model) # zero-shot Fatformer model
# model_temp = model_temp.cuda()
# model_temp.eval()
# for params in model_temp.parameters():
#     params.requires_grad = False
# breakpoint()

# ADDED
# new_checkpoint = {}
# replace_map = {
#     'linear1.weight': 'linear1.linear.weight',
#     'linear1.bias': 'linear1.linear.bias',
#     'linear2.weight': 'linear2.linear.weight',
#     'linear2.bias': 'linear2.linear.bias',
#     # 'norm1.weight': 'norm1.norm.weight',
#     # 'norm1.bias': 'norm1.norm.bias',
#     # 'norm2.weight': 'norm2.norm.weight',
#     # 'norm2.bias': 'norm2.norm.bias',
# }

# for k, v in checkpoint["model"].items():
#     new_key = k
#     for old_prefix, new_prefix in replace_map.items():
#         if k == old_prefix:
#             new_key = k.replace(old_prefix, new_prefix)
#             break
#     new_checkpoint[new_key] = v

# model.load_state_dict(new_checkpoint, strict=False)
# parameters_train = ["linear1.A", "linear1.B", "linear2.A", "linear2.B", "norm1.delta_gamma", "norm1.delta_beta", "norm2.delta_gamma", "norm2.delta_beta"]
# parameters_train = ["linear1.parallel_weight", "linear1.parallel_bias", "linear2.parallel_weight", "linear2.parallel_bias"]
# parameters_train = ["norm1.weight", "norm1.bias", "linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias", "norm2.weight", "norm2.bias"]
# parameters_train = ["linear1.weight", "linear1.bias", "linear2.weight", "linear2.bias"]

#===========================

for name, params in model.named_parameters():
    # if "language_guided_alignment" in name or "text_guided_interactor" in name or "alpha" in name or name in parameters_train or "forgery_aware_adapter" in name:
    # if "language_guided_alignment" in name or "text_guided_interactor" in name or name in parameters_train:
    # if "language_guided_alignment" in name or "text_guided_interactor" in name or "forgery_aware_adapter" in name:
    if "language_guided_alignment" in name or "text_guided_interactor" in name or "forgery_aware_adapter" in name or "alpha" in name:
        params.requires_grad = True
    else:
        params.requires_grad = False

# breakpoint()
num_epochs = 10
criterion = nn.CrossEntropyLoss()
# criterion = nn.CrossEntropyLoss(reduction='none')
patch_criterion = SupConLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)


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
        
        images = batch[0].cuda() # [bs,3,224,224]
        patch_labels_batch = batch[1].cuda() # [bs,256] (each row is the gt of the image patches (0 if real, 1 if forged))
        labels = batch[2].cuda() # [bs] (global image label)
        bs = images.shape[0]
        # breakpoint()
        # print(f"epoch {epoch} batch {idx}")
        
        #=====labels shifted cutmix and patch contrastive with partial labels=2========
        # patch_label_sums = torch.sum(patch_labels_batch, dim=1) # [bs] (sum of all the patch labels for each image)
        # ratios = patch_label_sums / 256.0 # [bs] r = no of fake patches / total patches
        
        # new_labels = labels.clone() # for the imagewise supcon loss, partial fakes will have label=2
        # mult = ratios*labels
        # new_labels[(mult>0) & (mult<1)] = 2

        # ratios_shifted = ratios.clone()
        # mask = (ratios>0) & (ratios<1)
        # ratios_shifted[mask] += 0.5
        # ratios_shifted = torch.clamp(ratios_shifted, max=1.0)
        #============

        # patch_labels_batch = []
        # breakpoint()

        # for i in range(bs):
        #     patches, patch_labels = mask_forgery_patches(masks[i])
        #     patch_labels_batch.append(patch_labels)

        # patch_labels_batch = np.array(patch_labels_batch) # [bs,256] (1 if the patch has forgery, 0 otherwise)

        # Patch shuffling
        # augmented_images = []
        # augmented_patch_labels = []
        # augmented_labels = []

        # for i in range(images.shape[0]):
        #     image = images[i]
        #     patch_labels = patch_labels_batch[i]
        #     label = labels[i]

        #     # is_real = (patch_labels.sum() == 0)
        #     # is_fake = (patch_labels.sum() == 256)
        #     # is_partial = (0 < patch_labels.sum() < 256)

        #     # if is_real and random.random() < 0.1:
        #     #     image, patch_labels = shuffle_patches(image, patch_labels)
        #     # if is_fake and random.random() < 0.2:
        #     #     image, patch_labels = shuffle_patches(image, patch_labels)
        #     # if is_partial and random.random() < 0.5:
        #     #     image, patch_labels = shuffle_patches(image, patch_labels)
        #     # if random.random() < 0.1:
        #     #     image, patch_labels = shuffle_patches(image, patch_labels)
            

        #     augmented_images.append(image)
        #     augmented_patch_labels.append(patch_labels)
        #     augmented_labels.append(label)
            
        #     if 0 < patch_labels.sum() < 256:
        #         shuffled_image, shuffled_patch_labels = shuffle_patches(image, patch_labels)
        #         augmented_images.append(shuffled_image)
        #         augmented_patch_labels.append(shuffled_patch_labels)
        #         augmented_labels.append(label)

        # images = torch.stack(augmented_images)
        # patch_labels_batch = torch.stack(augmented_patch_labels)
        # labels = torch.stack(augmented_labels)
        
        # perm = torch.randperm(bs)
        # images = images[perm]
        # patch_labels_batch = patch_labels_batch[perm]
        # labels = labels[perm]
        #==============================
        # aug_imgs = []
        # aug_patch_labels = []
        # aug_labels = []

        # for i in range(bs):
        #     image = images[i]
        #     patch_labels = patch_labels_batch[i]
        #     label = labels[i]

        #     if 0 < patch_labels.sum() < 255: # if partial, store image as well as flipped label and patch_labels
        #         aug_imgs.append(image)
        #         aug_patch_labels.append(patch_labels)
        #         aug_labels.append(label)

        #         aug_imgs.append(image)
        #         aug_patch_labels.append(1 - patch_labels)
        #         aug_labels.append(1 - label)

        #     else:
        #         aug_imgs.append(image)
        #         aug_patch_labels.append(patch_labels)
        #         aug_labels.append(label)

        
        # images = torch.stack(aug_imgs)
        # patch_labels_batch = torch.stack(aug_patch_labels)
        # labels = torch.stack(aug_labels)
        #====================================



        # preds, _ = model(images, patch_labels_batch) # [bs,2] (now = [bs,256,2] for patchwise)
        preds, img_features = model(images, patch_labels_batch) # [bs,2] (now = [bs,256,2] for patchwise); [bs,257,768]

        img_patch_features = img_features[:,1:,:] # [bs,256,768]
        img_cls_features = img_features[:,0,:] # [bs,768]

        # img_patch_features = img_patch_features.transpose(0, 1) # [bs,256,768]
        # breakpoint()
        img_patch_features = img_patch_features.reshape(bs * 256, 1, 768)   #  [bs*256, 1, 768] for SupCon
        patch_labels_batch = patch_labels_batch.reshape(bs * 256)            #  [bs*256]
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

        

        # loss = criterion(preds, labels)
        # patch_loss = patch_criterion(img_patch_features, )
        # loss_ce = criterion(preds, labels)
        # loss = loss_ce + 0.5 * l_real_reg
        # print(f"loss_ce={loss_ce}, l_real_reg={l_real_reg}")

        # preds = preds.view(-1, 2) # [bs*256, 2]
        # patch_labels_batch = patch_labels_batch.view(-1) # [bs*256]

        real_indices = (patch_labels_batch == 0).nonzero(as_tuple=True)[0]
        fake_indices = (patch_labels_batch == 1).nonzero(as_tuple=True)[0]

        num_fake = len(fake_indices) # how many fake patches are there
        num_real = len(real_indices) # how many real patches are there

        if num_fake > 0 and num_real > 0:
            if num_real > num_fake:
                real_indices = real_indices[torch.randperm(num_real)[:num_fake]]
                # print(num_fake)
            else:
                fake_indices = fake_indices[torch.randperm(num_fake)[:num_real]]

            balanced_indices = torch.cat([real_indices, fake_indices]) # equal number of real and fake patch indices

        elif num_fake == 0:
            balanced_indices = real_indices

        elif num_real == 0:
            balanced_indices = fake_indices
            

        balanced_img_patch_features = img_patch_features[balanced_indices]
        balanced_patch_labels_batch = patch_labels_batch[balanced_indices]
        # breakpoint()

        # # loss = criterion(preds.view(-1, 2), patch_labels_batch.view(-1))
        # # print(balanced_indices.shape)
        # balanced_indices = balanced_indices[torch.randperm(len(balanced_indices))]
        # loss = criterion(preds[balanced_indices], patch_labels_batch[balanced_indices])
        # # print("preds", preds[balanced_indices], "\ngt", patch_labels_batch[balanced_indices])
        # # breakpoint()
        img_cls_features = img_cls_features.reshape(bs,1,768)

        ce_loss = criterion(preds, labels)
        # cutmix
        # y_real = torch.zeros(bs, dtype=torch.long).cuda()
        # y_fake = torch.ones(bs, dtype=torch.long).cuda()
        # mixup_ce_loss = mixup_criterion(criterion, preds, y_real, y_fake, ratios)
        # soft_targets = torch.stack([1 - ratios, ratios], dim=1) # [bs,2]
        # soft_targets = torch.stack([1 - ratios_shifted, ratios_shifted], dim=1) # [bs,2]
        # soft_ce_loss = soft_ce(preds, soft_targets)

        patch_loss = patch_criterion(balanced_img_patch_features, balanced_patch_labels_batch)
        img_con_loss = patch_criterion(img_cls_features, labels)
        # img_con_loss = patch_criterion(img_cls_features, new_labels)

        loss = ce_loss + patch_loss + 5 * img_con_loss
        # loss = 10 * soft_ce_loss + patch_loss + 5 * img_con_loss # cutmix
        # loss = img_con_loss
        # breakpoint()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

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
            

            val_preds, _ = model(val_images, val_patch_labels) # [bs,2] # [bs,256,2] for patchwise
            val_loss = criterion(val_preds, val_labels) # changed to val_preds[0]
            # val_loss = criterion(val_preds, val_labels).mean() # for CELoss reduction='none'
            # breakpoint()
            # val_probs = torch.softmax(val_preds, dim=1)
            # val_probs_np = val_probs.detach().cpu().numpy()
            # entropies = -np.sum(val_probs_np * np.log(val_probs_np + 1e-20), axis=1)  # [bs]
            # # entropies = np.array([-p * np.log(p) for p in val_probs_real])
            # high_entropies = entropies > 1e-2
            # breakpoint()

            val_preds = torch.argmax(val_preds, dim=1)  # Get predicted class (0 or 1) # changed to val_preds[0]
            # val_preds[high_entropies] = 1

            correct += (val_preds == val_labels).sum().item()

            # val_loss = criterion(val_preds.view(-1,2), val_patch_labels.view(-1))
            # val_preds = torch.argmax(val_preds, dim=-1) # [bs,256] (each row corresponds to an image with its patch predictions)
            # image_preds = (val_preds.sum(dim=1) >= 1).long() # [bs] (even if one patch is predicted forged, then image is fake) (e.g. [1,1,0,...])
            # correct += (image_preds == val_labels).sum().item()

            total += val_labels.size(0)
            val_losses += val_loss.item()

    accuracy = 100 * correct / total
    print(f"Val loss = {val_losses}, Validation Accuracy: {accuracy:.4f}%")


save_path = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints_more/fatformer_adapted_wo_mask_test.pth"
torch.save({
    'model': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'loss': avg_loss,
}, save_path)

print(f"Checkpoint saved at {save_path}")






