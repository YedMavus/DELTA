import torch
import random
import numpy as np
import argparse
import torch.distributed as dist
from utils.misc import get_rank, init_distributed_mode
from utils.dataset import Dataset_Creator
import utils.misc as utils
from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler
from models import build_model
from sklearn.metrics import average_precision_score, accuracy_score
import cv2
import matplotlib.pyplot as plt
from models.clip import clip
import torch.nn.functional as F
import torchvision.transforms.functional as F1
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from train_dataloader import create_train_val_dataloaders_with_exemplars
from itertools import compress
# from DnCNN import make_net # Added to import model for noiseprint++
import copy
from noiseprint_Class import NoiseprintModel
from PIL import Image

def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
        
    parser.add_argument('--seed', type=int, default=100)
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')

    # dataset parameters
    # parser.add_argument('--dataset_path', type=str, default='/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/dataset')
    # parser.add_argument('--real_path', type=str, default = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/gaugan/0_real', help='Path to the real images folder')
    # parser.add_argument('--fake_path', type=str, default = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing_base/Test_data/CNN/gaugan/1_fake', help='Path to the fake images folder')
    parser.add_argument('--real_path', type=str, default = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Magic_Brush/0_real', help='Path to the real images folder')
    parser.add_argument('--fake_path', type=str, default = '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/Magic_Brush/1_fake', help='Path to the fake images folder')
    parser.add_argument('--img_resolution', type=int, default=256)
    parser.add_argument('--crop_resolution', type=int, default=224)
    # parser.add_argument('--test_selected_subsets', nargs='+', required=True)
    parser.add_argument('--batchsize', type=int, default=32)
 
    # model
    parser.add_argument('--backbone', type=str, default='CLIP:ViT-L/14')
    parser.add_argument('--num_classes', type=int, default=2)
    parser.add_argument('--num_vit_adapter', type=int, default=3)

    # text encoder
    parser.add_argument('--num_context_embedding', type=int, default=8)
    parser.add_argument('--init_context_embedding', type=str, default="")

    # frequency
    parser.add_argument('--hidden_dim', type=int, default=768)
    parser.add_argument('--clip_vision_width', type=int, default=1024)
    parser.add_argument('--frequency_encoder_layer', type=int, default=2)
    parser.add_argument('--decoder_layer', type=int, default=4)
    parser.add_argument('--num_heads', type=int, default=12)

    # output
    parser.add_argument('--eval', action='store_true')
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/pretrained/fatformer_4class_ckpt.pth") # original Fatformer weights
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints_more/fatformer_adapted_w_noiseprint_diff_MCA_lr_scheduler2_more.pth")
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints/fatformer_original_finetuned_with_exemplars.pth")
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints_more/fatformer_adapted_w_noiseprint_diff_MCA_lr_scheduler2_wo_alpha.pth") worked on jul 7
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints_more/fatformer_adapted_w_noiseprint_diff_MCA_lr_scheduler2_w_alpha_withnorm_only_fused_11epo_retry.pth")
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/DeFake/DeFake/fatformer_adapted_w_noiseprint_diff_MCA_lr_scheduler2_w_alpha_withnorm_only_fused_11epo.pth") # BEst model
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints_more/fatformer_ablation_allLoss_no_npp.pth") #ablation without featfusion 
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints_more/fatformer_adapted_w_noiseprint_ablation_ce_loss_img_loss.pth")
    # parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/adapted_model_checkpoints_more/DeFake_Train_with_64_samples_DeFAKE.pth")
    parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/DeFake/DELTA/ckpts/DeFake_Train_with_64_samples_DeFAKE_rerun_April.pth")
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--print_freq', default=50, type=int)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--rank', default=0, type=int,
                        help='number of distributed processes')
    parser.add_argument("--local_rank", type=int, help='local rank for DistributedDataParallel')

    return parser
######### Noiseprint functions #########
np_checkpoint= '/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/npp_checkpoint.pth'
noisepp = NoiseprintModel(np_checkpoint) # Initialize the noiseprint model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def process_noiseprint_features(noiseprint_model, image_paths):
        """Process images through noiseprint model to generate patch features"""
        batch_size = len(image_paths)
        
        # Create empty tensor to hold all noiseprint patches
        np_patches = torch.zeros((batch_size, 256, 14, 14), device=device)
        # if len(image_paths)==0:
        #     np_img = noiseprint_model.extract_noiseprint(image_paths[0])
        #     np_img = np_img.resize((224, 224), resample=Image.BICUBIC)

        #     np_img = np.asarray(np_img) / 255.0 # integer, range 0-1
        #     # breakpoint()
        #     np_img = np_img.astype(np.float32)
        #     np_tensor = torch.from_numpy(np_img).float().to(device).unsqueeze(0)  # [1, H, W]
        #     # breakpoint()
        #     np_patch = patchify(np_tensor, patch_size=14)  #rescaled to 0 and 1
        #     return np_patch

        for i, path in enumerate(image_paths):
            # print(path)
            # Extract noiseprint from image
            np_img = noiseprint_model.extract_noiseprint(path)
            #####################
            # add the image resizing and bicubic stuff here
            # breakpoint()
            np_img = np_img.resize((224, 224), resample=Image.BICUBIC)

            np_img = np.asarray(np_img) / 255.0 # integer, range 0-1
            # breakpoint()
            np_img = np_img.astype(np.float32)
            np_tensor = torch.from_numpy(np_img).float().to(device).unsqueeze(0)  # [1, H, W]
            # breakpoint()
            np_patches[i] = patchify(np_tensor, patch_size=14)  #rescaled to 0 and 1
            # patches = []
            # for y in range(0, 224, 14):
            #     for x in range(0, 224, 14):
            #         patch = np_tensor[:, y:y+14, x:x+14]
            #         patches.append(patch)
            
            # # Stack patches and assign to np_patches
            # np_patches[i] = torch.stack(patches, dim=0)
        
        # Process through the conv network
        
        return np_patches 


def patchify(image, patch_size=14):
    
    patch_list = []
    C, H, W = image.shape
    patches = []
    for i in range(0, H, patch_size):
        for j in range(0, W, patch_size):
            patch = image[:,i:i+patch_size, j:j+patch_size]
            patches.append(patch.squeeze(0).detach().cpu()) 
    
    patch_list.append(patches)
    
    
    return torch.tensor(np.array(patch_list))

# @torch.no_grad()
# def gather_together(data):
#     world_size = dist.get_world_size()
#     if world_size < 2:
#         return data
#     dist.barrier()
#     gather_data = [None for _ in range(world_size)]
#     dist.all_gather_object(gather_data, data)
#     return gather_data
@torch.no_grad()
def gather_together(data):
    if not dist.is_initialized():
        return [data]

    world_size = dist.get_world_size()
    if world_size < 2:
        return data
    dist.barrier()
    gather_data = [None for _ in range(world_size)]
    dist.all_gather_object(gather_data, data)
    return gather_data
#MODIFIED(comment out)
#-----------------------------------

# @torch.no_grad()
# def evaluate(model, data_loaders, device, args=None, test=False):
#     model.eval()
#     if test:
#         images = data_loaders.to(device)
#         outputs = model(images)
#         print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
#         return

#     test_dataset = []
#     test_AP = []
#     test_ACC = []
#     test_real_ACC = []
#     test_fake_ACC = []

#     for data_name, data_loader in data_loaders.items():
#         metric_logger = utils.MetricLogger(delimiter="  ")
#         header = 'Test:'
#         print_freq = args.print_freq

#         y_true, y_pred = [], []
#         for samples in metric_logger.log_every(data_loader, print_freq, header):
#             images, labels = [sample.to(device) for sample in samples]
#             outputs = model(images)
#             # print(outputs)
#             y_pred.extend(outputs.softmax(dim=1)[:, 1].flatten().tolist())
#             y_true.extend(labels.flatten().tolist())
#         merge_y_true = []
#         for data in gather_together(y_true):
#             merge_y_true.extend(data)
        
#         merge_y_pred = []
#         for data in gather_together(y_pred):
#             merge_y_pred.extend(data)
        
#         y_true, y_pred = np.array(merge_y_true), np.array(merge_y_pred)
#         # print(y_pred)
#         # print(y_true)

#         r_acc = accuracy_score(y_true[y_true==0], y_pred[y_true==0] > 0.5)
#         f_acc = accuracy_score(y_true[y_true==1], y_pred[y_true==1] > 0.5)
#         acc = accuracy_score(y_true, y_pred > 0.5)
#         ap = average_precision_score(y_true, y_pred)
        
#         test_dataset.append(data_name)
#         test_AP.append(ap)
#         test_ACC.append(acc)
#         test_real_ACC.append(r_acc)
#         test_fake_ACC.append(f_acc)


#     output_strs = []
#     for idx, [name, ap, acc, racc, facc] in enumerate(zip(test_dataset + ["mean"], test_AP + [np.mean(test_AP)], test_ACC + [np.mean(test_ACC)], test_real_ACC + [np.mean(test_real_ACC)], test_fake_ACC + [np.mean(test_fake_ACC)])):
#         output_str = "({} {:10}) acc: {:.2f}; ap: {:.2f}; racc: {:.2f}; facc: {:.2f};".format(idx, name, acc*100, ap*100, racc*100, facc*100)
#         output_strs.append(output_str)
#         print(output_str)
    
#     return "; ".join(output_strs), np.mean(test_AP), np.mean(test_ACC)

#-------------------------------------------------
from matplotlib.colors import Normalize

# ADDED
@torch.no_grad()
# def show_patch_heatmaps(images, patch_preds, preds, img_paths, labels, threshold=0.5, overlay=True):
def show_patch_heatmaps(images, patch_preds, img_paths, labels, threshold=0.5, overlay=True):
    B = patch_preds.shape[0]
    for i in range(B):
        attn_fake = patch_preds[i]
        # img_pred = preds[i]
        img_path = img_paths[i]
        label = labels[i]
        plt.figure(figsize=(4, 4))
        
        img = images[i].permute(1,2,0) * 0.5 + 0.5
        attn_fake = F.interpolate(attn_fake.view(1, 1, 16, 16), (224, 224), mode='bilinear').view(224, 224, 1)
        # attn_fake = attn_fake.reshape(16, 16)
        vmin = torch.quantile(attn_fake, 0.01).item()
        vmax = torch.quantile(attn_fake, 0.99).item()
        norm = Normalize(vmin=vmin, vmax=vmax)

        plt.imshow(img.detach().cpu().numpy())
        plt.imshow(attn_fake.detach().cpu().numpy(), cmap='jet', alpha=0.5, norm=norm)
        # plt.imshow(attn_fake.detach().cpu().numpy())
        i_path = img_path.split("/")[-1]
        

        plt.colorbar(label='Fake patch probability')
        plt.title(f"Fake Patch Heatmap (Image {i})")
        plt.axis('off')
        plt.savefig(f"/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/attention_maps_FatNoise/BigGAN_Defake/image_{i}_gt_{label}_{i_path}")
        plt.close()
        breakpoint()


# MODIFIED(ADDED)

import os
import shutil

@torch.no_grad()
def evaluate(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return

    test_dataset = []
    test_AP = []
    test_ACC = []
    test_real_ACC = []
    test_fake_ACC = []

    for data_name, data_loader in data_loaders.items():
        metric_logger = utils.MetricLogger(delimiter="  ")
        header = 'Test:'
        print_freq = args.print_freq

        y_true, y_pred = [], []
        impath = []
        # low_real_acc_images = []  # True label is 0, predicted <= 0.5
        # low_fake_acc_images = []  # True label is 1, predicted <= 0.5
        imf_norms = []
        all_labels = []

        # Extract image paths from the dataset
        dataset = data_loader.dataset
        image_paths = [sample[0] for sample in getattr(dataset, 'samples', [])]

        for idx, samples in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
            # images, labels = [sample.to(device) for sample in samples]
            images, labels, img_paths = samples
            images = images.to(device)
            labels = labels.to(device)
            noisepp_patches = process_noiseprint_features(noisepp,img_paths) # Extract noiseprint features for the batch
            outputs, _ = model(images,noisepp_patches) # [bs,2] (patchwise = [bs,256,2])

            # outputs, _, patch_logits = model(images) # [bs,2] (patchwise = [bs,256,2])
            
            # outputs, imf_nrom = model(images) # [bs,2] (patchwise = [bs,256,2])
            # imf_norm = imf_nrom[:,0,:]
            # imf_norms.append(imf_norm)
            # all_labels.append(labels)

            # outputs = model(images)
            # breakpoint()
            # predictions = outputs.softmax(dim=1)[:, 1].flatten().tolist()
            # if isinstance(outputs, list):
            #     outputs = outputs[0] + outputs[1]

            predictions = outputs.softmax(dim=1)[:, 1].flatten().tolist() # [bs] (the probability of the fake class for each image) (since gt for fake = 1, real = 0)
            # if 1 in labels:
            #     breakpoint()
            # patch_preds = patch_logits.softmax(dim=-1)[:, :, 1] # [bs,256]
            # predictions = patch_preds.max(dim=1)[0].tolist() # [bs] (take the maximum fake probability patch from each image as its image probability)
            
            # show_patch_heatmaps(images, patch_preds)


            y_pred.extend(predictions)
            y_true.extend(labels.flatten().tolist())

            # Identify misclassified images
            start_idx = idx * data_loader.batch_size
            end_idx = start_idx + len(labels)
            batch_image_paths = image_paths[start_idx:end_idx]

            for path, label, pred in zip(batch_image_paths, labels.cpu().numpy(), predictions):
                if label == 0 and pred >= 0.5:  
                    low_real_acc_images.append(path)
                elif label == 1 and pred >= 0.5:
                    low_fake_acc_images.append(path)

        merge_y_true = []
        for data in gather_together(y_true):
            merge_y_true.extend(data)
        
        merge_y_pred = []
        for data in gather_together(y_pred):
            merge_y_pred.extend(data)
        
        y_true, y_pred = np.array(merge_y_true), np.array(merge_y_pred)
        # breakpoint()
        r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > 0.5)
        f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > 0.5)
        acc = accuracy_score(y_true, y_pred > 0.5)
        ap = average_precision_score(y_true, y_pred)
        
        test_dataset.append(data_name)
        test_AP.append(ap)
        test_ACC.append(acc)
        test_real_ACC.append(r_acc)
        test_fake_ACC.append(f_acc)
        
        
        # all_imfs = torch.cat(imf_norms, dim=0)
        # all_labels = torch.cat(all_labels, dim=0)
        # breakpoint()
        # plot_tsne(all_imfs, all_labels)
        # Save misclassified real images to output_real_dir
        # for image_path in low_real_acc_images:
        #     dest_path = os.path.join(output_real_dir, os.path.basename(image_path))
        #     shutil.copy(image_path, dest_path)

        # # Save misclassified fake images to output_fake_dir
        # for image_path in low_fake_acc_images:
        #     dest_path = os.path.join(output_fake_dir, os.path.basename(image_path))
        #     shutil.copy(image_path, dest_path)

    output_strs = []
    for idx, [name, ap, acc, racc, facc] in enumerate(zip(test_dataset + ["mean"], test_AP + [np.mean(test_AP)], test_ACC + [np.mean(test_ACC)], test_real_ACC + [np.mean(test_real_ACC)], test_fake_ACC + [np.mean(test_fake_ACC)])):
        output_str = "({} {:10}) acc: {:.2f}; ap: {:.2f}; racc: {:.2f}; facc: {:.2f};".format(idx, name, acc * 100, ap * 100, racc * 100, facc * 100)
        output_strs.append(output_str)
        print(output_str)

    return "; ".join(output_strs), np.mean(test_AP), np.mean(test_ACC)


def weight(x, a=0, b=1):
    z = - (x - a) / b
    w = 1 / (1 + torch.exp(-z))
    return w


@torch.no_grad()
def evaluate_for_npp_tsne(model, data_loaders, device, args=None, test=False):
    img_path = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_training/IMD2020/fake/c9876y4_0.jpg"
    # img_path = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/deepfake_datasets_testing/DSO-1/1_fake/splicing-01.png"
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return

    test_dataset = []
    test_AP = []
    test_ACC = []
    test_real_ACC = []
    test_fake_ACC = []

    # Output directories for misclassified images
    # output_real_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/0_real"
    # output_fake_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/1_fake"
    
    # os.makedirs(output_real_dir, exist_ok=True)
    # os.makedirs(output_fake_dir, exist_ok=True)
    # breakpoint()
    for data_name, data_loader in data_loaders.items():
        metric_logger = utils.MetricLogger(delimiter="  ")
        header = 'Test:'
        print_freq = args.print_freq

        y_true, y_pred = [], []
        # low_real_acc_images = []  # True label is 0, predicted <= 0.5
        # low_fake_acc_images = []  # True label is 1, predicted <= 0.5
        imf_norms = []
        all_labels = []

        # Extract image paths from the dataset
        dataset = data_loader.dataset
        image_paths = [sample[0] for sample in getattr(dataset, 'samples', [])]

        for idx, samples in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
            # images, labels = [sample.to(device) for sample in samples]
            images, labels, img_paths = samples
            
            for i in range(len(img_paths)):
                if img_paths[i] == img_path:
                    image = images[i].unsqueeze(0).to(device)


        noisepp_patch = process_noiseprint_features(noisepp, (img_path,))
        _, _, img_patch_features = model(image, noisepp_patch) # [1,256,768]
        # breakpoint()






            # if img_path in img_paths:
            # breakpoint()
            # for img, label, path in zip(images, labels, img_paths):
            #     if path == img_path:

            #         img = img.to(device)
            #         label = label.to(device)
            #         noisepp_patch = process_noiseprint_features(noisepp,path) # Extract noiseprint features for the batch
            #         outputs, fused_feat = model(img,noisepp_patch) # [bs,2] (patchwise = [bs,256,2]), [bs, 256, 768]
            #         breakpoint()
            #         plot_tsne(fused_feat[0], labels)



@torch.no_grad()
def visualize_fused_attention(input_imgs, fused_attn_maps, H=224, W=224):
    """
    input_imgs:    Tensor [B, 3, H, W], uint8 or float in [0,1] or [0,255]
    fused_attn_maps: Tensor [B, Q, K] == [B, 256, 256]
    H, W:          original image height & width
    """
    B, Q, K = fused_attn_maps.shape
    S = int(K**0.5)   # 16 for 256 patches

    # 1) Aggregate over queries → per‐key importance
    attn_per_key = fused_attn_maps.mean(dim=1)  # [B, K]

    # 2) Reshape to 2D patch grid
    attn_grid = attn_per_key.view(B, S, S)     # [B, 16, 16]

    # 3) Upsample to full image size
    attn_upsampled = F.interpolate(
        attn_grid.unsqueeze(1),                # [B,1,16,16]
        size=(H, W),                            # e.g. (224,224)
        mode='bilinear',
        align_corners=False
    ).squeeze(1)                               # [B, H, W]

    # 4) Normalize each map to [0,1]
    attn_min = attn_upsampled.view(B, -1).min(dim=1)[0].view(B,1,1)
    attn_max = attn_upsampled.view(B, -1).max(dim=1)[0].view(B,1,1)
    attn_norm = (attn_upsampled - attn_min) / (attn_max - attn_min + 1e-6)

    # 5) Plot the first image + overlay
    img = input_imgs[0].permute(1,2,0).cpu().numpy()
    # if img.dtype != np.uint8:
    #     img = (img * 255).astype('uint8')

    heat = attn_norm[0].cpu().numpy()

    fig, (ax1, ax2) = plt.subplots(1,2, figsize=(10,5))
    ax1.imshow(img)
    ax1.set_title("Original")

    ax2.imshow(img, alpha=0.6)
    im = ax2.imshow(heat, cmap='jet', alpha=0.4, interpolation='bilinear')
    fig.colorbar(im, ax=ax2)

    plt.tight_layout()
    plt.savefig(f"/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/attention_maps_FatNoise/DSO-1/fused_attention_map.png")
    plt.close()




@torch.no_grad()
def evaluate_our_attns(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return

    test_dataset = []
    test_AP = []
    test_ACC = []
    test_real_ACC = []
    test_fake_ACC = []

    # Output directories for misclassified images
    # output_real_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/0_real"
    # output_fake_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/1_fake"
    
    # os.makedirs(output_real_dir, exist_ok=True)
    # os.makedirs(output_fake_dir, exist_ok=True)

    for data_name, data_loader in data_loaders.items():
        metric_logger = utils.MetricLogger(delimiter="  ")
        header = 'Test:'
        print_freq = args.print_freq

        y_true, y_pred = [], []
        # low_real_acc_images = []  # True label is 0, predicted <= 0.5
        # low_fake_acc_images = []  # True label is 1, predicted <= 0.5
        imf_norms = []
        all_labels = []

        # Extract image paths from the dataset
        dataset = data_loader.dataset
        image_paths = [sample[0] for sample in getattr(dataset, 'samples', [])]
        # breakpoint()

        for idx, samples in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
            # images, labels, img_paths = [sample.to(device) for sample in samples]
            images, labels, img_paths = samples
            # breakpoint()
            images_all = []
            labels_all = []
            paths_all = []

            for i in range(images.shape[0]):
                if labels[i] == 1:
                    image = images[i]
                    label = labels[i]
                    img_path = img_paths[i]

                    images_all.append(image)
                    labels_all.append(label)
                    paths_all.append(img_path)

            if len(images_all) == 0:
                continue 
            
            images_all = torch.stack(images_all)
            labels_all = torch.stack(labels_all)
            img_paths = tuple(paths_all)

            images = images_all.to(device)
            labels = labels_all.to(device)


            noisepp_patches = process_noiseprint_features(noisepp, img_paths) # Extract noiseprint features for the batch
            # outputs, _ = model(images) # [bs,2] (patchwise = [bs,256,2])
            outputs, _, attn_map = model(images, noisepp_patches) # [bs,2] (patchwise = [bs,256,2])
            # visualize_fused_attention(images[0].unsqueeze(0),patch_logits[0].unsqueeze(0))
            # breakpoint()

            attn_map_real = attn_map[:,:,0]
            attn_map_fake = attn_map[:,:,1]

            # predictions = outputs.softmax(dim=1)[:, 1].flatten().tolist() # [bs] (the probability of the fake class for each image) (since gt for fake = 1, real = 0)
            # predictions = outputs.softmax(dim=1)[:, 1].flatten() # [bs] (the probability of the fake class for each image) (since gt for fake = 1, real = 0)

            # patch_preds = patch_logits.softmax(dim=-1)[:, :, 1] # [bs,256]
            # predictions = patch_preds.max(dim=1)[0].tolist() # [bs] (take the maximum fake probability patch from each image as its image probability)

            # fake_mask = labels == 1
            # fake_images = images[fake_mask]
            # fake_img_patch_preds = patch_preds[fake_mask]
            # # breakpoint()
            # fake_preds = predictions[fake_mask]
            # fake_img_paths = tuple(compress(img_paths, fake_mask))

            # if fake_images.shape[0] > 0:
            #     show_patch_heatmaps(fake_images, fake_img_patch_preds, fake_preds, fake_img_paths)
            show_patch_heatmaps(images, attn_map_fake, img_paths, labels)






@torch.no_grad()
def evaluate_attns(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return

    test_dataset = []
    test_AP = []
    test_ACC = []
    test_real_ACC = []
    test_fake_ACC = []

    # Output directories for misclassified images
    # output_real_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/0_real"
    # output_fake_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/1_fake"
    
    # os.makedirs(output_real_dir, exist_ok=True)
    # os.makedirs(output_fake_dir, exist_ok=True)

    for data_name, data_loader in data_loaders.items():
        metric_logger = utils.MetricLogger(delimiter="  ")
        header = 'Test:'
        print_freq = args.print_freq

        y_true, y_pred = [], []
        # low_real_acc_images = []  # True label is 0, predicted <= 0.5
        # low_fake_acc_images = []  # True label is 1, predicted <= 0.5
        imf_norms = []
        all_labels = []

        # Extract image paths from the dataset
        dataset = data_loader.dataset
        image_paths = [sample[0] for sample in getattr(dataset, 'samples', [])]
        # breakpoint()

        for idx, samples in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
            # images, labels, img_paths = [sample.to(device) for sample in samples]
            images, labels, img_paths = samples
            # breakpoint()
            images = images.to(device)
            labels = labels.to(device)
            noisepp_patches = process_noiseprint_features(noisepp,img_paths) # Extract noiseprint features for the batch
            # outputs, _ = model(images) # [bs,2] (patchwise = [bs,256,2])
            outputs, _, patch_logits = model(images,noisepp_patches) # [bs,2] (patchwise = [bs,256,2])
            # visualize_fused_attention(images[0].unsqueeze(0),patch_logits[0].unsqueeze(0))
            # breakpoint()

            # predictions = outputs.softmax(dim=1)[:, 1].flatten().tolist() # [bs] (the probability of the fake class for each image) (since gt for fake = 1, real = 0)
            predictions = outputs.softmax(dim=1)[:, 1].flatten() # [bs] (the probability of the fake class for each image) (since gt for fake = 1, real = 0)

            patch_preds = patch_logits.softmax(dim=-1)[:, :, 1] # [bs,256]
            # predictions = patch_preds.max(dim=1)[0].tolist() # [bs] (take the maximum fake probability patch from each image as its image probability)

            fake_mask = labels == 1
            fake_images = images[fake_mask]
            fake_img_patch_preds = patch_preds[fake_mask]
            # breakpoint()
            fake_preds = predictions[fake_mask]
            fake_img_paths = tuple(compress(img_paths, fake_mask))

            if fake_images.shape[0] > 0:
                show_patch_heatmaps(fake_images, fake_img_patch_preds, fake_preds, fake_img_paths)





@torch.no_grad()
def evaluate_ensemble(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return

    
    fatformer_pretrained_path = "/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/pretrained/fatformer_4class_ckpt.pth"
    checkpoint = torch.load(fatformer_pretrained_path, map_location='cpu')

    parser = get_args_parser()
    args = parser.parse_args()
    zs_model = build_model(args)
    zs_model = zs_model.cuda()
    zs_model.load_state_dict(checkpoint['model'], strict=False)

    zs_model.eval()
    for params in zs_model.parameters():
        params.requires_grad = False

    train_dataloader, val_dataloader = create_train_val_dataloaders_with_exemplars()
    
    vrf_set = []

    for idx, batch in enumerate(train_dataloader):
        images = batch[0].cuda() # [bs,3,224,224]
        # patch_labels_batch = batch[1].cuda() # [bs,256] (each row is the gt of the image patches (0 if real, 1 if forged))
        labels = batch[2].cuda() # [bs] (global image label)
        bs = images.shape[0]

        zs_preds, f_zs = zs_model(images)
        ft_preds, f_ft = model(images)

        # f_zs1 = f_zs[:,0,:]
        f_ft1 = f_ft[:,0,:]

        zs_preds_labels = zs_preds.argmax(dim=1)
        ft_preds_labels = ft_preds.argmax(dim=1)

        condition = (ft_preds_labels == labels) & (zs_preds_labels != labels)
        f_ft_sel = f_ft1[condition]

        vrf_set.append(f_ft_sel)

    
    vrf_set_all = torch.cat(vrf_set, dim=0)

    ratio = vrf_set_all.shape[0] / 128
    K = round(ratio*100) # train_size = 128
    

    test_dataset = []
    test_AP = []
    test_ACC = []
    test_real_ACC = []
    test_fake_ACC = []

    # Output directories for misclassified images
    # output_real_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/0_real"
    # output_fake_dir = "/mnt/51f79d65-6b55-48e4-9b58-b8a2afb28a68/anusko/anusko/TruFor/predicted_fake_images/1_fake"
    
    # os.makedirs(output_real_dir, exist_ok=True)
    # os.makedirs(output_fake_dir, exist_ok=True)

    for data_name, data_loader in data_loaders.items():
        metric_logger = utils.MetricLogger(delimiter="  ")
        header = 'Test:'
        print_freq = args.print_freq

        y_true, y_pred = [], []
        # low_real_acc_images = []  # True label is 0, predicted <= 0.5
        # low_fake_acc_images = []  # True label is 1, predicted <= 0.5
        # imf_norms = []
        # all_labels = []

        # Extract image paths from the dataset
        dataset = data_loader.dataset
        image_paths = [sample[0] for sample in getattr(dataset, 'samples', [])]

        for idx, samples in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
            # images, labels = [sample.to(device) for sample in samples]
            images, labels, img_paths = samples
            images = images.to(device)
            labels = labels.to(device)
            outputs, imfs = model(images) # [bs,2] (patchwise = [bs,256,2])
            zs_outputs, zs_imfs = zs_model(images) # [bs,2] (patchwise = [bs,256,2])

            imfs1 = imfs[:,0,:]
            zs_imfs1 = zs_imfs[:,0,:]

            dists = torch.cdist(imfs1, vrf_set_all, p=2)  # [bs, n]
            
            # min_dists, min_indices = dists.min(dim=1)  # Each: [bs]

            # w = weight(min_dists)

            # Get top k smallest distances (set largest=False)
            k_dists, _ = torch.topk(dists, k=K, dim=1, largest=False)
            # Select the k-th (i.e., last) smallest distance per row
            kth_dists = k_dists[:, -1]  # shape: [bs]
            w = weight(kth_dists)

                        
            # outputs, imf_nrom = model(images) # [bs,2] (patchwise = [bs,256,2])
            # imf_norm = imf_nrom[:,0,:]
            # imf_norms.append(imf_norm)
            # all_labels.append(labels)

            # outputs = model(images)
            # breakpoint()
            # predictions = outputs.softmax(dim=1)[:, 1].flatten().tolist()
            # if isinstance(outputs, list):
            #     outputs = outputs[0] + outputs[1]

            # predictions = outputs.softmax(dim=1)[:, 1].flatten().tolist() # [bs] (the probability of the fake class for each image) (since gt for fake = 1, real = 0)
            # patch_preds = outputs.softmax(dim=-1)[:, :, 1] # [bs,256]
            # predictions = patch_preds.max(dim=1)[0].tolist() # [bs] (take the maximum fake probability patch from each image as its image probability)

            zs_predictions = zs_outputs.softmax(dim=1)[:, 1]#.flatten().tolist()
            ft_predictions = outputs.softmax(dim=1)[:, 1]#.flatten().tolist()
            predictions = w * ft_predictions + (1 - w) * zs_predictions

            predictions = predictions.detach().cpu().tolist()


            y_pred.extend(predictions)
            y_true.extend(labels.flatten().tolist())

            # Identify misclassified images
            start_idx = idx * data_loader.batch_size
            end_idx = start_idx + len(labels)
            batch_image_paths = image_paths[start_idx:end_idx]

            for path, label, pred in zip(batch_image_paths, labels.cpu().numpy(), predictions):
                if label == 0 and pred >= 0.5:  
                    low_real_acc_images.append(path)
                elif label == 1 and pred >= 0.5:
                    low_fake_acc_images.append(path)

        merge_y_true = []
        for data in gather_together(y_true):
            merge_y_true.extend(data)
        
        merge_y_pred = []
        for data in gather_together(y_pred):
            merge_y_pred.extend(data)
        
        y_true, y_pred = np.array(merge_y_true), np.array(merge_y_pred)

        r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > 0.5)
        f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > 0.5)
        acc = accuracy_score(y_true, y_pred > 0.5)
        ap = average_precision_score(y_true, y_pred)
        
        test_dataset.append(data_name)
        test_AP.append(ap)
        test_ACC.append(acc)
        test_real_ACC.append(r_acc)
        test_fake_ACC.append(f_acc)
        
        
        # all_imfs = torch.cat(imf_norms, dim=0)
        # all_labels = torch.cat(all_labels, dim=0)
        # breakpoint()
        # plot_tsne(all_imfs, all_labels)
        # Save misclassified real images to output_real_dir
        # for image_path in low_real_acc_images:
        #     dest_path = os.path.join(output_real_dir, os.path.basename(image_path))
        #     shutil.copy(image_path, dest_path)

        # # Save misclassified fake images to output_fake_dir
        # for image_path in low_fake_acc_images:
        #     dest_path = os.path.join(output_fake_dir, os.path.basename(image_path))
        #     shutil.copy(image_path, dest_path)

    output_strs = []
    for idx, [name, ap, acc, racc, facc] in enumerate(zip(test_dataset + ["mean"], test_AP + [np.mean(test_AP)], test_ACC + [np.mean(test_ACC)], test_real_ACC + [np.mean(test_real_ACC)], test_fake_ACC + [np.mean(test_fake_ACC)])):
        output_str = "({} {:10}) acc: {:.2f}; ap: {:.2f}; racc: {:.2f}; facc: {:.2f};".format(idx, name, acc * 100, ap * 100, racc * 100, facc * 100)
        output_strs.append(output_str)
        print(output_str)

    return "; ".join(output_strs), np.mean(test_AP), np.mean(test_ACC)




@torch.no_grad()
def evaluate_tsne_plots(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return


    train_dataloader, val_dataloader = create_train_val_dataloaders_with_exemplars()
    
    imf_norms_all = []
    labels_all = []
    for idx, batch in enumerate(train_dataloader):
        # breakpoint()
        images = batch[0].cuda() # [bs,3,224,224]
        patch_labels_batch = batch[1].cuda() # [bs,256] (each row is the gt of the image patches (0 if real, 1 if forged))
        # labels = batch[2].cuda() # [bs] (global image label)
        bs = images.shape[0]
        img_paths = batch[3] # Added: noiseprint
        noisepp_patches = process_noiseprint_features(noisepp,img_paths) # Added: NPP patches
        # outputs, imf_norms = model(images) # Commented
        outputs, imf_norms = model(images,noisepp_patches) # Added
        # breakpoint()
        patch_sums = torch.sum(patch_labels_batch, dim=1)
        labels = []
        
        for b in range(bs):
            if patch_sums[b] == 0:
                labels.append(0)
            elif patch_sums[b] == 256:
                labels.append(1)
            elif 0 < patch_sums[b] < 256:
                labels.append(2)
        
        
        imf_norms_all.append(imf_norms[:,0,:])
        labels_all.append(torch.tensor(labels))
        
    imf_norms_all = torch.cat(imf_norms_all, dim=0)
    labels_all = torch.cat(labels_all, dim=0)
    
    plot_tsne(imf_norms_all, labels_all)
    



def plot_tsne(all_imf_norms, all_labels):
    # Move to CPU and numpy
    all_imf_norms_np = all_imf_norms.cpu().numpy()
    all_labels_np = all_labels.cpu().numpy()
    # pca = PCA(n_components=50)
    # all_imf_pca = pca.fit_transform(all_imf_norms_np)

    # Run t-SNE
    tsne = TSNE(n_components=2, perplexity=13, random_state=9)
    # imf_norms_2d = tsne.fit_transform(all_imf_pca)
    imf_norms_2d = tsne.fit_transform(all_imf_norms_np)

    # Plot
    plt.figure(figsize=(6, 6))
    colors = np.array(['purple', 'pink', 'orange'])
    plt.scatter(imf_norms_2d[:, 0], imf_norms_2d[:, 1], c = colors[all_labels_np])
    # Create legend with custom labels, added on 17-07
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', markersize=14, label='Real'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='pink', markersize=14,label='Fake'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', markersize=14, label='Partial')
    ]
    plt.legend(handles=legend_elements, loc='best')
    # plt.title("t-SNE Visualization of Image Features")
    plt.axis('off')
    #### Addition till here
    plt.savefig("/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/tsne_plots/fake_vs_real_mixup_best_model.png")
    plt.close()
    

@torch.no_grad()
def evaluate_patch_tsne_plots(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return


    train_dataloader, val_dataloader = create_train_val_dataloaders_with_exemplars()
    
    patch_features_all = []
    labels_all = []
    
    for idx, batch in enumerate(train_dataloader):
        images = batch[0].cuda() # [bs,3,224,224]
        patch_labels_batch = batch[1].cuda() # [bs,256] (each row is the gt of the image patches (0 if real, 1 if forged))
        # labels = batch[2].cuda() # [bs] (global image label)
        bs = images.shape[0]
        outputs, imf_norms = model(images)
        
        patch_features = imf_norms[:, 1:, :]

        patch_features_all.append(patch_features.reshape(bs*256, patch_features.shape[-1]))
        labels_all.append(patch_labels_batch.reshape(-1))
        
    patch_features_all = torch.cat(patch_features_all, dim=0).detach().cpu()
    labels_all = torch.cat(labels_all, dim=0).detach().cpu()
    
    # Run t-SNE
    tsne = TSNE(n_components=2, perplexity=12, random_state=42)
    patch_features_2d = tsne.fit_transform(patch_features_all)

    # Plot
    plt.figure(figsize=(6, 6))
    colors = ['blue', 'green']
    for l in [0, 1]:
        idxs = (labels_all == l)
        plt.scatter(patch_features_2d[idxs, 0], patch_features_2d[idxs, 1], 
                    label='Real' if l == 0 else 'Fake', alpha=0.5, c=colors[l])
    plt.legend()
    plt.title("t-SNE of Patch Features (Real vs Fake)")
    plt.savefig("/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/tsne_plots/fake_vs_real_patches_adapted_wtd4.png")
    plt.close()
    






@torch.no_grad()
def evaluate_FAA_maps(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return


    train_dataloader, val_dataloader = create_train_val_dataloaders_with_exemplars()
    
    real_images = []
    partial_fake_images = []
    fake_images = []

    for idx, batch in enumerate(train_dataloader):
        if idx == 0:
            images = batch[0].cuda()
            patch_labels = batch[1].cuda()
            labels = batch[2].cuda()

            real_images.append(images[0])
            real_images.append(images[2])
            real_images.append(images[4])
            partial_fake_images.append(images[1])
            partial_fake_images.append(images[5])
            partial_fake_images.append(images[6])

            fake_images.append(images[3])

        elif idx == 1:
            images = batch[0].cuda()
            patch_labels = batch[1].cuda()
            labels = batch[2].cuda()

            fake_images.append(images[2])
            fake_images.append(images[15])
            
    real_images = torch.stack(real_images)
    partial_images = torch.stack(partial_fake_images)
    fake_images = torch.stack(fake_images)

    preds, _ = model(fake_images)
    # breakpoint()




@torch.no_grad()
def plot_training_images(model, data_loaders, device, args=None, test=False):
    model.eval()
    if test:
        images = data_loaders.to(device)
        outputs = model(images)
        print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
        return


    train_dataloader, val_dataloader = create_train_val_dataloaders_with_exemplars()
    
    real_images = []
    partial_fake_images = []
    fake_images = []

    for idx, batch in enumerate(train_dataloader):
        images = batch[0].cuda() # [bs,3,224,224]
        patch_labels = batch[1].cuda() # [bs,256]
        labels = batch[2].cuda() # [bs]

        patch_sums = torch.sum(patch_labels, dim=1) # [bs]

        for i in range(images.shape[0]):
            if patch_sums[i] == 0:
                real_images.append(images[i])
            elif 0 < patch_sums[i] < 256:
                partial_fake_images.append(images[i])
            elif patch_sums[i] == 256:
                fake_images.append(images[i])

    real_images = torch.stack(real_images)
    partial_images = torch.stack(partial_fake_images)
    fake_images = torch.stack(fake_images)


    for i in range(real_images.shape[0]):
        plt.imshow(real_images[i].permute(1,2,0).detach().cpu())
        plt.savefig(f"/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/training_images/real_{i}.png")
        plt.close()

    for i in range(partial_images.shape[0]):
        plt.imshow(partial_images[i].permute(1,2,0).detach().cpu())
        plt.savefig(f"/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/training_images/partial_{i}.png")
        plt.close()

    for i in range(fake_images.shape[0]):
        plt.imshow(fake_images[i].permute(1,2,0).detach().cpu())
        plt.savefig(f"/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/training_images/fake_{i}.png")
        plt.close()
    



def visualize_grad_norm(model, val_dataloader):
    k=1
    model.eval()
    image, label = val_dataloader.dataset[k]  # Choose an image
    image = image.unsqueeze(0).cuda()  # Add batch dim and move to GPU

    # Enable gradient tracking for image features
    image.requires_grad = True

    # Forward pass through model
    mask_forgery_patches = np.ones((image.shape[0], 256), dtype=np.int64)  # Fake mask
    # mask_forgery_patches = torch.tensor(mask_forgery_patches).cuda()

    preds = model(image, mask_forgery_patches)  # Forward pass
    logits = preds[:, 1]  # Take logit for the "fake" class
    # breakpoint()

    # Compute gradients w.r.t. image
    logits.backward()
    # Get the gradient of the image
    gradients = image.grad  # [1, 3, 224, 224]

    # Compute gradient norm (L2 norm across RGB channels)
    grad_norm = torch.norm(gradients, dim=1).squeeze().cpu().detach().numpy()  # [224, 224]

    # Normalize for visualization
    grad_norm = (grad_norm - grad_norm.min()) / (grad_norm.max() - grad_norm.min())

    # Convert image to NumPy
    image_np = image.squeeze().permute(1, 2, 0).cpu().detach().numpy()
    image_np = (image_np - image_np.min()) / (image_np.max() - image_np.min())  # Normalize

    # Resize grad_norm to match image size
    grad_norm_resized = cv2.resize(grad_norm, (image_np.shape[1], image_np.shape[0]))

    # Apply heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * grad_norm_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0

    # Blend with original image
    overlay = 0.5 * image_np + 0.5 * heatmap
    overlay = np.clip(overlay, 0, 1)

    # Plot results
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(image_np)
    ax[0].set_title("Original Image")
    ax[1].imshow(grad_norm, cmap="jet")
    ax[1].set_title("Gradient Norm")
    ax[2].imshow(overlay)
    ax[2].set_title("Overlayed Heatmap")
    plt.savefig(f"/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/grad_norm_visualizations/image_{k}.png")
    plt.close()


@torch.no_grad()
def visualize_attention_maps(model, val_dataloader):
    model.eval()
    
    for idx, batch in enumerate(val_dataloader):
        # images, labels = batch  # MODIFIED(COMMENT OUT)
        images, labels, img_path = batch
        preds, attn_maps = model(images.cuda()) # attn_maps = [bs,1,256,2]

        attn_map_fake = attn_maps.squeeze(1)[:,:,1] # [bs,256]

        for i in range(attn_map_fake.shape[0]):
            if labels[i] == 1:
                attn_fake = attn_map_fake[i].reshape((16,16))
                img = images[i].permute(1, 2, 0) * 0.5 + 0.5
                attn_fake = F.interpolate(attn_fake.view(1, 1, 16, 16), (224, 224), mode='bilinear').view(224, 224, 1)
                pred = torch.argmax(preds[i]).item()
                plt.imshow(img.detach().cpu().numpy())
                plt.imshow(attn_fake.detach().cpu().numpy(), cmap='jet', alpha=0.5)
                i_path = img_path[i].split("/")[-1]
                plt.title(f"{i_path}")
                plt.savefig(f"/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/FatFormer/attention_maps_wtd4/columbia/batch{idx}_image{i}_{pred}_gt{labels[i]}")
                plt.close()
                breakpoint()


# def main(args):
#     init_distributed_mode(args)

#     # set device
#     device = torch.device(args.device)

#     # fix the seed
#     seed = args.seed + get_rank()
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     random.seed(seed)
#     torch.cuda.manual_seed(seed)

#     # infer dataset
#     dataset_creator = Dataset_Creator(dataset_path=args.dataset_path, batch_size=args.batchsize, num_workers=args.num_workers, img_resolution=args.img_resolution, crop_resolution=args.crop_resolution)
#     dataset_vals, selected_subsets = dataset_creator.build_dataset("test", selected_subsets=args.test_selected_subsets)
#     data_loader_vals = {}
#     for dataset_val, selected_subset in zip(dataset_vals, selected_subsets):
#         if args.distributed:
#             sampler_val = DistributedSampler(dataset_val, shuffle=False)
#         else:
#             sampler_val = SequentialSampler(dataset_val)
#         data_loader_vals[selected_subset] = DataLoader(dataset_val, args.batchsize, sampler=sampler_val, drop_last=False, num_workers=args.num_workers)
    
#     # model
#     model = build_model(args)
#     model = model.to(device)
#     model_without_ddp = model
#     if args.distributed:
#         model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
#         model_without_ddp = model.module
    
#     if args.eval:
#         checkpoint = torch.load(args.pretrained_model, map_location='cpu')
#         # total_params = sum(param.numel() for param in checkpoint['model'].values())
#         # print(type(checkpoint))
#         # print(total_params)
#         # print(len(checkpoint['model'].keys()))
#         # print(checkpoint['model'].keys())
#         # breakpoint()
#         model_without_ddp.load_state_dict(checkpoint['model'])
        
#         evaluate(model, data_loader_vals, device,args=args)

# if __name__ == "__main__":    
#     parser = get_args_parser()
#     args = parser.parse_args()
#     main(args)
def main(args):
    init_distributed_mode(args)

    # Set device
    device = torch.device(args.device)

    # Fix the seed
    seed = args.seed + get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed(seed)

    # Create dataset
    dataset_creator = Dataset_Creator(
        batch_size=args.batchsize,
        num_workers=args.num_workers,
        img_resolution=args.img_resolution,
        crop_resolution=args.crop_resolution
    )

    dataset = dataset_creator.build_dataset(args.real_path, args.fake_path)

    # Setup DataLoader
    if args.distributed:
        sampler_val = DistributedSampler(dataset, shuffle=False)
    else:
        sampler_val = SequentialSampler(dataset)

    data_loader_val = DataLoader(
        dataset, batch_size=args.batchsize, sampler=sampler_val, drop_last=False, num_workers=args.num_workers
    )

    # Load model
    model = build_model(args)
    model = model.to(device)
    model_without_ddp = model

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[args.gpu], find_unused_parameters=False
        )
        model_without_ddp = model.module

    # Evaluate model
    if args.eval:
        checkpoint = torch.load(args.pretrained_model, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'], strict=True) #changed from False

        # visualize_grad_norm(model, data_loader_val)
        # visualize_attention_maps(model, data_loader_val)
        # breakpoint()

        evaluate(model, {'test': data_loader_val}, device, args=args)
        # evaluate_tsne_plots(model, {'test': data_loader_val}, device, args=args)
        # evaluate_FAA_maps(model, {'test': data_loader_val}, device, args=args)
        # evaluate_patch_tsne_plots(model, {'test': data_loader_val}, device, args=args)
        # plot_training_images(model, {'test': data_loader_val}, device, args=args)
        # evaluate_attns(model, {'test': data_loader_val}, device, args=args)
        # evaluate_our_attns(model, {'test': data_loader_val}, device, args=args)

        # evaluate_for_npp_tsne(model, {'test': data_loader_val}, device, args=args)
        # evaluate_ensemble(model, {'test': data_loader_val}, device, args=args)


if __name__ == "__main__":    
    parser = get_args_parser()
    args = parser.parse_args()
    main(args)
# import torch
# import random
# import numpy as np
# import argparse
# import torch.distributed as dist
# from utils.misc import get_rank, init_distributed_mode
# from utils.dataset import Dataset_Creator
# import utils.misc as utils
# from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler
# from models import build_model
# from sklearn.metrics import average_precision_score, accuracy_score




# def get_args_parser():
#     parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
        
#     parser.add_argument('--seed', type=int, default=100)
#     parser.add_argument('--device', default='cuda',
#                         help='device to use for training / testing')

#     # dataset parameters
#     parser.add_argument('--dataset_path', type=str, default='/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/cdfsl_data_fwt/anusko/anusko/FatFormer/dataset')
#     parser.add_argument('--img_resolution', type=int, default=256)
#     parser.add_argument('--crop_resolution', type=int, default=224)
#     parser.add_argument('--test_selected_subsets', nargs='+', required=True)
#     parser.add_argument('--batchsize', type=int, default=32)

#     # model
#     parser.add_argument('--backbone', type=str, default='CLIP:ViT-L/14')
#     parser.add_argument('--num_classes', type=int, default=2)
#     parser.add_argument('--num_vit_adapter', type=int, default=3)

#     # text encoder
#     parser.add_argument('--num_context_embedding', type=int, default=8)
#     parser.add_argument('--init_context_embedding', type=str, default="")

#     # frequency
#     parser.add_argument('--hidden_dim', type=int, default=768)
#     parser.add_argument('--clip_vision_width', type=int, default=1024)
#     parser.add_argument('--frequency_encoder_layer', type=int, default=2)
#     parser.add_argument('--decoder_layer', type=int, default=4)
#     parser.add_argument('--num_heads', type=int, default=12)

#     # output
#     parser.add_argument('--eval', action='store_true')
#     parser.add_argument('--pretrained_model', type=str, default="/mnt/50f2d3fa-182a-44fa-9f1f-0cabddd2c5a7/Harddisk/cdfsl_data_fwt/anusko/anusko/FatFormer/pretrained/fatformer_4class_ckpt.pth")
#     parser.add_argument('--num_workers', default=0, type=int)
#     parser.add_argument('--print_freq', default=50, type=int)

#     # distributed training parameters
#     parser.add_argument('--world_size', default=1, type=int,
#                         help='number of distributed processes')
#     parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
#     parser.add_argument('--rank', default=0, type=int,
#                         help='number of distributed processes')
#     parser.add_argument("--local_rank", type=int, help='local rank for DistributedDataParallel')

#     return parser


# # @torch.no_grad()
# # def gather_together(data):
# #     world_size = dist.get_world_size()
# #     if world_size < 2:
# #         return data
# #     dist.barrier()
# #     gather_data = [None for _ in range(world_size)]
# #     dist.all_gather_object(gather_data, data)
# #     return gather_data
# def gather_together(data):
#     if not dist.is_initialized():
#         return [data]

#     world_size = dist.get_world_size()
#     if world_size < 2:
#         return data
#     dist.barrier()
#     gather_data = [None for _ in range(world_size)]
#     dist.all_gather_object(gather_data, data)
#     return gather_data


# @torch.no_grad()
# def evaluate(model, data_loaders, device, args=None, test=False):
#     model.eval()
#     if test:
#         images = data_loaders.to(device)
#         outputs = model(images)
#         print(outputs.softmax(dim=1)[:, 1].flatten().tolist())
#         return

#     test_dataset = []
#     test_AP = []
#     test_ACC = []
#     test_real_ACC = []
#     test_fake_ACC = []

#     for data_name, data_loader in data_loaders.items():
#         metric_logger = utils.MetricLogger(delimiter="  ")
#         header = 'Test:'
#         print_freq = args.print_freq

#         y_true, y_pred = [], []
#         for samples in metric_logger.log_every(data_loader, print_freq, header):
#             images, labels = [sample.to(device) for sample in samples]
#             outputs = model(images)
#             # print(outputs)
#             y_pred.extend(outputs.softmax(dim=1)[:, 1].flatten().tolist())
#             y_true.extend(labels.flatten().tolist())
#         merge_y_true = []
#         for data in gather_together(y_true):
#             merge_y_true.extend(data)
        
#         merge_y_pred = []
#         for data in gather_together(y_pred):
#             merge_y_pred.extend(data)
        
#         y_true, y_pred = np.array(merge_y_true), np.array(merge_y_pred)
#         # print(y_pred)
#         # print(y_true)

#         r_acc = accuracy_score(y_true[y_true==0], y_pred[y_true==0] > 0.5)
#         f_acc = accuracy_score(y_true[y_true==1], y_pred[y_true==1] > 0.5)
#         acc = accuracy_score(y_true, y_pred > 0.5)
#         ap = average_precision_score(y_true, y_pred)
        
#         test_dataset.append(data_name)
#         test_AP.append(ap)
#         test_ACC.append(acc)
#         test_real_ACC.append(r_acc)
#         test_fake_ACC.append(f_acc)


#     output_strs = []
#     for idx, [name, ap, acc, racc, facc] in enumerate(zip(test_dataset + ["mean"], test_AP + [np.mean(test_AP)], test_ACC + [np.mean(test_ACC)], test_real_ACC + [np.mean(test_real_ACC)], test_fake_ACC + [np.mean(test_fake_ACC)])):
#         output_str = "({} {:10}) acc: {:.2f}; ap: {:.2f}; racc: {:.2f}; facc: {:.2f};".format(idx, name, acc*100, ap*100, racc*100, facc*100)
#         output_strs.append(output_str)
#         print(output_str)
    
#     return "; ".join(output_strs), np.mean(test_AP), np.mean(test_ACC)


# def main(args):
#     init_distributed_mode(args)

#     # set device
#     device = torch.device(args.device)

#     # fix the seed
#     seed = args.seed + get_rank()
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     random.seed(seed)
#     torch.cuda.manual_seed(seed)

#     # infer dataset
#     dataset_creator = Dataset_Creator(dataset_path=args.dataset_path, batch_size=args.batchsize, num_workers=args.num_workers, img_resolution=args.img_resolution, crop_resolution=args.crop_resolution)
#     dataset_vals, selected_subsets = dataset_creator.build_dataset("test", selected_subsets=args.test_selected_subsets)
#     data_loader_vals = {}
#     for dataset_val, selected_subset in zip(dataset_vals, selected_subsets):
#         if args.distributed:
#             sampler_val = DistributedSampler(dataset_val, shuffle=False)
#         else:
#             sampler_val = SequentialSampler(dataset_val)
#         data_loader_vals[selected_subset] = DataLoader(dataset_val, args.batchsize, sampler=sampler_val, drop_last=False, num_workers=args.num_workers)
    
#     # model
#     model = build_model(args)
#     model = model.to(device)
#     model_without_ddp = model
#     if args.distributed:
#         model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=False)
#         model_without_ddp = model.module
    
#     if args.eval:
#         checkpoint = torch.load(args.pretrained_model, map_location='cpu')
#         # total_params = sum(param.numel() for param in checkpoint['model'].values())
#         # print(type(checkpoint))
#         # print(total_params)
#         # print(len(checkpoint['model'].keys()))
#         # print(checkpoint['model'].keys())
#         # breakpoint()
#         model_without_ddp.load_state_dict(checkpoint['model'])
        
#         evaluate(model, data_loader_vals, device,args=args)



# if __name__ == "__main__":    
#     parser = get_args_parser()
#     args = parser.parse_args()
#     main(args)
