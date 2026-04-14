import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from .clip import clip 
from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer


_tokenizer = _Tokenizer()


class LogitScaling(nn.Module):
    def __init__(self, feature_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()  # To keep in (0,1)
        )

    def forward(self, imf):  # (imf = [bs,768])
        return self.net(imf)  # [bs,1]


# # Original Simple CNN Layer
class Conv2dWithPatches(nn.Module):
    def __init__(self, in_channels=1, patch_channels=256, out_dim=768):
        super(Conv2dWithPatches, self).__init__()
        self.name = "conv_for_patches"
        # This conv block will process each of the 256 patches independently
        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),  # [B*256, 1, 14, 14] → [B*256, 32, 14, 14]
            nn.ReLU(),
            nn.Dropout(0.3), #dropout rate 0.3
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),            # → [B*256, 64, 14, 14]
            nn.ReLU(),
            # nn.AdaptiveAvgPool2d((1, 1))                            # → [B*256, 64, 1, 1]
        )
        
        self.linear1 = nn.Linear(64*196, 16*196)  # → [B*256, 768]
        self.linear2 = nn.Linear(16*196, out_dim)  # → [B*256, 768]

    def forward(self, x):
        # # x can be either processed patches or None
        # if x is None:
        #     # Return zeros with the correct shape if no input is provided
        #     # This will be used during inference when noiseprint is not available
        #     B = 1  # Default batch size
        #     return torch.zeros(B, 256, 768).to(next(self.parameters()).device)
        
        # x shape: [B, 256, 14, 14] → treat 256 as separate patches
        B, C, H, W = x.shape
        x = x.view(B * C, 1, H, W)              # → [B*256, 1, 14, 14]
        x = self.conv_block(x)                  # → [B*256, 64, 1, 1]
        x = x.view(B * C, -1)                   # → [B*256, 64]
        x = self.linear1(x)                      # → [B*256, 768]
        x = self.linear2(x)                    # → [B*256, 768]
        x = x.view(B, C, -1)                    # → [B, 256, 768]
        return x

class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection
        self.dtype = clip_model.dtype

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.type(self.dtype)
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)[1]
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x).type(self.dtype)

        # x.shape = [batch_size, n_ctx, transformer.width]
        # take features from the eot embedding (eot_token is the highest number in each sequence)
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

        return x


class LanguageGuidedAlignment(nn.Module):
    def __init__(self, clip_model, classnames=["real", "synthetic"], args=None):
        super().__init__()
        n_cls = len(classnames)
        n_ctx = args.num_context_embedding
        ctx_init = args.init_context_embedding
        dtype = clip_model.dtype
        ctx_dim = clip_model.ln_final.weight.shape[0]

        if ctx_init:
            # use given words to initialize context vectors
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt).type(dtype)
            ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # random initialization
            ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        self.ctx = nn.Parameter(ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
        self.name_lens = name_lens
        
        # patch-basaed enhancer in LGA
        d_model = clip_model.ln_final.weight.shape[0]
        d_ffn = d_model * 4
        self.patch_basaed_enhancer = nn.MultiheadAttention(d_model, num_heads=12)
        self.norm1 = nn.LayerNorm(d_model)
        # FFN in patch-basaed enhancer
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        

    def forward_FFN(self, tgt):
        tgt2 = self.linear2(self.activation(self.linear1(tgt)))
        tgt = tgt + tgt2
        tgt = self.norm2(tgt)
        return tgt
    
    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,     # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )

        return prompts

    def forward(self, im_features, mask_forgery_patches):
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx                     # (n_ctx, ctx_dim)

        # patch-basaed enhancer
        tgt = ctx[:, None].repeat_interleave(im_features.shape[0], dim=1) # [8,bs,768]
        

        # mask_forgery_patches = torch.tensor(mask_forgery_patches).cuda() # [bs,256]
        mask_forgery_patches = mask_forgery_patches.cuda() # [bs,256]
        all_real = (mask_forgery_patches.sum(dim=1) == 0)  # [bs] [True, False, True, ...]
        all_forged = (mask_forgery_patches.sum(dim=1) == mask_forgery_patches.shape[1])  # [bs] [True, False, True, ...]
        tgt2 = torch.zeros_like(tgt) # [8,bs,768]

        tgt2 = self.patch_basaed_enhancer(tgt, im_features.transpose(0, 1), im_features.transpose(0, 1))[0] # MSA with Q=ctx, K,V=f_img (im_features = [bs,257,768])
        tgt = tgt + tgt2
        tgt = self.norm1(tgt)
        tgt = self.forward_FFN(tgt)

        ctx_shifted = tgt.transpose(0, 1) # [32,8,768]
        
        # Use instance-conditioned context tokens for all classes
        prompts = []
        for ctx_shifted_i in ctx_shifted:
            ctx_i = ctx_shifted_i.unsqueeze(0).expand(self.n_cls, -1, -1) # ctx_shifted_i = [1,8,768], ctx_i = [2,8,768] (2 classes)
            pts_i = self.construct_prompts(ctx_i, prefix, suffix)  # (n_cls, n_tkn, ctx_dim) [2,77,768]
            prompts.append(pts_i)
        prompts = torch.stack(prompts) # [bs,2,77,768]
        
        return prompts


class CLIPModel(nn.Module):
    def __init__(self, name, args=None):
        super(CLIPModel, self).__init__()
        
        # init backbone with forgery-aware adapter
        self.clip_model = clip.load(name, device="cpu", args=args)[0] # self.preprecess will not be used during training, which is handled in Dataset class 
        # init language guided alignment
        self.language_guided_alignment = LanguageGuidedAlignment(self.clip_model, classnames=["real", "fake"], args=args)
        
        self.tokenized_prompts = self.language_guided_alignment.tokenized_prompts
        self.image_encoder = self.clip_model.visual
        self.text_encoder = TextEncoder(self.clip_model)
        self.logit_scale = self.clip_model.logit_scale
        self.dtype = self.clip_model.dtype
        self.num_classes = args.num_classes
        self.alpha = LogitScaling() 
        #----- NOISEPRINT PROCESSING LAYER -----## 
        self.noiseprint_conv = Conv2dWithPatches(in_channels=1, patch_channels=256, out_dim=768) # added for noiseprint patches
        # end of comment
        # text-guided interactor in LGA
        d_model = self.clip_model.ln_final.weight.shape[0]
        d_ffn = d_model * 4
        self.text_guided_interactor = nn.MultiheadAttention(d_model, num_heads=12)
        self.norm1 = nn.LayerNorm(d_model)
        # FFN in text-guided interactor
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = nn.ReLU()
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        # #----- Multihead attention for feature fusion -----##  Commented for FatF-FT
        self.feature_fusion_attn = nn.MultiheadAttention(
            embed_dim=768,
            num_heads=12,
            dropout=0.1
        )
        self.fusion_norm = nn.LayerNorm(768)
        
    def forward_FFN(self, tgt):
        tgt2 = self.linear2(self.activation(self.linear1(tgt)))
        tgt = tgt + tgt2
        tgt = self.norm2(tgt)
        return tgt

    # def forward(self, image, image_np_patches, mask_forgery_patches=None):
    def forward(self, image, image_np_patches=None, mask_forgery_patches=None):
        if mask_forgery_patches is None:
            mask_forgery_patches = torch.ones((image.shape[0], 256), dtype=torch.int64) # [bs,256] # modified (was numpy)

        alpha = self.alpha 
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()

        image_features = self.image_encoder(image.type(self.dtype), return_full=True) # [bs,257,768]
        image_features_nrom = image_features / image_features.norm(dim=-1, keepdim=True)

        prompts = self.language_guided_alignment(image_features, mask_forgery_patches) # [bs,2,77,768]
        
        # Eq.(1)
        logits = []
        text_feature_list = []
        for pts_i, imf_i in zip(prompts, image_features_nrom): # pts_i = [2,77,768], imf_i = [257,786] (each ctx and image patch features from each batch)
            text_features = self.text_encoder(pts_i, tokenized_prompts) # [2,768]
            text_feature_list.append(text_features)
            text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
            l_i = logit_scale * imf_i[0] @ text_features_norm.t() # clip like logits = imf_feature[cls_token].txt_features = [2] logits
            logits.append(l_i)
        logits = torch.stack(logits) # [bs,2]

        # Eq.(9)
        # text-guided interactor
        text_features = torch.stack(text_feature_list, dim=1) # [2,bs,768] without normalization
        tgt = image_features[:, 1:].transpose(0, 1) # [256,bs,768] (only image patch features without the CLS token)

        # mask_forgery_patches = torch.tensor(mask_forgery_patches).cuda() # [bs,256]
        mask_forgery_patches = mask_forgery_patches.cuda() # [bs,256]
        all_real = (mask_forgery_patches.sum(dim=1) == 0)  # [bs] [True, False, True, ...]
        all_forged = (mask_forgery_patches.sum(dim=1) == mask_forgery_patches.shape[1])  # [bs] [True, False, True, ...]
        tgt2 = torch.zeros_like(tgt)
        attn_maps_lst = []

        tgt2 = self.text_guided_interactor(tgt, text_features, text_features)[0] # MSA with Q=image_patch_features, K,V=text_features
        # attn_maps_lst = torch.stack(attn_maps_lst) # [bs,1,256,2]
        tgt = tgt + tgt2
        tgt = self.norm1(tgt)
        tgt = self.forward_FFN(tgt)
        # breakpoint()

        num_forged_patches = mask_forgery_patches.sum(dim=-1, keepdim=True).clamp(min=1) # [bs,1] if sum=0, set it to 1 
        image_patch_features = tgt.transpose(0, 1) # [bs,256,768] # Modified
        # image_patch_features = image_patch_features / image_patch_features.norm(dim=-1, keepdim=True) # Removed FOR NOW to see effect on attention

        # code to add conv <- img_np patches to get output bs,256,768, add with image_patch_features
        #################XxXXXXXXXXX################ commented for Ablation without NPP #################XxXXXXXXXXX################

        image_np_patches = image_np_patches.cuda() # [bs,256,14,14]
        conv = Conv2dWithPatches(1, 256, 768).cuda()
        image_np_features = conv(image_np_patches) # [bs,256,768] (image patch features from np patches) [bs,256,768]
        ### End of comment for ablation
        
        # ###-------------- Using multihead attention
        if image_np_features is not None:
            # image_np_features = image_np_features / image_np_features.norm(dim=-1, keepdim=True) # Removed FOR NOW to see effect on attention
            
            # Use multiheaded attention for feature fusion instead of concatenation
            # Reshape for attention (seq_len, batch, features)
            patch_features = image_patch_features.transpose(0, 1)  # [256, bs, 768]
            np_features = image_np_features.transpose(0, 1)       # [256, bs, 768]
            
            # Fuse features using attention (patch features attend to noiseprint features)
            fused_features, fused_attn_maps = self.feature_fusion_attn(
                query=patch_features,
                key=np_features,
                value=np_features
            )
            
            # Convert back to original shape and add residual connection
            fused_features = fused_features.transpose(0, 1)  # [bs, 256, 768]
            # breakpoint()
            # image_new_patch_features = image_patch_features + fused_features #next idea, keep norm, but only take fused feat
            image_new_patch_features = fused_features #next idea, keep norm, but only take fused feat
            image_new_patch_features = self.fusion_norm(image_new_patch_features) # uncommented on 8th jul morning
            
            aug_image_features = image_new_patch_features.mean(dim=1) # [bs, 768]
        else:
            aug_image_features = image_patch_features.mean(dim=1)
        aug_image_features = aug_image_features / aug_image_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        aug_logits = []
        for pts_i, imf_i in zip(aug_image_features, text_features_norm.transpose(0, 1)):
            aug_logits.append(logit_scale * pts_i @ imf_i.t()) # logits (similarity txt_features with mean of image patch features) # (now = [256,2], earlier = [2])
        aug_logits = torch.stack(aug_logits) # [bs,2] (now = [bs,256,2])

        # # modified for attention maps
        # image_new_patch_features_norm = image_new_patch_features / image_new_patch_features.norm(dim=-1, keepdim=True) # [bs,256,768] (normed image patch features)
        # patch_logits = []
        # for p_i, img_i in zip(image_new_patch_features_norm, text_features_norm.transpose(0, 1)):
        #     patch_logits.append(logit_scale * p_i @ img_i.t()) # logits (similarity txt_features with mean of image patch features) # (now = [256,2], earlier = [2])
        # patch_logits = torch.stack(patch_logits) # [bs,2] (now = [bs,256,2])


        # ADDED
        # patch_logits = []
        # for p_i, img_i in zip(image_patch_features, text_features_norm.transpose(0, 1)):
        #     patch_logits.append(logit_scale * p_i @ img_i.t()) # logits (similarity txt_features with mean of image patch features) # (now = [256,2], earlier = [2])
        # patch_logits = torch.stack(patch_logits) # [bs,2] (now = [bs,256,2])
        #===================
        
        # return logits + aug_logits, attn_maps_lst
        # return logits + aug_logits, image_features_nrom
        # return weight * logits + (1 - weight) * aug_logits, attn_maps_lst
        # return aug_logits, attn_maps_lst
        # return logits, attn_maps_lst
        # return aug_logits, attn_maps_lst
        # return [logits, aug_logits], attn_maps_lst, image_features

        alpha1 = alpha(image_features[:,0,:])
        # breakpoint()
        # return logits + alpha1 * aug_logits, image_features_nrom, fused_features #patch_logits #for attn map of fused features
        return logits + alpha1 * aug_logits, image_features_nrom # Default
        # return logits + alpha1 * aug_logits, attn_maps_lst
        # return logits + aug_logits, image_features_nrom  #selected for abl
    