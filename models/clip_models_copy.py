# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np

# from .clip import clip 
# from .clip.simple_tokenizer import SimpleTokenizer as _Tokenizer


# _tokenizer = _Tokenizer()

# # # class for alpha
# # class LogitScaling(nn.Module):
# #     def __init__(self, feature_dim=768):
# #         super().__init__()
# #         self.net = nn.Sequential(
# #             nn.Linear(feature_dim, 128),
# #             nn.ReLU(),
# #             nn.Linear(128, 1),
# #             nn.Sigmoid()  # To keep in (0,1)
# #         )

# #     def forward(self, imf):  # (imf = [bs,768])
# #         return self.net(imf)  # [bs,1]

# # class LoRALinear(nn.Module):
# #     def __init__(self, linear, r=4, scale=2.0):
# #         super().__init__()
# #         self.linear = linear  # frozen original linear
# #         self.r = r
# #         self.scale = scale

# #         self.A = nn.Parameter(torch.randn(r, linear.in_features) * 0.01)
# #         self.B = nn.Parameter(torch.zeros(linear.out_features, r))

# #     def forward(self, x):
# #         return self.linear(x) + self.scale * (x @ self.A.T @ self.B.T)

# # class DeltaLayerNorm(nn.Module):
# #     def __init__(self, norm):
# #         super().__init__()
# #         self.norm = norm  # frozen original
# #         self.delta_gamma = nn.Parameter(torch.zeros_like(norm.weight))
# #         self.delta_beta = nn.Parameter(torch.zeros_like(norm.bias))

# #     def forward(self, x):
# #         out = self.norm(x)
# #         return out * (1 + self.delta_gamma) + self.delta_beta

# # class ModifiedFFN(nn.Module):
# #     def __init__(self, linear):
# #         super().__init__()
# #         self.linear = linear
# #         self.parallel_weight = nn.Parameter(torch.zeros_like(linear.weight))
# #         self.parallel_bias = nn.Parameter(torch.zeros_like(linear.bias))
    
# #     def forward(self, x):
# #         return F.linear(x, self.linear.weight + self.parallel_weight, self.linear.bias + self.parallel_bias)



# class TextEncoder(nn.Module):
#     def __init__(self, clip_model):
#         super().__init__()
#         self.transformer = clip_model.transformer
#         self.positional_embedding = clip_model.positional_embedding
#         self.ln_final = clip_model.ln_final
#         self.text_projection = clip_model.text_projection
#         self.dtype = clip_model.dtype

#     def forward(self, prompts, tokenized_prompts):
#         x = prompts + self.positional_embedding.type(self.dtype)
#         x = x.permute(1, 0, 2)  # NLD -> LND
#         x = self.transformer(x)[1]
#         x = x.permute(1, 0, 2)  # LND -> NLD
#         x = self.ln_final(x).type(self.dtype)

#         # x.shape = [batch_size, n_ctx, transformer.width]
#         # take features from the eot embedding (eot_token is the highest number in each sequence)
#         x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)] @ self.text_projection

#         return x


# class LanguageGuidedAlignment(nn.Module):
#     def __init__(self, clip_model, classnames=["real", "synthetic"], args=None):
#         super().__init__()
#         n_cls = len(classnames)
#         n_ctx = args.num_context_embedding
#         ctx_init = args.init_context_embedding
#         dtype = clip_model.dtype
#         ctx_dim = clip_model.ln_final.weight.shape[0]

#         if ctx_init:
#             # use given words to initialize context vectors
#             ctx_init = ctx_init.replace("_", " ")
#             n_ctx = len(ctx_init.split(" "))
#             prompt = clip.tokenize(ctx_init)
#             with torch.no_grad():
#                 embedding = clip_model.token_embedding(prompt).type(dtype)
#             ctx_vectors = embedding[0, 1 : 1 + n_ctx, :]
#             prompt_prefix = ctx_init
#         else:
#             # random initialization
#             ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype)
#             nn.init.normal_(ctx_vectors, std=0.02)
#             prompt_prefix = " ".join(["X"] * n_ctx)

#         print(f'Initial context: "{prompt_prefix}"')
#         print(f"Number of context words (tokens): {n_ctx}")

#         self.ctx = nn.Parameter(ctx_vectors)

#         classnames = [name.replace("_", " ") for name in classnames]
#         name_lens = [len(_tokenizer.encode(name)) for name in classnames]
#         prompts = [prompt_prefix + " " + name + "." for name in classnames]

#         tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts])  # (n_cls, n_tkn)
#         with torch.no_grad():
#             embedding = clip_model.token_embedding(tokenized_prompts).type(dtype)

#         # These token vectors will be saved when in save_model(),
#         # but they should be ignored in load_model() as we want to use
#         # those computed using the current class names
#         self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
#         self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

#         self.n_cls = n_cls
#         self.n_ctx = n_ctx
#         self.tokenized_prompts = tokenized_prompts  # torch.Tensor
#         self.name_lens = name_lens
        
#         # patch-basaed enhancer in LGA
#         d_model = clip_model.ln_final.weight.shape[0]
#         d_ffn = d_model * 4
#         self.patch_basaed_enhancer = nn.MultiheadAttention(d_model, num_heads=12)
#         self.norm1 = nn.LayerNorm(d_model)
#         # FFN in patch-basaed enhancer
#         self.linear1 = nn.Linear(d_model, d_ffn)
#         self.activation = nn.ReLU()
#         self.linear2 = nn.Linear(d_ffn, d_model)
#         self.norm2 = nn.LayerNorm(d_model)
        
        

#     def forward_FFN(self, tgt):
#         tgt2 = self.linear2(self.activation(self.linear1(tgt)))
#         tgt = tgt + tgt2
#         tgt = self.norm2(tgt)
#         return tgt
    
#     def construct_prompts(self, ctx, prefix, suffix, label=None):
#         # dim0 is either batch_size (during training) or n_cls (during testing)
#         # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
#         # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
#         # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

#         if label is not None:
#             prefix = prefix[label]
#             suffix = suffix[label]

#         prompts = torch.cat(
#             [
#                 prefix,  # (dim0, 1, dim)
#                 ctx,     # (dim0, n_ctx, dim)
#                 suffix,  # (dim0, *, dim)
#             ],
#             dim=1,
#         )

#         return prompts

#     def forward(self, im_features, mask_forgery_patches):
#         prefix = self.token_prefix
#         suffix = self.token_suffix
#         ctx = self.ctx                     # (n_ctx, ctx_dim)

#         # patch-basaed enhancer
#         tgt = ctx[:, None].repeat_interleave(im_features.shape[0], dim=1) # [8,bs,768]
        

#         # mask_forgery_patches = torch.tensor(mask_forgery_patches).cuda() # [bs,256]
#         mask_forgery_patches = mask_forgery_patches.cuda() # [bs,256]
#         all_real = (mask_forgery_patches.sum(dim=1) == 0)  # [bs] [True, False, True, ...]
#         all_forged = (mask_forgery_patches.sum(dim=1) == mask_forgery_patches.shape[1])  # [bs] [True, False, True, ...]
#         tgt2 = torch.zeros_like(tgt) # [8,bs,768]

#         # for batch in range(tgt.shape[1]):
#         #     if all_real[batch] or all_forged[batch]:
#         #         tgt2[:,batch,:] = self.patch_basaed_enhancer(tgt[:,batch].unsqueeze(1), im_features[batch].unsqueeze(1), im_features[batch].unsqueeze(1))[0].squeeze(1) # MSA with Q=ctx, K,V=f_img (im_features = [bs,257,768])
            
#         #     else:
#         #         mask_batch = mask_forgery_patches[batch] # mix of 0s and 1s (partially manipulated) [256] suppose k 1s (forged patches)
#         #         # tgt_batch = tgt[:,batch][mask_batch] # [k, 768]
#         #         masked_im_features = torch.cat([im_features[batch,0].unsqueeze(0), im_features[batch,1:][mask_batch]], dim=0) # [257,768] (among these CLS is taken and k forged are taken, rest are zeros)

#         #         if masked_im_features.shape[0] > 1: # considering CLS token
#         #             tgt2_masked = self.patch_basaed_enhancer(tgt[:,batch].unsqueeze(1), masked_im_features.unsqueeze(1), masked_im_features.unsqueeze(1))[0] # MSA with Q=ctx, K,V=f_img for forged patches (output shape=[8,768])
#         #             tgt2[:,batch] = tgt2_masked.squeeze(1)


#         tgt2 = self.patch_basaed_enhancer(tgt, im_features.transpose(0, 1), im_features.transpose(0, 1))[0] # MSA with Q=ctx, K,V=f_img (im_features = [bs,257,768])
#         tgt = tgt + tgt2
#         tgt = self.norm1(tgt)
#         tgt = self.forward_FFN(tgt)

#         ctx_shifted = tgt.transpose(0, 1) # [32,8,768]
        
#         # Use instance-conditioned context tokens for all classes
#         prompts = []
#         for ctx_shifted_i in ctx_shifted:
#             ctx_i = ctx_shifted_i.unsqueeze(0).expand(self.n_cls, -1, -1) # ctx_shifted_i = [1,8,768], ctx_i = [2,8,768] (2 classes)
#             pts_i = self.construct_prompts(ctx_i, prefix, suffix)  # (n_cls, n_tkn, ctx_dim) [2,77,768]
#             prompts.append(pts_i)
#         prompts = torch.stack(prompts) # [bs,2,77,768]
        
#         return prompts


# class CLIPModel(nn.Module):
#     def __init__(self, name, args=None):
#         super(CLIPModel, self).__init__()
        
#         # init backbone with forgery-aware adapter
#         self.clip_model = clip.load(name, device="cpu", args=args)[0] # self.preprecess will not be used during training, which is handled in Dataset class 
#         # init language guided alignment
#         self.language_guided_alignment = LanguageGuidedAlignment(self.clip_model, classnames=["real", "fake"], args=args)
        
#         self.tokenized_prompts = self.language_guided_alignment.tokenized_prompts
#         self.image_encoder = self.clip_model.visual
#         self.text_encoder = TextEncoder(self.clip_model)
#         self.logit_scale = self.clip_model.logit_scale
#         self.dtype = self.clip_model.dtype
#         self.num_classes = args.num_classes
#         # self.alpha = LogitScaling() # removed for fatfZS
#         # self.alpha = nn.Parameter(torch.tensor(0.5)) # added

#         # text-guided interactor in LGA
#         d_model = self.clip_model.ln_final.weight.shape[0]
#         d_ffn = d_model * 4
#         self.text_guided_interactor = nn.MultiheadAttention(d_model, num_heads=12)
#         self.norm1 = nn.LayerNorm(d_model)
#         # self.norm1 = DeltaLayerNorm(self.norm1) # ADDED
#         # FFN in text-guided interactor
#         self.linear1 = nn.Linear(d_model, d_ffn)
#         # self.linear1 = LoRALinear(self.linear1, r=4) # ADDED
#         # self.linear1 = ModifiedFFN(self.linear1) # ADDED
#         self.activation = nn.ReLU()
#         self.linear2 = nn.Linear(d_ffn, d_model)
#         # self.linear2 = LoRALinear(self.linear2, r=4) # ADDED
#         # self.linear2 = ModifiedFFN(self.linear2) # ADDED
#         self.norm2 = nn.LayerNorm(d_model)
#         # self.norm2 = DeltaLayerNorm(self.norm2) # ADDED

#     def forward_FFN(self, tgt):
#         tgt2 = self.linear2(self.activation(self.linear1(tgt)))
#         tgt = tgt + tgt2
#         tgt = self.norm2(tgt)
#         return tgt

#     def forward(self, image, mask_forgery_patches=None):
#         if mask_forgery_patches is None:
#             mask_forgery_patches = torch.ones((image.shape[0], 256), dtype=torch.int64) # [bs,256] # modified (was numpy)

#         # alpha = self.alpha # added # removed for fatfZS
#         # weight = torch.sigmoid(self.alpha) # added
#         tokenized_prompts = self.tokenized_prompts
#         logit_scale = self.logit_scale.exp()

#         image_features = self.image_encoder(image.type(self.dtype), return_full=True) # [bs,257,768]
#         image_features_nrom = image_features / image_features.norm(dim=-1, keepdim=True)

#         prompts = self.language_guided_alignment(image_features, mask_forgery_patches) # [bs,2,77,768]
        
#         # Eq.(1)
#         logits = []
#         text_feature_list = []
#         for pts_i, imf_i in zip(prompts, image_features_nrom): # pts_i = [2,77,768], imf_i = [257,786] (each ctx and image patch features from each batch)
#             text_features = self.text_encoder(pts_i, tokenized_prompts) # [2,768]
#             text_feature_list.append(text_features)
#             text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
#             l_i = logit_scale * imf_i[0] @ text_features_norm.t() # clip like logits = imf_feature[cls_token].txt_features = [2] logits
#             logits.append(l_i)
#         logits = torch.stack(logits) # [bs,2]

#         # Eq.(9)
#         # text-guided interactor
#         text_features = torch.stack(text_feature_list, dim=1) # [2,bs,768] without normalization
#         tgt = image_features[:, 1:].transpose(0, 1) # [256,bs,768] (only image patch features without the CLS token)

#         # mask_forgery_patches = torch.tensor(mask_forgery_patches).cuda() # [bs,256]
#         mask_forgery_patches = mask_forgery_patches.cuda() # [bs,256]
#         all_real = (mask_forgery_patches.sum(dim=1) == 0)  # [bs] [True, False, True, ...]
#         all_forged = (mask_forgery_patches.sum(dim=1) == mask_forgery_patches.shape[1])  # [bs] [True, False, True, ...]
#         tgt2 = torch.zeros_like(tgt)
#         attn_maps_lst = []

#         # for batch in range(tgt.shape[1]):
#         #     if all_real[batch] or all_forged[batch]:
#         #         # breakpoint()
#         #         attn_output, attn_map = self.text_guided_interactor(tgt[:,batch].unsqueeze(1), text_features[:,batch].unsqueeze(1), text_features[:,batch].unsqueeze(1))
#         #         tgt2[:,batch] = attn_output.squeeze(1) # MSA with Q=image_patch_features, K,V=text_features shape=[256,768] same as Q
#         #         attn_maps_lst.append(attn_map)
            
#         #     else:
#         #         # breakpoint()
#         #         mask_batch = mask_forgery_patches[batch] # mix of 0s and 1s (partially manipulated) [256] suppose k 1s (forged patches)
#         #         tgt_batch = tgt[:,batch][mask_batch] # [256, 768] (k are activated)

#         #         if tgt_batch.shape[0] > 0:
#         #             attn_output_masked, attn_map = self.text_guided_interactor(tgt_batch.unsqueeze(1), text_features[:,batch].unsqueeze(1), text_features[:,batch].unsqueeze(1))
#         #             tgt2_masked = attn_output_masked # MSA with Q=image_patch_features for forged patches, K,V=text_features shape=[k,1,768]
#         #             tgt2[:,batch][mask_batch] = tgt2_masked.squeeze(1) # fill the forged positions, rest are zeros
#         #             attn_maps_lst.append(attn_map)

#         tgt2 = self.text_guided_interactor(tgt, text_features, text_features)[0] # MSA with Q=image_patch_features, K,V=text_features
#         # breakpoint()
#         # attn_maps_lst = torch.stack(attn_maps_lst) # [bs,1,256,2]
#         tgt = tgt + tgt2
#         tgt = self.norm1(tgt)
#         tgt = self.forward_FFN(tgt)
#         # breakpoint()

#         num_forged_patches = mask_forgery_patches.sum(dim=-1, keepdim=True).clamp(min=1) # [bs,1] if sum=0, set it to 1 
#         # aug_image_features = torch.where(all_real.unsqueeze(-1) | all_forged.unsqueeze(-1), tgt.transpose(0, 1).mean(dim=1),  # Use full mean for all-real or all-forged cases
#         # (tgt * mask_forgery_patches.T.unsqueeze(-1)).sum(dim=0) / num_forged_patches)  # Use only forged patches

#         aug_image_features = tgt.transpose(0, 1).mean(dim=1) # [bs,768] (mean across patch features for each image in each batch)
#         # aug_image_features = tgt.transpose(0, 1) # [bs,256,768] # Modified
#         image_patch_features = tgt.transpose(0, 1) # [bs,256,768] # Modified
#         image_patch_features = image_patch_features / image_patch_features.norm(dim=-1, keepdim=True)
#         # breakpoint()
#         aug_image_features = aug_image_features / aug_image_features.norm(dim=-1, keepdim=True)
#         text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
#         aug_logits = []
#         for pts_i, imf_i in zip(aug_image_features, text_features_norm.transpose(0, 1)):
#             aug_logits.append(logit_scale * pts_i @ imf_i.t()) # logits (similarity txt_features with mean of image patch features) # (now = [256,2], earlier = [2])
#         aug_logits = torch.stack(aug_logits) # [bs,2] (now = [bs,256,2])

#         # ADDED
#         patch_logits = []
#         for p_i, img_i in zip(image_patch_features, text_features_norm.transpose(0, 1)):
#             patch_logits.append(logit_scale * p_i @ img_i.t()) # logits (similarity txt_features with mean of image patch features) # (now = [256,2], earlier = [2])
#         patch_logits = torch.stack(patch_logits) # [bs,2] (now = [bs,256,2])
#         #===================
        
#         # return logits + aug_logits, attn_maps_lst
#         # return logits + aug_logits, image_features_nrom
#         # return weight * logits + (1 - weight) * aug_logits, attn_maps_lst
#         # return aug_logits, attn_maps_lst
#         # return logits, attn_maps_lst
#         # return aug_logits, attn_maps_lst
#         # return [logits, aug_logits], attn_maps_lst, image_features

#         # alpha1 = alpha(image_features[:,0,:]) # removed for fatfZS
#         return logits + aug_logits, image_features_nrom, patch_logits #alpha1 * 
#         # return logits + alpha1 * aug_logits, image_features_nrom
#         # return logits + alpha1 * aug_logits, attn_maps_lst
#         # return logits + aug_logits, image_features_nrom

import torch
import torch.nn as nn
import numpy as np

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

        for batch in range(tgt.shape[1]):
            if all_real[batch] or all_forged[batch]:
                tgt2[:,batch,:] = self.patch_basaed_enhancer(tgt[:,batch].unsqueeze(1), im_features[batch].unsqueeze(1), im_features[batch].unsqueeze(1))[0].squeeze(1) # MSA with Q=ctx, K,V=f_img (im_features = [bs,257,768])
            
            else:
                mask_batch = mask_forgery_patches[batch] # mix of 0s and 1s (partially manipulated) [256] suppose k 1s (forged patches)
                # tgt_batch = tgt[:,batch][mask_batch] # [k, 768]
                masked_im_features = torch.cat([im_features[batch,0].unsqueeze(0), im_features[batch,1:][mask_batch]], dim=0) # [257,768] (among these CLS is taken and k forged are taken, rest are zeros)
                # breakpoint()

                if masked_im_features.shape[0] > 1: # considering CLS token
                    tgt2_masked = self.patch_basaed_enhancer(tgt[:,batch].unsqueeze(1), masked_im_features.unsqueeze(1), masked_im_features.unsqueeze(1))[0] # MSA with Q=ctx, K,V=f_img for forged patches (output shape=[8,768])
                    tgt2[:,batch] = tgt2_masked.squeeze(1)


        # tgt2 = self.patch_basaed_enhancer(tgt, im_features.transpose(0, 1), im_features.transpose(0, 1))[0] # MSA with Q=ctx, K,V=f_img (im_features = [bs,257,768])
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
        self.alpha = LogitScaling() # added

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

    def forward_FFN(self, tgt):
        tgt2 = self.linear2(self.activation(self.linear1(tgt)))
        tgt = tgt + tgt2
        tgt = self.norm2(tgt)
        return tgt

    def forward(self, image, mask_forgery_patches=None):
        if mask_forgery_patches is None:
            mask_forgery_patches = torch.ones((image.shape[0], 256), dtype=torch.int64) # [bs,256] # modified (was numpy)

        alpha = self.alpha # added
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

        for batch in range(tgt.shape[1]):
            if all_real[batch] or all_forged[batch]:
                # breakpoint()
                attn_output, attn_map = self.text_guided_interactor(tgt[:,batch].unsqueeze(1), text_features[:,batch].unsqueeze(1), text_features[:,batch].unsqueeze(1))
                tgt2[:,batch] = attn_output.squeeze(1) # MSA with Q=image_patch_features, K,V=text_features shape=[256,768] same as Q
                attn_maps_lst.append(attn_map)
            
            else:
                # breakpoint()
                mask_batch = mask_forgery_patches[batch] # mix of 0s and 1s (partially manipulated) [256] suppose k 1s (forged patches)
                tgt_batch = tgt[:,batch][mask_batch] # [256, 768] (k are activated)
                # breakpoint()
                if tgt_batch.shape[0] > 0:
                    attn_output_masked, attn_map = self.text_guided_interactor(tgt_batch.unsqueeze(1), text_features[:,batch].unsqueeze(1), text_features[:,batch].unsqueeze(1))
                    tgt2_masked = attn_output_masked # MSA with Q=image_patch_features for forged patches, K,V=text_features shape=[k,1,768]
                    tgt2[:,batch][mask_batch] = tgt2_masked.squeeze(1) # fill the forged positions, rest are zeros
                    attn_maps_lst.append(attn_map)

        # tgt2 = self.text_guided_interactor(tgt, text_features, text_features)[0] # MSA with Q=image_patch_features, K,V=text_features
        # breakpoint()
        attn_maps_lst = torch.stack(attn_maps_lst) # [bs,1,256,2]
        tgt = tgt + tgt2
        tgt = self.norm1(tgt)
        tgt = self.forward_FFN(tgt)
        # breakpoint()

        num_forged_patches = mask_forgery_patches.sum(dim=-1, keepdim=True).clamp(min=1) # [bs,1] if sum=0, set it to 1 
        aug_image_features = torch.where(all_real.unsqueeze(-1) | all_forged.unsqueeze(-1), tgt.transpose(0, 1).mean(dim=1),  # Use full mean for all-real or all-forged cases
        (tgt * mask_forgery_patches.T.unsqueeze(-1)).sum(dim=0) / num_forged_patches)  # Use only forged patches

        # aug_image_features = tgt.transpose(0, 1).mean(dim=1) # [bs,768] (mean across patch features for each image in each batch)
        # aug_image_features = tgt.transpose(0, 1) # [bs,256,768] # Modified
        aug_image_features = aug_image_features / aug_image_features.norm(dim=-1, keepdim=True)
        text_features_norm = text_features / text_features.norm(dim=-1, keepdim=True)
        aug_logits = []
        for pts_i, imf_i in zip(aug_image_features, text_features_norm.transpose(0, 1)):
            aug_logits.append(logit_scale * pts_i @ imf_i.t()) # logits (similarity txt_features with mean of image patch features) # (now = [256,2], earlier = [2])
        aug_logits = torch.stack(aug_logits) # [bs,2] (now = [bs,256,2])
        
        # return logits + aug_logits, attn_maps_lst
        # return aug_logits, attn_maps_lst
        # return logits, attn_maps_lst
        # return aug_logits, attn_maps_lst
        # return [logits, aug_logits], attn_maps_lst, image_features
        alpha1 = alpha(image_features[:,0,:])
        return logits + alpha1 * aug_logits, attn_maps_lst
