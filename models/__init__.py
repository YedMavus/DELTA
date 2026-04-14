# from .clip_models_old_w_attn import CLIPModel
# from .clip_models_FatF_abl import CLIPModel
# from .clip_models import CLIPModel
# from .clip_models_final_model_ablations import CLIPModel
# from .clip_models_copy import CLIPModel
# from .clip_models_final_model import CLIPModel
from .clip_models import CLIPModel
VALID_NAMES = [
    'CLIP:ViT-B/32', 
    'CLIP:ViT-B/16', 
    'CLIP:ViT-L/14', 
]

def build_model(args):
    if args.backbone.startswith("CLIP:"):
        assert args.backbone in VALID_NAMES
        return CLIPModel(args.backbone[5:], args)
    else:
        raise NotImplementedError