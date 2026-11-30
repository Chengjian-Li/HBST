

from .unet import T2MUnet
from .unetflow import T2MUnetFlow


__all__ = ['T2MUnet']

def build_models(opt):
    print('\nInitializing model ...' )
    if opt.ModelName=="DDPM":
        model = T2MUnet(
            opt,
            input_feats=opt.dim_pose, 
            text_latent_dim=opt.text_latent_dim,
            base_dim = opt.base_dim,
            dim_mults = opt.dim_mults,
            time_dim=opt.time_dim,
            adagn = not opt.no_adagn,
            zero = True,
            no_eff = opt.no_eff,
            cond_mask_prob = getattr(opt, 'cond_mask_prob', 0.),
            # Old opt.txt files predate the configurable CLIP backbone and
            # must continue to reconstruct the original ViT-B/32 model.
            clip_version = getattr(opt, 'clip_version', 'ViT-B/32')
            )
    elif opt.ModelName=="FLOW":
        model = T2MUnetFlow(
            opt,
            input_feats=opt.dim_pose, 
            text_latent_dim=opt.text_latent_dim,
            base_dim = opt.base_dim,
            dim_mults = opt.dim_mults,
            time_dim=opt.time_dim,
            adagn = not opt.no_adagn,
            zero = True,
            no_eff = opt.no_eff,
            cond_mask_prob = getattr(opt, 'cond_mask_prob', 0.)
            )

    return model

