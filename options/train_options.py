import argparse
from .get_opt import get_opt
from os.path import join as pjoin
import os

class TrainOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        self.initialized = False

    def initialize(self):
        # base set
        self.parser.add_argument('--name', type=str, default="Test", help='Name of this trial')
        self.parser.add_argument('--dataset_name', type=str, default='t2m', help='Dataset Name')
        self.parser.add_argument('--feat_bias', type=float, default=5, help='Scales for global motion features and foot contact')
        self.parser.add_argument('--checkpoints_dir', type=str, default='./checkpoints', help='models are saved here')
        self.parser.add_argument('--log_every', type=int, default=500, help='Frequency of printing training progress (by iteration)')
        self.parser.add_argument('--save_interval', type=int, default=1000, help='Frequency of saving models (by iteration)')
        self.parser.add_argument('--textschoice', type=str, default=["EN","ZN","EN_ZN"][0], help='Frequency of evaluateing and saving models (by iteration)') 
        self.parser.add_argument('--hyperchoice', type=str, default=["Ball","Lorentz"][1], help='Frequency of evaluateing and saving models (by iteration)') 
        self.parser.add_argument(
            '--hbsa_geometry',
            type=str,
            default='hyperbolic',
            choices=['hyperbolic', 'euclidean'],
            help=(
                'Geometry used by CTFHMV20HybridHGCNOT. hyperbolic '
                'reproduces HBSA-H; euclidean selects the matched HBSA-E '
                'ablation while retaining topology, Sinkhorn OT and fusion.'
            ),
        )
        self.parser.add_argument('--bodychoice', type=str, default=["Whole","BodyPart","FinePart"][-1], help='Frequency of evaluateing and saving models (by iteration)') 
        self.parser.add_argument(
            "--text_encoder_type",
            default="xlm",
            choices=["clip", "xlm", "xlm_original"],
            help=(
                "clip: frozen CLIP; xlm: frozen stage-1 XLM student; "
                "xlm_original: frozen original XLM-R without stage-1 weights"
            ),
        )
        self.parser.add_argument(
            "--clip_version",
            default="ViT-B/32",
            choices=["ViT-B/32", "ViT-B/16", "ViT-L/14", "ViT-L/14@336px"],
            help="Frozen OpenAI CLIP backbone used when text_encoder_type=clip",
        )
        self.parser.add_argument(
            "--clip_model_path",
            default=None,
            help=(
                "Optional local OpenAI CLIP .pt file. When provided, load this "
                "file instead of resolving/downloading clip_version from a user cache."
            ),
        )
        self.parser.add_argument("--xlm_ckpt_path", type=str, default=None, help='Path to XLM student checkpoint (stage-1 output). If None, uses default in unet.py')
        self.parser.add_argument("--xlm_model_name", type=str, default="xlm-roberta-base")
        self.parser.add_argument(
            "--xlm_model_path",
            type=str,
            default="ckpt/models--xlm-roberta-base",
            help="Local Hugging Face cache containing the original XLM-R model",
        )
        self.parser.add_argument("--xlm_max_length", type=int, default=64)

        self.parser.add_argument('--ModelName', type=str, default=["DDPM","FLOW"][0], help='Frequency of evaluateing and saving models (by iteration)') 
        self.parser.add_argument('--TextEncodeWay', type=str, default=["CLIP","HGAT","HGCN","HNNHGCN","HNNLGCN","GAT"][0], help='num_layers of transformer')
        self.parser.add_argument('--no_eff', default=["Cross","linear","Dual","DSL",
                                                      "CTF","ShareCTF","ShareGateCTF",
                                                      "GateCTF","ResCTF","ResSoftCTF",
                                                      "EResSoftCTF","MoECTFAttn","LCTF",
                                                      "LCTFNew","CTFADD","CTFConcat",
                                                      "CTFHM","CTFHMV1","CTFHMV2",
                                                      "CTFHMV3","CTFHMV4","CTFHMV5",
                                                      "CTFHMV6","CTFHMV7","CTFHMV8",
                                                      "CTFHMV9","CTFHMV10","CTFHMV11",
                                                      "CTFHMV12","CTFHMV13","CTFHMV11Hybrid",
                                                      "CTFHMV11HybridGCN","CTFHMV19HybridHGCN",
                                                      "CTFHMV20HybridHGCNOT","CTFHMV21","CTFHMV22",
                                                      "CTFHMV20HybridHGCNOTAddition",
                                                      "CTFHMV20HybridHGCNOTConcat",
                                                      "CTFHMV20HybridHGCNOTFIDV1",
                                                      "CTFHMV20HybridHGCNOTFIDV2",
                                                      "CTFHMV20HybridHGCNOTFIDV3",
                                                      "CTFHMV20HybridHGCNOTFIDV4",
                                                      "CTFHMV20HybridHGCNOTFIDV5",
                                                      "CTFHMV20HybridHGCNOTFIDV6",
                                                      "CTFHMV20HybridHGCNOTFIDV7",
                                                      "CTFHMV20HybridHGCNOTFIDV8",
                                                      "CTFHMV20HybridHGCNOTFIDV9",
                                                      "CTFHMV20HybridHGCNOTFIDV10",
                                                      "CTFHMV20HybridHGCNOTFIDV11",
                                                      "CTFHMV20HybridHGCNOTFIDV12",
                                                      "CTFHMV20HybridHGCNOTFIDV13",
                                                      "CTFHMV20HybridHGCNOTFIDV14",
                                                      "CTFHMV20HybridHGCNOTFIDV15",
                                                      "CTFHMV20HybridHGCNOTFIDV16",
                                                      "CTFHMV20HybridHGCNOTFIDV17",
                                                      "CTFHMV20HybridHGCNOTFIDV18",
                                                      "CTFHMV20HybridHGCNOTFIDV19",
                                                      "CTFHMV20HybridHGCNOTFIDV20",
                                                      "CTFHMV20HybridHGCNOTFIDV21",
                                                      "CTFHMV20HybridHGCNOTFIDV22",
                                                      "CTFHMV20HybridHGCNOTFIDV23",
                                                      "CTFHMV20HybridHGCNOTFIDV24",
                                                      "CTFHMV20HybridHGCNOTFIDV25",
                                                      "CTFHMV20HybridHGCNOTFIDV26",
                                                      "CTFHMV20HybridHGCNOTFIDV27",
                                                      "CTFHMV20HybridHGCNOTFIDV28",
                                                      "CTFHMV20HybridHGCNOTFIDV29",
                                                      "CTFHMV20HybridHGCNOTFIDV30",
                                                      "CTFHMV20HybridHGCNOTFIDV31",
                                                      "CTFHMV20HybridHGCNOTFIDV32",
                                                      "CTFHMV20HybridHGCNOTFIDV33",
                                                      "CTFHMV20HybridHGCNOTFIDV34",
                                                      "CTFHMV20HybridHGCNOTFIDV35",
                                                      "CTFHMV20HybridHGCNOTFIDV36",
                                                      "CTFHMV20HybridHGCNOTFIDV37",
                                                      "CTFHMV20HybridHGCNOTFIDV38",
                                                      "CTFHMV20HybridHGCNOTFIDV39",
                                                      "CTFHMV20HybridHGCNOTFIDV40",
                                                      "CTFHMV20HybridHGCNOTFIDV41",
                                                      "CTFHMV20HybridHGCNOTFIDV42",
                                                      "CTFHMV20HybridHGCNOTFIDV43",
                                                      "CTFHMV20HybridHGCNOTFIDV44",
                                                      "CTFHMV20HybridHGCNOTFIDV45",
                                                      "CTFHMV20HybridHGCNOTFIDV46",
                                                      "CTFHMV20HybridHGCNOTFIDV47",
                                                      "CTFHMV20HybridHGCNOTFIDV48",
                                                      "CTFHMV20HybridHGCNOTFIDV49",
                                                      "CTFHMV20HybridHGCNOTFIDV50",
                                                      "CTFHMV23"
                                                      ][-1], help='whether use efficient linear attention')

        # network hyperparams
        self.parser.add_argument('--num_layers', type=int, default=4, help='num_layers of transformer')
        self.parser.add_argument('--latent_dim', type=int, default=[176,352,384][1], help='latent_dim of transformer')
        self.parser.add_argument('--text_latent_dim', type=int, default=256, help='latent_dim of text embeding')
        self.parser.add_argument('--time_dim', type=int, default=[176,352,384][1], help='latent_dim of timesteps')
        self.parser.add_argument('--base_dim', type=int, default=[176,352,384][1], help='Dimension of Unet base channel')
        self.parser.add_argument('--dim_mults', type=int, default=[1,1,1,1], nargs='+', help='Unet channel multipliers.')
        self.parser.add_argument('--no_adagn', action='store_true', help='whether use adagn block')
        self.parser.add_argument('--diffusion_steps', type=int, default=1000, help='diffusion_steps of transformer')
        self.parser.add_argument('--prediction_type', type=str, default='sample', help='diffusion_steps of transformer')
        self.parser.add_argument('--origin_pose', type=int, default=263, help='the name of diffuser (e.g. EDM, DPMPP)')

        #MeanFlow
        self.parser.add_argument("--tr_sampler", default="v1", type=str, choices=["v0", "v1"], help="Joint (t, r) sampler version.")
        self.parser.add_argument("--ratio", default=0.75, type=float, help="Probability of sampling r (or h) DIFFERENT from t")  
        self.parser.add_argument("--P_mean_t", default=-0.6, type=float, help="P_mean_t of lognormal sampler.")
        self.parser.add_argument("--P_std_t", default=1.6, type=float, help="P_std_t of lognormal sampler.")
        self.parser.add_argument("--P_mean_r", default=-4.0, type=float, help="P_mean_r of lognormal sampler.")
        self.parser.add_argument("--P_std_r", default=1.6, type=float, help="P_std_r of lognormal sampler.")
        self.parser.add_argument("--norm_p", default=0.75, type=float, help="Norm power for adaptive weight.")
        self.parser.add_argument("--norm_eps", default=1e-3, type=float, help="Small constant for adaptive weight division.")
        # train hyperparams
        self.parser.add_argument('--seed',  type=int, default=0, help='seed for train')
        self.parser.add_argument('--num_train_steps', type=int, default=50_000, help='Number of training iterations')
        self.parser.add_argument('--lr', type=float, default=2e-4, help='Learning rate')
        self.parser.add_argument("--decay_rate", default=0.9, type=float, help="the decay rate of lr (0-1 default 0.9)")
        self.parser.add_argument("--update_lr_steps", default=5_000, type=int, help="")
        self.parser.add_argument("--cond_mask_prob", default=0.1, type=float,
                       help="The probability of masking the condition during training."
                            " For classifier-free guidance learning.")
        self.parser.add_argument('--clip_grad_norm', type=float, default=1, help='Gradient clip')
        self.parser.add_argument('--weight_decay', type=float, default=1e-2, help='Learning rate weight_decay')
        self.parser.add_argument('--batch_size', type=int, default=1, help='Batch size per GPU')
        self.parser.add_argument("--beta_schedule", default='linear', type=str, help="Types of beta in diffusion (e.g. linear, cosine)")
        self.parser.add_argument('--detect_anomaly', action='store_true', help='Enable torch autograd anomaly detection for debugging')
        
        # continue training
        self.parser.add_argument('--is_continue', action="store_true", help='Is this trail continued from previous trail?')
        self.parser.add_argument('--continue_ckpt', type=str, default="latest.tar", help='previous trail to continue')
        self.parser.add_argument("--opt_path", type=str, default='',help='option file path for loading model')

        
        
        # EMA params
        self.parser.add_argument(
        "--model-ema", action="store_true", help="enable tracking Exponential Moving Average of model parameters"
        )
        self.parser.add_argument(
            "--model-ema-steps",
            type=int,
            default=32,
            help="the number of iterations that controls how often to update the EMA model (default: 32)",
        )
        self.parser.add_argument(
            "--model-ema-decay",
            type=float,
            default=0.9999,
            help="decay factor for Exponential Moving Average of model parameters (default: 0.99988)",
        )

        # best loss checkpoint
        self.parser.add_argument('--save_best_loss', action='store_true', default=True, help='Save a separate checkpoint with the lowest training loss (best_loss.tar)')
        
        self.initialized = True
       
    def parse(self,accelerator):
        if not self.initialized:
            self.initialize()

        self.opt = self.parser.parse_args()
        
        if self.opt.is_continue:
            assert self.opt.opt_path.endswith('.txt')

            # ``get_opt`` intentionally preserves attributes that already
            # exist on the supplied Namespace.  Passing the parser Namespace
            # here therefore kept every parser default (dataset=t2m,
            # name=Test, batch_size=1, ...), instead of restoring the saved
            # training configuration.  Load into an empty Namespace so a
            # resumed model is rebuilt exactly as it was for the checkpoint.
            opt_path = self.opt.opt_path
            continue_ckpt = self.opt.continue_ckpt
            self.opt = argparse.Namespace()
            get_opt(self.opt, opt_path)
            self.opt.opt_path = opt_path
            self.opt.continue_ckpt = continue_ckpt
            self.opt.is_train = True
            self.opt.is_continue=True
        elif accelerator.is_main_process:
            args = vars(self.opt)
            accelerator.print('------------ Options -------------')
            for k, v in sorted(args.items()):
                accelerator.print('%s: %s' % (str(k), str(v)))
            accelerator.print('-------------- End ----------------')
            # save to the disk
            expr_dir = pjoin(self.opt.checkpoints_dir, self.opt.dataset_name, self.opt.name)
            os.makedirs(expr_dir,exist_ok=True)
            file_name = pjoin(expr_dir, 'opt.txt')
            with open(file_name, 'wt') as opt_file:
                opt_file.write('------------ Options -------------\n')
                for k, v in sorted(args.items()):
                    if k =='opt_path':
                        continue
                    opt_file.write('%s: %s\n' % (str(k), str(v)))
                opt_file.write('-------------- End ----------------\n')
                

        if self.opt.dataset_name == 't2m' or self.opt.dataset_name == 'humanml':
            self.opt.joints_num = 22
            self.opt.dim_pose = 263 if self.opt.bodychoice.lower()=="whole" else self.opt.latent_dim
            self.opt.origin_pose=263
            self.opt.max_motion_length = 196
            self.opt.radius = 4
            self.opt.fps = 20
        elif self.opt.dataset_name == 'kit':
            self.opt.joints_num = 21
            self.opt.dim_pose = 251 if self.opt.bodychoice.lower()=="whole" else self.opt.latent_dim
            self.opt.origin_pose=251
            self.opt.max_motion_length = 196
            self.opt.radius = 240 * 8
            self.opt.fps = 12.5
        else:
            raise KeyError('Dataset not recognized')

        self.opt.device = accelerator.device
        self.opt.is_train = True
        return self.opt

        
