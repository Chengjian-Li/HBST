import argparse
from .get_opt import get_opt
import yaml

class TestOptions():
    def __init__(self):
        self.parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        self.initialize()

    def initialize(self):
        self.parser.add_argument("--opt_path", type=str, default='./checkpoints/t2m/FBIM_ZN/opt.txt',help='option file path for loading model')
        self.parser.add_argument("--gpu_id", type=int, default=0, help='GPU id')

        # evaluator
        self.parser.add_argument("--evaluator_dir", type=str, default='./data/pretrained_models', help='Directory path where save T2M evaluator\'s checkpoints')
        self.parser.add_argument("--eval_meta_dir", type=str, default='./data', help='Directory path where save T2M evaluator\'s normalization data.')
        self.parser.add_argument("--glove_dir",type=str,default='./data/glove', help='Directory path where save glove')
        self.parser.add_argument(
            "--evaluator_text_encoder_type",
            type=str,
            default='auto',
            choices=['auto', 'bigru', 'xlm', 'zh_bigru'],
            help='Text encoder used by evaluator',
        )
        self.parser.add_argument("--evaluator_xlm_ckpt_path", type=str, default=None, help='Optional stage-1 XLM checkpoint for constructing an XLM evaluator')
        self.parser.add_argument("--evaluator_xlm_model_name", type=str, default='xlm-roberta-base', help='HF model name for XLM evaluator')
        self.parser.add_argument("--evaluator_xlm_model_path", type=str, default='ckpt/models--xlm-roberta-base', help='Local HF snapshot dir for XLM evaluator')
        self.parser.add_argument("--evaluator_xlm_max_length", type=int, default=64, help='Max token length for XLM evaluator')
        self.parser.add_argument("--evaluator_freeze_xlm", action="store_true", default=True, help='Freeze XLM backbone in evaluator')
        
        # inference
        self.parser.add_argument("--num_inference_steps", type=int, default=10, help='Number of iterative denoising steps during inference.')
        self.parser.add_argument("--which_ckpt", type=str, default='best_loss', help='name of checkpoint to load')
        self.parser.add_argument("--diffuser_name", type=str, default='dpmsolver', help='sampler\'s scheduler class name in the diffuser library')
        self.parser.add_argument("--no_ema", action="store_true", help='Where use EMA model in inference')
        self.parser.add_argument("--best_loss", action="store_true", help='Use the best-loss checkpoint (best_loss.tar) instead of the default latest.tar')
        self.parser.add_argument("--no_fp16", default=True, help='Whether use FP16 in inference')
        self.parser.add_argument("--xlm_ckpt_path", type=str, default=None, help='Path to XLM student checkpoint. If None, uses the path saved in opt.txt or unet.py default')
        self.parser.add_argument(
            "--no_eff_override",
            type=str,
            default=None,
            help=(
                "Evaluation-only cross-attention override. This permits a "
                "state-dict-compatible attention variant to reuse an existing "
                "Stage-2 checkpoint without editing its saved opt.txt."
            ),
        )

        # evaluation
        self.parser.add_argument("--replication_times", type=int, default=20, help='Number of generation rounds for each text description')
        self.parser.add_argument('--batch_size', type=int, default=32, help='Batch size for eval')
        self.parser.add_argument('--diversity_times', type=int, default=300, help='')
        self.parser.add_argument('--mm_num_samples', type=int, default=100, help='Number of samples for evaluating multimodality')
        self.parser.add_argument('--mm_num_repeats', type=int, default=30, help='Number of generation rounds for each text description when evaluating multimodality')
        self.parser.add_argument('--mm_num_times', type=int, default=10, help='')
        self.parser.add_argument("--eval_textschoice", type=str, default='model', choices=['model', 'EN', 'ZN', 'EN_ZN'], help='Text split used by the evaluation dataset. Use EN_ZN for paired Chinese generation with English evaluator text.')
        self.parser.add_argument("--generation_caption_lang", type=str, default='auto', choices=['auto', 'en', 'zh'], help='Caption language used to generate motions when eval_textschoice is EN_ZN.')
        self.parser.add_argument("--evaluator_caption_lang", type=str, default='auto', choices=['auto', 'en', 'zh'], help='Caption language consumed by the evaluator when eval_textschoice is EN_ZN.')
        self.parser.add_argument("--eval_tag", type=str, default='', help='Suffix added to the evaluation log file name.')

    def parse(self):
        # load evaluation options
        self.opt = self.parser.parse_args()
        opt_dict = vars(self.opt)

        # load the model options of T2m evaluator
        with open('./config/evaluator.yaml', 'r') as yaml_file:
            yaml_config = yaml.safe_load(yaml_file)
        opt_dict.update(yaml_config)

        # load the training options of the selected checkpoint
        get_opt(self.opt, self.opt.opt_path)
        if self.opt.no_eff_override:
            self.opt.no_eff = self.opt.no_eff_override
       
        return self.opt
    

#最原始的
# import argparse
# from .get_opt import get_opt
# import yaml

# class TestOptions():
#     def __init__(self):
#         self.parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
#         self.initialize()

#     def initialize(self):
#         self.parser.add_argument("--opt_path", type=str, default='./checkpoints/t2m/t2m_condunet1dHGATwLastLogLearnablec1_new_HTMG_Residual/opt.txt',help='option file path for loading model')
#         self.parser.add_argument("--gpu_id", type=int, default=1, help='GPU id')

#         # evaluator
#         self.parser.add_argument("--evaluator_dir", type=str, default='./data/pretrained_models', help='Directory path where save T2M evaluator\'s checkpoints')
#         self.parser.add_argument("--eval_meta_dir", type=str, default='./data', help='Directory path where save T2M evaluator\'s normalization data.')
#         self.parser.add_argument("--glove_dir",type=str,default='./data/glove', help='Directory path where save glove')
        
#         # inference
#         self.parser.add_argument("--num_inference_steps", type=int, default=10, help='Number of iterative denoising steps during inference.')
#         self.parser.add_argument("--which_ckpt", type=str, default='latest', help='name of checkpoint to load')
#         self.parser.add_argument("--diffuser_name", type=str, default='dpmsolver', help='sampler\'s scheduler class name in the diffuser library')
#         self.parser.add_argument("--no_ema", action="store_true", help='Where use EMA model in inference')
#         self.parser.add_argument("--no_fp16", default=True, help='Whether use FP16 in inference')
        
#         # evaluation
#         self.parser.add_argument("--replication_times", type=int, default=20, help='Number of generation rounds for each text description')
#         self.parser.add_argument('--batch_size', type=int, default=32, help='Batch size for eval')
#         self.parser.add_argument('--diversity_times', type=int, default=300, help='')
#         self.parser.add_argument('--mm_num_samples', type=int, default=100, help='Number of samples for evaluating multimodality')
#         self.parser.add_argument('--mm_num_repeats', type=int, default=30, help='Number of generation rounds for each text description when evaluating multimodality')
#         self.parser.add_argument('--mm_num_times', type=int, default=10, help='')

#     def parse(self):
#         # load evaluation options
#         self.opt = self.parser.parse_args()
#         opt_dict = vars(self.opt)

#         # load the model options of T2m evaluator
#         with open('./config/evaluator.yaml', 'r') as yaml_file:
#             yaml_config = yaml.safe_load(yaml_file)
#         opt_dict.update(yaml_config)

#         # load the training options of the selected checkpoint
#         get_opt(self.opt, self.opt.opt_path)
       
#         return self.opt
