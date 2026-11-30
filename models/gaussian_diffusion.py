from diffusers import  DPMSolverMultistepScheduler, DDPMScheduler, DDIMScheduler, PNDMScheduler, DEISMultistepScheduler
import torch
import yaml
import math
import tqdm
import time

class DiffusePipeline(object):
    
    def __init__(self, opt, model, diffuser_name, num_inference_steps, device, torch_dtype=torch.float16):
        self.opt=opt
        self.device = device
        self.torch_dtype = torch_dtype
        self.diffuser_name = diffuser_name
        self.num_inference_steps = num_inference_steps
        if self.torch_dtype == torch.float16:
            model = model.half()       
        self.model = model.to(device)
        self.opt=opt
        
        # Load parameters from YAML file
        with open('config/diffuser_params.yaml', 'r') as yaml_file:
            diffuser_params = yaml.safe_load(yaml_file)

        # Select diffusion'parameters based on diffuser_name
        if diffuser_name in diffuser_params:
            params = diffuser_params[diffuser_name]
            scheduler_class_name = params['scheduler_class']
            additional_params = params['additional_params']

            # align training parameters
            additional_params['num_train_timesteps'] = opt.diffusion_steps
            additional_params['beta_schedule'] = opt.beta_schedule
            additional_params['prediction_type'] = opt.prediction_type

            try:
                scheduler_class = globals()[scheduler_class_name]
            except KeyError:
                raise ValueError(f"Class '{scheduler_class_name}' not found.")

            self.scheduler = scheduler_class(**additional_params)
        else:
            raise ValueError(f"Unsupported diffuser_name: {diffuser_name}")

    def generate_batch(self, caption, m_lens):
        if isinstance(caption, dict):
            B = len(caption.get("en", caption.get("zh", [])))
        else:
            B = len(caption)
        T = m_lens.max()
        shape = (B, T, self.opt.origin_pose)

        # random sampling noise x_T
        sample = torch.randn(shape,device=self.device, dtype=self.torch_dtype)

        # set timesteps
        self.scheduler.set_timesteps(self.num_inference_steps, self.device)
        timesteps = [ torch.tensor([t] * B, device=self.device).long() for t in self.scheduler.timesteps]
        if self.opt.textschoice=="EN_ZN":
            enc_text=self.model.encode_text_en_zn(caption["en"],caption["zh"], self.device)
        else:
            enc_text = self.model.encode_text(caption, self.device)
            
        for i, t in enumerate(timesteps):
            # 1. model predict 
            with torch.no_grad():
                if  getattr(self.model, 'cond_mask_prob', 0) > 0 :
                    predict = self.model.forward_with_cfg(sample,t,enc_text=enc_text)
                else:
                    
                    predict = self.model(sample, t, enc_text=enc_text)

            # 2. compute less noisy motion and set x_t -> x_t-1
            sample = self.scheduler.step(predict, t[0], sample).prev_sample

        return sample

    def generate(self, caption, m_lens, batch_size=32):
        N = len(caption)
        infer_mode = ''
        if  getattr(self.model, 'cond_mask_prob', 0) > 0:
            infer_mode = 'classifier-free-guidance'
        print(f'\nUsing {self.diffuser_name} diffusion scheduler to {infer_mode} generate {N} motions, sampling {self.num_inference_steps} steps.')
        self.model.eval()

        all_output = []
        batch_times = []
        cur_idx=0
        for batch_idx in tqdm.tqdm(range(math.ceil(N/batch_size))):
            
            if cur_idx + batch_size >= N:
                batch_caption = caption[cur_idx:]
                if self.opt.textschoice=="EN_ZN":
                    result = {"en": [], "zh": []}
                    for item in batch_caption:
                        if item.get("en"):
                            result["en"].append(item["en"][0])
                        if item.get("zh"):
                            result["zh"].append(item["zh"][0])
                else:
                    result = [item[0] if isinstance(item, (tuple, list)) else item for item in batch_caption]
                batch_caption = result
                batch_m_lens = m_lens[cur_idx:]
            else:
                batch_caption = caption[cur_idx: cur_idx + batch_size]
                if self.opt.textschoice=="EN_ZN":
                    result = {"en": [], "zh": []}
                    for item in batch_caption:
                        if item.get("en"):
                            result["en"].append(item["en"][0])
                        if item.get("zh"):
                            result["zh"].append(item["zh"][0])
                else:
                    result = [item[0] if isinstance(item, (tuple, list)) else item for item in batch_caption]
                batch_caption = result
                batch_m_lens = m_lens[cur_idx: cur_idx + batch_size]

            torch.cuda.synchronize() 
            start_time = time.time()
            output = self.generate_batch(batch_caption, batch_m_lens)
            torch.cuda.synchronize() 
            now_time = time.time()
            batch_times.append(now_time - start_time)

            # Crop motion with gt/predicted motion length
            B = output.shape[0]
            for i in range(B):
                all_output.append(output[i,:batch_m_lens[i]])

            cur_idx += B

        # Exclude the first 50 diffusion steps as GPU warm-up when enough
        # batches are available.  For short generation jobs, fall back to all
        # measured batches so timing never divides by zero.
        warmup_batches = math.ceil(50 / max(self.num_inference_steps, 1))
        measured_times = batch_times[warmup_batches:]
        if not measured_times:
            measured_times = batch_times
        t_eval = sum(measured_times) / len(measured_times) if measured_times else 0.0
        print('The average generation time of a batch motion (bs=%d) is %f seconds'%(batch_size,t_eval))
        return all_output, t_eval

