import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
modeId = "stabilityai/stable-diffusion-2-1"

pipe = StableDiffusionPipeline.from_pretrained(modeId, torch_dtype=torch.float16)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")

prompt = "a dog running in the snow"

image = pipe(prompt).images[0]