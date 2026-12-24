#!/usr/bin/python3
"""Сбор параметров из всех img_gen.py и генерация изображений по моделям."""

import os,sys,time,gc,random
print(f"[{time.strftime('%H:%M:%S')}] Start", flush=True)

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

import json
import re
from pathlib import Path
# ?
import numpy as np
from PIL import Image

# TASKS_DIR = Path("/home/llama/tasks")
TASKS_DIR = Path(os.getcwd())
print(f"Dir: {TASKS_DIR}")

CONFIG_SD15 = "/models/v1-inference.yaml"
CONFIG_SDXL = "/models/sd_xl_base.yaml"

def collect_params(target_dir):
    """Проход по вложенным папкам и сбор всех параметров."""
    all_params = []
    for filename in target_dir.glob("img_gen-*"):

        if str(filename).endswith(".json") == False:
            continue

        try:
            # загружаем парамтеры генерации из файла
            with open(filename, "r", encoding="utf-8") as f:
                extracted_params = json.loads(f.read())

            all_params.extend(extracted_params)
            print(f"  [{filename}] {len(extracted_params)} records")

            # добавим файл откуда были считаны парамтры
            if len(extracted_params) > 0:
                extracted_params[0]['from_file'] = filename;

        except Exception as ex:
            print(f"  Error in {filename}: {ex}")
    return all_params


# ---------- Группировка и генерация ----------
def generate(model, items):
    log(f"Model: {model} ({len(items)} records)")

    MODEL_ID = "unknown"
    if model == "DreamShaper7":
        MODEL_ID = "/models/DreamShaper_7_pruned.safetensors";
    if model == "DreamShaper8":
        MODEL_ID = "/models/DreamShaper_8_pruned.safetensors";
    if model == "RealCartoon13":
        MODEL_ID = "/models/realcartoon3d_v18.safetensors";
    if model == "LCMDreamShaper8":
        MODEL_ID = "/models/DreamShaper8_LCM.safetensors";
    if model == "DreamShaperXL":
        MODEL_ID = "/models/DreamShaperXL_Lightning.safetensors"
    if model == "EnvyStarLight":
        MODEL_ID = "/models/Envystarlightxl01.lUsw.safetensors"
    #if model == "SDXS":
    #    MODEL_ID = "/models/sdxs";
    log("=========================")
    log(f"MODEL_ID: {MODEL_ID}")

    if model in ["DreamShaper7", "DreamShaper8", "RealCartoon13", "SDXS", "LCMDreamShaper8"]:

        model_loaded = "none"
        default_scheduler_config = False
        longclip_loaded = False
        longclip_text_encoder = False
        longclip_tokenizer = False

        from transformers import CLIPTokenizer, CLIPTextModel, CLIPConfig
        from diffusers import StableDiffusionPipeline
        import torch
        log(f"Loaded PyTorch: {torch.__version__}")
        torch.set_num_threads(2)

        for item in items:
            log(f"---------")
            gc.collect()

            SEED = item.get("seed", "")
            SEED = random.randint(1, 2123456789) if SEED == "" else int(SEED)
            GUIDANCE = float(item.get("guidance", 6.5))
            STEPS = int(item.get("steps", 15))
            SIZE = item.get("size", "512x512")
            WIDTH, HEIGHT = SIZE.split("x")
            WIDTH = int(WIDTH)
            HEIGHT = int(HEIGHT)
            FILENAME = item.get("filename", f"{model}-{SEED}-{GUIDANCE}_{time.strftime('%Y-%m-%d_%H-%M')}.jpeg")

            # бывает что имена файлов дублируются
            if os.path.exists(FILENAME):
                log(f"File {FILENAME} exists! (skip generation)")
                continue
            else:
                log(f"File: {FILENAME}")

            # Загружаем LongCLIP
            if longclip_loaded == False and item.get("longclip", "false") == "true":
                log("Load LongCLIP")
                longclip_tokenizer = CLIPTokenizer.from_pretrained(
                    # "/models/LongCLIP-GmP-ViT-L-14",
                    "/models/long-clip-336",
                    torch_dtype=torch.float32,
                    local_files_only=True,
                )
                longclip_text_encoder = CLIPTextModel.from_pretrained(
                    "/models/long-clip-336",
                    torch_dtype=torch.float32,
                    local_files_only=True,
                ).to("cpu")
                longclip_tokenizer.model_max_length = longclip_text_encoder.config.max_position_embeddings
                longclip_loaded = True
            # или выгружаем LongCLIP
            if longclip_loaded == True and item.get("longclip", "false") == "false":
                del longclip_text_encoder
                del longclip_tokenizer
                longclip_loaded = False
                gc.collect()

            # первая загрузка модели
            if model_loaded == "none":

                if item.get("longclip", "false") == "true":
                    log("Load model longclip")
                    pipe = StableDiffusionPipeline.from_single_file(
                        MODEL_ID,
                        original_config=CONFIG_SD15,
                        torch_dtype=torch.float32,
                        safety_checker=None,
                        requires_safety_checker=False,
                        local_files_only=True,
                        tokenizer=longclip_tokenizer,
                        text_encoder=longclip_text_encoder,
                    ).to("cpu")
                    model_loaded = "longclip"
                else:
                    log("Load model standart")
                    pipe = StableDiffusionPipeline.from_single_file(
                        MODEL_ID,
                        original_config=CONFIG_SD15,
                        torch_dtype=torch.float32,
                        safety_checker=None,
                        requires_safety_checker=False,
                        local_files_only=True,
                    ).to("cpu")
                    model_loaded = "standart"

                default_scheduler_config = pipe.scheduler.config

            # перезагружаем модель в LongCLIP
            if model_loaded == "standart" and item.get("longclip", "false") == "true":

                log("Reload model standart -> longclip")
                pipe = StableDiffusionPipeline.from_single_file(
                    MODEL_ID,
                    original_config=CONFIG_SD15,
                    torch_dtype=torch.float32,
                    safety_checker=None,
                    requires_safety_checker=False,
                    local_files_only=True,
                    tokenizer=longclip_tokenizer,
                    text_encoder=longclip_text_encoder,
                ).to("cpu")
                model_loaded = "longclip"

            # перезагружаем модель без LongCLIP
            if model_loaded == "longclip" and item.get("longclip", "false") == "false":
                log("Reload model longclip -> standart")
                pipe = StableDiffusionPipeline.from_single_file(
                    MODEL_ID,
                    original_config=CONFIG_SD15,
                    torch_dtype=torch.float32,
                    safety_checker=None,
                    requires_safety_checker=False,
                    local_files_only=True,
                ).to("cpu")
                model_loaded = "standart"

            # на всякий случай
            gc.collect()

            # TODO Clean scheduler
            from diffusers import EulerDiscreteScheduler, EulerAncestralDiscreteScheduler, DPMSolverSinglestepScheduler, DPMSolverMultistepScheduler, DDIMScheduler, LCMScheduler
            # -- DPM++ 2M Karras -- (Default)
            # if item.get("scheduler", "") == "DPM++ 2M Karras":
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(default_scheduler_config)
            # -- Euler --
            if item.get("scheduler", "") == "Euler":
                pipe.scheduler = EulerDiscreteScheduler.from_config(default_scheduler_config)
            # -- Euler Ancestral --
            if item.get("scheduler", "") == "Euler Ancestral":
                pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(default_scheduler_config, timestep_spacing="trailing")
            # -- DDIM --
            if item.get("scheduler", "") == "DDIM":
                pipe.scheduler = DDIMScheduler.from_config(default_scheduler_config)
            # -- DPM --
            if item.get("scheduler", "") == "DPM":
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(default_scheduler_config, algorithm_type="dpmsolver")
            # -- DPM++ (dpm_single) --
            if item.get("scheduler", "") == "DPM++":
                pipe.scheduler = DPMSolverSinglestepScheduler.from_config(default_scheduler_config, use_karras_sigmas=False, algorithm_type="dpmsolver++")
            # -- LCM --
            if item.get("scheduler", "") == "LCM" or model == "DreamShaper8_LCM":
                pipe.scheduler = LCMScheduler.from_config(default_scheduler_config)

            log(f"scheduler: {pipe.scheduler.__class__.__name__}")
            log(f"use_karras_sigmas: {getattr(pipe.scheduler.config, 'use_karras_sigmas', 'n/a')}")
            log(f"algorithm_type: {getattr(pipe.scheduler.config, 'algorithm_type', 'n/a')}")
            log(f"solver_order: {getattr(pipe.scheduler.config, 'solver_order', 'n/a')}")

            generator = torch.Generator(device="cpu").manual_seed(int(SEED))

            NEGATIVE_PROMPT = item.get("neg_prompt", "")
            PROMPT = item.get("prompt", "")
            PROMPT = re.sub( r"\(([^:]+):(\d+\.\d+)\)",  r"(\1)\2", PROMPT)
            PROMPT = re.sub(r"\)([^1-9])", r")+\1", PROMPT+" ").strip()
            log(f"Compel: {PROMPT}")
            from compel import Compel, ReturnedEmbeddingsType, CompelForSD
            compel = CompelForSD(pipe)
            conditioning = compel(PROMPT, negative_prompt=NEGATIVE_PROMPT) # обязательно оба промпта!

            comment = f"Prompt: "+item.get("prompt", "")+f"\nNegative prompt: {NEGATIVE_PROMPT}\nModel: {model}\nScheduler: "+item.get("scheduler", pipe.scheduler.__class__.__name__)+f"\nSeed: {SEED}\nGuidance: {GUIDANCE}\nSteps: {STEPS}"
            if p.get("longclip", "false") == "true":
                comment += "\nLongClip: true"

            log("Generate...")
            image = pipe(
                prompt_embeds=conditioning.embeds,
                negative_prompt_embeds=conditioning.negative_embeds,
                # prompt=PROMPT,
                # negative_prompt=NEGATIVE_PROMPT,
                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                width=WIDTH, height=HEIGHT,
                generator=generator,

                # callback_on_step_end=save_step_image_tae,
                # callback_on_step_end_tensor_inputs=["latents"]
            ).images[0]

            log(f"Saving {FILENAME}")
            image = image.convert("RGB")
            image.save(FILENAME, format="JPEG", quality=95, comment=comment)
            del image

            # удаляем наконец файл для генерации
            if "from_file" in item:
                Path(item["from_file"]).unlink()

        # удаляем pipeline
        del pipe
        del compel
        del conditioning
        del default_scheduler_config
        gc.collect()

    if model in ["DreamShaperXL", "EnvyStarLight"]:

        model_loaded = "none"
        default_scheduler_config = False
        longclip_loaded = False

        from transformers import CLIPTokenizer, CLIPTextModel, CLIPConfig
        from diffusers import StableDiffusionXLPipeline
        import torch
        log(f"Loaded PyTorch: {torch.__version__}")
        torch.set_num_threads(2)

        for item in items:
            log(f"---------")
            gc.collect()

            SEED = item.get("seed", "")
            SEED = random.randint(1, 2123456789) if SEED == "" else int(SEED)
            GUIDANCE = float(item.get("guidance", 1.0))
            STEPS = int(item.get("steps", 5))
            SIZE = item.get("size", "768x768")
            WIDTH, HEIGHT = SIZE.split("x")
            WIDTH = int(WIDTH)
            HEIGHT = int(HEIGHT)
            FILENAME = item.get("filename", f"{model}-{SEED}-{GUIDANCE}_{time.strftime('%Y-%m-%d_%H-%M')}.jpeg")

            # бывает что имена файлов дублируются
            if os.path.exists(FILENAME):
                log(f"File {FILENAME} exists! (skip generation)")
                continue
            else:
                log(f"File: {FILENAME}")

            # Загружаем LongCLIP
            if longclip_loaded == False and item.get("longclip", "false") == "true":
                log("Load LongCLIP")
                longclip_tokenizer = CLIPTokenizer.from_pretrained(
                    # "/models/LongCLIP-GmP-ViT-L-14",
                    "/models/long-clip-336",
                    torch_dtype=torch.float32,
                    local_files_only=True,
                )
                longclip_text_encoder = CLIPTextModel.from_pretrained(
                    "/models/long-clip-336",
                    torch_dtype=torch.float32,
                    local_files_only=True,
                ).to("cpu")
                longclip_tokenizer.model_max_length = longclip_text_encoder.config.max_position_embeddings
                longclip_loaded = True
            # или выгружаем LongCLIP
            if longclip_loaded == True and item.get("longclip", "false") == "false":
                del longclip_text_encoder
                del longclip_tokenizer
                longclip_loaded = False
                gc.collect()


            if model_loaded == "none":

                if item.get("longclip", "false") == "true":
                    log("Load model longclip")
                    pipe = StableDiffusionXLPipeline.from_single_file(
                        MODEL_ID,
                        original_config=CONFIG_SDXL,
                        torch_dtype=torch.float32,
                        safety_checker=None,
                        requires_safety_checker=False,
                        local_files_only=True,
                        tokenizer=longclip_tokenizer,
                        text_encoder=longclip_text_encoder,
                    ).to("cpu")
                    model_loaded = "longclip"
                else:
                    log("Load model standart")
                    pipe = StableDiffusionXLPipeline.from_single_file(
                        MODEL_ID,
                        original_config=CONFIG_SDXL,
                        torch_dtype=torch.float32,
                        safety_checker=None,
                        requires_safety_checker=False,
                        local_files_only=True,
                    ).to("cpu")
                    model_loaded = "standart"

                default_scheduler_config = pipe.scheduler.config

            # перезагружаем модель в LongCLIP
            if model_loaded == "standart" and item.get("longclip", "false") == "true":

                log("Reload model standart -> longclip")
                pipe = StableDiffusionXLPipeline.from_single_file(
                    MODEL_ID,
                    original_config=CONFIG_SDXL,
                    torch_dtype=torch.float32,
                    safety_checker=None,
                    requires_safety_checker=False,
                    local_files_only=True,
                    tokenizer=longclip_tokenizer,
                    text_encoder=longclip_text_encoder,
                ).to("cpu")
                model_loaded = "longclip"

                # пригодится когда будем менять scheduler
                default_scheduler_config = pipe.scheduler.config

            # перезагружаем модель без LongCLIP
            if model_loaded == "longclip" and item.get("longclip", "false") == "false":
                log("Reload model longclip -> standart")
                pipe = StableDiffusionXLPipeline.from_single_file(
                    MODEL_ID,
                    original_config=CONFIG_SDXL,
                    torch_dtype=torch.float32,
                    safety_checker=None,
                    requires_safety_checker=False,
                    local_files_only=True,
                ).to("cpu")
                model_loaded = "standart"

                # пригодится когда будем менять scheduler
                default_scheduler_config = pipe.scheduler.config

            # на всякий случай
            gc.collect()

            from diffusers import EulerDiscreteScheduler, EulerAncestralDiscreteScheduler, DPMSolverSinglestepScheduler, DPMSolverMultistepScheduler, DDIMScheduler, LCMScheduler
            # -- Euler -- (Default)
            #if item.get("scheduler", "") == "Euler":
            pipe.scheduler = EulerDiscreteScheduler.from_config(default_scheduler_config)
            # -- Euler Ancestral --
            if item.get("scheduler", "") == "Euler Ancestral":
                pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(default_scheduler_config, timestep_spacing="trailing")
            # -- DDIM --
            if item.get("scheduler", "") == "DDIM":
                pipe.scheduler = DDIMScheduler.from_config(default_scheduler_config)
            # -- DPM --
            if item.get("scheduler", "") == "DPM":
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(default_scheduler_config)
            # -- DPM++ (dpm_single) --
            if item.get("scheduler", "") == "DPM++":
                pipe.scheduler = DPMSolverSinglestepScheduler.from_config(default_scheduler_config, algorithm_type="dpmsolver++")
            # -- DPM++ 2M Karras --
            if item.get("scheduler", "") == "DPM++ 2M Karras" or item.get("scheduler", "") == "DPM++ 2M Karas":
                pipe.scheduler = DPMSolverMultistepScheduler.from_config(default_scheduler_config, use_karras_sigmas=True, algorithm_type="dpmsolver++", solver_order=2)
            # -- LCM --
            # if item.get("scheduler", "") == "LCM" or model == "DreamShaper8_LCM":
                # pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

            log(f"scheduler: {pipe.scheduler.__class__.__name__}")
            log(f"use_karras_sigmas: {getattr(pipe.scheduler.config, 'use_karras_sigmas', 'n/a')}")
            log(f"algorithm_type: {getattr(pipe.scheduler.config, 'algorithm_type', 'n/a')}")
            log(f"solver_order: {getattr(pipe.scheduler.config, 'solver_order', 'n/a')}")

            generator = torch.Generator(device="cpu").manual_seed(int(SEED))

            NEGATIVE_PROMPT = item.get("neg_prompt", "")
            PROMPT = item.get("prompt", "")
            PROMPT = re.sub( r"\(([^:]+):(\d+\.\d+)\)",  r"(\1)\2", PROMPT)
            PROMPT = re.sub(r"\)([^1-9])", r")+\1", PROMPT+" ").strip()
            log(f"Compel: {PROMPT}")
            from compel import Compel, ReturnedEmbeddingsType, CompelForSDXL
            compel = CompelForSDXL(pipe)
            conditioning = compel(PROMPT, negative_prompt=NEGATIVE_PROMPT)
            # compel = Compel(tokenizer=[pipe.tokenizer, pipe.tokenizer_2], text_encoder=[pipe.text_encoder, pipe.text_encoder_2], returned_embeddings_type=ReturnedEmbeddingsType.PENULTIMATE_HIDDEN_STATES_NON_NORMALIZED, requires_pooled=[False, True])
            # prompt_embeds, pooled_prompt_embeds = compel([PROMPT, NEGATIVE_PROMPT])

            comment = f"Prompt: "+item.get("prompt", "")+f"\nNegative prompt: {NEGATIVE_PROMPT}\nModel: {model}\nScheduler: "+item.get("scheduler", pipe.scheduler.__class__.__name__)+f"\nSeed: {SEED}\nGuidance: {GUIDANCE}\nSteps: {STEPS}"
            if p.get("longclip", "false") == "true":
                comment += "\nLongClip: true"

            log("Generate...")
            image = pipe(
                # prompt=PROMPT,
                # negative_prompt=NEGATIVE_PROMPT,
                prompt_embeds=conditioning.embeds,
                pooled_prompt_embeds=conditioning.pooled_embeds,
                negative_prompt_embeds=conditioning.negative_embeds,
                negative_pooled_prompt_embeds=conditioning.negative_pooled_embeds,

                num_inference_steps=STEPS,
                guidance_scale=GUIDANCE,
                width=WIDTH, height=HEIGHT,
                generator=generator,

                # callback_on_step_end=save_step_image_tae,
                # callback_on_step_end_tensor_inputs=["latents"]
            ).images[0]

            log(f"Saving {FILENAME}")
            image = image.convert("RGB")
            image.save(FILENAME, format="JPEG", quality=95, comment=comment)
            del image

            # удаляем наконец файл для генерации
            if "from_file" in item:
                Path(item["from_file"]).unlink()

        # удаляем pipeline
        del pipe
        # del longclip_text_encoder
        # del longclip_tokenizer
        del compel
        del conditioning
        del default_scheduler_config
        gc.collect()

    if MODEL_ID == "unknown":
        log("Not found model: {model}")

# ======================================================
# Собрать все параметры
params = collect_params(TASKS_DIR)
log(f"Found items: {len(params)}")

# Удалить уже существующие
existing = {Path(p).resolve() for p in TASKS_DIR.rglob("*")}
params = [p for p in params
    if not (p.get("filename") and Path(p["filename"]).resolve() in existing)]
log(f"Filtered items: {len(params)}")

if len(params) > 0:

    # Сгруппировать по MODEL
    grouped = {}
    for p in params:
        grouped.setdefault(p.get("model", "unknown"), []).append(p)

    # запускаем генерацию для каждой модели
    for model, plist in grouped.items():
        generate(model, plist)

log("Done")
