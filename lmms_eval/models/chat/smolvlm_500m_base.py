from __future__ import annotations

import time
from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForVision2Seq, AutoProcessor, AutoTokenizer
from transformers.image_utils import load_image

from lmms_eval.api.instance import GenerationResult, Instance, TokenCounts
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.gen_metrics import log_metrics
from lmms_eval.protocol import ChatMessages


@register_model("smolvlm_500m_base")
class SmolVLM500MBase(lmms):
    is_simple = False

    def __init__(
        self,
        pretrained: str = "HuggingFaceTB/SmolVLM-500M-Base",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = None,
        torch_dtype: Optional[str] = "auto",
        system_prompt: Optional[str] = None,
        trust_remote_code: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()

        if kwargs:
            raise ValueError(f"Unexpected kwargs: {kwargs}")

        valid_attn_implementations = [None, "flash_attention_2", "sdpa", "eager"]
        if attn_implementation not in valid_attn_implementations:
            raise ValueError(f"attn_implementation must be one of {valid_attn_implementations}, got {attn_implementation}")

        accelerator = Accelerator()
        self.accelerator = accelerator
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        else:
            self._device = torch.device(device)
            self.device_map = device_map if device_map else device

        self.pretrained = pretrained
        self.use_cache = use_cache
        self.trust_remote_code = trust_remote_code
        self.batch_size_per_gpu = int(batch_size)
        if self.batch_size_per_gpu != 1:
            eval_logger.warning("smolvlm_500m_base currently executes one sample at a time. Overriding batch_size to 1.")
            self.batch_size_per_gpu = 1

        raw_prompt = self._resolve_system_prompt(system_prompt.replace("\\n", "\n")) if system_prompt else None
        self.system_prompt = raw_prompt

        resolved_dtype = self._resolve_torch_dtype(torch_dtype)
        model_kwargs = {
            "device_map": self.device_map,
            "trust_remote_code": trust_remote_code,
        }
        if resolved_dtype is not None:
            model_kwargs["torch_dtype"] = resolved_dtype
        if attn_implementation is not None:
            model_kwargs["attn_implementation"] = attn_implementation

        self.processor = AutoProcessor.from_pretrained(pretrained, trust_remote_code=trust_remote_code)
        self._tokenizer = AutoTokenizer.from_pretrained(pretrained, trust_remote_code=trust_remote_code)
        self._model = AutoModelForVision2Seq.from_pretrained(pretrained, trust_remote_code=trust_remote_code, **model_kwargs).eval()
        self._config = self.model.config
        self._max_length = getattr(self._config, "max_position_embeddings", 4096)

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            if accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = accelerator.local_process_index
            self._world_size = accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    def _resolve_torch_dtype(self, torch_dtype: Optional[str]) -> Optional[torch.dtype]:
        if torch_dtype in (None, "auto"):
            return torch.bfloat16 if self._device.type == "cuda" else torch.float32
        if isinstance(torch_dtype, torch.dtype):
            return torch_dtype

        mapping = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }
        try:
            return mapping[torch_dtype.lower()]
        except KeyError as exc:
            raise ValueError(f"Unsupported torch_dtype: {torch_dtype}") from exc

    @staticmethod
    def _to_smolvlm_messages(chat_messages: ChatMessages) -> list[dict]:
        messages: list[dict] = []
        for message in chat_messages.messages:
            content_items: list[dict] = []
            for content in message.content:
                if content.type == "text":
                    content_items.append({"type": "text", "text": content.text})
                elif content.type == "image":
                    content_items.append({"type": "image"})
                elif content.type == "video":
                    raise NotImplementedError("SmolVLM-500M-Base support in lmms-eval currently handles image inputs only, not video.")
                elif content.type == "audio":
                    raise NotImplementedError("SmolVLM-500M-Base support in lmms-eval currently handles image inputs only, not audio.")
            messages.append({"role": message.role, "content": content_items})
        return messages

    @staticmethod
    def _prepare_images(images: list) -> list:
        prepared_images = []
        for image in images:
            if isinstance(image, Image.Image):
                prepared_images.append(image.convert("RGB"))
            elif isinstance(image, str):
                prepared_images.append(load_image(image))
            else:
                prepared_images.append(image)
        return prepared_images

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for smolvlm_500m_base")

    def generate_until(self, requests: List[Instance]) -> List[GenerationResult]:
        results: List[GenerationResult] = []
        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        total_elapsed_time = 0.0
        total_tokens = 0

        for request in requests:
            context, doc_to_messages, gen_kwargs, doc_id, task, split = request.args
            doc = self.task_dict[task][split][doc_id]
            raw_messages = doc_to_messages(doc)
            if self.system_prompt:
                raw_messages = self._apply_system_prompt(raw_messages, self.system_prompt)
            chat_messages = ChatMessages(messages=raw_messages)

            images, videos, audios = chat_messages.extract_media()
            if videos:
                raise NotImplementedError("smolvlm_500m_base does not support video inputs in lmms-eval yet")
            if audios:
                raise NotImplementedError("smolvlm_500m_base does not support audio inputs in lmms-eval yet")

            prepared_messages = self._to_smolvlm_messages(chat_messages)
            prompt = self.processor.apply_chat_template(prepared_messages, tokenize=False, add_generation_prompt=True)
            prepared_images = self._prepare_images(images)
            inputs = self.processor(text=prompt, images=prepared_images, return_tensors="pt")

            if self.device_map == "auto" and torch.cuda.is_available():
                inputs = inputs.to("cuda")
            else:
                inputs = inputs.to(self.device)

            current_gen_kwargs = {
                "max_new_tokens": 512,
                "temperature": 0.0,
                "top_p": None,
                "num_beams": 1,
                **gen_kwargs,
            }

            if float(current_gen_kwargs["temperature"]) > 0:
                do_sample = True
                temperature = current_gen_kwargs["temperature"]
                top_p = current_gen_kwargs.get("top_p", 1.0)
            else:
                do_sample = False
                temperature = None
                top_p = None

            pad_token_id = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            start_time = time.time()
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=pad_token_id,
                    do_sample=do_sample,
                    temperature=temperature,
                    top_p=top_p,
                    num_beams=int(current_gen_kwargs["num_beams"]),
                    max_new_tokens=int(current_gen_kwargs["max_new_tokens"]),
                    use_cache=self.use_cache,
                )
            end_time = time.time()

            trimmed_ids = generated_ids[:, inputs.input_ids.shape[-1] :]
            answer = self.processor.batch_decode(
                trimmed_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]

            output_tokens = int(trimmed_ids.shape[-1])
            total_elapsed_time += end_time - start_time
            total_tokens += output_tokens

            results.append(
                GenerationResult(
                    text=answer,
                    token_counts=TokenCounts(
                        input_tokens=int(inputs.input_ids.shape[-1]),
                        output_tokens=output_tokens,
                    ),
                )
            )
            self.cache_hook.add_partial("generate_until", (context, current_gen_kwargs), answer)
            pbar.update(1)

        pbar.close()
        log_metrics(
            total_elapsed_time=total_elapsed_time,
            total_gen_tokens=total_tokens,
            avg_speed=(total_tokens / total_elapsed_time) if total_elapsed_time > 0 else 0.0,
            additional_metrics={"rank": self.rank},
        )
        return results

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("smolvlm_500m_base does not support multi-round generation")
