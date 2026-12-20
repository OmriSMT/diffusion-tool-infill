"""Fast-dLLM v1 Dream decoder (_sample) with template anchors.

Copied from NVlabs/Fast-dLLM, commit a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b,
v1/dream/model/generation_utils_block.py (DreamGenerationMixin._sample). Apache License 2.0, Copyright NVIDIA.
The ONLY changes are the lines marked "# TI" (they write the template anchors
into the response and keep them fixed). With no anchors, behaviour is
identical to the original. tests/test_fastdllm_copy.py checks this.

Import this module only after third_party/Fast-dLLM/v1/dream is on sys.path
(decode_fastdllm.py does that).
"""
from typing import Optional, Union

import torch
from torch.nn import functional as F

from model.generation_utils_block import (DreamGenerationConfig, DreamModelOutput,  # Fast-dLLM's
                                          sample_tokens)


def _sample(
    self,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.LongTensor],
    generation_config: DreamGenerationConfig,
    threshold: Optional[float] = 0.9,
    block_length: Optional[int] = 32,
    dual_cache: bool = False,
) -> Union[DreamModelOutput, torch.LongTensor]:
    # init values
    
    output_history = generation_config.output_history
    return_dict_in_generate = generation_config.return_dict_in_generate
    max_length = generation_config.max_length
    mask_token_id = generation_config.mask_token_id
    steps = generation_config.steps
    temperature = generation_config.temperature
    top_p = generation_config.top_p
    top_k = generation_config.top_k
    alg = generation_config.alg
    alg_temp = generation_config.alg_temp

    histories = [] if (return_dict_in_generate and output_history) else None

    # pad input_ids to max_length
    x = F.pad(input_ids, (0, max_length - input_ids.shape[1]), value=mask_token_id)
    for pos, ids in getattr(self, '_anchor_positions', ()):  # TI: write the template anchors into the response
        x[0, input_ids.shape[1] + pos : input_ids.shape[1] + pos + len(ids)] = torch.tensor(ids, device=x.device)  # TI
    gen_length = max_length - input_ids.shape[1]
    
    # Handle block configuration
    if block_length is None:
        block_length = gen_length  # Default: single block (original behavior)
    
    assert gen_length % block_length == 0, f"gen_length ({gen_length}) must be divisible by block_length ({block_length})"
    num_blocks = gen_length // block_length
    
    assert steps % num_blocks == 0, f"steps ({steps}) must be divisible by num_blocks ({num_blocks})"
    steps_per_block = steps // num_blocks
    timesteps = torch.linspace(1, generation_config.eps, steps_per_block + 1, device=x.device)

    if attention_mask is not None and torch.any(attention_mask == 0.0):
        # we do not mask the [MASK] tokens so value = 1.0
        attention_mask = F.pad(attention_mask, (0, max_length - attention_mask.shape[1]), value=1.0)
        tok_idx = attention_mask.long().cumsum(-1) - 1
        tok_idx.masked_fill_(attention_mask == 0, 1)
        # attention_mask is of shape [B, N]
        # broadcast to [B, 1, N, N]
        attention_mask = torch.logical_and(
            attention_mask.unsqueeze(1).unsqueeze(-2),
            attention_mask.unsqueeze(1).unsqueeze(-1),
        )
    else:
        tok_idx = None
        attention_mask = "full"

    # Initialize cache for the prompt
    past_key_values = None

    # Process each block
    for num_block in range(num_blocks):
        
        current_block_start = input_ids.shape[1] + num_block * block_length
        current_block_end = current_block_start + block_length

        # update cache
        model_output = self(x, attention_mask, tok_idx, use_cache=True)
        past_key_values = model_output.past_key_values
        logits = model_output.logits
        logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)
        confidence, x0 = sample_tokens(logits, temperature=temperature, top_p=top_p, top_k=top_k)
        x[:, current_block_start] = torch.where(x[:, current_block_start] == mask_token_id, x0[:, current_block_start], x[:, current_block_start])  # TI: never overwrite an anchor at a block start
        
        # Extract only previous block cache
        if not dual_cache:
            new_past_key_values = []
            for i in range(len(past_key_values)):
                new_past_key_values.append(())
                for j in range(len(past_key_values[i])):
                    new_past_key_values[i] += (past_key_values[i][j][:, :current_block_start, :],)
            past_key_values = new_past_key_values
        else:
            replace_position = torch.zeros_like(x, dtype=torch.bool)
            replace_position[:, current_block_start:current_block_end] = 1
            
        i = 1
        while True:
            # Use cache for generation
            if dual_cache:
                mask_index = (x[:, current_block_start:current_block_end] == mask_token_id)
            else:
                mask_index = (x[:, current_block_start:] == mask_token_id)
            
            # Prepare attention mask for cached generation
            if attention_mask != "full":
                # Adjust attention mask for current position
                current_attention_mask = attention_mask[:, :, :, current_block_start:]
            else:
                current_attention_mask = attention_mask
            
            if dual_cache:
                model_output = self(x[:, current_block_start:current_block_end], current_attention_mask, 
                                tok_idx[:, current_block_start:current_block_end] if tok_idx is not None else None, 
                                past_key_values=past_key_values, use_cache=True, dual_cache=dual_cache, replace_position=replace_position)
            else:
                model_output = self(x[:, current_block_start:], current_attention_mask, 
                                tok_idx[:, current_block_start:] if tok_idx is not None else None, 
                                past_key_values=past_key_values, use_cache=True)
            logits = model_output.logits
            logits = torch.cat([logits[:,:1], logits[:, :-1]], dim=1)
            if alg == 'confidence_threshold':
                mask_logits = logits[mask_index]
            
                confidence, x0 = sample_tokens(mask_logits, temperature=temperature, top_p=top_p, top_k=top_k)
                
                if dual_cache:
                    x_ = torch.zeros_like(x[:, current_block_start:current_block_end], device=self.device, dtype=torch.long) + mask_token_id
                    full_confidence = torch.full_like(x[:, current_block_start:current_block_end], -torch.inf, device=self.device, dtype=logits.dtype)
                else:
                    x_ = torch.zeros_like(x[:, current_block_start:], device=self.device, dtype=torch.long) + mask_token_id
                    full_confidence = torch.full_like(x[:, current_block_start:], -torch.inf, device=self.device, dtype=logits.dtype)
                
                x_[mask_index] = x0.clone()
                full_confidence[mask_index] = confidence
                full_confidence[:, block_length:] = -torch.inf
                
                current_transfer_tokens = (x[:, current_block_start:current_block_end] == mask_token_id).sum()
                
                selected_confidence, select_index = torch.topk(full_confidence, current_transfer_tokens)
                transfer_index = torch.zeros_like(x_, device=x.device, dtype=torch.bool)
                
                select_index = select_index.to(x.device)
                transfer_index[0, select_index[0]] = True
                for k in range(1, current_transfer_tokens):
                    if selected_confidence[0, k] < threshold:
                        transfer_index[0, select_index[0, k]] = False
                if dual_cache:
                    x[:, current_block_start:current_block_end][transfer_index] = x_[transfer_index]
                else:
                    x[:, current_block_start:][transfer_index] = x_[transfer_index]
            else:
                if i == steps_per_block:
                    break
                t = timesteps[i]
                s = timesteps[i + 1]
                mask_index[:, block_length:] = False
                mask_logits = logits[mask_index]
                confidence, x0 = sample_tokens(mask_logits, temperature, top_p=top_p, top_k=top_k, neg_entropy=True)
                num_mask_token = mask_index.sum() / mask_index.shape[0]
                number_transfer_tokens = int(num_mask_token * (1 - s / t)) if i < steps_per_block - 1 else int(num_mask_token)
                if dual_cache:
                    full_confidence = torch.full_like(x[:, current_block_start:current_block_end], -torch.inf, device=self.device, dtype=logits.dtype)
                else:
                    full_confidence = torch.full_like(x[:, current_block_start:], -torch.inf, device=self.device, dtype=logits.dtype)
                full_confidence[mask_index] = confidence
                full_confidence[:, block_length:] = -torch.inf
                
                if number_transfer_tokens > 0:
                    if alg_temp is None or alg_temp == 0:
                        _, transfer_index = torch.topk(full_confidence, number_transfer_tokens)
                    else:
                        full_confidence = full_confidence / alg_temp
                        full_confidence = F.softmax(full_confidence, dim=-1)
                        transfer_index = torch.multinomial(full_confidence, num_samples=number_transfer_tokens)
                    if dual_cache:
                        x_ = torch.zeros_like(x[:, current_block_start:current_block_end], device=self.device, dtype=torch.long) + mask_token_id
                    else:
                        x_ = torch.zeros_like(x[:, current_block_start:], device=self.device, dtype=torch.long) + mask_token_id
                    x_[mask_index] = x0.clone()
                    row_indices = torch.arange(x.size(0), device=self.device).unsqueeze(1).expand_as(transfer_index)
                    if dual_cache:
                        x[:, current_block_start:current_block_end][row_indices,transfer_index] = x_[row_indices,transfer_index]
                    else:
                        x[:, current_block_start:][row_indices,transfer_index] = x_[row_indices,transfer_index]
                i += 1

            if (x[:, current_block_start:current_block_end] == mask_token_id).sum() == 0:
                break

    
    if return_dict_in_generate:
        return DreamModelOutput(
            sequences=x,
            history=histories,
        )
    else:
        return x
