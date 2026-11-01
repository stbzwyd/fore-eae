"""NEW language->adaRMS primitive and exact instruction-token span annotation.

This does not patch Pi0, tokenize a new prompt format, change a server, or start
training. A model integrator must provide contextual prefix hidden states and
reuse this same conditioning path at inference. Normative token IDs always come
from the existing PaligemmaTokenizer.tokenize implementation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np


class SpanContractError(ValueError):pass


class LanguageConditionBridge(nnx.Module):
    """One zero-initialized linear residual, preserving the old condition width.

    The explicit mask covers the ENTIRE prefix, including false image-token
    positions. Empty-mask rows have zero increments even after bias is trained.
    Pooling happens in float32; increments are cast to the original condition
    dtype before addition. Insulation cuts only this new language-gradient path;
    it does not isolate any separate original prefix-K/V attention path.
    """
    def __init__(self,prefix_width:int=2048,condition_width:int=1024,*,rngs:nnx.Rngs):
        if prefix_width<1 or condition_width<1:raise ValueError('Bridge dimensions must be positive')
        self.prefix_width=prefix_width;self.condition_width=condition_width
        self.lang_ada_proj=nnx.Linear(prefix_width,condition_width,
            kernel_init=nnx.initializers.zeros,bias_init=nnx.initializers.zeros,rngs=rngs)

    def __call__(self,contextual_prefix_hidden,language_span_mask,time_cond,*,insulate_language:bool=True):
        hidden=jnp.asarray(contextual_prefix_hidden);mask=jnp.asarray(language_span_mask,dtype=jnp.bool_);base=jnp.asarray(time_cond)
        if hidden.ndim!=3 or hidden.shape[-1]!=self.prefix_width:raise ValueError('Expected contextual hidden[B,P,prefix_width]')
        if mask.shape!=hidden.shape[:2]:raise ValueError('Language mask must cover the complete prefix[B,P]')
        if base.shape!=(hidden.shape[0],self.condition_width):raise ValueError('Expected original time condition[B,condition_width]')
        if not jnp.issubdtype(base.dtype,jnp.floating):raise TypeError('Time condition must have floating dtype')
        # where, rather than multiply-by-zero, also excludes masked NaN padding.
        selected=jnp.where(mask[...,None],hidden.astype(jnp.float32),0.)
        counts=jnp.sum(mask,axis=-1,keepdims=True)
        pooled=jnp.sum(selected,axis=1)/jnp.maximum(counts,1).astype(jnp.float32)
        if insulate_language:pooled=jax.lax.stop_gradient(pooled)
        increment=self.lang_ada_proj(pooled)
        increment=jnp.where(counts>0,increment,0.).astype(base.dtype)
        return base+increment


@dataclass(frozen=True)
class InstructionSpanEncoding:
    tokenized_prompt:np.ndarray
    tokenized_prompt_mask:np.ndarray
    language_span_mask:np.ndarray
    metadata:dict[str,Any]


def _offset_mode(text,pieces):
    """Validate actual proto surfaces; fail rather than guess byte/char units."""
    possible={'characters','utf8_bytes'};encoded=text.encode('utf-8')
    for piece in pieces:
        if not piece.surface:continue
        begin,end=int(piece.begin),int(piece.end);valid=set()
        if 0<=begin<=end<=len(text) and text[begin:end]==piece.surface:valid.add('characters')
        if 0<=begin<=end<=len(encoded):
            try:
                if encoded[begin:end].decode('utf-8')==piece.surface:valid.add('utf8_bytes')
            except UnicodeDecodeError:pass
        possible&=valid
    if not possible:raise SpanContractError('SentencePiece proto offset/surface contract differs')
    # ASCII has identical indices in both conventions.
    return 'characters' if 'characters' in possible else 'utf8_bytes'


def _char_span(text,begin,end,mode):
    if mode=='characters':return begin,end
    encoded=text.encode('utf-8')
    try:return len(encoded[:begin].decode('utf-8')),len(encoded[:end].decode('utf-8'))
    except UnicodeDecodeError as error:raise SpanContractError('Piece byte span splits a Unicode code point') from error


def tokenize_with_instruction_span(tokenizer,prompt:str,state:np.ndarray|None=None)->InstructionSpanEncoding:
    """Add an instruction-content token mask WITHOUT changing old tokenization.

    Header/State/Action/BOS/padding are excluded by exact source offsets, not by
    token ID or string matching. Whitespace attached to a content piece is
    trimmed only for span classification, preserving the actual piece/ID.
    A rare token containing both instruction and non-whitespace template text
    is excluded and explicitly listed in dropped_boundary_tokens.
    """
    if not isinstance(prompt,str):raise TypeError('Instruction prompt must be a string')
    ids,valid=tokenizer.tokenize(prompt,state)
    ids=np.asarray(ids);valid=np.asarray(valid,dtype=bool)
    if ids.ndim!=1 or valid.shape!=ids.shape:raise SpanContractError('Expected unbatched original token IDs/mask')
    sp=tokenizer._tokenizer
    cleaned=prompt.strip().replace('_',' ').replace('\n',' ')
    if state is not None:
        discrete=np.digitize(state,bins=np.linspace(-1,1,256+1)[:-1])-1
        state_str=' '.join(map(str,discrete))
        text=f'Task: {cleaned}, State: {state_str};\nAction: '
        instruction=(len('Task: '),len('Task: ')+len(cleaned));tail=[]
    else:
        text=cleaned;instruction=(0,len(cleaned));tail=sp.encode('\n')
    # Proto API deliberately does not support add_bos; align the existing BOS.
    proto=sp.encode_as_immutable_proto(text);pieces=list(proto.pieces)
    constructed=[sp.bos_id()]+[int(p.id) for p in pieces]+list(tail)
    expected=np.asarray(constructed[:len(ids)],dtype=ids.dtype)
    true_count=min(len(constructed),len(ids))
    if not np.array_equal(ids[:true_count],expected) or not np.array_equal(valid,np.arange(len(ids))<true_count):
        raise SpanContractError('Original token IDs/mask differ from offset-aligned construction')
    if not np.all(ids[true_count:]==0):raise SpanContractError('Original padding convention differs')
    mode=_offset_mode(text,pieces);mask=np.zeros_like(valid);spans=[];dropped=[]
    lo,hi=instruction
    for index,piece in enumerate(pieces,start=1):
        if index>=len(mask):break
        begin,end=_char_span(text,int(piece.begin),int(piece.end),mode)
        surface=text[begin:end]
        trimmed_left=len(surface)-len(surface.lstrip());trimmed_right=len(surface)-len(surface.rstrip())
        content_begin=begin+trimmed_left;content_end=end-trimmed_right
        is_byte=bool(sp.is_byte(int(piece.id)))
        if content_begin<content_end:
            selected=lo<=content_begin and content_end<=hi
            overlap=max(content_begin,lo)<min(content_end,hi)
        elif is_byte and begin==end:
            # Byte-fallback proto pieces may have empty surface until the last
            # byte. Their common source position still identifies the character.
            selected=lo<=begin<hi and begin<len(text) and not text[begin].isspace();overlap=selected
        else:selected=False;overlap=False
        mask[index]=bool(selected and valid[index])
        spans.append(dict(token_index=index,token_id=int(piece.id),piece=piece.piece,
                          surface=piece.surface,char_begin=begin,char_end=end,
                          content_begin=content_begin,content_end=content_end,
                          selected=bool(mask[index]),byte_fallback=is_byte))
        if overlap and not selected:dropped.append(spans[-1])
    mask&=valid
    metadata=dict(protocol='original_paligemma_instruction_span_v1',cleaned_instruction=cleaned,
        full_text=text,instruction_char_span=list(instruction),offset_mode=mode,
        input_format='Task+instruction+State+Action' if state is not None else 'instruction plus separately encoded newline',
        token_ids_unchanged=True,padding_state_headers_excluded=True,
        selected_tokens=int(mask.sum()),dropped_boundary_tokens=dropped,piece_spans=spans)
    return InstructionSpanEncoding(ids,valid,mask,metadata)


def align_language_mask_to_prefix(language_span_mask,prefix_length:int):
    """Pi0 prefix has image tokens first, then the existing text token array."""
    mask=np.asarray(language_span_mask,dtype=bool)
    if mask.ndim not in (1,2):raise ValueError('Expected language token mask[L] or[B,L]')
    if prefix_length<mask.shape[-1]:raise ValueError('Prefix is shorter than its text token array')
    pads=[(0,0)]*mask.ndim;pads[-1]=(prefix_length-mask.shape[-1],0)
    return np.pad(mask,pads,constant_values=False)
