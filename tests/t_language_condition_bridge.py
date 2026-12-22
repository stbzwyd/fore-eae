"""CPU tests: exact old tokenization, explicit spans, live zero-init bridge grads."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['JAX_PLATFORMS']='cpu'
import sys
from pathlib import Path
import unittest
import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'training/loss_variants'),str(ROOT/'code/pi05/src'),str(ROOT/'code/pi05/packages/openpi-client/src')]
from language_condition_bridge import LanguageConditionBridge,tokenize_with_instruction_span,align_language_mask_to_prefix


class BridgeTests(unittest.TestCase):
    def test_default_single_linear_shape_zero_and_exact_dtype_value(self):
        model=LanguageConditionBridge(rngs=nnx.Rngs(0))
        self.assertEqual(model.lang_ada_proj.kernel.value.shape,(2048,1024))
        self.assertTrue(np.all(np.asarray(model.lang_ada_proj.kernel.value)==0));self.assertTrue(np.all(np.asarray(model.lang_ada_proj.bias.value)==0))
        hidden=jnp.arange(2*5*2048,dtype=jnp.float32).reshape(2,5,2048)/1000
        mask=jnp.array([[0,1,1,0,0],[0,0,0,0,0]],bool)
        for dtype in (jnp.float32,jnp.bfloat16):
            base=jnp.linspace(-2,2,2*1024).reshape(2,1024).astype(dtype)
            result=model(hidden,mask,base)
            self.assertEqual(result.dtype,base.dtype);np.testing.assert_array_equal(result,base)
    def test_zero_init_has_nonzero_adapter_gradient(self):
        model=LanguageConditionBridge(4,3,rngs=nnx.Rngs(1));hidden=jnp.arange(1,25,dtype=jnp.float32).reshape(2,3,4);mask=jnp.array([[0,1,0],[1,0,1]],bool);base=jnp.zeros((2,3))
        _,grad=nnx.value_and_grad(lambda m:jnp.sum(m(hidden,mask,base)))(model)
        self.assertGreater(float(jnp.linalg.norm(grad['lang_ada_proj']['kernel'].value)),0)
        self.assertGreater(float(jnp.linalg.norm(grad['lang_ada_proj']['bias'].value)),0)
        # One actual SGD step establishes this single zero layer is not dead.
        model.lang_ada_proj.kernel.value-=.001*grad['lang_ada_proj']['kernel'].value
        self.assertGreater(float(jnp.linalg.norm(model(hidden,mask,base)-base)),0)
    def test_insulation_cuts_hidden_grad_after_weights_nonzero(self):
        model=LanguageConditionBridge(4,3,rngs=nnx.Rngs(2));model.lang_ada_proj.kernel.value=jnp.ones((4,3))*.2
        hidden=jnp.arange(1,25,dtype=jnp.float32).reshape(2,3,4);mask=jnp.array([[0,1,0],[1,0,1]],bool);base=jnp.zeros((2,3))
        detached=jax.grad(lambda h:jnp.sum(model(h,mask,base,insulate_language=True)))(hidden)
        live=jax.grad(lambda h:jnp.sum(model(h,mask,base,insulate_language=False)))(hidden)
        np.testing.assert_array_equal(detached,np.zeros_like(detached));self.assertGreater(float(jnp.linalg.norm(live)),0)
        np.testing.assert_array_equal(np.asarray(live)[~np.asarray(mask)],0)
    def test_empty_mask_zero_increment_after_bias_training(self):
        model=LanguageConditionBridge(4,3,rngs=nnx.Rngs(3));model.lang_ada_proj.kernel.value=jnp.ones((4,3));model.lang_ada_proj.bias.value=jnp.ones(3)*7
        base=jnp.ones((2,3),jnp.bfloat16);hidden=jnp.full((2,5,4),jnp.nan)
        result=model(hidden,jnp.zeros((2,5),bool),base)
        self.assertEqual(result.dtype,base.dtype);np.testing.assert_array_equal(result,base)
    def test_masked_padding_and_state_hidden_do_not_enter_pool(self):
        model=LanguageConditionBridge(2,2,rngs=nnx.Rngs(4));model.lang_ada_proj.kernel.value=jnp.eye(2)
        hidden=jnp.array([[[jnp.nan,jnp.nan],[2.,4.],[6.,8.],[1000.,2000.]]]);mask=jnp.array([[0,1,1,0]],bool);base=jnp.array([[3.,5.]])
        np.testing.assert_array_equal(model(hidden,mask,base),[[7.,11.]])
    def test_complete_prefix_alignment_excludes_images(self):
        text=np.array([[1,0,1,0],[0,1,0,0]],bool);aligned=align_language_mask_to_prefix(text,10)
        self.assertEqual(aligned.shape,(2,10));self.assertFalse(aligned[:,:6].any());np.testing.assert_array_equal(aligned[:,6:],text)
        with self.assertRaises(ValueError):align_language_mask_to_prefix(text,3)
    def test_shape_and_time_dtype_fail_closed(self):
        model=LanguageConditionBridge(2,3,rngs=nnx.Rngs(5))
        with self.assertRaises(ValueError):model(jnp.ones((1,4,2)),jnp.ones((1,3)),jnp.ones((1,3)))
        with self.assertRaises(TypeError):model(jnp.ones((1,4,2)),jnp.ones((1,4)),jnp.ones((1,3),jnp.int32))


class RealTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from openpi.models.tokenizer import PaligemmaTokenizer
        cls.tokenizer_cls=PaligemmaTokenizer;cls.tokenizer=PaligemmaTokenizer(200)
    def verify(self,prompt,state,tokenizer=None):
        tokenizer=tokenizer or self.tokenizer
        encoded=tokenize_with_instruction_span(tokenizer,prompt,state)
        ids,valid=tokenizer.tokenize(prompt,state)
        self.assertEqual(encoded.tokenized_prompt.dtype,ids.dtype);np.testing.assert_array_equal(encoded.tokenized_prompt,ids);np.testing.assert_array_equal(encoded.tokenized_prompt_mask,valid)
        self.assertFalse(np.any(encoded.language_span_mask & ~valid))
        lo,hi=encoded.metadata['instruction_char_span']
        for piece in encoded.metadata['piece_spans']:
            if piece['selected'] and piece['content_begin']<piece['content_end']:
                self.assertGreaterEqual(piece['content_begin'],lo);self.assertLessEqual(piece['content_end'],hi)
        return encoded
    def test_english_first_instruction_word_is_not_dropped(self):
        encoded=self.verify('grasp the hammer with the left arm',np.zeros(14))
        selected=[p['surface'] for p in encoded.metadata['piece_spans'] if p['selected']]
        self.assertIn('grasp',selected[0]);self.assertGreater(encoded.language_span_mask.sum(),0)
    def test_state_header_action_and_padding_excluded(self):
        encoded=self.verify('move to bin 128 with the left arm',np.zeros(14))
        lo,hi=encoded.metadata['instruction_char_span']
        for p in encoded.metadata['piece_spans']:
            if p['content_begin']>=hi:self.assertFalse(p['selected'])
        self.assertFalse(encoded.language_span_mask[0])
        self.assertFalse(encoded.language_span_mask[~encoded.tokenized_prompt_mask].any())
    def test_unicode_offsets_and_normalized_instruction(self):
        encoded=self.verify('  用_左手\n拿红色积木🧱  ',np.linspace(-1,1,14))
        self.assertEqual(encoded.metadata['cleaned_instruction'],'用 左手 拿红色积木🧱')
        self.assertGreater(encoded.language_span_mask.sum(),0)
    def test_state_action_words_inside_instruction_are_language(self):
        encoded=self.verify('grasp the object named State next to Action',np.zeros(14))
        selected=''.join(p['surface'] for p in encoded.metadata['piece_spans'] if p['selected'])
        self.assertIn('State',selected);self.assertIn('Action',selected)
    def test_empty_instruction_mask_and_old_nonstate_format(self):
        encoded=self.verify('',np.zeros(14));self.assertFalse(encoded.language_span_mask.any())
        encoded=self.verify('push_the_block\nwith left arm',None);self.assertGreater(encoded.language_span_mask.sum(),0)
        self.assertEqual(encoded.metadata['input_format'],'instruction plus separately encoded newline')
    def test_exact_existing_truncation(self):
        self.verify('grasp the hammer with the left arm',np.zeros(14),self.tokenizer_cls(8))
    def test_byte_fallback_alignment(self):
        encoded=self.verify('push \U0010ffff object',np.zeros(14))
        self.assertGreater(encoded.language_span_mask.sum(),0)
    def test_tests_use_cpu_only(self):self.assertTrue(all(d.platform=='cpu' for d in jax.devices()))

if __name__=='__main__':unittest.main()
