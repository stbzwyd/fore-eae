"""Existing isolated FM/CRAFT service with first-request tokenization tracing."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from _runtime_imports import prepare
prepare()

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'eval'))
sys.path.insert(0,str(ROOT/'eval/craft_h20_20261101'))


def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('--blind-craft',action='store_true');own,args=p.parse_known_args()
    sys.argv=[str(HERE/'serve.py'),*args]
    ready=Path(args[args.index('--ready')+1])
    import eae_serve
    original_main=eae_serve.main
    def traced_main():
        # isolated_boot has selected the accepted OpenPI source before this
        # hook. These are in-process wrappers, never edits to frozen source.
        eae_serve.eae_config.prepare_imports()
        import numpy as np
        from openpi import transforms
        original_tokenize=transforms.TokenizePrompt.__call__
        original_observe=eae_serve.EaeAdapter._observation
        context={'calls':None,'saved':False}
        def tokenize(self,data):
            prompt=data.get('prompt');state=data.get('state')
            result=original_tokenize(self,data)
            if context['calls'] is not None:
                tokens=np.asarray(result['tokenized_prompt'])
                context['calls'].append(dict(prompt=prompt,state_present=state is not None,
                    state_shape=list(np.asarray(state).shape) if state is not None else None,
                    discrete_state_input=self.discrete_state_input,
                    token_sha256=hashlib.sha256(tokens.tobytes()).hexdigest(),
                    token_count=int(np.asarray(result['tokenized_prompt_mask']).sum())))
            return result
        def observe(self,image,state,lang):
            if context['saved']:return original_observe(self,image,state,lang)
            context['calls']=[]
            result=original_observe(self,image,state,lang)
            calls=context['calls'];context['calls']=None
            # CRAFT tokenizes the state-only branch first, main prompt last.
            valid=bool(calls and calls[-1]['prompt']==lang and calls[-1]['state_present'] and calls[-1]['discrete_state_input'])
            receipt=dict(status='PASS' if valid else 'FAIL',request_lang=lang,
                explicit_empty_preserved=(lang!='' or bool(calls and calls[-1]['prompt']=='')),
                main_prefix_call=len(calls)-1,calls=calls,
                interpretation='Empty task text keeps normalized proprioception in the Pi0.5 prompt.')
            path=ready.parent/f'PROMPT_TOKEN_TRACE_gpu{ready.stem.removeprefix("server").removesuffix("_ready")}.json'
            path.write_text(json.dumps(receipt,indent=2)+'\n')
            if not valid:raise RuntimeError('Prompt/state changed before main TokenizePrompt')
            context['saved']=True
            return result
        transforms.TokenizePrompt.__call__=tokenize
        eae_serve.EaeAdapter._observation=observe
        original_main()
    eae_serve.main=traced_main
    import isolated_boot
    isolated_boot.run(craft=own.blind_craft)


if __name__=='__main__':main()
