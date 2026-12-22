"""NEW bridge server entry; reuse the original EAE API and transforms."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
sys.path.insert(0,str(ROOT/'training/loss_variants'))
from language_bridge_check_model_20261027 import add_bridge_to_train_config
original_build=eae_config.build_config
def build(*args,**kwargs):
    original,config=original_build(*args,**kwargs)
    config=add_bridge_to_train_config(config,base_init=False)
    from openpi.training import config as upstream
    upstream._CONFIGS_DICT[eae_config.CONFIG_NAME]=config
    return original,config
eae_config.build_config=build
import eae_serve
if __name__=='__main__':eae_serve.main()
