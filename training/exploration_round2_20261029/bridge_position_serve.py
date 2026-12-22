"""Same native EAE websocket API; strict full position-bridge parameter restore."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'training'))
import eae_config
eae_config.prepare_imports()
from bridge_position_model import add_position_bridge
original=eae_config.build_config
def build(*args,**kwargs):
    base,config=original(*args,**kwargs)
    config=add_position_bridge(config,base_init=False)
    from openpi.training import config as upstream
    upstream._CONFIGS_DICT[eae_config.CONFIG_NAME]=config
    return base,config
eae_config.build_config=build
sys.path.insert(0,str(ROOT/'eval'))
import eae_serve
if __name__=='__main__':eae_serve.main()
