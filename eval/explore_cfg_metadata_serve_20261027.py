"""Metadata-only compatibility wrapper; CFG sampling implementation unchanged."""
from pathlib import Path
import sys
import explore_cfg_serve_20261027 as cfg

def main():
    cfg.old.eae_config.prepare_imports()
    sys.path.insert(0,str(cfg.old.eae_config.RUN.parents[2]/'starvla'))
    from deployment.model_server.tools import websocket_policy_server as api
    original=api.WebsocketPolicyServer
    class MetadataCompatibleServer(original):
        def __init__(self,*args,metadata=None,**kwargs):
            if metadata is None:metadata={}
            metadata.setdefault('offsets',[])
            metadata.setdefault('foresight',False)
            metadata.setdefault('mlp',None)
            super().__init__(*args,metadata=metadata,**kwargs)
    api.WebsocketPolicyServer=MetadataCompatibleServer
    return cfg.main()

if __name__=='__main__':main()
