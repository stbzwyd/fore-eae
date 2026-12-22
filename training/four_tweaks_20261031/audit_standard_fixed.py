"""Additional measured native-loader candidate using the actual D runtime class."""
import json
from pathlib import Path
import audit_source_routing as a
from openpi.training import data_loader as dl
from press_half_runtime import install
root=a.ROOT/'validation/four_tweaks_20261031'
base=a.SourceLabels(a.BASE);extra=a.SourceLabels(83600,True);extra._path=str(a.PRESS)
install(dl,'standard_fixed',root/'source_audit_standard_fixed')
dataset=dl.MixtureDataset(base,extra,.25)
value={'status':'CPU_ROUTING_AUDIT','allocation':'standard_fixed','native_runtime_class':type(dataset).__qualname__,
       'payload':'source labels with real frame routing; no decoded images',
       'returned_5000_steps':a.counts(dataset),'exhaustive_router':a.exhaustive(dataset)}
with (root/'SOURCE_ROUTING_STANDARD_FIXED.json').open('x') as f:json.dump(value,f,indent=2)
print(json.dumps(value,indent=2))
