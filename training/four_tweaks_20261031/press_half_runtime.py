"""Process-local press-half routing. No data files or original loader changed."""
from pathlib import Path
import hashlib,json
EXPECTED_FRAMES=83600
PRESS_START=82800
ORIGINAL_CF_END=73955

def destination(index, base_length, extra_length, allocation):
    index=int(index)
    if allocation not in ('standard_fixed','return_standard'):raise ValueError(allocation)
    if index<base_length:return 'standard',index
    local=(index-base_length)%extra_length
    copy=(index-base_length)//extra_length
    if local<PRESS_START or copy%2==0:return 'cf',local
    # Alternate repeated occurrences, not alternate trajectory frames; all press
    # trajectory frames remain represented, at half the former exposure.
    if allocation=='return_standard':return 'standard',((index-base_length)*104729+43)%base_length
    return 'cf',((index-base_length)*104729+43)%ORIGINAL_CF_END

class PressHalfMixture:
    """Module-level class so the unchanged eight spawn workers can pickle it."""
    def __init__(self,native,allocation,receipt_dir):
        self._base,self._extra,self._len=native._base,native._extra,native._len
        self._allocation=allocation
        if len(self._extra)!=EXPECTED_FRAMES or len(self._base)!=549787 or len(self)!=733049:
            raise ValueError('Press half requires the unchanged press43 mixture')
        root=Path(self._extra._path)
        if root.name!='dev8_ep0_29_plus_push_press_20261027_v1':raise ValueError('Unexpected CF data')
        data=dict(protocol='press_half_router_20261031_v1',allocation=allocation,base_frames=len(self._base),cf_frames=len(self._extra),
                  length=len(self),press_start=PRESS_START,press_mass='Every other repeated occurrence; all original frames remain',
                  source_segments_sha256=hashlib.sha256((root/'segments.json').read_bytes()).hexdigest(),
                  source_files_modified=False,extra_rng_draws=0)
        out=Path(receipt_dir);out.mkdir(parents=True,exist_ok=True)
        with (out/'SOURCE_ROUTER.json').open('x') as f:json.dump(data,f,indent=2)
    def __len__(self):return self._len
    def __getitem__(self,index):
        source,i=destination(index,len(self._base),len(self._extra),self._allocation)
        return self._base[i] if source=='standard' else self._extra[i]

def install(data_loader_module, allocation, receipt_dir):
    original=data_loader_module.MixtureDataset
    def create(base,extra,fraction):
        if fraction!=.25:raise ValueError('Unchanged quarter CF mixture required')
        return PressHalfMixture(original(base,extra,fraction),allocation,receipt_dir)
    data_loader_module.MixtureDataset=create
