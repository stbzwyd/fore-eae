"""Consume only the uniquely selected checked return; keep retired input/runtime separate."""
import json
from pathlib import Path
import re

import finalize_press as frozen

SELF=Path(__file__).resolve()
FROZEN_BASE_SHA256='dc830090b08b551d39758d07d5050571412cab091f37380b5d2e27390170546c'
assert frozen.small_sha(Path(frozen.__file__))==FROZEN_BASE_SHA256, 'Frozen finalizer base changed'
EXPECTED_PLAN_SHA256='b300aebea8694cc1f314beeeed52879c4bb419454b6e36863df02b3c1cd714dc'
ALLOWED_RUNS={str(frozen.RUN),str(frozen.GEN/'generation_v1/collection_press_raise_contactpoint_20261027_v1')}
OriginalFinalizer=frozen.Finalizer


class Finalizer(OriginalFinalizer):
    def transfer(self):
        if not frozen.INPUT.is_file():return None
        marker=frozen.read(frozen.INPUT)
        selection=marker.get('source_selection',{})
        # A pending choice or a retired source failure is not a data failure for
        # the selected experiment. Only the new isolated marker is consumed.
        if selection.get('status')!='ACTIVE':
            self.state['source_wait_reason']='Unique selected source is not yet bound';return None
        run=selection.get('source_run')
        if (run not in ALLOWED_RUNS or selection.get('plan_sha256')!=EXPECTED_PLAN_SHA256 or
                selection.get('selection_epoch')!=marker.get('selection_epoch') or
                marker.get('source_run')!=run or
                not re.fullmatch('[0-9a-f]{64}',marker.get('source_selection_sha256',''))):
            raise ValueError('Return source differs from the explicitly registered two-run choice')
        if selection.get('direction') not in ('press->raise','press_to_raise'):
            raise ValueError('Selected source is not the authorized intervention direction')
        # Pilot success is not a collection gate. The explicit active source,
        # real RUN_PLAN and unchanged full40 validator define this finite run;
        # preserve the measured pilot FAIL in provenance without excluding it.
        proofs=selection.get('proof_sha256',{})
        if not proofs or any(not re.fullmatch('[0-9a-f]{64}',value) for value in proofs.values()):
            raise ValueError('Selected source lacks its measured pilot/handoff/plan proof hashes')
        if marker.get('status')=='PASS':
            manifest=Path(marker['batch_manifest_path'])
            if frozen.small_sha(manifest)!=marker['batch_manifest_sha256']:
                raise ValueError('Selected raw batch manifest SHA differs')
            batch=frozen.read(manifest)
            if batch.get('run')!=run or batch.get('plan_sha256')!=EXPECTED_PLAN_SHA256:
                raise ValueError('Raw data is not from the uniquely selected run/plan')
        frozen.RUN=Path(run)
        self.state['selected_source']=dict(selection=selection,source_selection_sha256=marker['source_selection_sha256'],
            input_marker=str(frozen.INPUT),input_marker_sha256=frozen.small_sha(frozen.INPUT))
        return super().transfer()

    def private_contract(self,batch,inventory,index):
        facts=super().private_contract(batch,inventory,index)
        campaign=frozen.read(frozen.RUN/'RUN_PLAN.json')
        selection=self.state['selected_source']['selection']
        if campaign.get('generator_sha256')!=selection.get('generator_sha256'):
            raise ValueError('Restored generation runtime differs from the selected source SHA')
        facts['selected_source']=self.state['selected_source']
        return facts


# Keep the original validator/packer/READY implementation. Only source choice,
# input and state namespace differ; neither old frozen code nor old data change.
frozen.Finalizer=Finalizer
frozen.INPUT=frozen.ROOT/'training/press_private_20261027/PRESS_PACK_RECEIVED_R2.json'
frozen.WORK=frozen.HERE/'runtime_r2'
frozen.__file__=str(SELF)  # Finite keeper restarts this new source-aware entry.


if __name__=='__main__':
    raise SystemExit(frozen.main())
