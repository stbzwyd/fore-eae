"""CPU reproduction of eight-device checkpoint to four-device full-state restore."""
import pathlib,tempfile,json
import jax,jax.numpy as jnp,numpy as np
import orbax.checkpoint as ocp
from orbax.checkpoint import checkpoint_utils
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
H=pathlib.Path(__file__).resolve().parent
source=Mesh(np.array(jax.devices()[:8]),('fsdp',));target=Mesh(np.array(jax.devices()[:4]),('fsdp',))
ls=NamedSharding(source,P('fsdp',None));lt=NamedSharding(target,P('fsdp',None));scalar=NamedSharding(target,P())
x=jax.device_put(jnp.arange(64,dtype=jnp.float32).reshape(16,4),ls)
value={'train_state':{'params':x,'optimizer':{'mu':x*.1,'count':jnp.array(4000,dtype=jnp.int32)},'step':jnp.array(4000,dtype=jnp.int32)},'params':{'params':x*.9}}
folder=pathlib.Path(tempfile.mkdtemp(prefix='restore_8to4_cpu_',dir=H/'runtime'))
m=ocp.CheckpointManager(folder,item_handlers={k:ocp.PyTreeCheckpointHandler() for k in value})
m.save(4000,items=value);m.wait_until_finished()
shapes=jax.tree.map(lambda a:jax.ShapeDtypeStruct(a.shape,a.dtype),value)
layouts=jax.tree.map(lambda a:lt if len(a.shape)==2 else scalar,value)
args=ocp.args.Composite(**{k:ocp.args.PyTreeRestore(item=shapes[k],restore_args=checkpoint_utils.construct_restore_args(shapes[k],layouts[k])) for k in value})
r=m.restore(4000,args=args)
for k in value:
 for a,b in zip(jax.tree.leaves(value[k]),jax.tree.leaves(r[k])):
  assert np.array_equal(np.asarray(a),np.asarray(b))
  assert len(b.sharding.device_set)==4
assert int(r['train_state']['optimizer']['count'])==4000
(H/'runtime/RESTORE_8TO4_CPU.json').write_text(json.dumps(dict(status='PASS',source_devices=8,target_devices=4,optimizer_count=4000,all_parameter_optimizer_ema_values_equal=True,GPU_used=False))+'\n')
m.close();print('RESTORE_8TO4_CPU_PASS')
