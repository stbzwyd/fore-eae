"""Authorized missing handover original-step control, same expert validator."""
from reorder_common import *
import importlib.util,sys
sys.path.insert(0,str(E/'eval/stepcmd_closedloop_20261117'))
s=importlib.util.spec_from_file_location('original_expert',E/'eval/stepcmd_closedloop_20261117/expert.py');mod=importlib.util.module_from_spec(s);s.loader.exec_module(mod)
mod.W=W/'original_control';mod.panel=lambda:read(W/'PLAN.json');mod.run('handover_block',50)
