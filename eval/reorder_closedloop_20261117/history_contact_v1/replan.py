RULE='step_advance_immediate_replan_v2'
def should_replan(condition,before,after):
 return condition!='taskcmd' and after>before
