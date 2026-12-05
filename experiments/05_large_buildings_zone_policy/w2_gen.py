import os, sys
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
root = '/tmp/sk_clone/starter-kit'
os.chdir(root); sys.path.insert(0, root)
from smart_buildings.smart_control.utils.scenario_generator import load_scenario_from_parts, generate_scenario_from_config
out = './w2_out/scen'
for b in ['0502', '0504', '0507', '0500']:
    for w in ['fairbanks_1', 'phoenix_5']:
        cfg = load_scenario_from_parts(f'/tmp/r5/bld/building_{b}.yaml', w, output_base_dir=out)
        r = generate_scenario_from_config(cfg)
        print(b, w, r['output_dir'], flush=True)
