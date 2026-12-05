import os, sys
os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
root = '/tmp/sk_clone/starter-kit'
os.chdir(root); sys.path.insert(0, root)
from smart_buildings.smart_control.utils.scenario_generator import load_scenario_from_parts, generate_scenario_from_config
out = './w7_out/scen'
B = {'tr1': f'{root}/smart_buildings/buildings/building_train_1.yaml', '0502': '/tmp/r5/bld/building_0502.yaml'}
for b, p in B.items():
    for w in ['mspcold', 'msphot', 'marine']:
        cfg = load_scenario_from_parts(p, f'./w7_out/wx/{w}.yaml', output_base_dir=out)
        r = generate_scenario_from_config(cfg)
        print(b, w, r['output_dir'], flush=True)
