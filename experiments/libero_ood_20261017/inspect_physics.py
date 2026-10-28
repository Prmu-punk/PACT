"""Recover actual target-object motion from recorded simulator states (no policy)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'benchmarks/libero-plus'))
from single_eval import _write_libero_config

parser = argparse.ArgumentParser()
parser.add_argument('episodes', nargs='+')
args = parser.parse_args()
_write_libero_config()
from libero.libero.envs.env_wrapper import ControlEnv

for episode in args.episodes:
    path = HERE / episode
    manifest = json.loads((path / 'manifest.json').read_text())
    env = ControlEnv(bddl_file_name=manifest['bddl'], has_renderer=False,
                     has_offscreen_renderer=False, use_camera_obs=False)
    target_id = env.env.obj_body_id['akita_black_bowl_1']
    report = []
    for chunk in manifest['chunks']:
        data = np.load(path / f"chunk_{chunk['chunk']:03d}" / 'execution.npz')
        positions = []
        for state in data['sim_states']:
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            positions.append(env.sim.data.body_xpos[target_id].copy())
        positions = np.stack(positions)
        report.append({'chunk': chunk['chunk'], 'target_body': 'akita_black_bowl_1',
                       'positions_m': positions.tolist(),
                       'max_height_increase_m': float(positions[:, 2].max() - positions[0, 2]),
                       'final_displacement_m': (positions[-1] - positions[0]).tolist()})
    env.close()
    (path / 'target_motion.json').write_text(json.dumps(report, indent=2))
    print(episode, [(c['chunk'], round(c['max_height_increase_m'], 4)) for c in report], flush=True)
