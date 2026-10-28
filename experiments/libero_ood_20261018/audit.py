import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[1] / 'benchmarks/libero-plus'))
from openwam2libero_interface import native_eef10_to_libero7d

summary = []
for path in sorted(HERE.glob('*/manifest.json')):
    m = json.loads(path.read_text())
    if not m.get('completed'):
        continue
    previous = None
    scores = []
    target_index = m['object_names'].index(m['target_name']) if m['target_name'] else None
    for c in m['chunks']:
        folder = path.parent / f"chunk_{c['chunk']:03d}"
        e = np.load(folder / 'execution.npz')
        capture = Path(c['capture'])
        p = np.load(capture / 'prediction.npz')
        cond = json.loads((capture / 'condition.json').read_text())
        n = c['executed_actions']
        assert e['video'].shape == (n+1, 384, 320, 3)
        assert np.array_equal(np.asarray(Image.open(capture/'input.png')), e['video'][0])
        assert np.allclose(cond['proprio'][:3], e['eef_positions'][0], atol=1e-6, rtol=0)
        if 'input_proprio' in c:
            assert np.allclose(cond['proprio'], c['input_proprio'], atol=1e-6, rtol=0)
        expected = np.stack([native_eef10_to_libero7d(a) for a in p['actions'][:n]]) if n else np.empty((0,7))
        assert np.array_equal(expected, e['actions'])
        assert np.isfinite(e['sim_states']).all()
        if previous is not None:
            if c['chunk'] == m.get('intervention', {}).get('replan_chunk'):
                intervention = np.load(path.parent/'intervention.npz')
                assert np.array_equal(previous, intervention['sim_states'][0])
                assert np.array_equal(intervention['sim_states'][-1], e['sim_states'][0])
            else:
                assert np.array_equal(previous, e['sim_states'][0])
        previous = e['sim_states'][-1]
        actual = e['video'][::4].astype(float)
        predicted = p['video'][:len(actual)].astype(float)
        # Exclude padding and subtract initial reconstruction error.
        region = (slice(None), slice(256,384), slice(0,160))
        motion_error = (predicted-predicted[0]) - (actual-actual[0])
        score = float(np.abs(motion_error[region]).mean())
        head_score = float(np.abs(motion_error[:, :256]).mean())
        row = dict(chunk=c['chunk'], wrist_motion_mae=score, head_motion_mae=head_score,
                   executed_actions=n, target_ever_grasped=bool(e['target_grasped'].any()))
        if target_index is not None:
            pos = e['object_positions'][:,target_index]
            row['target_lift_from_episode_start_m'] = float(pos[:,2].max()-m['initial_target_z'])
            row['target_chunk_displacement_m'] = (pos[-1]-pos[0]).tolist()
        scores.append(row)
    ranked = sorted([s for s in scores if s['executed_actions'] >= 8],
                    key=lambda s:s['wrist_motion_mae']+s['head_motion_mae'], reverse=True)
    # Pixel error ranks review candidates, not semantic failures.
    sheet = Image.new('RGB', (960, 480*((min(6,len(ranked))+2)//3)))
    for j, row in enumerate(ranked[:6]):
        c=m['chunks'][row['chunk']]
        e=np.load(path.parent/f"chunk_{row['chunk']:03d}"/'execution.npz')
        p=np.load(Path(c['capture'])/'prediction.npz')
        k=c['executed_actions']//4
        tile=Image.new('RGB',(320,480))
        d=ImageDraw.Draw(tile)
        d.text((3,3),f"{path.parent.name} c{row['chunk']}",fill='white')
        d.text((3,18),'PREDICTION (end) / EXECUTION (end)',fill='white')
        tile.paste(Image.fromarray(p['video'][k]).resize((180,216)),(70,36))
        tile.paste(Image.fromarray(e['video'][k*4]).resize((180,216)),(70,260))
        sheet.paste(tile,((j%3)*320,(j//3)*480))
    if ranked:
        sheet.save(path.parent/'review.jpg')
    summary.append(dict(name=path.parent.name, task=m['base'], variant=m['variant'],
                        event=m['event'], event_status=m['event_status'],
                        intervention=m.get('intervention'), success=m['success'],
                        terminal_success=m['chunks'][-1]['executed_actions'] in m['chunks'][-1]['success_steps'],
                        chunks=len(scores), policy_steps=m['policy_steps'], audit_passed=True,
                        ranked_chunks=ranked))
(HERE/'audit.json').write_text(json.dumps(summary,indent=2))
print(json.dumps([{k:v for k,v in s.items() if k not in ['ranked_chunks','intervention']}
                   for s in summary],indent=2))
