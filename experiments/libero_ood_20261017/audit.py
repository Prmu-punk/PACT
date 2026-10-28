"""Check captured observations, executed-action conversion and chunk continuity."""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'benchmarks/libero-plus'))
from openwam2libero_interface import native_eef10_to_libero7d

reports = []
for manifest_path in sorted(HERE.glob('*/manifest.json')):
    manifest = json.loads(manifest_path.read_text())
    report = {'episode': manifest_path.parent.name, 'chunks': len(manifest['chunks']),
              'success_observed': manifest['success'], 'checks': []}
    previous_end = None
    for chunk in manifest['chunks']:
        prediction_path = Path(chunk['capture'])
        prediction = np.load(prediction_path / 'prediction.npz')
        execution = np.load(manifest_path.parent / f"chunk_{chunk['chunk']:03d}" / 'execution.npz')
        condition = json.loads((prediction_path / 'condition.json').read_text())
        assert prediction['video'].shape == (9, 384, 320, 3)
        assert execution['video'].shape == (33, 384, 320, 3)
        assert np.isfinite(execution['sim_states']).all()
        assert np.isfinite(execution['actions']).all()
        input_image = np.asarray(Image.open(prediction_path / 'input.png'))
        assert np.array_equal(input_image, execution['video'][0])
        converted = np.stack([native_eef10_to_libero7d(a) for a in prediction['actions']])
        action_error = float(abs(converted - execution['actions']).max())
        assert action_error == 0, action_error
        proprio_error = float(abs(np.asarray(condition['proprio'][:3]) - execution['eef_positions'][0]).max())
        assert proprio_error < 1e-6, proprio_error
        intervention = manifest.get('intervention', {})
        if previous_end is not None and chunk['chunk'] != intervention.get('boundary_chunk'):
            assert np.array_equal(previous_end, execution['sim_states'][0])
        previous_end = execution['sim_states'][-1]
        report['checks'].append({'chunk': chunk['chunk'], 'input_rgb_exact': True,
                                 'action_conversion_max_error': action_error,
                                 'input_eef_max_error_m': proprio_error})
    if 'intervention' in manifest:
        report['intervention'] = manifest['intervention']
    reports.append(report)

(HERE / 'audit.json').write_text(json.dumps(reports, indent=2))
print(json.dumps([{'episode': r['episode'], 'chunks': r['chunks'],
                   'success_observed': r['success_observed'], 'audit_passed': True}
                  for r in reports], indent=2))
