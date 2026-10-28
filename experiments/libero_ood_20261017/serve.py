"""Official deployment path with lossless per-chunk prediction capture."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf
from openwam.deploy.server import build_server_from_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8852)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    root = Path(__file__).resolve().parents[2]
    checkpoint = root / 'assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Sim-LIBERO'
    cfg = OmegaConf.load(root / 'configs/deploy.yaml')
    cfg.optimization.decode_video = True
    cfg.optimization.compile.enabled = False
    cfg.optimization.dit_cache.enabled = False
    server = build_server_from_config(cfg, str(checkpoint), device='cuda:0',
                                      ckpt_name='checkpoint_step_10690.safetensors')
    args.output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(server.cfg, args.output / 'resolved_config.yaml')
    generate = server.engine.generate
    predict = server.predict
    chunk = max((int(p.name.split('_')[-1]) for p in args.output.glob('chunk_*')), default=-1)

    def capture(conditions):
        nonlocal chunk
        chunk += 1
        folder = args.output / f'chunk_{chunk:05d}'
        folder.mkdir()
        conditions['first_frame_image'][0].save(folder / 'input.png')
        (folder / 'condition.json').write_text(json.dumps({
            'prompt': conditions.get('prompt'),
            'proprio': np.asarray(conditions['proprio']).tolist(),
            'seed': conditions.get('seed', 42),
        }, indent=2))
        result = generate(conditions)
        video = np.stack([np.asarray(frame) for frame in result['video']])
        np.savez_compressed(folder / 'prediction.npz', video=video, actions=result['actions'])
        print(f'CAPTURE chunk={chunk} video={video.shape} actions={result["actions"].shape}', flush=True)
        return result

    def predict_with_chunk(obs):
        result = predict(obs)
        result['capture_chunk'] = chunk
        return result

    server.engine.generate = capture
    server.predict = predict_with_chunk
    server.run(host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
