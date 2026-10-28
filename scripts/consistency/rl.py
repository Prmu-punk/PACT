"""Online joint-WAM negative-aware flow reinforcement on the existing LIBERO-plus scene protocol."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
from datetime import timedelta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'benchmarks/libero-plus'))

import numpy as np
from PIL import Image


def simulator():
    output = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    from single_eval import _write_libero_config, _make_env_with_randomization_retries
    from scripts.consistency.pipeline import _simulation_state_is_finite
    from benchmarks.utils import resize_for_lshape_slot, libero_obs_to_eef10
    _write_libero_config()
    import torch
    from libero.libero import benchmark
    from scripts.consistency.pipeline import configure_corruptions
    configure_corruptions()

    scene, trial, seed = pickle.load(sys.stdin.buffer)
    suite = benchmark.get_benchmark_dict()[scene['suite']]()
    task_id = suite.get_task_names().index(scene['name'])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env = _make_env_with_randomization_retries(suite.get_task(task_id), {})
    env.reset()
    initial_states = suite.get_task_init_states(task_id)
    init_index = trial % len(initial_states)
    obs = env.set_init_state(initial_states[init_index])
    for _ in range(30):
        obs, _, _, _ = env.step(np.zeros(7))

    def observation(obs):
        image = np.zeros((384, 320, 3), dtype=np.uint8)
        image[:256] = resize_for_lshape_slot(obs['agentview_image'][::-1, ::-1], 'head_camera')
        image[256:, :160] = resize_for_lshape_slot(obs['robot0_eye_in_hand_image'][::-1, ::-1], 'left_wrist_camera')
        state = libero_obs_to_eef10(obs['robot0_eef_pos'], obs['robot0_eef_quat'], obs['robot0_gripper_qpos'])
        return dict(image=image, proprio=state, prompt=env.language_instruction)

    reply = observation(obs)
    reply['init_index'] = init_index
    reply['state_hash'] = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
    pickle.dump(reply, output, protocol=4)
    output.flush()
    try:
        while True:
            command = pickle.load(sys.stdin.buffer)
            if command is None:
                break
            success = done = False
            executed = 0
            for action in command:
                obs, _, done, _ = env.step(action)
                executed += 1
                success = bool(env.check_success())
                if success or done or not _simulation_state_is_finite(env):
                    done = True
                    break
            reply = dict(observation(obs), success=success, done=bool(done), executed=executed)
            pickle.dump(reply, output, protocol=4)
            output.flush()
    finally:
        env.close()


def train(args):
    import torch
    import torch.distributed as dist
    from omegaconf import OmegaConf
    from openwam.deploy.server import build_server_from_config
    from openwam.model.consistency.loss import ConsistencyLoss
    from openwam.model.consistency.rl import (add_adapters, reference, Capture, nft_loss, advantages, move)
    from openwam2libero_interface import native_eef10_to_libero7d
    from openwam.model.video_backbone.wan.encode import encode_text

    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(4)
    dist.init_process_group('nccl', timeout=timedelta(minutes=45))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', local_rank)
    torch.manual_seed(42)
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = OmegaConf.load(ROOT / 'configs/deploy.yaml')
    cfg.optimization.decode_video = True
    cfg.optimization.compile.enabled = False
    cfg.optimization.dit_cache.enabled = True
    server = build_server_from_config(cfg, str(args.checkpoint.parent), device=str(device), ckpt_name=args.checkpoint.name)
    model, engine = server.engine.architecture, server.engine
    torch.manual_seed(42)
    adapters = add_adapters(model, args.adapter_rank)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=3e-4 if args.lr is None else args.lr, betas=(.9, .999), weight_decay=1e-4)
    teacher = ConsistencyLoss(OmegaConf.create(dict(checkpoint=str(args.teacher), lambda_idm=1., lambda_fdm=1.)), device)
    print(f'READY rank={rank} adapters={len(adapters)} parameters={sum(p.numel() for p in params)}', flush=True)
    plan = json.loads(args.scenes.read_text())
    jobs = [(scene, trial) for scene in plan if scene['suite'] in ('libero_goal', 'libero_10')
            and scene['split'] in ('train', 'val') for trial in range(12 if scene['split'] == 'train' else 4)]
    if args.canonical_proposals:
        jobs = [(scene, trial) for scene, trial in jobs
                if scene['suite'] == 'libero_goal' and '_language_' in scene['name']]
    random.Random(42).shuffle(jobs)
    prompt_cache = {}
    start_group = 0
    if args.resume:
        saved = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(saved['adapters'], strict=False)
        optimizer.load_state_dict(saved['optimizer'])
        start_group = saved['group']
        if args.lr is not None:
            for param_group in optimizer.param_groups:
                param_group['lr'] = args.lr
        print(f'RESUME group={start_group} optimizer_states={len(optimizer.state)} lr={optimizer.param_groups[0]["lr"]}', flush=True)
    args.lr = optimizer.param_groups[0]['lr']
    if rank == 0:
        from scripts.consistency.pipeline import save_json
        save_json(args.output / 'manifest.json', dict(checkpoint=str(args.checkpoint), teacher=str(args.teacher),
            resume=str(args.resume) if args.resume else None, scenes=str(args.scenes), jobs=[dict(scene=s['name'], suite=s['suite'], split=s['split'], trial=t) for s,t in jobs],
            sampler='SDE exploration with deterministic final step on complete joint video/action generations',
            eta=args.eta, canonical_proposals=args.canonical_proposals,
            proposal_training='reward-ranked self-distillation under original instructions; off-policy proposals' if args.canonical_proposals else 'on-policy',
            reward='success + 0.025/(1+IDM/0.0011733) + 0.025/(1+FDM/0.0512086)',
            group_size=world, lr=args.lr, kl=args.kl, adapter_rank=args.adapter_rank,
            optimizer=dict(betas=[.9, .999], weight_decay=1e-4),
            observation_protocol='native env.step rendering and corruption on every control step',
            max_steps={'libero_goal':300, 'libero_10':520}, sources=[
                'https://arxiv.org/abs/2509.16117',
                'https://github.com/NVlabs/DiffusionNFT/blob/main/scripts/train_nft_sd3.py']))
        OmegaConf.save(OmegaConf.create(dict(adapter=dict(checkpoint=str(args.checkpoint),
                                                          rank=args.adapter_rank))), args.output / 'config.yaml')
        import wandb
        run = wandb.init(project='openwam', name=args.output.name, config=vars(args), dir=str(args.output))
    else:
        run = None
    started = time.monotonic()
    deadline = started + args.hours * 3600
    for group in range(start_group, args.groups):
        scene, trial = jobs[group % len(jobs)]
        scene_seed = int.from_bytes(hashlib.sha256((scene['suite'] + '/' + scene['name']).encode()).digest()[:4], 'big')
        env_seed = (42 + scene_seed + trial) % (2**31)
        physical_gpu = os.environ['CUDA_VISIBLE_DEVICES'].split(',')[local_rank]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=physical_gpu, MUJOCO_EGL_DEVICE_ID=physical_gpu, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                   PYTHONPATH=f'{ROOT}:/workspace/ly/LIBERO-plus', LIBERO_PATH='/workspace/ly/LIBERO-plus',
                   LIBERO_PLUS_PATH='/workspace/ly/LIBERO-plus',
                   LIBERO_PLUS_CONFIG_ROOT=str(args.output / f'sim_{rank}'),
                   LIBERO_CONFIG_ROOT=str(args.output / f'sim_{rank}'),
                   LD_LIBRARY_PATH='/workspace/ly/libero_plus_env/egl/usr/lib/x86_64-linux-gnu:' + env.get('LD_LIBRARY_PATH',''))
        tick = time.monotonic()
        for attempt in range(3):
            sim_log = open(args.output / f'sim_{rank}.log', 'ab')
            process = subprocess.Popen(['/workspace/ly/libero_plus_env/bin/python', '-u', __file__, '--sim'],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sim_log, env=env)
            try:
                pickle.dump((scene, trial, env_seed), process.stdin, protocol=4)
                process.stdin.flush()
                current = pickle.load(process.stdout)
                init_index = current['init_index']
                state_hash = current['state_hash']
                instruction = current['prompt']
                proposal_prompt = scene['base'].replace('_', ' ') if args.canonical_proposals and rank >= world // 2 else instruction
                context = lengths = None
                if proposal_prompt != instruction:
                    vb = model.video_backbone
                    with torch.no_grad():
                        context, lengths = encode_text([instruction], tokenizer=vb._tokenizer,
                            text_encoder=vb.text_encoder, device=device, cache=prompt_cache)
                    context, lengths = context.cpu(), lengths.cpu()
                records, bonuses, raw_errors = [], [], []
                step = 0
                success = False
                limit = 300 if scene['suite'] == 'libero_goal' else 520
                with torch.no_grad():
                    while step < limit:
                        seed = (env_seed + rank * 100003 + group * 1009 + step) % (2**31)
                        sampler = Capture(model.action_scheduler, seed=seed, eta=args.eta)
                        result = engine.generate(dict(prompt=proposal_prompt, first_frame_image=[Image.fromarray(current['image'])],
                            proprio=current['proprio'], seed=seed, tiled=True, step_sampler=sampler))
                        actions = np.stack([native_eef10_to_libero7d(a) for a in result['actions'][:limit-step]])
                        pickle.dump(actions, process.stdin, protocol=4)
                        process.stdin.flush()
                        actual = pickle.load(process.stdout)
                        frames = [Image.fromarray(current['image'])] + result['video'][1:]
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            z = teacher.encoder(frames)
                            act = sampler.action.reshape(8, 4, 10)
                            idm = (teacher.idm(z[:-1], z[1:]).actions.float() - act.float()).square().mean()
                            fdm = (teacher.fdm(z[:-1], act).predicted_features.float() - z[1:].float()).square().mean()
                            bonus = .025 / (1 + idm / .0011732983) + .025 / (1 + fdm / .05120864)
                        bonuses.append(float(bonus))
                        raw_errors.append([float(idm), float(fdm)])
                        if context is not None:
                            sampler.record['inputs'].update(context=context, seq_lens=lengths, prompt=instruction)
                        records.append(sampler.record)
                        step += actual['executed']
                        success = actual['success']
                        current = actual
                        print(f'ROLLOUT group={group+1} rank={rank} step={step} success={success}', flush=True)
                        if success or actual['done']:
                            break
                pickle.dump(None, process.stdin, protocol=4)
                process.stdin.flush()
                process.wait(timeout=30)
            except (EOFError, BrokenPipeError) as error:
                code = process.wait(timeout=30)
                if code != -6 or attempt == 2:
                    raise RuntimeError(f'Simulator exited {code}; see {sim_log.name}') from error
                print(f'RETRY group={group+1} rank={rank} attempt={attempt+1}: simulator SIGABRT', flush=True)
            else:
                break
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=30)
                sim_log.close()
        hashes = [None] * world
        dist.all_gather_object(hashes, state_hash)
        if len(set(hashes)) != 1:
            raise RuntimeError(f'Group initial states differ: {hashes}')
        returns = torch.tensor([float(success) + np.mean(bonuses)], device=device)
        gathered = [torch.zeros_like(returns) for _ in range(world)]
        dist.all_gather(gathered, returns)
        rewards = torch.cat(gathered)
        advantage = advantages(rewards)[rank]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        chosen = random.Random(42 + group).sample(records, min(args.train_chunks, len(records)))
        metrics = {'policy':0., 'kl':0., 'video':0., 'action':0.}
        for record in chosen:
            record = move(record, device)
            sigma = torch.rand((), device=device)
            clean_video, clean_action = record['video'], record['action']
            video = ((1-sigma)*clean_video.float() + sigma*torch.randn_like(clean_video.float())).to(clean_video.dtype)
            action = ((1-sigma)*clean_action.float() + sigma*torch.randn_like(clean_action.float())).to(clean_action.dtype)
            video[:, :, :1] = clean_video[:, :, :1]
            video_time = torch.ones_like(record['video_time']) * (sigma * 1000)
            action_time = torch.ones_like(record['action_time']) * (sigma * 1000)
            inputs = dict(record['inputs'], latents=video, use_gradient_checkpointing=True,
                          use_gradient_checkpointing_offload=False)
            with torch.autocast('cuda', enabled=False):
                with torch.no_grad(), reference(adapters):
                    rv, ra = model(action, action_time, **inputs, timestep=video_time)
                vp, ap = model(action, action_time, **inputs, timestep=video_time)
                video_loss = nft_loss(video[:, :, 1:], vp[:, :, 1:], clean_video[:, :, 1:], sigma, advantage)
                action_loss = nft_loss(action[..., :10], ap[..., :10], clean_action[..., :10], sigma, advantage)
                loss = .5 * (video_loss + action_loss)
                kl = .5 * ((vp[:, :, 1:].float()-rv[:, :, 1:].float()).square().mean()
                           + (ap[..., :10].float()-ra[..., :10].float()).square().mean())
                total = (loss + args.kl * kl) / len(chosen)
            total.backward()
            for name, value in [('policy',loss), ('kl',kl), ('video',video_loss), ('action',action_loss)]:
                metrics[name] += float(value.detach()) / len(chosen)
        flat = torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros(p.numel(), device=device) for p in params])
        dist.all_reduce(flat)
        flat /= world
        offset = 0
        for param in params:
            param.grad = flat[offset:offset+param.numel()].view_as(param)
            offset += param.numel()
        branch_norms = {branch: float(torch.stack([p.grad.square().sum() for n,p in model.named_parameters()
                        if p.requires_grad and n.startswith(branch)]).sum().sqrt())
                        for branch in ('video_backbone', 'action_backbone')}
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        if not np.isfinite(grad_norm):
            raise RuntimeError(f'Nonfinite gradient at group {group+1}')
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        model.eval()
        row = dict(group=group+1, rank=rank, scene=scene['name'], suite=scene['suite'], split=scene['split'], trial=trial,
                   init_index=init_index, instruction=instruction, proposal_prompt=proposal_prompt,
                   success=success, steps=step, reward=float(returns), group_rewards=rewards.tolist(),
                   advantage=float(advantage), errors=np.mean(raw_errors,axis=0).tolist(),
                   grad_norm=grad_norm, branch_norms=branch_norms, seconds=time.monotonic()-tick, **metrics)
        with (args.output / f'rollouts_{rank}.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')
        if rank == 0:
            state = {n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
            temporary = args.output / 'checkpoint_latest.partial'
            torch.save(dict(group=group+1, adapters=state, optimizer=optimizer.state_dict()), temporary)
            temporary.replace(args.output / 'checkpoint_latest.pt')
            run.log(dict(group=group+1, reward=float(rewards.mean()), success=float((rewards>=1).float().mean()),
                         grad_norm=grad_norm, **metrics), step=group+1)
            print('UPDATE ' + json.dumps(row), flush=True)
        stop = torch.tensor(int(time.monotonic() >= deadline or group+1 == args.groups), device=device)
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop:
            break
    if run is not None:
        run.finish()
    dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sim', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--teacher', type=Path)
    parser.add_argument('--scenes', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--groups', type=int, default=64)
    parser.add_argument('--hours', type=float, default=3.)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--kl', type=float, default=.0001)
    parser.add_argument('--adapter-rank', type=int, default=8)
    parser.add_argument('--train-chunks', type=int, default=4)
    parser.add_argument('--eta', type=float, default=.1)
    parser.add_argument('--canonical-proposals', action='store_true')
    args = parser.parse_args()
    simulator() if args.sim else train(args)


if __name__ == '__main__':
    main()
