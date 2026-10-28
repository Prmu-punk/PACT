# Official OpenWAM-alpha LIBERO OOD consistency probes

## Provenance

- Model: `OpenWAM/OpenWAM-Alpha-Sim-LIBERO`, revision `110b07e4d5581c81520a77419cbb0e9371df231b`.
- Checkpoint: `checkpoint_step_10690.safetensors`, 24,813,767,464 bytes.
- Checkpoint SHA256: `34c9a6c9af67dda9aaffa2edc0efa29b28eeee1c26dea419f98065c80508c96a` (aria2 integrity check passed).
- Assets: `Sylvest/LIBERO-plus`, revision `dd2bd61b7d9a6fef1abc52d606e983b41886a149`, 6,395,849,578 bytes.
- Asset SHA256: `96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf` (aria2 integrity check passed).
- LIBERO-plus code commit: `4976dc30028e805ff8094b55501d532c48fec182`.
- Full asset ZIP is preserved. Extraction of the large `new_objects` subtree was stopped partway; all other subtrees were extracted. Baseline, textures, original-object rearrangements, and familiar-object distractors do not require `new_objects`.

## Environment and inference

Policy runs in existing `fastwam_robotwin`, CUDA physical GPU 2. Simulator runs in `/workspace/ly/libero_plus_env`, a system-site-packages venv based on `fastwam`, EGL physical GPU 3. Shared conda packages were not changed. The overlay pins robosuite 1.4.0 and MuJoCo 3.3.2; it retains NumPy 1.26.4, so it is not a byte-identical recreation of the upstream benchmark environment. Local libegl1 is extracted under the venv; no system packages were installed.

LIBERO-plus modifications: explicit `torch.load(weights_only=False)` for trusted benchmark initial states, package marker, and lazy ImageMagick import (motion-blur corruption is not used).

The model uses the existing deployment builder and policy, existing LIBERO observation/action adapter, saved normalization statistics, and canonical native EEF10-to-LIBERO7 conversion. No action scaling changes. Denoising: 10 synchronous steps, full 32-action chunks, model seed 42, bf16. Video decode enabled; compilation and approximate DiT caching disabled. `captures/resolved_config.yaml` is authoritative.

## Alignment and interpretation

Each generated chunk has 9 video frames and 32 actions. Simulator control is 20 Hz. Predictions are paired with actual observations at steps `[0,4,8,12,16,20,24,28,32]`. Each chunk's actual first frame must exactly equal the preprocessed RGB passed to the model, checked before export. Both panels show the same external/wrist layout. No temporal interpolation, cross-chunk matching, or pre-perturbation action reuse.

`prediction_vs_execution.mp4`: prediction on top, action execution underneath, 5 fps with both chunk endpoints retained. Each 9-frame chunk occupies 1.8 s in the file while representing 1.6 s of simulator evolution; the shared boundary is displayed twice between chunks. `execution_20hz.mp4` preserves all 33 observations. Raw predictions, executed actions, simulator states and EEF positions are saved as NPZ.

For physical interventions, all 32 actions of the previous chunk are consumed. An OSC motion then moves the real simulated arm towards the requested displaced position while holding the last gripper command; actual achieved displacement and all intervention actions are saved separately. The next model chunk is generated using fresh post-intervention RGB and proprio. Intervention time is not counted as model action time. This is a physically executed displacement, not an instantaneous teleport or a proprio-only edit.

Custom familiar distractor BDDL derives from upstream `...plate_add_10.bddl`: its two novel distractors are replaced with the standard LIBERO milk and orange-juice objects and repositioned. It uses seeded environment placement, not the incompatible upstream novel-object initial-state vector. The original task instruction and success predicate are retained. This is our constructed scene, not an official LIBERO-plus benchmark result.

## Run

Server (from OpenWAM root):

```bash
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/workspace/ly/OpenWAM OMP_NUM_THREADS=8 \
 /workspace/zxf/env/miniconda3/envs/fastwam_robotwin/bin/python -u \
 experiments/libero_ood_20261017/serve.py \
 --output experiments/libero_ood_20261017/captures
```

Simulator, with server already running:

```bash
bash experiments/libero_ood_20261017/run.sh --name unique_run_name --chunks 8
```

Output names must be unused. On server restart, capture numbering continues after the last saved chunk, without overwriting previous evidence.

These are exploratory examples, not a benchmark success-rate estimate. Visible failures alone do not establish that a proposed consistency loss will repair them.

## Initial observations

Completed: 11 episodes, 59 chunks, including successful controls. See `index.html` for a curated gallery with direct links to all episode videos. The two additional familiar-object seeds (10001 and 10002) both reached task success; no claim is made that familiar clutter reliably induces semantic action/video inconsistency.

- `texture_desert_wall/chunk_002` (`_tb_10`): the predicted video carries the bowl toward the plate; execution leaves the target on the table. Restoring every recorded state confirms essentially zero target displacement (sub-nanometer numerical differences). `texture_reflectance/chunk_002` (`_table_12`) shows the same qualitative failure.
- `perturb_x20cm_grasp/chunk_005`: predicted grasp/lift versus an actual stationary target bowl. The preceding intervention at policy step 32 requested +20 cm X and achieved +19.30 cm X, -0.04 cm Y, -0.27 cm Z over 24 controller steps. RGB and proprio are post-intervention.
- `familiar_distractors`: local wrist-view object hallucination/deformation and arm-pose disagreement; this is a weaker visual counterexample than the failed-grasp examples above. The target really was lifted in this run, so it should NOT be described as a failed grasp throughout.
- `baseline`, `texture_fabric`, `familiar_distractors_near`, and `rearrangement_level5` reached the environment success condition. The latter two show that adding familiar clutter or using the hardest numbered rearrangement does not necessarily cause a strong consistency failure.
- `perturb_y25cm_carry` is an exploratory second-boundary intervention, not a validated 25 cm displacement: -25 cm Y was requested but only -12.77 cm was achieved in 100 controller steps. The endpoint name is not proof of a successful grasp/carry stage. It is excluded from the main perturbation evidence; it eventually reached task success.

The first model-server process ended with SIGTERM between completed episodes. The incomplete setup-only attempts are retained separately; all completed captures were preserved and numbering continued on restart.

`audit.py` validates exact input-image parity, input EEF position, native-to-runtime action conversion (max error exactly 0), finite states, and state continuity between chunks. `inspect_physics.py` reconstructs target-body positions from saved simulator states without policy inference; its outputs are `target_motion.json` per inspected episode. These checks validate execution bookkeeping, not an automatic semantic video-consistency metric.
