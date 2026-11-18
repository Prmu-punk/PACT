from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from openwam.dataloader.utils.libero_conversion import (
    convert_action7_to_eef10,
    convert_state_to_eef10,
    qpos_to_open_scale,
    rotation_matrix_from_rot6d,
    stratified_episode_splits,
)


def test_plus_conversion(tmp_path):
    from scipy.spatial.transform import Rotation
    from scripts.data.convert_libero_to_openwam import _convert_parquet

    actions = np.array([[.1, -.2, .3, .2, -.3, .4, -1], [0, 0, 0, 0, 0, 0, 1]], dtype=np.float32)
    states = np.array([[.1, .2, .3, 2., .3, -.4, .04, -.04], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    source, target = tmp_path / 'raw.parquet', tmp_path / 'converted.parquet'
    pq.write_table(pa.table({'action': actions.tolist(), 'observation.state': states.tolist()}), source)
    action, state = _convert_parquet(source, target, 'libero-plus')
    np.testing.assert_allclose(action[:, :3], actions[:, :3])
    np.testing.assert_allclose(action[:, -1], [1, -1])
    np.testing.assert_allclose(state[:, -1], [1, -1])
    np.testing.assert_allclose(rotation_matrix_from_rot6d(action[:, 3:9]), Rotation.from_rotvec(actions[:, 3:6]).as_matrix(), atol=1e-6)
    np.testing.assert_allclose(rotation_matrix_from_rot6d(state[:, 3:9]), Rotation.from_rotvec(states[:, 3:6]).as_matrix(), atol=1e-6)
    assert pq.read_table(source)['action'][0].as_py() == actions[0].tolist()


def test_action_conversion_uses_delta_axis_angle_and_open_scale() -> None:
    action = np.array([[0.1, -0.2, 0.3, 0.0, 0.0, np.pi / 2.0, 1.0]], dtype=np.float32)
    converted = convert_action7_to_eef10(action)

    assert converted.shape == (1, 10)
    np.testing.assert_allclose(converted[0, :3], action[0, :3])
    np.testing.assert_allclose(converted[0, 3:9], [0.0, 1.0, 0.0, -1.0, 0.0, 0.0], atol=1e-6)
    assert converted[0, 9] == 1.0


def test_state_conversion_maps_finger_width_to_open_scale() -> None:
    state = np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    qpos = np.array([[0.04, -0.04]], dtype=np.float32)
    converted = convert_state_to_eef10(state, qpos)

    assert converted.shape == (1, 10)
    np.testing.assert_allclose(converted[0, :3], state[0, :3])
    np.testing.assert_allclose(converted[0, 3:9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(converted[0, 9], 1.0)


def test_rot6d_round_trip_is_orthonormal() -> None:
    action = np.array([[0.0, 0.0, 0.0, 0.1, -0.2, 0.3, 0.0]], dtype=np.float32)
    rot6d = convert_action7_to_eef10(action)[0, 3:9]
    matrix = rotation_matrix_from_rot6d(rot6d)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(matrix), 1.0, atol=1e-5)


def test_qpos_open_scale_clips_out_of_range_width() -> None:
    qpos = np.array([[0.0, 0.0], [0.05, -0.05], [-0.01, 0.01]], dtype=np.float32)
    np.testing.assert_allclose(qpos_to_open_scale(qpos).reshape(-1), [-1.0, 1.0, -1.0])


def test_episode_split_is_disjoint_and_stratified() -> None:
    records = [
        {"episode_index": task * 100 + episode, "tasks": [f"task-{task}"]}
        for task in range(2)
        for episode in range(20)
    ]
    splits = stratified_episode_splits(records, seed=7)

    assert {name: len(values) for name, values in splits.items()} == {"train": 36, "val": 2, "test": 2}
    assert not set(splits["train"]) & set(splits["val"])
    assert not set(splits["train"]) & set(splits["test"])
    assert not set(splits["val"]) & set(splits["test"])
    for task in range(2):
        assert sum(index // 100 == task for index in splits["val"]) == 1
        assert sum(index // 100 == task for index in splits["test"]) == 1
