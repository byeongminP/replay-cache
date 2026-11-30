from __future__ import annotations

import hashlib

import pytest


def test_held_out_lock_detects_tampering(tmp_path):
    from workbench.eval_harness import CalibrationLockError
    from workbench.eval_harness.calibration import lock_held_out_file, verify_held_out_lock

    held = tmp_path / "held_out.jsonl"
    lock = tmp_path / "held_out.lock"
    payload = b'{"case":"a","label":"pass"}\n{"case":"b","label":"fail"}\n'
    held.write_bytes(payload)

    digest = lock_held_out_file(held, lock)
    assert digest == hashlib.sha256(payload).hexdigest()
    assert lock.exists()
    assert verify_held_out_lock(held, lock) == digest

    tampered = bytearray(payload)
    tampered[5] ^= 0x01
    held.write_bytes(bytes(tampered))
    with pytest.raises(CalibrationLockError):
        verify_held_out_lock(held, lock)

    held.write_bytes(payload)
    assert verify_held_out_lock(held, lock) == digest
    lock.unlink()
    with pytest.raises(CalibrationLockError):
        verify_held_out_lock(held, lock)
    assert issubclass(CalibrationLockError, RuntimeError)
