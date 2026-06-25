from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2


def ensure_acl_env() -> None:
    toolkit = Path("/usr/local/Ascend/ascend-toolkit/latest")
    candidates = [
        toolkit / "python" / "site-packages",
        Path("/usr/local/Ascend/ascend-toolkit/7.0.RC1/python/site-packages"),
    ]
    python_paths = os.environ.get("PYTHONPATH", "").split(":") if os.environ.get("PYTHONPATH") else []
    changed = False
    for candidate in candidates:
        if candidate.exists() and str(candidate) not in python_paths:
            python_paths.insert(0, str(candidate))
            changed = True
    if changed:
        os.environ["PYTHONPATH"] = ":".join(python_paths)

    lib_candidates = [
        toolkit / "lib64",
        Path("/usr/local/Ascend/ascend-toolkit/7.0.RC1/lib64"),
        Path("/usr/local/Ascend/driver/lib64"),
    ]
    ld_paths = os.environ.get("LD_LIBRARY_PATH", "").split(":") if os.environ.get("LD_LIBRARY_PATH") else []
    changed = False
    for candidate in lib_candidates:
        if candidate.exists() and str(candidate) not in ld_paths:
            ld_paths.insert(0, str(candidate))
            changed = True
    if changed:
        os.environ["LD_LIBRARY_PATH"] = ":".join(ld_paths)


def check_ret(ret: int, action: str) -> None:
    if ret != 0:
        raise RuntimeError(f"{action} failed, ret={ret}")


def _dims_to_shape(dims_result: Any) -> tuple[int, ...]:
    dims = dims_result[0] if isinstance(dims_result, tuple) else dims_result
    values = dims.get("dims", []) if isinstance(dims, dict) else []
    return tuple(int(value) for value in values)


class OmModel:
    def __init__(self, model_path: str | Path, device_id: int = 0) -> None:
        ensure_acl_env()
        import acl

        self.acl = acl
        self.model_path = str(model_path)
        self.device_id = device_id
        self.context = None
        self.model_id = None
        self.desc = None
        self.loaded = False

    def __enter__(self) -> "OmModel":
        acl = self.acl
        check_ret(acl.init(), "acl.init")
        check_ret(acl.rt.set_device(self.device_id), "acl.rt.set_device")
        self.context, ret = acl.rt.create_context(self.device_id)
        check_ret(ret, "acl.rt.create_context")
        self.model_id, ret = acl.mdl.load_from_file(self.model_path)
        check_ret(ret, "acl.mdl.load_from_file")
        self.desc = acl.mdl.create_desc()
        check_ret(acl.mdl.get_desc(self.desc, self.model_id), "acl.mdl.get_desc")
        self.loaded = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        acl = self.acl
        if self.desc is not None:
            acl.mdl.destroy_desc(self.desc)
            self.desc = None
        if self.model_id is not None:
            acl.mdl.unload(self.model_id)
            self.model_id = None
        if self.context is not None:
            acl.rt.destroy_context(self.context)
            self.context = None
        acl.rt.reset_device(self.device_id)
        acl.finalize()
        self.loaded = False

    def input_shape(self, index: int = 0) -> tuple[int, ...]:
        return _dims_to_shape(self.acl.mdl.get_input_dims(self.desc, index))

    def output_shape(self, index: int = 0) -> tuple[int, ...]:
        return _dims_to_shape(self.acl.mdl.get_output_dims(self.desc, index))

    def run(self, input_tensor: np.ndarray) -> list[np.ndarray]:
        if not self.loaded:
            raise RuntimeError("OM model is not loaded")
        acl = self.acl
        input_tensor = np.ascontiguousarray(input_tensor.astype(np.float32, copy=False))
        input_size = int(input_tensor.nbytes)
        input_buffer, ret = acl.rt.malloc(input_size, ACL_MEM_MALLOC_HUGE_FIRST)
        check_ret(ret, "acl.rt.malloc input")
        input_dataset = acl.mdl.create_dataset()
        output_dataset = acl.mdl.create_dataset()
        output_buffers: list[tuple[Any, int, tuple[int, ...]]] = []
        try:
            input_ptr = acl.util.numpy_to_ptr(input_tensor)
            check_ret(
                acl.rt.memcpy(input_buffer, input_size, input_ptr, input_size, ACL_MEMCPY_HOST_TO_DEVICE),
                "acl.rt.memcpy input",
            )
            input_data = acl.create_data_buffer(input_buffer, input_size)
            _, ret = acl.mdl.add_dataset_buffer(input_dataset, input_data)
            check_ret(ret, "acl.mdl.add_dataset_buffer input")

            output_count = acl.mdl.get_num_outputs(self.desc)
            for index in range(output_count):
                output_size = acl.mdl.get_output_size_by_index(self.desc, index)
                output_buffer, ret = acl.rt.malloc(output_size, ACL_MEM_MALLOC_HUGE_FIRST)
                check_ret(ret, f"acl.rt.malloc output {index}")
                output_data = acl.create_data_buffer(output_buffer, output_size)
                _, ret = acl.mdl.add_dataset_buffer(output_dataset, output_data)
                check_ret(ret, f"acl.mdl.add_dataset_buffer output {index}")
                output_buffers.append((output_buffer, output_size, self.output_shape(index)))

            check_ret(acl.mdl.execute(self.model_id, input_dataset, output_dataset), "acl.mdl.execute")

            outputs: list[np.ndarray] = []
            for output_buffer, output_size, shape in output_buffers:
                host = np.empty(output_size // np.dtype(np.float32).itemsize, dtype=np.float32)
                host_ptr = acl.util.numpy_to_ptr(host)
                check_ret(
                    acl.rt.memcpy(host_ptr, output_size, output_buffer, output_size, ACL_MEMCPY_DEVICE_TO_HOST),
                    "acl.rt.memcpy output",
                )
                outputs.append(host.reshape(shape))
            return outputs
        finally:
            for dataset in (input_dataset, output_dataset):
                if dataset is not None:
                    count = acl.mdl.get_dataset_num_buffers(dataset)
                    for index in range(count):
                        data_buffer = acl.mdl.get_dataset_buffer(dataset, index)
                        if data_buffer:
                            acl.destroy_data_buffer(data_buffer)
                    acl.mdl.destroy_dataset(dataset)
            for output_buffer, _, _ in output_buffers:
                acl.rt.free(output_buffer)
            acl.rt.free(input_buffer)
