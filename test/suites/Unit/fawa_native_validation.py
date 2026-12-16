# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run with a locally built Pipeline extension and ASU plugin using simu/fake."""

from __future__ import annotations

import argparse
import ast
import copy
import gc
import importlib.util
import logging
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from textwrap import dedent
from threading import Barrier
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import numpy as np


class Tensor:
    def __init__(self, data):
        self.data = data

    def untyped_storage(self):
        return NS(
            data_ptr=lambda: self.data.ctypes.data, nbytes=lambda: self.data.nbytes
        )


def load_worker(repo, extension, plugin):
    """Run production Worker methods without importing vLLM or initializing a device."""
    ucm = sys.modules["ucm"] = ModuleType("ucm")
    ucm.__path__ = [str(repo / "ucm")]
    sys.modules["ucm.logger"] = NS(init_logger=logging.getLogger)
    sys.modules["torch"] = NS(Tensor=Tensor)
    name = "ucm.store.pipeline.ucmpipelinestore"
    spec = importlib.util.spec_from_file_location(name, extension)
    host = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(host)

    from ucm.integration.vllm.rank_consistency import RankConsistencyManager
    from ucm.store.factory_v1 import UcmConnectorFactoryV1
    from ucm.store.pipeline.connector import UcmPipelineStoreBuilder

    # Resolve the out-of-tree plugin, retaining the real factory, binding and Stack.
    UcmPipelineStoreBuilder.registry_["ASU"] = lambda config, pipeline: pipeline.Stack(
        "Asu", str(plugin), config
    )
    folder = repo / "ucm/integration/vllm"

    def read_class(filename, name):
        tree = ast.parse((folder / filename).read_text(encoding="utf-8"))
        return next(n for n in tree.body if getattr(n, "name", "") == name)

    cls = read_class("hma_connector.py", "UCMFAWAConnector")
    parent = read_class("ucm_connector.py", "UCMDirectConnector")
    methods = {
        "register_kv_caches",
        "_store_tensor_size_list",
        "_create_fa_store",
        "_create_wa_store",
        "_base_store_config",
        "_namespace_storage_backends",
        "_store_gpu_buffers",
        "_create_store",
        "_summarize_store_config",
        "start_load_kv",
        "_submit_load_task",
        "_record_fawa_load_error",
        "_poll_pending_fawa_loads",
        "_wait_all_load_task",
        "_drain_best_effort_dump_tasks",
        "shutdown",
        "get_finished",
        "get_transfer_results",
        "_get_event_handle",
        "_poll_load_task",
        "_release_bound_async_load_event",
        "_release_async_load_event",
    }
    cls.bases = []
    cls.body = [n for n in cls.body if getattr(n, "name", "") in methods]
    methods -= {n.name for n in cls.body}
    cls.body.extend(n for n in parent.body if getattr(n, "name", "") in methods)
    scope = dict(
        globals(),
        KVConnectorMetadata=object,
        KVConnectorTransferResults=NS,
        KVConnectorRole=NS(WORKER="worker", SCHEDULER="scheduler"),
        UcmConnectorFactoryV1=UcmConnectorFactoryV1,
        torch=sys.modules["torch"],
        logger=logging.getLogger("fawa"),
        ucmmetrics=NS(update_stats=lambda _: None),
        _use_ucm_connector_cpu_affinity=lambda: False,
        _get_store_gc_block_size=lambda *args: args[-1],
        round_up=lambda n, a: (n + a - 1) // a * a,
        create_device=lambda: NS(synchronize=lambda: None),
        KVCacheGroupLayout=lambda caches, **kw: NS(
            kvcaches=caches, segment_tensor_size_list=lambda *args: [512]
        ),
    )
    meta = [
        read_class("hma_connector.py", name)
        for name in (
            "FAWALoadTask",
            "FAWAPendingLoad",
            "FAWARequestDispatchMeta",
            "UCMFAWAConnectorMetadata",
        )
    ]
    exec(
        compile(
            ast.Module(body=meta + [cls], type_ignores=[]), "hma_connector.py", "exec"
        ),
        scope,
    )
    return NS(**scope, RankConsistencyManager=RankConsistencyManager)


def reject(fn, message=None):
    try:
        fn()
    except (RuntimeError, ValueError, TypeError) as error:
        if message:
            assert message in str(error), str(error)
        return str(error)
    raise AssertionError("operation unexpectedly succeeded")


def validate_namespace_map(stack, directory, key):
    from ucm.utils import Config

    config_path = directory / "namespace-map.yaml"

    def load_config(ids):
        config_path.write_text(
            dedent(
                f"""\
                ucm_connectors:
                  - ucm_connector_name: UcmPipelineStore
                    ucm_connector_config:
                      store_pipeline: ASU
                      asu_shared_client: true
                      kv_ns_ids: {ids}
                      asu_ids: [1]
                      asu_trans_provider_backend: fake
                      store_health: {{enabled: false}}
                      enable_metrics: false
                      tensor_layout: hma
                      tensor_size_list: [512]
                      shard_size: 4096
                      block_size: 4096
                """
            ),
            encoding="utf-8",
        )
        return Config.load_ucm_config_from_yaml(str(config_path))["ucm_connectors"][0][
            "ucm_connector_config"
        ]

    config = load_config("{'*_fa': '100', '*_wa': '101', 'explicit_writer_csa': '102'}")
    # Physical NSIDs from xxHash32 of the decimal text with seed 5381.
    expected = {"fa": (3487791290, 17), "wa": (1384650386, 34), "csa": (2006585211, 51)}
    buffers = {member: np.zeros(4096, dtype=np.uint8) for member in expected}
    backend, fresh_backend = directory / "explicit", directory / "explicit-fresh"
    backend.mkdir()
    fresh_backend.mkdir()

    # Emulate a connector that creates three Stores with the same YAML config.
    def create_member(member, group, path, store_config=config):
        buf = buffers[member]
        return stack(
            dict(
                store_config,
                unique_id=f"{group}_{member}",
                asu_fake_backend_path=str(path),
                device_id=0,
                gpu_kv_buffer_addrs=[buf.ctypes.data],
                gpu_kv_buffer_sizes=[buf.nbytes],
            )
        )

    write_order = ("csa", "wa", "fa")
    writers = [
        create_member(member, "explicit_writer", backend if i == 0 else fresh_backend)
        for i, member in enumerate(write_order)
    ]
    for member, store in zip(write_order, writers):
        namespace, value = expected[member]
        buf = buffers[member]
        assert store.lookup(key).tolist() == [False]
        buf[:512] = value
        store.wait(store.dump_data(key, [0], [[buf.ctypes.data]]))
        assert len(list((backend / f"asu-{namespace}").glob("*.bin"))) == 1

    unshared = dict(config, asu_shared_client=False)
    readers = [
        create_member(member, "explicit_writer", backend, unshared)
        for member in expected
    ]
    for member, store in zip(expected, readers):
        buf = buffers[member]
        buf[:512] = 0
        assert store.lookup(key).tolist() == [True]
        store.wait(store.load_data(key, [0], [[buf.ctypes.data]]))
        assert np.all(buf[:512] == expected[member][1])

    # Existing readers and writers remain live while a new group starts.
    fresh = [
        create_member(member, "explicit_writer", fresh_backend)
        for member in ("fa", "csa")
    ]
    assert all(store.lookup(key).tolist() == [False] for store in fresh)
    assert all(store.lookup(key).tolist() == [True] for store in readers)

    for ids in ("{'*_fa': 100}", "{1: '100'}", "{'*_fa': false}", "[100, 101]"):
        reject(
            lambda: create_member("fa", "explicit_writer", backend, load_config(ids))
        )
    for shared in (False, True):
        single = dict(load_config("{'*': '100'}"), asu_shared_client=shared)
        wildcard = create_member("fa", "single", backend, single)
        assert wildcard.lookup(key).tolist() == [True]
    physical = create_member("fa", "single", backend, dict(unshared, kv_ns_ids=[100]))
    assert physical.lookup(key).tolist() == [False]
    default = dict(unshared)
    del default["kv_ns_ids"]
    single = create_member("fa", "single", backend, default)
    single.wait(single.dump_data(key, [0], [[buffers["fa"].ctypes.data]]))
    assert len(list((backend / "asu-0").glob("*.bin"))) == 1
    shared_default = dict(default, asu_shared_client=True)
    reject(lambda: create_member("fa", "single", backend, shared_default))
    print(
        "PASS T6 YAML FA/WA/CSA, exact and suffix keys, shared writes, unshared reads"
    )


def validate(env, directory, baseline):
    key = [b"x" * 16]
    a, b = [np.zeros(8192, dtype=np.uint8) for _ in range(2)]

    def worker(shared=True, *, fa_only=False, before_bad_wa=None):
        backend = directory / ("shared" if shared else "legacy")
        backend.mkdir(exist_ok=True)
        w = env.UCMFAWAConnector()
        w._role, w.device_id, w.unique_id = "worker", 0, "engine"
        w.connector_configs = [
            {
                "ucm_connector_name": "UcmPipelineStore",
                "ucm_connector_config": {
                    "store_pipeline": "ASU",
                    "asu_shared_client": shared,
                    "kv_ns_ids": (
                        {"*_fawa_fa": "0", "*_fawa_wa": "4294967295"}
                        if shared
                        else [0, 2**32 - 1]
                    ),
                    "asu_ids": [1],
                    "asu_ips": ["fake_backend"],
                    "asu_ports": [19001],
                    "asu_trans_provider_backend": "fake",
                    "asu_fake_backend_path": str(backend),
                    "store_health": {"enabled": False},
                    "enable_metrics": False,
                },
            }
        ]
        w._gc_owner = w.is_mla = w.enable_event_sync = False
        w.is_ascend_v41_layout = w.is_ascend_layout = w.is_v41_layout = False
        w._get_world_size = lambda: 1
        w._configure_numa_placement = w._set_default_shm_buffer_capacity = (
            lambda _: None
        )
        w._publish_block_size = lambda *args, **kw: None
        w.file_size = {"FA": 4096, "WA": 4096}
        w.fa_group_ids, w.window_group_ids = (0,), () if fa_only else (1,)
        w.transient_group_ids, w.whole_page_sizes, w.group_layouts = set(), {}, {}
        w.group_metas = {
            i: NS(tail_tokens=64, tail_blocks=1, token_block_size=64) for i in (0, 1)
        }
        w._kv_cache_config = NS(
            kv_cache_tensors=[],
            kv_cache_groups=[
                NS(layer_names=[name], kv_cache_spec=NS(block_size=64))
                for name in ("fa", "wa")
            ],
        )
        if before_bad_wa is not None:
            store_gpu_buffers = w._store_gpu_buffers

            def store_ranges(group_ids):
                if group_ids == w.window_group_ids:
                    before_bad_wa(w.fa_store)
                    return [b.ctypes.data], [-1]
                return store_gpu_buffers(group_ids)

            w._store_gpu_buffers = store_ranges
        w.register_kv_caches({"fa": Tensor(a), "wa": Tensor(b)})
        return w

    def stack(config):
        return env.UcmConnectorFactoryV1.create_connector("UcmPipelineStore", config)

    for shared in [False] if baseline else [False, True]:
        w = worker(shared)
        fa, wa = w.fa_store, w.wa_store
        buffers = [(fa, a, 17 if shared else 51), (wa, b, 34 if shared else 68)]
        for store, buf, value in buffers:
            assert store.lookup(key).tolist() == [False]
            buf[:512] = value
            store.wait(
                store.dump_data(key, [0], [[buf.ctypes.data]], w._get_event_handle())
            )
        for store, buf, value in buffers:
            assert store.lookup(key).tolist() == [True]
            buf[1024:1536] = 0
            store.wait(store.load_data(key, [0], [[buf.ctypes.data + 1024]]))
            assert np.all(buf[1024:1536] == value)
        backend = Path(fa.config["asu_fake_backend_path"])
        # Shared mode hashes the decimal texts "0" and "4294967295" with seed 5381.
        physical_nsids = (1491261040, 4173614456) if shared else (0, 2**32 - 1)
        for ns in physical_nsids:
            assert len(list((backend / f"asu-{ns}").glob("*.bin"))) == 1
        print(
            f"PASS T1 shared={shared}, physical NSIDs {physical_nsids[0]}/{physical_nsids[1]}, "
            f"same key bytes, payloads {buffers[0][2]}/{buffers[1][2]}"
        )
    if baseline:
        return

    cfg_f, cfg_w = fa.config, wa.config
    assert cfg_f["gpu_kv_buffer_addrs"] == [a.ctypes.data]
    assert cfg_w["gpu_kv_buffer_addrs"] == [b.ctypes.data]
    empty = directory / "empty"
    empty.mkdir()

    def alternate(config):
        return dict(config, asu_fake_backend_path=str(empty))

    def assert_fresh(config):
        # A reused client would see the populated backend of the prior Store.
        assert stack(alternate(config)).lookup(key).tolist() == [False]

    reverse = stack(cfg_w)
    assert stack(alternate(cfg_f)).lookup(key).tolist() == [True]
    assert_fresh(cfg_w)
    expired = stack(cfg_f)
    del expired
    gc.collect()
    assert_fresh(cfg_w)
    alone = worker(fa_only=True)
    assert alone.wa_store is None and alone.fa_store.lookup(key).tolist() == [True]
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(assert_fresh, cfg_w).result()
    partner = stack(alternate(cfg_w))
    del alone
    assert partner.lookup(key).tolist() == [True]
    first = stack(cfg_w)
    duplicate = stack(alternate(cfg_w))
    assert (
        duplicate.lookup(key).tolist() == stack(cfg_f).lookup(key).tolist() == [False]
    )
    assert first.lookup(key).tolist() == reverse.lookup(key).tolist() == [True]
    scheduler = worker(fa_only=True)
    scheduler._role = "scheduler"
    scheduler.window_group_ids = (1,)
    sf = scheduler._create_fa_store(None)
    sw = scheduler._create_wa_store(None)
    assert "device_id" not in sf.config and sf.lookup(key).tolist() == [True]
    assert sw.lookup(key).tolist() == [True]
    print(
        "PASS T2 Worker FA-only, WA-first, thread isolation, duplicate starts fresh, Scheduler"
    )

    for addr, size in ((0, 0), (-1, 512), (4096, -1)):
        invalid = {"gpu_kv_buffer_addrs": [addr], "gpu_kv_buffer_sizes": [size]}
        reject(lambda: stack(sf.config | invalid), "invalid GPU KV cache range")
        assert_fresh(sw.config)
        valid_fa = stack(sf.config)
        reject(lambda: stack(sw.config | invalid), "invalid GPU KV cache range")
        assert_fresh(sw.config)
        del valid_fa
    print(
        "PASS Scheduler FA/WA reject invalid ranges and consume the pending candidate"
    )
    for invalid in (0, 1, "true", "false"):
        first = stack(cfg_f)
        reject(lambda: stack(dict(cfg_f, asu_shared_client=invalid)))
        assert_fresh(cfg_w)
    for shared in (False, True):
        missing = dict(cfg_f, asu_shared_client=shared)
        del missing["kv_ns_ids"]
        reject(lambda: stack(missing))
        for ids in (
            {},
            {"*": "one"},
            {"*_fawa_fa": "one"},
            {"*_fawa_FA": "one", "*_wa": "two"},
            {"*_fa": "one", "engine_fawa_fa": "two"},
            {"*_fa": "one", "engine*wa": "two"},
            {"*_fa": "one", "**_wa": "two"},
            {"*_fa": "one", "*_wa": "one"},
            {"*_fa": "", "*_wa": "two"},
        ):
            reject(lambda: stack(dict(missing, kv_ns_ids=ids)), "kv_ns_ids")
    for patch in (
        {"unique_id": "engine_fawa_wa_extra"},
        {"unique_id": ""},
        {"kv_ns_ids": [0, 2**32 - 1]},
        {"kv_ns_ids": [1]},
        {"kv_ns_ids": ["bad"]},
        {"kv_ns_ids": [1, "bad"]},
        # A parser that stops at the bad entry would leave a valid FAWA mapping.
        {"kv_ns_ids": {"*_fawa_wa": "4294967295", "*_fawa_fa": "0", "*_csa": 102}},
        {"kv_ns_ids": {"*_fawa_wa": "4294967295", 1: "0"}},
        {"kv_ns_ids": None},
        {"kv_ns_ids": {"*_fa": "one", "*_wa": "one"}},
        {"asu_wait_timeout_ms": 0},
        {"asu_ids": [-1]},
    ):
        first = stack(cfg_f)
        reject(lambda: stack(cfg_w | patch))
        assert_fresh(cfg_w)
        assert first.lookup(key).tolist() == [True]
    first = stack(cfg_f)
    changed = cfg_w["kv_ns_ids"] | {"*_fawa_fa": "new"}
    assert_fresh(dict(cfg_w, kv_ns_ids=changed))
    first = stack(cfg_f)
    independent = stack(dict(cfg_w, asu_shared_client=False))
    assert_fresh(cfg_w)
    assert independent.lookup(key).tolist() == [True]
    independent_key = [b"y" * 16]
    assert independent.lookup(independent_key).tolist() == [False]
    b[2048:2560] = 85
    independent.wait(
        independent.dump_data(independent_key, [0], [[b.ctypes.data + 2048]])
    )
    assert independent.lookup(independent_key).tolist() == [True]
    # No prefix isolation: a different rule in the same map can join on this thread.
    first = stack(dict(cfg_f, unique_id="A_fawa_fa"))
    partner = stack(
        dict(
            alternate(cfg_w),
            unique_id="B_fawa_wa",
            kv_ns_ids=dict(reversed(cfg_w["kv_ns_ids"].items())),
            asu_client_id="other",
            asu_wait_timeout_ms=1500,
            asu_ids=[2],
        )
    )
    assert first.lookup(key).tolist() == partner.lookup(key).tolist() == [True]
    assert partner.lookup(independent_key).tolist() == [True]
    b[2048:2560] = 0
    partner.wait(partner.load_data(independent_key, [0], [[b.ctypes.data + 2048]]))
    assert np.all(b[2048:2560] == 85)
    print("PASS T3 validation, reordered mapping, cross-prefix reuse, unshared writes")

    for name, wa_range, peer_only in (
        ("same", (0, 4096), (None, None)),
        ("contained", (1024, 2048), (None, 0)),
        ("partial", (2048, 6144), (4096, 0)),
        ("expanded", (0, 8192), (4096, None)),
    ):
        backend = directory / f"ranges-{name}"
        backend.mkdir()
        local = np.zeros(8192 + 512, dtype=np.uint8)
        base = local.ctypes.data
        ranges = ((0, 4096), wa_range)
        stores = [
            stack(
                config
                | {
                    "asu_fake_backend_path": str(backend),
                    "gpu_kv_buffer_addrs": [base + start],
                    "gpu_kv_buffer_sizes": [end - start],
                }
            )
            for config, (start, end) in zip((cfg_f, cfg_w), ranges)
        ]
        for store, (start, end), other_offset, value in zip(
            stores, ranges, peer_only, (17, 34)
        ):
            assert store.lookup(key).tolist() == [False]
            local[start : start + 512] = value
            store.wait(store.dump_data(key, [0], [[base + start]]))
            assert store.lookup(key).tolist() == [True]
            local[end - 512 : end] = 0
            store.wait(store.load_data(key, [0], [[base + end - 512]]))
            assert np.all(local[end - 512 : end] == value)
            for offset in (end - 511, other_offset):
                if offset is not None:
                    reject(lambda: store.load_data(key, [0], [[base + offset]]))
                    reject(lambda: store.dump_data(key, [0], [[base + offset]]))
        print(
            f"PASS T4a {name} FA={ranges[0]} WA={ranges[1]}, round trips at bounds, "
            f"one-byte overruns rejected, peer-only rejection offsets={peer_only}"
        )
        del stores, store

    submitted = []

    def submit_fa(fa_store):
        a[2048:2560] = 0
        task = fa_store.load_data(key, [0], [[a.ctypes.data + 2048]])
        submitted.append((fa_store, task))

    reject(lambda: worker(before_bad_wa=submit_fa), "invalid GPU KV cache range")
    ((first, task),) = submitted
    assert_fresh(cfg_w)
    first.check(task)
    first.wait(task)
    assert np.all(a[2048:2560] == 17)
    print("PASS T4a Worker WA config failure propagated, candidate consumed, FA task drained")

    # Use a real invalid WA address to fail the second submit after FA was accepted.
    w = worker()
    w._pending_fawa_loads, w.tp_dump_tasks = {}, {}
    w._finished_async_load_req_ids, w._failed_fawa_loads, w._async_dump_req_ids = (
        set(),
        set(),
        set(),
    )
    w._async_load_timeout_s = 0
    w._rank_consistency = env.RankConsistencyManager(
        is_scheduler=False, use_consistency_manager=False
    )
    w._connector_worker_meta = NS(mark_failed=Mock())
    w._extract_fa_ptr = w._extract_wa_ptr = lambda *args: [[a.ctypes.data + 1024]]
    w.fa_store.wait = Mock(wraps=w.fa_store.wait)
    request = env.FAWARequestDispatchMeta(load_keys=key, load_async=True)
    w._get_connector_metadata = lambda: env.UCMFAWAConnectorMetadata(
        request_meta={"r": request}
    )
    a[1024:1536] = 0
    w.start_load_kv(None)
    pending = w._pending_fawa_loads["r"]
    assert pending.failed and len(pending.tasks) == 1
    accepted = pending.tasks[0].task
    deadline = time.monotonic() + 5
    while not (result := w.get_transfer_results(set())).finished_recving:
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert result.finished_recving == result.failed_recving == {"r"}
    w.shutdown()
    w.shutdown()
    assert w.fa_store.wait.call_args_list == [call(accepted)]
    assert np.all(a[1024:1536] == 17)
    print("PASS T4b failed WA submit, real FA Wait count=1, request reported failed")

    both_ready = Barrier(2, timeout=10)

    def pair(engine):
        fa_config, wa_config = (
            (cfg_f, alternate(cfg_w)) if engine == "A" else (alternate(cfg_f), cfg_w)
        )
        f = stack(dict(fa_config, unique_id=f"{engine}_fawa_fa"))
        both_ready.wait()
        w = stack(dict(wa_config, unique_id=f"{engine}_fawa_wa"))
        return f.lookup(key).tolist(), w.lookup(key).tolist()

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(pair, ("A", "B"))) == [
            ([True], [True]),
            ([False], [False]),
        ]
    print("PASS T5 two interleaved threads, each WA paired with its own FA")

    validate_namespace_map(stack, directory, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("repo", "extension", "plugin"):
        parser.add_argument("--" + opt, type=Path, required=True)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fawa-native-") as tmp:
        env = load_worker(
            args.repo.resolve(), args.extension.resolve(), args.plugin.resolve()
        )
        validate(env, Path(tmp), args.baseline)
        gc.collect()
