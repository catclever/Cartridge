"""
Unit Tests for Consolidated Shared Infrastructure Libraries (`pipeline/libs/`):
  1. `pipeline.libs.text_utils`: `chunk_book_text`, `match_entity_aliases`, `dedup_terms`,
     `detect_book_language`, `resolve_book_language`, `resolve_book_path`.
  2. `pipeline.libs.llm_client`: `strip_json_fences`, `parse_llm_json_dict`, `run_coro_sync`,
     `call_chat_maybe_async`.
  3. `pipeline.libs.hf_resolver`: `default_hf_cache_roots`, `pick_hf_snapshot_dir`,
     `iter_hf_repo_snapshot_dirs`, `find_cached_model_path`, `normalize_model_stem`,
     `extract_model_identifier`, `validate_v2_1_precision`.
"""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from typing import Any, Dict, List
from unittest.mock import patch

_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_TESTS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.libs.hf_resolver import (
    default_hf_cache_roots,
    extract_model_identifier,
    find_cached_model_path,
    iter_hf_repo_snapshot_dirs,
    normalize_model_stem,
    pick_hf_snapshot_dir,
    validate_v2_1_precision,
)
from pipeline.libs.llm_client import (
    call_chat_maybe_async,
    parse_llm_json_dict,
    run_coro_sync,
    strip_json_fences,
)
from pipeline.libs.text_utils import (
    chunk_book_text,
    dedup_terms,
    detect_book_language,
    match_entity_aliases,
    resolve_book_language,
    resolve_book_path,
)


class _SyncFakeLLM:
    def __init__(self, reply: str = '{"ok": true}'):
        self.reply = reply
        self.calls: List[Dict[str, Any]] = []

    def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return self.reply


class _AsyncFakeLLM:
    def __init__(self, reply: str = '{"ok": "async"}'):
        self.reply = reply
        self.calls: List[Dict[str, Any]] = []

    async def chat(self, messages: List[Dict[str, str]], **kwargs: Any) -> str:
        await asyncio.sleep(0)
        self.calls.append({"messages": messages, "kwargs": kwargs})
        return self.reply


class TestSharedTextUtils(unittest.TestCase):
    def test_chunk_book_text_overlap_and_boundary_snapping(self):
        self.assertEqual(chunk_book_text("   "), [])
        short = "小王子住在一颗还没有房子大的星球上。"
        self.assertEqual(chunk_book_text(short, chunk_chars=500, chunk_overlap=50), [short])

        para = "第一句话很温柔。第二句话写着沙漠里的星星。\n\n"
        long_book = para * 40
        chunks = chunk_book_text(long_book, chunk_chars=220, chunk_overlap=40)
        self.assertGreater(len(chunks), 2)
        for ch in chunks[:-1]:
            self.assertLessEqual(len(ch), 220)
            self.assertTrue(ch.endswith("。"))

    def test_match_entity_aliases_boundary_and_excludes(self):
        aliases = ["George Weasley", "George", "乔治"]
        excludes = ["George Washington", "乔治·华盛顿"]
        self.assertTrue(match_entity_aliases("George opened a joke shop.", aliases, excludes))
        self.assertTrue(
            match_entity_aliases("Look at George's fireworks!", aliases, exclude_aliases=excludes)
        )
        self.assertTrue(match_entity_aliases("乔治笑了笑。", aliases, excludes))
        self.assertFalse(match_entity_aliases("Georgia summer rain", aliases, excludes))
        self.assertFalse(match_entity_aliases("Georgetown University", aliases, excludes))
        self.assertFalse(match_entity_aliases("George Washington crossed the river.", aliases, excludes))
        self.assertFalse(match_entity_aliases("乔治·华盛顿发表演讲。", aliases, excludes))

    def test_dedup_terms_and_language_detection(self):
        self.assertEqual(
            dedup_terms([" Little Prince ", "little prince", "", "Rose", "ROSE", "小王子", "小王子"]),
            ["Little Prince", "Rose", "小王子"],
        )
        self.assertEqual(detect_book_language("小王子望着晚霞，想起那朵骄傲的玫瑰。"), "zh")
        self.assertEqual(detect_book_language("Once when I was six years old I saw a picture."), "en")
        self.assertEqual(detect_book_language("", default="zh"), "zh")
        self.assertEqual(detect_book_language("", default="en"), "en")
        self.assertEqual(resolve_book_language("Hello world", "zh"), "zh")
        with self.assertRaises(ValueError):
            resolve_book_language("Hello", "de")

    def test_resolve_book_path_literal_and_input_root(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            input_dir = os.path.join(tmpdir, "input")
            os.makedirs(input_dir)
            book_file = os.path.join(input_dir, "demo_book.txt")
            with open(book_file, "w", encoding="utf-8") as f:
                f.write("demo")

            self.assertEqual(resolve_book_path(book_file), book_file)
            self.assertEqual(resolve_book_path("demo_book.txt", input_root=input_dir), book_file)
            with self.assertRaises(FileNotFoundError):
                resolve_book_path("missing_book_xyz.txt", input_root=input_dir)


class TestSharedLLMClientHelpers(unittest.TestCase):
    def test_strip_fences_and_parse_llm_json_dict(self):
        fenced = '```json\n{"pairs": [{"pos": "a", "neg": "b"}]}\n```'
        self.assertEqual(strip_json_fences(fenced), '{"pairs": [{"pos": "a", "neg": "b"}]}')
        self.assertEqual(parse_llm_json_dict(fenced)["pairs"][0]["pos"], "a")

        noisy = 'Sure! Here is the JSON:\n{"winner": "A", "score": 9}\nThanks!'
        self.assertEqual(parse_llm_json_dict(noisy), {"winner": "A", "score": 9})

        self.assertEqual(parse_llm_json_dict("unparseable"), {})
        self.assertIsNone(parse_llm_json_dict("unparseable", default=None))
        self.assertEqual(parse_llm_json_dict("{}", default=None), {})
        self.assertEqual(
            parse_llm_json_dict("```json\n[1, 2]\n```", wrap_list_key="items"),
            {"items": [1, 2]},
        )

    def test_run_coro_sync_and_call_chat_maybe_async(self):
        sync_llm = _SyncFakeLLM('{"sync": 1}')
        async_llm = _AsyncFakeLLM('{"async": 2}')

        out_sync = run_coro_sync(
            call_chat_maybe_async(sync_llm, "sys_p", "usr_p", temperature=0.1, json_mode=True)
        )
        self.assertEqual(parse_llm_json_dict(out_sync), {"sync": 1})
        self.assertEqual(
            sync_llm.calls[0]["messages"],
            [{"role": "system", "content": "sys_p"}, {"role": "user", "content": "usr_p"}],
        )

        # Also verify nested running-loop execution via run_coro_sync
        async def _inside_running_loop() -> str:
            return run_coro_sync(
                call_chat_maybe_async(
                    async_llm,
                    [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}],
                )
            )

        out_nested = asyncio.run(_inside_running_loop())
        self.assertEqual(parse_llm_json_dict(out_nested), {"async": 2})


class TestSharedHFResolver(unittest.TestCase):
    def test_precision_guard_and_model_stem_normalization(self):
        for bad in ("4bit", "4-bit", "int4", "nf4", "fp4", "Qwen/Qwen3-8B-MLX-4bit", "model_int4"):
            with self.assertRaises(ValueError):
                validate_v2_1_precision(bad)
        for ok in ("8bit", "bf16", "fp16", "auto", "Qwen/Qwen3-8B", "Qwen3-8B-8bit"):
            validate_v2_1_precision(ok)

        self.assertEqual(normalize_model_stem("Qwen/Qwen3-8B-MLX-8bit"), "qwen3-8b")
        self.assertEqual(normalize_model_stem("models--Qwen--Qwen3-8B"), "qwen3-8b")
        self.assertIn(
            "qwen3-8b",
            extract_model_identifier("/cache/hub/models--Qwen--Qwen3-8B/snapshots/abcdef"),
        )

    def test_hf_cache_roots_and_snapshot_lookup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_a = os.path.join(tmpdir, "custom_a")
            custom_b = os.path.join(tmpdir, "custom_b")
            hf_home = os.path.join(tmpdir, "hf_home")
            snap_dir = os.path.join(
                custom_a, "models--Qwen--Qwen3-8B", "snapshots", "123456abcdef"
            )
            os.makedirs(snap_dir)
            with open(os.path.join(snap_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model_type": "qwen3"}, f)

            env_patch = {
                "CARTRIDGE_HF_CACHE_DIRS": os.pathsep.join([custom_a, custom_b]),
                "HF_HOME": hf_home,
                "HUGGINGFACE_HUB_CACHE": os.path.join(tmpdir, "hub_cache"),
            }
            with patch.dict(os.environ, env_patch, clear=False):
                roots = default_hf_cache_roots()
                self.assertEqual(roots[0], os.path.abspath(custom_a))
                self.assertEqual(roots[1], os.path.abspath(custom_b))
                self.assertIn(os.path.abspath(os.path.join(hf_home, "hub")), roots)

                self.assertEqual(
                    pick_hf_snapshot_dir(os.path.join(custom_a, "models--Qwen--Qwen3-8B")),
                    snap_dir,
                )
                self.assertIn(snap_dir, iter_hf_repo_snapshot_dirs("Qwen/Qwen3-8B"))
                self.assertEqual(find_cached_model_path("Qwen/Qwen3-8B"), snap_dir)


if __name__ == "__main__":
    unittest.main()
