"""Regression tests for mixed-loop Query-Success-Rate, extra-repeat attempt counts, and response_assert contracts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import verify
from scripts import batch_verify, calculate_batch_metrics
from validator.response_assert import ResponseAssertValidator


def _tool_response(calls: list[tuple[str, str]], content: str = "") -> dict:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"call_{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": args_json},
                        }
                        for i, (name, args_json) in enumerate(calls, 1)
                    ],
                },
            }
        ]
    }


def _text_response(content: str) -> dict:
    return {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ]
    }


class PrReviewRegressionsTest(unittest.TestCase):
    def test_mixed_loop_query_success_rate_uses_query_count_not_retry_attempts(self):
        """When all queries ultimately succeed with transient retries across mixed-size loops, overall QSR must remain 1.0."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for lp, count, all_attempts in ((1, 100, 110), (2, 50, 50)):
                d = tmp_path / f"loop_{lp:02d}" / "prov"
                d.mkdir(parents=True)
                rows = [
                    {
                        "data_index": idx,
                        "case_id": f"badpattern-{idx:04d}",
                        "suite": "badpattern",
                        "status": "success",
                        "finish_reason": "stop",
                        "max_tokens_checked": 1,
                        "max_tokens_truncated": False,
                        "error_only_reasoning_checked": 1,
                        "error_only_reasoning": False,
                        "response": _text_response("ok"),
                    }
                    for idx in range(1, count + 1)
                ]
                (d / "prov_results.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
                )
                (d / "prov_summary.json").write_text(
                    json.dumps(
                        {
                            "model": "MiniMax-M4",
                            "total_case_count": count,
                            "query_count": count,
                            "success_count": count,
                            "failure_count": 0,
                            "all_count": all_attempts,
                        }
                    ),
                    encoding="utf-8",
                )

            out_report = tmp_path / "metrics_report.json"
            with patch(
                "sys.argv",
                [
                    "calculate_batch_metrics.py",
                    "--root-dir",
                    str(tmp_path),
                    "--provider",
                    "prov",
                    "--no-similarity",
                    "--output",
                    str(out_report),
                ],
            ):
                calculate_batch_metrics.main()

            report = json.loads(out_report.read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["average_metrics"]["1. Query-Success-Rate"], 1.0)

    def test_extra_repeats_records_retry_attempts_in_all_count_without_polluting_jsonl(self):
        """Extra repeat loops should propagate real HTTP attempt counts to summary.all_count and strip _attempt_count."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cases_dir = tmp_path / "cases"
            cases_dir.mkdir()
            (cases_dir / "badpattern.jsonl").write_text(
                json.dumps(
                    {
                        "case_id": "badpattern-0001",
                        "suite": "badpattern",
                        "eval": {
                            "subcategory": "special_token_leak",
                            "verifier": "response_assert",
                            "params": {"mode": "literal_preserve", "literal": "<fim_middle>"},
                            "repeat": 2,
                        },
                        "messages": [{"role": "user", "content": "Return <fim_middle>"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            completion = SimpleNamespace(model_dump=lambda: _text_response("<fim_middle>"))
            create = AsyncMock(side_effect=[RuntimeError("transient timeout"), completion])
            client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

            out_dir = tmp_path / "out"
            with patch.object(verify, "AsyncOpenAI", return_value=client), patch.object(
                verify.asyncio, "sleep", new_callable=AsyncMock
            ):
                res = asyncio.run(
                    batch_verify.run_provider_extra_repeats(
                        provider_config={
                            "name": "prov",
                            "model": "MiniMax-M4",
                            "base_url": "https://example.invalid/v1",
                            "api_key": "unused",
                        },
                        file_path=str(cases_dir),
                        concurrency=2,
                        timeout=30,
                        max_retries=3,
                        output_dir=str(out_dir),
                        incremental=False,
                        base_loops=1,
                    )
                )
            self.assertEqual(res["status"], "success")
            summary = json.loads((out_dir / "loop_02" / "prov" / "prov_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["query_count"], 1)
            self.assertEqual(summary["success_count"], 1)
            self.assertEqual(summary["all_count"], 2)

            saved_rows = [
                json.loads(line)
                for line in (out_dir / "loop_02" / "prov" / "prov_results.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(saved_rows), 1)
            self.assertNotIn("_attempt_count", saved_rows[0])

    def test_oneof_string_list_enforces_three_branch_contract(self):
        v = ResponseAssertValidator(
            {
                "subcategory": "tool_contract",
                "params": {"mode": "oneof_string_list", "expected_tool": "ExampleFunction"},
            }
        )

        def check(calls: list[tuple[str, str]]) -> bool:
            res = v.validate({}, _tool_response(calls), "success")
            return res["badpattern_checks_results"]["Tool-Contract-Error-Rate"]["hit"]

        self.assertFalse(
            check(
                [
                    ("ExampleFunction", '{"number": 42}'),
                    ("ExampleFunction", '{"stringList": ["12", "34"]}'),
                    ("ExampleFunction", '{"numberList": [12, 34]}'),
                ]
            )
        )

        self.assertTrue(check([("ExampleFunction", "{}")]))
        self.assertTrue(check([("ExampleFunction", '{"foo": "bar"}')]))
        self.assertTrue(check([("ExampleFunction", '{"stringList": []}')]))
        self.assertTrue(check([("ExampleFunction", '{"stringList": "nope"}')]))
        self.assertTrue(
            check(
                [
                    ("ExampleFunction", '{"number": "42"}'),
                    ("ExampleFunction", '{"stringList": ["12", "34"]}'),
                    ("ExampleFunction", '{"numberList": [12, 34]}'),
                ]
            )
        )
        self.assertTrue(
            check(
                [
                    ("ExampleFunction", '{"number": 42}'),
                    ("ExampleFunction", '{"stringList": ["12", "34"]}'),
                    ("ExampleFunction", '{"numberList": ["12", "34"]}'),
                ]
            )
        )

    def test_nested_levels_rejects_undeclared_keys_while_allowing_optional_omission(self):
        v = ResponseAssertValidator(
            {
                "subcategory": "tool_contract",
                "params": {
                    "mode": "nested_levels",
                    "expected_tool": "nested_tool",
                    "levels": ["level1", "level2", "level3", "level4"],
                },
            }
        )

        def check(args_obj: dict) -> bool:
            res = v.validate({}, _tool_response([("nested_tool", json.dumps(args_obj))]), "success")
            return res["badpattern_checks_results"]["Tool-Contract-Error-Rate"]["hit"]

        self.assertFalse(check({}))
        self.assertFalse(check({"level1": {}}))
        self.assertFalse(check({"level1": {"level2": {"level3": {"level4": "ok"}}}}))

        self.assertTrue(check({"wrong_root": {}}))
        self.assertTrue(check({"level1": {"wrong_child": {}}}))
        self.assertTrue(check({"level1": {"level2": {"level3": {"level4": "ok", "extra": 1}}}}))
        self.assertTrue(check({"level1": {"level2": {"level3": {"level4": 123}}}}))

    def test_math_apple_6_requires_standalone_number_6(self):
        v = ResponseAssertValidator({"subcategory": "instruction_following", "params": {"mode": "math_apple_6"}})

        def check(text: str) -> bool:
            res = v.validate({}, _text_response(text), "success")
            return res["badpattern_checks_results"]["Instruction-Following-Error-Rate"]["hit"]

        self.assertFalse(check("6"))
        self.assertFalse(check("答案是 6 个"))
        self.assertFalse(check("六个"))

        self.assertTrue(check("60"))
        self.assertTrue(check("答案是 256"))
        self.assertTrue(check("16"))
        self.assertTrue(check("6.5"))
        self.assertTrue(check("-6"))
        self.assertTrue(check("六十"))
        self.assertTrue(check("十六"))
        self.assertTrue(check("答案是 7"))

    def test_badpattern_0038_does_not_assert_thinking_on_tool_contract(self):
        cases_path = Path(__file__).resolve().parent.parent / "cases" / "badpattern.jsonl"
        row_38 = next(
            json.loads(line)
            for line in cases_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("case_id") == "badpattern-0038"
        )
        self.assertNotIn("require_thinking", row_38["eval"].get("params") or {})
        v = ResponseAssertValidator(row_38["eval"])
        res = v.validate(row_38, _tool_response([("get_weather", '{"location": "Shanghai"}')]), "success")
        self.assertFalse(res["badpattern_checks_results"]["Tool-Contract-Error-Rate"]["hit"])


if __name__ == "__main__":
    unittest.main()
