import argparse
import asyncio
import json
import os
import re
from datetime import datetime
from pathlib import Path

import megfile
from loguru import logger
from validator import JudgeRuntimeConfig
from verify import ValidatorRunner, _json_default, safe_jsonl_dumps


# Models that need a large output budget. See full rationale below — pass@10 on
# Together fp4 with the default max_tokens (~2048) silently truncated 49/53
# failures and dragged ToolCalls-Match-Rate down by ~4.4pp. Re-running with
# max_tokens=40960 lifted all metrics to passing. Only M3 is known to exhibit
# this footgun today; add other models here as new evidence arrives.
M3_MODEL_REGEX = re.compile(r"(?<![A-Za-z0-9])m(?:3|4)(?![A-Za-z0-9])", re.IGNORECASE)
M3_DEFAULT_MAX_TOKENS = 40960


def _maybe_force_m3_max_tokens(model: str, extra_body: dict) -> dict:
    """If `model` looks like an M3 / M4 deployment and the caller didn't already set a
    large-enough max_tokens, force it to M3_DEFAULT_MAX_TOKENS. Matches the
    'm3' or 'm4' token bounded by non-alphanumerics so 'gm3'/'pm4'/'rm3' do NOT trigger,
    but 'MiniMax-M4', 'MiniMax-M3', 'MiniMax-M3.1-Flash', 'minimax-m3-0603-fp4' all do.

    Returns the (possibly mutated) extra_body. The previous value, if any, is
    logged so caller intent stays auditable.
    """
    if not M3_MODEL_REGEX.search(model or ""):
        return extra_body
    if extra_body is None:
        extra_body = {}
    prev_max = extra_body.get("max_tokens")
    if not isinstance(prev_max, int) or prev_max < M3_DEFAULT_MAX_TOKENS:
        extra_body["max_tokens"] = M3_DEFAULT_MAX_TOKENS
        logger.info(
            f"🔒 [M3/M4 detected: {model}] Forced max_tokens={M3_DEFAULT_MAX_TOKENS} "
            f"(previous={prev_max!r}) to avoid length truncation"
        )
    return extra_body


async def run_provider_verification(
    provider_config: dict,
    file_path: str,
    concurrency: int,
    timeout: int,
    max_retries: int,
    output_dir: str,
    incremental: bool,
    stream: bool = False,
    debug: bool = False,
    openrouter_provider: str = None,
    api_format: str = "openai",
    extra_body: dict = None,
    suite: str = "all",
    judge_config: JudgeRuntimeConfig = None,
) -> dict:
    """Run verification for a single provider"""
    provider_name = provider_config["name"]
    logger.info(f"Starting verification for provider: {provider_name}")
    
    # Create separate output files for each provider
    output_file = os.path.join(output_dir, f"{provider_name}_results.jsonl")
    summary_file = os.path.join(output_dir, f"{provider_name}_summary.json")
    
    try:
        # Merge extra_body: command line arguments take precedence over provider_config
        merged_extra_body = provider_config.get("extra_body", {})
        if extra_body:
            merged_extra_body.update(extra_body)

        # M3 deployments need a generous max_tokens — see _maybe_force_m3_max_tokens
        merged_extra_body = _maybe_force_m3_max_tokens(
            provider_config.get("model", ""), merged_extra_body
        )

        if merged_extra_body:
            logger.info(f"📦 Using extra_body for provider {provider_name}: {merged_extra_body}")

        default_headers = provider_config.get("default_headers") or {}
        if default_headers:
            logger.info(f"📦 Using default_headers for provider {provider_name}: {list(default_headers.keys())}")

        runner = ValidatorRunner(
            model=provider_config["model"],
            base_url=provider_config["base_url"],
            api_key=provider_config["api_key"],
            concurrency=concurrency,
            output_file=output_file,
            summary_file=summary_file,
            timeout=timeout,
            max_retries=max_retries,
            extra_body=merged_extra_body,
            incremental=incremental,
            stream=stream,
            debug=debug,
            openrouter_provider=openrouter_provider,
            api_format=api_format,
            default_headers=default_headers,
            suite=suite,
            judge_config=judge_config,
        )
        
        await runner.validate_file(file_path)
        
        return {
            "provider": provider_name,
            "status": "success",
            "summary": runner.summary,
            "output_file": output_file,
            "summary_file": summary_file,
            "completed_at": datetime.now().isoformat(),
        }
    except Exception as e:
        logger.error(f"Provider {provider_name} verification failed: {e}")
        return {
            "provider": provider_name,
            "status": "failed",
            "error": str(e),
            "completed_at": datetime.now().isoformat(),
        }


async def batch_verify_providers(
    provider_file: str,
    test_file: str,
    concurrency: int,
    timeout: int,
    max_retries: int,
    output_dir: str,
    incremental: bool,
    parallel_providers: int = 1,
    stream: bool = False,
    debug: bool = False,
    openrouter_provider: str = None,
    api_format: str = "openai",
    extra_body: dict = None,
    suite: str = "all",
    judge_config: JudgeRuntimeConfig = None,
):
    """Batch verify all providers"""
    # Read provider configuration
    with megfile.smart_open(provider_file, "r", encoding="utf-8") as f:
        providers = json.load(f)
    
    logger.info(f"Loaded {len(providers)} provider configurations")
    
    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # If parallel_providers is 1, execute serially
    if parallel_providers == 1:
        results = []
        for provider in providers:
            result = await run_provider_verification(
                provider,
                test_file,
                concurrency,
                timeout,
                max_retries,
                output_dir,
                incremental,
                stream,
                debug,
                openrouter_provider,
                api_format,
                extra_body,
                suite,
                judge_config,
            )
            results.append(result)
    else:
        # Execute multiple providers in parallel
        semaphore = asyncio.Semaphore(parallel_providers)
        
        async def run_with_semaphore(provider):
            async with semaphore:
                return await run_provider_verification(
                    provider,
                    test_file,
                    concurrency,
                    timeout,
                    max_retries,
                    output_dir,
                    incremental,
                    stream,
                    debug,
                    openrouter_provider,
                    api_format,
                    extra_body,
                    suite,
                    judge_config,
                )
        
        tasks = [run_with_semaphore(provider) for provider in providers]
        results = await asyncio.gather(*tasks)
    
    # Generate overall report
    total_report = {
        "test_file": test_file,
        "total_providers": len(providers),
        "successful_providers": sum(1 for r in results if r["status"] == "success"),
        "failed_providers": sum(1 for r in results if r["status"] == "failed"),
        "provider_results": results,
        "generated_at": datetime.now().isoformat(),
    }
    
    # Save overall report
    report_file = os.path.join(output_dir, "batch_report.json")
    with megfile.smart_open(report_file, "w", encoding="utf-8") as f:
        json.dump(total_report, f, ensure_ascii=False, indent=2)
    
    logger.info("=" * 80)
    logger.info("Batch verification completed!")
    logger.info(f"Total providers: {total_report['total_providers']}")
    logger.info(f"Successful: {total_report['successful_providers']}")
    logger.info(f"Failed: {total_report['failed_providers']}")
    logger.info(f"Overall report saved to: {report_file}")
    logger.info("=" * 80)
    
    # Print summary for each provider
    for result in results:
        provider = result["provider"]
        status = result["status"]
        logger.info(f"\nProvider: {provider}")
        logger.info(f"  Status: {status}")
        
        if status == "success" and "summary" in result:
            summary = result["summary"]
            logger.info(f"  Success count: {summary.get('success_count', 0)}")
            logger.info(f"  Failure count: {summary.get('failure_count', 0)}")
            
            # Tool Calls Validator related statistics
            if "tool_calls_successful_count" in summary:
                logger.info(f"  Tool Calls successful: {summary.get('tool_calls_successful_count', 0)}")
                logger.info(f"  Tool Calls schema validation errors: {summary.get('tool_calls_schema_validation_error_count', 0)}")
                logger.info(f"  Tool Calls total count: {summary.get('tool_calls_total_count', 0)}")
            
        elif status == "failed":
            logger.info(f"  Error: {result.get('error', 'Unknown error')}")


def _atomic_write_json(path: str, payload: dict) -> None:
    tmp = f"{path}.tmp.{os.getpid()}"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)
    os.replace(tmp, path)


def _estimate_case_durations_ms(output_dir: str, provider_name: str, base_loops: int) -> dict[str, float]:
    """Read loop_01..loop_{base_loops} results to schedule slowest cases first (LPT) in extra-repeat pool."""
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for loop_idx in range(1, base_loops + 1):
        candidates = [
            os.path.join(output_dir, f"loop_{loop_idx:02d}", provider_name, f"{provider_name}_results.jsonl"),
            os.path.join(output_dir, f"loop_{loop_idx:02d}", f"{provider_name}_results.jsonl"),
        ]
        for cand in candidates:
            if not os.path.exists(cand):
                continue
            try:
                with open(cand, "r", encoding="utf-8") as f:
                    for line in f:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        row = json.loads(stripped)
                        cid = row.get("case_id")
                        dur = row.get("duration_ms")
                        if cid and isinstance(dur, (int, float)):
                            totals[cid] = totals.get(cid, 0.0) + float(dur)
                            counts[cid] = counts.get(cid, 0) + 1
            except Exception:
                pass
            break
    return {cid: totals[cid] / counts[cid] for cid in totals if counts.get(cid)}


async def run_provider_extra_repeats(
    provider_config: dict,
    file_path: str,
    concurrency: int,
    timeout: int,
    max_retries: int,
    output_dir: str,
    incremental: bool,
    base_loops: int = 10,
    stream: bool = False,
    debug: bool = False,
    openrouter_provider: str = None,
    api_format: str = "openai",
    extra_body: dict = None,
    suite: str = "all",
    judge_config: JudgeRuntimeConfig = None,
) -> dict:
    """Run extra repeat loops (loop_{base_loops+1}..loop_{max_repeat}) for cases with eval.repeat > base_loops.

    Uses a single shared concurrency semaphore across all extra loops and LPT (slowest-cases-first) ordering
    measured from loop_01..loop_{base_loops}, flushing each completed loop_XX directory progressively.
    """
    provider_name = provider_config["name"]
    progress_file = os.path.join(output_dir, ".extra_repeats_progress.json")
    if debug:
        _atomic_write_json(progress_file, {
            "status": "skipped_debug",
            "provider": provider_name,
            "base_loops": base_loops,
            "max_repeat": base_loops,
            "completed_requests": 0,
            "total_requests": 0,
            "completed_extra_loops": 0,
            "total_extra_loops": 0,
        })
        return {"provider": provider_name, "status": "success", "extra_loops": 0, "extra_requests": 0}

    merged_extra_body = dict(provider_config.get("extra_body") or {})
    if extra_body:
        merged_extra_body.update(extra_body)
    merged_extra_body = _maybe_force_m3_max_tokens(provider_config.get("model", ""), merged_extra_body)
    default_headers = provider_config.get("default_headers") or {}

    shared_sem = asyncio.Semaphore(concurrency)
    runner = ValidatorRunner(
        model=provider_config["model"],
        base_url=provider_config["base_url"],
        api_key=provider_config["api_key"],
        concurrency=concurrency,
        output_file=os.path.join(output_dir, "_extra_unused.jsonl"),
        summary_file=os.path.join(output_dir, "_extra_unused_summary.json"),
        timeout=timeout,
        max_retries=max_retries,
        extra_body=merged_extra_body,
        incremental=incremental,
        stream=stream,
        debug=False,
        openrouter_provider=openrouter_provider,
        api_format=api_format,
        default_headers=default_headers,
        suite=suite,
        judge_config=judge_config,
        external_semaphore=shared_sem,
    )

    all_requests = runner.read_jsonl(file_path)
    extra_cases = [
        req for req in all_requests
        if int((req.get("eval") or {}).get("repeat") or 1) > base_loops
    ]
    if not extra_cases:
        logger.info(f"[{provider_name}] No cases require extra repeats beyond base_loops={base_loops}")
        _atomic_write_json(progress_file, {
            "status": "completed",
            "provider": provider_name,
            "base_loops": base_loops,
            "max_repeat": base_loops,
            "completed_requests": 0,
            "total_requests": 0,
            "completed_extra_loops": 0,
            "total_extra_loops": 0,
        })
        return {"provider": provider_name, "status": "success", "extra_loops": 0, "extra_requests": 0}

    max_repeat = max(int((req.get("eval") or {}).get("repeat") or 1) for req in extra_cases)
    eval_by_idx = {req["data_index"]: req.get("eval") or {} for req in extra_cases}
    avg_durations = _estimate_case_durations_ms(output_dir, provider_name, base_loops)

    loop_expected_reqs: dict[int, list[dict]] = {}
    loop_cached_rows: dict[int, list[dict]] = {}
    work_items: list[tuple[int, dict]] = []
    already_done_loops = 0

    for loop_idx in range(base_loops + 1, max_repeat + 1):
        reqs_for_loop = [
            req for req in extra_cases
            if int((req.get("eval") or {}).get("repeat") or 1) >= loop_idx
        ]
        if not reqs_for_loop:
            continue
        loop_expected_reqs[loop_idx] = reqs_for_loop
        loop_out = os.path.join(output_dir, f"loop_{loop_idx:02d}", provider_name)
        res_path = os.path.join(loop_out, f"{provider_name}_results.jsonl")
        sum_path = os.path.join(loop_out, f"{provider_name}_summary.json")

        existing_map: dict[str, dict] = {}
        if incremental and os.path.exists(res_path):
            try:
                for row in runner.read_result_jsonl(res_path):
                    if row.get("status") == "success" and row.get("hash"):
                        existing_map[row["hash"]] = row
            except Exception as exc:
                logger.warning(f"Failed reading existing {res_path}: {exc}")

        cached_for_loop: list[dict] = []
        pending_for_loop: list[dict] = []
        for req in reqs_for_loop:
            cached_row = existing_map.get(req["hash"])
            if cached_row is not None:
                cached_for_loop.append(cached_row)
            else:
                pending_for_loop.append(req)

        if not pending_for_loop and os.path.exists(sum_path) and len(cached_for_loop) == len(reqs_for_loop):
            already_done_loops += 1
            continue

        loop_cached_rows[loop_idx] = cached_for_loop
        for req in pending_for_loop:
            work_items.append((loop_idx, req))

    total_extra_loops = len(loop_expected_reqs)
    total_requests = sum(len(v) for v in loop_expected_reqs.values())
    completed_requests = total_requests - len(work_items)
    completed_extra_loops = already_done_loops

    # Sort work items LPT (slowest cases first) so long-generation cases never stall the tail
    work_items.sort(
        key=lambda pair: (
            -avg_durations.get(pair[1]["case_id"], 0.0),
            pair[0],
            pair[1]["data_index"],
        )
    )

    _atomic_write_json(progress_file, {
        "status": "running",
        "provider": provider_name,
        "base_loops": base_loops,
        "max_repeat": max_repeat,
        "completed_requests": completed_requests,
        "total_requests": total_requests,
        "completed_extra_loops": completed_extra_loops,
        "total_extra_loops": total_extra_loops,
    })

    logger.info(
        f"[{provider_name}] Running extra repeats loop_{base_loops + 1:02d}..loop_{max_repeat:02d}: "
        f"{len(work_items)} pending / {total_requests} total extra requests across {total_extra_loops} extra loops"
    )

    loop_collected: dict[int, list[dict]] = {
        lp: list(rows) for lp, rows in loop_cached_rows.items()
    }
    loop_remaining: dict[int, int] = {
        lp: len(loop_expected_reqs[lp]) - len(loop_cached_rows[lp])
        for lp in loop_cached_rows
    }
    flush_tasks: list[asyncio.Task] = []
    state_lock = asyncio.Lock()

    async def _finalize_loop(loop_idx: int, rows: list[dict]) -> None:
        nonlocal completed_extra_loops
        rows.sort(key=lambda r: r["data_index"])
        judge_items: list[tuple[dict, dict]] = []
        for row in rows:
            espec = eval_by_idx.get(row.get("data_index")) or {}
            if "llm_judge" not in (espec.get("verifiers") or []):
                continue
            if (
                isinstance(row.get("badpattern_checks_results"), dict)
                and any(v.get("checked") for v in row["badpattern_checks_results"].values() if isinstance(v, dict))
            ) or row.get("language_following_checked") is True:
                continue
            judge_items.append((row, espec))
        if judge_items:
            await runner.llm_judge.evaluate_batch(judge_items)

        loop_out = os.path.join(output_dir, f"loop_{loop_idx:02d}", provider_name)
        Path(loop_out).mkdir(parents=True, exist_ok=True)
        res_path = os.path.join(loop_out, f"{provider_name}_results.jsonl")
        sum_path = os.path.join(loop_out, f"{provider_name}_summary.json")

        attempt_total = sum(int(r.pop("_attempt_count", 1) or 1) for r in rows)

        tmp_res = f"{res_path}.tmp.{os.getpid()}"
        with open(tmp_res, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(safe_jsonl_dumps(r) + "\n")
        os.replace(tmp_res, res_path)

        loop_runner = ValidatorRunner(
            model=provider_config["model"],
            base_url=provider_config["base_url"],
            api_key=provider_config["api_key"],
            concurrency=1,
            output_file=res_path,
            summary_file=sum_path,
            extra_body=merged_extra_body,
            stream=stream,
            suite=suite,
        )
        loop_runner.results = rows
        loop_runner.all_request_count = attempt_total
        loop_runner.compute_summary(len(rows))
        _atomic_write_json(sum_path, loop_runner.summary)

        async with state_lock:
            completed_extra_loops += 1
            _atomic_write_json(progress_file, {
                "status": "running",
                "provider": provider_name,
                "base_loops": base_loops,
                "max_repeat": max_repeat,
                "completed_requests": completed_requests,
                "total_requests": total_requests,
                "completed_extra_loops": completed_extra_loops,
                "total_extra_loops": total_extra_loops,
            })

    # Finalize any loops that had 0 pending HTTP requests but lacked summary.json
    for lp, rem in list(loop_remaining.items()):
        if rem == 0:
            flush_tasks.append(asyncio.create_task(_finalize_loop(lp, loop_collected.pop(lp))))
            loop_remaining.pop(lp, None)

    async def _execute_one(loop_idx: int, req: dict) -> None:
        nonlocal completed_requests
        res = await runner.process_request(req, req["data_index"])
        async with state_lock:
            completed_requests += 1
            loop_collected[loop_idx].append(res)
            loop_remaining[loop_idx] -= 1
            ready_rows = None
            if loop_remaining[loop_idx] == 0:
                ready_rows = loop_collected.pop(loop_idx)
                loop_remaining.pop(loop_idx, None)
            if completed_requests % 5 == 0 or ready_rows is not None or completed_requests == total_requests:
                _atomic_write_json(progress_file, {
                    "status": "running",
                    "provider": provider_name,
                    "base_loops": base_loops,
                    "max_repeat": max_repeat,
                    "completed_requests": completed_requests,
                    "total_requests": total_requests,
                    "completed_extra_loops": completed_extra_loops,
                    "total_extra_loops": total_extra_loops,
                })
            if ready_rows is not None:
                flush_tasks.append(asyncio.create_task(_finalize_loop(loop_idx, ready_rows)))

    if work_items:
        await asyncio.gather(*(_execute_one(lp, req) for lp, req in work_items))
    if flush_tasks:
        await asyncio.gather(*flush_tasks)

    _atomic_write_json(progress_file, {
        "status": "completed",
        "provider": provider_name,
        "base_loops": base_loops,
        "max_repeat": max_repeat,
        "completed_requests": total_requests,
        "total_requests": total_requests,
        "completed_extra_loops": total_extra_loops,
        "total_extra_loops": total_extra_loops,
    })
    logger.info(
        f"[{provider_name}] Extra repeats completed: {total_extra_loops} extra loops, {total_requests} extra requests"
    )
    return {
        "provider": provider_name,
        "status": "success",
        "extra_loops": total_extra_loops,
        "extra_requests": total_requests,
    }


async def batch_verify_extra_repeats(
    provider_file: str,
    test_file: str,
    concurrency: int,
    timeout: int,
    max_retries: int,
    output_dir: str,
    incremental: bool,
    base_loops: int = 10,
    parallel_providers: int = 1,
    stream: bool = False,
    debug: bool = False,
    openrouter_provider: str = None,
    api_format: str = "openai",
    extra_body: dict = None,
    suite: str = "all",
    judge_config: JudgeRuntimeConfig = None,
) -> list[dict]:
    with megfile.smart_open(provider_file, "r", encoding="utf-8") as f:
        providers = json.load(f)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if parallel_providers == 1:
        results = []
        for provider in providers:
            results.append(
                await run_provider_extra_repeats(
                    provider,
                    test_file,
                    concurrency,
                    timeout,
                    max_retries,
                    output_dir,
                    incremental,
                    base_loops=base_loops,
                    stream=stream,
                    debug=debug,
                    openrouter_provider=openrouter_provider,
                    api_format=api_format,
                    extra_body=extra_body,
                    suite=suite,
                    judge_config=judge_config,
                )
            )
        return results
    sem = asyncio.Semaphore(parallel_providers)

    async def _wrapped(p):
        async with sem:
            return await run_provider_extra_repeats(
                p,
                test_file,
                concurrency,
                timeout,
                max_retries,
                output_dir,
                incremental,
                base_loops=base_loops,
                stream=stream,
                debug=debug,
                openrouter_provider=openrouter_provider,
                api_format=api_format,
                extra_body=extra_body,
                suite=suite,
                judge_config=judge_config,
            )

    return list(await asyncio.gather(*(_wrapped(p) for p in providers)))


async def main():
    parser = argparse.ArgumentParser(
        description="Batch verify capabilities of multiple LLM providers\n\n"
        "Reads provider configurations from provider.json and runs verification tests for each provider.\n"
        "Supports multiple validators to simultaneously verify tool calls, content length, and other dimensions."
    )
    
    parser.add_argument(
        "test_file",
        nargs="?",
        default="cases",
        help="Cases directory (cases/) or JSONL test file path (default: cases)",
    )
    parser.add_argument(
        "--suite",
        choices=["all", "toolcall", "badpattern", "language"],
        default="all",
        help="Suite subset to verify: all (default), toolcall, badpattern, or language",
    )
    
    parser.add_argument(
        "--provider-file",
        default="provider.json",
        help="Provider configuration file path (default: provider.json)",
    )
    
    parser.add_argument(
        "--output-dir",
        default="batch_results",
        help="Output directory (default: batch_results)",
    )
    
    parser.add_argument(
        "--max-workers",
        type=int,
        default=10,
        dest="max_workers",
        help="Maximum concurrent requests per provider (default: 10)",
    )
    
    parser.add_argument(
        "--parallel-providers",
        type=int,
        default=1,
        help="Number of providers to run simultaneously (default: 1, meaning serial execution)",
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Timeout per request in seconds (default: 600)",
    )
    
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Number of retries on failure (default: 3)",
    )
    
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Incremental mode: only rerun failed requests",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use streaming mode for API requests (default: False)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode: only run first 10 test cases (default: False)",
    )
    parser.add_argument(
        "--openrouter-provider",
        type=str,
        default=None,
        help="OpenRouter provider filter, e.g., 'fireworks'. Adds provider.only field to API requests.",
    )
    parser.add_argument(
        "--api-format",
        type=str,
        choices=["openai", "anthropic"],
        default="openai",
        help="API format to use: 'openai' (default) or 'anthropic'. Use 'anthropic' for Claude models via Anthropic API.",
    )
    parser.add_argument(
        "--extra-body",
        type=str,
        default=None,
        help="Extra body parameters as JSON string, e.g., '{\"safety\": {\"input_level\": \"none\"}}'",
    )
    parser.add_argument("--judge-base-url", type=str, default=None, help="Judge LLM API base URL (or env JUDGE_BASE_URL)")
    parser.add_argument("--judge-api-key", type=str, default=None, help="Judge LLM API key (or env JUDGE_API_KEY)")
    parser.add_argument("--judge-model", type=str, default=None, help="Primary Judge model (or env JUDGE_MODEL)")
    parser.add_argument("--judge-fallback-model", type=str, default=None, help="Fallback Judge model (or env JUDGE_FALLBACK_MODEL)")
    parser.add_argument("--judge-max-tokens", type=int, default=None, help="Max tokens for Judge model (default: 32768)")
    parser.add_argument("--judge-concurrency", type=int, default=None, help="Concurrency for Phase-2 Judge calls (default: 10)")
    parser.add_argument(
        "--run-extra-repeats",
        action="store_true",
        help="Execute extra repeat waves (loop_{base_loops+1}..loop_{max_repeat}) for cases with eval.repeat > base_loops",
    )
    parser.add_argument(
        "--base-loops",
        type=int,
        default=10,
        help="Base loop count already completed before --run-extra-repeats (default: 10)",
    )
    
    args = parser.parse_args()
    
    extra_body = None
    if args.extra_body:
        try:
            extra_body = json.loads(args.extra_body)
            logger.info(f"Using extra_body: {extra_body}")
        except json.JSONDecodeError as e:
            parser.error(f"Invalid JSON for --extra-body: {e.msg}")
    
    judge_cfg = JudgeRuntimeConfig.from_env(
        base_url=args.judge_base_url,
        api_key=args.judge_api_key,
        model=args.judge_model,
        fallback_model=args.judge_fallback_model,
        max_tokens=args.judge_max_tokens,
        concurrency=args.judge_concurrency,
    )

    if args.run_extra_repeats:
        await batch_verify_extra_repeats(
            provider_file=args.provider_file,
            test_file=args.test_file,
            concurrency=args.max_workers,
            timeout=args.timeout,
            max_retries=args.retries,
            output_dir=args.output_dir,
            incremental=args.incremental,
            base_loops=args.base_loops,
            parallel_providers=args.parallel_providers,
            stream=args.stream,
            debug=args.debug,
            openrouter_provider=args.openrouter_provider,
            api_format=args.api_format,
            extra_body=extra_body,
            suite=args.suite,
            judge_config=judge_cfg,
        )
        return

    await batch_verify_providers(
        provider_file=args.provider_file,
        test_file=args.test_file,
        concurrency=args.max_workers,
        timeout=args.timeout,
        max_retries=args.retries,
        output_dir=args.output_dir,
        incremental=args.incremental,
        parallel_providers=args.parallel_providers,
        stream=args.stream,
        debug=args.debug,
        openrouter_provider=args.openrouter_provider,
        api_format=args.api_format,
        extra_body=extra_body,
        suite=args.suite,
        judge_config=judge_cfg,
    )


if __name__ == "__main__":
    asyncio.run(main())

