"""
Reverie vLLM 서버리스 워커 — 얇은 프록시 핸들러.

설계:
- 공식 vLLM OpenAI 서버(vllm serve)를 서브프로세스로 띄우고,
  RunPod 서버리스 잡을 로컬 HTTP로 프록시한다.
- runpod-workers/worker-vllm 의 잡 계약을 그대로 구현한다:
  * OpenAI 라우트: {"openai_route": "/v1/completions", "openai_input": {...}}
    - 스트리밍은 원문 SSE 조각("data: ...\n\n")을 배치 문자열로 yield
      (RAW_OPENAI_OUTPUT=true 동작과 동일 — RunPod OpenAI 프록시가 재조립)
    - 비스트리밍은 응답 JSON dict 1개 yield
  * 네이티브: {"prompt": "...", "sampling_params": {...}}
    → {"choices": [{"tokens": [텍스트]}], "usage": ...} 형태로 yield
- vLLM 내부 API를 일절 사용하지 않으므로 vLLM 버전을 자유롭게 올릴 수 있다.
  (worker-vllm이 구버전 vLLM(0.20.2)에 묶여 AWQ 로드가 깨지는 문제의 해결책)

필수 env: MODEL_NAME
선택 env: MAX_MODEL_LEN, GPU_MEMORY_UTILIZATION, QUANTIZATION, DTYPE,
          MAX_NUM_SEQS, ENFORCE_EAGER, TRUST_REMOTE_CODE, MAX_CONCURRENCY,
          DEFAULT_BATCH_SIZE, DEFAULT_BATCH_SIZE_GROWTH_FACTOR
"""

import os
import subprocess
import sys
import time

import httpx
import requests
import runpod

PORT = 8000
BASE = f"http://127.0.0.1:{PORT}"
MODEL = os.environ["MODEL_NAME"]

# 네트워크 볼륨이 마운트돼 있으면 HF 캐시를 볼륨에 둔다
# → 모델 다운로드를 콜드스타트마다 반복하지 않아 웨이크업이 단축된다.
if os.path.isdir("/runpod-volume"):
    os.environ.setdefault("HF_HOME", "/runpod-volume/hf")


def _append_flag(args: list, flag: str, env: str) -> None:
    """env 값이 있으면 CLI 플래그로 추가한다 ('None'/빈 문자열은 미설정 취급)."""
    value = os.getenv(env)
    if value not in (None, "", "None"):
        args += [flag, value]


def build_vllm_command() -> list:
    """env 를 vllm serve CLI 인자로 매핑한다."""
    args = [
        "vllm", "serve", MODEL,
        "--host", "127.0.0.1",
        "--port", str(PORT),
        # 클라이언트가 보내는 model 필드와 항상 일치하도록 명시
        "--served-model-name", MODEL,
    ]
    _append_flag(args, "--max-model-len", "MAX_MODEL_LEN")
    _append_flag(args, "--gpu-memory-utilization", "GPU_MEMORY_UTILIZATION")
    _append_flag(args, "--quantization", "QUANTIZATION")
    _append_flag(args, "--dtype", "DTYPE")
    _append_flag(args, "--max-num-seqs", "MAX_NUM_SEQS")
    if os.getenv("ENFORCE_EAGER", "").lower() in ("1", "true"):
        args.append("--enforce-eager")
    if os.getenv("TRUST_REMOTE_CODE", "").lower() in ("1", "true"):
        args.append("--trust-remote-code")
    return args


# vLLM 서버 서브프로세스 — 로그는 워커 stdout/stderr 로 그대로 흘려보낸다
vllm_process = subprocess.Popen(build_vllm_command(), stdout=sys.stdout, stderr=sys.stderr)


def wait_until_ready(timeout_s: int = 1800) -> None:
    """vLLM /health 가 응답할 때까지 대기. 서버가 죽으면 즉시 워커 종료(재스폰 유도)."""
    started = time.time()
    while time.time() - started < timeout_s:
        if vllm_process.poll() is not None:
            print(f"[handler] vLLM 서버 조기 종료 (code={vllm_process.returncode})", flush=True)
            sys.exit(1)
        try:
            if requests.get(f"{BASE}/health", timeout=2).status_code == 200:
                print(f"[handler] vLLM 준비 완료 ({time.time() - started:.0f}s)", flush=True)
                return
        except requests.RequestException:
            pass
        time.sleep(1)
    print("[handler] vLLM 기동 타임아웃", flush=True)
    sys.exit(1)


async def handler(job):
    """RunPod 잡 1건 처리 — worker-vllm 계약 호환."""
    job_input = job.get("input") or {}

    # vLLM 이 죽었으면 이 워커는 회복 불능 → 종료해 RunPod가 새 워커를 띄우게 한다
    if vllm_process.poll() is not None:
        print("[handler] vLLM 서버 사망 감지 — 워커 종료", flush=True)
        sys.exit(1)

    route = job_input.get("openai_route")
    timeout = httpx.Timeout(600, connect=10)

    if route:
        payload = job_input.get("openai_input") or {}
        async with httpx.AsyncClient(timeout=timeout) as client:
            if route == "/v1/models":
                response = await client.get(f"{BASE}/v1/models")
                yield response.json()
                return
            if route not in ("/v1/chat/completions", "/v1/completions"):
                yield {"error": {"message": f"지원하지 않는 라우트: {route}", "type": "BadRequestError"}}
                return

            if not payload.get("stream"):
                response = await client.post(BASE + route, json=payload)
                yield response.json()
                return

            # 스트리밍: SSE 원문 조각을 배치 문자열로 yield (worker-vllm RAW 모드 호환)
            batch: list = []
            count = 0
            size = 1.0
            max_size = float(os.getenv("DEFAULT_BATCH_SIZE", "50"))
            growth = float(os.getenv("DEFAULT_BATCH_SIZE_GROWTH_FACTOR", "3"))
            async with client.stream("POST", BASE + route, json=payload) as response:
                if response.status_code != 200:
                    body = (await response.aread()).decode("utf-8", "replace")
                    yield {"error": {"message": body[:500], "type": "UpstreamError"}}
                    return
                async for line in response.aiter_lines():
                    # SSE 데이터 라인만 통과 ([DONE] 포함 — worker-vllm 과 동일)
                    if not line or not line.startswith("data"):
                        continue
                    batch.append(line + "\n\n")
                    count += 1
                    if count >= size:
                        yield "".join(batch)
                        batch, count = [], 0
                        size = min(size * growth, max_size)
            if batch:
                yield "".join(batch)
            return

    # 네이티브 형식 (진단·스모크 테스트용, 비스트리밍)
    payload = {
        "model": MODEL,
        "prompt": job_input.get("prompt", ""),
        **(job_input.get("sampling_params") or {}),
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(f"{BASE}/v1/completions", json=payload)
        data = response.json()
    if "choices" in data:
        yield {
            "choices": [{"tokens": [c.get("text", "")]} for c in data["choices"]],
            "usage": data.get("usage"),
        }
    else:
        yield {"error": data}


if __name__ == "__main__":
    wait_until_ready()
    runpod.serverless.start(
        {
            "handler": handler,
            "concurrency_modifier": lambda _: int(os.getenv("MAX_CONCURRENCY", "30")),
            "return_aggregate_stream": True,
        }
    )
