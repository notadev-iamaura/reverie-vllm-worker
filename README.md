# reverie-vllm-worker

Reverie(캐릭터 챗) 전용 RunPod 서버리스 vLLM 워커 이미지.

## 왜 만들었나

RunPod 공식 `worker-vllm`(v2.22.5)은 vLLM **0.20.2**에 고정돼 있는데,
이 버전은 AWQ 양자화 모델 로드 시 워커가 크래시한다(12B·24B 공통 재현).
공식 vLLM **0.24.0**에서는 동일 모델(AWQ)이 정상 작동함을 Pod 진단으로 확인했다.

이 이미지는 **공식 vLLM 이미지 + 얇은 프록시 핸들러** 구조로:

- vLLM 내부 API에 의존하지 않아 vLLM 버전 업그레이드가 자유롭다
- worker-vllm의 잡 계약(`openai_route` 스트리밍 / 네이티브 `prompt`)과 완전 호환 —
  백엔드(LLM_BASE_URL=`.../openai/v1`) 무수정 전환 가능
- `/runpod-volume` 마운트 감지 시 HF 캐시를 볼륨에 저장해 콜드스타트 단축

## 빌드

GitHub Actions가 main 푸시마다 자동 빌드 → `ghcr.io/<owner>/reverie-vllm-worker:v1`

## 주요 env

| env | 설명 |
|---|---|
| `MODEL_NAME` | (필수) HF 모델 ID |
| `QUANTIZATION` | awq / awq_marlin 등 ("None"이면 미사용) |
| `MAX_MODEL_LEN` | 컨텍스트 길이 |
| `GPU_MEMORY_UTILIZATION` | 기본 vLLM 기본값 |
| `ENFORCE_EAGER` | true면 CUDA 그래프 생략(콜드 단축, 처리량 소폭↓) |
| `MAX_CONCURRENCY` | RunPod 동시 잡 수 (기본 30) |
