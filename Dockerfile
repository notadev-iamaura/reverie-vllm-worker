# Reverie vLLM 서버리스 워커
# 공식 vLLM 이미지(AWQ 정상 작동 검증: 0.24.0) + RunPod 프록시 핸들러.
# worker-vllm(vLLM 0.20.2 고정)의 AWQ 로드 크래시를 우회한다.
FROM vllm/vllm-openai:v0.24.0

# runpod SDK + HTTP 클라이언트 + 고속 HF 다운로드
RUN python3 -m pip install --no-cache-dir "runpod~=1.10" httpx hf_transfer

COPY handler.py /handler.py

# hf_transfer 로 모델 다운로드 가속 (콜드스타트 단축)
ENV HF_HUB_ENABLE_HF_TRANSFER=1

# 베이스 이미지의 ENTRYPOINT(vllm serve)를 해제하고 핸들러로 대체
ENTRYPOINT []
CMD ["python3", "/handler.py"]
