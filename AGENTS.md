# ComfyUI-ACE-Music-V1-Flash-GGUF — 에이전트 운영 지침

이 저장소는 Comfy Registry에 발행된 커스텀 노드다. 발행·코드·기록은 아래 규칙을 따른다.
전역 규칙은 `/home/bear8203/AGENTS.md`, 변경 기록은 `/home/bear8203/AGENT-DGX-INVENTORY.md`를 기준으로 한다.

## 프로젝트 개요

- 역할: audio.cpp ACE Music V1 Flash F16 GGUF을 네이티브 ComfyUI `MODEL` / `CLIP` / `VAE` 출력으로 로드.
- Registry 노드: `comfyui-ace-music-v1-flash-gguf` (publisher `joonsoome`)
  - 노드 페이지: https://registry.comfy.org/nodes/comfyui-ace-music-v1-flash-gguf
  - 설치: `comfy node install comfyui-ace-music-v1-flash-gguf`
- 주요 파일: `__init__.py`(로더+노드), `ace_music_flash_schema.json`(GGUF tensor 스키마와 기대 shape 정의), `pyproject.toml`(레지스트리 메타), `.comfyignore`(발행 아카이브 제외), `tests/test_gguf_reader.py`, `LICENSE`/`NOTICE`(Apache-2.0).

## Registry 발행 규칙

- **표준 경로**: `pyproject.toml`의 `[project] version`을 semver로 올리고 `main`에 push →
  `.github/workflows/publish.yml`이 `Comfy-Org/publish-node-action@main`으로 자동 발행.
  - 워크플로우는 `pyproject.toml` 변경 push와 `workflow_dispatch`에만 트리거된다.
  - 시크릿 `REGISTRY_ACCESS_TOKEN`(Comfy Registry PAT)이 리포에 있어야 한다.
- 같은 버전 번호는 재발행 불가(`400 The node version already exists`). 실패 시 `gh run view <id> --log-failed`로 원인 확인.
- 수동 발행(긴급 시에만): `comfy node publish --token <PAT> --changelog '...'` (comfy-cli는 pipx 설치, `/home/bear8203/.local/bin/comfy`).
- `pyproject.toml` 필수 유지 항목: `[project] name`(변경 시 별개 노드 생성이므로 절대 변경 금지), `version`, `[project.urls] Repository`, `[tool.comfy] PublisherId/DisplayName`, `requires-comfyui >=0.48.0`, `dependencies`(현재 `torch`만 — 실제 import를 넘겨 늘리지 말 것).
- git 추적 파일 중 엔진에 불필요한 개발 파일은 삭제하지 말고 `.comfyignore`(gitignore 문법)로 발행 아카이브에서 제외한다. `tests/`, `AGENTS.md`, `.github/`가 이미 제외 대상이다.
- changelog은 커밋 메시지에서 수집되므로 발행 커밋은 발행 요지를 포함한다. 예: `Release 1.0.1: fix ...`.

## 코드 규칙

- 저장소 코드 스타일은 현재 압축형 한 줄 다문장(`a=1;b=2`)을 사용한다. 레지스트리 lint(ruff E702)는 현재 경고지만, **semicolon 다문장과 exec/eval 금지가 머지않아 오류로 전환될 예정**되었으므로 신규/수정 코드부터는 문장을 분리해 작성한다.
- GGUF 오프셋·스키마 불일치는 조용한 폴백 대신 명시적 `ValueError`로 실패시킨다(불일치 시 missing/extra/shape를 메시지에 포함).
- 모델·디바이스 관리 로직을 노드 안에 넣지 않는다. 로더는 GGUF 읽기와 텐서 조립만 하고, VRAM/오프로드/캐시는 ComfyUI 실행 계층의 것이다.
- 신규 노드 추가 시 최소 개수만 추가하고 기존 노드 재사용을 우선한다. `NODE_CLASS_MAPPINGS`/`NODE_OUTPUT_NODE` 등록 누락 금지.

## 검증

- 발행 후 확인: `curl -s https://api.comfy.org/nodes/comfyui-ace-music-v1-flash-gguf/versions` — 새 버전과 changelog 노출, 상태는 `Pending`(자동 보안 리뷰) → `Active` 전환 후 Manager 검색 노출.
- CI 확인: `gh run list --workflow publish.yml` / `gh run view <id> --log-failed`.
- 로더 회귀: `python tests/test_gguf_reader.py` (GGUF 파일 없으면 스킵되는 항목 확인 후 실행).

## 보안

- Registry PAT(`pat-...`)와 GitHub 토큰을 커밋·로그·인벤토리에 남기지 않는다. PAT 유출이 의심되면 registry.comfy.org에서 즉시 rotate하고 `gh secret set REGISTRY_ACCESS_TOKEN`으로 갱신한다.
- gh fine-grained 토큰은 Secrets 읽기만 있으면 시크릿 등록이 403으로 실패한다 — Secrets read+write가 필요하다.

## 기록

- 발행·설정 변경은 `/home/bear8203/AGENT-DGX-INVENTORY.md` change log(최신-first, `YYYY-MM-DD`)에 요약·영향·롤백·검증 결과를 남긴다.
- 롤백 기준: 워크플로우 제거 = `git revert` (`.github/workflows/publish.yml` 커밋) + `gh secret delete REGISTRY_ACCESS_TOKEN`; 노드 제거 = registry.comfy.org에서 삭제.
