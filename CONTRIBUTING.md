# 기여 가이드 (Contributing)

관심 가져주셔서 감사합니다. 이 저장소는 "보존 신호 기반 콘텐츠 인지 적응형 다층 토큰 압축 게이트웨이"의
참조 구현이며, 이슈 제보·기능 제안·PR 모두 환영합니다.

## 개발 환경

- Python 3.11+ 만 있으면 됩니다. **외부 패키지 의존성이 없습니다** (표준 라이브러리만 사용).
- 별도 빌드·설치 과정 없이 클론 후 바로 실행할 수 있습니다.

```bash
git clone https://github.com/formin/token-compression-gateway.git
cd token-compression-gateway
python prototype/tests/test_gateway.py   # 7개 불변식 테스트 (ALL PASSED 확인)
```

## 변경 전 확인 사항

1. 관련 이슈가 있는지 먼저 검색하고, 없으면 이슈를 열어 방향을 논의해 주세요.
2. 이 저장소는 논문 실험의 **재현 패키지**를 겸하므로, 아래 원칙을 지켜 주세요.
   - **결정론성 유지**: 같은 입력에 같은 출력. 난수를 쓰면 시드를 고정합니다.
   - **표준 라이브러리 원칙**: 외부 패키지 의존성 추가는 이슈에서 먼저 논의합니다.
   - **결과 파일 보존**: `results/`의 수치는 논문에 인용된 실측값입니다.
     실험 코드를 바꾸면 결과 재생성 여부를 PR 설명에 명시해 주세요.

## PR 절차

1. 브랜치를 만들어 작업합니다 (`feat/...`, `fix/...`, `docs/...`).
2. 테스트를 추가하거나 갱신합니다. 가드·게이트웨이의 안전 성질을 바꾸는 변경은
   `prototype/tests/test_gateway.py`의 불변식으로 표현되어야 합니다.
3. 로컬에서 아래가 모두 통과하는지 확인합니다.
   ```bash
   python prototype/tests/test_gateway.py
   python experiments/token_efficiency_sim.py
   python prototype/run_gateway.py
   ```
4. PR을 열면 GitHub Actions CI가 Python 3.11/3.12/3.13에서 같은 검증을 자동 수행합니다.
   CI 통과가 머지 조건입니다.

## 코드 스타일

- 타입 힌트(`from __future__ import annotations`)를 사용합니다.
- 주석은 코드로 표현할 수 없는 제약·의도만 적습니다.
- 함수·모듈 독스트링은 한국어 또는 영어 모두 좋습니다 (기존 파일의 언어를 따라 주세요).

## 라이선스

기여하신 코드는 저장소와 동일하게 [MIT License](LICENSE)로 배포됩니다.
