# Attention Atlas

트랜스포머 이후 LLM에 사용된 대표 어텐션 기법을 논문, 실제 모델, 수식, 인터랙티브 계산으로 살펴보는 한국어·영어 시각화 사이트입니다.

## 주요 기능

- 2017년 Self-Attention부터 MQA, GQA, MLA, 희소·선형 어텐션까지 계보 탐색
- 기법별 설명, 수식, 복잡도, 장단점, 대표 논문, 적용 모델 근거
- 상세 설명에서 입력 → Q/K/V → 가중치 → 출력으로 이어지는 한 토큰의 축약 연산 경로
- Q/K/V 투영 → 점수 → 마스크 → softmax → 가중합의 5단계 실시간 계산
- 각 Key의 유사도와 대응 Value, 가중 기여 벡터 αV를 연결해 읽는 연산 지도
- Q/K/V 벡터별 norm을 0.25×–2.0×로 바꾸는 실험
- React Three Fiber 기반 Q·K·가중 Value 3D 벡터 공간
- 두 기법의 계산량·메모리·KV 캐시 비교
- 선택한 기법에 맞춰 바뀌는 PyTorch 예제와 코드 복사
- PyTorchKR의 주황·차콜·밝은 회색 팔레트와 1240px 문서 컨테이너를 적용한 UI
- 전체 설명과 PyTorch 코드 주석을 함께 바꾸는 한국어·영어 전환
- Hero 아래에 배치한 전체 폭 가로형 메뉴와 넓은 문서 본문

## 기술 구성

- Astro 7 정적 사이트
- React 19 인터랙션
- Three.js + React Three Fiber 3D 벡터 시각화
- KaTeX 수식 렌더링
- Bootstrap 5.3.3 그리드 + 프로젝트 SCSS
- Vitest 계산·콘텐츠·Python 문법 검증
- GitHub Actions + GitHub Pages 배포

행렬, 마스크, softmax는 값 비교가 쉬운 HTML 기반 2D로 유지하고, 벡터의 방향과 내적, 가중 Value의 기여처럼 공간 표현이 학습에 도움이 되는 부분만 3D로 구성했습니다. Three.js 코드는 별도 지연 청크로 로드됩니다.

페이지 폭과 문서 내비게이션은 `PyTorchKorea/pytorch.kr`의 Jekyll 레이아웃과 SCSS를 기준으로 구성했습니다. 해당 저장소가 사용하는 Bootstrap 5.3.3 그리드 CSS를 직접 불러오고, `_sass/bootstrap-overrides.scss`, `_sass/get-started.scss`, `_sass/main-content.scss`의 컨테이너·사이드바 규칙은 `src/styles/pytorchkr.scss`에서 사이트에 필요한 범위로 적용합니다. 전체 Bootstrap 컴포넌트 스타일은 인터랙티브 시각화의 기존 버튼·폼 스타일과 충돌하지 않도록 포함하지 않습니다.

## 로컬 실행

Node.js 24와 pnpm 11을 사용합니다.

```bash
pnpm install
pnpm dev
```

기본 개발 주소는 `http://localhost:4321/attention-visualizer/`입니다.

## 검증

```bash
pnpm test
pnpm build
```

테스트는 다음을 확인합니다.

- causal/sliding-window 마스크와 softmax 정규화
- 벡터별 크기 변경 후 점수·가중치 재계산
- 모든 기법의 원 논문·적용 모델 링크 및 설명 완결성
- 구조적 어텐션과 Flash/Ring/PagedAttention 같은 실행 기술의 분류
- 모든 동적 PyTorch 예제의 Python 문법
- 27개 기법의 영문 설명과 모델 메모 누락 여부
- PyTorchKR 관련 글 링크와 원 논문·모델 근거의 분리
- 한국어·영어 PyTorch 예제의 Python 문법 및 영문 주석 완결성

## 조사 원칙

- 원 논문과 공개 모델 기술 보고서를 우선합니다.
- “논문에서 제안됨”과 “실제 공개 모델에서 채택됨”을 구분합니다.
- FlashAttention, Ring Attention, PagedAttention은 모델이 학습하는 어텐션 구조와 구분해 실행·서빙 기술로 표시합니다.
- 복잡도는 대표적인 이론값이며 실제 속도는 하드웨어, 커널, 시퀀스 길이와 배치에 따라 달라질 수 있습니다.

## 배포

`main` 브랜치에 푸시하면 테스트와 빌드를 거쳐 GitHub Pages에 자동 배포됩니다.

- 저장소: `https://github.com/9bow/attention-visualizer`
- 사이트: `https://9bow.github.io/attention-visualizer/`
