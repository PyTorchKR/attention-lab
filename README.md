# Attention Lab

[시각화 열기](https://9bow.github.io/attention-visualizer/) · [한눈에 보기](https://9bow.github.io/attention-visualizer/#gallery) · [기법 비교](https://9bow.github.io/attention-visualizer/#compare) · [논문과 모델](https://9bow.github.io/attention-visualizer/#library)

토큰 하나를 고르면 그 토큰이 어떤 정보를 참고하고 어떤 값을 만드는지 보여 주는 한국어·영어 어텐션 실험실입니다. 예문, 질문 위치, 키, 헤드 또는 층을 바꿔 결과를 비교할 수 있습니다.

브라우저 선호 언어 중 한국어와 영어를 순서대로 확인하고, 둘 다 없으면 영어로 표시합니다. 상단 지구본 메뉴에서 언어를 직접 선택하면 다음 방문에도 유지됩니다. **브라우저 기본값**으로 언제든 자동 선택으로 돌아갈 수 있습니다.

Attention Lab follows your browser’s first supported language (Korean or English), defaulting to English. Choose a language from the globe menu to save your preference, or select **Browser default** to resume automatic selection.

## 먼저 해 볼 실험

1. [Self-Attention](https://9bow.github.io/attention-visualizer/#self)에서 `sat`을 누르고 `cat`으로 이어지는 선을 찾습니다. 재생을 누르면 벡터, 점수, 가중치, 출력 순으로 계산이 진행됩니다. 행렬의 행은 질문, 열은 참고하는 위치입니다.
2. [Causal Attention](https://9bow.github.io/attention-visualizer/#causal)에서 세 번째 단어를 고릅니다. 뒤의 세 칸은 참조하지 않아 빗금과 `-`로 표시됩니다. 행렬에서 해당 칸을 눌러 제외 규칙을 확인하세요.
3. [GQA](https://9bow.github.io/attention-visualizer/#gqa)의 두 번째 단계에서 헤드를 바꿔 봅니다. Q1과 Q2는 같은 KV에 연결됩니다. MHA와 MQA에서도 두 번째 단계의 연결도를 비교할 수 있습니다.
4. [FlashAttention](https://9bow.github.io/attention-visualizer/#flash)의 네 번째 단계에서 두 토큰씩 처리한 부분 출력을 확인합니다. 마지막 출력은 같은 입력의 일반 어텐션과 같습니다.
5. [Gated DeltaNet](https://9bow.github.io/attention-visualizer/#gdn)에서 왼쪽부터 기억이 변하는 과정을 살펴봅니다. 차분이나 재귀 방식의 기여 계수는 음수일 수 있습니다.
6. [Qwen4의 두 어텐션 비교](https://9bow.github.io/attention-visualizer/#compare/gdn/qsa)에서 4층을 누른 뒤 질문을 다섯 번째에서 여섯 번째 토큰으로 옮깁니다. Gated DeltaNet은 고정 크기 상태를 어떻게 고치는지, QSA는 어떤 블록을 선택하는지 확인하세요.

방향키로 단계를 이동하고 스페이스로 재생을 조절합니다. `/` 키로 검색을 시작할 수 있습니다. 논문·모델 화면에서 CSV를 저장하면 현재 필터에 맞는 기법과 적용 사례, 근거 URL을 함께 받을 수 있습니다.

## 질문 실험

상단 **질문 실험**에서 예문과 질문 위치를 고릅니다. 아래 숫자는 첫 예문 `The cat sat on the mat`을 기준으로 [실험 코드](site/experiments.js)와 [기존 계산](site/math.js)으로 구했습니다. 화면에는 반올림한 값이 표시됩니다.

| 실험 | 직접 확인할 내용 |
| --- | --- |
| [Q · K · V](https://9bow.github.io/attention-visualizer/#learn/qkv) | `sat` 행과 `cat` 열을 고릅니다. `cat`의 V만 0으로 바꾸면 가중치 약 0.426은 유지되고 출력은 [0.52, 0.84]에서 [0.38, 0.27]로 바뀝니다. Q나 K의 첫 성분을 바꾼 행과 비교하세요. |
| [점수와 확률](https://9bow.github.io/attention-visualizer/#learn/scale) | 같은 칸의 확률이 내적 그대로일 때 약 0.533, √2로 나누면 약 0.426입니다. 행 최댓값을 빼고 계산한 분모와 분산 가정을 확인합니다. |
| [마스크](https://9bow.github.io/attention-visualizer/#learn/mask) | 세 번째 질문에서 패딩 없이 미래를 먼저 가리면 확률 합은 1입니다. 전체를 정규화한 뒤 미래만 0으로 바꾸면 약 0.6815입니다. 왼쪽 두 칸을 PAD로 바꾸고 첫 질문을 선택하면 허용되는 키가 없습니다. |
| [교차 어텐션](https://9bow.github.io/attention-visualizer/#learn/cross) | 번역문의 세 번째 위치까지 선택하면 가중치 행렬은 3×6, 헤드 출력은 3×2입니다. 번역문을 늘려도 원문의 키와 값은 여섯 개씩입니다. |
| [헤드 결합](https://9bow.github.io/attention-visualizer/#learn/heads) | MHA·GQA·MQA의 KV 공유 방식과 네 헤드의 출력을 나란히 봅니다. 2차원 벡터 네 개를 이어 붙인 뒤 8×4 행렬의 한 열과 내적하는 과정을 확인합니다. |
| [KV 캐시](https://9bow.github.io/attention-visualizer/#learn/cache) | 여섯 번째 위치에서 원소당 2바이트라면 예제 한 층의 MHA·GQA·MQA가 각각 192·96·48바이트의 KV를 보관합니다. 32층 가상 모델은 별도 가정으로 계산합니다. |
| [계산 비용](https://9bow.github.io/attention-visualizer/#learn/cost) | 같은 인과 조건에서 직접 계산과 타일 계산을 대조합니다. 질문을 세 번째에서 네 번째로 옮겨 최근 세 칸만 보는 윈도우가 처음으로 키 하나를 제외하는 순간을 찾습니다. |
| [음수 계수](https://9bow.github.io/attention-visualizer/#learn/signs) | 여섯 번째 질문에서 소프트맥스·선형·차분·Gated DeltaNet의 계수와 행 합을 비교합니다. 차분 예제의 합은 1 − 0.8 = 0.2입니다. |
| [구조 조합](https://9bow.github.io/attention-visualizer/#learn/combine) | 질문 헤드 4에서 KV 공유, RoPE, 인과 윈도우를 바꿉니다. 매번 같은 조합을 직접 계산한 값과 타일로 나누어 계산한 값의 최대 절대 오차를 봅니다. |

기법 화면에서도 관련 질문을 열 수 있습니다. 실험 제목을 두 언어로 검색하면 관련 기법이 표시되고, 논문·모델 CSV에는 선택한 언어로 질문이 들어갑니다. 실험의 조건은 개별 기법의 원래 계산이나 Python 예제에 덮어쓰지 않습니다.

In **Questions**, select a sentence and a query. Compare one change at a time, then follow the links to the worked example and the paper. The head experiment adds an illustrative output projection. The cache table counts KV data only. The composition experiment checks the same masked operation with and without tiling.

### 참고한 도구와 공개 질문

- [Transformer Explainer](https://poloclub.github.io/transformer-explainer/)에서 한 계산을 단계별로 따라가는 방식, [BertViz](https://github.com/jessevig/bertviz)의 같은 층 여러 헤드 보기, [Inference Lab](https://jorgeutd.github.io/inference/)의 KV 용량 비교를 참고했습니다. 여기서는 학습용 벡터를 고정해 바뀐 조건과 결과를 함께 표시합니다.
- 질문은 [Q·K·V의 역할](https://stats.stackexchange.com/questions/421935/what-exactly-are-keys-queries-and-values-in-attention-mechanisms), [제곱근을 쓰는 이유](https://ai.stackexchange.com/questions/41861/why-use-a-square-root-in-the-scaled-dot-product), [패딩 마스크의 행과 열](https://discuss.pytorch.org/t/padding-mask-in-attention/189069), [헤드별 투영](https://stackoverflow.com/questions/65340088/multi-head-attention-correct-implementation-of-linear-transformations-of-q-k), [과거 Q를 저장하지 않는 이유](https://discuss.huggingface.co/t/past-key-values-why-not-past-key-values-queries/31941/1) 등 공개 토론에서 골랐습니다. 질문 빈도를 집계한 순위는 아닙니다.
- 수식과 적용 범위는 각 실험 하단의 원문을 기준으로 정리했습니다. 특히 [Transformer §3.2와 각주 4](https://arxiv.org/pdf/1706.03762v7#page=4), [가중치와 값 벡터를 함께 분석한 연구](https://aclanthology.org/2020.emnlp-main.574/), [한 단계씩 처리하는 MQA](https://arxiv.org/pdf/1911.02150v1#page=6), [GQA의 그룹 정의](https://arxiv.org/pdf/2305.13245v3#page=2), [FlashAttention 알고리즘 1](https://arxiv.org/pdf/2205.14135v2#page=5)을 참고하세요.

## 입력에서 Q·K·V까지

[Self-Attention](https://9bow.github.io/attention-visualizer/#self)에서 **연결도 → 행렬 → X → QKV** 순으로 내려가며 같은 입력을 살펴봅니다. 행렬에서 `sat` 행과 `cat` 열이 만나는 칸을 선택하면 연결도에서 두 단어가 강조되고, 아래에 `sat`의 Q와 `cat`의 K·V가 표시됩니다. 반대로 Q의 행을 바꾸면 행렬의 질문 행이, K나 V의 행을 바꾸면 참조 열이 바뀝니다.

X → QKV에서 결과 한 칸을 고르면 입력 행과 가중치 열에서 같은 색의 두 수를 곱한 값과 누적합이 보입니다. **첫 칸으로** 돌아가 **칸별 재생**을 누르면 Q, K, V의 36칸을 차례로 봅니다. 칸을 선택한 뒤에는 방향키로 앞뒤로 이동할 수 있습니다.

- **V**의 `sat` 행 첫 칸은 `1.5 × 0.7 + 0.6 × 0 + 1 × 0 + 0.85 × (−0.3) = 0.795`입니다. 교차 어텐션에서는 디코더 입력 X로 Q를, 인코더 입력 Y로 K·V를 만듭니다. 회전·정규화 등이 이어질 때는 투영값 Z와 후속 연산을 구분해 표시합니다.
- W는 학습 때 정해지며 추론 중 입력을 바꿔도 같은 헤드에서는 유지됩니다. 이 예제는 직접 지정한 계수를 씁니다. W의 칸을 누르면 선택한 투영값 z에만 손실 `(z − 1)² / 2`를 적용하고 학습률 0.1로 해당 가중치를 한 번 갱신하는 예시를 보여 줍니다. 어텐션 결과에는 적용하지 않습니다.

## 논문으로 이해하기

기법 화면 상단의 **수식·코드**를 누르면 [80개 기법의 원문 해설](site/papers.js)이 열립니다. 식 번호가 있는 경우에는 원문의 핵심 항을 읽기 쉽게 정리하고, 설명이나 알고리즘을 식으로 옮긴 경우에는 근거가 된 절 또는 알고리즘 번호를 표시합니다. 아래의 학습용 수식과 Python 코드는 여섯 토큰 예제에 맞춘 계산입니다.

- [Self-Attention](https://9bow.github.io/attention-visualizer/#self)에서 [원 논문 식 (1)과 그림 2](https://arxiv.org/pdf/1706.03762v7#page=4)를 열고, V가 어느 행렬곱에 들어가는지 확인해 보세요.
- [GQA](https://9bow.github.io/attention-visualizer/#gqa)의 [그림 2](https://arxiv.org/pdf/2305.13245v3#page=2)를 확대하면 그룹마다 키와 값을 공유하는 방식을 비교할 수 있습니다.
- 원문 이미지는 해당 버전의 arXiv 자료에서 불러오거나 [출처와 이용 조건을 표시한 PDF 발췌본](site/figures/CREDITS.md)을 사용합니다. 직접 만든 그림은 **학습용 구조도**로 표시합니다. 외부 그림을 불러오지 못해도 해설과 구조도, 원문 링크를 볼 수 있습니다.
- 해설은 두 언어로 검색할 수 있습니다. **논문·모델**에서 저장한 CSV에는 현재 언어의 해설, 수식과 근거, 버전과 쪽을 지정한 PDF 링크가 포함됩니다.

Choose **Math & code** to read **Inside the paper**. Numbered equations use adapted notation. Formulas derived from prose or pseudocode cite the relevant section or algorithm. Select a paper image to enlarge it or follow a link to the cited PDF page. The worked example below uses the lab’s illustrative inputs.

## 패턴과 구현 비교

- 첫 화면인 **한눈에 보기**에서 분류별 보기, 오래된 순, 최신순을 선택합니다. 대표 논문의 arXiv 공개 연월과 같은 달의 등록 순서를 기준으로 정렬합니다.
- **한눈에 보기**에서는 [Sebastian Raschka의 LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/#architecture-gallery)를 참고해 80개 기법의 [구조도](site/architecture.js)를 나란히 배치했습니다. MHA·GQA·MQA의 KV 공유 방식이나 FlashAttention·PagedAttention·Ring Attention의 데이터 이동 경로를 화살표로 비교할 수 있습니다.
- 카드 오른쪽 위의 확대 버튼으로 구조도와 설명을 함께 보거나, 카드를 눌러 단계별 계산을 엽니다. 예문을 바꾸면 희소 선택 예시에서 참조하는 위치도 다시 계산합니다. **행렬만 보기**를 켜면 6×6 행렬을 모아서 볼 수 있습니다.
- 두 카드의 **비교** 버튼을 차례로 누르면 같은 단계와 질문 위치로 두 계산을 함께 재생합니다. [MHA와 GQA](https://9bow.github.io/attention-visualizer/#compare/mha/gqa)는 KV 공유 범위를, [Self-Attention과 FlashAttention](https://9bow.github.io/attention-visualizer/#compare/self/flash)은 같은 출력을 얻는 연산 순서를 비교하기 좋습니다. 행렬의 한 칸을 고르면 두 기법에서 같은 위치의 값이 강조됩니다.
- [Learning Machines의 Qwen4 탐색기](https://learning-machines.ftl.cc/qwen4-35b/)에서 층 배치와 중간 행렬을 연결하는 방식을 참고했습니다. 40개 층의 순서와 헤드 사양은 [Qwen 모델 카드](https://huggingface.co/Qwen/Qwen4-35B-A3B#model-overview)와 [설정 파일](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)을 따릅니다. 층을 누르면 해당 방식의 축소 예제가 열립니다. 실제 가중치로 층 전체를 실행하지 않습니다. 화면의 2×2 상태와 두 토큰 단위 블록은 예제용이며 출력 차이는 성능 지표가 아닙니다.
- **참조 수**는 선택한 예문의 첫 헤드 또는 층에서 원래 값이 출력에 전달될 수 있는 위치 쌍을 셉니다. 압축된 요약이나 기억을 통한 경로도 포함합니다. 실제 연산량이나 메모리 사용량은 이 수만으로 판단할 수 없습니다. 참조한 계수가 0이거나 반올림해 0이 되면 숫자로 표시합니다.
- 각 기법의 **수식·코드**에서 [핵심 수식과 대표 자료의 보고 결과](site/notes.js)를 확인할 수 있습니다. 속도와 품질은 해당 논문의 실험 조건에서 얻은 결과입니다. 여러 기법이 함께 들어간 모델·시스템의 결과는 그 범위를 밝혔습니다.
- **전체 코드 복사**를 누르면 현재 예문과 질문, 헤드 또는 층에 맞는 [Python 예제](site/examples.js)에 입력과 공통 함수까지 포함됩니다. NumPy가 있는 환경에서 실행해 마지막 출력 두 성분을 화면의 반올림 값과 비교할 수 있습니다. 코드의 위치와 헤드 번호는 0부터 셉니다.

## 수록 기준과 해석

2026년 12월 12일 기준으로 공개 논문과 모델 카드를 조사했습니다. [효율적 어텐션 서베이](https://arxiv.org/abs/2507.19595)와 [LLM 어텐션의 발전 과정](https://arxiv.org/abs/2609.39661)을 참고해 분류하고 개별 항목에서는 원 논문 또는 응용 보고서로 연결합니다. [목록 데이터](site/catalog.js)에 8개 분류, 80개 항목, 중복을 제외한 90개 출처가 있습니다.

- 연도는 연결된 대표 논문의 첫 공개 연도입니다. 같은 알고리즘의 세대별 커널은 한 항목에 모았습니다.
- 모델이나 시스템에서 사용한 사례와 연구자가 실험한 사례를 구분합니다. 예를 들어 NCA를 Qwen3.5에 적용한 실험은 원본 모델의 기본 구조를 뜻하지 않습니다.
- 토큰 사이의 연산 외에 위치 표현, 층간 결합, 캐시 정책, GPU 실행 방식도 별도로 다룹니다. 서로 조합할 수 있는 설계들이며 모두 독립적인 어텐션 함수인 것은 아닙니다. 비공개 아키텍처와 모든 파생 연구의 전수 목록을 보장하지 않습니다.

### 계산 범위

[예제 계산](site/math.js)은 여섯 단어를 각각 하나의 토큰으로 보고 직접 지정한 4차원 입력에서 시작합니다. 기본 예제의 입력이 `[a,b,c,d]`이면 `Q=[a,b]`, `K=[c,d]`, `V=[0.7a−0.3d, 0.4b+0.6c]`입니다. 표시는 반올림하며 내부 연산은 반올림 전 값을 씁니다.

- 개별 시각화와 기법 비교는 한 번에 한 헤드의 가중합까지 봅니다. MHA, MQA, GQA 비교에는 같은 인과 마스크와 네 질문 헤드를 사용합니다. 질문 실험의 **헤드 결합**에서는 네 출력을 모두 계산하고 예제용 출력 투영까지 적용합니다.
- 학습된 라우터, 압축, 위치 회전, 양자화와 게이트에는 작은 예시 규칙을 씁니다. 각 단계의 계산 안내를 함께 읽으세요. 선형 방식은 가중치를 설명하기 위해 원래 값마다 기여도를 펼쳐 계산합니다.
- 타일 누적은 실제 온라인 소프트맥스를 계산합니다. 메모리 페이지, 장치 간 전송, 비동기 실행은 개념도입니다. 모델 추론 결과나 하드웨어 벤치마크를 제공하지 않습니다.

## 개발과 검증

빌드 과정이나 설치할 런타임 패키지가 없습니다. 저장소 루트에서 Node.js 24로 테스트하고 정적 HTTP 서버를 실행합니다.

```sh
node --test
python3 -m http.server 4278 --bind 127.0.0.1 --directory site
```

[로컬 페이지](http://127.0.0.1:4278/)에서 실행합니다. 테스트는 카탈로그의 참조 무결성, 마스크, KV 공유, 직접 계산과의 일치, 모든 예문과 선택 가능한 헤드의 단계별 화면 생성을 확인합니다. `main`에 푸시하면 [Pages 워크플로](.github/workflows/pages.yml)가 테스트를 통과한 `site/`만 배포합니다.

`python3`와 NumPy가 있으면 `node --test`에서 모든 예문·헤드·질문에 대해 예제 코드를 실행하고 JavaScript 출력과 절대 오차 `1e-9` 이내로 일치하는지도 검사합니다. 둘 중 하나가 없으면 이 검사만 건너뜁니다.
