# Attention Lab by PyTorchKR

[English](README.md) · [실험실 열기](https://attention-lab.pytorch.kr/) · [기법 83개](#전체-기법-83개) · [로컬 실행](#로컬-실행) · [오프라인 학습서(PDF)](site/attention-lab-ko.pdf)

문장에서 단어 하나를 골라 보세요. 두 벡터의 내적부터 값 벡터의 가중합까지, 어텐션이 그 단어의 출력을 계산하는 과정을 따라갈 수 있습니다. 상단 지구본 메뉴에서 한국어나 영어를 선택해도 선택한 토큰과 계산 단계가 유지됩니다.

Attention Lab은 Sebastian Raschka의 [LLM Architecture Gallery](https://sebastianraschka.com/llm-architecture-gallery/#architecture-gallery)에서 영감을 받아 만들었습니다.

[![The cat sat on the mat에서 sat을 선택한 연결도. cat으로 이어지는 선의 가중치가 42.6%로 가장 큽니다.](docs/screenshots/lab-ko.png)](https://attention-lab.pytorch.kr/#self)

## 가중치가 그대로인데 출력이 달라질 수 있을까요?

[Self-Attention](https://attention-lab.pytorch.kr/#self)에서 **sat** 행과 **cat** 열이 만나는 칸을 선택하세요. 연결도와 행렬, **X → QKV**에 같은 두 토큰이 표시됩니다. 좌우 방향키로 한 단계씩 이동하거나 **재생**을 눌러 보세요.

[Q · K · V 실험](https://attention-lab.pytorch.kr/#learn/qkv)에서 **기준** 행과 **V = 0** 행을 비교해 보세요. 두 행 모두 `cat`의 가중치는 42.6%입니다. 표에는 반올림한 값인 `0.43`이 보입니다. 출력은 `[0.52, 0.84]`에서 `[0.38, 0.27]`로 바뀝니다. 질문(Q)과 키(K)가 같아 점수는 그대로지만, 값(V)이 0이 되면서 가중합에서 `cat`의 몫이 빠지기 때문입니다.

![기준 행과 V를 0으로 바꾼 행의 가중치는 모두 같지만 출력 벡터는 다릅니다.](docs/screenshots/questions-ko.png)

같은 예문으로 나머지 여덟 가지 실험도 해 볼 수 있습니다.

- **점수와 문맥** · [점수와 확률](https://attention-lab.pytorch.kr/#learn/scale) · [마스크](https://attention-lab.pytorch.kr/#learn/mask) · [교차 어텐션](https://attention-lab.pytorch.kr/#learn/cross)
- **헤드와 메모리** · [헤드 결합](https://attention-lab.pytorch.kr/#learn/heads) · [KV 캐시](https://attention-lab.pytorch.kr/#learn/cache) · [계산 비용](https://attention-lab.pytorch.kr/#learn/cost)
- **변형 실험** · [음수 계수](https://attention-lab.pytorch.kr/#learn/signs) · [구조 조합](https://attention-lab.pytorch.kr/#learn/combine)

## 두 기법 비교하기

[MHA와 GQA](https://attention-lab.pytorch.kr/#compare/mha/gqa)에서 **KV 1**의 화살표를 따라가 보세요. 이 예제에서 두 기법은 모두 질문 헤드 4개를 씁니다. MHA는 헤드마다 키와 값을 따로 둡니다. GQA에서는 1·2번 헤드가 KV 1을, 3·4번 헤드가 KV 2를 공유합니다. **재생**을 누르면 두 기법의 계산을 같은 단계에서 비교할 수 있습니다.

![질문 헤드 4개에 MHA는 키와 값 4쌍을, GQA는 2쌍을 연결합니다.](docs/screenshots/compare-ko.png)

[한눈에 보기](https://attention-lab.pytorch.kr/#gallery)에서 카드 두 개의 비교 아이콘을 차례로 누르면 원하는 기법을 비교할 수 있습니다. **행렬만 보기**를 켜면 각 질문이 참조할 수 있는 위치가 보입니다. 빗금과 대시는 참조할 수 없는 위치를 표시합니다. 숫자 0은 작은 가중치를 반올림한 결과일 수도 있습니다.

![셀프 어텐션, 인과 어텐션, 교차 어텐션에서 Q, K, V를 만드는 입력을 보여 주는 구조도입니다.](docs/screenshots/gallery-ko.png)

## 논문 확인과 예제 실행

기법별 화면에서 **수식·코드**를 열면 근거가 된 논문의 수식이나 알고리즘을 확인할 수 있습니다. **전체 코드 복사**를 누르면 현재 선택한 예제의 입력과 NumPy 함수까지 복사됩니다. [논문·모델](https://attention-lab.pytorch.kr/#library)에서 기법, 모델, 저자로 검색한 뒤 **CSV 저장**을 누르면 검색 결과에 해당하는 사례와 출처를 내려받을 수 있습니다.

![헤드와 KV 공유로 필터링한 논문·모델 목록에 MQA, GQA, MLA의 대표 논문과 적용 사례가 보입니다.](docs/screenshots/papers-ko.png)

## 전체 기법 83개

기법 이름을 누르면 계산 예제가 열립니다. [목록](site/catalog.js)에는 위치 표현, 캐시 관리, 연산 방식처럼 함께 쓸 수 있는 기법도 포함했습니다. 예제는 토큰 6개와 직접 정한 벡터로 계산 원리를 보여 줍니다. 학습된 모델의 내부 값이나 하드웨어 성능을 측정하지 않습니다.

### 기본 어텐션 (5)

[Self-Attention](https://attention-lab.pytorch.kr/#self) ·
[Causal Attention](https://attention-lab.pytorch.kr/#causal) ·
[Cross-Attention](https://attention-lab.pytorch.kr/#cross) ·
[Multi-Head Attention (MHA)](https://attention-lab.pytorch.kr/#mha) ·
[Prefix LM Attention](https://attention-lab.pytorch.kr/#prefix)

### 헤드와 KV 공유 (7)

[Multi-Query Attention (MQA)](https://attention-lab.pytorch.kr/#mqa) ·
[Grouped-Query Attention (GQA)](https://attention-lab.pytorch.kr/#gqa) ·
[Multi-Head Latent Attention (MLA)](https://attention-lab.pytorch.kr/#mla) ·
[Cross-Layer Attention (CLA)](https://attention-lab.pytorch.kr/#cla) ·
[Tensor Product Attention (TPA)](https://attention-lab.pytorch.kr/#tpa) ·
[Compressed Convolutional Attention (CCA)](https://attention-lab.pytorch.kr/#cca) ·
[K=V Attention](https://attention-lab.pytorch.kr/#kvshare)

### 고정 희소 패턴 (9)

[Sliding Window Attention (SWA)](https://attention-lab.pytorch.kr/#window) ·
[Local + Global Attention](https://attention-lab.pytorch.kr/#global) ·
[Interleaved Attention](https://attention-lab.pytorch.kr/#alternating) ·
[Strided Attention](https://attention-lab.pytorch.kr/#stride) ·
[BigBird Attention](https://attention-lab.pytorch.kr/#bigbird) ·
[Dilated Attention](https://attention-lab.pytorch.kr/#dilated) ·
[Attention Sinks](https://attention-lab.pytorch.kr/#sinks) ·
[DuoAttention](https://attention-lab.pytorch.kr/#duo) ·
[Shifted Short Attention](https://attention-lab.pytorch.kr/#shift)

### 동적 희소 선택 (15)

[Top-k Attention](https://attention-lab.pytorch.kr/#topk) ·
[LSH Attention](https://attention-lab.pytorch.kr/#lsh) ·
[Routing Attention](https://attention-lab.pytorch.kr/#routing) ·
[Landmark Attention](https://attention-lab.pytorch.kr/#landmark) ·
[Mixture of Block Attention (MoBA)](https://attention-lab.pytorch.kr/#moba) ·
[Native Sparse Attention (NSA)](https://attention-lab.pytorch.kr/#nsa) ·
[DeepSeek Sparse Attention (DSA)](https://attention-lab.pytorch.kr/#dsa) ·
[MiniMax Sparse Attention (MSA)](https://attention-lab.pytorch.kr/#msa) ·
[Qwen Sparse Attention (QSA)](https://attention-lab.pytorch.kr/#qsa) ·
[Compressed Sparse Attention (CSA)](https://attention-lab.pytorch.kr/#csa) ·
[Heavily Compressed Attention (HCA)](https://attention-lab.pytorch.kr/#hca) ·
[Compressed Sparse Attention 2 (CSA2)](https://attention-lab.pytorch.kr/#csa2) ·
[Latent Sparse Attention (LSA)](https://attention-lab.pytorch.kr/#lsa) ·
[XAttention](https://attention-lab.pytorch.kr/#xattn) ·
[Native Compressed Attention (NCA)](https://attention-lab.pytorch.kr/#nca)

### 선형 어텐션과 메모리 (17)

[Linear Attention](https://attention-lab.pytorch.kr/#linear) ·
[Performer](https://attention-lab.pytorch.kr/#performer) ·
[Multi-Scale Retention (RetNet)](https://attention-lab.pytorch.kr/#retention) ·
[Lightning Attention](https://attention-lab.pytorch.kr/#lightning) ·
[Gated Linear Attention (GLA)](https://attention-lab.pytorch.kr/#gla) ·
[DeltaNet](https://attention-lab.pytorch.kr/#delta) ·
[Gated DeltaNet (GDN)](https://attention-lab.pytorch.kr/#gdn) ·
[Kimi Delta Attention (KDA)](https://attention-lab.pytorch.kr/#kda) ·
[DeltaProduct](https://attention-lab.pytorch.kr/#product) ·
[Gated DeltaNet-2 (GDN-2)](https://attention-lab.pytorch.kr/#gdn2) ·
[Solar Delta Attention (SDA)](https://attention-lab.pytorch.kr/#sda) ·
[Infini-attention](https://attention-lab.pytorch.kr/#infini) ·
[Segment Recurrence](https://attention-lab.pytorch.kr/#xl) ·
[Compressive Memory](https://attention-lab.pytorch.kr/#compressive) ·
[kNN Attention](https://attention-lab.pytorch.kr/#knn) ·
[Log-Linear Attention](https://attention-lab.pytorch.kr/#loglinear) ·
[Sparse Delta Memory (SDM)](https://attention-lab.pytorch.kr/#sdm)

### 위치와 점수 변형 (16)

[Relative Position Attention](https://attention-lab.pytorch.kr/#relative) ·
[Relative Position Bias](https://attention-lab.pytorch.kr/#bucket) ·
[Disentangled Attention](https://attention-lab.pytorch.kr/#disentangled) ·
[Rotary Position Embedding (RoPE)](https://attention-lab.pytorch.kr/#rope) ·
[ALiBi](https://attention-lab.pytorch.kr/#alibi) ·
[Query-Key Normalization (QKNorm)](https://attention-lab.pytorch.kr/#qknorm) ·
[Forgetting Attention (FoX)](https://attention-lab.pytorch.kr/#fox) ·
[Sparsemax Attention](https://attention-lab.pytorch.kr/#sparsemax) ·
[1.5-Entmax Attention](https://attention-lab.pytorch.kr/#entmax) ·
[Sigmoid Attention](https://attention-lab.pytorch.kr/#sigmoid) ·
[Differential Attention (DIFF)](https://attention-lab.pytorch.kr/#diff) ·
[Gated Attention](https://attention-lab.pytorch.kr/#gated) ·
[Learnable Attention Sink](https://attention-lab.pytorch.kr/#sinklogit) ·
[Talking-Heads Attention](https://attention-lab.pytorch.kr/#talking) ·
[Mixture-of-Head Attention (MoH)](https://attention-lab.pytorch.kr/#moh) ·
[Attention Residuals (AttnRes)](https://attention-lab.pytorch.kr/#attnres)

### 근사와 추론 최적화 (12)

[Linformer](https://attention-lab.pytorch.kr/#linformer) ·
[Nyström Attention](https://attention-lab.pytorch.kr/#nystrom) ·
[FlashAttention](https://attention-lab.pytorch.kr/#flash) ·
[PagedAttention](https://attention-lab.pytorch.kr/#paged) ·
[Ring Attention](https://attention-lab.pytorch.kr/#ring) ·
[H₂O](https://attention-lab.pytorch.kr/#h2o) ·
[SnapKV](https://attention-lab.pytorch.kr/#snapkv) ·
[Quest](https://attention-lab.pytorch.kr/#quest) ·
[MInference](https://attention-lab.pytorch.kr/#minference) ·
[KIVI](https://attention-lab.pytorch.kr/#kivi) ·
[SageAttention](https://attention-lab.pytorch.kr/#sage) ·
[Async Attention](https://attention-lab.pytorch.kr/#async)

### 초기 어텐션 (2)

[Additive Attention](https://attention-lab.pytorch.kr/#additive) ·
[Multiplicative Attention](https://attention-lab.pytorch.kr/#luong)

## 로컬 실행

저장소 루트에서 정적 파일 서버를 실행한 뒤 [로컬 페이지](http://127.0.0.1:4278/)를 엽니다. 별도 빌드 과정은 없습니다.

```sh
python3 -m http.server 4278 --bind 127.0.0.1 --directory site
```

Node.js 24에서 `node --test`로 테스트를 실행합니다. Python 3와 NumPy가 설치되어 있으면 복사한 예제 코드의 결과가 JavaScript 계산과 일치하는지도 검사합니다.

## 라이선스

Attention Lab은 [BSD 3-Clause 라이선스](LICENSE)로 배포합니다. 외부 자료에는 원래의 라이선스가 적용됩니다. 논문 그림별 출처와 이용 조건은 [그림 출처 목록](site/figures/CREDITS.md)에서 확인할 수 있습니다.
