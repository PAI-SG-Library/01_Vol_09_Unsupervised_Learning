**Volume 09. Unsupervised Learning**

# 09. Summary and Exercises

## 09.00 Key Takeaways

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)은 인공지능(Artificial Intelligence)의 핵심 분야로, 시스템이 레이블이 없는 데이터(Unlabeled Data)에서 숨겨진 구조, 관계 및 의미 있는 패턴을 발견할 수 있도록 한다. 사전에 정의된 목표값(Target Value)에 의존하는 지도 학습(Supervised Learning)과 달리, 비지도 학습은 관측 데이터의 내재적 특성(Intrinsic Characteristics)으로부터 지식을 도출한다. 주요 목표에는 군집화(Clustering), 차원 축소(Dimensionality Reduction), 밀도 추정(Density Estimation), 다양체 학습(Manifold Learning) 및 이상 탐지(Anomaly Detection)가 포함된다.

군집화(Clustering)는 유사도(Similarity), 거리(Distance), 밀도(Density) 또는 확률적 관계(Probabilistic Relationship)를 기반으로 관측 데이터를 의미 있는 그룹으로 구성하는 체계적인 접근 방식을 제공한다. K-평균(K-Means)은 대표 중심점(Centroid)을 기준으로 데이터를 분할하며, 계층적 군집화(Hierarchical Clustering)는 중첩된 관계를 발견하고, DBSCAN은 잡음(Noise)을 구분하면서 밀도로 연결된 영역을 식별한다. 가우시안 혼합 모델(Gaussian Mixture Model)은 확률적 할당(Probabilistic Assignment)을 통해 군집화를 확장하며, 관측 데이터가 서로 다른 확률로 여러 구성 요소에 속할 수 있도록 한다.

군집화의 효과는 데이터 표현(Data Representation), 거리 척도(Distance Metric), 초기화 전략(Initialization Strategy) 및 알고리즘의 가정(Algorithmic Assumption)에 크게 의존한다. 유클리드 거리(Euclidean Distance)는 연속형 수치 특징에 적합할 수 있으며, 다른 거리 척도는 방향성 또는 범주형 관계를 더욱 효과적으로 표현할 수 있다. 측정 단위의 차이가 유사도 계산을 왜곡하고 잘못된 군집 할당(Cluster Assignment)을 유발할 수 있으므로 특징 스케일링(Feature Scaling)과 정규화(Normalization)는 특히 중요하다.

차원 축소(Dimensionality Reduction)는 관측 데이터를 더욱 압축된 표현으로 변환함으로써 고차원 데이터셋(High-Dimensional Dataset)의 복잡성을 해결한다. 주성분 분석(Principal Component Analysis, PCA)은 최대 분산(Variance)을 보존하는 직교 방향(Orthogonal Direction)을 식별하는 반면, t-SNE와 UMAP은 저차원 임베딩(Low-Dimensional Embedding)을 통해 비선형 관계를 발견한다. 오토인코더(Autoencoder)는 신경망(Neural Network)을 사용하여 압축된 표현을 학습하며, 선형 판별 분석(Linear Discriminant Analysis, LDA)은 레이블을 사용할 수 있는 경우 지도 학습 기반의 차원 축소 방법을 제공한다.

차원 축소의 핵심 교훈은 정보를 보존하기 위해 후속 작업에 중요한 특성이 무엇인지 이해해야 한다는 것이다. 최대 분산(Maximum Variance)이 반드시 최대 의미적 관련성(Semantic Relevance)을 나타내는 것은 아니며, 시각적으로 분리된 그룹이 자동으로 의미 있는 범주를 나타내는 것도 아니다. 따라서 축소된 표현(Reduced Representation)은 정보 보존(Information Preservation), 이웃 일관성(Neighborhood Consistency), 재구성 품질(Reconstruction Quality) 및 후속 응용 성능(Downstream Application Performance)을 통해 평가되어야 한다.

밀도 추정(Density Estimation)은 특징 공간(Feature Space) 내에서 관측 데이터가 어떻게 분포하는지를 이해하기 위한 확률적 기반(Probabilistic Foundation)을 제공한다. 히스토그램(Histogram)은 이산적인 구간을 통해 분포를 근사하며, 커널 밀도 추정(Kernel Density Estimation, KDE)은 부드러운 확률 밀도 함수(Probability Density Function)를 구성한다. 모수적 방법(Parametric Method)은 사전에 정의된 수학적 형태를 사용하여 분포를 추정한다. 혼합 모델(Mixture Model)은 서로 다른 매개변수(Parameter)와 가중치(Weight)를 가진 여러 확률적 구성 요소를 결합하여 복잡한 분포를 표현한다.

고차원 밀도 추정(High-Dimensional Density Estimation)은 차원의 저주(Curse of Dimensionality)와 관련된 중요한 문제를 발생시킨다. 차원이 증가함에 따라 관측 데이터는 점차 희소해지고, 지역 이웃(Local Neighborhood)이 제공하는 정보는 감소하며, 신뢰할 수 있는 확률 추정에는 훨씬 더 많은 데이터가 필요하게 된다. 특징 선택(Feature Selection), 차원 축소(Dimensionality Reduction), 정규화(Regularization) 및 학습된 표현(Learned Representation)은 이러한 한계를 완화하면서 계산 효율성(Computational Efficiency)과 통계적 신뢰성(Statistical Reliability)을 향상시킬 수 있다.

다양체 학습(Manifold Learning)은 고차원 관측 데이터가 저차원의 기하학적 구조(Geometric Structure) 근처에 존재할 수 있다는 가정을 통해 차원 축소를 확장한다. Isomap은 이웃 그래프(Neighborhood Graph)를 통해 측지 거리(Geodesic Distance)를 근사하고, 국소 선형 임베딩(Locally Linear Embedding, LLE)은 지역적 재구성 관계(Local Reconstruction Relationship)를 보존하며, 스펙트럴 임베딩(Spectral Embedding)은 그래프 연결성(Graph Connectivity)을 활용한다. 이러한 접근 방식은 기존의 선형 변환(Linear Transformation)으로는 발견하기 어려운 비선형 구조(Nonlinear Structure)를 식별한다.

이상 탐지(Anomaly Detection)는 예상되는 조건에서 크게 벗어나는 관측 데이터 또는 행동 패턴(Behavioral Pattern)을 식별한다. 통계적 방법(Statistical Method)은 추정된 분포로부터의 편차를 평가하고, 거리 기반 방법(Distance-Based Method)은 주변 관측 데이터와의 분리 정도를 측정하며, 국소 이상치 요인(Local Outlier Factor, LOF)은 상대적인 이웃 밀도를 분석한다. 고립 포레스트(Isolation Forest)는 무작위 분할(Randomized Partitioning)을 통해 비정상적인 샘플을 탐지하며, 오토인코더 기반 방법(Autoencoder-Based Method)은 재구성 오차(Reconstruction Error)를 사용하여 이상 정도를 추정한다.

이상 탐지는 시간적 관계(Temporal Relationship), 운영 조건(Operating Condition), 환경적 변동성(Environmental Variability), 그리고 희귀 사건(Rare Event)과 실제 비정상 행동(Abnormal Behavior)의 차이를 고려해야 한다. 산업 환경에서 비정상적으로 보이는 센서 측정값(Sensor Measurement)은 장비 성능 저하(Equipment Degradation), 측정 잡음(Measurement Noise) 또는 정상적인 운영 상태 전환(Operational Transition)을 나타낼 수 있다. 따라서 신뢰할 수 있는 시스템은 이상 점수(Anomaly Score)를 문맥 정보(Contextual Information), 적절한 임계값(Threshold) 및 도메인 특화 해석(Domain-Specific Interpretation)과 결합한다.

실제 응용 사례(Practical Application)는 비지도 학습이 탐색적 데이터 분석(Exploratory Data Analysis)을 넘어 광범위하게 활용될 수 있음을 보여준다. 고객 세분화(Customer Segmentation)는 개인화된 서비스를 지원하고, 특징 학습(Feature Learning)은 후속 예측 모델의 성능을 향상시키며, 비지도 사전 학습(Unsupervised Pretraining)은 수동으로 주석 처리된 데이터셋에 대한 의존성을 감소시킨다. 데이터 압축(Data Compression)은 저장 효율성을 향상시키며, 센서 분석(Sensor Analysis), 로봇 인지(Robotic Perception) 및 인프라 모니터링(Infrastructure Monitoring)은 지능형 시스템이 이전에 식별되지 않았던 운영 패턴을 인식할 수 있도록 한다.

모델 선택(Model Selection)과 평가(Evaluation)는 비지도 학습에서 명시적인 정답 데이터(Ground Truth)가 부족한 경우가 많기 때문에 특히 어려운 문제로 남아 있다. 실루엣 점수(Silhouette Score)와 같은 내부 평가 지표(Internal Metric)는 군집의 응집도(Cohesion)와 분리도(Separation)를 측정하며, 외부 평가 지표(External Metric)는 참조 레이블(Reference Label)을 사용할 수 있는 경우 발견된 구조와 비교한다. 안정성 분석(Stability Analysis), 시각화(Visualization), 하이퍼파라미터 민감도(Hyperparameter Sensitivity) 및 도메인 검증(Domain Validation)은 학습된 패턴의 신뢰성과 실질적인 유용성을 평가하기 위한 상호 보완적인 근거를 제공한다.

종단 간 비지도 학습 프로젝트(End-to-End Unsupervised Learning Project)는 데이터 준비(Data Preparation), 특징 공학(Feature Engineering), 모델 선택(Model Selection), 학습(Training), 평가(Evaluation), 시각화(Visualization) 및 배포(Deployment)의 체계적인 통합을 요구한다. 전처리 변환(Preprocessing Transformation)은 개발 환경(Development Environment)과 운영 환경(Production Environment) 사이에서 일관성을 유지해야 한다. 재현 가능한 실험(Reproducible Experiment), 문서화된 구성 설정(Documented Configuration), 계산 성능 벤치마킹(Computational Benchmarking) 및 지속적인 모니터링(Continuous Monitoring)은 데이터 분포가 변화하더라도 발견된 구조가 의미를 유지하도록 지원한다.

비지도 학습과 현대 딥러닝(Deep Learning) 사이의 관계는 점점 더 중요해지고 있다. 학습된 임베딩(Learned Embedding), 잠재 표현(Latent Representation), 오토인코더(Autoencoder) 및 비지도 사전 학습(Unsupervised Pretraining)은 표현 학습(Representation Learning), 자기지도 학습(Self-Supervised Learning) 및 생성 모델링(Generative Modeling)을 위한 개념적 기반을 확립한다. 이러한 접근 방식은 지능형 시스템이 대규모의 레이블 없는 정보를 활용하면서 데이터 주석 요구사항(Annotation Requirement)을 줄이고, 다양한 응용 분야에 걸친 지식 전이(Knowledge Transfer)를 지원할 수 있도록 한다.

궁극적으로 비지도 학습(Unsupervised Learning)은 사전에 정의된 정답을 요구하지 않고 원시 관측 데이터(Raw Observation)를 구조화된 지식(Structured Knowledge)으로 변환한다. 비지도 학습의 성공은 단순히 알고리즘의 정교함뿐만 아니라 적절한 데이터 표현, 타당한 가정(Justified Assumption), 신뢰할 수 있는 평가(Reliable Evaluation) 및 실질적인 시스템 통합(Practical Integration)에 의존한다. 이러한 원리를 숙달하는 것은 새롭게 나타나는 패턴(Emerging Pattern)을 발견하고, 익숙하지 않은 환경으로부터 학습하며, 점차 자율적인 의사결정(Autonomous Decision-Making)을 지원할 수 있는 적응형 인공지능 시스템(Adaptive AI System)을 개발하기 위한 기반을 확립한다.

## 09.01 Concept Map

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)의 개념적 구조(Conceptual Structure)는 수학적 기반(Mathematical Foundation), 학습 알고리즘(Learning Algorithm), 데이터 표현(Data Representation), 평가 전략(Evaluation Strategy) 및 실제 응용(Practical Application)을 하나의 통합된 프레임워크(Unified Framework)로 연결한다. 핵심 목표는 사전에 정의된 목표 레이블(Target Label) 없이 관측 데이터로부터 의미 있는 정보를 발견하는 것이다. 각각의 주요 학습 접근 방식은 데이터의 내재적 구조(Underlying Data Structure)에 대한 서로 다른 측면을 다루면서 지능형 정보 처리(Intelligent Information Processing)에 대한 폭넓은 이해에 기여한다.

비지도 학습의 기반에는 선형대수학(Linear Algebra), 확률 이론(Probability Theory), 통계학(Statistics), 최적화(Optimization) 및 기하학(Geometry)에서 도출된 수학적 원리가 존재한다. 선형대수학은 변환(Transformation)과 특징 표현(Feature Representation)을 지원하고, 확률 이론은 불확실성(Uncertainty)과 분포(Distribution)를 설명하며, 통계학은 관계와 편차를 식별하는 방법을 제공한다. 최적화는 알고리즘이 특정 학습 목표(Learning Objective)를 충족하는 매개변수(Parameter)와 표현(Representation)을 발견할 수 있도록 한다.

데이터 표현(Data Representation)은 수학적 기반과 학습 알고리즘 사이의 연결을 확립한다. 원시 관측 데이터(Raw Observation)는 관련 특성을 포착하는 수치적 특징(Numerical Feature), 벡터(Vector), 행렬(Matrix) 또는 임베딩(Embedding)으로 변환된다. 특징 스케일링(Feature Scaling), 정규화(Normalization), 결측값 처리(Missing Value Handling) 및 특징 선택(Feature Selection)은 알고리즘이 유사도(Similarity), 거리(Distance), 밀도(Density) 및 구조적 관계(Structural Relationship)를 해석하는 방식에 영향을 미친다. 표현 품질(Representation Quality)은 발견된 패턴의 신뢰성에 직접적인 영향을 미친다.

군집화(Clustering)는 유사한 관측 데이터의 그룹을 발견하는 개념적 분기를 나타낸다. K-평균(K-Means)은 중심점 기반 분할(Centroid-Based Partitioning)을 통해 이러한 문제에 접근하며, 계층적 군집화(Hierarchical Clustering)는 중첩된 조직 구조(Nested Organizational Structure)를 구성하고, DBSCAN은 밀도로 연결된 영역(Density-Connected Region)을 식별한다. 가우시안 혼합 모델(Gaussian Mixture Model)은 확률적 소속도(Probabilistic Membership)를 도입하여 내재적 데이터 분포의 통계적 모델링(Statistical Modeling)을 통해 군집화와 밀도 추정(Density Estimation) 사이의 직접적인 연결을 확립한다.

차원 축소(Dimensionality Reduction)는 복잡한 관측 데이터를 압축적이고 정보성이 높은 표현(Informative Representation)으로 변환하는 데 중점을 두는 또 다른 주요 분기이다. 주성분 분석(Principal Component Analysis, PCA)은 분산(Variance)의 지배적인 방향을 보존하는 반면, t-SNE와 UMAP은 이웃 관계(Neighborhood Relationship)를 강조하는 비선형 임베딩(Nonlinear Embedding)을 구성한다. 오토인코더(Autoencoder)는 신경망(Neural Network)을 통해 차원 축소를 확장하며, 전통적인 비지도 학습 방법(Classical Unsupervised Method)을 현대적인 표현 학습(Representation Learning)과 연결한다.

군집화(Clustering)와 차원 축소(Dimensionality Reduction) 사이의 관계는 고차원 환경(High-Dimensional Environment)에서 특히 중요하다. 차원 축소는 중복 정보(Redundant Information)를 제거하고, 계산 복잡도(Computational Complexity)를 감소시키며, 유사도 측정(Similarity Measurement)의 효과를 향상시킬 수 있다. 이후 군집화는 변환된 특징 공간(Transformed Feature Space) 내에서 관측 데이터를 조직화할 수 있다. 그러나 차원 축소는 의미 있는 그룹을 구분하는 데 필수적인 정보를 제거할 가능성도 존재한다.

밀도 추정(Density Estimation)은 관측 데이터가 특징 공간(Feature Space) 전체에 어떻게 분포하는지를 모델링함으로써 비지도 학습에 대한 확률적 해석(Probabilistic Interpretation)을 확립한다. 히스토그램(Histogram)은 이산적 근사(Discrete Approximation)를 제공하고, 커널 밀도 추정(Kernel Density Estimation, KDE)은 부드러운 확률 밀도 함수(Probability Density Function)를 생성하며, 모수적 접근 방식(Parametric Approach)은 특정 분포 계열(Distribution Family)을 가정한다. 혼합 모델(Mixture Model)은 여러 분포를 결합하여 확률적 모델링(Probabilistic Modeling)과 소프트 군집화(Soft Clustering) 사이의 개념적 연결을 형성한다.

다양체 학습(Manifold Learning)은 복잡한 관측 데이터가 저차원 구조(Low-Dimensional Structure) 근처에 집중될 수 있다는 가설을 통해 기하학적 추론(Geometric Reasoning)과 비선형 차원 축소(Nonlinear Dimensionality Reduction)를 연결한다. Isomap은 측지 관계(Geodesic Relationship)를 근사하고, 국소 선형 임베딩(Locally Linear Embedding, LLE)은 이웃 재구성 특성(Neighborhood Reconstruction Property)을 보존하며, 스펙트럴 임베딩(Spectral Embedding)은 그래프 연결성(Graph Connectivity)을 활용한다. 그래프 기반 표현(Graph-Based Representation)은 이러한 관계와 내재적 기하학적 특성을 이해하기 위한 공통의 수학적 프레임워크를 제공한다.

이상 탐지(Anomaly Detection)는 비정상적인 관측 데이터를 식별함으로써 통계적 모델링(Statistical Modeling), 군집화(Clustering), 밀도 추정(Density Estimation) 및 표현 학습(Representation Learning)을 연결한다. 통계적 방법(Statistical Method)은 예상 분포로부터의 편차를 식별하고, 거리 기반 방법(Distance-Based Method)은 주변 샘플과의 분리 정도를 분석하며, 밀도 기반 방법(Density-Based Method)은 상대적으로 희소한 영역을 탐지한다. 고립 포레스트(Isolation Forest)와 오토인코더 기반 접근 방식(Autoencoder-Based Approach)은 고립(Isolation)과 재구성 오차(Reconstruction Error)를 기반으로 하는 대안적 메커니즘을 제공한다.

이상 탐지(Anomaly Detection)와 밀도 추정(Density Estimation) 사이의 개념적 관계는 비정상적인 샘플이 상대적으로 낮은 확률 밀도(Probability Density)를 가진 영역에 존재하는 경우가 많다는 관찰에서 비롯된다. 그러나 낮은 확률이 반드시 비정상 행동(Abnormal Behavior)을 의미하는 것은 아니다. 문맥적 이상(Contextual Anomaly), 시간적 의존성(Temporal Dependency) 및 정상적인 운영 상태 전환(Operational Transition)은 추가적인 해석을 요구하며, 이는 이상 탐지에서 도메인 지식(Domain Knowledge)과 적절한 데이터 표현의 중요성을 보여준다.

모델 선택(Model Selection)과 평가(Evaluation)는 모든 비지도 학습 접근 방식을 연결하는 공통의 개념적 계층(Conceptual Layer)을 형성한다. 내부 평가 지표(Internal Evaluation Metric)는 참조 레이블(Reference Label)을 요구하지 않고 구조적 특성을 분석하는 반면, 외부 평가 지표(External Evaluation Metric)는 발견된 패턴을 사용 가능한 정답 데이터(Ground Truth)와 비교한다. 안정성 분석(Stability Analysis), 재구성 품질(Reconstruction Quality), 이웃 관계 보존(Neighborhood Preservation) 및 실질적 유용성(Practical Usefulness)은 서로 다른 학습 목표를 평가하기 위한 상호 보완적인 관점을 제공한다.

하이퍼파라미터 조정(Hyperparameter Tuning)은 알고리즘의 가정(Algorithmic Assumption)과 관측된 학습 결과(Learning Outcome) 사이의 연결을 확립한다. K-평균의 군집 개수(Number of Clusters), DBSCAN의 이웃 반경(Neighborhood Radius), 커널 밀도 추정의 대역폭(Bandwidth) 및 표현 학습의 임베딩 차원(Embedding Dimensionality)은 알고리즘이 발견하는 구조에 영향을 미친다. 체계적인 실험(Systematic Experimentation)은 관측된 패턴이 서로 다른 구성 설정(Configuration), 데이터셋(Dataset) 및 초기화 조건(Initialization Condition)에서도 안정적으로 유지되는지를 판단하도록 지원한다.

실제 응용(Practical Application)은 이론적 학습 메커니즘(Theoretical Learning Mechanism)과 운영 요구사항(Operational Requirement)을 연결한다. 고객 세분화(Customer Segmentation)는 군집화를 활용하고, 데이터 압축(Data Compression)은 차원 축소에 의존하며, 산업 모니터링(Industrial Monitoring)은 이상 탐지를 활용한다. 로봇 인지(Robotic Perception)는 기하학적 표현(Geometric Representation), 센서 군집화(Sensor Clustering) 및 특징 학습(Feature Learning)을 결합하며, 인프라 분석(Infrastructure Analysis)은 새롭게 발생하는 운영상의 문제를 식별하기 위해 통계적 모델링과 시계열 이상 탐지(Time-Series Anomaly Detection)를 통합한다.

종단 간 학습 파이프라인(End-to-End Learning Pipeline)은 이러한 개념적 분기들을 연속적인 공학 프로세스(Engineering Process)로 통합한다. 데이터 획득(Data Acquisition)과 전처리(Preprocessing)는 입력 기반을 확립하고, 특징 공학(Feature Engineering)은 적절한 표현을 구성하며, 모델 선택(Model Selection)은 학습 메커니즘을 결정한다. 학습(Training), 평가(Evaluation), 시각화(Visualization), 배포(Deployment) 및 모니터링(Monitoring)은 발견된 패턴을 실제 운영 역량(Operational Capability)으로 변환하는 동시에 재현성(Reproducibility)과 변화하는 데이터 분포에 대한 적응(Adaptation)을 지원한다.

비지도 학습(Unsupervised Learning)은 잠재 표현(Latent Representation), 신경망 임베딩(Neural Embedding) 및 사전 학습 전략(Pretraining Strategy)을 통해 고급 인공지능(Advanced Artificial Intelligence)과도 중요한 연결을 확립한다. 오토인코더(Autoencoder)는 데이터 압축을 심층 신경망(Deep Neural Network)과 연결하며, 확률적 혼합 모델(Probabilistic Mixture Model)은 생성 모델링(Generative Modeling)과 관련된 원리를 도입한다. 표현 학습(Representation Learning)과 자기지도 학습(Self-Supervised Learning)은 대규모의 레이블 없는 관측 데이터로부터 정보성이 높은 특징을 구성함으로써 이러한 기반을 확장한다.

통합된 개념적 프레임워크(Integrated Conceptual Framework)의 관점에서 비지도 학습은 수학적 추론(Mathematical Reasoning), 구조적 발견(Structural Discovery), 확률적 모델링(Probabilistic Modeling), 기하학적 표현(Geometric Representation) 및 실용적인 인공지능 공학(Practical AI Engineering)을 연결한다. 각각의 알고리즘은 독립적으로 분리된 기술이 아니라 상호 보완적인 메커니즘(Complementary Mechanism)이다. 이러한 알고리즘의 관계, 가정, 한계 및 평가 요구사항(Evaluation Requirement)을 이해하는 것은 레이블 없는 관측 데이터를 실행 가능한 지식(Actionable Knowledge)으로 변환하는 신뢰성 높은 학습 시스템(Reliable Learning System)을 구축할 수 있도록 한다.

## 09.02 Exercises

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)의 연습 문제(Exercise)는 이론적 이해(Theoretical Understanding), 수학적 추론(Mathematical Reasoning), 알고리즘 구현(Algorithmic Implementation) 및 실질적인 문제 해결 능력(Problem-Solving Capability)을 강화하도록 설계된다. 지도 학습(Supervised Learning)의 연습 문제와 달리, 이러한 활동은 사전에 정의된 목표 레이블(Target Label)에 의존하지 않고 의미 있는 구조를 발견하는 데 중점을 둔다. 학습자는 서로 다른 가정(Assumption), 표현(Representation) 및 최적화 목표(Optimization Objective)가 데이터셋에서 발견되는 패턴에 어떠한 영향을 미치는지 분석해야 한다.

먼저 지도 학습(Supervised Learning)과 비지도 학습(Unsupervised Learning) 사이의 근본적인 차이점을 살펴본다. 명시적인 목표 레이블을 사용할 수 없을 때 학습 목표(Learning Objective)가 어떻게 변화하는지 설명하고, 통계적 관계(Statistical Relationship)를 발견하는 것이 반드시 의미 있는 지식(Meaningful Knowledge)을 보장하지 않는 이유를 논의한다. 고객 행동(Customer Behavior), 산업용 센서 측정값(Industrial Sensor Measurement) 및 로봇 인지(Robotic Perception)와 관련된 사례를 고려하여 각각의 응용 분야에 적합한 비지도 학습 목표를 식별한다.

서로 다른 크기, 분포 및 분리 정도를 가진 여러 그룹으로 구성된 합성 데이터셋(Synthetic Dataset)을 사용하여 K-평균 군집화 알고리즘(K-Means Clustering Algorithm)을 분석한다. 군집 개수(Number of Clusters), 초기화 전략(Initialization Strategy) 및 난수 시드(Random Seed)를 변경할 때 군집 할당(Cluster Assignment)이 어떻게 변화하는지 살펴본다. 군집 내 제곱합(Within-Cluster Sum of Squares, WCSS)과 실루엣 점수(Silhouette Score)를 계산하고, 군집화 왜곡(Clustering Distortion)을 최소화하는 것만으로는 의미 있는 그룹의 발견을 보장할 수 없는 이유를 설명한다.

동일한 데이터셋에 계층적 군집화(Hierarchical Clustering)와 K-평균(K-Means)을 적용하여 두 알고리즘을 비교한다. 단일 연결법(Single Linkage), 완전 연결법(Complete Linkage), 평균 연결법(Average Linkage) 및 워드 연결법(Ward Linkage)이 결과적인 계층 구조(Hierarchical Structure)에 어떠한 영향을 미치는지 분석한다. 덴드로그램(Dendrogram)에 표현된 관계를 해석하고, 서로 다른 절단 임계값(Cutting Threshold)이 군집 할당에 미치는 영향을 확인한다. 대규모 데이터셋을 처리할 때 계층적 군집화의 계산 요구사항(Computational Requirement)과 실질적인 한계(Practical Limitation)를 논의한다.

불규칙한 형태의 군집, 중첩 영역(Overlapping Region) 및 무작위로 분포된 잡음(Noise)을 포함하는 데이터셋에 DBSCAN을 적용하여 밀도 기반 군집화(Density-Based Clustering)를 탐구한다. 이웃 반경(Neighborhood Radius)과 최소 이웃 샘플 개수(Minimum Number of Neighboring Samples)를 변경하여 군집화 결과에 미치는 영향을 분석한다. DBSCAN과 K-평균을 비교하고, 밀도 기반 접근 방식(Density-Based Approach)이 중심점 기반 알고리즘(Centroid-Based Algorithm)으로 적절하게 표현하기 어려운 복잡한 기하학적 구조(Geometric Structure)를 식별할 수 있는 이유를 설명한다.

서로 다른 평균(Mean), 공분산 행렬(Covariance Matrix) 및 혼합 비율(Mixing Proportion)을 가진 여러 가우시안 분포(Gaussian Distribution)로부터 관측 데이터를 생성하여 가우시안 혼합 모델(Gaussian Mixture Model, GMM)을 분석한다. 기댓값 최대화 알고리즘(Expectation-Maximization Algorithm, EM)이 반복적인 갱신(Iterative Update)을 통해 모델 매개변수를 추정하는 방식을 살펴본다. 확률적 소속도 할당(Probabilistic Membership Assignment)과 하드 군집화(Hard Clustering)의 결과를 비교하고, 공분산 가정(Covariance Assumption)이 추정된 분포의 유연성과 신뢰성에 어떠한 영향을 미치는지 설명한다.

상관관계가 있는 수치적 특징(Correlated Numerical Feature)을 포함하는 데이터셋을 사용하여 주성분 분석(Principal Component Analysis, PCA)을 분석한다. 관측 데이터를 표준화(Standardization)하고, 공분산 행렬(Covariance Matrix)을 계산하며, 주성분(Principal Component)과 관련된 고윳값(Eigenvalue) 및 고유벡터(Eigenvector)를 살펴본다. 전체 분산(Total Variance)의 특정 비율을 보존하기 위해 필요한 주성분의 개수를 결정하고, 차원 축소(Dimensionality Reduction), 정보 손실(Information Loss) 및 재구성 오차(Reconstruction Error) 사이의 관계를 분석한다.

복잡한 관계를 포함하는 고차원 데이터셋(High-Dimensional Dataset)을 사용하여 PCA, t-SNE 및 UMAP을 비교한다. 각각의 알고리즘이 저차원 공간(Low-Dimensional Space) 내에서 지역 이웃(Local Neighborhood), 전역 구조(Global Structure) 및 잠재적인 그룹 경계(Group Boundary)를 어떻게 표현하는지 살펴본다. 퍼플렉시티(Perplexity), 이웃 크기(Neighborhood Size) 및 임베딩 차원(Embedding Dimensionality)의 영향을 분석한다. 시각적으로 매력적인 임베딩(Embedding)이 반드시 의미 있는 군집에 대한 신뢰할 수 있는 근거를 제공하지 않는 이유를 설명한다.

비선형 차원 축소(Nonlinear Dimensionality Reduction)와 특징 학습(Feature Learning)을 분석하기 위해 오토인코더(Autoencoder)를 구축한다. 서로 다른 잠재 공간 차원(Latent Space Dimension), 신경망 아키텍처(Network Architecture), 활성화 함수(Activation Function) 및 재구성 목표(Reconstruction Objective)를 사용하여 실험한다. 재구성 오차(Reconstruction Error)와 후속 군집화 성능(Downstream Clustering Performance)을 활용하여 학습된 표현(Learned Representation)과 주성분을 비교한다. 과도한 모델 용량(Model Capacity)이 압축된 표현(Compressed Representation)의 유용성을 감소시킬 수 있는 이유를 논의한다.

합성 관측 데이터(Synthetic Observation)에 히스토그램 기반 방법(Histogram-Based Method), 커널 밀도 추정(Kernel Density Estimation, KDE) 및 모수적 확률 모델(Parametric Probability Model)을 적용하여 밀도 추정(Density Estimation)을 분석한다. 히스토그램 구간 너비(Histogram Bin Width)와 커널 대역폭(Kernel Bandwidth)이 추정된 분포에 미치는 영향을 살펴본다. 결과적인 밀도 추정값(Density Estimate)을 알려진 생성 분포(Generating Distribution)와 비교하고, 과도한 평활화(Excessive Smoothing), 불충분한 평활화(Insufficient Smoothing), 통계적 편향(Statistical Bias) 및 추정 분산(Estimation Variance) 사이의 관계를 설명한다.

고차원 공간에 내재된 곡면(Curved Surface)을 표현하는 합성 데이터셋을 사용하여 다양체 학습(Manifold Learning)을 탐구한다. Isomap, 국소 선형 임베딩(Locally Linear Embedding, LLE) 및 스펙트럴 임베딩(Spectral Embedding)을 적용하여 저차원 구조(Low-Dimensional Structure)를 복원한다. 이웃 그래프 구성(Neighborhood Graph Construction)이 임베딩 품질(Embedding Quality)에 어떠한 영향을 미치는지 분석하고, 관측 데이터가 비선형 다양체(Nonlinear Manifold) 근처에 존재할 때 유클리드 거리(Euclidean Distance)가 내재적 기하학적 관계(Intrinsic Geometric Relationship)를 적절하게 표현하지 못할 수 있는 이유를 설명한다.

정상 관측 데이터(Normal Observation), 고립된 이상치(Isolated Outlier) 및 문맥적 이상(Contextual Abnormality)을 포함하는 데이터셋을 사용하여 이상 탐지(Anomaly Detection)를 분석한다. 표준 점수(Z-Score), K-최근접 이웃(K-Nearest Neighbors, KNN), 국소 이상치 요인(Local Outlier Factor, LOF), 고립 포레스트(Isolation Forest) 및 오토인코더 기반 탐지(Autoencoder-Based Detection)를 비교한다. 이상치 비율 가정(Contamination Assumption)과 결정 임계값(Decision Threshold)이 탐지 성능(Detection Performance)에 미치는 영향을 살펴보고, 통계적으로 특이한 관측 데이터와 운영상 의미 있는 이상(Operationally Meaningful Anomaly)을 구분한다.

변화하는 운영 조건(Operating Condition)에서 수집된 시계열 센서 측정값(Time-Series Sensor Measurement)으로 이상 탐지 연습 문제를 확장한다. 모의 장비 성능 저하(Simulated Equipment Degradation), 측정 잡음(Measurement Noise), 일시적 교란(Transient Disturbance) 및 점진적인 분포 변화(Gradual Distribution Shift)를 도입한다. 시간 윈도우(Temporal Window)와 특징 추출(Feature Extraction)이 탐지 신뢰성(Detection Reliability)에 어떠한 영향을 미치는지 분석하고, 산업 모니터링 환경(Industrial Monitoring Environment)에서 오경보(False Alarm)와 미탐지(Missed Detection)가 초래하는 결과를 평가한다.

일관된 전처리(Preprocessing) 및 평가 조건(Evaluation Condition)에서 여러 비지도 학습 알고리즘을 비교하는 모델 선택 실험(Model Selection Experiment)을 설계한다. 내부 평가 지표(Internal Metric), 참조 레이블(Reference Label)을 사용할 수 있는 경우의 외부 평가 지표(External Metric), 계산 요구사항(Computational Requirement) 및 하이퍼파라미터 변화에 대한 민감도(Hyperparameter Sensitivity)를 분석한다. 서로 다른 난수 시드(Random Seed)와 데이터 부분집합(Data Subset)을 사용하여 실험을 반복함으로써 발견된 구조가 안정성(Stability)과 재현성(Reproducibility)을 유지하는지 확인한다.

앞서 수행한 연습 문제들을 데이터 준비(Data Preparation), 특징 공학(Feature Engineering), 모델 선택(Model Selection), 학습(Training), 평가(Evaluation), 시각화(Visualization) 및 배포(Deployment)를 포함하는 종단 간 비지도 학습 워크플로(End-to-End Unsupervised Learning Workflow)로 통합한다. 실험 구성 설정(Experimental Configuration), 알고리즘의 가정(Algorithmic Assumption), 평가 결과(Evaluation Result) 및 식별된 한계(Identified Limitation)를 문서화한다. 데이터 분포 변화(Distribution Change), 전처리 불일치(Preprocessing Inconsistency) 및 계산 제약(Computational Constraint)이 배포된 시스템에 어떠한 영향을 미칠 수 있는지 고려한다.

이러한 연습 문제의 최종 목표는 실질적인 요구사항(Practical Requirement)에 따라 비지도 학습 기법(Unsupervised Learning Technique)을 선택하고, 구현하며, 평가하고, 통합할 수 있는 능력을 개발하는 것이다. 학습자는 단순한 알고리즘 실행(Algorithm Execution)을 넘어 발견된 패턴에 대한 비판적 해석(Critical Interpretation)으로 발전해야 한다. 이러한 연습 문제를 성공적으로 완료하는 것은 표현 학습(Representation Learning), 자기지도 학습(Self-Supervised Learning), 생성 모델링(Generative Modeling) 및 신뢰성 높은 산업용 인공지능 시스템 개발(Reliable Industrial AI System Development)을 위한 기반을 확립한다.

## 09.03 Projects [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)의 실전 프로젝트(Practical Project)는 수학적 원리(Mathematical Principle), 알고리즘 지식(Algorithmic Knowledge), 소프트웨어 구현(Software Implementation) 및 실제 문제 해결(Real-World Problem-Solving)을 완전한 인공지능 시스템(AI System)으로 통합할 수 있는 기회를 제공한다. 이러한 프로젝트는 개별 알고리즘에만 집중하기보다는 문제 정의(Problem Definition), 데이터 준비(Data Preparation), 특징 공학(Feature Engineering), 모델 선택(Model Selection), 평가(Evaluation), 배포(Deployment) 및 운영 모니터링(Operational Monitoring)을 포함하는 전체 학습 생명주기(Learning Lifecycle)를 강조한다.

고객 세분화 프로젝트(Customer Segmentation Project)는 실제 비즈니스 문제에 군집화 기법(Clustering Technique)을 적용하기 위한 효과적인 출발점을 제공한다. 거래 기록(Transaction Record), 구매 빈도(Purchasing Frequency), 소비 패턴(Spending Pattern) 및 고객 상호작용 이력(Customer Interaction History)은 의미 있는 수치적 특징(Numerical Feature)으로 변환될 수 있다. 이후 K-평균(K-Means), 계층적 군집화(Hierarchical Clustering), DBSCAN 및 가우시안 혼합 모델(Gaussian Mixture Model)을 비교하여 서로 다른 고객 그룹을 식별하고 행동 특성(Behavioral Characteristic)을 분석할 수 있다.

고객 세분화 구현(Customer Segmentation Implementation)은 결측값 처리(Missing Value Handling), 특징 스케일링(Feature Scaling), 범주형 인코딩(Categorical Encoding) 및 탐색적 데이터 분석(Exploratory Data Analysis)을 포함해야 한다. 군집 품질(Cluster Quality)은 실루엣 점수(Silhouette Score), 데이비스-볼딘 지수(Davies-Bouldin Index) 및 반복 실험(Repeated Experiment)에서의 안정성(Stability)을 사용하여 평가할 수 있다. 결과적으로 도출된 고객 프로파일(Customer Profile)은 군집 분리도(Cluster Separation)와 응집도(Compactness)에 대한 수학적 측정값에만 의존하지 않고 비즈니스 요구사항(Business Requirement)에 따라 해석되어야 한다.

고차원 데이터 시각화 프로젝트(High-Dimensional Data Visualization Project)는 이미지 데이터셋(Image Dataset), 문서 임베딩(Document Embedding) 또는 다변량 센서 측정값(Multivariate Sensor Measurement)을 사용하여 차원 축소 기법(Dimensionality Reduction Technique)의 효과를 분석할 수 있다. 주성분 분석(Principal Component Analysis, PCA), t-SNE, UMAP 및 오토인코더(Autoencoder)를 구현하여 압축된 표현(Compact Representation)을 생성할 수 있다. 각각의 효과는 이웃 관계 보존(Neighborhood Preservation), 재구성 품질(Reconstruction Quality), 계산 요구사항(Computational Requirement) 및 후속 분석 성능(Downstream Analytical Performance)을 통해 비교되어야 한다.

지능형 데이터 압축 프로젝트(Intelligent Data Compression Project)는 선형 변환(Linear Transformation)과 신경망(Neural Network)이 필수 정보를 보존하면서 저장 공간 요구사항(Storage Requirement)을 어떻게 감소시키는지 탐구할 수 있다. PCA와 오토인코더는 이미지 또는 센서 측정값의 압축된 표현을 구성하기 위한 상호 보완적인 접근 방식(Complementary Approach)을 제공한다. 실험에서는 압축률(Compression Ratio), 재구성 오차(Reconstruction Error), 추론 지연시간(Inference Latency), 메모리 사용량(Memory Consumption) 및 후속 인공지능 응용에 필요한 특징의 보존 여부를 분석해야 한다.

확률 밀도 모델링 프로젝트(Probability Density Modeling Project)는 히스토그램(Histogram), 커널 밀도 추정(Kernel Density Estimation, KDE), 가우시안 분포(Gaussian Distribution) 및 가우시안 혼합 모델(Gaussian Mixture Model, GMM)을 사용하여 복잡한 데이터셋의 내재적 분포(Underlying Distribution)를 분석할 수 있다. 알려진 생성 분포(Generating Distribution)를 가진 합성 데이터셋(Synthetic Dataset)은 통제된 실험 환경(Controlled Experimental Environment)을 제공하며, 실제 측정값은 실질적인 불확실성(Practical Uncertainty)을 도입한다. 모델 비교(Model Comparison)는 학습에 사용하지 않은 데이터의 로그 가능도(Held-Out Log-Likelihood), 추정 안정성(Estimation Stability) 및 하이퍼파라미터 구성에 대한 민감도(Sensitivity)를 고려해야 한다.

다양체 학습 프로젝트(Manifold Learning Project)는 고차원 관측 공간(High-Dimensional Observation Space)에 내재된 비선형 기하학적 구조(Nonlinear Geometric Structure)를 분석할 수 있다. 합성 곡면(Synthetic Curved Surface), 로봇 이동 궤적(Robotic Trajectory) 또는 이미지 시퀀스(Image Sequence)는 Isomap, 국소 선형 임베딩(Locally Linear Embedding, LLE) 및 스펙트럴 임베딩(Spectral Embedding)을 사용하여 분석할 수 있다. 구현 과정에서는 이웃 구성(Neighborhood Construction), 그래프 연결성(Graph Connectivity), 측정 잡음(Measurement Noise) 및 샘플링 밀도(Sampling Density)가 내재적 기하학적 관계(Intrinsic Geometric Relationship)의 복원에 어떠한 영향을 미치는지 분석해야 한다.

산업용 이상 탐지 프로젝트(Industrial Anomaly Detection Project)는 제조 장비(Manufacturing Equipment)에서 수집된 온도(Temperature), 진동(Vibration), 전류(Electrical Current), 압력(Pressure) 및 음향 측정값(Acoustic Measurement)을 활용할 수 있다. 통계적 방법(Statistical Method), K-최근접 이웃(K-Nearest Neighbors, KNN), 국소 이상치 요인(Local Outlier Factor, LOF), 고립 포레스트(Isolation Forest) 및 오토인코더를 구현하여 비정상적인 운영 조건(Abnormal Operating Condition)을 식별할 수 있다. 각각의 모델은 탐지 신뢰성(Detection Reliability), 오경보 빈도(False Alarm Frequency), 계산 효율성(Computational Efficiency) 및 운영 해석 가능성(Operational Interpretability)에 따라 평가되어야 한다.

시계열 이상 탐지 프로젝트(Time-Series Anomaly Detection Project)는 시간적 의존성(Temporal Dependency)과 변화하는 운영 조건(Operational Condition)을 통합함으로써 기존의 이상 탐지를 확장한다. 슬라이딩 윈도우(Sliding Window), 통계적 특징 추출(Statistical Feature Extraction), 주파수 영역 분석(Frequency-Domain Analysis) 및 시퀀스 기반 오토인코더(Sequence-Based Autoencoder)는 장비의 행동 특성을 표현할 수 있다. 실험에서는 고립된 이상(Isolated Abnormality), 점진적인 성능 저하(Gradual Degradation), 문맥적 이상(Contextual Anomaly) 및 서로 다른 운영 상태(Operating State) 사이의 정상적인 전환을 구분해야 한다.

로봇 인지 프로젝트(Robotic Perception Project)는 라이다 포인트 클라우드(LiDAR Point Cloud), 깊이 영상(Depth Image), 카메라 임베딩(Camera Embedding) 및 관성 센서 측정값(Inertial Sensor Measurement)에 비지도 학습을 적용할 수 있다. 밀도 기반 군집화(Density-Based Clustering)는 공간적으로 연결된 객체(Spatially Connected Object)를 식별할 수 있으며, 차원 축소는 압축된 환경 표현(Environmental Representation)을 구성할 수 있다. 이러한 시스템은 광범위한 수동 데이터 주석(Manual Annotation) 없이 장애물 분석(Obstacle Analysis), 환경 지도 작성(Environmental Mapping), 장면 이해(Scene Understanding) 및 반복적으로 나타나는 공간 패턴(Spatial Pattern)의 발견을 지원할 수 있다.

인프라 모니터링 프로젝트(Infrastructure Monitoring Project)는 건물(Building), 교통 네트워크(Transportation Network), 에너지 시스템(Energy System) 또는 산업 시설(Industrial Facility)에서 수집된 이기종 센서 스트림(Heterogeneous Sensor Stream)을 통합할 수 있다. 군집화는 반복적으로 나타나는 운영 상태를 식별하고, 밀도 추정은 정상 행동(Normal Behavior)의 특성을 모델링하며, 이상 탐지는 새롭게 발생하는 편차(Emerging Deviation)를 식별할 수 있다. 프로젝트는 운영 신뢰성(Operational Reliability)을 향상시키기 위해 문맥 정보(Contextual Information), 적응형 모니터링 전략(Adaptive Monitoring Strategy) 및 인간에 의한 검증(Human Verification)을 포함해야 한다.

특징 학습 및 사전 학습 프로젝트(Feature Learning and Pretraining Project)는 레이블 없는 데이터셋(Unlabeled Dataset)이 후속 지도 학습 성능(Downstream Supervised Learning Performance)에 어떻게 기여하는지 분석할 수 있다. 오토인코더와 기타 비지도 표현 학습 방법(Unsupervised Representation Learning Method)은 분류 모델(Classification Model) 또는 회귀 모델(Regression Model)을 학습하기 전에 정보성이 높은 잠재 특징(Informative Latent Feature)을 생성할 수 있다. 비교 실험(Comparative Experiment)은 일관된 데이터 분할(Data Partition)과 동등한 평가 조건(Evaluation Condition)을 사용하여 예측 성능(Predictive Performance), 데이터 주석 요구사항(Annotation Requirement), 학습 효율성(Training Efficiency) 및 일반화(Generalization)를 평가해야 한다.

종합적인 모델 선택 프로젝트(Comprehensive Model Selection Project)는 서로 다른 차원(Dimensionality), 잡음 수준(Noise Level), 샘플 크기(Sample Size) 및 구조적 특성(Structural Characteristic)을 가진 데이터셋에서 여러 비지도 학습 알고리즘을 비교해야 한다. 하이퍼파라미터 탐색(Hyperparameter Search), 반복 초기화(Repeated Initialization), 재표본 추출(Resampling) 및 민감도 분석(Sensitivity Analysis)은 개별 접근 방식의 강점과 한계를 발견할 수 있도록 한다. 참조 레이블(Reference Label)을 사용할 수 있는 경우에는 비지도 모델 적합(Unsupervised Model Fitting)에 포함하지 않고 평가 목적으로만 사용해야 한다.

소프트웨어 구현(Software Implementation)은 모든 프로젝트에서 모듈성(Modularity), 재현성(Reproducibility) 및 유지보수성(Maintainability)을 강조해야 한다. NumPy, pandas, SciPy, scikit-learn, PyTorch 및 TensorFlow와 같은 파이썬 라이브러리(Python Library)는 수치 계산(Numerical Computation)과 머신러닝(Machine Learning)을 위한 상호 보완적인 기능을 제공한다. 전처리(Preprocessing), 학습(Training), 평가(Evaluation), 시각화(Visualization) 및 추론(Inference)을 위한 독립적인 모듈(Module)은 체계적인 실험(Systematic Experimentation), 구성 요소 교체(Component Replacement), 자동화된 테스트(Automated Testing) 및 일관된 배포(Consistent Deployment)를 가능하게 한다.

배포(Deployment)는 실험적 모델(Experimental Model)을 이전에 관측되지 않은 데이터를 처리할 수 있는 운영 서비스(Operational Service)로 변환해야 한다. 저장된 전처리 구성(Preprocessing Configuration), 모델 매개변수(Model Parameter), 특징 정의(Feature Definition) 및 결정 임계값(Decision Threshold)은 학습 환경(Training Environment)과 추론 환경(Inference Environment) 사이에서 일관성을 유지해야 한다. 모니터링(Monitoring)은 잠재적인 성능 저하(Potential Degradation)를 식별하기 위해 데이터 분포 변화(Distribution Shift), 군집 안정성(Cluster Stability), 재구성 오차(Reconstruction Error), 이상 점수 분포(Anomaly Score Distribution), 추론 지연시간(Inference Latency) 및 자원 활용률(Resource Utilization)을 분석해야 한다.

이러한 프로젝트를 성공적으로 완료하기 위해서는 단순히 알고리즘을 구현하거나 우수한 평가 점수(Evaluation Score)를 확보하는 것 이상의 역량이 필요하다. 각각의 프로젝트는 목표(Objective), 데이터셋 특성(Dataset Characteristic), 수학적 가정(Mathematical Assumption), 실험 구성(Experimental Configuration), 평가 결과(Evaluation Result), 한계(Limitation) 및 배포 요구사항(Deployment Requirement)을 문서화해야 한다. 이러한 통합적 접근 방식(Integrated Approach)은 고급 표현 학습(Advanced Representation Learning), 자기지도 학습(Self-Supervised Learning), 생성 모델링(Generative Modeling), 로봇공학(Robotics) 및 확장 가능한 산업용 인공지능 공학(Scalable Industrial AI Engineering)을 위한 실질적인 기반을 확립한다.
