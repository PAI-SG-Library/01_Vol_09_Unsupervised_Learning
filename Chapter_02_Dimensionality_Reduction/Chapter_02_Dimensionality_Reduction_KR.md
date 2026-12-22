**Volume 09. Unsupervised Learning**

# 02. Dimensionality Reduction

## 02.00 Why Dimensionality Reduction

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

차원 축소(Dimensionality Reduction)는 고차원 데이터(High-Dimensional Data)의 핵심 정보와 내재된 구조를 보존하면서 저차원 표현(Low-Dimensional Representation)으로 변환하는 기계학습(Machine Learning)의 핵심 기술이다. 현대 인공지능(Artificial Intelligence) 시스템은 수백 개, 수천 개 또는 수백만 개의 특징(Feature)을 포함하는 데이터셋(Dataset)을 빈번하게 처리한다. 그러나 특징의 수를 증가시키는 것이 반드시 학습이나 의사결정(Decision-Making)의 품질 향상으로 이어지는 것은 아니다.

고차원 데이터는 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 유전체학(Genomics), 금융 분석(Financial Analytics), 산업 자동화(Industrial Automation), 자율 로봇(Autonomous Robotics) 등 다양한 응용 분야에서 생성된다. 이미지는 수많은 픽셀(Pixel)을 포함하며, 문서는 방대한 특징 벡터(Feature Vector)로 표현되고, 산업용 기계는 다차원 센서 측정값(Multidimensional Sensor Measurement)을 지속적으로 생성한다. 이러한 데이터를 직접 처리하는 것은 상당한 계산적·통계적 문제를 유발한다.

차원 축소의 주요 목적 중 하나는 차원의 저주(Curse of Dimensionality)를 극복하는 것이다. 차원의 수가 증가함에 따라 특징 공간(Feature Space)의 부피는 기하급수적으로 증가하며, 가용한 관측값(Observation)은 점차 희소해진다. 결과적으로 내재된 데이터 분포(Data Distribution)를 신뢰성 있게 표현하기 위해 훨씬 많은 학습 샘플(Training Sample)이 필요할 수 있으며, 통계적 추정(Statistical Estimation)과 패턴 발견(Pattern Discovery)은 점진적으로 어려워진다.

고차원성(High Dimensionality)은 거리 기반 학습 알고리즘(Distance-Based Learning Algorithm)의 신뢰성에도 영향을 미친다. 많은 고차원 공간에서 관측값 사이의 거리는 점차 유사해지며, 가까운 샘플과 멀리 떨어진 샘플 사이의 구별이 어려워진다. 거리 집중(Distance Concentration)이라고 알려진 이러한 현상은 군집화(Clustering), 최근접 이웃 분류(Nearest-Neighbor Classification), 밀도 추정(Density Estimation), 유사도 검색(Similarity Search), 이상 탐지(Anomaly Detection) 알고리즘의 효과를 저하시킬 수 있다.

또 다른 중요한 목적은 중복 정보(Redundant Information)를 제거하는 것이다. 실제 환경의 데이터셋에는 동일하거나 유사한 내재적 현상을 설명하는 강한 상관관계(Correlation)를 가진 특징들이 빈번하게 존재한다. 예를 들어, 인접한 산업용 센서에서 수집된 온도 측정값은 거의 동일한 시간적 변화 특성(Temporal Behavior)을 나타낼 수 있다. 차원 축소는 상관관계가 있는 정보를 압축된 표현(Compact Representation)으로 통합함으로써 데이터 내부의 의미 있는 변동을 보존하면서 중복성(Redundancy)을 감소시킨다.

잡음 감소(Noise Reduction)는 차원 축소의 또 다른 중요한 장점이다. 고차원 데이터셋에는 측정 오차(Measurement Error), 무관한 속성(Irrelevant Attribute), 환경적 교란(Environmental Disturbance), 무작위 변동(Random Fluctuation)이 포함되는 경우가 많다. 이러한 요소들은 의미 있는 패턴을 가리고 학습 성능에 부정적인 영향을 미칠 수 있다. 적절한 차원 축소 기법은 불필요한 변동을 억제하고 신호 대 잡음비(Signal-to-Noise Ratio)를 향상시킬 수 있지만, 분산이 낮더라도 중요한 정보를 무분별하게 제거해서는 안 된다.

차원 축소는 인공지능 생애주기(AI Lifecycle) 전반에 걸쳐 계산 효율성(Computational Efficiency)을 향상시킬 수 있다. 입력 특징(Input Feature)의 수를 감소시키면 다양한 행렬 연산(Matrix Operation), 거리 계산(Distance Calculation), 최적화 절차(Optimization Procedure)에 필요한 계산량이 감소한다. 더욱 작은 특징 표현(Feature Representation)은 메모리 사용량(Memory Consumption), 저장 공간 요구량(Storage Requirement), 학습 시간(Training Duration), 추론 지연시간(Inference Latency), 분산 학습 환경(Distributed Learning Environment)의 통신 오버헤드(Communication Overhead)를 줄일 수 있다.

일반화 성능(Generalization Performance)의 향상 역시 차원 축소를 통해 얻을 수 있는 잠재적인 이점이다. 지나치게 큰 특징 공간에서 학습된 기계학습 모델은 의미 있는 관계보다 우연한 상관관계(Accidental Correlation)와 특정 데이터셋에 종속된 잡음(Dataset-Specific Noise)을 학습할 수 있다. 차원 축소는 표현을 유용한 정보를 포함하는 차원으로 제한함으로써 일종의 정규화(Regularization) 역할을 수행하며, 이전에 관측하지 못한 데이터에 대해서도 모델이 더욱 신뢰성 있는 성능을 달성하도록 지원한다.

차원 축소의 효과는 주변 차원성(Ambient Dimensionality)과 내재 차원성(Intrinsic Dimensionality)의 구분과 밀접한 관련이 있다. 주변 차원성은 기록된 전체 특징의 수를 의미하는 반면, 내재 차원성은 데이터를 지배하는 독립 변수(Independent Variable)의 실질적인 수를 나타낸다. 많은 복잡한 데이터셋은 원래 측정값의 차원보다 훨씬 적은 수의 차원으로 표현할 수 있는 내재 구조(Underlying Structure)를 가지고 있다.

차원 축소는 일반적으로 특징 선택(Feature Selection) 또는 특징 추출(Feature Extraction)을 포함한다. 특징 선택은 원본 데이터셋에서 유용한 정보를 포함하는 변수를 식별하고 유지하면서 불필요한 속성을 제거하는 방법이다. 특징 추출은 기존 특징들을 압축된 표현으로 변환하여 새로운 변수를 구성하는 방법이다. 특징 선택은 원래 특징의 의미를 보존하는 반면, 특징 추출은 여러 변수에 걸쳐 분산되어 있는 관계를 포착할 수 있다.

주성분 분석(Principal Component Analysis, PCA)은 널리 사용되는 선형 차원 축소(Linear Dimensionality Reduction) 기법이다. 주성분 분석은 데이터셋에서 가장 큰 분산(Variance)과 관련된 직교 방향(Orthogonal Direction)을 식별하고, 관측값을 축소된 주성분(Principal Component) 집합으로 투영(Projection)한다. 고유값 분해(Eigenvalue Decomposition) 또는 특잇값 분해(Singular Value Decomposition)를 통해 주성분 분석은 데이터 압축(Data Compression), 비상관화(Decorrelation), 탐색적 분석(Exploratory Analysis)을 위한 수학적으로 해석 가능한 기반을 제공한다.

선형 판별 분석(Linear Discriminant Analysis, LDA)은 차원 축소를 위한 지도학습(Supervised Learning) 기반 접근법을 제공한다. 클래스 레이블(Class Label) 없이 전체 분산을 최대화하는 방향을 식별하는 주성분 분석과 달리, 선형 판별 분석은 클래스 내부 변동(Within-Class Variation)에 비해 알려진 클래스 사이의 분리도를 향상시키는 투영 방향을 탐색한다. 이러한 차이는 적절한 차원 축소 방법이 정보 보존(Information Preservation) 또는 클래스 판별(Class Discrimination)이라는 목적에 따라 달라진다는 것을 보여준다.

의미 있는 데이터 구조를 선형 투영(Linear Projection)만으로 충분히 표현할 수 없는 경우에는 비선형 차원 축소(Nonlinear Dimensionality Reduction)가 필요하다. t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)과 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP) 등의 기법은 중요한 이웃 관계(Neighborhood Relationship)를 보존하고자 한다. 이러한 방법은 복잡한 데이터셋을 탐색하고 고차원 학습 표현(Learned Representation)을 시각화하는 데 특히 유용하다.

오토인코더(Autoencoder)는 차원 축소를 신경망 기반 표현 학습(Neural Representation Learning) 영역으로 확장한다. 오토인코더는 입력 데이터를 압축된 잠재 표현(Latent Representation)으로 변환하는 인코더(Encoder)와 원래 입력 데이터를 복원하려는 디코더(Decoder)로 구성된다. 적절한 제약조건(Constraint)을 적용하고 학습할 경우, 오토인코더는 비선형 의존관계(Nonlinear Dependency)를 포착하고 유용한 잠재 특징(Latent Feature)을 발견하며, 압축(Compression), 잡음 제거(Denoising), 이상 탐지 등의 응용을 지원할 수 있다.

시각화(Visualization)는 차원 축소의 가장 직관적인 응용 분야 중 하나이다. 인간은 수백 개 또는 수천 개의 차원에 걸쳐 존재하는 기하학적 관계(Geometric Relationship)를 직접 해석할 수 없다. 관측값을 2차원 또는 3차원 공간으로 투영하면 군집(Cluster), 이상값(Outlier), 클래스 중첩(Class Overlap), 분포 패턴(Distribution Pattern)에 대한 탐색적 분석이 가능해진다. 그러나 시각적으로 나타나는 분리 현상이 반드시 원래 특징 공간에서 통계적으로 유의미한 분리를 입증하는 것은 아니다.

적절한 축소 차원 수를 선택하기 위해서는 정보 보존과 계산 효율성 사이의 균형을 고려해야 한다. 과도한 차원 축소는 판별 특징(Discriminative Feature), 희귀 사건(Rare Event), 미세한 구조적 관계(Structural Relationship)를 제거할 수 있으며, 불충분한 차원 축소는 불필요한 복잡성을 유지할 수 있다. 설명 분산(Explained Variance), 재구성 오차(Reconstruction Error), 이웃 관계 보존(Neighborhood Preservation), 후속 작업 성능(Downstream Task Performance)은 축소된 표현의 품질을 평가하기 위한 상호 보완적인 기준을 제공한다.

실제 인공지능 파이프라인(AI Pipeline)에서 차원 축소는 데이터 전처리(Data Preprocessing), 특징 공학(Feature Engineering), 모델 학습(Model Training), 평가(Evaluation), 배포(Deployment)와 통합되어야 한다. 일반화 성능을 평가할 때 변환 매개변수(Transformation Parameter)는 반드시 학습 데이터(Training Data)만을 사용하여 학습함으로써 정보 누출(Information Leakage)을 방지해야 한다. 궁극적으로 차원 축소는 단순히 특징의 수를 감소시키는 메커니즘이 아니라, 효율적이고 유용한 정보를 포함하며 실제 운영에 활용할 수 있는 표현을 구축하기 위한 체계적인 접근법이다.

## 02.01 PCA

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

주성분 분석(Principal Component Analysis, PCA)은 가능한 한 많은 분산(Variance)을 보존하면서 고차원 데이터셋(High-Dimensional Dataset)을 저차원 표현(Low-Dimensional Representation)으로 변환하는 핵심적인 선형 차원 축소(Linear Dimensionality Reduction) 기법이다. 주성분 분석은 원래 특징 공간(Feature Space)에서 지배적인 변동 방향을 식별하고, 주성분(Principal Component)이라고 불리는 새로운 변수들을 구성한다. 이러한 주성분은 데이터에 내재된 통계적 구조(Statistical Structure)를 압축된 형태로 표현한다.

주성분 분석의 주요 목적은 많은 실제 데이터셋이 상관관계가 있는 특징(Correlated Feature)과 중복 정보(Redundant Information)를 포함한다는 점에서 비롯된다. 여러 변수가 유사한 물리적 또는 통계적 현상을 설명하는 경우, 모든 변수를 독립적으로 처리하면 불필요한 계산 복잡도(Computational Complexity)가 발생할 수 있다. 주성분 분석은 상관관계가 있는 변수들을 상호 비상관 주성분(Uncorrelated Principal Component)으로 변환함으로써 이러한 문제를 해결하고, 중복성을 감소시키며 후속 기계학습(Machine Learning) 연산을 단순화한다.

수학적으로 주성분 분석은 각각의 관측값(Observation)을 다차원 특징 공간(Multidimensional Feature Space) 내의 벡터(Vector)로 표현한다. 목적은 첫 번째 축이 가능한 최대 분산을 포착하고, 두 번째 축은 첫 번째 축과 직교(Orthogonal)하면서 나머지 분산을 최대한 포착하며, 이후의 축들도 동일한 원리를 따르는 새로운 좌표계(Coordinate System)를 식별하는 것이다. 결과적으로 생성된 좌표계는 통계적 변동(Statistical Variation)의 크기에 따라 정보를 체계적으로 구성한다.

주성분 분석을 적용하기 전에 적절한 데이터 전처리(Data Preprocessing)를 수행하는 것이 필수적이다. 평균 중심화(Mean Centering)는 각 특징의 관측값에서 해당 특징의 평균을 차감하여 변환된 데이터셋이 원점(Origin)을 중심으로 분포하도록 한다. 특징들이 서로 상당히 다른 수치적 척도(Numerical Scale) 또는 측정 단위(Measurement Unit)를 가지는 경우에는 표준화(Standardization)도 필요할 수 있다. 적절한 스케일링(Scaling)이 수행되지 않으면 수치적 크기가 큰 변수들이 주성분에 과도한 영향을 미칠 수 있다.

공분산 행렬(Covariance Matrix)은 전통적인 주성분 분석의 수학적 기반을 제공한다. 공분산 행렬은 개별 특징의 분산과 특징 쌍 사이의 공분산 관계(Covariance Relationship)를 설명한다. 양의 공분산(Positive Covariance)은 두 변수가 함께 증가하는 경향을 나타내는 반면, 음의 공분산(Negative Covariance)은 서로 반대 방향으로 변동하는 경향을 나타낸다. 주성분 분석은 공분산 행렬을 분석함으로써 원래 변수들에 걸쳐 나타나는 지배적인 공동 변동(Joint Variation) 패턴을 포착하는 방향을 식별한다.

고유 분해(Eigen Decomposition)는 공분산 행렬로부터 주성분을 식별하는 데 사용되는 핵심적인 수학 연산이다. 고유 분해는 정방행렬(Square Matrix)을 고유값(Eigenvalue)과 이에 대응하는 고유벡터(Eigenvector)로 분해한다. 고유벡터는 해당 선형 변환(Linear Transformation)에서 방향이 유지되는 축을 나타내며, 고유값은 해당 방향을 따라 적용되는 스케일링 계수(Scaling Factor)를 결정한다. 공분산 행렬의 고유값은 항상 음이 아닌 값(Nonnegative Value)을 가진다.

주성분 분석에서 공분산 행렬의 고유벡터는 주성분의 방향을 정의하며, 이에 대응하는 고유값은 해당 방향을 따라 포착되는 분산의 크기를 정량화한다. 더 큰 고유값과 연관된 고유벡터는 더 많은 통계적 변동을 포함하는 방향을 나타낸다. 따라서 고유값을 내림차순(Descending Order)으로 정렬하면 전체 분산(Total Variance)에 대한 기여도를 기준으로 각 주성분의 상대적 중요도(Relative Importance)를 결정할 수 있다.

차원 축소는 가장 큰 고유값에 대응하는 고유벡터의 부분집합(Subset)을 선택함으로써 이루어진다. 이러한 고유벡터는 평균 중심화된 원래 관측값을 축소된 차원의 좌표계로 변환하는 투영 행렬(Projection Matrix)을 구성한다. 데이터셋이 100개의 특징을 포함하는 경우, 10개의 주성분을 선택하면 10차원 표현이 생성되며, 이는 동일한 차원 수를 가지는 선형 직교 투영(Linear Orthogonal Projection) 가운데 가능한 최대 분산을 보존한다.

설명 분산 비율(Explained Variance Ratio)은 각 주성분이 포착하는 전체 분산의 비율을 측정한다. 이 비율은 해당 주성분의 고유값을 모든 고유값의 합으로 나누어 계산한다. 누적 설명 분산(Cumulative Explained Variance)은 선택된 여러 주성분의 결합된 기여도를 나타낸다. 일반적으로 90%, 95% 또는 99%와 같은 임계값(Threshold)이 초기 지침으로 사용되지만, 최적의 임계값은 응용 분야별 정보 요구사항(Information Requirement)에 따라 달라진다.

특잇값 분해(Singular Value Decomposition, SVD)는 주성분 분석을 구현하기 위한 대안적인 계산 접근법을 제공한다. 특잇값 분해는 공분산 행렬을 명시적으로 구성하고 분해하는 대신, 평균 중심화된 데이터 행렬(Data Matrix)을 직교 행렬(Orthogonal Matrix)과 특잇값(Singular Value)으로 직접 분해한다. 오른쪽 특이벡터(Right Singular Vector)는 주성분의 방향에 대응한다. 이러한 접근법은 특히 대규모 데이터셋이나 상관관계가 높은 데이터셋을 처리할 때 향상된 수치적 안정성(Numerical Stability)을 제공할 수 있다.

주성분 분석은 축소된 표현으로부터 원래 데이터셋을 근사적으로 재구성(Approximate Reconstruction)하는 기능도 지원한다. 역변환(Inverse Transformation)은 선택된 주성분의 좌표를 원래 특징 공간으로 다시 투영하고 특징별 평균값을 복원한다. 재구성 오차(Reconstruction Error)는 차원 축소 과정에서 손실된 정보의 양을 측정한다. 표준 제곱 오차 목적함수(Squared-Error Objective)에서 주성분 분석은 평균 중심화된 데이터에 대한 최적의 선형 저계수 근사(Linear Low-Rank Approximation)를 제공한다.

파이썬(Python)에서 주성분 분석을 실제로 구현할 때는 일반적으로 넘파이(NumPy)와 사이킷런(Scikit-learn)을 활용한다. 일반적인 작업 흐름(Workflow)은 수치형 관측값을 불러오고, 결측값(Missing Value)을 처리하며, 적절한 특징 스케일링(Feature Scaling)을 적용하는 과정으로 시작된다. 이후 주성분 분석 추정기(PCA Estimator)에 원하는 주성분의 수 또는 설명 분산 임계값을 설정한다. fit 메서드는 변환 매개변수(Transformation Parameter)를 학습하고, transform 메서드는 축소된 차원의 특징 표현(Feature Representation)을 생성한다.

사이킷런의 주성분 분석 구현은 학습된 변환을 분석하기 위한 여러 속성(Attribute)을 제공한다. components\\_ 속성은 주성분의 방향을 포함하고, explained_variance\\_ 속성은 각 주성분이 포착한 분산을 설명하며, explained_variance_ratio\\_ 속성은 각 주성분의 상대적 기여도를 나타낸다. inverse_transform 메서드는 근사 재구성을 가능하게 한다. 이러한 인터페이스(Interface)는 체계적인 평가(Evaluation), 시각화(Visualization), 후속 기계학습 알고리즘(Downstream Machine Learning Algorithm)과의 통합을 지원한다.

주성분 분석을 지도학습(Supervised Learning) 또는 비지도학습(Unsupervised Learning) 파이프라인(Pipeline)에 통합할 때는 데이터 누출(Data Leakage)을 방지하는 것이 필수적이다. 모델 평가 과정에서 특징 스케일링과 주성분 분석의 변환 매개변수는 반드시 학습 데이터(Training Data)만을 사용하여 추정해야 한다. 이후 검증 데이터(Validation Data), 테스트 데이터(Test Data), 운영 환경의 관측값(Production Observation)은 동일하게 학습된 매개변수를 사용하여 변환해야 한다. 사이킷런 파이프라인(Scikit-learn Pipeline)은 일관된 전처리 및 변환 절차를 유지하기 위한 편리한 메커니즘을 제공한다.

주성분 분석은 컴퓨터 비전(Computer Vision), 산업용 센서 분석(Industrial Sensor Analytics), 로봇공학(Robotics), 금융 모델링(Financial Modeling), 과학 연구(Scientific Research) 등에서 중요한 응용 가치를 가진다. 주성분 분석은 이미지 표현(Image Representation)을 압축하고, 상관관계가 있는 센서 측정값을 요약하며, 군집화(Clustering)의 계산 비용을 감소시키고, 복잡한 시스템 내부의 지배적인 운영 패턴(Operating Pattern)을 식별할 수 있다. 그러나 주성분은 작업별 관련성(Task-Specific Relevance)이 아닌 분산을 최대화하므로, 낮은 분산을 가진 특징에도 여전히 중요한 정보가 포함되어 있을 수 있다.

주성분 분석의 한계는 주로 선형 가정(Linear Assumption)과 특징 스케일링, 이상값(Outlier), 분포 특성(Distributional Characteristic)에 대한 민감성(Sensitivity)에서 비롯된다. 복잡한 비선형 구조(Nonlinear Structure)를 처리하기 위해서는 다양체 학습(Manifold Learning)이나 신경망 기반 오토인코더(Neural Autoencoder)와 같은 대안적인 방법이 필요할 수 있다. 궁극적으로 효과적인 주성분 분석 엔지니어링(PCA Engineering)은 단순히 차원 축소 비율(Dimensionality Reduction Ratio)에만 의존하는 것이 아니라, 설명 분산, 재구성 정확도(Reconstruction Accuracy), 계산 효율성(Computational Efficiency), 해석 가능성(Interpretability), 후속 작업 성능(Downstream Performance) 사이의 균형을 확보하는 것을 요구한다.

## 02.02 LDA

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

선형 판별 분석(Linear Discriminant Analysis, LDA)은 지도학습 기반 차원 축소(Supervised Dimensionality Reduction)와 분류(Classification)에 사용되는 통계적 기법이다. 클래스 레이블(Class Label)을 고려하지 않고 최대 분산(Maximum Variance)의 방향을 식별하는 주성분 분석(Principal Component Analysis, PCA)과 달리, 선형 판별 분석은 알려진 클래스 사이의 분리도를 최대화하는 저차원 표현(Low-Dimensional Representation)을 구성한다. 주요 목적은 전체적인 통계적 변동(Statistical Variation)보다 판별 정보(Discriminative Information)를 보존하는 것이다.

선형 판별 분석은 차원 축소(Dimensionality Reduction)와 비지도학습(Unsupervised Learning)의 광범위한 맥락에서 소개되지만, 학습 과정에서 클래스 레이블을 요구하기 때문에 근본적으로 지도학습(Supervised Learning) 기법에 해당한다. 선형 판별 분석과 비지도학습 기반 차원 축소 방법을 비교하면 서로 다른 학습 목적(Learning Objective)이 특징 표현(Feature Representation), 정보 보존(Information Preservation), 데이터의 기하학적 구성(Geometric Organization)에 어떠한 영향을 미치는지에 대한 중요한 통찰을 얻을 수 있다.

선형 판별 분석의 기본 원리는 서로 다른 클래스 분포(Class Distribution) 사이의 거리를 최대화하는 동시에 동일한 클래스에 속하는 관측값(Observation)의 산포(Dispersion)를 최소화하는 투영 방향(Projection Direction)을 식별하는 것이다. 효과적인 판별 투영(Discriminant Projection)은 개별 클래스 내부의 관측값을 밀집된 집단으로 구성하고 클래스 사이의 상대적인 분리도를 증가시킴으로써 축소된 차원의 특징 공간(Feature Space)에서 더욱 신뢰성 있는 분류를 가능하게 한다.

다수의 수치형 특징(Numerical Feature)으로 표현되는 여러 클래스를 포함한 데이터셋(Dataset)을 고려해 보자. 원래 특징 공간에서는 무관한 변수(Irrelevant Variable), 측정 잡음(Measurement Noise), 상관관계가 있는 특징(Correlated Feature)으로 인해 클래스 분포가 상당 부분 중첩될 수 있다. 선형 판별 분석은 클래스 판별(Class Discrimination)에 의미 있게 기여하지 않는 변동을 억제하면서 클래스별 특성(Class-Specific Characteristic)을 강조하는 특징들의 선형 결합(Linear Combination)을 식별하고자 한다.

선형 판별 분석의 수학적 기반(Mathematical Foundation)은 클래스별 평균(Class Mean), 전체 데이터셋 평균(Overall Dataset Mean), 그리고 두 가지 기본적인 산포 행렬(Scatter Matrix)을 계산하는 과정으로 구성된다. 클래스 내 산포 행렬(Within-Class Scatter Matrix)은 각각의 클래스 평균을 중심으로 관측값이 분산되는 정도를 설명한다. 클래스 간 산포 행렬(Between-Class Scatter Matrix)은 각 클래스에 포함된 관측값의 수에 따라 가중치를 부여하여 전체 데이터셋 평균을 중심으로 개별 클래스 평균이 분산되는 정도를 설명한다.

클래스 내 산포 행렬은 동일한 범주(Category)에 속하는 관측값 사이에 존재하는 변동성(Variability)을 측정한다. 클래스 내 산포가 크다는 것은 개별 클래스에 속하는 샘플(Sample)이 특징 공간 전반에 걸쳐 넓게 분포되어 있음을 의미한다. 선택된 투영 방향을 따라 이러한 변동성을 최소화하면 밀집된 클래스 표현(Compact Class Representation)의 형성을 촉진하고 후속 분류 결정(Classification Decision)의 일관성을 향상시킬 수 있다.

클래스 간 산포 행렬은 개별 클래스의 평균 표현(Mean Representation) 사이에 존재하는 차이를 정량화한다. 상당한 클래스 간 산포와 관련된 투영 방향은 의미 있는 판별 정보(Discriminatory Information)를 제공할 수 있다. 선형 판별 분석은 클래스 내 산포와 클래스 간 산포를 동시에 고려함으로써 클래스 내부의 변동성에 비해 클래스 사이의 효과적인 분리를 제공하는 방향을 식별한다.

전통적인 선형 판별 분석의 최적화 목적(Optimization Objective)은 일반적으로 피셔 판별 기준(Fisher\'s Discriminant Criterion)과 관련된다. 이 기준은 클래스 내 산포에 대한 클래스 간 산포의 비율을 최대화하는 투영을 탐색한다. 결과적으로 이러한 최적화 문제(Optimization Problem)는 일반화 고유값 문제(Generalized Eigenvalue Problem)로 정식화할 수 있으며, 고유벡터(Eigenvector)는 판별 방향(Discriminant Direction)을 결정하고 이에 대응하는 고유값(Eigenvalue)은 각 방향의 상대적인 판별 중요도(Discriminatory Significance)를 나타낸다.

두 개의 클래스를 포함하는 분류 문제(Classification Problem)에서 선형 판별 분석은 하나의 판별 차원(Discriminant Dimension)을 생성할 수 있다. 여러 클래스를 포함하는 데이터셋의 경우, 독립적인 판별 성분(Discriminant Component)의 최대 개수는 일반적으로 원래 특징의 수와 전체 클래스 수에서 1을 뺀 값 중 더 작은 값으로 제한된다. 따라서 원래 데이터셋이 수천 개의 특징을 포함하더라도 선형 판별 분석은 상당한 수준의 차원 축소를 달성할 수 있다.

전통적인 확률적 선형 판별 분석(Probabilistic LDA)은 각 클래스 내부의 관측값이 근사적으로 다변량 가우시안 분포(Multivariate Gaussian Distribution)를 따르며, 모든 클래스가 공통 공분산 행렬(Common Covariance Matrix)을 공유한다고 가정한다. 이러한 가정하에서 결과적으로 생성되는 분류 경계(Classification Boundary)는 선형(Linear) 형태를 가진다. 그러나 피셔 판별 기준에 기반한 차원 축소의 정식화는 실제 데이터셋에서 이러한 분포 가정(Distributional Assumption)이 완벽하게 충족되지 않더라도 여전히 유용할 수 있다.

높은 분산을 가진 방향(High-Variance Direction)이 의미 있는 클래스 차이와 일치하지 않는 경우에는 주성분 분석과 선형 판별 분석 사이의 차이가 특히 중요하다. 주성분 분석은 환경적 조건(Environmental Condition)이나 무관한 통계적 변동에 의해 지배되는 방향을 유지할 수 있는 반면, 선형 판별 분석은 더 강력한 클래스 판별 능력을 제공하는 저분산 방향(Low-Variance Direction)을 식별할 수 있다. 그러나 선형 판별 분석은 클래스 레이블의 가용성(Availability), 정확성(Accuracy), 대표성(Representativeness)에 의존한다.

파이썬(Python)에서 선형 판별 분석을 실제로 구현할 때는 일반적으로 사이킷런(Scikit-learn)에서 제공하는 LinearDiscriminantAnalysis 추정기(Estimator)를 활용한다. 해당 구현은 학습 과정에서 수치형 특징 행렬(Numerical Feature Matrix)과 이에 대응하는 클래스 레이블을 입력으로 사용한다. fit 메서드는 클래스 통계량(Class Statistics)과 판별 매개변수(Discriminant Parameter)를 추정하며, transform 메서드는 관측값을 시각화(Visualization) 또는 후속 학습(Downstream Learning)에 적합한 저차원 특징 공간으로 투영한다.

사이킷런은 선형 판별 분석을 위해 특잇값 분해(Singular Value Decomposition, SVD), 최소제곱법(Least Squares), 고유값 기반 접근법(Eigenvalue-Based Approach)을 포함한 여러 계산 솔버(Computational Solver)를 제공한다. 특잇값 분해 솔버는 공분산 행렬을 명시적으로 구성하지 않으므로 고차원 데이터셋(High-Dimensional Dataset)에 유용하다. 고유값 기반 솔버는 차원 축소와 공분산 수축(Covariance Shrinkage)을 지원하는 반면, 최소제곱법 솔버는 분류를 지원하지만 차원 변환(Dimensionality Transformation)은 지원하지 않는다.

가용한 학습 샘플(Training Sample)의 수에 비해 특징의 수가 많은 경우, 클래스 내 공분산 행렬 또는 산포 행렬이 특이행렬(Singular Matrix)이 되거나 수치적으로 불량한 조건(Ill-Conditioned)을 가질 수 있다. 정규화 선형 판별 분석(Regularized LDA)과 공분산 수축 기법은 제한된 관측값에 대한 공분산 추정(Covariance Estimation)의 민감도를 감소시킴으로써 수치적 안정성(Numerical Stability)을 향상시킬 수 있다. 중요한 판별 정보가 보존된다는 조건하에서 선형 판별 분석을 적용하기 전에 주성분 분석을 수행할 수도 있다.

선형 판별 분석 구현을 평가하기 위해서는 축소된 표현의 품질과 후속 학습 작업에서의 효과를 모두 검토해야 한다. 분류 정확도(Classification Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 혼동 행렬(Confusion Matrix)은 유용한 성능 측정 지표(Performance Metric)를 제공한다. 판별 성분의 시각화는 클래스 중첩(Class Overlap)을 확인하는 데 활용할 수 있으며, 교차 검증(Cross-Validation)은 학습된 투영이 이전에 관측하지 못한 데이터에 대해서도 일반화(Generalization)될 수 있는지를 판단하는 데 도움을 준다.

종단 간 인공지능 파이프라인(End-to-End AI Pipeline)에서 데이터 전처리(Data Preprocessing)와 선형 판별 분석의 매개변수(Parameter)는 정보 누출(Information Leakage)을 방지하기 위해 반드시 학습 데이터(Training Data)만을 사용하여 추정해야 한다. 검증 데이터(Validation Data)와 테스트 데이터(Test Data)의 관측값은 이전에 학습된 투영을 사용하여 변환해야 한다. 선형 판별 분석은 클래스 레이블을 명시적으로 활용하기 때문에 이러한 데이터 분리(Data Separation)가 특히 중요하며, 부적절한 전처리 절차는 실제보다 지나치게 낙관적인 평가 결과(Evaluation Result)를 초래할 수 있다.

선형 판별 분석은 얼굴 인식(Facial Recognition), 생의학적 분류(Biomedical Classification), 산업 품질 검사(Industrial Quality Inspection), 고장 진단(Fault Diagnosis), 로봇 인지(Robotic Perception) 등에서 실질적인 응용 가치를 가진다. 선형 구조(Linear Structure)는 계산 효율성(Computational Efficiency)과 비교적 높은 해석 가능성을 가진 특징 변환(Feature Transformation)을 제공한다. 그러나 비선형 클래스 경계(Nonlinear Class Boundary), 부정확한 레이블(Inaccurate Label), 이질적인 공분산 구조(Heterogeneous Covariance Structure), 상당한 분포 변화(Distribution Shift)는 선형 판별 분석의 효과를 제한할 수 있으며, 이러한 경우 대안적인 표현 학습(Representation Learning) 기법이 필요할 수 있다.

## 02.03 tSNE

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)은 고차원 데이터(High-Dimensional Data)를 2차원 또는 3차원 공간에서 시각화하기 위해 주로 설계된 비선형 차원 축소(Nonlinear Dimensionality Reduction) 기법이다. 주성분 분석(Principal Component Analysis, PCA)과 같은 선형 투영(Linear Projection) 방법과 달리, t-SNE는 지역적 이웃 관계(Local Neighborhood Relationship)를 보존하는 데 중점을 두며, 복잡한 통계적 구조(Statistical Structure)와 숨겨진 패턴(Hidden Pattern)을 저차원 표현(Low-Dimensional Representation)을 통해 더욱 쉽게 파악할 수 있도록 한다.

t-SNE의 기본적인 개발 동기는 고차원 데이터셋(High-Dimensional Dataset)이 선형 변환(Linear Transformation)만으로는 충분히 표현할 수 없는 비선형 관계(Nonlinear Relationship)를 빈번하게 포함한다는 점에서 비롯된다. 유사한 범주에 속하거나 공통된 특성을 공유하는 관측값(Observation)은 원래 특징 공간(Feature Space) 내에서 복잡한 기하학적 구조(Geometric Structure)를 형성할 수 있다. t-SNE는 유사한 관측값을 축소된 차원의 공간에서 서로 인접한 점으로 표현함으로써 이러한 관계를 보존하고자 한다.

t-SNE의 수학적 기반(Mathematical Foundation)은 유클리드 거리(Euclidean Distance)를 직접 보존하는 대신 확률 분포(Probability Distribution)를 통해 관측값 사이의 관계를 표현하는 확률적 이웃 임베딩(Stochastic Neighbor Embedding, SNE)에서 비롯된다. 원래의 고차원 공간에서 두 관측값 사이의 유사도(Similarity)는 하나의 관측값이 다른 관측값을 자신의 이웃으로 선택할 확률로 표현된다. 유사도가 높을수록 더 높은 이웃 확률(Neighborhood Probability)을 가진다.

고차원 유사도 분포(High-Dimensional Similarity Distribution)를 구성하기 위해 t-SNE는 개별 관측값을 중심으로 하는 가우시안 확률 분포(Gaussian Probability Distribution)를 적용한다. 각 가우시안 분포의 대역폭(Bandwidth)은 주변 관측값의 지역 밀도(Local Density)에 따라 조정된다. 이후 이러한 조건부 확률(Conditional Probability)은 대칭화(Symmetrization) 및 정규화(Normalization) 과정을 거쳐 원래 데이터셋 전체에서 관측값 쌍 사이의 유사도(Pairwise Similarity)를 설명하는 결합 확률 분포(Joint Probability Distribution)를 형성한다.

저차원 임베딩 공간(Low-Dimensional Embedding Space)에서 t-SNE는 가우시안 분포 대신 자유도(Degree of Freedom)가 1인 스튜던트 t-분포(Student\'s t-Distribution)를 사용한다. 이러한 분포는 두꺼운 꼬리(Heavy Tail) 특성을 가지므로, 유사하지 않은 관측값들을 서로 멀리 배치하면서도 해당 분리에 과도한 페널티(Penalty)를 부과하지 않는다. 이러한 특성은 고차원 이웃 구조(High-Dimensional Neighborhood Structure)를 훨씬 작은 차원의 공간으로 표현할 때 발생하는 밀집 문제(Crowding Problem)를 완화하는 데 도움을 준다.

밀집 문제는 고차원 공간이 저차원 공간보다 관측값을 배치하는 데 있어 훨씬 높은 기하학적 자유도(Geometric Freedom)를 제공하기 때문에 발생한다. 적당한 거리를 유지하는 다수의 관측값을 2차원 또는 3차원 공간으로 표현해야 하는 경우, 관측값의 위치가 과도하게 압축될 수 있다. t-SNE에서 사용하는 두꺼운 꼬리 분포(Heavy-Tailed Distribution)는 유사하지 않은 관측값 사이에 더욱 강한 분리를 제공함으로써 이러한 문제를 완화한다.

t-SNE의 최적화 목적(Optimization Objective)은 고차원 유사도 분포와 저차원 유사도 분포 사이의 쿨백-라이블러 발산(Kullback-Leibler Divergence, KL Divergence)을 최소화하는 것이다. 이러한 발산은 두 공간에서 이웃 관계가 얼마나 다르게 표현되는지를 측정한다. 이를 최소화하는 과정은 특히 높은 유사도를 가진 관측값들이 결과적으로 생성되는 저차원 임베딩(Low-Dimensional Embedding) 내에서 서로 인접한 점으로 유지되도록 하는 데 중점을 둔다.

경사 기반 최적화(Gradient-Based Optimization)는 임베딩 공간 내에서 관측값의 좌표(Coordinate)를 반복적으로 조정하는 데 사용된다. 최적화 과정에서 인력(Attractive Force)은 높은 유사도를 가진 관측값들이 서로 가까워지도록 유도하는 반면, 척력(Repulsive Force)은 서로 관련성이 낮은 관측값들이 지나치게 유사한 위치를 차지하지 않도록 한다. 이러한 힘 사이의 상호작용(Interaction)은 데이터셋 내부의 중요한 지역적 관계를 반영하는 표현을 점진적으로 생성한다.

퍼플렉시티(Perplexity)는 t-SNE에서 가장 영향력이 큰 하이퍼파라미터(Hyperparameter) 중 하나이다. 퍼플렉시티는 고차원 유사도 분포를 구성할 때 고려되는 실질적인 이웃의 수(Effective Number of Neighbors)를 제어한다. 작은 퍼플렉시티 값은 매우 국소적인 관계(Local Relationship)를 강조하는 반면, 큰 값은 더욱 광범위한 이웃 구조(Neighborhood Structure)를 반영한다. 일반적으로 5에서 50 사이의 값을 탐색하지만, 적절한 설정은 데이터셋의 크기, 밀도(Density), 구조적 복잡성(Structural Complexity)에 따라 달라진다.

학습률(Learning Rate), 초기화 전략(Initialization Strategy), 초기 과장 계수(Early Exaggeration Factor), 최적화 반복 횟수(Number of Optimization Iterations) 역시 임베딩 품질(Embedding Quality)에 상당한 영향을 미친다. 초기 과장(Early Exaggeration)은 최적화 초기 단계에서 인력 관계를 일시적으로 강화하여 서로 분리된 집단의 형성을 촉진한다. 주성분 분석 기반 초기화(PCA-Based Initialization)는 안정성을 향상시킬 수 있으며, 적절한 학습률은 임베딩된 관측값의 과도한 압축이나 불안정한 분포를 방지하는 데 도움을 준다.

파이썬(Python)에서 t-SNE를 실제로 구현할 때는 일반적으로 사이킷런(Scikit-learn)에서 제공하는 TSNE 추정기(Estimator)를 활용한다. 일반적인 작업 흐름(Workflow)은 수치형 데이터 준비(Numerical Data Preparation), 결측값 처리(Missing-Value Handling), 적절한 특징 스케일링(Feature Scaling), 하이퍼파라미터 설정(Hyperparameter Configuration)을 포함한다. fit_transform 메서드는 입력된 관측값의 저차원 좌표를 공동으로 최적화한다. 확률적 초기화(Stochastic Initialization) 또는 최적화 절차가 사용되는 경우, 난수 시드(Random Seed)를 설정하면 재현성(Reproducibility)을 향상시킬 수 있다.

수백 개 또는 수천 개의 특징(Feature)을 포함하는 데이터셋의 경우, 주성분 분석을 활용한 사전 차원 축소(Preliminary Dimensionality Reduction)는 계산 효율성(Computational Efficiency)을 향상시키고 불필요한 잡음(Noise)을 억제할 수 있다. 원래 특징 공간을 약 30\\\~50개의 주성분(Principal Component)으로 축소하는 것은 일반적인 초기 접근법이다. 그러나 유용한 정보를 포함하는 차원을 제거하면 t-SNE가 보존하고자 하는 이웃 관계에 부정적인 영향을 미칠 수 있으므로 사전 차원 축소의 효과를 신중하게 평가해야 한다.

계산 확장성(Computational Scalability)은 전통적인 t-SNE의 중요한 한계 중 하나이다. 정확한 쌍별 유사도 계산(Exact Pairwise Similarity Calculation)은 관측값의 수에 대해 제곱 수준의 계산 복잡도(Quadratic Computational Complexity)를 요구한다. 반스-헛 t-SNE(Barnes-Hut t-SNE)와 보간 기반 접근법(Interpolation-Based Approach) 등의 근사 기법(Approximation Technique)은 계산 요구량을 감소시켜 더욱 큰 데이터셋의 시각화를 실용적으로 수행할 수 있도록 하지만, 근사 정확도(Approximation Accuracy), 메모리 사용량(Memory Consumption), 실행 시간(Execution Time) 사이의 절충 관계(Trade-Off)를 수반한다.

t-SNE 시각화(Visualization)를 해석할 때는 상당한 주의가 필요하다. 분리된 군집(Cluster) 사이의 거리, 상대적인 군집 크기(Relative Cluster Size), 시각적으로 나타나는 빈 영역(Empty Region)은 반드시 원래 특징 공간의 동일한 기하학적 특성(Geometric Property)에 대응하는 것은 아니다. 또한 시각적으로 명확하게 구분되는 집단이 통계적으로 유의미한 군집의 존재를 자동으로 입증하는 것도 아니다. 따라서 다양한 하이퍼파라미터 설정과 독립적인 정량적 평가(Quantitative Evaluation)를 통해 시각적 분석 결과를 뒷받침해야 한다.

주성분 분석과 달리 전통적인 t-SNE는 이전에 관측하지 못한 데이터를 직접 변환할 수 있는 명시적 투영 함수(Explicit Projection Function)를 학습하지 않는다. 따라서 표준 사이킷런 구현은 일반적인 transform 또는 inverse_transform 메서드를 제공하지 않는다. 이러한 한계로 인해 t-SNE는 실제 운영 추론 파이프라인(Production Inference Pipeline)에서 재사용 가능한 전처리 구성요소(Preprocessing Component)로 활용하기에는 상대적으로 적합하지 않다. 다만 매개변수 기반 확장 기법(Parametric Extension)과 특수화된 구현(Specialized Implementation)은 표본 외 임베딩(Out-of-Sample Embedding)을 지원할 수 있다.

t-SNE의 실제 응용 분야에는 이미지 특징 시각화(Image Feature Visualization), 문서 임베딩 분석(Document Embedding Analysis), 유전체 데이터 탐색(Genomic Data Exploration), 산업용 센서 분석(Industrial Sensor Analytics), 이상 현상 조사(Anomaly Investigation), 로봇 인지(Robotic Perception) 등이 포함된다. 딥러닝 엔지니어(Deep Learning Engineer)는 중간 신경망 표현(Intermediate Neural Network Representation)을 분석하고, 클래스 중첩(Class Overlap)을 조사하며, 잠재적인 레이블 오류(Labeling Error)를 식별하고, 학습된 특징들이 의미 있는 의미론적 구조(Semantic Organization)를 형성하는지를 탐색하기 위해 t-SNE를 빈번하게 활용한다.

궁극적으로 t-SNE는 모든 상황에서 최적의 성능을 제공하는 차원 축소 알고리즘이라기보다 탐색적 표현 및 시각화 기법(Exploratory Representation and Visualization Technique)으로 이해해야 한다. 비선형 이웃 구조(Nonlinear Neighborhood Structure)를 발견하는 능력은 상당한 분석적 가치를 제공하지만, 신뢰성 있는 해석을 위해서는 확률적 동작(Stochastic Behavior), 하이퍼파라미터 민감도(Hyperparameter Sensitivity), 계산적 한계(Computational Limitation), 기하학적 왜곡(Geometric Distortion)에 대한 이해가 필요하다. 주성분 분석, 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP), 정량적 이웃 관계 보존 지표(Quantitative Neighborhood Preservation Metric)와의 비교는 더욱 신뢰성 있는 결론을 도출하는 데 도움을 준다.

## 02.04 UMAP

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)은 중요한 구조적 관계(Structural Relationship)를 보존하면서 고차원 데이터(High-Dimensional Data)의 압축된 표현(Compact Representation)을 구성하기 위해 설계된 비선형 차원 축소(Nonlinear Dimensionality Reduction) 기법이다. UMAP은 다양체 학습(Manifold Learning), 위상수학(Topology), 그래프 이론(Graph Theory)의 수학적 개념을 결합하여 내재된 패턴(Underlying Pattern)을 식별한다. UMAP은 탐색적 데이터 분석(Exploratory Data Analysis), 시각화(Visualization), 특징 추출(Feature Extraction), 표현 학습(Representation Learning)에 널리 활용된다.

UMAP의 기본적인 개발 동기는 고차원 관측값(High-Dimensional Observation)이 원래 특징 공간(Feature Space) 내부에 내재된 저차원 구조(Low-Dimensional Structure)를 빈번하게 형성한다는 점에서 비롯된다. 이러한 가정은 복잡한 데이터셋(Dataset)이 상대적으로 적은 수의 독립 변수(Independent Variable)를 사용하여 표현될 수 있음을 제시하는 다양체 가설(Manifold Hypothesis)과 밀접한 관련이 있다. UMAP은 이러한 내재 구조를 근사하고 축소된 차원의 임베딩 공간(Embedding Space)에서 표현하고자 한다.

최대 분산(Maximum Variance)의 선형 방향을 식별하는 주성분 분석(Principal Component Analysis, PCA)과 달리, UMAP은 인접한 관측값 사이의 비선형 관계(Nonlinear Relationship)에 중점을 둔다. UMAP은 지역적 연결성(Local Connectivity)에 대한 수학적 표현을 구성하고 차원 축소 과정에서 이러한 관계를 보존하고자 한다. 이러한 접근법은 기존의 선형 투영(Linear Projection)을 통해 충분히 포착할 수 없는 복잡한 구조를 표현할 수 있도록 한다.

UMAP의 수학적 기반(Mathematical Foundation)은 리만 기하학(Riemannian Geometry)과 대수적 위상수학(Algebraic Topology)의 개념을 포함한다. 이론적 정식화(Theoretical Formulation)는 관측값이 지역적으로 의미 있는 거리 척도(Distance Metric)를 갖는 다양체(Manifold)에서 표본 추출(Sampling)되었다고 가정한다. UMAP은 지역적 기하학적 관계(Local Geometric Relationship)를 근사하고 이를 전역적 위상 표현(Global Topological Representation)으로 통합함으로써 내재된 데이터 구조에 대한 계산적으로 실용적인 근사 표현(Approximate Representation)을 구성한다.

UMAP의 첫 번째 주요 계산 단계(Computational Stage)는 원래의 고차원 관측값으로부터 최근접 이웃 그래프(Nearest-Neighbor Graph)를 구성하는 것이다. 각 관측값은 그래프 노드(Graph Node)로 표현되며, 인접한 관측값 사이의 연결은 지역적 관계(Local Relationship)를 나타낸다. 대규모의 복잡한 데이터셋을 처리할 때 계산 요구량(Computational Requirement)을 감소시키기 위해 근사 최근접 이웃 탐색 알고리즘(Approximate Nearest-Neighbor Search Algorithm)이 일반적으로 활용된다.

UMAP은 지역 적응형 거리 변환(Locally Adaptive Distance Transformation)을 사용하여 인접한 관측값 사이의 연결 강도(Connection Strength)를 할당한다. 이러한 연결 강도는 관측값 사이의 연관 정도(Degree of Association)를 정량화하는 퍼지 소속값(Fuzzy Membership Value)을 나타낸다. 이후 개별 이웃 표현(Neighborhood Representation)은 통합된 퍼지 단체 집합(Fuzzy Simplicial Set)으로 결합되며, 원래 데이터셋 내부의 연결 구조(Connectivity Structure)에 대한 가중 그래프 표현(Weighted Graph Representation)을 제공한다.

두 번째 계산 단계에서는 저차원 임베딩 공간(Low-Dimensional Embedding Space) 내에 대응하는 표현을 구성한다. UMAP은 관측값 사이의 관계가 원래 특징 공간에서 구축된 연결 구조를 근사하도록 관측값의 위치를 배치하고자 한다. 매개변수화된 유사도 함수(Parameterized Similarity Function)는 임베딩된 관측값 사이의 연결 강도를 결정하며, 알고리즘이 밀접한 관계와 상대적으로 약한 연관 관계(Weak Association)를 모두 표현할 수 있도록 한다.

UMAP의 최적화 목적(Optimization Objective)은 고차원 연결성 표현(High-Dimensional Connectivity Representation)과 저차원 연결성 표현(Low-Dimensional Connectivity Representation) 사이의 퍼지 집합 교차 엔트로피(Fuzzy Set Cross-Entropy)를 최소화하는 것이다. 인력 상호작용(Attractive Interaction)은 강하게 연결된 관측값들이 서로 가까운 위치를 유지하도록 유도하는 반면, 척력 상호작용(Repulsive Interaction)은 관련성이 낮은 관측값들이 동일한 위치를 차지하지 않도록 한다. 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 음성 표본 추출(Negative Sampling)은 계산적으로 효율적인 최적화 메커니즘(Optimization Mechanism)을 제공한다.

n_neighbors 매개변수(Parameter)는 UMAP에서 가장 영향력이 큰 하이퍼파라미터(Hyperparameter) 중 하나이다. 작은 값은 지역적 이웃 관계(Local Neighborhood Relationship)와 세밀한 구조적 특성(Fine-Grained Structural Characteristic)을 강조하는 반면, 큰 값은 더욱 광범위한 연결 패턴(Connectivity Pattern)을 반영한다. 적절한 이웃 크기(Neighborhood Size)를 선택하기 위해서는 데이터셋의 크기, 밀도(Density), 잡음(Noise), 분석 목적(Analytical Objective)을 고려하여 지역적 세부 정보(Local Detail)와 광범위한 구조적 구성(Structural Organization) 사이의 균형을 확보해야 한다.

min_dist 매개변수는 저차원 유사도 함수(Low-Dimensional Similarity Function)의 형태에 영향을 미침으로써 결과적으로 생성되는 임베딩 내에서 관측값들이 얼마나 밀집하여 배치될 수 있는지를 제어한다. 일반적으로 작은 값은 더욱 밀집된 집단(Compact Group)을 생성하는 반면, 큰 값은 더욱 분산된 표현(Dispersed Representation)을 형성하도록 유도한다. 이러한 매개변수는 시각적 형태(Visual Appearance)에 영향을 미치지만, 임베딩된 관측값 사이에 엄격한 최소 기하학적 거리(Minimum Geometric Distance)를 강제하는 것으로 해석해서는 안 된다.

UMAP의 추가적인 하이퍼파라미터에는 n_components, metric, spread, learning_rate, n_epochs 등이 포함된다. n_components 매개변수는 결과적으로 생성되는 표현의 차원성(Dimensionality)을 결정하며, metric 매개변수는 원래 특징 공간에서 거리를 계산하는 방법을 지정한다. 유클리드 거리(Euclidean Distance), 코사인 거리(Cosine Distance), 기타 지원되는 거리 척도는 수치형 측정값(Numerical Measurement), 텍스트 임베딩(Textual Embedding), 학습된 신경망 표현(Learned Neural Representation)을 처리하기 위한 유연성(Flexibility)을 제공한다.

t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)과 비교할 때, UMAP은 빈번하게 우수한 계산 확장성(Computational Scalability)과 후속 기계학습 응용(Downstream Machine Learning Application)을 위한 높은 유연성을 제공한다. 적절한 조건에서 UMAP은 더욱 광범위한 구조적 관계를 효과적으로 보존할 수 있지만, 두 방법 모두 전역적 기하 구조(Global Geometry)의 충실한 보존을 보장하지는 않는다. 각 방법의 상대적인 효과(Relative Effectiveness)는 데이터 특성(Data Characteristic)과 하이퍼파라미터 설정(Hyperparameter Configuration)에 따라 달라진다.

파이썬(Python)에서 UMAP을 실제로 구현할 때는 일반적으로 umap-learn 라이브러리(Library)를 활용한다. 일반적인 작업 흐름(Workflow)은 데이터 정제(Data Cleaning), 결측값 처리(Missing-Value Handling), 특징 스케일링(Feature Scaling), 거리 척도 선택(Distance Metric Selection), 하이퍼파라미터 설정을 포함한다. fit 메서드는 학습된 임베딩 모델(Embedding Model)을 구성하며, fit_transform 메서드는 축소된 차원의 좌표(Coordinate)를 생성한다. 이후 transform 메서드를 사용하여 이전에 관측하지 못한 데이터를 학습된 표현 공간에 임베딩할 수 있다.

새로운 관측값을 변환할 수 있는 능력은 UMAP을 기존의 t-SNE 구현과 구별하며, 재사용 가능한 기계학습 파이프라인(Reusable Machine Learning Pipeline)에서 잠재적으로 유용하게 활용할 수 있도록 한다. 그러나 표본 외 변환(Out-of-Sample Transformation)은 새로운 관측값이 학습 데이터 분포(Training Distribution)와 의미 있는 관계를 가진다고 가정한다. 상당한 분포 변화(Distribution Shift)는 신뢰성이 낮은 임베딩을 생성할 수 있으므로 모니터링(Monitoring), 검증(Validation), 주기적인 모델 재학습(Periodic Model Retraining)이 필요할 수 있다.

UMAP은 가용한 목표 정보(Target Information)를 이웃 표현에 통합함으로써 지도학습 기반 차원 축소(Supervised Dimensionality Reduction)와 준지도학습 기반 차원 축소(Semi-Supervised Dimensionality Reduction)도 지원한다. 표준 정식화(Standard Formulation)는 클래스 레이블(Class Label) 없이 동작하지만, 지도학습 기반 확장 기법(Supervised Extension)은 알려진 범주 사이의 관계를 반영하는 임베딩의 형성을 유도할 수 있다. 이러한 유연성을 통해 엔지니어는 UMAP을 탐색적 분석, 분류 지향적 표현 학습(Classification-Oriented Representation Learning), 부분적으로 레이블이 지정된 데이터셋(Partially Labeled Dataset)에 적용할 수 있다.

UMAP을 평가하기 위해서는 시각적으로 분리된 집단을 관찰하는 것 이상의 과정이 필요하다. 신뢰도(Trustworthiness), 이웃 관계 보존(Neighborhood Preservation), 연속성(Continuity), 군집화 성능(Clustering Performance), 후속 예측 정확도(Downstream Predictive Accuracy)는 상호 보완적인 평가 기준(Evaluation Criterion)을 제공한다. 서로 다른 난수 시드(Random Seed)와 하이퍼파라미터 설정을 사용한 반복 실험(Repeated Experiment)은 임베딩 안정성(Embedding Stability)을 평가하는 데 도움을 준다. 시각적으로 나타나는 군집 크기(Cluster Size), 밀도, 거리 등을 원래 데이터의 충실한 특성으로 자동적으로 해석해서는 안 된다.

UMAP은 유전체 분석(Genomic Analysis), 문서 임베딩 시각화(Document Embedding Visualization), 산업용 센서 모니터링(Industrial Sensor Monitoring), 이상 탐지(Anomaly Detection), 컴퓨터 비전(Computer Vision), 로봇 인지(Robotic Perception) 등에서 실질적인 응용 가치를 가진다. 실제 운영 인공지능 파이프라인(Production AI Pipeline)에서는 정보 누출(Information Leakage)을 방지하기 위해 데이터 전처리(Data Preprocessing)와 임베딩 매개변수(Embedding Parameter)를 학습 데이터(Training Data)로부터 학습해야 한다. 궁극적으로 효과적인 UMAP 엔지니어링(UMAP Engineering)은 구조적 보존(Structural Preservation), 계산 효율성(Computational Efficiency), 재현성(Reproducibility), 해석 가능성(Interpretability), 후속 운영 성능(Downstream Operational Performance) 사이의 균형을 확보하는 것을 요구한다.

## 02.05 Autoencoder

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

오토인코더(Autoencoder)는 원래의 관측값을 재구성함으로써 입력 데이터(Input Data)의 압축된 표현(Compact Representation)을 학습하도록 설계된 신경망 아키텍처(Neural Network Architecture)이다. 사전에 정의된 수학적 변환(Mathematical Transformation)에 의존하는 기존의 차원 축소(Dimensionality Reduction) 방법과 달리, 오토인코더는 최적화(Optimization)를 통해 데이터 의존적 표현(Data-Dependent Representation)을 학습한다. 비선형 관계(Nonlinear Relationship)를 포착할 수 있는 능력은 복잡한 고차원 데이터셋(High-Dimensional Dataset)을 처리하는 데 특히 유용하다.

오토인코더의 기본 아키텍처(Fundamental Architecture)는 인코더(Encoder), 잠재 표현(Latent Representation), 디코더(Decoder)라는 세 가지 상호 연결된 구성요소(Component)로 이루어진다. 인코더는 고차원 입력 관측값(High-Dimensional Input Observation)을 저차원 표현(Low-Dimensional Representation)으로 변환하며, 디코더는 이러한 압축된 정보(Compressed Information)로부터 원래의 관측값을 재구성하고자 한다. 전체 아키텍처는 원래 입력과 재구성된 출력(Reconstructed Output) 사이의 차이를 최소화하도록 학습된다.

인코더는 일반적으로 입력을 점진적으로 더욱 추상적인 특징 표현(Abstract Feature Representation)으로 변환하는 여러 신경망 계층(Neural Network Layer)으로 구성된다. 데이터셋의 특성에 따라 이러한 계층은 완전 연결 신경망(Fully Connected Network), 합성곱 연산(Convolutional Operation), 순환 신경망 아키텍처(Recurrent Architecture), 어텐션 메커니즘(Attention Mechanism) 등을 활용할 수 있다. 비선형 활성화 함수(Nonlinear Activation Function)는 인코더가 선형 투영(Linear Projection)을 통해 충분히 표현할 수 없는 복잡한 관계를 포착할 수 있도록 한다.

잠재 공간(Latent Space)은 인코더와 디코더 사이에 위치하는 중간 특징 공간(Intermediate Feature Space)을 나타낸다. 불완전 오토인코더(Undercomplete Autoencoder)에서는 잠재 공간의 차원(Dimensionality)이 원래 입력의 차원보다 작으며, 이를 통해 신경망이 핵심 특성을 유지하도록 유도하는 정보 병목(Information Bottleneck)이 형성된다. 그러나 결과적으로 생성되는 표현의 유용성은 아키텍처 제약조건(Architectural Constraint), 학습 목적(Training Objective), 데이터 품질(Data Quality), 모델의 일반화 능력(Generalization Capability)에 따라 달라진다.

디코더는 잠재 표현을 재구성된 관측값(Reconstructed Observation)으로 변환하는 상호 보완적인 연산(Complementary Operation)을 수행한다. 디코더의 아키텍처는 인코더와 근사적으로 대칭되는 구조를 가질 수 있으며, 압축된 정보를 원래 입력의 차원까지 점진적으로 확장한다. 성공적인 재구성(Reconstruction)은 잠재 표현이 디코더에 필요한 정보를 보존하고 있음을 나타내지만, 재구성 정확도(Reconstruction Accuracy)만으로 의미 있는 의미론적 구조(Semantic Organization)가 형성되었음을 보장하지는 않는다.

전통적인 오토인코더의 주요 학습 목적은 재구성 손실(Reconstruction Loss)을 최소화하는 것이다. 연속적인 수치형 관측값(Continuous Numerical Observation)에는 평균 제곱 오차(Mean Squared Error, MSE)가 일반적으로 사용되며, 이진 입력(Binary Input) 또는 적절하게 정규화된 데이터(Normalized Data)에는 이진 교차 엔트로피(Binary Cross-Entropy, BCE)가 적합할 수 있다. 재구성 손실 함수의 선택은 표현 학습(Representation Learning) 과정에서 원래 관측값의 어떠한 특성에 더 높은 중요도가 부여되는지에 영향을 미친다.

오토인코더는 일반적으로 역전파(Backpropagation)와 아담(Adam) 또는 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 같은 경사 기반 최적화 알고리즘(Gradient-Based Optimization Algorithm)을 사용하여 학습된다. 각 학습 반복(Training Iteration)에서 입력 관측값은 인코더와 디코더를 통과하여 재구성된 출력을 생성한다. 재구성 오차(Reconstruction Error)는 학습 가능한 매개변수(Trainable Parameter)를 갱신하기 위해 신경망을 통해 역방향으로 전파되며, 이를 통해 입력 데이터를 표현하고 재구성하는 아키텍처의 능력이 점진적으로 향상된다.

오토인코더와 주성분 분석(Principal Component Analysis, PCA) 사이의 관계는 차원 축소에 대한 중요한 이론적 통찰(Theoretical Insight)을 제공한다. 적절한 가정하에서 제곱 재구성 오차(Squared Reconstruction Error)를 사용하여 학습된 선형 불완전 오토인코더(Linear Undercomplete Autoencoder)는 주성분 분석과 동일한 주성분 부분 공간(Principal Subspace)을 학습할 수 있다. 비선형 오토인코더(Nonlinear Autoencoder)는 활성화 함수(Activation Function)와 더욱 깊은 신경망 아키텍처(Deep Neural Network Architecture)를 활용하여 더욱 복잡한 데이터 구조(Data Structure)를 근사함으로써 이러한 능력을 확장한다.

지나치게 높은 표현 능력을 가진 오토인코더는 유용한 내재 표현(Underlying Representation)을 발견하지 못한 채 항등 매핑(Identity Mapping)을 학습하거나 학습 관측값(Training Observation)을 암기할 수 있다. 따라서 표현 품질(Representation Quality)을 제어하기 위해서는 아키텍처 제약조건과 정규화 기법(Regularization Technique)이 필수적이다. 가중치 감쇠(Weight Decay), 희소성 페널티(Sparsity Penalty), 입력 손상(Input Corruption), 조기 종료(Early Stopping), 신중하게 선택된 잠재 차원(Latent Dimensionality)은 더욱 높은 일반화 능력과 정보성을 가진 특징(Informative Feature)의 학습을 촉진할 수 있다.

잡음 제거 오토인코더(Denoising Autoencoder)는 입력 관측값에 제어된 손상(Controlled Corruption)을 도입하는 동시에 신경망이 손상되지 않은 원래의 관측값을 재구성하도록 요구한다. 이러한 학습 전략(Training Strategy)은 개별 입력값을 직접적으로 복제하기보다는 안정적인 특성(Stable Characteristic)을 추출하도록 유도한다. 잡음 제거 오토인코더는 관측값에 측정 잡음(Measurement Noise), 누락된 정보(Missing Information), 기타 형태의 불필요한 변동성(Unwanted Variability)이 포함되어 있는 경우에 특히 유용하다.

희소 오토인코더(Sparse Autoencoder)는 개별 관측값에 대해 제한된 비율의 잠재 뉴런(Latent Neuron)만 활성화되도록 유도한다. 희소성 제약조건(Sparsity Constraint)은 활성화 페널티(Activation Penalty) 또는 기타 정규화 메커니즘(Regularization Mechanism)을 통해 도입할 수 있으며, 이를 통해 잠재 공간의 차원이 입력 차원을 초과하는 경우에도 신경망이 특화된 특징 표현(Specialized Feature Representation)을 발견할 수 있도록 한다. 수축 오토인코더(Contractive Autoencoder) 역시 작은 입력 변화(Input Variation)에 대한 민감도(Sensitivity)에 페널티를 부과함으로써 강건성(Robustness)을 향상시키도록 유도한다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 잠재 표현 학습(Probabilistic Latent Representation Learning)을 통해 기존의 오토인코더를 확장한다. 각각의 관측값을 하나의 결정론적 벡터(Deterministic Vector)로 인코딩하는 대신, 인코더는 잠재 확률 분포(Latent Probability Distribution)의 매개변수를 추정한다. 학습 목적은 재구성 품질(Reconstruction Quality)과 분포 정규화(Distributional Regularization)를 결합하며, 표본 추출(Sampling), 보간(Interpolation), 생성 모델링(Generative Modeling)을 지원하는 구조화된 잠재 공간(Structured Latent Space)의 형성을 촉진한다.

파이썬(Python)에서 오토인코더를 실제로 구현할 때는 일반적으로 파이토치(PyTorch) 또는 텐서플로(TensorFlow)와 같은 딥러닝 프레임워크(Deep Learning Framework)를 활용한다. 일반적인 구현 과정은 인코더 및 디코더 모듈(Module)을 정의하고, 적절한 잠재 차원을 선택하며, 재구성 손실 함수(Reconstruction Loss Function)를 설정하고, 최적화 절차(Optimization Procedure)를 구축하는 과정으로 구성된다. 학습 데이터셋(Training Dataset)과 검증 데이터셋(Validation Dataset)은 재구성 성능(Reconstruction Performance), 수렴 특성(Convergence Behavior), 잠재적인 과적합(Overfitting)을 모니터링하는 데 사용된다.

오토인코더를 평가하기 위해서는 재구성 성능과 잠재 표현의 유용성(Usefulness)을 모두 검토해야 한다. 재구성 오차, 이웃 관계 보존(Neighborhood Preservation), 군집화 성능(Clustering Performance), 후속 예측 정확도(Downstream Predictive Accuracy)는 상호 보완적인 평가 기준(Evaluation Criterion)을 제공한다. 주성분 분석, t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE), 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)을 활용한 시각화(Visualization)는 추가적인 구조적 특성(Structural Characteristic)을 발견할 수 있도록 하지만, 시각적 분리(Visual Separation)만으로 표현 품질을 입증할 수는 없다.

오토인코더는 이미지 압축(Image Compression), 산업용 이상 탐지(Industrial Anomaly Detection), 센서 데이터 처리(Sensor Data Processing), 생의학적 분석(Biomedical Analysis), 추천 시스템(Recommendation System), 로봇 인지(Robotic Perception) 등에서 실질적인 응용 가치를 가진다. 이상 탐지(Anomaly Detection)의 경우, 주로 정상 관측값(Normal Observation)을 사용하여 학습된 모델은 익숙하지 않은 패턴(Unfamiliar Pattern)에 대해 더 큰 재구성 오차를 생성할 수 있다. 그러나 비정상 관측값(Anomalous Observation)도 경우에 따라 정확하게 재구성될 수 있으므로 탐지 임계값(Detection Threshold)을 신중하게 검증해야 한다.

종단 간 인공지능 파이프라인(End-to-End AI Pipeline)에서 학습된 인코더(Trained Encoder)는 입력되는 관측값을 압축된 잠재 표현으로 변환하는 재사용 가능한 특징 추출 구성요소(Reusable Feature Extraction Component)로 기능할 수 있다. 정보 누출(Information Leakage)을 방지하기 위해 전처리 매개변수(Preprocessing Parameter)와 신경망 가중치(Network Weight)는 반드시 학습 데이터(Training Data)만을 사용하여 학습해야 한다. 효과적인 모델 배포(Model Deployment)를 위해서는 재구성 품질, 잠재 차원, 계산 효율성(Computational Efficiency), 강건성, 후속 운영 성능(Downstream Operational Performance) 사이의 균형을 확보해야 한다.

## 02.06 Visualization

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

시각화(Visualization)는 복잡한 고차원 데이터셋(High-Dimensional Dataset)을 인간의 시각적 인지(Human Visual Perception)를 통해 해석할 수 있는 표현으로 변환함으로써 차원 축소(Dimensionality Reduction)에서 필수적인 역할을 수행한다. 기계학습 알고리즘(Machine Learning Algorithm)은 수백 개 또는 수천 개의 특징을 동시에 처리할 수 있지만, 인간은 이러한 다차원 관계(Multidimensional Relationship)를 직접적으로 이해하기 어렵다. 저차원 시각화(Low-Dimensional Visualization)는 내재된 데이터 구조(Underlying Data Structure)를 탐색하기 위한 실용적인 인터페이스(Interface)를 제공한다.

차원 축소 시각화(Dimensionality Reduction Visualization)의 주요 목적은 관측값(Observation) 사이의 중요한 관계를 2차원 또는 3차원 공간에서 표현하는 것이다. 이러한 표현은 원래 특징 공간(Feature Space) 내부에 숨겨져 있을 수 있는 유사성(Similarity), 차이점(Difference), 군집(Cluster), 이상값(Anomaly), 연속적 전이(Continuous Transition)를 발견할 수 있도록 한다. 그러나 모든 차원 축소 방법은 일정 수준의 정보 손실(Information Loss)과 기하학적 왜곡(Geometric Distortion)을 수반한다.

주성분 분석(Principal Component Analysis, PCA)은 고차원 수치형 데이터셋(High-Dimensional Numerical Dataset)을 시각화하기 위한 기본적인 접근법을 제공한다. 관측값을 처음 두 개 또는 세 개의 주성분(Principal Component)에 투영함으로써 주성분 분석은 선형 부분 공간(Linear Subspace) 내에서 가능한 한 많은 전체 분산(Overall Variance)을 보존하는 표현을 생성한다. 설명 분산 비율(Explained Variance Ratio)은 원래의 통계적 변동(Statistical Variation)이 시각화 과정에서 얼마나 보존되었는지에 대한 추가적인 정보를 제공한다.

선형 판별 분석(Linear Discriminant Analysis, LDA)은 클래스 레이블(Class Label)을 사용할 수 있는 경우 대안적인 시각화 접근법을 제공한다. 전체 분산을 강조하는 주성분 분석과 달리, 선형 판별 분석은 클래스 내부의 변동성(Internal Variability)에 비해 알려진 클래스 사이의 분리도를 최대화하는 투영 방향(Projection Direction)을 식별한다. 판별 성분(Discriminant Component)을 시각화하면 클래스 중첩(Class Overlap)과 판별 특성(Discriminatory Characteristic)을 확인할 수 있지만, 결과적으로 생성되는 표현은 지도학습 정보(Supervised Information)에 명시적으로 의존한다.

t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)과 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)과 같은 비선형 차원 축소(Nonlinear Dimensionality Reduction) 방법은 추가적인 시각화 능력을 제공한다. 이러한 방법은 선형 투영(Linear Projection)을 통해 충분히 표현할 수 없는 이웃 관계(Neighborhood Relationship)를 보존하고자 한다. 이러한 임베딩(Embedding)은 복잡한 지역적 구조(Local Structure)를 발견할 수 있도록 하지만, 시각적 형태(Visual Appearance)는 알고리즘의 가정(Algorithmic Assumption)과 하이퍼파라미터(Hyperparameter)에 크게 의존한다.

오토인코더 기반 시각화(Autoencoder-Based Visualization)는 신경망 아키텍처(Neural Network Architecture)를 통해 학습된 잠재 표현(Latent Representation)을 활용한다. 오토인코더(Autoencoder)가 2차원 또는 3차원의 잠재 공간(Latent Space)을 포함하는 경우, 인코딩된 관측값(Encoded Observation)을 직접적으로 시각화할 수 있다. 더 높은 차원의 잠재 표현(Higher-Dimensional Latent Representation)은 학습된 신경망 특징(Learned Neural Feature)의 구조적 특성(Structural Characteristic)을 조사하기 위해 주성분 분석, t-SNE 또는 UMAP을 활용한 추가적인 차원 축소가 필요할 수 있다.

산점도(Scatter Plot)는 차원 축소에서 가장 널리 사용되는 시각화 기법(Visualization Technique) 중 하나이다. 각각의 관측값은 축소된 차원의 특징(Reduced-Dimensional Feature)에 대응하는 좌표(Coordinate)를 가진 개별적인 점으로 표시된다. 색상(Color), 마커 형태(Marker Shape), 투명도(Transparency), 점의 크기(Point Size)는 클래스 레이블, 군집 할당(Cluster Assignment), 이상 점수(Anomaly Score), 추가적인 메타데이터(Metadata)를 표현할 수 있으며, 이를 통해 하나의 표현 내에서 여러 특성을 동시에 검토할 수 있다.

비지도학습(Unsupervised Learning) 결과를 시각화할 때는 K-평균(K-Means), 밀도 기반 공간 군집화(Density-Based Spatial Clustering of Applications with Noise, DBSCAN), 계층적 군집화(Hierarchical Clustering)와 같은 알고리즘에 의해 생성된 군집 소속 정보(Cluster Membership)에 따라 색상을 할당할 수 있다. 알려진 클래스 레이블은 차원 축소 과정에서 사용하지 않고 독립적인 평가(Independent Evaluation)를 위해 표시할 수도 있다. 시각적으로 분리된 범주가 반드시 성공적인 비지도학습 기반 발견(Unsupervised Discovery)을 입증하는 것은 아니므로 이러한 구분을 유지하는 것이 중요하다.

3차원 시각화(Three-Dimensional Visualization)는 2차원 투영(Two-Dimensional Projection)이 중요한 관계를 숨기는 경우 추가적인 구조적 정보(Structural Information)를 제공할 수 있다. 대화형 회전(Interactive Rotation)과 확대 및 축소(Zooming)는 분석가가 다양한 관점에서 관측값을 검토할 수 있도록 한다. 그러나 3차원 표현(Three-Dimensional Representation)은 가림 현상(Occlusion), 원근 왜곡(Perspective Distortion), 해석상의 어려움(Interpretation Difficulty)을 초래할 수 있으므로 많은 분석 및 보고 작업에서는 2차원 시각화(Two-Dimensional Visualization)가 더욱 적합하다.

파이썬(Python)에서 시각화를 실제로 구현할 때는 일반적으로 사이킷런(Scikit-learn), umap-learn과 같은 차원 축소 라이브러리(Dimensionality Reduction Library)와 함께 맷플롯립(Matplotlib), 시본(Seaborn), 플로틀리(Plotly)를 활용한다. 일반적인 구현 과정은 특징 행렬(Feature Matrix)을 준비하고, 적절한 전처리(Preprocessing)를 적용하며, 축소된 차원의 좌표를 생성하고, 의미 있는 시각적 속성(Visual Attribute)을 할당하는 과정으로 구성된다. 대화형 라이브러리(Interactive Library)는 추가적으로 마우스 오버(Hovering), 필터링(Filtering), 개별 관측값 검사(Individual Observation Inspection)를 지원한다.

데이터 전처리(Data Preprocessing)는 차원 축소 시각화의 신뢰성(Reliability)에 상당한 영향을 미친다. 수치적 척도(Numerical Scale)가 크게 다른 특징은 거리 계산(Distance Calculation)이나 분산 기반 투영(Variance-Based Projection)을 지배할 수 있다. 따라서 표준화(Standardization), 정규화(Normalization), 결측값 처리(Missing-Value Handling), 적절한 거리 척도 선택(Distance Metric Selection)을 신중하게 고려해야 한다. 전처리 과정에서의 의사결정은 원래 특징의 통계적 특성(Statistical Property)과 의미론적 의미(Semantic Meaning)를 반영해야 한다.

대규모 데이터셋(Large-Scale Dataset)의 시각화는 계산적 문제(Computational Challenge)와 지각적 문제(Perceptual Challenge)를 수반한다. 과도하게 많은 점이 중첩되면 의미 있는 패턴(Meaningful Pattern)이 가려질 수 있으며, 직접적인 렌더링(Direct Rendering)은 상당한 계산 자원(Computational Resource)을 소비할 수 있다. 투명도 조정(Transparency Adjustment), 대표 표본 추출(Representative Sampling), 밀도 추정(Density Estimation), 육각형 구간화(Hexagonal Binning)는 가독성(Readability)을 향상시킬 수 있다. 희귀 관측값(Rare Observation)과 소수 집단(Minority Group)이 분석적으로 중요한 경우에는 표본 추출 절차(Sampling Procedure)가 이러한 특성을 보존하도록 해야 한다.

시각적 해석(Visual Interpretation)을 보완하기 위해서는 정량적 평가(Quantitative Evaluation)가 필요하다. 신뢰도(Trustworthiness)는 축소된 공간에서 인접한 관측값이 원래 공간에서도 의미 있는 이웃에 해당하는지를 측정하며, 연속성(Continuity)은 원래의 이웃 관계가 얼마나 보존되는지를 평가한다. 설명 분산(Explained Variance), 재구성 오차(Reconstruction Error), 이웃 중첩(Neighborhood Overlap)은 서로 다른 차원 축소 기법에 적합한 추가적인 측정 지표(Measurement Metric)를 제공한다.

비선형 차원 축소 알고리즘(Nonlinear Dimensionality Reduction Algorithm)에 의해 생성된 시각화는 신중하게 해석해야 한다. 시각적으로 나타나는 군집 경계(Cluster Boundary), 상대적인 군집 크기(Relative Cluster Size), 점 밀도(Point Density), 분리된 집단 사이의 거리(Distance Between Separated Groups)는 원래 데이터셋의 실제 특성보다는 최적화 절차(Optimization Procedure)에 의해 부분적으로 형성된 결과일 수 있다. 여러 알고리즘, 난수 시드(Random Seed), 하이퍼파라미터 설정(Hyperparameter Configuration)을 비교하면 지속적으로 나타나는 구조적 패턴(Persistent Structural Pattern)과 시각화 인공물(Visualization Artifact)을 구별하는 데 도움이 된다.

차원 축소 시각화는 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing, NLP), 유전체 분석(Genomic Analysis), 산업 품질 검사(Industrial Quality Inspection), 로봇 인지(Robotic Perception) 등에서 실질적인 응용 가치를 가진다. 엔지니어는 신경망 임베딩(Neural Network Embedding)을 분석하여 특징 분리 가능성(Feature Separability)을 조사하고, 잘못된 레이블이 지정된 관측값(Mislabeled Observation)을 식별하며, 비정상적인 운영 조건(Unusual Operating Condition)을 탐지하고, 서로 다른 모델 아키텍처(Model Architecture) 또는 학습 설정(Training Configuration) 사이의 표현 품질(Representation Quality)을 비교할 수 있다.

종단 간 인공지능 파이프라인(End-to-End AI Pipeline)에서 시각화는 데이터 준비(Data Preparation), 모델 학습(Model Training), 평가(Evaluation), 운영 모니터링(Operational Monitoring)의 전 과정에 걸쳐 중요한 진단 메커니즘(Diagnostic Mechanism)을 제공한다. 일관된 투영 방법(Consistent Projection Method)을 사용하는 경우, 학습 임베딩(Training Embedding)과 실제 운영 임베딩(Production Embedding)을 비교함으로써 분포 변화(Distribution Shift)와 새롭게 나타나는 데이터 패턴(Emerging Data Pattern)을 식별할 수 있다. 효과적인 시각화 엔지니어링(Visualization Engineering)은 구조적 보존(Structural Preservation), 해석 가능성(Interpretability), 재현성(Reproducibility), 정량적 검증(Quantitative Validation) 사이의 균형을 확보하는 것을 요구한다.

## 02.07 DR in AI Pipelines

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

차원 축소(Dimensionality Reduction)는 고차원 관측값(High-Dimensional Observation)을 압축되고 계산적으로 관리 가능한 표현(Computationally Manageable Representation)으로 변환함으로써 종단 간 인공지능 파이프라인(End-to-End AI Pipeline)에서 중요한 역할을 수행한다. 현대 인공지능 시스템(AI System)은 이미지(Image), 센서 측정값(Sensor Measurement), 텍스트 임베딩(Textual Embedding), 다차원 수치형 특징(Multidimensional Numerical Feature)을 빈번하게 처리한다. 불필요한 차원을 축소하면 계산 효율성(Computational Efficiency)을 향상시키고, 통계적 중복성(Statistical Redundancy)을 완화하며, 더욱 효과적인 학습을 지원할 수 있다.

인공지능 파이프라인 내에서 차원 축소는 데이터 전처리(Data Preprocessing), 특징 공학(Feature Engineering), 표현 학습(Representation Learning), 모델 학습(Model Training), 운영 모니터링(Operational Monitoring)을 포함한 여러 단계에 배치될 수 있다. 적절한 배치 위치는 입력 데이터(Input Data)의 특성과 후속 응용(Downstream Application)의 목적에 따라 달라진다. 따라서 차원 축소는 독립적인 수학적 연산(Mathematical Operation)이 아니라 통합된 아키텍처 구성요소(Integrated Architectural Component)로 고려해야 한다.

차원 축소 파이프라인(Dimensionality Reduction Pipeline)의 초기 단계는 원래 데이터셋(Dataset)의 통계적 특성(Statistical Characteristic)을 조사하는 과정으로 구성된다. 적절한 차원 축소 방법을 선택하기 전에 특징 분포(Feature Distribution), 결측값(Missing Value), 상관관계(Correlation), 수치적 척도(Numerical Scale), 측정 잡음(Measurement Noise)을 조사해야 한다. 효과적인 전처리는 후속 변환(Subsequent Transformation)을 위한 신뢰성 있는 기반을 구축하고, 무관한 특성(Irrelevant Characteristic)이 학습된 표현(Learned Representation)을 지배하는 것을 방지한다.

주성분 분석(Principal Component Analysis, PCA)은 수치형 특징(Numerical Feature)이 상당한 선형 상관관계(Linear Correlation)를 나타내는 경우 계산적으로 효율적인 접근법을 제공한다. 주성분 분석은 중복 정보(Redundant Information)를 감소시키고, 특정 형태의 측정 잡음을 억제하며, 후속 알고리즘(Downstream Algorithm)을 위한 압축된 특징 벡터(Compact Feature Vector)를 생성할 수 있다. 유지할 주성분의 수는 단순히 차원성(Dimensionality)만을 고려하기보다는 설명 분산 분석(Explained Variance Analysis)과 후속 성능 검증(Downstream Performance Validation)을 통해 결정해야 한다.

선형 판별 분석(Linear Discriminant Analysis, LDA)은 신뢰성 있는 클래스 레이블(Class Label)을 사용할 수 있고 클래스 판별(Class Discrimination)이 주요 목적인 경우 지도학습 기반 인공지능 파이프라인(Supervised AI Pipeline)에 통합될 수 있다. 비지도학습 기반 차원 축소(Unsupervised Dimensionality Reduction)와 달리, 선형 판별 분석은 투영 방향(Projection Direction)을 구성할 때 범주 정보(Category Information)를 명시적으로 통합한다. 이러한 기법을 적용할 때는 레이블 관련 정보 누출(Label-Related Information Leakage)을 방지하기 위해 학습 데이터셋(Training Dataset)과 평가 데이터셋(Evaluation Dataset)을 신중하게 분리해야 한다.

t-분포 확률적 이웃 임베딩(t-distributed Stochastic Neighbor Embedding, t-SNE)과 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)과 같은 비선형 차원 축소(Nonlinear Dimensionality Reduction) 방법은 복잡한 특징 관계(Feature Relationship)를 조사하는 데 유용한 기능을 제공한다. 전통적인 t-SNE는 주로 탐색적 시각화(Exploratory Visualization)와 진단 분석(Diagnostic Analysis)에 적합한 반면, UMAP은 이전에 관측하지 못한 데이터도 추가적으로 변환할 수 있다. 이러한 기법의 통합 과정에서는 계산 확장성(Computational Scalability), 변환 능력(Transformation Capability), 구조적 보존(Structural Preservation)의 차이를 반영해야 한다.

오토인코더(Autoencoder)는 딥러닝 파이프라인(Deep Learning Pipeline) 내에서 차원 축소를 수행하기 위한 유연한 접근법을 제공한다. 인코더(Encoder)는 고차원 관측값을 압축된 잠재 표현(Compact Latent Representation)으로 변환할 수 있으며, 이러한 표현은 이후 분류(Classification), 회귀(Regression), 군집화(Clustering), 이상 탐지(Anomaly Detection) 모델의 입력으로 활용된다. 고정된 수학적 투영(Fixed Mathematical Projection)과 달리, 오토인코더는 특정 데이터셋의 통계적 특성에 적응하는 비선형 변환(Nonlinear Transformation)을 학습할 수 있다.

차원 축소는 무관한 특징(Irrelevant Feature)을 감소시키고 차원의 저주(Curse of Dimensionality)로 인해 발생하는 특정 영향을 완화함으로써 비지도학습 알고리즘(Unsupervised Learning Algorithm)의 효과를 향상시킬 수 있다. K-평균(K-Means), 밀도 기반 공간 군집화(Density-Based Spatial Clustering of Applications with Noise, DBSCAN), 가우시안 혼합 모델(Gaussian Mixture Model, GMM)과 같은 군집화 알고리즘(Clustering Algorithm)은 압축된 특징 표현(Compact Feature Representation)을 통해 성능상의 이점을 얻을 수 있다. 그러나 과도한 차원 축소는 의미 있는 구조적 정보(Structural Information)를 제거하여 군집화 품질(Clustering Quality)에 부정적인 영향을 미칠 수 있다.

이상 탐지 파이프라인(Anomaly Detection Pipeline)에서 차원 축소는 특징 압축(Feature Compression)과 비정상 관측값(Unusual Observation)의 식별을 모두 지원할 수 있다. 주성분 분석 기반 재구성 오차(PCA-Based Reconstruction Error), 오토인코더 재구성 손실(Autoencoder Reconstruction Loss), 잠재 공간 거리 측정(Latent-Space Distance Measurement)은 비정상 패턴(Abnormal Pattern)을 탐지하기 위한 대안적인 메커니즘(Mechanism)을 제공한다. 탐지 임계값(Detection Threshold)은 대표성을 갖는 검증 데이터(Representative Validation Data)를 사용하여 보정해야 하며, 실제적인 운영 조건(Realistic Operational Condition)을 기준으로 평가해야 한다.

정보 누출(Information Leakage)을 방지하는 것은 차원 축소를 기계학습 파이프라인(Machine Learning Pipeline)에 통합할 때 요구되는 기본적인 조건이다. 스케일링 매개변수(Scaling Parameter), 투영 행렬(Projection Matrix), 이웃 구조(Neighborhood Structure), 신경망 가중치(Neural Network Weight)는 반드시 학습 데이터(Training Data)만을 사용하여 추정해야 한다. 이후 검증 데이터(Validation Data), 테스트 데이터(Test Data), 실제 운영 데이터(Production Data)의 관측값은 미래 정보(Future Information)를 통합하지 않고 이에 대응하는 학습된 매개변수(Learned Parameter)를 사용하여 변환해야 한다.

파이썬(Python)에서 실제로 구현할 때는 일반적으로 사이킷런(Scikit-learn)의 파이프라인 객체(Pipeline Object)를 활용하여 데이터 전처리, 차원 축소, 후속 추정기(Downstream Estimator)를 하나의 통합된 계산 작업 흐름(Unified Computational Workflow)으로 구성한다. 파이토치(PyTorch)와 텐서플로(TensorFlow)와 같은 딥러닝 프레임워크(Deep Learning Framework)는 학습 가능한 인코더(Trainable Encoder)를 구현하기 위한 추가적인 유연성(Flexibility)을 제공한다. 통합 파이프라인(Integrated Pipeline)은 교차 검증(Cross-Validation), 하이퍼파라미터 최적화(Hyperparameter Optimization), 재현성(Reproducibility), 일관된 추론(Consistent Inference)을 확보하는 과정을 단순화한다.

적절한 축소 차원(Reduced Dimensionality)을 선택하기 위해서는 정보 보존(Information Preservation)과 계산 요구사항(Computational Requirement) 사이의 균형을 확보해야 한다. 지나치게 큰 차원의 표현은 불필요한 중복성(Unnecessary Redundancy)을 유지할 수 있는 반면, 지나치게 작은 차원의 표현은 중요한 예측 정보(Predictive Information) 또는 구조적 정보를 제거할 수 있다. 체계적인 실험(Systematic Experimentation)은 표현 품질(Representation Quality)과 후속 성능 지표(Downstream Performance Metric)를 모두 활용하여 여러 차원 설정(Dimensional Configuration)을 평가해야 한다.

차원 축소가 엣지 인공지능(Edge AI)과 실시간 처리 환경(Real-Time Processing Environment)에 배포되는 경우 계산 효율성은 특히 중요해진다. 압축된 특징 표현은 메모리 사용량(Memory Consumption), 통신 대역폭(Communication Bandwidth), 저장 공간 요구량(Storage Requirement), 후속 추론 비용(Downstream Inference Cost)을 감소시킬 수 있다. 그러나 전체 시스템 지연시간(System Latency)과 에너지 소비량(Energy Consumption)을 평가할 때는 차원 축소 알고리즘 자체에서 발생하는 계산 오버헤드(Computational Overhead)도 함께 고려해야 한다.

실제 운영 환경으로의 배포(Operational Deployment)를 위해서는 차원 축소 구성요소를 버전 관리되는 모델 산출물(Versioned Model Artifact)로 관리해야 한다. 투영 행렬, 전처리 매개변수(Preprocessing Parameter), 인코더 가중치(Encoder Weight), 특징 정의(Feature Definition), 하이퍼파라미터 설정(Hyperparameter Configuration)은 학습 환경(Training Environment)과 추론 환경(Inference Environment) 사이에서 일관성을 유지해야 한다. 선행 특징 추출(Upstream Feature Extraction) 또는 차원 축소 모델(Dimensionality Reduction Model)의 변경은 후속 모델 재학습(Downstream Retraining)과 포괄적인 호환성 검증(Comprehensive Compatibility Validation)을 요구할 수 있다.

실제 운영 데이터 분포(Production Data Distribution)는 학습 과정에서 사용된 데이터 분포(Training Data Distribution)로부터 점진적으로 벗어날 수 있으므로 지속적인 모니터링(Continuous Monitoring)이 필요하다. 재구성 오차, 잠재 특징 분포(Latent Feature Distribution), 이웃 관계(Neighborhood Relationship), 후속 예측 성능(Downstream Prediction Performance)은 분포 변화(Distribution Shift)를 식별하기 위한 지표(Indicator)를 제공할 수 있다. 모니터링 과정에서는 의미 있는 환경 변화(Environmental Change)와 일시적인 변동(Temporary Fluctuation)을 구별해야 하며, 필요한 경우 제어된 모델 갱신(Controlled Model Update)을 수행하도록 유도해야 한다.

차원 축소는 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing, NLP), 산업 자동화(Industrial Automation), 자율 로봇공학(Autonomous Robotics), 대규모 지능형 시스템(Large-Scale Intelligent System) 전반에서 실질적인 응용 가치를 가진다. 차원 축소의 효과는 단순히 특징의 수를 최소화하는 것이 아니라 응용 요구사항(Application Requirement)에 부합하는 방법을 선택하는 데 달려 있다. 궁극적으로 성공적인 차원 축소 통합(Dimensionality Reduction Integration)을 위해서는 정보 보존, 계산 효율성, 강건성(Robustness), 재현성, 운영 성능(Operational Performance) 사이의 균형을 확보해야 한다.
