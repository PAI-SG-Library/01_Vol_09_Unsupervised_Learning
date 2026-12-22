**Volume 09. Unsupervised Learning**

# 01. Clustering

## 01.00 Clustering Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

군집화(Clustering)는 비지도 학습(Unsupervised Learning)의 핵심 기법으로, 레이블이 없는 데이터(Unlabeled Data)를 유사성(Similarity), 관계(Relationship), 내재된 구조적 패턴(Structural Pattern)에 따라 의미 있는 그룹으로 구성한다. 사전에 정의된 레이블(Label)이나 목표 변수(Target Variable)에 의존하는 지도 학습(Supervised Learning)과 달리, 군집화는 관측 데이터(Observed Data)에서 숨겨진 구조를 직접 발견한다. 주요 목적은 공통된 특성을 공유하면서 다른 그룹과 구별되는 데이터 집단을 식별하는 것이다.

군집화의 기본 원리는 군집 내 유사성(Intra-Cluster Similarity)을 최대화하고 군집 간 유사성(Inter-Cluster Similarity)을 최소화하는 것이다. 동일한 군집(Cluster)에 속하는 데이터 포인트(Data Point)는 상대적으로 유사한 특성을 나타내야 하며, 서로 다른 군집에 할당된 관측값(Observation)은 의미 있는 차이를 보여야 한다. 그러나 유사성의 정의는 데이터의 수학적 표현(Mathematical Representation), 선택된 거리 척도(Distance Metric), 군집화 알고리즘(Clustering Algorithm)의 가정에 따라 달라진다.

거리 척도(Distance Metric)는 관측값 사이의 관계를 결정하는 데 핵심적인 역할을 수행한다. 유클리드 거리(Euclidean Distance)는 연속적인 특징 공간(Feature Space)에서 기하학적 거리를 측정하며, 맨해튼 거리(Manhattan Distance)는 개별 차원에서 절대적인 차이의 합을 계산한다. 코사인 유사도(Cosine Similarity)는 특징 벡터(Feature Vector) 사이의 방향적 관계를 평가하며, 특히 텍스트 임베딩(Text Embedding)과 의미적 표현(Semantic Representation)에 유용하다. 거리 척도의 선택은 최종 군집 구조에 직접적인 영향을 미친다.

군집화 알고리즘은 분할 기반(Partition-Based), 계층적(Hierarchical), 밀도 기반(Density-Based), 확률적(Probabilistic) 접근 방식으로 분류할 수 있다. 각각의 범주는 군집의 기하학적 형태(Cluster Geometry), 데이터 분포(Data Distribution), 소속 관계(Membership), 분리도(Separation)에 대해 서로 다른 가정을 도입한다. 모든 데이터셋(Dataset)에서 최적의 성능을 제공하는 단일 군집화 알고리즘은 존재하지 않는다. 효과적인 알고리즘 선택을 위해서는 입력 데이터의 특성, 계산 자원의 제약, 분석 목적을 이해해야 한다.

K-평균(K-Means)은 관측값을 사전에 정의된 개수의 군집으로 분할하는 대표적인 분할 기반 군집화 알고리즘이다. 데이터 포인트를 가장 가까운 중심점(Centroid)에 반복적으로 할당하고, 할당된 관측값의 평균(Mean)을 이용하여 중심점을 갱신한다. 이러한 과정은 군집 내 거리 제곱합(Within-Cluster Sum of Squares)을 최소화한다. K-평균은 계산 효율성(Computational Efficiency)과 확장성(Scalability)이 우수하지만, 초기화(Initialization), 이상치(Outlier), 특징 스케일링(Feature Scaling), 불규칙한 군집 형태에 민감하다.

계층적 군집화(Hierarchical Clustering)는 관측값 사이의 관계를 다단계 구조로 표현한다. 병합형 군집화(Agglomerative Clustering)는 개별 데이터 포인트에서 시작하여 선택된 연결 방법(Linkage Method)에 따라 유사한 그룹을 점진적으로 병합한다. 단일 연결법(Single Linkage), 완전 연결법(Complete Linkage), 평균 연결법(Average Linkage), 워드 연결법(Ward Linkage)은 서로 다른 계층적 구조를 생성한다. 덴드로그램(Dendrogram)은 이러한 관계를 표현하며, 분석자가 다양한 세분화 수준(Granularity Level)에서 군집화 패턴을 조사할 수 있도록 한다.

잡음이 포함된 밀도 기반 공간 군집화(DBSCAN, Density-Based Spatial Clustering of Applications with Noise)는 충분히 밀집된 관측값이 연결된 영역을 군집으로 식별한다. K-평균과 달리 DBSCAN은 사전에 정의된 군집 개수를 요구하지 않으며, 임의의 형태를 가진 구조를 발견할 수 있다. 또한 충분한 밀도를 가진 영역에 속하지 않는 관측값을 잡음(Noise)으로 식별하므로 공간 분석(Spatial Analysis)과 불규칙한 데이터 분포를 처리하는 데 유용하다.

가우시안 혼합 모델(GMM, Gaussian Mixture Model)은 데이터를 여러 가우시안 분포(Gaussian Distribution)의 조합으로 표현하는 확률적 접근 방식을 도입한다. 관측값을 특정 군집에 배타적으로 할당하는 대신, 각각의 관측값이 각 혼합 성분(Mixture Component)에 속할 확률을 추정한다. 기댓값 최대화 알고리즘(EM Algorithm, Expectation-Maximization Algorithm)은 소속 확률(Membership Probability)을 반복적으로 추정하고 분포 매개변수(Distribution Parameter)를 갱신하여 서로 중첩된 군집을 유연하게 모델링할 수 있도록 한다.

경성 군집화(Hard Clustering)와 연성 군집화(Soft Clustering)의 차이는 결과를 해석하는 데 중요하다. 경성 군집화는 각각의 관측값을 정확히 하나의 그룹에 할당하는 반면, 연성 군집화는 확률(Probability)이나 소속 가중치(Membership Weight)를 통해 소속 관계를 표현한다. 확률적 소속 관계(Probabilistic Membership)는 그룹 사이의 경계가 모호하거나 관측값이 복합적인 특성을 나타내는 경우, 또는 후속 의사결정 과정(Decision-Making Process)에 불확실성(Uncertainty)을 반영해야 하는 경우에 특히 유용하다.

군집 평가(Cluster Evaluation)는 비지도 학습에서 일반적으로 실제 정답 레이블(Ground-Truth Label)을 사용할 수 없기 때문에 고유한 어려움을 수반한다. 내부 평가 지표(Internal Evaluation Metric)는 응집도(Cohesion)와 분리도(Separation) 등의 특성을 이용하여 군집화 품질을 평가한다. 실루엣 점수(Silhouette Score)는 관측값이 인접한 다른 군집과 비교하여 자신이 할당된 군집에 얼마나 잘 부합하는지를 측정한다. 일반적으로 높은 점수는 응집력이 높고 잘 분리된 구조를 의미하지만, 해석은 군집의 기하학적 형태에 따라 달라진다.

데이터 전처리(Data Preprocessing)는 군집화 성능에 상당한 영향을 미친다. 수치 범위가 큰 특징(Feature)은 거리 계산을 지배하여 잘못된 군집 할당을 유발할 수 있다. 표준화(Standardization), 정규화(Normalization), 결측값 처리(Missing-Value Treatment), 적절한 범주형 인코딩(Categorical Encoding)은 의미 있는 특징 표현을 구축하는 데 도움이 된다. 이상치 처리(Outlier Handling)와 특징 선택(Feature Selection) 역시 적용 목적을 반영해야 한다. 비정상적인 관측값은 불필요한 잡음일 수도 있지만 가치 있는 정보일 수도 있기 때문이다.

고차원 군집화(High-Dimensional Clustering)는 차원의 저주(Curse of Dimensionality)와 관련된 추가적인 어려움을 발생시킨다. 차원(Dimension)이 증가함에 따라 관측값 사이의 거리가 상대적으로 구별되기 어려워지면서 기존 유사성 척도의 효과가 감소할 수 있다. 관련성이 낮거나 중복된 특징은 의미 있는 구조를 더욱 불명확하게 만들 수 있다. 차원 축소(Dimensionality Reduction), 특징 선택(Feature Selection), 학습된 표현(Learned Representation)은 이러한 문제를 완화하면서 계산 효율성을 향상시키는 데 도움이 된다.

현대 인공지능 시스템(Artificial Intelligence System)은 군집화와 표현 학습(Representation Learning)을 점차 통합하고 있다. 오토인코더(Autoencoder), 합성곱 신경망(CNN, Convolutional Neural Network), 트랜스포머 기반 모델(Transformer-Based Model)은 복잡한 관측값을 압축된 임베딩 벡터(Embedding Vector)로 변환할 수 있다. 이러한 학습된 특징 공간에서 수행되는 군집화는 원시 입력(Raw Input)만으로 식별하기 어려운 의미적 관계를 발견할 수 있다. 따라서 표현의 품질(Representation Quality)은 군집화 효과를 결정하는 핵심 요소가 된다.

실제 환경에서의 군집화 응용(Real-World Clustering Application)은 고객 세분화(Customer Segmentation), 문서 분류 및 구성(Document Organization), 영상 분석(Image Analysis), 산업 모니터링(Industrial Monitoring), 로보틱스(Robotics) 등 다양한 영역에 걸쳐 있다. 제조 시스템은 다변량 센서 측정값(Multivariate Sensor Measurement)에서 반복적으로 나타나는 장비 작동 상태를 식별할 수 있다. 자율 로봇(Autonomous Robot)은 공간적 관측값과 환경 특징을 그룹화할 수 있다. 추천 시스템(Recommendation System)은 행동 유사성을 발견하며, 이상 탐지 시스템(Anomaly Detection System)은 기존 패턴에서 벗어난 관측값을 조사할 수 있다.

산업적 배포(Industrial Deployment)는 수학적으로 일관된 군집을 식별하는 것 이상의 요구사항을 수반한다. 군집화 파이프라인(Clustering Pipeline)은 재현 가능한 전처리(Reproducible Preprocessing), 적절한 알고리즘 선택(Algorithm Selection), 하이퍼파라미터 설정(Hyperparameter Configuration), 계산 확장성(Computational Scalability), 도메인 특화 검증(Domain-Specific Validation)을 포함해야 한다. 데이터 분포의 변화는 시간이 지남에 따라 기존 군집 구조를 변화시킬 수 있다. 따라서 운영 적합성(Operational Relevance)과 신뢰성(Reliability)을 유지하기 위해 지속적인 모니터링과 주기적인 재평가가 필요하다.

궁극적으로 군집화는 레이블이 없는 정보에 내재된 조직적 구조(Organizational Structure)를 발견하기 위한 기반을 제공한다. 차원 축소(Dimensionality Reduction), 밀도 추정(Density Estimation), 다양체 학습(Manifold Learning), 이상 탐지(Anomaly Detection)와의 통합은 비지도 지능(Unsupervised Intelligence)을 위한 더욱 포괄적인 프레임워크(Framework)를 구축한다. 알고리즘의 가정(Algorithmic Assumption), 유사성 척도(Similarity Measure), 평가의 한계(Evaluation Limitation), 실질적인 구현(Practical Implementation)을 이해함으로써 군집화는 복잡한 인공지능 시스템에서 신뢰할 수 있는 지식 발견(Knowledge Discovery)을 지원할 수 있다.

## 01.01 KMeans

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

K-평균(K-Means)은 레이블이 없는 관측값(Unlabeled Observation)을 기하학적 관계(Geometric Relationship)에 따라 사전에 정의된 개수의 군집으로 구성하는 기본적인 분할 기반 군집화 알고리즘(Partition-Based Clustering Algorithm)이다. 주요 목적은 중심점(Centroid)이라고 불리는 대표적인 군집 중심(Cluster Center)을 식별하고, 관측값을 가장 가까운 중심점에 할당하는 것이다. 이 알고리즘은 수학적 단순성(Mathematical Simplicity), 계산 효율성(Computational Efficiency), 해석 가능성(Interpretability), 대규모 데이터셋에 대한 적용 가능성으로 인해 비지도 학습(Unsupervised Learning)에서 널리 활용된다.

K-평균의 수학적 목적은 군집 내 제곱합(WCSS, Within-Cluster Sum of Squares)을 최소화하는 것으로, 이는 관측값과 해당 관측값이 할당된 중심점 사이의 유클리드 거리 제곱(Squared Euclidean Distance)의 누적 합을 나타낸다. 이러한 목적 함수(Objective Function)는 관성(Inertia) 또는 왜곡(Distortion)이라고도 한다. 이 값을 최소화하면 대표 중심점 주변의 관측값 분산(Dispersion)이 감소하여 응집된 군집 구조(Compact Cluster Structure)가 형성된다. 그러나 응집성(Compactness)만으로 의미 있는 의미적 관계(Semantic Relationship)가 보장되는 것은 아니다.

표준 K-평균 알고리즘(Standard K-Means Algorithm)은 K로 표현되는 목표 군집 개수를 선택하고 이에 해당하는 중심점을 초기화하는 과정에서 시작된다. 이후 각각의 관측값은 유클리드 거리 제곱을 기준으로 가장 가까운 중심점에 할당된다. 할당 과정(Assignment Process)이 완료되면 각 군집의 중심점은 할당된 관측값의 산술 평균(Arithmetic Mean)으로 다시 계산된다. 이러한 할당(Assignment)과 갱신(Update) 연산은 사전에 정의된 수렴 조건(Convergence Condition)이 충족될 때까지 반복적으로 수행된다.

할당 단계(Assignment Stage)는 특징 공간(Feature Space)을 보로노이 셀(Voronoi Cell)이라고 알려진 기하학적 영역으로 분할한다. 각각의 영역에는 다른 모든 중심점보다 해당 영역의 중심점에 더 가까운 관측값이 포함된다. 인접한 군집 사이의 경계(Boundary)는 중심점의 상대적 위치(Relative Position)에 의해 결정된다. 따라서 표준 K-평균은 군집이 대략적인 구형 구조(Spherical Structure), 유사한 분산 수준(Comparable Dispersion), 특징 공간 내에서 상대적으로 명확한 분리도(Separation)를 나타낼 때 특히 효과적이다.

중심점 갱신 단계(Centroid Update Stage)에서는 특정 군집에 할당된 모든 관측값의 산술 평균이 새로운 대표 중심점이 된다. 이러한 연산은 군집의 소속 관계(Membership)가 고정된 상태에서 해당 군집 내부의 유클리드 거리 제곱합을 최소화한다. 할당과 중심점 갱신을 교대로 수행하면 목적 함수가 증가하지 않는 비증가 특성(Non-Increasing Property)을 나타낸다. 그러나 전체 최적화 문제(Optimization Problem)가 비볼록(Non-Convex) 특성을 가지므로 전역 최적해(Global Optimum)로의 수렴을 일반적으로 보장할 수 없다.

거리 척도(Distance Metric)는 관측값 사이의 유사성(Similarity)을 해석하는 데 근본적인 영향을 미친다. 표준 K-평균은 산술 평균이 관련 목적 함수를 수학적으로 최소화하기 때문에 유클리드 거리 제곱을 사용한다. 유클리드 거리(Euclidean Distance)는 기하학적 근접성(Geometric Proximity)이 의미 있는 유사성을 나타내는 연속형 수치 특징(Continuous Numerical Feature)에 적합하다. 그러나 서로 다른 단위나 수치 범위를 사용하는 특징은 거리 계산에 불균형적인 영향을 미쳐 군집화 결과를 왜곡할 수 있다.

대체 거리 척도(Alternative Distance Measure)는 특수한 군집화 방식을 지원할 수 있다. 맨해튼 거리(Manhattan Distance)는 특징값 사이의 절대 차이(Absolute Difference)의 누적 합을 측정하며, 산술 평균 대신 차원별 중앙값(Component-Wise Median)을 사용하는 K-중앙값 군집화(K-Medians Clustering)와 관련된다. 코사인 유사도(Cosine Similarity)는 벡터 사이의 방향적 정렬(Directional Alignment)을 측정하며, 구면 K-평균(Spherical K-Means)에 일반적으로 활용된다. 이러한 대체 방식은 최적화 목적 함수와 대표 중심점 갱신 절차의 변경을 요구한다.

특징 스케일링(Feature Scaling)은 거리 기반 군집화 알고리즘(Distance-Based Clustering Algorithm)을 구현할 때 필수적이다. 표준화(Standardization)는 수치 특징을 평균이 약 0이고 분산이 1인 형태로 변환하며, 정규화(Normalization)는 선택된 기준에 따라 특징값이나 벡터의 크기(Vector Magnitude)를 조정한다. 적절한 전처리(Preprocessing)가 이루어지지 않으면 수치 범위가 큰 변수가 중심점 할당을 지배할 수 있다. 따라서 스케일링 전략(Scaling Strategy)은 개별 특징의 물리적 의미, 통계적 특성(Statistical Characteristic), 상대적 중요도(Relative Importance)를 반영해야 한다.

중심점 초기화(Centroid Initialization)는 수렴 속도(Convergence Speed), 군집화 안정성(Clustering Stability), 최종 해의 품질(Solution Quality)에 상당한 영향을 미친다. 무작위 초기화(Random Initialization)는 공간적 분포(Spatial Distribution)를 명시적으로 고려하지 않고 초기 중심점을 선택하므로 동일한 고밀도 영역에 여러 중심점이 배치될 수 있다. 부적절한 초기화는 바람직하지 않은 지역 최솟값(Local Minimum), 불균형한 분할(Imbalanced Partition), 빈 군집(Empty Cluster)을 발생시킬 수 있다. 서로 다른 초기 설정으로 알고리즘을 여러 차례 실행하면 이러한 조건에 대한 민감도를 감소시킬 수 있다.

K-평균++(K-Means++)는 거리 가중 샘플링(Distance-Weighted Sampling)을 통해 초기 중심점을 선택하는 개선된 초기화 전략(Initialization Strategy)을 제공한다. 첫 번째 중심점을 무작위로 선택한 이후, 후속 중심점은 이전에 선택된 중심점 중 가장 가까운 중심점까지의 거리 제곱에 비례하는 확률로 샘플링된다. 이러한 절차는 초기 중심점이 공간적으로 분산되도록 유도하며, 제한 없는 무작위 초기화 방식과 비교하여 군집화 품질(Clustering Quality)과 수렴 효율성(Convergence Efficiency)을 향상시키는 경우가 많다.

적절한 군집 개수를 결정하는 것은 중요한 모델 선택 문제(Model Selection Problem)이다. 엘보 방법(Elbow Method)은 K가 증가함에 따라 관성(Inertia)이 감소하는 양상을 분석하여 추가적인 군집이 제공하는 개선 효과가 점차 감소하는 지점을 탐색한다. 실루엣 점수(Silhouette Score)는 군집의 응집도(Cohesion)와 인접 그룹으로부터의 분리도(Separation)를 평가한다. 이러한 방법은 상호 보완적인 근거를 제공하지만, 최종적인 선택에는 도메인 지식(Domain Knowledge), 해석 가능성, 운영 요구사항(Operational Requirement)도 함께 반영해야 한다.

실제 구현(Practical Implementation)은 일반적으로 수치 특징 행렬(Numerical Feature Matrix)을 구성하고, 결측값(Missing Value)을 처리하며, 잠재적으로 문제가 될 수 있는 이상치(Outlier)를 식별하고, 적절한 특징 변환(Feature Transformation)을 적용하는 과정에서 시작된다. NumPy와 scikit-learn 같은 라이브러리는 효율적인 수치 연산(Numerical Operation)과 검증된 K-평균 구현을 제공한다. 주요 설정 매개변수(Configuration Parameter)에는 군집 개수, 초기화 방법, 초기화 실행 횟수, 최대 반복 횟수(Maximum Iteration), 수렴 허용 오차(Convergence Tolerance), 난수 시드(Random Seed)가 포함된다.

표준 K-평균의 계산 복잡도(Computational Complexity)는 관측값의 개수, 군집의 개수, 특징 차원(Feature Dimension), 최적화 반복 횟수(Optimization Iteration)의 곱에 대략적으로 비례한다. 이러한 관계로 인해 알고리즘은 상대적으로 우수한 확장성(Scalability)을 제공하지만, 초대규모 데이터셋에서는 반복적인 거리 계산에 상당한 계산 비용이 발생할 수 있다. 미니배치 K-평균(Mini-Batch K-Means)은 관측값의 작은 부분집합(Subset)을 이용하여 중심점을 갱신함으로써 이러한 한계를 해결하며, 군집화 정밀도(Clustering Precision)가 일부 감소할 가능성이 있는 대신 계산 요구량(Computational Requirement)을 줄인다.

K-평균은 이전에 관측되지 않은 새로운 데이터를 기존 군집에 할당하는 메커니즘(Mechanism)도 제공한다. 학습(Training)이 완료된 이후 새로운 특징 벡터(Feature Vector)는 기존 전처리 파이프라인(Preprocessing Pipeline)을 이용하여 변환되며, 학습된 중심점 중 가장 가까운 중심점에 할당된다. 그러나 이러한 할당 과정은 모델을 자동으로 갱신하거나 새롭게 형성되는 군집 구조를 식별하지 않는다. 따라서 운영 시스템(Production System)은 재학습(Retraining)이 필요한 시점을 결정하기 위해 데이터 분포 변화(Distribution Shift), 할당 거리(Assignment Distance), 중심점 안정성(Centroid Stability)을 모니터링해야 한다.

실제 환경에서 K-평균의 응용 분야에는 고객 세분화(Customer Segmentation), 영상 색상 양자화(Image Color Quantization), 문서 군집화(Document Clustering), 장비 상태 모니터링(Equipment Condition Monitoring), 로봇 센서 분석(Robotic Sensor Analysis)이 포함된다. 그 효과는 특징 표현(Feature Representation)의 적합성과 기하학적 근접성이 의미 있는 도메인 관계(Domain Relationship)에 얼마나 부합하는지에 따라 달라진다. 수학적 가정(Mathematical Assumption), 초기화 민감도(Initialization Sensitivity), 계산 특성(Computational Characteristic), 구현상의 한계(Implementation Limitation)를 이해하는 것은 실제 인공지능 시스템(Artificial Intelligence System)에 K-평균을 신뢰성 있게 통합하기 위해 필수적이다.

## 01.02 Hierarchical Clustering

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

계층적 군집화(Hierarchical Clustering)는 관측값(Observation)을 유사성(Similarity) 또는 비유사성(Dissimilarity)에 따라 중첩된 군집(Nested Cluster)의 다단계 구조로 구성하는 비지도 학습(Unsupervised Learning) 기법이다. K-평균(K-Means)과 같은 분할 기반 알고리즘(Partition-Based Algorithm)과 달리, 계층적 군집화는 계층 구조(Hierarchy)를 구축하기 전에 군집 개수를 지정할 필요가 없다. 대신 다양한 추상화 수준(Abstraction Level)에서 관측값 사이의 관계를 발견하여 데이터에 내재된 구조를 상세하게 탐색할 수 있도록 지원한다.

계층적 군집화는 병합형 군집화(Agglomerative Clustering)와 분할형 군집화(Divisive Clustering)라는 두 가지 주요 접근 방식으로 구분할 수 있다. 병합형 군집화는 개별 관측값에서 시작하여 유사한 군집을 점진적으로 병합하는 상향식 전략(Bottom-Up Strategy)을 따른다. 분할형 군집화는 처음에 모든 관측값을 하나의 군집으로 처리하고 이를 더 작은 그룹으로 재귀적으로 분리하는 하향식 전략(Top-Down Strategy)을 따른다. 두 접근 방식 모두 계층적 관계를 구축하지만 계산 절차(Computational Procedure)에서 차이가 있다.

병합형 계층적 군집화(Agglomerative Hierarchical Clustering)는 각각의 관측값을 독립적인 군집에 할당하는 과정에서 시작된다. 관측값 또는 군집 사이의 쌍별 비유사성(Pairwise Dissimilarity)을 표현하기 위해 거리 행렬(Distance Matrix)을 구성한다. 각 반복 단계(Iteration)에서는 선택된 연결 기준(Linkage Criterion)에 따라 가장 작은 비유사성을 나타내는 두 군집을 병합한다. 이후 새롭게 형성된 군집과 나머지 군집 사이의 거리를 갱신하며, 완전한 계층 구조가 구축될 때까지 이러한 과정을 반복한다.

병합형 군집화의 수학적 기반(Mathematical Foundation)은 거리 척도(Distance Metric)와 연결 방법(Linkage Method)에 의존한다. 거리 척도는 개별 관측값 사이의 비유사성을 계산하는 방법을 결정하는 반면, 연결 방법은 관측값 그룹 사이의 거리를 평가하는 방법을 정의한다. 유클리드 거리(Euclidean Distance), 맨해튼 거리(Manhattan Distance), 코사인 거리(Cosine Distance)는 특징 공간(Feature Space)의 통계적 특성(Statistical Characteristic)과 의미적 해석(Semantic Interpretation)에 따라 일반적으로 활용된다.

단일 연결법(Single Linkage)은 두 군집 사이의 거리를 각 군집에 속한 구성원 사이의 최소 쌍별 거리(Minimum Pairwise Distance)로 정의한다. 이러한 접근 방식은 가장 가까운 관측값을 기준으로 병합 여부를 결정하기 때문에 길게 늘어나거나 불규칙한 형태의 군집(Irregularly Shaped Cluster)을 식별할 수 있다. 그러나 단일 연결법은 중간 관측값이 서로 구별되는 그룹을 연결하는 연쇄 효과(Chaining Effect)에 취약하다. 따라서 잡음(Noise)과 고립된 연결 지점(Bridging Point)은 최종 계층 구조에 상당한 영향을 미칠 수 있다.

완전 연결법(Complete Linkage)은 각 군집에 속한 구성원 사이의 최대 쌍별 거리(Maximum Pairwise Distance)를 이용하여 두 군집 사이의 거리를 계산한다. 가장 멀리 떨어진 관측값을 고려함으로써 상대적으로 응집된 군집(Compact Cluster)의 형성을 유도하고 단일 연결법에서 발생하는 연쇄 효과를 감소시킨다. 그러나 개별 이상치(Outlier)가 군집 사이의 추정 거리를 상당히 증가시킬 수 있으므로 완전 연결법은 극단적인 관측값(Extreme Observation)에 민감할 수 있다.

평균 연결법(Average Linkage)은 서로 다른 군집에 속하는 관측값 사이의 모든 쌍별 거리(Pairwise Distance)의 평균을 계산하여 군집 간 거리(Inter-Cluster Distance)를 결정한다. 이러한 방법은 단일 연결법의 최소 거리 기준(Minimum-Distance Criterion)과 완전 연결법의 최대 거리 기준(Maximum-Distance Criterion) 사이에서 절충적인 접근 방식을 제공한다. 평균 연결법은 일반적으로 균형 잡힌 계층 구조를 생성하고 개별 극단적 관측값에 대한 의존성을 감소시키지만, 그 효과는 데이터에 내재된 분포(Data Distribution)에 따라 달라진다.

워드 연결법(Ward Linkage)은 최소, 최대 또는 평균 쌍별 거리를 직접 선택하는 대신 분산 기반 기준(Variance-Based Criterion)을 사용한다. 각 반복 단계에서는 두 군집을 결합했을 때 전체 군집 내 제곱합(WCSS, Within-Cluster Sum of Squares)의 증가량이 가장 작은 군집 쌍을 병합한다. 워드 연결법은 상대적으로 유사한 분산 수준(Dispersion Level)을 가진 응집된 군집을 식별하는 데 특히 효과적이다. 표준 수학적 정식화(Mathematical Formulation)는 유클리드 기하학(Euclidean Geometry)을 요구하며 K-평균의 목적 함수(Objective Function)와 밀접하게 관련된다.

연결 방법의 선택은 최종 군집의 기하학적 형태(Cluster Geometry), 구성(Composition), 해석 가능성(Interpretability)에 근본적인 영향을 미친다. 단일 연결법은 연결성(Connectivity)을 강조하고, 완전 연결법은 최대 분리도(Maximum Separation)를 강조하며, 평균 연결법은 전체적인 관계를 고려하고, 워드 연결법은 분산 최소화(Variance Minimization)를 강조한다. 여러 연결 방법을 비교함으로써 분석자는 서로 다른 수학적 가정(Mathematical Assumption)과 군집화 기준(Clustering Criterion)에서도 발견된 구조가 일관성을 유지하는지 조사할 수 있다.

덴드로그램(Dendrogram)은 군집의 병합 또는 분할 연산 순서를 나타내는 계층적 군집화의 트리 구조 표현(Tree-Structured Representation)이다. 개별 관측값은 일반적으로 리프 노드(Leaf Node)로 나타나며, 내부 노드(Internal Node)는 점진적으로 결합된 군집을 표현한다. 각각의 내부 노드 높이(Height)는 병합 연산(Merging Operation)과 관련된 연결 기준에 대응한다. 이러한 표현을 통해 분석자는 다양한 세분화 수준(Granularity Level)에서 관측값 사이의 관계를 조사할 수 있다.

덴드로그램 해석(Dendrogram Interpretation)은 분기 구조(Branch Structure), 병합 높이(Merging Height), 계층적 그룹 사이의 분리도를 조사하는 과정을 포함한다. 연속적인 병합 수준 사이에 상당한 수직 간격(Vertical Gap)이 존재한다면 상대적으로 비유사한 군집이 결합되고 있음을 나타낼 수 있다. 선택된 높이에서 수평 절단(Horizontal Cut)을 적용함으로써 분석자는 계층 구조에서 평면 분할(Flat Partition)을 추출할 수 있다. 서로 다른 절단 임계값(Cutting Threshold)을 적용하면 전체 군집화 절차를 반복하지 않고도 다양한 개수의 군집을 생성할 수 있다.

적절한 덴드로그램 절단 임계값을 선택하려면 정량적 평가(Quantitative Evaluation)와 도메인 특화 해석(Domain-Specific Interpretation)이 모두 필요하다. 실루엣 점수(Silhouette Score), 데이비스-볼딘 지수(Davies-Bouldin Index), 칼린스키-하라바즈 지수(Calinski-Harabasz Index)와 같은 내부 평가 지표(Internal Evaluation Metric)는 후보 분할(Candidate Partition)을 평가할 수 있다. 코페네틱 상관계수(Cophenetic Correlation)는 계층 구조가 원래의 쌍별 비유사성을 얼마나 충실하게 보존하는지 추가적으로 평가할 수 있다. 그러나 우수한 수치적 평가 결과가 최종 군집의 실질적인 의미를 반드시 보장하는 것은 아니다.

계층적 군집화의 실제 구현(Practical Implementation)은 일반적으로 데이터 정제(Data Cleaning), 결측값 처리(Missing-Value Treatment), 특징 스케일링(Feature Scaling), 거리 척도 선택(Distance Metric Selection)에서 시작된다. SciPy와 scikit-learn 같은 파이썬(Python) 라이브러리는 병합형 군집화, 연결 계산(Linkage Computation), 덴드로그램 생성(Dendrogram Generation)을 위한 검증된 구현을 제공한다. 주요 설정 매개변수(Configuration Parameter)에는 연결 방법, 거리 척도, 목표 군집 개수(Target Cluster Count), 거리 임계값(Distance Threshold), 선택적 연결성 제약조건(Connectivity Constraint)이 포함된다.

계산 확장성(Computational Scalability)은 기존 계층적 군집화의 중요한 한계 중 하나이다. 쌍별 거리 행렬(Pairwise Distance Matrix)은 일반적으로 관측값 개수의 제곱에 비례하는 메모리(Quadratic Memory)를 요구하며, 계산 복잡도(Computational Complexity)는 연결 방법과 구현 전략(Implementation Strategy)에 따라 달라진다. 따라서 대규모 응용에서는 계산 및 메모리 요구량을 감소시키기 위해 대표 표본 추출(Representative Sampling), 차원 축소(Dimensionality Reduction), 희소 연결성 그래프(Sparse Connectivity Graph), 사전 분할 기반 군집화(Preliminary Partition-Based Clustering)를 활용할 수 있다.

계층적 군집화는 생물학적 분류학(Biological Taxonomy), 유전자 발현 분석(Gene Expression Analysis), 문서 구성(Document Organization), 고객 세분화(Customer Segmentation), 산업 진단(Industrial Diagnostics), 로봇 인지(Robotic Perception) 등 다양한 분야에서 널리 활용된다. 제조 환경에서는 계층 구조를 통해 장비 작동 상태(Equipment Operating Condition)와 반복적으로 발생하는 고장 패턴(Fault Pattern) 사이의 관계를 발견할 수 있다. 자율 시스템(Autonomous System)에서는 공간적 관측값(Spatial Observation)과 센서 기반 표현(Sensor-Derived Representation)을 여러 수준의 환경 추상화(Environmental Abstraction) 구조로 구성할 수 있다.

궁극적으로 계층적 군집화는 레이블이 없는 데이터셋(Unlabeled Dataset) 내부의 중첩된 관계(Nested Relationship)를 발견하기 위한 유연한 프레임워크(Framework)를 제공한다. 그 효과는 적절한 특징 표현(Feature Representation), 거리 척도, 연결 기준, 덴드로그램 해석, 계산 전략(Computational Strategy)에 따라 달라진다. 계층 구조가 반드시 유일하거나 객관적으로 올바른 분류(Classification)를 나타내는 것은 아니지만, 신중한 검증(Validation)을 통해 계층적 군집화는 해석 가능한 지식 발견(Interpretable Knowledge Discovery)과 신뢰성 높은 비지도 인공지능 시스템(Unsupervised Artificial Intelligence System)을 지원할 수 있다.

## 01.03 DBSCAN

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

DBSCAN(Density-Based Spatial Clustering of Applications with Noise, 잡음이 포함된 밀도 기반 공간 군집화)은 관측값(Observation)의 공간적 밀도(Spatial Density)에 따라 군집을 발견하는 비지도 학습(Unsupervised Learning) 알고리즘이다. K-평균(K-Means)과 같은 분할 기반 방법(Partition-Based Method)과 달리, DBSCAN은 사전에 정의된 군집 개수를 요구하지 않으며 구형 군집 구조(Spherical Cluster Structure)를 가정하지 않는다. 기본 원리는 상대적으로 낮은 데이터 밀도(Data Density)를 가진 영역에 의해 분리된 고밀도 영역(Dense Region)을 식별하는 것이다.

밀도 기반 군집화(Density-Based Clustering)는 지정된 이웃 기준(Neighborhood Criterion)에 따라 관측값이 충분히 집중되어 있는 연결된 영역(Connected Region)을 군집으로 해석한다. 대표 중심점(Centroid)까지의 거리를 최소화하는 대신, DBSCAN은 인접한 관측값 사이의 국소적 관계(Local Relationship)를 조사한다. 이러한 접근 방식은 임의의 형태를 가진 군집(Arbitrarily Shaped Cluster)을 발견하고, 불규칙한 공간 분포(Spatial Distribution)를 수용하며, 의미 있는 구조와 고립된 관측값(Isolated Observation)을 구별할 수 있도록 한다.

DBSCAN 알고리즘은 엡실론(Epsilon)과 최소 샘플 수(Minimum Samples)라는 두 가지 주요 하이퍼파라미터(Hyperparameter)에 의존한다. 엡실론은 관측값을 이웃으로 간주하는 최대 이웃 반경(Neighborhood Radius)을 정의하며, 최소 샘플 수는 해당 관측값 자체를 포함하여 충분히 밀집된 이웃 영역을 형성하는 데 필요한 최소 관측값 개수를 지정한다. 이러한 두 매개변수는 군집 구조를 식별하고 희소 영역(Sparse Region)과 고밀도 영역(Dense Region)을 구별하는 데 사용되는 밀도 임계값(Density Threshold)을 결정한다.

DBSCAN은 관측값을 핵심점(Core Point), 경계점(Border Point), 잡음점(Noise Point)이라는 세 가지 기본 유형으로 분류한다. 핵심점은 자신의 엡실론 이웃 영역(Epsilon Neighborhood) 내에 지정된 최소 개수 이상의 관측값을 포함하는 지점이다. 경계점은 자체적으로 밀도 요구사항(Density Requirement)을 충족하지 못하지만 핵심점의 이웃 영역 내에 존재하는 지점이다. 잡음점은 핵심점이나 경계점에 해당하지 않으므로 발견된 어떠한 군집에도 할당되지 않는다.

밀도 도달 가능성(Density Reachability)의 개념은 군집 내부에서 관측값을 연결하기 위한 수학적 기반(Mathematical Foundation)을 제공한다. 특정 관측값이 핵심점의 엡실론 이웃 영역 내에 존재하면 해당 핵심점으로부터 직접 밀도 도달 가능(Directly Density-Reachable)하다고 정의한다. 밀도 도달 가능성은 연결된 핵심점의 연속적인 경로를 통해 이러한 관계를 확장한다. 따라서 상당한 기하학적 거리(Geometric Distance)만큼 떨어진 관측값도 충분히 밀집된 중간 영역을 통해 연결된다면 동일한 군집에 속할 수 있다.

밀도 연결성(Density Connectivity)은 일관된 군집 구조(Coherent Cluster Structure)를 정의하기 위한 추가적인 관계를 제공한다. 두 관측값이 공통된 하나의 관측값으로부터 모두 밀도 도달 가능하다면 두 관측값은 밀도 연결(Density-Connected)되어 있다고 정의한다. 이러한 특성은 DBSCAN이 기하학적 경계(Geometric Boundary)를 명시적으로 정의하지 않고도 확장된 형태, 곡선 형태, 비볼록 군집(Non-Convex Cluster)을 식별할 수 있도록 한다. 따라서 군집 형성(Cluster Formation)은 군집 중심, 형태 또는 확률 분포(Probability Distribution)에 대한 전역적 가정보다 국소적 이웃 연결성(Local Neighborhood Connectivity)에 의존한다.

DBSCAN 알고리즘은 아직 방문하지 않은 관측값(Unvisited Observation)을 선택하고 해당 관측값의 엡실론 이웃 영역을 조사하는 과정에서 시작된다. 이웃 영역이 최소 샘플 수 요구사항을 충족하면 새로운 군집을 생성하고 인접한 핵심점을 통해 군집을 확장한다. 추가적인 밀도 도달 가능 관측값(Density-Reachable Observation)은 더 이상 확장할 수 없을 때까지 군집에 포함된다. 초기 관측값이 밀도 요구사항을 충족하지 못하면 잠정적으로 잡음으로 분류되며, 이후 경계점으로 변경될 수 있다.

거리 척도 선택(Distance Metric Selection)은 이웃 영역 구성(Neighborhood Construction)과 밀도 추정(Density Estimation)에 상당한 영향을 미친다. 유클리드 거리(Euclidean Distance)는 연속형 수치 데이터(Continuous Numerical Data)와 공간 데이터(Spatial Data)에 일반적으로 사용되며, 맨해튼 거리(Manhattan Distance)와 코사인 거리(Cosine Distance)는 다른 특징 표현(Feature Representation)에 적합할 수 있다. 지리적 응용 분야에서는 하버사인 거리(Haversine Distance)와 같은 거리 측정 방법을 활용할 수 있다. 선택된 거리 척도는 특정 응용 도메인(Application Domain)에서 관측값 사이의 의미 있는 관계를 반영해야 한다.

하이퍼파라미터 선택(Hyperparameter Selection)은 DBSCAN 구현에서 가장 중요한 과제 중 하나이다. 지나치게 작은 엡실론 값은 의미 있는 군집을 여러 부분으로 분할하고 많은 관측값을 잡음으로 분류할 수 있다. 반대로 지나치게 큰 값은 서로 구별되는 그룹을 연결하고 의미 있는 군집 경계(Cluster Boundary)를 제거할 수 있다. 마찬가지로 최소 샘플 수 매개변수는 잡음에 대한 저항성(Noise Resistance)에 영향을 미치며, 군집 형성에 필요한 최소 국소 밀도(Minimum Local Density)를 결정한다. 따라서 이러한 매개변수는 상호 연관성을 고려하여 함께 선택해야 한다.

K-거리 방법(K-Distance Method)은 적절한 엡실론 값을 추정하기 위한 실용적인 전략을 제공한다. 각각의 관측값에 대해 최소 샘플 수의 계산 규칙에 따라 선택된 최근접 이웃(Nearest Neighbor)까지의 거리를 계산한다. 이러한 거리값을 정렬하여 고밀도 영역과 상대적으로 희소한 영역 사이의 전환점(Transition Point)을 식별한다. 결과적으로 생성된 거리 분포(Distance Distribution)에서 뚜렷한 변화가 나타나는 지점은 적절한 이웃 반경을 나타낼 수 있지만, 이러한 전환점이 항상 명확하게 정의되는 것은 아니다.

데이터 전처리(Data Preprocessing)는 이웃 관계(Neighborhood Relationship)가 특징의 스케일(Feature Scale)과 표현 방식에 직접적으로 의존하기 때문에 밀도 기반 군집화에서 핵심적인 역할을 수행한다. 표준화(Standardization), 정규화(Normalization), 결측값 처리(Missing-Value Treatment), 특징 선택(Feature Selection)은 거리 계산의 일관성을 향상시킬 수 있다. 부적절한 전처리는 국소 밀도 관계(Local Density Relationship)를 왜곡하거나 관련성이 없는 관측값을 병합하거나 의미 있는 그룹을 분리할 수 있다. 이상 식별(Anomaly Identification)이 주요 목적이라면 잠재적인 이상치(Outlier)를 자동으로 제거해서는 안 된다.

DBSCAN의 실제 구현(Practical Implementation)은 NumPy, SciPy, scikit-learn과 같은 파이썬(Python) 라이브러리를 이용하여 수행할 수 있다. 구현 워크플로(Implementation Workflow)는 일반적으로 수치 특징 행렬(Numerical Feature Matrix)을 구성하고, 적절한 전처리를 적용하며, 엡실론과 최소 샘플 수를 설정하고, 군집화 알고리즘을 실행하는 과정을 포함한다. 결과로 생성된 군집 레이블(Cluster Label)은 발견된 그룹을 식별하며, scikit-learn에서는 잡음으로 분류된 관측값에 관례적으로 -1의 레이블을 할당한다.

계산 효율성(Computational Efficiency)은 이웃 탐색 전략(Neighborhood Search Strategy), 차원 수(Dimensionality), 관측값의 분포에 따라 달라진다. KD-트리(KD-Tree)와 볼 트리(Ball Tree)와 같은 공간 인덱싱 구조(Spatial Indexing Structure)는 적절한 조건에서 이웃 질의(Neighborhood Query)를 가속할 수 있다. 그러나 불리한 데이터 분포, 높은 차원 수, 지나치게 큰 이웃 반경은 계산 및 메모리 요구량(Computational and Memory Requirement)을 상당히 증가시킬 수 있다. 최악의 경우 계산 복잡도(Worst-Case Computational Complexity)는 관측값 개수의 제곱에 비례할 수 있다.

DBSCAN은 데이터셋에 상당히 서로 다른 밀도 수준(Density Level)을 가진 군집이 포함되어 있을 때 한계를 나타낸다. 단일 전역 엡실론 값(Global Epsilon Value)으로는 희소한 군집을 식별하면서 동시에 고밀도 군집 사이의 분리도를 유지하기 어려울 수 있다. 고차원 특징 공간(High-Dimensional Feature Space)은 이웃 기반 밀도 측정(Neighborhood-Based Density Measurement)의 효과를 더욱 감소시킬 수 있다. OPTICS(Ordering Points To Identify the Clustering Structure)와 HDBSCAN(Hierarchical Density-Based Spatial Clustering of Applications with Noise)과 같은 확장 알고리즘은 다양한 이웃 스케일(Neighborhood Scale)에서 밀도 구조를 탐색함으로써 이러한 한계 중 일부를 해결한다.

DBSCAN의 평가(Evaluation)는 군집의 기하학적 형태(Cluster Geometry), 잡음 비율(Noise Proportion), 매개변수 민감도(Parameter Sensitivity), 도메인 특화 적합성(Domain-Specific Relevance)을 고려해야 한다. 실루엣 점수(Silhouette Score)와 같은 기존 내부 평가 지표(Internal Evaluation Metric)는 응집된 군집(Compact Cluster)을 선호할 수 있으며, 불규칙한 밀도 기반 구조에 대해 오해를 유발하는 평가 결과를 제공할 수 있다. 평가 과정에서는 잡음 관측값(Noise Observation)을 명시적으로 처리해야 한다. 서로 다른 하이퍼파라미터 설정에 대한 안정성 분석(Stability Analysis)은 발견된 패턴의 신뢰성(Reliability)을 판단하기 위한 추가적인 근거를 제공할 수 있다.

실제 환경에서 DBSCAN의 응용 분야에는 지리 정보 시스템(GIS, Geographic Information System), 공간 이벤트 분석(Spatial Event Analysis), 산업 센서 모니터링(Industrial Sensor Monitoring), 이상 탐지(Anomaly Detection), 자율 로봇 인지(Autonomous Robotic Perception)가 포함된다. 라이다 포인트 클라우드 처리(LiDAR Point Cloud Processing)에서 DBSCAN은 공간적으로 연결된 측정값을 후보 객체(Candidate Object)로 그룹화하면서 고립된 센서 반사 신호(Isolated Sensor Return)를 분리할 수 있다. 불규칙한 구조를 발견하고 잡음을 식별하는 능력은 DBSCAN을 실용적인 비지도 인공지능 파이프라인(Unsupervised Artificial Intelligence Pipeline)의 중요한 구성 요소로 만든다.

## 01.04 Gaussian Mixture Model

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

가우시안 혼합 모델(GMM, Gaussian Mixture Model)은 관측된 데이터의 분포를 여러 가우시안 분포(Gaussian Distribution)의 가중 결합(Weighted Combination)으로 표현하는 확률적 비지도 학습 모델(Probabilistic Unsupervised Learning Model)이다. 각각의 가우시안 성분(Gaussian Component)은 데이터셋 내부에서 잠재적으로 구별되는 그룹을 설명한다. 관측값을 개별 군집에 배타적으로 할당하는 결정론적 군집화 알고리즘(Deterministic Clustering Algorithm)과 달리, GMM은 확률적 소속 관계(Probabilistic Membership)를 추정하여 불확실성(Uncertainty)과 중첩된 군집 구조(Overlapping Cluster Structure)를 명시적으로 표현할 수 있다.

가우시안 혼합 모델의 기본 가정(Fundamental Assumption)은 관측된 데이터가 개별 정체를 알 수 없는 여러 기저 확률 분포(Underlying Probability Distribution)의 혼합으로부터 생성된다는 것이다. 각각의 성분은 평균 벡터(Mean Vector), 공분산 행렬(Covariance Matrix), 혼합 계수(Mixing Coefficient)로 특징지어진다. 평균 벡터는 성분의 중심을 결정하고, 공분산 행렬은 분산 정도(Dispersion)와 방향성(Orientation)을 설명하며, 혼합 계수는 전체 확률 분포(Probability Distribution)에 대한 해당 성분의 상대적 기여도(Relative Contribution)를 나타낸다.

GMM의 확률 밀도 함수(Probability Density Function)는 모든 가우시안 성분과 관련된 확률 밀도(Probability Density)의 가중합(Weighted Sum)을 계산하여 구성된다. 혼합 계수는 음이 아닌 값(Non-Negative Value)을 가져야 하며, 모든 혼합 계수의 합은 1이어야 한다. 이러한 수학적 정식화(Mathematical Formulation)를 통해 GMM은 전체 분포를 단일 가우시안 모델로 적절하게 표현할 수 없는 경우에도 비교적 단순한 가우시안 분포의 결합을 이용하여 복잡한 다봉형 데이터 분포(Multimodal Data Distribution)를 근사할 수 있다.

공분산 행렬은 표준 K-평균 군집화(K-Means Clustering)보다 높은 기하학적 유연성(Geometric Flexibility)을 GMM에 제공한다. K-평균은 일반적으로 응집되어 있고 대략적으로 구형인 군집(Spherical Cluster)을 선호하는 반면, GMM은 서로 다른 방향, 크기, 분산 정도를 가진 타원형 구조(Elliptical Structure)를 표현할 수 있다. 전체 공분산(Full Covariance), 공유 공분산(Tied Covariance), 대각 공분산(Diagonal Covariance), 구형 공분산(Spherical Covariance) 설정은 표현 유연성(Representational Flexibility), 계산 효율성(Computational Efficiency), 매개변수 복잡도(Parameter Complexity), 통계적 강건성(Statistical Robustness) 사이에서 서로 다른 균형을 제공한다.

기댓값 최대화 알고리즘(EM, Expectation-Maximization Algorithm)은 가우시안 혼합 모델의 매개변수를 추정하는 데 사용되는 주요 최적화 방법(Optimization Method)이다. EM은 직접 관측할 수 없는 정보를 나타내는 잠재 변수(Latent Variable)가 포함된 통계적 추정 문제(Statistical Estimation Problem)를 해결한다. GMM에서 이러한 잠재 변수는 개별 관측값이 어떤 성분에 속하는지에 대한 알려지지 않은 소속 관계(Component Membership)를 나타낸다. 알고리즘은 관측 데이터 우도(Observed-Data Likelihood)를 증가시키기 위해 소속 확률(Membership Probability)을 반복적으로 추정하고 모델 매개변수(Model Parameter)를 갱신한다.

일반적으로 E-단계(E-Step)라고 불리는 기댓값 단계(Expectation Step)는 현재 모델 매개변수를 이용하여 각각의 관측값이 각 가우시안 성분에 속할 사후 확률(Posterior Probability)을 계산한다. 이러한 확률은 개별 성분이 특정 관측값을 설명하는 데 기여하는 상대적 정도를 정량화하기 때문에 책임도(Responsibility)라고 한다. 책임도는 가우시안 확률 밀도(Gaussian Probability Density)와 혼합 계수를 이용하여 계산되며, 이후 모든 성분에 걸쳐 정규화(Normalization)된다.

일반적으로 M-단계(M-Step)라고 불리는 최대화 단계(Maximization Step)는 E-단계에서 계산된 책임도를 이용하여 모델 매개변수를 갱신한다. 성분 평균(Component Mean)은 관측값의 책임도 가중 평균(Responsibility-Weighted Average)으로 다시 계산된다. 공분산 행렬은 해당 평균으로부터의 가중 편차(Weighted Deviation)를 이용하여 갱신되며, 혼합 계수는 각 성분의 유효 소속량(Effective Membership)에 따라 조정된다. 이러한 갱신은 기대 완전 데이터 로그 우도(Expected Complete-Data Log-Likelihood)를 최대화한다.

EM 알고리즘은 수렴 기준(Convergence Criterion)이 충족될 때까지 기댓값 단계와 최대화 단계를 반복적으로 교대 수행한다. 표준적인 조건에서 각각의 반복 단계(Iteration)는 관측 데이터 로그 우도(Observed-Data Log-Likelihood)를 유지하거나 증가시킨다. 수렴(Convergence)은 일반적으로 로그 우도(Log-Likelihood) 또는 모델 매개변수의 변화를 모니터링하여 판단한다. 그러나 혼합 모델 최적화(Mixture Model Optimization)의 비볼록 특성(Non-Convex Nature)으로 인해 EM은 전역 최적해(Global Optimum)가 아닌 지역 최적해(Local Optimum)로 수렴할 수 있다.

매개변수 초기화(Parameter Initialization)는 GMM의 수렴, 수치적 안정성(Numerical Stability), 최종 군집화 품질(Clustering Quality)에 상당한 영향을 미친다. 초기 성분 평균(Initial Component Mean)은 무작위 표본 추출(Random Sampling) 또는 사전 K-평균 군집화(Preliminary K-Means Clustering)를 통해 얻을 수 있다. 공분산 행렬과 혼합 계수도 적절하게 초기화해야 한다. 여러 차례의 초기화 실행(Multiple Initialization Run)을 통해 최종 우도값(Likelihood Value)을 기준으로 대안적인 해를 비교할 수 있으며, 이를 통해 불리한 초기 설정(Starting Configuration)에 대한 민감도를 감소시킬 수 있다.

수치적 안정성은 가우시안 확률 밀도를 추정할 때 중요한 고려사항이다. 특정 성분이 개별 관측값 주변으로 붕괴하거나 충분한 유효 샘플(Effective Sample)을 확보하지 못하면 공분산 행렬이 특이 행렬(Singular Matrix)이 될 수 있다. 공분산 정규화(Covariance Regularization)는 공분산 행렬의 대각 원소(Diagonal Element)에 작은 양수 값을 추가함으로써 이러한 문제를 해결한다. 로그 영역 확률 계산(Log-Domain Probability Calculation)과 로그-합-지수 연산(Log-Sum-Exp Operation)은 우도 추정(Likelihood Estimation) 과정에서 발생할 수 있는 수치적 언더플로(Numerical Underflow)를 방지하는 데 추가적으로 기여한다.

적절한 가우시안 성분 개수(Number of Gaussian Components)를 선택하려면 모델 복잡도(Model Complexity)와 통계적 적합도(Statistical Fit) 사이의 균형을 고려해야 한다. 성분 개수를 증가시키면 일반적으로 학습 우도(Training Likelihood)가 향상되지만, 과적합(Overfitting)과 불필요한 분포 복잡도(Distribution Complexity)가 발생할 수 있다. 아카이케 정보 기준(AIC, Akaike Information Criterion)과 베이지안 정보 기준(BIC, Bayesian Information Criterion)은 모델 복잡도에 대한 벌점(Penalty)을 포함하여 서로 다른 성분 개수를 가진 후보 혼합 모델(Candidate Mixture Model)을 체계적으로 비교할 수 있도록 한다.

GMM의 실제 구현(Practical Implementation)은 일반적으로 수치 특징 행렬(Numerical Feature Matrix)을 구성하고, 데이터 전처리(Data Preprocessing)를 수행하며, 공분산 설정(Covariance Configuration)을 선택하고, 성분 개수를 지정하는 과정을 포함한다. NumPy, SciPy, scikit-learn과 같은 파이썬(Python) 라이브러리는 가우시안 분포와 혼합 모델에 대한 검증된 구현을 제공한다. 주요 설정 매개변수(Configuration Parameter)에는 성분 개수(Component Count), 공분산 유형(Covariance Type), 정규화 강도(Regularization Strength), 초기화 방법(Initialization Method), 수렴 허용 오차(Convergence Tolerance)가 포함된다.

모델 학습(Model Training)이 완료된 이후 GMM은 이산적 군집 할당(Discrete Cluster Assignment)과 연속적 소속 확률(Continuous Membership Probability)을 모두 생성할 수 있다. 이산적 할당은 가장 높은 사후 확률을 가진 성분을 선택하는 반면, 확률적 출력(Probabilistic Output)은 여러 성분에 걸친 불확실성을 보존한다. 추정된 확률 밀도는 비정상적으로 낮은 우도값을 가진 관측값을 식별함으로써 이상 탐지(Anomaly Detection)도 지원한다. 그러나 낮은 확률 밀도가 반드시 운영상 의미 있는 이상(Operationally Meaningful Anomaly)을 나타내는 것은 아니다.

고차원 GMM 구현(High-Dimensional GMM Implementation)은 공분산 추정(Covariance Estimation), 계산 복잡도(Computational Complexity), 제한적인 샘플 가용성(Limited Sample Availability)과 관련된 문제를 발생시킨다. 전체 공분산 행렬은 각 성분에 대해 특징 차원(Feature Dimensionality)의 제곱에 비례하는 개수의 공분산 매개변수(Covariance Parameter)를 요구한다. 차원 축소(Dimensionality Reduction), 대각 공분산 근사(Diagonal Covariance Approximation), 정규화(Regularization)는 이러한 요구량을 감소시킬 수 있다. 그러나 단순화된 공분산 가정(Covariance Assumption)은 복잡한 특징 간 의존성(Feature Dependency)을 포착하는 모델의 능력을 제한할 수 있다.

가우시안 혼합 모델은 영상 분할(Image Segmentation), 음성 인식(Speech Recognition), 고객 세분화(Customer Segmentation), 산업 진단(Industrial Diagnostics), 로봇 인지(Robotic Perception) 등 다양한 분야에서 널리 활용된다. 산업 모니터링(Industrial Monitoring)에서 GMM은 여러 장비 작동 상태(Equipment Operating Regime)를 표현하고 상태 경계 부근의 불확실성을 정량화할 수 있다. 자율 로봇공학(Autonomous Robotics)에서는 혼합 분포(Mixture Distribution)를 이용하여 공간적 측정값(Spatial Measurement)과 다봉형 환경 불확실성(Multimodal Environmental Uncertainty)을 설명하고, 확률적 인지(Probabilistic Perception)와 후속 의사결정 과정(Decision-Making Process)을 지원할 수 있다.

궁극적으로 가우시안 혼합 모델은 군집화(Clustering), 확률 이론(Probability Theory), 밀도 추정(Density Estimation), 통계적 최적화(Statistical Optimization) 사이의 중요한 연결 관계를 형성한다. 그 효과는 적절한 분포 가정(Distribution Assumption), 신뢰성 높은 매개변수 추정(Parameter Estimation), 수치적 안정성, 의미 있는 모델 평가(Model Evaluation)에 따라 달라진다. 가우시안 성분, 확률적 책임도(Probabilistic Responsibility), 공분산 구조(Covariance Structure), 기댓값 최대화 알고리즘을 이해하는 것은 불확실성 인식형 비지도 인공지능 시스템(Uncertainty-Aware Unsupervised Artificial Intelligence System)을 개발하기 위한 중요한 기반을 제공한다.

## 01.05 Cluster Evaluation

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

군집 평가(Cluster Evaluation)는 발견된 그룹이 데이터셋 내부에서 의미 있고 신뢰할 수 있는 구조를 나타내는지 판단하는 비지도 학습(Unsupervised Learning)의 기본적인 과정이다. 지도 학습(Supervised Learning)과 달리, 군집화(Clustering)는 일반적으로 사전에 정의된 실제 정답 레이블(Ground-Truth Label) 없이 수행되므로 직접적인 정확도 측정(Accuracy Measurement)이 어렵다. 따라서 평가는 군집 응집도(Cluster Cohesion), 분리도(Separation), 구조적 일관성(Structural Consistency), 응용 도메인(Application Domain)에서의 실질적 적합성을 조사하는 수학적 기준(Mathematical Criterion)에 의존한다.

군집 평가 방법은 일반적으로 내부 평가(Internal Evaluation), 외부 평가(External Evaluation), 상대 평가(Relative Evaluation) 접근 방식으로 구분된다. 내부 평가는 원본 관측값(Original Observation)과 생성된 군집 할당(Cluster Assignment)만을 이용하여 군집화 품질을 조사한다. 외부 평가는 발견된 군집을 사용 가능한 참조 레이블(Reference Label) 또는 독립적으로 확립된 분류(Classification)와 비교한다. 상대 평가는 서로 다른 군집화 설정(Clustering Configuration)을 비교하여 더욱 의미 있거나 안정적인 구조를 제공하는 해를 식별한다.

군집 응집도(Cluster Cohesion)와 군집 분리도(Cluster Separation)는 내부 평가의 두 가지 기본 원리를 나타낸다. 응집도는 동일한 군집에 속하는 관측값 사이의 유사성(Similarity) 정도를 측정하는 반면, 분리도는 서로 다른 군집 사이의 비유사성(Dissimilarity) 정도를 측정한다. 효과적인 군집화 해(Clustering Solution)는 일반적으로 높은 내부 응집도(Internal Cohesion)와 충분한 외부 분리도(External Separation)를 나타낸다. 그러나 이러한 특성에 대한 해석은 데이터에 내재된 기하학적 구조(Geometry)와 분포(Distribution)에 따라 달라진다.

실루엣 점수(Silhouette Score)는 군집 응집도와 분리도를 하나의 통합된 수치적 측정값(Numerical Measure)으로 결합하는 널리 사용되는 내부 평가 지표(Internal Evaluation Metric)이다. 각각의 관측값과 동일한 군집에 속하는 다른 관측값 사이의 평균 거리(Average Distance)를 가장 가까운 대안 군집(Alternative Cluster)에 속하는 관측값 사이의 평균 거리와 비교함으로써 각 관측값이 해당 군집에 얼마나 적절하게 할당되었는지 평가한다. 이러한 비교는 개별 군집화 품질(Individual Clustering Quality)에 대한 해석 가능한 측정값을 제공한다.

실루엣 점수의 수학적 정식화(Mathematical Formulation)는 일반적으로 a(i)와 b(i)로 표기되는 두 가지 주요 수량을 사용한다. a(i)는 관측값 i와 해당 관측값이 할당된 군집 내부의 다른 관측값 사이의 평균 거리를 나타낸다. b(i)는 관측값 i와 각각의 대안 군집에 속하는 구성원 사이의 평균 거리 중 가장 작은 값을 나타낸다. 실루엣 계수(Silhouette Coefficient)는 b(i)에서 a(i)를 뺀 차이를 두 수량 중 최댓값(Maximum Value)으로 나누어 계산한다.

개별 실루엣 계수(Individual Silhouette Coefficient)는 -1부터 +1까지의 범위를 가진다. +1에 가까운 값은 관측값이 대안 군집의 구성원보다 자신이 할당된 군집의 구성원에 상당히 가깝다는 것을 나타낸다. 0에 가까운 값은 중첩된 군집 경계(Overlapping Cluster Boundary) 또는 모호한 할당(Ambiguous Assignment)을 의미한다. 음수 값(Negative Value)은 선택된 거리 척도(Distance Metric)에 따라 해당 관측값이 다른 군집과 더욱 밀접하게 관련되어 있을 가능성을 나타낸다.

전체 실루엣 점수(Overall Silhouette Score)는 평가 대상 관측값 전체에 대한 개별 실루엣 계수의 산술 평균(Arithmetic Mean)으로 계산된다. 이러한 집계 측정값(Aggregated Measure)은 서로 다른 군집화 해를 비교하기 위한 편리한 지표를 제공한다. 그러나 높은 평균 점수는 부적절하게 할당된 관측값이나 분리도가 낮은 소수 군집(Minority Cluster)의 문제를 감출 수 있다. 따라서 개별 계수와 군집 수준 평균(Cluster-Level Average)을 함께 조사하면 군집화 품질을 더욱 종합적으로 이해할 수 있다.

실루엣 분석(Silhouette Analysis)은 K-평균(K-Means), 계층적 군집화(Hierarchical Clustering), 가우시안 혼합 모델(GMM, Gaussian Mixture Model)과 같은 알고리즘에서 적절한 군집 개수를 선택하는 데 활용할 수 있다. 서로 다른 군집 개수를 이용하여 후보 모델(Candidate Model)을 학습하고 각각의 실루엣 값을 비교한다. 가장 높은 점수를 가진 설정이 유망한 해를 나타낼 수 있지만, 군집 크기(Cluster Size), 해석 가능성(Interpretability), 안정성(Stability), 운영 요구사항(Operational Requirement)에 대한 추가적인 고려가 필요하다.

실루엣 점수는 군집의 기하학적 형태(Cluster Geometry)와 거리 척도 선택(Distance Metric Selection)과 관련된 중요한 한계를 가진다. 일반적으로 응집되어 있고 명확하게 분리된 군집을 선호하므로 밀도 기반 알고리즘(Density-Based Algorithm)이 발견한 길게 늘어난 구조, 상호 연결된 구조 또는 불규칙한 형태의 구조를 과소평가할 수 있다. 또한 차원 수가 증가함에 따라 관측값 사이의 거리가 점차 유사해질 수 있으므로 고차원 특징 공간(High-Dimensional Feature Space)에서는 실루엣 점수의 판별 능력(Discriminative Effectiveness)이 감소할 수 있다.

추가적인 내부 평가 지표는 군집화 성능(Clustering Performance)에 대한 상호 보완적인 관점(Complementary Perspective)을 제공한다. 데이비스-볼딘 지수(Davies-Bouldin Index)는 군집 내 분산 정도(Within-Cluster Dispersion)와 군집 간 분리도(Between-Cluster Separation) 사이의 관계를 평가하며, 일반적으로 낮은 값이 더 우수한 군집화를 나타낸다. 칼린스키-하라바즈 지수(Calinski-Harabasz Index)는 군집 간 분산 정도(Between-Cluster Dispersion)와 군집 내 분산 정도를 비교하며, 일반적으로 높은 값은 내부 변동성(Internal Variability)에 비해 더 높은 분리도를 나타낸다.

외부 평가(External Evaluation)는 군집화 과정과 독립적으로 확보된 참조 레이블이 존재할 때 수행할 수 있다. 조정 랜드 지수(ARI, Adjusted Rand Index), 정규화 상호 정보량(NMI, Normalized Mutual Information), 조정 상호 정보량(AMI, Adjusted Mutual Information)과 같은 지표는 발견된 군집과 참조 분류(Reference Classification) 사이의 일치도(Agreement)를 정량화한다. 이러한 지표는 임의로 지정된 군집 식별자(Cluster Identifier)를 처리할 수 있으며 유용한 벤치마킹(Benchmarking) 기능을 제공한다. 그러나 참조 분류가 데이터셋 내부의 모든 의미 있는 구조를 완전하게 표현하는 것은 아닐 수 있다.

군집 평가의 실제 구현(Practical Implementation)은 NumPy, pandas, SciPy, scikit-learn과 같은 파이썬(Python) 라이브러리를 이용하여 수행할 수 있다. 평가 워크플로(Evaluation Workflow)는 일반적으로 특징 행렬(Feature Matrix)을 준비하고, 후보 군집화 모델(Candidate Clustering Model)을 학습하며, 군집 할당 결과를 추출하고, 적절한 평가 지표(Evaluation Metric)를 계산하는 과정을 포함한다. scikit-learn의 silhouette_score 함수와 silhouette_samples 함수는 각각 전체 평가(Overall Evaluation)와 관측값 수준 분석(Observation-Level Analysis)을 지원한다.

신뢰성 높은 평가 코드(Evaluation Code)는 예외적인 군집화 설정(Exceptional Clustering Configuration)을 명시적으로 처리해야 한다. 실루엣 분석은 최소 두 개 이상의 서로 다른 군집 레이블(Cluster Label)을 요구하며, 군집 개수는 평가 대상 관측값 개수보다 작아야 한다. 단일 관측값으로 구성된 군집(Singleton Cluster)은 scikit-learn의 표준 규칙에 따라 0의 실루엣 계수를 할당받는다. DBSCAN 및 관련 알고리즘에서는 모든 잡음 관측값을 일반적인 하나의 군집으로 처리할 경우 평가 결과의 해석이 왜곡될 수 있으므로 잡음 레이블(Noise Label)을 신중하게 처리해야 한다.

대규모 데이터셋(Large-Scale Dataset)을 평가할 때 계산 효율성(Computational Efficiency)은 더욱 중요해진다. 정확한 실루엣 계산(Exact Silhouette Calculation)은 일반적으로 쌍별 거리 계산(Pairwise Distance Computation)을 포함하므로 기존 구현에서는 관측값 개수의 제곱에 비례하는 계산 요구량(Quadratic Computational Requirement)이 발생한다. 대표 표본 추출(Representative Sampling)과 분할 단위 거리 계산(Chunked Distance Calculation)은 계산 또는 메모리 요구량을 감소시킬 수 있다. 그러나 표본 추출 전략(Sampling Strategy)은 중요한 군집 특성을 보존하고 소수 그룹(Minority Group)을 체계적으로 배제하지 않도록 구성해야 한다.

군집 안정성 분석(Cluster Stability Analysis)은 발견된 구조의 신뢰성(Reliability)을 평가하기 위한 추가적인 메커니즘(Mechanism)을 제공한다. 서로 다른 무작위 시드(Random Seed), 초기화 전략(Initialization Strategy), 데이터 부분집합(Data Subset), 하이퍼파라미터 설정(Hyperparameter Configuration)을 이용하여 군집화 알고리즘을 반복적으로 실행할 수 있다. 일치도 지표(Agreement Metric)를 통해 결과로 생성된 분할(Partition)을 비교하면 식별된 구조가 특정 실험 조건(Experimental Condition)에 지나치게 의존하지 않고 합리적인 변화에도 일관성을 유지하는지 판단할 수 있다.

궁극적으로 효과적인 군집 평가는 수학적 지표(Mathematical Metric), 재현 가능한 평가 코드(Reproducible Evaluation Code), 통계적 안정성 분석(Statistical Stability Analysis), 도메인 특화 해석(Domain-Specific Interpretation)의 통합을 요구한다. 산업 진단(Industrial Diagnostics), 로봇 인지(Robotic Perception), 고객 세분화(Customer Segmentation), 과학적 발견(Scientific Discovery)에서는 우수한 수치적 점수(Numerical Score)가 의미 있는 실질적 성과(Practical Outcome)를 동반해야 한다. 종합적인 평가 프레임워크(Evaluation Framework)는 비지도 학습 시스템이 발견된 데이터 구조를 신뢰할 수 있고 실행 가능한 지식(Actionable Knowledge)으로 변환할 수 있도록 지원한다.

## 01.06 Clustering in High Dimension

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

고차원 공간에서의 군집화(Clustering in High-Dimensional Spaces)는 현대의 데이터셋이 복잡한 관계를 표현하는 수백 또는 수천 개의 특징(Feature)을 포함하는 경우가 많기 때문에 비지도 학습(Unsupervised Learning)의 중요한 과제이다. 고차원 데이터(High-Dimensional Data)는 일반적으로 영상 표현(Image Representation), 유전체 측정(Genomic Measurement), 자연어 임베딩(Natural Language Embedding), 산업 센서 네트워크(Industrial Sensor Network), 멀티모달 인공지능 시스템(Multimodal Artificial Intelligence System)에서 생성된다. 이러한 데이터셋의 차원 수(Dimensionality)가 증가함에 따라 기존 군집화 알고리즘(Conventional Clustering Algorithm)의 효과가 감소할 수 있다.

차원의 저주(Curse of Dimensionality)는 차원 개수가 증가함에 따라 발생하는 일련의 수학적 및 계산적 문제(Mathematical and Computational Challenge)를 의미한다. 고차원 공간에서는 특징 공간(Feature Space)의 부피가 차원 수에 따라 기하급수적으로 증가하므로 사용 가능한 관측값(Observation)은 점차 희소해진다. 결과적으로 내재된 분포(Underlying Distribution)를 적절하게 표현하기 위해 훨씬 더 큰 데이터셋이 필요할 수 있으며, 이웃 관계(Neighborhood Relationship)와 공간적 밀도(Spatial Density)에 대한 기존의 가정은 신뢰성이 감소한다.

거리 집중 현상(Distance Concentration)은 고차원성(High Dimensionality)으로 인해 발생하는 특히 중요한 결과 중 하나이다. 일반적인 여러 데이터 분포에서 차원 수가 증가함에 따라 가장 가까운 관측값과 가장 멀리 떨어진 관측값 사이의 상대적 거리 차이(Relative Distance Difference)가 감소한다. 이러한 현상은 기존 거리 척도(Distance Metric)의 판별 능력(Discriminative Power)을 감소시키며, 기하학적 근접성(Geometric Proximity)만을 이용하여 의미 있는 이웃 관측값과 관련성이 없는 데이터 지점(Data Point)을 구별하는 것을 점차 어렵게 만든다.

고차원성은 기존 군집화 알고리즘에 서로 다른 방식으로 영향을 미친다. 관련성이 없는 특징(Irrelevant Feature)이 거리 계산(Distance Calculation)을 지배할 경우 K-평균(K-Means)은 신뢰성이 낮은 중심점 할당(Centroid Assignment)을 생성할 수 있다. 계층적 군집화(Hierarchical Clustering)는 쌍별 비유사성(Pairwise Dissimilarity)의 정보량이 감소함에 따라 잘못된 관계를 구축할 수 있다. DBSCAN은 의미 있는 밀도 변화(Density Variation)를 식별하는 데 어려움을 겪을 수 있으며, 가우시안 혼합 모델(GMM, Gaussian Mixture Model)은 불안정한 공분산 추정(Covariance Estimation)과 과도한 매개변수 복잡도(Parameter Complexity) 문제에 직면할 수 있다.

특징 선택(Feature Selection)은 유용한 정보를 포함하는 변수(Informative Variable)를 식별하고 관련성이 없거나 중복된 특징(Redundant Feature)을 제거함으로써 군집화 성능(Clustering Performance)을 향상시키는 실용적인 접근 방식을 제공한다. 비지도 특징 선택(Unsupervised Feature Selection) 방법은 분산 분석(Variance Analysis), 상관관계 분석(Correlation Analysis), 엔트로피 측정(Entropy Measurement), 이웃 관계 보존 기준(Neighborhood Preservation Criterion)을 활용할 수 있다. 그러나 높은 변동성(Variability)을 나타내는 특징이 반드시 군집 형성(Cluster Formation)과 관련되는 것은 아니므로 도메인 지식(Domain Knowledge)과 구조적 검증(Structural Validation)이 중요한 고려사항이 된다.

차원 축소(Dimensionality Reduction)는 중요한 정보를 보존하면서 고차원 관측값을 저차원 표현(Lower-Dimensional Representation)으로 변환한다. 주성분 분석(PCA, Principal Component Analysis)은 데이터 분산(Data Variance)을 최대한 포착하는 직교 방향(Orthogonal Direction)을 식별하며, 상관관계가 있는 특징(Correlated Feature) 사이의 중복성을 감소시킬 수 있다. 그러나 가장 큰 분산을 포함하는 방향이 반드시 의미 있는 군집 경계(Cluster Boundary)에 대응하는 것은 아니므로 변환된 표현(Transformed Representation)에 대한 신중한 평가가 필요하다.

비선형 차원 축소(Nonlinear Dimensionality Reduction) 기법은 선형 변환(Linear Transformation)이 보존하지 못할 수 있는 복잡한 구조를 발견할 수 있다. t-분포 확률적 이웃 임베딩(t-SNE, t-distributed Stochastic Neighbor Embedding)과 균일 다양체 근사 및 투영(UMAP, Uniform Manifold Approximation and Projection)과 같은 방법은 저차원 표현 내부의 이웃 관계를 강조한다. 그러나 이러한 변환은 특히 시각화(Visualization)를 주요 목적으로 최적화되었을 때 전역 거리(Global Distance), 상대적 군집 크기(Relative Cluster Size), 밀도 관계(Density Relationship)를 왜곡할 수 있다.

오토인코더(Autoencoder)는 고차원 관측값의 압축된 표현(Compact Representation)을 학습하기 위한 신경망 기반 접근 방식(Neural Network-Based Approach)을 제공한다. 인코더(Encoder)는 입력 데이터를 저차원 잠재 표현(Lower-Dimensional Latent Representation)으로 변환하며, 디코더(Decoder)는 원본 관측값을 재구성(Reconstruction)한다. 이후 군집화 알고리즘은 학습된 잠재 공간(Learned Latent Space) 내부에서 동작할 수 있다. 이러한 접근 방식의 효과는 학습된 표현이 의미 있는 군집 형성과 관련된 특징을 얼마나 충실하게 보존하는지에 따라 달라진다.

거리 척도 선택(Distance Metric Selection)은 고차원 데이터를 군집화할 때 더욱 중요해진다. 관련성이 없는 다수의 차원이 거리 계산에 기여할 경우 유클리드 거리(Euclidean Distance)의 정보성이 감소할 수 있다. 코사인 거리(Cosine Distance)는 정규화된 텍스트 임베딩(Normalized Text Embedding)과 기타 방향 기반 표현(Directional Representation)에 효과적일 수 있다. 마할라노비스 거리(Mahalanobis Distance)는 특징 간 공분산 관계(Feature Covariance Relationship)를 반영하지만, 차원 수가 높은 경우 신뢰성 있는 공분산 추정을 위해 정규화(Regularization)가 필요할 수 있다.

부분 공간 군집화(Subspace Clustering)는 전체 특징 공간을 동시에 고려하는 대신 관련성이 있는 차원의 부분집합(Subset of Relevant Dimensions) 내부에서 군집을 식별함으로써 고차원 문제를 해결한다. 서로 다른 군집은 서로 다른 특징 부분집합(Feature Subset)에 걸쳐 의미 있는 구조를 나타낼 수 있다. 이러한 접근 방식은 단일 전역 특징 선택(Global Feature Selection) 또는 차원 축소 전략으로 적절하게 표현할 수 없는 이질적 관계(Heterogeneous Relationship)를 포함하는 데이터셋에서 특히 유용하다.

스펙트럴 군집화(Spectral Clustering)는 관측값 사이의 관계를 표현하는 유사도 그래프(Similarity Graph)를 구축함으로써 대안적인 접근 방식을 제공한다. 그래프 라플라시안 행렬(Graph Laplacian Matrix)에서 도출된 고유벡터(Eigenvector)는 후속 군집화에 적합한 변환된 표현을 생성한다. 이러한 기법은 복잡한 군집 구조(Complex Cluster Structure)를 식별할 수 있지만, 고차원 환경에서 신뢰성 높은 유사도 그래프를 구축하고 대규모 고유값 분해(Large-Scale Eigendecomposition)를 수행하는 것은 여전히 중요한 과제이다.

계산 확장성(Computational Scalability)은 고차원 군집화에서 고려해야 하는 또 다른 주요 요소이다. 특징 차원 수가 증가하면 거리 계산, 공분산 추정, 이웃 탐색(Neighborhood Search)에 필요한 계산 비용(Computational Cost)이 증가한다. 공간 인덱싱 구조(Spatial Indexing Structure)의 효과도 감소할 수 있다. 근사 최근접 이웃 탐색(Approximate Nearest Neighbor Search), 희소 표현(Sparse Representation), 무작위화 차원 축소(Randomized Dimensionality Reduction), 미니배치 처리(Mini-Batch Processing), GPU 가속(GPU Acceleration)은 대규모 데이터셋의 계산 효율성(Computational Efficiency)을 향상시킬 수 있다.

고차원 군집화 평가(High-Dimensional Clustering Evaluation)는 기존 내부 평가 지표(Internal Evaluation Metric)를 계산하는 것 이상의 접근 방식을 요구한다. 거리 집중 현상이 발생하거나 변환된 표현이 원래의 관계를 왜곡하는 경우 실루엣 점수(Silhouette Score)와 관련 측정 지표의 정보성이 감소할 수 있다. 안정성 분석(Stability Analysis), 특징 관련성 평가(Feature Relevance Assessment), 외부 검증(External Validation), 서로 다른 대안적 표현(Alternative Representation) 사이의 비교는 발견된 군집 구조의 신뢰성(Reliability)에 대한 상호 보완적인 근거를 제공한다.

실제 고차원 군집화 워크플로(High-Dimensional Clustering Workflow)는 일반적으로 데이터 전처리(Data Preprocessing), 특징 스케일링(Feature Scaling), 특징 선택, 차원 축소, 군집화, 체계적 평가(Systematic Evaluation)를 통합한다. 표현 방법(Representation Method), 거리 척도, 군집화 알고리즘의 다양한 조합을 조사해야 한다. 또한 재현성(Reproducibility)을 확보하고 새롭게 획득한 관측값을 일관되게 처리하기 위해 전처리 변환(Preprocessing Transformation)과 모델 설정(Model Configuration)을 기록해야 한다.

고차원 군집화는 문서 구성(Document Organization), 유전체 분석(Genomic Analysis), 시각 인식(Visual Recognition), 산업 진단(Industrial Diagnostics), 자율 로봇 인지(Autonomous Robotic Perception) 등 다양한 분야에서 널리 활용된다. 산업 모니터링(Industrial Monitoring)에서는 학습된 표현(Learned Representation)을 이용하여 복잡한 다변량 센서 측정값(Multivariate Sensor Measurement)을 서로 구별되는 작동 상태(Operating Condition)로 구성할 수 있다. 로봇 시스템(Robotic System)에서는 고차원 시각 및 멀티모달 임베딩(High-Dimensional Visual and Multimodal Embedding)의 군집화를 통해 환경 이해(Environmental Understanding), 의미적 구성(Semantic Organization), 지식 발견(Knowledge Discovery)을 지원할 수 있다.

궁극적으로 고차원 공간에서의 효과적인 군집화는 차원 수, 특징 관련성(Feature Relevance), 거리 척도, 표현 학습(Representation Learning), 계산 복잡도(Computational Complexity) 사이의 관계에 대한 이해를 요구한다. 특징 개수를 증가시키는 것이 반드시 군집화 품질(Clustering Quality)의 향상을 의미하는 것은 아니다. 신중하게 설계된 표현과 종합적인 검증(Comprehensive Validation)을 통해 비지도 학습 시스템은 복잡하고 대규모이며 이질적인 데이터셋(Heterogeneous Dataset) 내부에서 의미 있는 구조를 발견할 수 있다.

## 01.07 Clustering in Real World [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

실제 환경에서의 군집화(Real-World Clustering)는 사전에 정의된 레이블(Predefined Label)이 없는 복잡한 데이터셋 내부에서 의미 있는 구조를 발견하기 위해 비지도 학습(Unsupervised Learning) 기법을 적용하는 것이다. 통제된 실험 데이터셋(Controlled Experimental Dataset)과 달리, 실제 데이터는 결측값(Missing Value), 측정 오차(Measurement Error), 관련성이 없는 특징(Irrelevant Feature), 중첩된 분포(Overlapping Distribution), 변화하는 환경 조건(Environmental Condition)을 포함하는 경우가 많다. 따라서 성공적인 군집화를 위해서는 알고리즘 선택(Algorithm Selection), 데이터 엔지니어링(Data Engineering), 통계적 평가(Statistical Evaluation), 도메인 특화 해석(Domain-Specific Interpretation)을 통합해야 한다.

실제 군집화 프로젝트(Practical Clustering Project)는 즉시 알고리즘을 선택하기보다는 운영 목표(Operational Objective)를 정의하는 과정에서 시작된다. 이러한 목표에는 고객 세그먼트(Customer Segment) 식별, 장비 작동 상태(Equipment Operating Condition) 발견, 문서 구성(Document Organization), 비정상 행동(Unusual Behavior) 탐지, 공간적 관측값(Spatial Observation)의 그룹화 등이 포함될 수 있다. 명확한 목표를 수립하면 수집해야 할 특징, 유사성 측정(Similarity Measurement) 방법, 발견된 군집이 후속 의사결정(Decision-Making)을 지원하는 방식을 결정할 수 있다.

데이터 획득(Data Acquisition)과 전처리(Preprocessing)는 실제 군집화 파이프라인(Real-World Clustering Pipeline)의 필수 구성 요소이다. 데이터베이스(Database), 센서(Sensor), 영상(Image), 거래 기록(Transaction Record), 통신 시스템(Communication System)에서 수집된 정보는 일관되지 않은 형식과 통계적 특성(Statistical Characteristic)을 나타내는 경우가 많다. 결측값 처리(Missing-Value Treatment), 중복 제거(Duplicate Removal), 특징 스케일링(Feature Scaling), 적절한 데이터 변환(Data Transformation)은 관측값 사이의 의미 있는 관계를 보존하면서 신뢰성 높은 입력 표현(Input Representation)을 구축하는 데 기여한다.

특징 공학(Feature Engineering)은 실제 환경의 개체(Entity)와 행동(Behavior)이 군집화 특징 공간(Clustering Feature Space) 내부에서 어떻게 표현되는지를 결정한다. 고객 거래(Customer Transaction)는 구매 빈도(Purchasing Frequency), 금전적 가치(Monetary Value), 행동 패턴(Behavioral Pattern)을 통해 표현할 수 있으며, 산업 장비(Industrial Equipment)는 진동(Vibration), 온도(Temperature), 압력(Pressure), 전기적 측정값(Electrical Measurement)을 이용하여 특징지을 수 있다. 효과적인 특징 표현(Feature Representation)은 운영상 관련성이 높은 특성을 강조하고 관련성이 없는 변동성(Irrelevant Variability)의 영향을 감소시킨다.

알고리즘 선택(Algorithm Selection)은 데이터셋의 특성과 의도된 응용 목적(Application Objective)을 반영해야 한다. K-평균(K-Means)은 상대적으로 응집된 군집(Compact Cluster)을 포함하는 대규모 데이터셋에서 높은 계산 효율성(Computational Efficiency)을 제공한다. 계층적 군집화(Hierarchical Clustering)는 다단계 탐색(Multilevel Exploration)과 관계 분석(Relationship Analysis)을 지원한다. DBSCAN은 불규칙한 공간 구조(Irregular Spatial Structure)와 고립된 관측값(Isolated Observation)을 식별하며, 가우시안 혼합 모델(GMM, Gaussian Mixture Model)은 중첩된 그룹과 불확실한 분류(Uncertain Classification)에 대한 확률적 소속 관계 추정(Probabilistic Membership Estimation)을 제공한다.

고객 세분화(Customer Segmentation)는 상업적 환경(Commercial Environment)에서 가장 널리 정립된 군집화 응용 분야 중 하나이다. 조직은 유사한 구매 행동(Purchasing Behavior), 제품 선호도(Product Preference), 참여 패턴(Engagement Pattern), 소비 특성(Spending Characteristic)을 나타내는 고객 그룹을 식별할 수 있다. 발견된 고객 세그먼트는 개인화 추천(Personalized Recommendation), 표적 마케팅(Targeted Marketing), 재고 계획(Inventory Planning), 서비스 최적화(Service Optimization)를 지원할 수 있다. 그러나 고객 세그먼트의 정의는 실제 고객 행동과 사업 성과(Business Outcome)를 기준으로 검증되어야 한다.

산업 진단(Industrial Diagnostics)과 예지 보전(Predictive Maintenance)은 대규모 레이블 기반 고장 데이터셋(Labeled Failure Dataset)을 요구하지 않고 반복적으로 발생하는 장비 작동 상태를 식별함으로써 군집화의 이점을 활용할 수 있다. 다변량 센서 측정값(Multivariate Sensor Measurement)은 정상 작동 상태(Normal Operating Regime), 전이 상태(Transitional State), 잠재적인 비정상 패턴(Abnormal Pattern)을 발견할 수 있도록 한다. 군집화 결과는 상태 모니터링(Condition Monitoring)과 유지보수 우선순위 설정(Maintenance Prioritization)을 지원할 수 있지만, 비정상적인 군집을 장비 고장(Equipment Failure)의 증거로 해석하기 전에 추가적인 조사가 수행되어야 한다.

컴퓨터 비전(Computer Vision)에서 군집화는 영상 분할(Image Segmentation), 시각적 특징 구성(Visual Feature Organization), 객체 그룹화(Object Grouping), 데이터셋 탐색(Dataset Exploration)을 지원한다. 픽셀 수준 특징(Pixel-Level Feature) 또는 학습된 시각적 임베딩(Learned Visual Embedding)은 색상(Color), 질감(Texture), 공간적 관계(Spatial Relationship), 의미적 유사성(Semantic Similarity)에 따라 그룹화될 수 있다. 심층 신경망(Deep Neural Network)은 특히 원본 영상 측정값(Raw Image Measurement)이 의미 있는 시각적 특성을 충분히 포착하지 못하는 경우 군집화 효과를 향상시키는 특징 표현을 생성할 수 있다.

자율주행(Autonomous Driving)과 로봇 인지(Robotic Perception)는 공간적 측정값(Spatial Measurement)과 환경 관측값(Environmental Observation)을 구성하기 위해 군집화를 활용한다. 밀도 기반 알고리즘(Density-Based Algorithm)은 라이다 포인트 클라우드 측정값(LiDAR Point Cloud Measurement)을 후보 객체(Candidate Object)로 그룹화할 수 있으며, 학습된 시각적 표현(Learned Visual Representation)의 군집화는 의미적 구성(Semantic Organization)과 장면 이해(Scene Understanding)를 지원할 수 있다. 실제 로봇 응용 분야에서는 센서 불확실성(Sensor Uncertainty), 가려짐(Occlusion), 처리 지연시간(Processing Latency), 환경 변동성(Environmental Variability), 실시간 계산 제약조건(Real-Time Computational Constraint)을 추가적으로 고려해야 한다.

자연어 처리(NLP, Natural Language Processing)는 문서를 구성하고, 주제를 발견하며, 의미적으로 관련된 콘텐츠를 그룹화하고, 대규모 텍스트 정보 집합을 분석하기 위해 군집화를 활용한다. 언어 모델(Language Model)에 의해 생성된 텍스트 임베딩(Text Embedding)은 의미적 관계(Semantic Relationship)에 대한 수치적 표현(Numerical Representation)을 제공한다. 이러한 임베딩의 군집화를 통해 반복적으로 나타나는 주제(Recurring Theme)와 지식 구조(Knowledge Structure)를 발견할 수 있다. 그러나 언어적 의미(Linguistic Meaning)는 문맥 의존적(Contextual)이고 다차원적(Multidimensional)인 경우가 많으므로 발견된 그룹에 대한 신중한 해석이 필요하다.

의료(Healthcare)와 과학적 연구(Scientific Research)는 이질적인 모집단(Heterogeneous Population), 생물학적 과정(Biological Process), 복잡한 실험 측정값(Experimental Measurement)을 조사하기 위해 군집화를 활용한다. 환자 특성(Patient Characteristic), 유전체 프로파일(Genomic Profile), 의료 영상 특징(Medical Imaging Feature)은 잠재적으로 의미 있는 하위 모집단(Subpopulation)을 식별하기 위해 그룹화될 수 있다. 그러나 발견된 군집은 검증된 임상적 분류(Clinical Category)가 아니라 통계적 관계(Statistical Relationship)를 나타내므로 실제 적용에 앞서 독립적 검증(Independent Validation), 도메인 전문성(Domain Expertise), 적절한 개인정보 보호 조치(Privacy Safeguard)가 필요하다.

실제 구현(Practical Implementation)은 일반적으로 pandas, NumPy, SciPy, scikit-learn과 같은 파이썬(Python) 라이브러리를 재현 가능한 군집화 파이프라인(Reproducible Clustering Pipeline)에 통합한다. 후보 알고리즘(Candidate Algorithm)은 일관된 특징 표현과 전처리 절차(Preprocessing Procedure)를 이용하여 설정되고 평가된다. 실험 설정(Experiment Configuration), 무작위 시드(Random Seed), 모델 매개변수(Model Parameter), 군집 할당(Cluster Assignment), 평가 결과(Evaluation Result)는 재현성(Reproducibility), 비교 분석(Comparative Analysis), 후속 배포(Subsequent Deployment)를 지원하기 위해 체계적으로 기록되어야 한다.

실제 환경에서의 군집 평가(Real-World Cluster Evaluation)는 정량적 지표(Quantitative Metric)와 운영 검증(Operational Validation)의 결합을 요구한다. 실루엣 점수(Silhouette Score), 데이비스-볼딘 지수(Davies-Bouldin Index), 안정성 측정값(Stability Measurement)은 유용한 수학적 평가(Mathematical Assessment)를 제공하지만, 우수한 수치적 결과가 반드시 실질적인 유용성(Practical Usefulness)을 보장하는 것은 아니다. 도메인 전문가(Domain Expert)는 발견된 구조가 의미 있는 운영 의사결정을 지원하는지 판단하기 위해 대표 관측값(Representative Observation), 군집 특성(Cluster Characteristic), 소수 그룹(Minority Group), 모호한 할당(Ambiguous Assignment)을 조사해야 한다.

대규모 군집화 응용(Large-Scale Clustering Application)은 상당한 계산 및 인프라 요구사항(Computational and Infrastructure Requirement)을 발생시킨다. 분산 처리(Distributed Processing), 미니배치 군집화(Mini-Batch Clustering), 근사 최근접 이웃 탐색(Approximate Nearest Neighbor Search), 차원 축소(Dimensionality Reduction), GPU 가속(GPU Acceleration)은 확장성(Scalability)을 향상시킬 수 있다. 실제 운영 환경(Production Environment)은 특히 대량의 센서 데이터(Sensor Data) 또는 거래 데이터(Transactional Data)를 지속적으로 처리할 때 군집화 품질(Clustering Quality)과 처리 시간(Processing Time), 메모리 소비량(Memory Consumption), 인프라 비용(Infrastructure Cost), 운영 지연시간(Operational Latency) 사이의 균형을 유지해야 한다.

실제 환경의 데이터 분포(Data Distribution)는 시간에 따라 빈번하게 변화하므로 배포(Deployment) 과정에서는 추가적인 문제가 발생한다. 데이터 드리프트(Data Drift), 계절적 변화(Seasonal Variation), 장비 성능 저하(Equipment Degradation), 변화하는 사용자 행동(Evolving User Behavior)은 이전에 발견된 군집의 관련성을 감소시킬 수 있다. 지속적 모니터링(Continuous Monitoring)은 군집별 관측값 수의 변화(Cluster Population Change), 할당 불확실성(Assignment Uncertainty), 특징 분포(Feature Distribution), 새롭게 나타나는 패턴(Emerging Pattern)을 조사해야 한다. 주기적 재학습(Periodic Retraining)과 군집 재평가(Cluster Reassessment)는 시스템 수명주기(System Lifecycle) 전반에 걸쳐 운영 신뢰성(Operational Reliability)을 유지하는 데 기여한다.

궁극적으로 실제 환경에서의 군집화는 레이블이 없는 관측값(Unlabeled Observation)을 지식 발견(Knowledge Discovery), 운영 최적화(Operational Optimization), 지능적 의사결정(Intelligent Decision-Making)을 지원하는 체계적인 구조로 변환한다. 그 효과는 수학적 알고리즘(Mathematical Algorithm)뿐만 아니라 신뢰성 높은 데이터 파이프라인(Data Pipeline), 의미 있는 특징 표현(Meaningful Feature Representation), 종합적인 평가(Comprehensive Evaluation), 지속적 모니터링에도 의존한다. 이러한 역량의 통합은 확장 가능하고 신뢰할 수 있는 비지도 인공지능 시스템(Scalable and Trustworthy Unsupervised Artificial Intelligence System)을 구축하기 위한 실용적인 기반을 제공한다.
