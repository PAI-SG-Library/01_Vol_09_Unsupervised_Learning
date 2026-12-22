**Volume 09. Unsupervised Learning**

# 04. Manifold Learning

## 04.00 Manifold Hypothesis

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

다양체 가설(Manifold Hypothesis)은 고차원(High-dimensional)의 실제 세계 데이터가 다양체(Manifold)라고 알려진 훨씬 낮은 차원의 구조 위에 존재하거나 그 주변에 분포하는 경우가 많다는 비지도 학습(Unsupervised Learning)의 기본 원리이다. 관측 데이터가 수천 또는 수백만 개의 특징(Feature)을 포함하더라도, 의미 있는 변화는 상대적으로 적은 수의 근본적인 요인(Underlying Factor)에 의해 결정되는 경우가 많다. 이러한 요인을 발견하면 더욱 효율적이고 의미 있는 데이터 표현(Data Representation)이 가능해진다.

다양체(Manifold)는 국소적으로 유클리드 공간(Euclidean Space)과 유사하지만, 전역적 관점(Global Perspective)에서는 복잡한 비선형 기하 구조(Nonlinear Geometry)를 나타낼 수 있는 수학적 공간이다. 예를 들어, 구체의 표면은 3차원 공간에 내재된 2차원 다양체이다. 표면의 각 점을 표현하기 위해 세 개의 좌표를 사용하지만, 실제 위치를 결정하는 데 필요한 독립적인 매개변수(Parameter)는 두 개뿐이다. 이러한 차이가 다양체 학습(Manifold Learning)의 기초를 형성한다.

원본 관측 공간(Observation Space)의 차원은 주변 차원(Ambient Dimension)이라고 하며, 근본적인 구조를 설명하는 데 필요한 독립 변수(Independent Variable)의 개수는 내재 차원(Intrinsic Dimension)이라고 한다. 백만 개의 픽셀(Pixel)을 포함하는 디지털 이미지는 매우 높은 주변 차원을 가진다. 그러나 통제된 환경에서는 객체의 위치(Position), 방향(Orientation), 조명(Illumination), 크기(Scale)의 변화가 의미 있는 변동의 상당 부분을 설명할 수 있다.

다양체 가설(Manifold Hypothesis)은 차원의 저주(Curse of Dimensionality)에 대한 중요한 관점을 제공한다. 차원이 증가하면 특징 공간(Feature Space)의 부피가 급격하게 증가하면서 관측 데이터의 희소성(Sparsity)이 높아지고, 기존 거리 측정(Distance Measurement)의 정보 전달 능력이 감소한다. 관측 데이터가 저차원 다양체(Low-dimensional Manifold) 주변에 집중되어 있다면, 학습 알고리즘(Learning Algorithm)은 전체 고차원 공간을 모델링하는 대신 이러한 기하학적 구조(Geometric Structure)를 활용할 수 있다.

자연적으로 발생하는 데이터(Natural Data)는 사용 가능한 특징 공간(Feature Space) 전체에 균일하게 분포하는 경우가 드물다. 물리 법칙(Physical Law), 생물학적 메커니즘(Biological Mechanism), 환경적 제약(Environmental Constraint), 인간 행동(Human Behavior)은 관측 변수 사이에 의존 관계(Dependency)를 형성한다. 이러한 의존 관계는 실제로 발생할 수 있는 특징의 조합을 제한한다. 결과적으로 의미 있는 관측 데이터는 주변 공간(Ambient Space) 내에서 구조화된 영역, 곡면 또는 상호 연결된 기하학적 패턴을 형성하는 경우가 많다.

비선형 다양체 기하 구조(Nonlinear Manifold Geometry)의 대표적인 예시는 스위스 롤 데이터셋(Swiss Roll Dataset)이다. 이 데이터셋은 2차원 표면이 3차원 구조로 말려 있는 형태를 나타낸다. 서로 다른 층에 위치한 점들은 일반적인 유클리드 거리(Euclidean Distance)로 측정하면 가까워 보이지만, 실제 표면을 따라 이동하면 서로 멀리 떨어져 있을 수 있다. 근본적인 2차원 표현을 복원하려면 다양체 자체를 따라 형성되는 관계를 보존해야 한다.

측지 거리(Geodesic Distance)는 다양체 위에 머무르면서 두 점 사이를 연결하는 최단 경로(Shortest Path)의 길이를 의미한다. 주변 공간을 통과하는 직접적인 거리를 측정하는 유클리드 거리(Euclidean Distance)와 달리, 측지 거리는 데이터의 내재적 기하 구조(Intrinsic Geometry)를 고려한다. 이러한 차이는 관측 데이터가 휘어지거나 접힌 구조에 분포할 때 특히 중요하며, 직접적인 거리 측정은 데이터 샘플 사이의 의미 있는 관계를 부정확하게 표현할 수 있다.

국소 선형성(Local Linearity)은 매끄러운 다양체(Smooth Manifold)의 또 다른 핵심 속성이다. 전체적인 구조가 매우 비선형적이더라도 충분히 작은 이웃 영역(Neighborhood)은 선형 부분 공간(Linear Subspace)을 사용하여 근사할 수 있다. 다양체 학습 알고리즘(Manifold Learning Algorithm)은 인접한 관측 데이터를 식별하고 국소적 관계(Local Relationship)를 재구성함으로써 이러한 속성을 활용한다. 이러한 국소 근사(Local Approximation)를 결합하면 데이터의 전역적 기하 구조(Global Data Geometry)에 대한 중요한 특성을 발견할 수 있다.

주성분 분석(Principal Component Analysis, PCA)은 데이터가 선형 부분 공간(Linear Subspace)을 근사적으로 따르는 경우 효과적인 표현을 제공한다. 그러나 근본적인 다양체가 상당한 곡률(Curvature)을 포함하면 내재 구조(Intrinsic Structure)를 복원하는 능력이 제한된다. 비선형 다양체 학습(Nonlinear Manifold Learning)은 단일 선형 투영(Linear Projection)으로 충분히 표현할 수 없는 기하학적 관계를 보존하는 표현을 탐색함으로써 기존의 차원 축소(Dimensionality Reduction) 기법을 확장한다.

등거리 매핑(Isometric Mapping), 일반적으로 아이소맵(Isomap)이라고 알려진 기법은 이웃 그래프(Neighborhood Graph)를 통해 측지 거리(Geodesic Distance)를 근사함으로써 다양체 가설을 구현한다. 인접한 관측 데이터 사이에 연결 관계를 구성하고, 그래프 전체의 최단 경로(Shortest Path)를 추정한 후 다차원 척도법(Multidimensional Scaling, MDS)을 사용하여 저차원 임베딩(Low-dimensional Embedding)을 생성한다. 적절한 샘플링(Sampling) 및 기하학적 조건에서 아이소맵은 비선형 데이터셋의 중요한 전역적 관계를 복원할 수 있다.

국소 선형 임베딩(Locally Linear Embedding, LLE)은 국소 재구성 관계(Local Reconstruction Relationship)를 보존하는 방식으로 다양체를 발견한다. 각각의 관측 데이터는 인접한 관측 데이터의 가중 결합(Weighted Combination)으로 근사된다. 이후 저차원 표현(Low-dimensional Representation)을 생성하는 과정에서 이러한 재구성 가중치(Reconstruction Weight)를 보존한다. 아이소맵(Isomap)과 달리 국소 선형 임베딩은 모든 관측 데이터 사이의 전역적 측지 거리를 명시적으로 추정하기보다 국소적 기하 일관성(Local Geometric Consistency)을 강조한다.

스펙트럴 임베딩(Spectral Embedding)은 관측 데이터를 상호 연결된 노드(Node)로 표현하고, 가중 간선(Weighted Edge)을 통해 유사도(Similarity)를 부호화하는 그래프 기반 관점(Graph-based Perspective)을 도입한다. 그래프 라플라시안(Graph Laplacian)에서 도출된 고유벡터(Eigenvector)는 저차원 표현을 구성하는 좌표를 제공한다. 이러한 접근 방식은 이웃 연결성(Neighborhood Connectivity)을 강조하며, 기존의 특징 기반 투영(Feature-based Projection)을 적용할 때 드러나지 않는 구조적 관계를 발견할 수 있다.

다양체 학습(Manifold Learning)의 효과는 이웃 구성(Neighborhood Construction)에 크게 의존한다. 이웃 영역이 지나치게 작으면 연결이 끊어진 그래프(Disconnected Graph)와 불완전한 기하학적 표현이 생성될 수 있다. 반대로 이웃 영역이 지나치게 크면 다양체의 서로 관련 없는 영역 사이에 연결 관계가 형성될 수 있다. 따라서 적절한 거리 척도(Distance Metric), 이웃 크기(Neighborhood Size), 유사도 함수(Similarity Function)를 선택하는 것은 신뢰할 수 있는 구조 발견(Structure Discovery)을 위해 필수적이다.

내재 차원 추정(Intrinsic Dimensionality Estimation)은 데이터셋의 의미 있는 구조를 표현하는 데 필요한 좌표의 개수를 결정하는 데 도움을 준다. 국소 주성분(Local Principal Component), 최근접 이웃 거리(Nearest-neighbor Distance), 최대 가능도 추정(Maximum Likelihood Estimation)에 기반한 기법들은 근사적인 차원 측정값을 제공할 수 있다. 그러나 관측 데이터가 이질적 구조(Heterogeneous Structure) 또는 측정 잡음(Measurement Noise)을 포함하는 경우, 추정된 차원은 서로 다른 영역에 따라 달라질 수 있다.

다양체 가설(Manifold Hypothesis)은 심층 표현 학습(Deep Representation Learning)의 개념적 기반도 제공한다. 신경망(Neural Network)은 복잡한 관측 데이터를 압축된 잠재 공간(Latent Space)으로 매핑하는 비선형 변환(Nonlinear Transformation)을 학습할 수 있다. 예를 들어, 오토인코더(Autoencoder)는 부호화(Encoding)와 재구성(Reconstruction)을 통해 핵심 정보를 보존하려고 한다. 이러한 잠재 표현(Latent Representation)은 근본적인 다양체를 근사하면서 효율적인 특징 추출(Feature Extraction)과 후속 학습 작업(Downstream Learning Task)을 지원할 수 있다.

생성 모델(Generative Model)은 잠재 변수(Latent Variable)를 현실적인 고차원 관측 데이터로 변환하는 메커니즘을 학습함으로써 이러한 개념을 확장한다. 변분 오토인코더(Variational Autoencoder, VAE)와 기타 생성 아키텍처(Generative Architecture)는 복잡한 데이터 분포(Data Distribution)를 모델링하기 위해 구조화된 잠재 표현(Structured Latent Representation)을 활용한다. 잠재 공간의 점들 사이에서 보간(Interpolation)을 수행하면 의미 있는 전환을 생성할 수 있지만, 매끄러운 보간 자체가 학습된 표현이 실제 다양체를 정확하게 포착한다는 것을 보장하지는 않는다.

컴퓨터 비전(Computer Vision)에서 다양체 학습은 서로 다른 관측 시점(Viewpoint), 조명 조건(Lighting Condition), 객체 구성(Object Configuration)에서 획득된 이미지 사이의 관계를 발견할 수 있다. 로보틱스(Robotics)에서는 고차원 센서 관측 데이터(High-dimensional Sensor Observation)가 저차원 물리적 상태(Physical State), 운동 제약(Motion Constraint), 환경 구조(Environmental Structure)를 반영할 수 있다. 이러한 관계를 발견하면 인지(Perception), 위치 추정(Localization), 상태 추정(State Estimation), 자율 시스템 행동(Autonomous System Behavior) 분석의 성능을 향상시킬 수 있다.

다양체 학습(Manifold Learning)은 정상 관측 데이터와 관련된 기하학적 구조를 특성화함으로써 이상 탐지(Anomaly Detection)도 지원한다. 추정된 다양체에서 멀리 떨어진 샘플은 비정상적인 작동 조건(Operating Condition), 센서 고장(Sensor Failure), 예상하지 못한 사건(Unexpected Event)을 나타낼 수 있다. 그러나 이상 데이터는 다양체 내부에서도 확률 밀도(Probability Density)가 비정상적으로 낮은 영역에 존재할 수 있으므로, 기하학적 분석(Geometric Analysis)과 밀도 추정(Density Estimation)은 서로 대체하는 관계가 아니라 상호 보완적인 관계이다.

실제 세계의 데이터셋(Real-world Dataset)이 반드시 단일한 매끄러운 다양체(Smooth Manifold)의 가정을 충족하는 것은 아니다. 데이터셋에는 여러 개의 분리된 다양체(Disconnected Manifold), 교차 구조(Intersecting Structure), 불연속성(Discontinuity), 가변적인 내재 차원(Variable Intrinsic Dimension), 상당한 잡음(Noise)이 포함될 수 있다. 따라서 신뢰할 수 있는 평가를 위해서는 이웃 관계 보존(Neighborhood Preservation), 임베딩 안정성(Embedding Stability), 샘플링 범위(Sampling Coverage), 후속 작업 성능(Downstream Performance)을 검토해야 한다. 시각적으로 설득력 있는 임베딩만으로 다양체 가설의 타당성이 입증되는 것은 아니다.

궁극적으로 다양체 가설(Manifold Hypothesis)은 고차원 관측 데이터와 그 근본적인 기하학적 조직 구조(Geometric Organization)를 연결한다. 이는 현대 데이터셋의 복잡성에도 불구하고 비선형 차원 축소(Nonlinear Dimensionality Reduction), 그래프 기반 학습(Graph-based Learning), 잠재 표현 학습(Latent Representation Learning)이 효과적으로 작동할 수 있는 이유를 설명한다. 내재 구조(Intrinsic Structure)를 보편적으로 보장되는 속성이 아니라 평가해야 할 가설로 간주함으로써 인공지능 시스템(Artificial Intelligence System)은 더욱 효율적이고 강건하며 의미 있는 표현(Representation)을 개발할 수 있다.

## 04.01 Isomap

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

등거리 매핑(Isometric Mapping), 일반적으로 아이소맵(Isomap)이라고 알려진 기법은 고차원 데이터(High-dimensional Data)의 내재적 기하 구조(Intrinsic Geometric Structure)를 발견하기 위해 설계된 비선형 차원 축소(Nonlinear Dimensionality Reduction) 알고리즘이다. 기존의 선형 투영(Linear Projection) 기법과 달리 아이소맵은 근본적인 다양체(Manifold)를 따라 측정된 거리를 보존하려고 한다. 이러한 접근 방식은 중요한 전역적 기하 관계(Global Geometric Relationship)를 유지하면서 복잡한 관측 데이터를 저차원 공간(Low-dimensional Space)으로 표현할 수 있도록 한다.

아이소맵(Isomap)의 이론적 기반은 다양체 가설(Manifold Hypothesis)이다. 다양체 가설은 고차원 관측 데이터가 더 큰 특징 공간(Feature Space)에 내재된 저차원 다양체(Low-dimensional Manifold) 위에 존재하거나 그 주변에 분포하는 경우가 많다고 가정한다. 원본 관측 데이터가 수많은 변수를 포함하더라도 의미 있는 변화는 더 적은 수의 독립적인 매개변수(Independent Parameter)를 사용하여 설명할 수 있는 경우가 많다. 아이소맵은 레이블이 지정된 학습 데이터(Labeled Training Data) 없이 이러한 숨겨진 구조를 복원하려고 한다.

아이소맵(Isomap)의 근본적인 특징은 유클리드 거리(Euclidean Distance)와 측지 거리(Geodesic Distance)의 차이에 있다. 유클리드 거리는 주변 공간(Ambient Space)에서 두 관측 데이터 사이의 직접적인 거리를 측정하는 반면, 측지 거리는 다양체 위로 제한된 최단 경로(Shortest Path)의 길이를 측정한다. 다양체가 상당한 곡률(Curvature)이나 접힘(Folding)을 포함하는 경우, 유클리드 거리는 관측 데이터 사이의 내재적 관계(Intrinsic Relationship)를 정확하게 표현하지 못할 수 있다.

스위스 롤 데이터셋(Swiss Roll Dataset)은 이러한 기하학적 문제를 설명하는 대표적인 예시이다. 2차원 표면이 3차원 구조로 말려 있기 때문에 서로 다른 층에 위치한 관측 데이터는 유클리드 거리(Euclidean Distance)를 기준으로 인위적으로 가까워 보일 수 있다. 아이소맵(Isomap)은 표면을 따라 이동하는 거리를 추정하여 이러한 곡면 구조(Curved Structure)를 펼치려고 하며, 이를 통해 원래의 2차원 기하 구조(Two-dimensional Geometry)를 더욱 정확하게 반영하는 표현을 복원한다.

아이소맵 알고리즘(Isomap Algorithm)은 이웃 그래프 구성(Neighborhood Graph Construction), 측지 거리 추정(Geodesic Distance Estimation), 저차원 임베딩 생성(Low-dimensional Embedding Generation)이라는 세 가지 주요 계산 단계로 구성된다. 이러한 단계는 이산적인 고차원 관측 데이터(Discrete High-dimensional Observation)를 근본적인 다양체의 기하학적 표현(Geometric Representation)으로 변환한다. 각 단계는 주변 고차원 공간에 의해 발생하는 왜곡(Distortion)을 줄이면서 내재적 관계를 보존하는 데 기여한다.

이웃 그래프 구성(Neighborhood Graph Construction)은 각각의 관측 데이터를 그래프(Graph) 내부의 노드(Node)로 표현하는 과정에서 시작된다. K-최근접 이웃(K-Nearest Neighbors, KNN) 기법 또는 사전에 정의된 거리 반경(Distance Radius)을 사용하여 인접한 관측 데이터 사이에 연결 관계를 형성한다. 각각의 간선(Edge)에는 연결된 관측 데이터 사이의 거리에 해당하는 가중치(Weight)가 할당된다. 결과적으로 생성된 그래프는 근본적인 다양체의 국소 기하 구조(Local Geometry)에 대한 이산적 근사(Discrete Approximation)를 제공한다.

이웃 크기(Neighborhood Size)의 선택은 결과적으로 생성되는 표현의 품질에 상당한 영향을 미친다. 지나치게 작은 이웃 영역은 연결이 끊어진 그래프 구성 요소(Disconnected Graph Component)를 생성하여 관측 데이터 사이의 신뢰할 수 있는 거리 추정을 방해할 수 있다. 반대로 지나치게 큰 이웃 영역은 다양체의 멀리 떨어진 영역 사이에 인위적인 지름길(Artificial Shortcut)을 형성할 수 있다. 적절한 이웃 선택(Neighborhood Selection)은 그래프 연결성(Graph Connectivity)과 국소 기하 정확도(Local Geometric Accuracy) 사이의 균형을 유지한다.

이웃 그래프(Neighborhood Graph)를 구성한 후 아이소맵(Isomap)은 관측 데이터 쌍 사이의 최단 경로(Shortest Path)를 계산하여 측지 거리(Geodesic Distance)를 추정한다. 다익스트라 알고리즘(Dijkstra\'s Algorithm)과 플로이드-워셜 알고리즘(Floyd-Warshall Algorithm) 등의 알고리즘을 사용하여 이러한 계산을 수행할 수 있다. 연결된 국소 간선(Local Edge)의 가중치를 누적함으로써 아이소맵은 주변 특징 공간 내부의 직접적인 거리에만 의존하지 않고 다양체를 따라 형성되는 거리를 근사한다.

추정된 측지 거리(Geodesic Distance)는 관측 데이터 사이의 전역적 기하 관계(Global Geometric Relationship)를 설명하는 쌍별 거리 행렬(Pairwise Distance Matrix)로 구성된다. 샘플링 밀도(Sampling Density)가 충분하고 이웃 연결 관계(Neighborhood Connection)가 국소 기하 구조를 정확하게 반영하는 경우, 그래프 기반 최단 경로(Graph-based Shortest Path)는 다양체의 내재적 거리를 근사할 수 있다. 그러나 희소한 샘플링(Sparse Sampling), 측정 잡음(Measurement Noise), 부정확한 그래프 연결은 상당한 추정 오차(Estimation Error)를 발생시킬 수 있다.

이후 측지 거리 행렬(Geodesic Distance Matrix)에 고전적 다차원 척도법(Classical Multidimensional Scaling, MDS)을 적용한다. 거리의 제곱값은 이중 중심화 연산(Double-centering Operation)을 통해 근사적인 내적 관계(Inner-product Relationship)를 표현하는 그람 행렬(Gram Matrix)로 변환된다. 고유값 분해(Eigenvalue Decomposition)는 주요 좌표 방향(Principal Coordinate Direction)을 식별하여 관측 데이터가 저차원 유클리드 공간(Low-dimensional Euclidean Space)에 임베딩될 수 있도록 한다.

최종 임베딩(Embedding)의 차원은 가장 큰 양의 고유값(Positive Eigenvalue)과 이에 대응하는 고유벡터(Eigenvector)를 선택함으로써 결정된다. 이러한 고유벡터는 해당 고유값의 제곱근(Square Root)을 사용하여 스케일링(Scaling)되며, 이를 통해 임베딩 좌표(Embedding Coordinate)가 생성된다. 결과적으로 생성된 표현은 추정된 측지 거리를 보존하려고 하지만, 다양체의 기하 구조를 선택된 차원에서 등거리적으로(Isometrically) 표현할 수 없는 경우 완전한 거리 보존(Distance Preservation)은 불가능할 수 있다.

주성분 분석(Principal Component Analysis, PCA)과 비교할 때 아이소맵(Isomap)은 비선형 기하 구조(Nonlinear Geometric Structure)를 가진 데이터셋을 처리하는 과정에서 더욱 높은 유연성을 제공한다. 주성분 분석은 분산(Variance)을 최대화하는 선형 방향(Linear Direction)을 식별하는 반면, 아이소맵은 다양체를 따라 형성되는 내재적 거리(Intrinsic Distance)를 보존하려고 한다. 그럼에도 불구하고 근사적으로 선형적인 데이터셋에서는 주성분 분석이 계산 측면에서 유리하며, 비선형 기하학적 가정이 뒷받침되지 않는 경우 아이소맵이 반드시 우수한 결과를 제공하는 것은 아니다.

아이소맵(Isomap)은 최적화 목적(Optimization Objective) 측면에서도 국소 선형 임베딩(Locally Linear Embedding, LLE) 및 스펙트럴 임베딩(Spectral Embedding)과 차이를 나타낸다. 국소 선형 임베딩은 국소 재구성 관계(Local Reconstruction Relationship)를 보존하는 반면, 스펙트럴 임베딩은 라플라시안 고유벡터(Laplacian Eigenvector)를 통해 그래프 연결성(Graph Connectivity)을 강조한다. 아이소맵은 주로 전역적 측지 관계(Global Geodesic Relationship)의 보존에 집중하므로 관측 데이터의 전체적인 기하학적 조직 구조가 중요한 경우 특히 유용하다.

아이소맵(Isomap)의 실질적인 구현(Practical Implementation)은 사이킷런(Scikit-learn)과 같은 기계 학습 프레임워크(Machine Learning Framework)를 통해 수행할 수 있다. 엔지니어는 이웃 개수(Number of Neighbors), 목표 차원(Target Dimensionality), 거리 척도(Distance Metric), 최단 경로 계산 방식(Shortest-path Method), 고유값 해법(Eigenvalue Solver) 등의 매개변수를 설정할 수 있다. 측정 척도(Measurement Scale)의 차이는 이웃 그래프 구성과 후속 측지 거리 추정을 상당히 왜곡할 수 있으므로 특징 정규화(Feature Normalization)와 적절한 전처리(Preprocessing)가 필수적이다.

아이소맵 임베딩(Isomap Embedding)을 평가하려면 단순히 시각적인 형태를 검토하는 것 이상의 과정이 필요하다. 잔차 분산(Residual Variance), 거리 보존(Distance Preservation), 이웃 일관성(Neighborhood Consistency), 신뢰도(Trustworthiness), 연속성(Continuity)은 유용한 정량적 평가(Quantitative Evaluation) 관점을 제공한다. 서로 다른 이웃 설정(Neighborhood Configuration)과 목표 차원(Target Dimension)에서 생성된 임베딩을 비교하면 알고리즘 매개변수의 합리적인 변화에도 복원된 기하 구조가 안정적으로 유지되는지 판단하는 데 도움이 된다.

계산 확장성(Computational Scalability)은 아이소맵(Isomap)의 중요한 한계점이다. 쌍별 측지 거리(Pairwise Geodesic Distance)를 저장하려면 일반적으로 관측 데이터 개수에 대해 제곱에 비례하는 메모리(Quadratic Memory)가 필요하며, 최단 경로 계산(Shortest-path Computation)과 고유값 분해(Eigenvalue Decomposition)는 상당한 계산 비용(Computational Cost)을 발생시킨다. 랜드마크 아이소맵(Landmark Isomap)과 관련 근사 기법(Approximation Technique)은 선택된 대표 관측 데이터를 사용하여 전역적 관계를 추정함으로써 이러한 계산 및 메모리 요구사항을 감소시킨다.

또 다른 실질적인 문제는 이전에 관측되지 않은 데이터(Unseen Data)를 임베딩하는 과정과 관련된다. 고전적 아이소맵(Classical Isomap)은 명시적인 매개변수 기반 변환(Parametric Transformation)을 학습하기보다 주로 고정된 샘플 집합(Fixed Sample Set)을 대상으로 작동한다. 표본 외 확장(Out-of-sample Extension) 기법은 새로운 관측 데이터와 기존 이웃 그래프 사이의 거리를 추정하여 추가적인 좌표를 생성할 수 있도록 한다. 그러나 새로운 관측 데이터가 샘플링된 다양체(Sampled Manifold)의 외부에 존재하는 경우 신뢰성이 감소할 수 있다.

아이소맵(Isomap)은 컴퓨터 비전(Computer Vision), 로보틱스(Robotics), 생물학적 데이터 분석(Biological Data Analysis), 산업용 센서 모니터링(Industrial Sensor Monitoring) 등 다양한 분야에 적용된다. 서로 다른 관측 시점(Viewpoint)에서 획득된 이미지는 연속적인 자세 관계(Continuous Pose Relationship)를 나타낼 수 있으며, 로봇 센서 관측 데이터(Robotic Sensor Observation)는 근본적인 물리적 상태(Physical State)를 반영할 수 있다. 의미 있는 기하학적 좌표(Geometric Coordinate)를 복원함으로써 아이소맵은 특징 추출(Feature Extraction), 탐색적 분석(Exploratory Analysis), 군집화(Clustering), 복잡한 작동 조건(Operational Condition)의 해석을 지원할 수 있다.

궁극적으로 아이소맵(Isomap)은 미분 기하학(Differential Geometry), 그래프 이론(Graph Theory), 비지도 학습(Unsupervised Learning) 사이의 중요한 연결 관계를 확립한다. 내재적 거리(Intrinsic Distance)를 근사하는 능력은 국소적 관계(Local Relationship)를 통해 전역적 비선형 구조(Global Nonlinear Structure)를 발견할 수 있음을 보여준다. 그럼에도 불구하고 성공적인 적용은 단순한 차원 축소(Dimensionality Reduction) 자체가 아니라 적절한 샘플링(Sampling), 이웃 구성(Neighborhood Construction), 기하학적 가정(Geometric Assumption), 체계적인 평가(Systematic Evaluation)에 의존한다.

## 04.02 LLE

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

국소 선형 임베딩(Locally Linear Embedding, LLE)은 국소적 기하 관계(Local Geometric Relationship)를 보존함으로써 고차원 데이터(High-dimensional Data)의 내재 구조(Intrinsic Structure)를 발견하기 위해 설계된 비선형 차원 축소(Nonlinear Dimensionality Reduction) 알고리즘이다. 전역적 쌍별 거리(Global Pairwise Distance)를 유지하려는 기법과 달리, 국소 선형 임베딩은 각각의 관측 데이터를 인접한 관측 데이터로부터 재구성하고 이러한 재구성 관계(Reconstruction Relationship)를 저차원 공간(Low-dimensional Space)에서 보존하는 데 집중한다.

국소 선형 임베딩(LLE)의 이론적 기반은 다양체 가설(Manifold Hypothesis)이다. 다양체 가설은 고차원 관측 데이터가 저차원 다양체(Low-dimensional Manifold) 위에 존재하거나 그 주변에 분포하는 경우가 많다는 것을 제시한다. 다양체의 전역적 기하 구조(Global Geometry)가 상당한 곡률(Curvature)을 나타내더라도 충분히 작은 이웃 영역(Neighborhood)은 선형 관계(Linear Relationship)를 사용하여 근사할 수 있다. 국소 선형 임베딩은 이러한 국소 선형성(Local Linearity)을 활용하여 다양체에 대한 명시적인 수학적 설명 없이 비선형 구조(Nonlinear Structure)를 복원한다.

국소 선형 임베딩(LLE)의 기본 원리는 각각의 관측 데이터를 최근접 이웃(Nearest Neighbor)의 가중 선형 결합(Weighted Linear Combination)으로 근사하여 표현할 수 있다는 것이다. 이러한 재구성 가중치(Reconstruction Weight)는 관측 데이터 주변의 국소 기하 구조(Local Geometry)에 대한 중요한 특성을 부호화한다. 관측 데이터를 저차원 공간으로 매핑하는 과정에서 동일한 가중치를 보존함으로써 국소 선형 임베딩은 불필요한 차원을 제거하면서 내재적 기하 관계(Intrinsic Geometric Relationship)를 유지하려고 한다.

국소 선형 임베딩 알고리즘(LLE Algorithm)은 이웃 식별(Neighborhood Identification), 재구성 가중치 추정(Reconstruction Weight Estimation), 저차원 임베딩 생성(Low-dimensional Embedding Generation)이라는 세 가지 주요 계산 단계로 구성된다. 첫 번째 단계에서는 국소적으로 관련된 관측 데이터를 식별하고, 두 번째 단계에서는 인접한 관측 데이터가 각각의 샘플을 재구성하는 방식을 결정한다. 마지막 단계에서는 이러한 재구성 관계를 가능한 한 정확하게 보존하는 임베딩 좌표(Embedding Coordinate)를 계산한다.

이웃 식별(Neighborhood Identification)은 일반적으로 K-최근접 이웃 알고리즘(K-Nearest Neighbors Algorithm, KNN)을 사용하여 각각의 샘플과 기하학적으로 가장 가까운 관측 데이터를 결정한다. 유클리드 거리(Euclidean Distance)가 일반적으로 사용되지만, 데이터셋의 특성에 따라 다른 거리 척도(Distance Metric)가 적합할 수 있다. 측정 단위(Measurement Unit)의 차이는 의미 있는 국소 이웃(Local Neighborhood)을 식별하는 과정에서 왜곡을 발생시킬 수 있으므로 특징 스케일링(Feature Scaling)과 정규화(Normalization)가 특히 중요하다.

재구성 가중치 추정(Reconstruction Weight Estimation) 과정에서는 각각의 관측 데이터를 식별된 이웃의 가중 결합(Weighted Combination)을 사용하여 근사한다. 최적화 목적(Optimization Objective)은 원본 관측 데이터와 가중 근사(Weighted Approximation) 사이의 제곱 재구성 오차(Squared Reconstruction Error)를 최소화하는 것이다. 각각의 관측 데이터와 관련된 재구성 가중치의 합은 1이 되도록 제한되며, 이를 통해 결과적으로 생성되는 국소 표현(Local Representation)이 평행 이동 불변성(Translation Invariance)을 유지하도록 한다.

재구성 가중치(Reconstruction Weight)는 최적화 문제가 적절하게 구성된 경우 해당 국소 이웃 영역의 회전(Rotation)과 균일 스케일링(Uniform Scaling)에 대해서도 불변성을 유지한다. 이러한 속성은 국소 선형 임베딩이 관측 데이터의 절대적인 위치(Absolute Position)와 방향(Orientation)에 독립적으로 기하학적 관계(Geometric Relationship)를 포착할 수 있도록 한다. 결과적으로 알고리즘은 개별 특징값(Feature Value)보다 상대적인 구조 정보(Relative Structural Information)를 강조한다.

재구성 가중치(Reconstruction Weight)를 계산하려면 관측 데이터와 인접한 관측 데이터 사이의 차이를 기반으로 국소 공분산 행렬(Local Covariance Matrix)을 구성해야 한다. 인접한 샘플 사이의 상관관계(Correlation)가 매우 높거나 이웃의 개수가 유효 국소 차원(Effective Local Dimensionality)을 초과하면 이러한 행렬은 특이 행렬(Singular Matrix)이 되거나 수치적으로 불안정해질 수 있다. 정규화 기법(Regularization Technique)은 수치적 조건(Numerical Conditioning)을 개선하고 더욱 신뢰할 수 있는 재구성 가중치 추정을 지원한다.

모든 관측 데이터에 대한 재구성 가중치(Reconstruction Weight)를 추정한 후 국소 선형 임베딩(LLE)은 임베딩된 관측 데이터와 가중 이웃 재구성(Weighted Neighborhood Reconstruction) 사이의 차이를 최소화하여 저차원 임베딩(Low-dimensional Embedding)을 생성한다. 이전의 최적화 단계(Optimization Stage)와 달리 재구성 가중치는 고정된 상태로 유지되며, 임베딩 좌표(Embedding Coordinate)가 조정된다. 이러한 정식화(Formulation)는 원본 특징 공간(Original Feature Space)의 국소 기하 관계를 차원 축소된 표현(Reduced Representation)으로 전달한다.

임베딩 최적화 문제(Embedding Optimization Problem)는 재구성 가중치 행렬(Reconstruction Weight Matrix)로부터 구성된 희소 대칭 행렬(Sparse Symmetric Matrix)의 고유값 분해(Eigenvalue Decomposition)를 통해 해결된다. 임베딩 좌표에 대한 제약 조건(Constraint)은 모든 관측 데이터가 하나의 점으로 붕괴하는 자명한 해(Trivial Solution)를 방지한다. 가장 작은 비자명 고유값(Nontrivial Eigenvalue)에 대응하는 고유벡터(Eigenvector)는 원본 국소 재구성 관계를 근사적으로 보존하는 좌표를 제공한다.

최근접 이웃의 개수(Number of Nearest Neighbors)는 국소 선형 임베딩(LLE)에서 가장 영향력이 큰 하이퍼파라미터(Hyperparameter) 중 하나이다. 지나치게 작은 이웃 영역은 불안정한 재구성 가중치 또는 연결이 끊어진 기하 구조(Disconnected Geometric Structure)를 생성할 수 있다. 반대로 지나치게 큰 이웃 영역은 서로 다른 곡률을 가진 다양체 영역의 관측 데이터를 결합함으로써 국소 선형성(Local Linearity)에 대한 가정을 위반할 수 있다. 적절한 이웃 선택(Neighborhood Selection)은 안정성(Stability)과 기하학적 정확도(Geometric Accuracy) 사이의 균형을 유지하는 데 필수적이다.

목표 차원(Target Dimensionality)은 근본적인 다양체를 표현하는 데 사용되는 좌표의 개수를 결정한다. 지나치게 적은 차원을 선택하면 의미 있는 기하학적 관계가 제거될 수 있으며, 지나치게 많은 차원을 선택하면 불필요한 정보와 잡음(Noise)이 유지될 수 있다. 내재 차원 추정(Intrinsic Dimensionality Estimation), 고유값 분석(Eigenvalue Analysis), 후속 작업 성능 평가(Downstream Performance Evaluation)는 적절한 임베딩 차원(Embedding Dimension)을 선택하는 데 도움을 줄 수 있다.

주성분 분석(Principal Component Analysis, PCA)과 비교할 때 국소 선형 임베딩(LLE)은 단일 선형 투영(Linear Projection)을 통해 충분히 표현할 수 없는 비선형 구조(Nonlinear Structure)를 복원할 수 있다. 주성분 분석은 분산(Variance)이 최대화되는 전역적 방향(Global Direction)을 식별하는 반면, 국소 선형 임베딩은 국소 재구성 관계(Local Reconstruction Relationship)를 보존한다. 그러나 관측 데이터가 선형 부분 공간(Linear Subspace)을 근사적으로 따르는 경우 주성분 분석은 일반적으로 더 낮은 계산 복잡도(Computational Complexity)와 더 높은 안정성을 제공한다.

국소 선형 임베딩(LLE)은 다양체 기하 구조(Manifold Geometry)를 처리하는 방식에서도 아이소맵(Isomap)과 차이를 나타낸다. 아이소맵은 이웃 그래프(Neighborhood Graph) 전체의 최단 경로(Shortest Path)를 통해 전역적 측지 거리(Global Geodesic Distance)를 추정하는 반면, 국소 선형 임베딩은 국소적으로 추정된 재구성 가중치를 보존한다. 이러한 차이를 통해 국소 선형 임베딩은 전체 쌍별 측지 거리 행렬(Pairwise Geodesic Distance Matrix)을 명시적으로 구성하지 않아도 되지만, 전역적 기하 구조를 복원하는 능력은 이웃 영역의 품질에 크게 의존한다.

표준 국소 선형 임베딩(Standard LLE)의 여러 확장 기법(Extension)은 잡음(Noise), 샘플링 밀도(Sampling Density), 복잡한 다양체 구조(Complex Manifold Structure)와 관련된 한계점을 해결한다. 수정 국소 선형 임베딩(Modified Locally Linear Embedding, MLLE)은 여러 개의 재구성 가중치 벡터(Reconstruction Weight Vector)를 사용하며, 헤시안 국소 선형 임베딩(Hessian Locally Linear Embedding, HLLE)은 헤시안 기반 추정(Hessian-based Estimation)을 통해 국소 곡률 정보(Local Curvature Information)를 반영한다. 국소 접공간 정렬(Local Tangent Space Alignment, LTSA)은 추정된 국소 접공간(Local Tangent Space)을 정렬하여 전역적 표현(Global Representation)을 재구성한다.

국소 선형 임베딩(LLE)의 실질적인 구현(Practical Implementation)은 사이킷런(Scikit-learn)과 같은 기계 학습 라이브러리(Machine Learning Library)를 통해 수행할 수 있다. 설정 가능한 매개변수(Configurable Parameter)에는 이웃 개수(Number of Neighbors), 목표 차원(Target Dimensionality), 정규화 강도(Regularization Strength), 고유값 해법(Eigenvalue Solver), 임베딩 방식(Embedding Method)이 포함된다. 엔지니어는 수치적 안정성(Numerical Stability), 그래프 연결성(Graph Connectivity), 계산 요구사항(Computational Requirement), 임베딩 품질(Embedding Quality)을 모니터링하면서 서로 다른 매개변수 설정을 체계적으로 비교해야 한다.

국소 선형 임베딩(LLE)의 평가는 결과적으로 생성된 임베딩에 대한 시각적 검토(Visual Inspection)를 넘어서는 정량적 분석(Quantitative Analysis)을 필요로 한다. 재구성 오차(Reconstruction Error), 이웃 관계 보존(Neighborhood Preservation), 신뢰도(Trustworthiness), 연속성(Continuity), 임베딩 안정성(Embedding Stability)은 상호 보완적인 평가 관점(Evaluation Perspective)을 제공한다. 서로 다른 샘플링 조건(Sampling Condition)과 매개변수 설정(Parameter Configuration)에서 생성된 결과를 비교하면 복원된 구조가 원본 데이터셋의 의미 있는 특성을 반영하는지 판단하는 데 도움이 된다.

국소 선형 임베딩(LLE)은 컴퓨터 비전(Computer Vision), 로보틱스(Robotics), 생물학적 데이터 분석(Biological Data Analysis), 산업용 센서 모니터링(Industrial Sensor Monitoring) 분야의 응용을 지원할 수 있다. 고차원 이미지(High-dimensional Image)는 객체 방향(Object Orientation) 또는 조명(Illumination)과 관련된 국소적으로 연속적인 변화를 포함할 수 있으며, 로봇 센서 측정값(Robotic Sensor Measurement)은 제약된 물리적 상태(Constrained Physical State)를 반영할 수 있다. 이러한 내재적 관계를 복원하면 특징 추출(Feature Extraction), 탐색적 분석(Exploratory Analysis), 군집화(Clustering), 상태 표현(State Representation)을 개선할 수 있다.

이러한 장점에도 불구하고 국소 선형 임베딩(LLE)은 측정 잡음(Measurement Noise), 불규칙한 샘플링 밀도(Irregular Sampling Density), 연결이 끊어진 이웃 영역(Disconnected Neighborhood), 부적절한 거리 척도(Inappropriate Distance Metric)에 민감하다. 고전적 정식화(Classical Formulation)는 이전에 관측되지 않은 데이터(Unseen Data)에 대한 명시적인 매개변수 기반 매핑(Parametric Mapping)을 직접 학습하지 않지만, 이웃 기반 확장(Neighborhood-based Extension)을 통해 추가적인 샘플을 처리할 수 있다. 대규모 응용(Large-scale Application)에서는 근사 최근접 이웃 탐색(Approximate Nearest-neighbor Search)과 효율적인 희소 고유값 해법(Sparse Eigensolver)이 필요할 수 있다.

궁극적으로 국소 선형 임베딩(Locally Linear Embedding, LLE)은 국소 선형 관계(Local Linear Relationship)의 보존을 통해 전역적 비선형 표현(Global Nonlinear Representation)이 어떻게 형성될 수 있는지를 보여준다. 이웃 분석(Neighborhood Analysis), 제약 기반 재구성(Constrained Reconstruction), 스펙트럴 최적화(Spectral Optimization)를 결합함으로써 국소 선형 임베딩은 다양체 기하학(Manifold Geometry)과 비지도 표현 학습(Unsupervised Representation Learning) 사이의 중요한 연결 관계를 확립한다. 이러한 기법의 효과는 신뢰할 수 있는 기하학적 가정(Geometric Assumption), 적절한 매개변수 선택(Parameter Selection), 체계적인 검증(Systematic Validation)에 의존한다.

## 04.03 Spectral Embedding

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

스펙트럴 임베딩(Spectral Embedding)은 그래프(Graph)의 스펙트럴 특성(Spectral Property)을 분석하여 고차원 데이터(High-dimensional Data)의 내재 구조(Intrinsic Structure)를 발견하는 비선형 차원 축소(Nonlinear Dimensionality Reduction) 기법이다. 원본 특징(Original Feature)을 직접 변환하는 기존의 투영 기법(Projection Method)과 달리, 스펙트럴 임베딩은 관측 데이터 사이의 관계를 표현하는 그래프를 구성하고 해당 그래프의 고유벡터(Eigenvector)로부터 저차원 좌표(Low-dimensional Coordinate)를 도출한다.

스펙트럴 임베딩(Spectral Embedding)의 이론적 기반은 다양체 가설(Manifold Hypothesis), 스펙트럴 그래프 이론(Spectral Graph Theory), 미분 기하학(Differential Geometry)을 결합한 것이다. 다양체 가설은 고차원 관측 데이터가 저차원 구조(Low-dimensional Structure) 위에 존재하거나 그 주변에 분포하는 경우가 많다는 것을 제시한다. 스펙트럴 그래프 이론은 그래프 내부에 표현된 연결성(Connectivity)과 유사도 관계(Similarity Relationship)를 통해 이러한 구조를 분석하기 위한 수학적 도구(Mathematical Tool)를 제공한다.

스펙트럴 임베딩(Spectral Embedding)의 기본 원리는 높은 국소 유사도(Local Similarity)를 나타내는 관측 데이터가 차원 축소된 표현(Reduced Representation)에서도 서로 가까운 위치를 유지해야 한다는 것이다. 모든 쌍별 거리(Pairwise Distance)를 명시적으로 보존하려는 대신, 알고리즘은 이웃 연결성(Neighborhood Connectivity)을 강조한다. 이러한 접근 방식은 기존의 유클리드 거리(Euclidean Distance)가 전체 데이터셋에 걸친 관계를 충분히 설명하지 못하는 경우에도 비선형 기하 구조(Nonlinear Geometric Structure)를 발견할 수 있도록 한다.

계산 과정(Computational Process)은 각각의 관측 데이터가 하나의 노드(Node)에 대응하는 이웃 그래프(Neighborhood Graph)를 구성하는 것에서 시작된다. 노드 사이의 연결 관계는 근접성(Proximity) 또는 유사도(Similarity)에 따라 형성되며, 일반적으로 K-최근접 이웃 알고리즘(K-Nearest Neighbors Algorithm, KNN)이나 사전에 정의된 거리 임계값(Distance Threshold)을 사용한다. 결과적으로 생성된 그래프는 원본 고차원 관측 데이터의 근본적인 국소 기하 관계(Local Geometric Relationship)에 대한 이산적 표현(Discrete Representation)을 제공한다.

각각의 그래프 간선(Graph Edge)에는 연결된 관측 데이터 사이의 유사도(Similarity)를 나타내는 가중치(Weight)가 할당된다. 이진 인접 가중치(Binary Adjacency Weight)는 이웃 포함 관계(Neighborhood Membership)에 대한 단순한 표현을 제공하는 반면, 가우시안 커널 함수(Gaussian Kernel Function)는 거리에 따라 연속적으로 변화하는 가중치를 할당한다. 가우시안 가중치 부여(Gaussian Weighting)는 밀접하게 관련된 관측 데이터가 임베딩(Embedding)에 더 강한 영향을 미치도록 하면서 상대적으로 멀리 떨어진 이웃의 기여도를 감소시킨다.

관측 데이터 사이의 가중 관계(Weighted Relationship)는 친화도 행렬(Affinity Matrix) 또는 유사도 행렬(Similarity Matrix)이라고 알려진 행렬로 구성된다. 각각의 행렬 원소(Matrix Element)는 대응하는 두 노드 사이의 연결 강도(Connection Strength)를 나타낸다. 최근접 이웃 관계(Nearest-neighbor Relationship)를 사용하여 이웃 그래프를 구성하는 경우 친화도 행렬은 일반적으로 희소 행렬(Sparse Matrix)의 형태를 가지며, 완전 연결 유사도 표현(Fully Connected Similarity Representation)보다 효율적인 저장(Storage)과 계산(Computation)을 가능하게 한다.

차수 행렬(Degree Matrix)은 각각의 대각 원소(Diagonal Element)가 해당 노드와 관련된 간선 가중치(Edge Weight)의 합을 나타내는 대각 행렬(Diagonal Matrix)이다. 차수 행렬과 친화도 행렬(Affinity Matrix)을 결합하면 스펙트럴 그래프 이론(Spectral Graph Theory)의 기본적인 수학적 연산자(Mathematical Operator)인 그래프 라플라시안(Graph Laplacian)이 생성된다. 그래프 라플라시안은 정보와 기하학적 관계(Geometric Relationship)가 그래프 구조(Graph Structure)를 통해 전파되는 방식을 특성화한다.

그래프 라플라시안(Graph Laplacian)에는 비정규화 라플라시안(Unnormalized Laplacian), 대칭 정규화 라플라시안(Symmetric Normalized Laplacian), 무작위 보행 정규화 라플라시안(Random-walk Normalized Laplacian) 등 여러 가지 정식화(Formulation)가 일반적으로 사용된다. 이러한 정식화는 노드 연결성(Node Connectivity)의 변화를 고려하는 방식에서 차이를 나타낸다. 정규화(Normalization)는 높은 연결성을 가진 영역의 영향력을 감소시킬 수 있으며, 데이터셋의 샘플링 밀도(Sampling Density)가 상당한 변화를 나타내는 경우 표현 품질(Representation Quality)을 향상시킬 수 있다.

라플라시안 고유맵(Laplacian Eigenmaps)은 스펙트럴 임베딩(Spectral Embedding)의 고전적인 정식화(Classical Formulation)를 나타낸다. 최적화 목적(Optimization Objective)은 차원 축소된 공간에서 연결된 관측 데이터 사이의 가중 제곱 거리(Weighted Squared Distance)를 최소화하는 것이다. 강하게 연결된 관측 데이터는 서로 가까운 위치를 유지하도록 유도되며, 적절한 수학적 제약 조건(Mathematical Constraint)은 모든 임베딩 좌표(Embedding Coordinate)가 하나의 점으로 붕괴하는 현상을 방지한다. 이러한 정식화는 국소 그래프 관계(Local Graph Relationship)를 직접적으로 보존한다.

임베딩 최적화 문제(Embedding Optimization Problem)는 그래프 라플라시안(Graph Laplacian)과 정식화 방식에 따른 차수 행렬(Degree Matrix)을 포함하는 고유값 문제(Eigenvalue Problem)로 표현할 수 있다. 가장 작은 비자명 고유값(Nontrivial Eigenvalue)에 대응하는 고유벡터(Eigenvector)는 차원 축소된 표현을 구성하는 좌표를 제공한다. 연결 그래프(Connected Graph)와 관련된 자명한 상수 고유벡터(Trivial Constant Eigenvector)는 관측 데이터 사이의 차이에 대한 의미 있는 정보를 포함하지 않으므로 제외된다.

그래프 라플라시안(Graph Laplacian)의 스펙트럴 특성(Spectral Property)은 근본적인 데이터 구조(Underlying Data Structure)에 대한 중요한 정보를 제공한다. 0에 가까운 고유값(Eigenvalue)은 연결성이 약한 영역(Weakly Connected Region)이나 잠재적인 군집 경계(Cluster Boundary)를 나타낼 수 있으며, 이에 대응하는 고유벡터는 그래프 전체에서 서서히 변화하는 패턴(Slowly Varying Pattern)을 설명한다. 연결이 끊어진 그래프(Disconnected Graph)에서는 여러 개의 영 고유값(Zero Eigenvalue)이 발생하며, 이는 원본 이웃 구조 내부에 분리된 연결 구성 요소(Connected Component)가 존재한다는 것을 반영한다.

스펙트럴 임베딩(Spectral Embedding)은 스펙트럴 군집화(Spectral Clustering)와 밀접한 관련이 있지만, 주요 목적에서는 차이를 나타낸다. 스펙트럴 임베딩은 그래프 관계(Graph Relationship)를 보존하는 연속적인 저차원 좌표(Continuous Low-dimensional Coordinate)를 생성하는 반면, 스펙트럴 군집화는 스펙트럴 표현(Spectral Representation)을 사용하여 관측 데이터의 이산적인 그룹(Discrete Group)을 식별한다. 이후 K-평균(K-means)과 같은 군집화 알고리즘(Clustering Algorithm)을 임베딩에 적용하여 복잡한 비선형 군집 구조(Nonlinear Cluster Structure)를 발견할 수 있다.

아이소맵(Isomap)과 비교할 때 스펙트럴 임베딩(Spectral Embedding)은 모든 관측 데이터 쌍 사이의 전역적 측지 거리(Global Geodesic Distance)를 명시적으로 계산하지 않아도 된다. 아이소맵은 전역적 거리 보존(Global Distance Preservation)을 강조하는 반면, 스펙트럴 임베딩은 국소 유사도(Local Similarity)와 그래프 연결성(Graph Connectivity)에 집중한다. 국소 선형 임베딩(Locally Linear Embedding, LLE)과 비교하면, 스펙트럴 임베딩은 국소 재구성 가중치(Local Reconstruction Weight) 대신 그래프 라플라시안 연산자(Graph Laplacian Operator)를 사용하여 근본적인 다양체 기하 구조(Manifold Geometry)를 특성화한다.

스펙트럴 임베딩(Spectral Embedding)의 효과는 이웃 크기(Neighborhood Size), 친화도 구성(Affinity Construction), 거리 척도(Distance Metric), 목표 차원(Target Dimensionality)에 크게 의존한다. 작은 이웃 영역은 연결이 끊어진 구성 요소(Disconnected Component)를 생성할 수 있는 반면, 큰 이웃 영역은 다양체의 서로 관련 없는 영역 사이에 잘못된 연결 관계를 형성할 수 있다. 가우시안 커널 대역폭(Gaussian Kernel Bandwidth) 또한 국소 관계의 상대적인 중요도와 측정 잡음(Measurement Noise)에 대한 표현의 민감도(Sensitivity)에 영향을 미친다.

스펙트럴 임베딩(Spectral Embedding)의 실질적인 구현(Practical Implementation)은 사이킷런(Scikit-learn)과 같은 기계 학습 라이브러리(Machine Learning Library)를 통해 수행할 수 있다. 엔지니어는 임베딩 차원 개수(Number of Embedding Dimensions), 친화도 구성 방식(Affinity Construction Method), 이웃 크기(Neighborhood Size), 가우시안 커널 계수(Gaussian Kernel Coefficient), 고유값 해법(Eigenvalue Solver)을 설정할 수 있다. 특징 스케일링(Feature Scaling), 그래프 연결성 분석(Graph Connectivity Analysis), 재현 가능한 매개변수 설정(Reproducible Parameter Configuration)은 신뢰할 수 있는 구현 작업 흐름(Implementation Workflow)의 중요한 구성 요소이다.

대규모 데이터셋에서는 그래프 구성(Graph Construction)과 고유값 분해(Eigenvalue Decomposition)에 상당한 비용이 발생할 수 있으므로 계산 확장성(Computational Scalability)은 중요한 고려 사항이다. 완전 연결 친화도 행렬(Fully Connected Affinity Matrix)은 데이터 개수의 제곱에 비례하는 저장 공간(Quadratic Storage)을 필요로 하는 반면, 희소 이웃 그래프(Sparse Neighborhood Graph)는 메모리 요구사항(Memory Requirement)을 상당히 감소시킨다. 근사 최근접 이웃 탐색(Approximate Nearest-neighbor Search), 반복적 고유값 해법(Iterative Eigensolver), 랜드마크 기반 근사(Landmark-based Approximation)는 계산 효율성(Computational Efficiency)을 더욱 향상시킬 수 있다.

스펙트럴 임베딩(Spectral Embedding)을 평가하려면 이웃 관계 보존(Neighborhood Preservation), 신뢰도(Trustworthiness), 연속성(Continuity), 그래프 연결성(Graph Connectivity), 임베딩 안정성(Embedding Stability)에 대한 정량적 분석(Quantitative Analysis)이 필요하다. 후속 군집화(Downstream Clustering) 또는 분류 성능(Classification Performance)은 표현 품질(Representation Quality)에 대한 추가적인 근거를 제공할 수 있다. 알고리즘은 전역적 거리 보존(Global Distance Preservation)을 보장하지 않으므로 임베딩 공간에서 서로 멀리 떨어진 관측 데이터 사이의 거리는 신중하게 해석해야 한다.

고전적 스펙트럴 임베딩(Classical Spectral Embedding)은 주로 원본 그래프에 포함된 관측 데이터에 대한 좌표를 생성하며, 이전에 관측되지 않은 샘플(Unseen Sample)에 대한 명시적인 변환(Explicit Transformation)을 직접 학습하지 않는다. 니스트롬 방법(Nyström Method)을 포함한 표본 외 확장 기법(Out-of-sample Extension Technique)은 새로운 관측 데이터에 대한 임베딩 좌표(Embedding Coordinate)를 근사할 수 있다. 이러한 기법의 신뢰성(Reliability)은 원본 그래프의 품질과 새로운 샘플 및 기존 다양체 영역(Manifold Region) 사이의 관계에 의존한다.

스펙트럴 임베딩(Spectral Embedding)은 컴퓨터 비전(Computer Vision), 로보틱스(Robotics), 생물학적 데이터 분석(Biological Data Analysis), 산업 모니터링(Industrial Monitoring), 네트워크 분석(Network Analysis) 분야의 응용을 지원한다. 시각적 관측 데이터(Visual Observation) 사이의 연속적인 전환(Continuous Transition)을 발견하고, 서로 관련된 센서 작동 조건(Sensor Operating Condition)을 식별하며, 복잡한 데이터셋 내부의 구조적 패턴(Structural Pattern)을 발견할 수 있다. 그래프 기반 정식화(Graph-based Formulation)는 의미 있는 관계를 독립적인 특징 분석(Independent Feature Analysis)으로 충분히 표현할 수 없는 경우 특히 유용하다.

궁극적으로 스펙트럴 임베딩(Spectral Embedding)은 다양체 학습(Manifold Learning), 그래프 기반 표현(Graph-based Representation), 스펙트럴 최적화(Spectral Optimization) 사이의 연결 관계를 확립한다. 국소 유사도 관계(Local Similarity Relationship)를 저차원 좌표(Low-dimensional Coordinate)로 변환함으로써 숨겨진 비선형 구조(Hidden Nonlinear Structure)를 발견하기 위한 강력한 프레임워크(Framework)를 제공한다. 성공적인 적용을 위해서는 적절한 그래프 구성(Graph Construction), 신뢰할 수 있는 유사도 추정(Similarity Estimation), 효율적인 수치 계산(Numerical Computation), 결과적으로 생성된 표현에 대한 체계적인 검증(Systematic Validation)이 필요하다.

## 04.04 Graph Based Methods

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

그래프 기반 기법(Graph-based Methods)은 관측 데이터 사이의 관계를 통해 데이터를 표현하는 비선형 차원 축소(Nonlinear Dimensionality Reduction) 및 다양체 학습(Manifold Learning) 기법의 중요한 범주를 구성한다. 이러한 기법은 개별 샘플을 독립적인 특징 벡터(Independent Feature Vector)로 처리하는 대신, 고차원 데이터셋(High-dimensional Dataset) 내부의 국소 유사도(Local Similarity), 연결성 패턴(Connectivity Pattern), 내재적 기하 구조(Intrinsic Geometric Structure)를 포착하는 그래프(Graph)를 구성한다.

그래프 기반 다양체 학습(Graph-based Manifold Learning)의 이론적 기반은 그래프 이론(Graph Theory), 미분 기하학(Differential Geometry), 스펙트럴 분석(Spectral Analysis), 다양체 가설(Manifold Hypothesis)을 결합한 것이다. 고차원 관측 데이터는 저차원 다양체(Low-dimensional Manifold) 위에 존재하거나 그 주변에 분포한다고 가정하며, 이러한 다양체의 기하학적 특성(Geometric Property)은 이산 그래프(Discrete Graph)를 통해 근사할 수 있다. 관측 데이터 사이의 국소 연결 관계(Local Connection)는 더욱 복잡한 전역적 구조(Global Structure)를 복원하기 위한 기반을 제공한다.

그래프 구성(Graph Construction)은 각각의 관측 데이터를 노드(Node)로 표현하고 사전에 정의된 유사도 기준(Similarity Criterion)에 따라 관측 데이터 사이에 간선(Edge)을 형성하는 과정에서 시작된다. 이러한 연결 관계는 개별 특징값(Feature Value)만으로는 명확하게 파악하기 어려운 관계를 설명한다. 결과적으로 생성된 그래프는 기존 데이터셋을 관계형 구조(Relational Structure)로 변환하여 차원 축소(Dimensionality Reduction), 군집화(Clustering), 표현 학습(Representation Learning), 탐색적 분석(Exploratory Analysis)을 지원할 수 있다.

K-최근접 이웃 그래프(K-Nearest Neighbors Graph, KNN Graph)는 다양체 학습(Manifold Learning)에서 가장 널리 사용되는 그래프 구성 기법(Graph Construction Method) 중 하나이다. 각각의 관측 데이터는 선택된 거리 척도(Distance Metric)에 따라 사전에 정의된 개수의 인접 관측 데이터와 연결된다. 대안적인 접근 방식에는 반경 기반 그래프(Radius-based Graph)와 상호 최근접 이웃 그래프(Mutual Nearest-neighbor Graph)가 있으며, 이러한 기법은 그래프 연결성(Graph Connectivity), 계산 효율성(Computational Efficiency), 기하학적 정확도(Geometric Accuracy) 사이에서 서로 다른 절충 관계(Trade-off)를 제공한다.

간선 가중치 부여(Edge Weighting)는 연결된 관측 데이터 사이의 관계에 대한 상대적 중요도를 결정한다. 이진 가중치(Binary Weight)는 연결 관계의 존재 여부를 나타내는 반면, 연속 가중치(Continuous Weight)는 거리 기반 함수(Distance-based Function)를 사용하여 유사도(Similarity)를 정량화한다. 가우시안 커널(Gaussian Kernel)은 가까운 관측 데이터에 더 높은 가중치를 할당하고 멀리 떨어진 관측 데이터에는 점진적으로 낮은 가중치를 할당하기 때문에 자주 사용되며, 이를 통해 국소 기하 관계(Local Geometric Relationship)를 강조한다.

인접 행렬(Adjacency Matrix)은 그래프 연결성(Graph Connectivity)에 대한 수학적 표현(Mathematical Representation)을 제공하며, 각각의 행렬 원소(Matrix Element)는 두 노드 사이의 연결 존재 여부 또는 연결 강도(Connection Strength)를 나타낸다. 차수 행렬(Degree Matrix)은 각각의 노드와 관련된 전체 연결 가중치(Connection Weight)를 요약한다. 이러한 행렬은 그래프 라플라시안(Graph Laplacian), 스펙트럴 분해(Spectral Decomposition), 무작위 보행(Random Walk), 기타 그래프 기반 학습 연산(Graph-based Learning Operation)을 위한 계산 기반(Computational Foundation)을 확립한다.

그래프 라플라시안(Graph Laplacian)은 그래프 전체에 걸친 구조적 관계(Structural Relationship)와 변화를 특성화하는 기본적인 연산자(Operator)이다. 그래프 라플라시안의 고유값(Eigenvalue)과 고유벡터(Eigenvector)는 연결성(Connectivity), 평활성(Smoothness), 잠재적인 군집 경계(Cluster Boundary)와 관련된 중요한 특성을 나타낸다. 적절한 샘플링(Sampling) 및 정규화(Normalization) 조건에서 그래프 라플라시안은 연속 다양체(Continuous Manifold) 위에 정의된 미분 연산자(Differential Operator)를 근사할 수 있으며, 이를 통해 이산 데이터(Discrete Data)와 연속 기하학(Continuous Geometry)을 연결한다.

아이소맵(Isomap)은 최단 경로 계산(Shortest-path Computation)을 통해 전역적 다양체 기하 구조(Global Manifold Geometry)를 추정하는 그래프 기반 접근 방식(Graph-based Approach)을 나타낸다. 인접한 관측 데이터를 연결하고 그래프 간선(Graph Edge)을 따라 거리를 누적함으로써 아이소맵은 샘플 사이의 측지 거리(Geodesic Distance)를 근사한다. 이후 고전적 다차원 척도법(Classical Multidimensional Scaling, MDS)은 이러한 추정 거리를 내재적 기하 관계(Intrinsic Geometric Relationship)를 보존하도록 설계된 저차원 좌표(Low-dimensional Coordinate)로 변환한다.

국소 선형 임베딩(Locally Linear Embedding, LLE)은 가중 선형 결합(Weighted Linear Combination)을 통해 각각의 샘플을 재구성할 수 있는 관측 데이터를 식별하기 위해 이웃 그래프(Neighborhood Graph)를 사용한다. 이러한 재구성 가중치(Reconstruction Weight)는 국소 기하 정보(Local Geometric Information)를 부호화하며, 임베딩 최적화(Embedding Optimization) 과정에서 고정된 상태로 유지된다. 결과적으로 생성된 저차원 표현(Low-dimensional Representation)은 전역적 쌍별 거리(Global Pairwise Distance)를 명시적으로 유지하는 대신 국소 재구성 관계(Local Reconstruction Relationship)를 보존하려고 한다.

스펙트럴 임베딩(Spectral Embedding)은 그래프 라플라시안 연산자(Graph Laplacian Operator)로부터 도출된 고유벡터(Eigenvector)를 활용하여 저차원 표현(Low-dimensional Representation)을 생성한다. 강하게 연결된 관측 데이터는 임베딩 공간(Embedding Space)에서 서로 가까운 위치를 유지하도록 유도되며, 상대적으로 약한 연결 관계는 더 적은 영향력을 행사한다. 이러한 정식화(Formulation)는 비선형 구조(Nonlinear Structure)를 발견하고 다양체 기하학(Manifold Geometry)과 스펙트럴 그래프 특성(Spectral Graph Property) 사이의 관계를 식별하기 위한 효과적인 메커니즘(Mechanism)을 제공한다.

확산 맵(Diffusion Maps)은 가중 그래프(Weighted Graph) 전체에서 발생하는 무작위 보행 과정(Random-walk Process)을 분석함으로써 그래프 기반 다양체 학습(Graph-based Manifold Learning)을 확장한다. 전이 확률(Transition Probability)은 여러 단계에 걸쳐 연결된 관측 데이터 사이에서 정보가 이동하는 방식을 설명한다. 확산 거리(Diffusion Distance)는 여러 가능한 경로를 통해 관계를 포착하므로 개별 최단 경로(Shortest Path)에만 의존하는 기법보다 고립된 연결 관계(Isolated Connection)와 국소 잡음(Local Noise)에 대해 더 높은 강건성(Robustness)을 제공할 수 있다.

균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)은 국소적으로 조정된 유사도 관계(Locally Adapted Similarity Relationship)를 사용하여 가중 이웃 그래프(Weighted Neighborhood Graph)를 구성한다. 이에 대응하는 저차원 그래프(Low-dimensional Graph)는 교차 엔트로피 목적 함수(Cross-entropy Objective)를 통해 이러한 관계를 보존하도록 최적화된다. UMAP은 다양체 학습(Manifold Learning)과 효율적인 수치 최적화(Numerical Optimization)를 결합하므로 대규모 데이터셋(Large-scale Dataset)의 시각화(Visualization) 및 탐색적 분석(Exploratory Analysis)에 특히 유용하다.

그래프 품질(Graph Quality)은 그래프 기반 다양체 학습(Graph-based Manifold Learning)의 효과에 상당한 영향을 미친다. 불충분한 이웃 연결성(Neighborhood Connectivity)은 연속적인 구조(Continuous Structure)를 여러 부분으로 분리할 수 있는 반면, 과도한 연결성(Excessive Connectivity)은 서로 관련 없는 다양체 영역(Manifold Region) 사이에 인위적인 지름길(Artificial Shortcut)을 생성할 수 있다. 특징 정규화(Feature Normalization), 거리 척도 선택(Distance Metric Selection), 적응형 이웃 구성(Adaptive Neighborhood Construction), 그래프 연결성 분석(Graph Connectivity Analysis)은 결과적으로 생성되는 기하학적 표현(Geometric Representation)의 신뢰성을 향상시키는 데 도움이 된다.

관측 데이터의 개수가 증가함에 따라 계산 확장성(Computational Scalability)은 더욱 중요해진다. 완전 연결 그래프(Fully Connected Graph)는 일반적으로 데이터 개수의 제곱에 비례하는 메모리(Quadratic Memory)를 필요로 하는 반면, 희소 이웃 그래프(Sparse Neighborhood Graph)는 저장 공간 요구사항(Storage Requirement)을 상당히 감소시킨다. 근사 최근접 이웃 탐색(Approximate Nearest-neighbor Search), 희소 행렬 연산(Sparse Matrix Operation), 반복적 고유값 해법(Iterative Eigensolver), 랜드마크 기반 근사(Landmark-based Approximation)는 그래프 기반 기법이 더욱 크고 복잡한 데이터셋을 처리할 수 있도록 한다.

그래프 기반 표현(Graph-based Representation)을 평가하려면 이웃 관계 보존(Neighborhood Preservation), 신뢰도(Trustworthiness), 연속성(Continuity), 그래프 연결성(Graph Connectivity), 임베딩 안정성(Embedding Stability)을 검토해야 한다. 후속 군집화(Downstream Clustering) 또는 분류 작업(Classification Task)을 통한 추가적인 검증(Validation)은 학습된 표현(Learned Representation)이 의미 있는 정보를 포함하는지 판단하는 데 도움이 된다. 단순한 시각적 분리(Visual Separation)만으로는 원본 다양체 구조(Original Manifold Structure)가 정확하게 복원되었다는 것을 반드시 입증할 수 있는 것은 아니다.

그래프 기반 기법(Graph-based Methods)은 컴퓨터 비전(Computer Vision), 로보틱스(Robotics), 생물학적 데이터 분석(Biological Data Analysis), 산업 모니터링(Industrial Monitoring), 복잡 네트워크 분석(Complex Network Analysis) 분야의 응용을 지원한다. 이미지(Image), 센서 측정값(Sensor Measurement), 물리적 상태(Physical State), 작동 조건(Operational Condition) 사이의 관계는 기존 특징 분석(Conventional Feature Analysis)이 간과할 수 있는 숨겨진 구조(Hidden Structure)를 발견할 수 있도록 한다. 결과적으로 그래프 기반 표현은 이상 탐지(Anomaly Detection), 상태 추정(State Estimation), 지능형 의사결정(Intelligent Decision-making)을 지원할 수 있다.

궁극적으로 그래프 기반 다양체 학습(Graph-based Manifold Learning)은 관측 데이터 사이의 관계를 통해 비선형 구조(Nonlinear Structure)를 발견하기 위한 통합 프레임워크(Unified Framework)를 제공한다. 이웃 구성(Neighborhood Construction), 유사도 추정(Similarity Estimation), 그래프 연산자(Graph Operator), 수치 최적화(Numerical Optimization)를 통합함으로써 이러한 기법은 국소 정보(Local Information)와 전역적 표현 학습(Global Representation Learning)을 연결한다. 이러한 기법의 효과는 적절한 기하학적 가정(Geometric Assumption), 신뢰할 수 있는 그래프 구성(Graph Construction), 계산 효율성(Computational Efficiency), 체계적인 검증(Systematic Validation)에 의존한다.

## 04.05 Manifold vs Deep Learning

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

다양체 학습(Manifold Learning)과 딥러닝(Deep Learning)은 복잡한 고차원 데이터(High-dimensional Data) 내부에서 의미 있는 표현(Meaningful Representation)을 발견하기 위한 두 가지 상호 보완적인 접근 방식이다. 다양체 학습은 주로 관측 데이터 사이의 관계를 보존함으로써 내재적 기하 구조(Intrinsic Geometric Structure)를 복원하는 데 집중하는 반면, 딥러닝은 학습 가능한 비선형 변환(Trainable Nonlinear Transformation)의 여러 계층을 통해 계층적 표현(Hierarchical Representation)을 구성한다.

이러한 접근 방식 사이의 이론적 관계(Theoretical Relationship)는 고차원 관측 데이터가 저차원 구조(Low-dimensional Structure) 주변에 집중적으로 분포하는 경우가 많다는 다양체 가설(Manifold Hypothesis)에서 비롯된다. 다양체 학습(Manifold Learning)은 이러한 구조를 명시적으로 복원하려고 하는 반면, 심층 신경망(Deep Neural Network)은 적절한 아키텍처(Architecture)와 학습 목적(Training Objective)을 통해 근본적인 변동 요인(Factor of Variation)을 포착하는 표현을 암묵적으로 학습할 수 있다.

아이소맵(Isomap), 국소 선형 임베딩(Locally Linear Embedding, LLE), 스펙트럴 임베딩(Spectral Embedding), 확산 맵(Diffusion Maps)을 포함하는 고전적 다양체 학습 알고리즘(Classical Manifold Learning Algorithm)은 관측 데이터 사이의 기하학적 관계(Geometric Relationship)에 의존한다. 이러한 알고리즘은 이웃 그래프(Neighborhood Graph)를 구성하고, 내재적 거리(Intrinsic Distance)를 추정하며, 국소 재구성 관계(Local Reconstruction Relationship)를 보존하거나 스펙트럴 특성(Spectral Property)을 분석하여 대규모 신경망 학습(Neural Network Training) 없이 저차원 표현(Low-dimensional Representation)을 생성한다.

딥러닝(Deep Learning)은 입력 데이터를 점진적으로 더욱 추상적인 특징(Abstract Feature)으로 변환하는 상호 연결된 계산 계층(Computational Layer)을 통해 표현 학습(Representation Learning)에 접근한다. 초기 계층(Early Layer)은 기본적인 패턴(Elementary Pattern)을 포착하는 경우가 많으며, 더 깊은 계층(Deeper Layer)은 더욱 복잡한 구조적 관계(Structural Relationship)와 의미론적 관계(Semantic Relationship)를 표현할 수 있다. 이러한 표현은 원본 기하학적 관계의 보존에만 집중하는 것이 아니라 특정 학습 목적(Learning Objective)에 따라 최적화된다.

다양체 학습(Manifold Learning)과 딥러닝(Deep Learning) 사이의 근본적인 차이점은 매핑 함수(Mapping Function)의 구성과 관련된다. 고전적 다양체 학습 기법(Classical Manifold Learning Method)은 명시적인 매개변수 기반 변환(Parametric Transformation)을 직접 학습하지 않고 고정된 관측 데이터 집합(Fixed Observation Set)에 대한 임베딩(Embedding)을 생성하는 경우가 많다. 심층 신경망(Deep Neural Network)은 효율적인 순전파(Forward Propagation)를 통해 이전에 관측되지 않은 데이터(Unseen Data)를 변환할 수 있는 매개변수화된 함수(Parameterized Function)를 학습한다.

이러한 접근 방식에서 사용되는 최적화 목적(Optimization Objective) 역시 상당한 차이를 나타낸다. 다양체 학습(Manifold Learning)은 일반적으로 이웃 관계 보존(Neighborhood Preservation), 측지 거리 근사(Geodesic Distance Approximation), 국소 재구성(Local Reconstruction), 그래프 평활성(Graph Smoothness)을 강조한다. 딥러닝(Deep Learning)은 의도된 응용 분야에 따라 재구성 정확도(Reconstruction Accuracy), 분류 성능(Classification Performance), 대조적 유사도(Contrastive Similarity), 예측 일관성(Predictive Consistency), 확률적 목적 함수(Probabilistic Objective) 등을 최적화할 수 있다.

오토인코더(Autoencoder)는 다양체 학습(Manifold Learning)과 딥러닝(Deep Learning) 사이의 중요한 연결 관계를 제공한다. 오토인코더는 입력 관측 데이터를 잠재 표현(Latent Representation)으로 압축하는 인코더(Encoder)와 원본 관측 데이터를 재구성하는 디코더(Decoder)로 구성된다. 적절한 제약 조건(Constraint)이 적용되면 잠재 공간(Latent Space)은 의미 있는 저차원 구조(Low-dimensional Structure)를 포착할 수 있지만, 재구성 정확도(Reconstruction Accuracy)만으로 기하학적 관계 보존(Geometric Preservation)이 보장되는 것은 아니다.

변분 오토인코더(Variational Autoencoder, VAE)는 확률적 잠재 표현(Probabilistic Latent Representation)을 도입하고 해당 분포(Distribution)를 정규화함으로써 기존 오토인코더(Conventional Autoencoder)를 확장한다. 이러한 정식화(Formulation)는 샘플링(Sampling), 보간(Interpolation), 생성 모델링(Generative Modeling)을 지원하는 구조화된 잠재 공간(Structured Latent Space)의 형성을 유도한다. 고전적 다양체 학습(Classical Manifold Learning)과 달리 변분 오토인코더는 학습 데이터 분포(Training Distribution)와 유사한 새로운 관측 데이터를 생성할 수 있는 확률적 매핑(Probabilistic Mapping)을 학습한다.

대조 학습(Contrastive Learning)은 기하학적 표현 학습(Geometric Representation Learning)과 심층 신경망(Deep Neural Network) 사이의 또 다른 연결 관계를 제공한다. 서로 관련된 관측 데이터가 잠재 공간(Latent Space)에서 가까운 위치를 차지하도록 유도하면서 선택된 관련 없는 관측 데이터를 분리함으로써 대조 학습 목적 함수(Contrastive Objective)는 학습된 유사도 관계(Learned Similarity Relationship)에 따라 표현을 조직화한다. 이러한 관계는 원본 유클리드 거리(Euclidean Distance)보다 의미론적 정보(Semantic Information)를 반영할 수 있다.

심층 다양체 학습(Deep Manifold Learning)은 기하학적 제약 조건(Geometric Constraint)을 신경망 학습(Neural Network Training)에 직접 통합한다. 그래프 라플라시안 정규화(Graph Laplacian Regularization), 이웃 관계 보존 손실(Neighborhood Preservation Loss), 측지 거리 제약 조건(Geodesic Distance Constraint)은 신경망 표현(Neural Representation)이 데이터의 내재 구조(Intrinsic Data Structure)를 유지하도록 유도할 수 있다. 이러한 하이브리드 접근 방식(Hybrid Approach)은 고전적 다양체 학습의 기하학적 원리(Geometric Principle)와 심층 신경망의 표현 능력(Expressive Capacity) 및 일반화 잠재력(Generalization Potential)을 결합한다.

계산 확장성(Computational Scalability)은 두 접근 방식 사이의 중요한 실질적 차이점을 나타낸다. 고전적 다양체 학습(Classical Manifold Learning)은 높은 계산 비용을 요구하는 최근접 이웃 탐색(Nearest-neighbor Search), 쌍별 거리 계산(Pairwise Distance Computation), 고유값 분해(Eigenvalue Decomposition)를 필요로 할 수 있다. 딥러닝(Deep Learning)은 학습 과정에서 상당한 계산 자원(Computational Resource)을 필요로 하지만, 학습된 신경망(Trained Neural Network)은 전체 데이터셋을 재구성하지 않고 병렬화된 추론(Parallelized Inference)을 통해 새로운 관측 데이터를 효율적으로 처리할 수 있다.

데이터 요구사항(Data Requirement) 역시 적절한 학습 접근 방식(Learning Approach)을 선택하는 데 영향을 미친다. 고전적 다양체 학습(Classical Manifold Learning)은 샘플링(Sampling)이 근본적인 기하 구조(Underlying Geometry)를 충분하게 포착하는 경우 상대적으로 작은 데이터셋에서도 의미 있는 표현을 제공할 수 있다. 딥러닝(Deep Learning)은 일반적으로 더욱 크고 다양한 데이터셋으로부터 이점을 얻지만, 전이 학습(Transfer Learning), 자기지도 학습(Self-supervised Learning), 사전 학습 모델(Pretrained Model)을 통해 학습 데이터 요구사항을 감소시킬 수 있다.

해석 가능성(Interpretability)은 표현(Representation)과 학습 목적(Learning Objective)에 따라 차이를 나타낸다. 고전적 다양체 학습(Classical Manifold Learning)은 관측 데이터 사이의 관계가 임베딩 좌표(Embedding Coordinate)에 영향을 미치는 방식을 설명하는 명시적인 기하학적 원리(Geometric Principle)를 제공한다. 딥러닝 표현(Deep Learning Representation)은 더욱 풍부한 의미론적 정보(Semantic Information)를 포착할 수 있지만, 수많은 학습 가능한 매개변수(Trainable Parameter) 사이의 복잡한 상호작용(Complex Interaction)으로 인해 내부 변환(Internal Transformation)을 해석하기 어려울 수 있다.

실질적인 응용 분야(Practical Application)에서 다양체 학습(Manifold Learning)은 탐색적 데이터 분석(Exploratory Data Analysis), 시각화(Visualization), 내재 차원 추정(Intrinsic Dimensionality Estimation), 연속적인 물리적 상태(Continuous Physical State)에 대한 분석을 지원한다. 딥러닝(Deep Learning)은 인지(Perception), 예측(Prediction), 생성(Generation), 자율 의사결정(Autonomous Decision-making)을 위한 더욱 광범위한 기능을 제공한다. 두 접근 방식을 결합하면 컴퓨터 비전(Computer Vision), 로보틱스(Robotics), 산업 모니터링 시스템(Industrial Monitoring System)에서 표현 품질(Representation Quality)을 향상시킬 수 있다.

이러한 접근 방식을 평가하려면 기하학적 관계 보존(Geometric Preservation)과 후속 작업 성능(Downstream Performance)을 모두 고려해야 한다. 이웃 일관성(Neighborhood Consistency), 신뢰도(Trustworthiness), 연속성(Continuity), 임베딩 안정성(Embedding Stability)은 다양체 표현(Manifold Representation)을 평가하는 데 도움이 되는 반면, 재구성 정확도(Reconstruction Accuracy), 일반화(Generalization), 강건성(Robustness), 작업별 평가 지표(Task-specific Metric)는 심층 표현(Deep Representation)을 평가하는 데 사용된다. 하이브리드 시스템(Hybrid System)은 기하학적 평가 기준(Geometric Evaluation Criterion)과 기능적 평가 기준(Functional Evaluation Criterion)을 결합함으로써 이점을 얻을 수 있다.

궁극적으로 다양체 학습(Manifold Learning)과 딥러닝(Deep Learning)은 경쟁적인 패러다임(Competing Paradigm)이 아니라 상호 보완적인 패러다임(Complementary Paradigm)으로 이해해야 한다. 다양체 학습은 데이터의 내재적 기하 구조(Intrinsic Data Geometry)를 이해하기 위한 수학적 기반(Mathematical Foundation)을 제공하는 반면, 딥러닝은 확장 가능하고 적응적인 표현 학습(Scalable and Adaptable Representation Learning)을 가능하게 한다. 이러한 접근 방식의 통합(Integration)은 기하학적 일관성(Geometric Consistency), 의미론적 이해(Semantic Understanding), 계산 효율성(Computational Efficiency)을 결합하는 지능형 시스템(Intelligent System)을 개발하기 위한 프레임워크(Framework)를 확립한다.

## 04.06 Applications [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

다양체 학습(Manifold Learning)은 고차원 관측 데이터(High-dimensional Observation)가 의미 있는 저차원 구조(Low-dimensional Structure)를 포함하는 다양한 실질적인 응용 분야(Practical Application)에 활용된다. 내재적 기하 관계(Intrinsic Geometric Relationship)를 복원함으로써 다양체 학습은 복잡한 데이터셋을 중요한 정보를 유지하는 압축된 좌표(Compact Coordinate)로 표현할 수 있도록 한다. 이러한 표현은 시각화(Visualization), 패턴 발견(Pattern Discovery), 특징 추출(Feature Extraction), 지능형 데이터 분석(Intelligent Data Analysis)을 지원한다.

다양체 학습(Manifold Learning)의 가장 일반적인 응용 분야 중 하나는 탐색적 데이터 분석(Exploratory Data Analysis)과 시각화(Visualization)이다. 인간의 지각 능력(Human Perception)은 주로 2차원 및 3차원 표현에 제한되므로 고차원 데이터셋(High-dimensional Dataset)을 직접 해석하기 어렵다. 아이소맵(Isomap), 국소 선형 임베딩(Locally Linear Embedding, LLE), 스펙트럴 임베딩(Spectral Embedding), 균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)과 같은 알고리즘은 기존의 선형 투영(Linear Projection)이 간과할 수 있는 숨겨진 관계(Hidden Relationship)를 발견할 수 있다.

컴퓨터 비전(Computer Vision)에서 다양체 학습(Manifold Learning)은 객체 방향(Object Orientation), 조명(Illumination), 얼굴 표정(Facial Expression), 카메라 관측 시점(Camera Viewpoint)과 관련된 연속적인 변화(Continuous Variation)를 식별할 수 있다. 디지털 이미지(Digital Image)는 수천 또는 수백만 개의 픽셀값(Pixel Value)을 포함하지만, 의미 있는 변화는 상대적으로 적은 수의 근본적인 요인(Underlying Factor)에 의존할 수 있다. 저차원 임베딩(Low-dimensional Embedding)은 이러한 요인을 발견하고 이미지 검색(Image Retrieval), 인식(Recognition), 시각적 유사도 분석(Visual Similarity Analysis)을 지원할 수 있다.

얼굴 이미지 분석(Facial Image Analysis)은 시각 인식(Visual Recognition) 분야에서 다양체 학습(Manifold Learning)이 활용되는 대표적인 사례이다. 서로 다른 조명 조건(Lighting Condition), 관측 각도(Viewing Angle), 얼굴 표정(Facial Expression)에서 획득된 개인의 이미지는 고차원 특징 공간(High-dimensional Feature Space) 내부에서 구조화된 영역(Structured Region)을 형성할 수 있다. 다양체 학습은 이러한 변화의 특성을 파악하는 데 도움을 줄 수 있지만, 개인 식별 정보 보존(Identity Preservation)을 위해서는 신중한 특징 선택(Feature Selection)과 적절한 평가(Evaluation)가 필요하다.

로보틱스(Robotics)에서 다양체 학습(Manifold Learning)은 카메라(Camera), 라이다(LiDAR), 관성 센서(Inertial Sensor), 액추에이터 측정값(Actuator Measurement)으로부터 도출되는 복잡한 물리적 상태(Physical State)의 표현을 지원할 수 있다. 로봇 시스템(Robotic System)은 유효 자유도(Effective Degrees of Freedom)를 제한하는 기계적 제약 조건(Mechanical Constraint)과 환경적 제약 조건(Environmental Constraint) 아래에서 작동하는 경우가 많다. 이러한 내재 구조(Intrinsic Structure)를 복원하면 상태 추정(State Estimation), 동작 분석(Motion Analysis), 궤적 표현(Trajectory Representation), 자율 주행(Autonomous Navigation)을 지원할 수 있다.

로봇 동작 계획(Robot Motion Planning)은 실행 가능한 구성(Feasible Configuration)이 고차원 구성 공간(High-dimensional Configuration Space) 내부의 제한된 영역에 존재하는 경우 다양체 표현(Manifold Representation)을 통해 이점을 얻을 수 있다. 저차원 좌표(Low-dimensional Coordinate)는 관절 위치(Joint Position), 움직임 패턴(Movement Pattern), 물리적 제약 조건(Physical Constraint) 사이의 관계 분석을 단순화할 수 있다. 그러나 학습된 임베딩(Learned Embedding)은 충돌 제약 조건(Collision Constraint), 운동학적 실행 가능성(Kinematic Feasibility), 작동 안전 요구사항(Operational Safety Requirement)을 기준으로 검증되어야 한다.

산업 모니터링(Industrial Monitoring)은 다양체 학습(Manifold Learning)의 또 다른 중요한 응용 분야이다. 제조 설비(Manufacturing Equipment)는 온도(Temperature), 진동(Vibration), 압력(Pressure), 전류(Electrical Current), 기계적 거동(Mechanical Behavior)을 반영하는 다차원 센서 측정값(Multidimensional Sensor Measurement)을 생성한다. 정상 작동 조건(Normal Operating Condition)은 관측 공간(Observation Space) 내부에서 구조화된 영역을 형성할 수 있으며, 이를 통해 다양체 표현은 작동 상태 전환(Operational Transition), 성능 저하 패턴(Degradation Pattern), 비정상적인 설비 거동(Unusual Equipment Behavior)을 발견할 수 있다.

이상 탐지(Anomaly Detection)는 다양체 학습(Manifold Learning)을 활용하여 정상 관측 데이터(Normal Observation)와 확립된 기하 구조(Established Geometric Structure)에서 벗어나는 샘플을 구분할 수 있다. 학습된 다양체(Learned Manifold)로부터 멀리 떨어져 있거나 일관되지 않은 이웃 관계(Inconsistent Neighborhood Relationship)를 나타내는 관측 데이터는 비정상 작동 조건(Abnormal Operating Condition)을 의미할 수 있다. 다양체 표현(Manifold Representation)을 재구성 오차(Reconstruction Error) 또는 밀도 추정(Density Estimation)과 결합하면 이상 탐지 시스템(Anomaly Detection System)의 신뢰성을 향상시킬 수 있다.

생물학적 데이터 분석(Biological Data Analysis)에서 다양체 학습(Manifold Learning)은 유전자 발현 프로파일(Gene Expression Profile), 세포 특성(Cellular Characteristic), 분자 측정값(Molecular Measurement) 사이의 복잡한 관계를 분석하는 데 도움을 준다. 단일 세포 전사체 데이터셋(Single-cell Transcriptomic Dataset)은 각각의 세포에 대해 수천 개의 측정 변수를 포함하는 경우가 많다. 저차원 임베딩(Low-dimensional Embedding)은 잠재적인 세포 집단(Cell Population), 분화 궤적(Differentiation Trajectory), 연속적인 생물학적 전환(Biological Transition)을 발견할 수 있으며, 이러한 결과는 추가적인 실험적 검증(Experimental Validation)을 필요로 한다.

의료 영상 분석(Medical Image Analysis)은 자기공명영상(Magnetic Resonance Imaging, MRI), 컴퓨터 단층촬영(Computed Tomography, CT), 기타 의료 관측 데이터(Medical Observation) 내부의 구조적 변화(Structural Variation)를 분석하기 위해 다양체 학습(Manifold Learning)을 활용할 수 있다. 압축된 표현(Compact Representation)은 해부학적 유사성(Anatomical Similarity), 질병 관련 패턴(Disease-related Pattern), 생리학적 상태(Physiological Condition)와 관련된 변화를 식별하는 데 도움을 줄 수 있다. 그럼에도 불구하고 임상적 해석(Clinical Interpretation)을 위해서는 독립적인 검증(Independent Validation)과 적절한 의학적 전문성(Medical Expertise)이 필요하다.

인간 활동 인식(Human Activity Recognition)과 시계열 분석(Time-series Analysis) 역시 다양체 학습(Manifold Learning)을 통해 이점을 얻을 수 있다. 웨어러블 장치(Wearable Device), 동작 포착 시스템(Motion Capture System), 산업용 센서(Industrial Sensor)로부터 수집된 순차적 측정값(Sequential Measurement)은 근본적인 물리적 과정(Physical Process)에 의해 지배되는 반복적인 패턴(Recurring Pattern)을 반영할 수 있다. 시간적 관계(Temporal Relationship)가 적절하게 반영되는 경우 다양체 표현은 움직임 주기(Movement Cycle), 행동 전환(Behavioral Transition), 시간에 따른 작동 상태(Temporal Operating State)의 특성을 파악하는 데 도움을 줄 수 있다.

다양체 학습(Manifold Learning)은 복잡한 비선형 구조(Nonlinear Structure)를 기존 군집화 알고리즘(Conventional Clustering Algorithm)에 더욱 적합한 표현으로 변환함으로써 군집화(Clustering) 성능을 향상시킬 수 있다. 이후 K-평균(K-means) 및 밀도 기반 군집화(Density-based Clustering)와 같은 기법을 적용하여 차원 축소된 공간(Reduced Space) 내부의 그룹을 식별할 수 있다. 그러나 임베딩에 의해 발생하는 왜곡(Embedding-induced Distortion)은 잘못된 군집 경계(Cluster Boundary)를 생성할 수 있으므로 원본 특징 관계(Original Feature Relationship)를 기준으로 검증하는 과정이 필수적이다.

실질적인 구현 작업 흐름(Practical Implementation Workflow)은 사이킷런(Scikit-learn)과 UMAP-learn 등의 파이썬 라이브러리(Python Library)를 사용하여 개발할 수 있다. 스위스 롤(Swiss Roll)과 S자 곡선(S-curve) 같은 합성 데이터셋(Synthetic Dataset)은 비선형 차원 축소 알고리즘(Nonlinear Dimensionality Reduction Algorithm)을 비교하기 위한 통제된 환경(Controlled Environment)을 제공한다. 이후 엔지니어는 이웃 크기(Neighborhood Size), 목표 차원(Target Dimensionality), 유사도 매개변수(Similarity Parameter)를 체계적으로 조정하면서 선택된 기법을 실제 데이터셋(Real-world Dataset)에 적용할 수 있다.

실질적인 응용 분야(Practical Application)를 평가하려면 이웃 관계 보존(Neighborhood Preservation), 신뢰도(Trustworthiness), 연속성(Continuity), 계산 효율성(Computational Efficiency), 후속 작업 성능(Downstream Task Performance)을 검토해야 한다. 주성분 분석(Principal Component Analysis, PCA) 및 대안적인 다양체 학습 알고리즘(Alternative Manifold Learning Algorithm)과의 비교는 비선형 차원 축소(Nonlinear Dimensionality Reduction)가 의미 있는 성능 개선을 제공하는지 판단하는 데 도움이 된다. 또한 변화하는 샘플링 조건(Sampling Condition)과 측정 잡음(Measurement Noise)에 대한 강건성(Robustness)도 평가해야 한다.

궁극적으로 다양체 학습(Manifold Learning)은 과학적 응용(Scientific Application), 공학적 응용(Engineering Application), 산업적 응용(Industrial Application) 전반에서 내재 구조(Intrinsic Structure)를 발견하기 위한 다목적 기반(Versatile Foundation)을 제공한다. 딥러닝(Deep Learning), 그래프 기반 분석(Graph-based Analysis), 군집화(Clustering), 이상 탐지(Anomaly Detection)와의 통합은 다양체 학습의 실질적인 활용 능력(Practical Capability)을 확장한다. 성공적인 배포(Successful Deployment)는 신뢰할 수 있는 데이터 전처리(Data Preprocessing), 적절한 기하학적 가정(Geometric Assumption), 확장 가능한 구현(Scalable Implementation), 체계적인 응용 분야별 검증(Application-specific Validation)에 의존한다.
