**Volume 09. Unsupervised Learning**

# 07. Model Selection and Evaluation

## 07.00 Evaluation Challenges

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)에서의 평가(Evaluation)는 인공지능(Artificial Intelligence)의 가장 근본적인 과제 중 하나이다. 이는 모델이 사전에 정의된 목표 레이블(Target Label)에 의존하지 않고 의미 있는 구조를 발견해야 하기 때문이다. 예측 결과를 실제 정답(Ground Truth)과 직접 비교할 수 있는 지도 학습(Supervised Learning)과 달리, 비지도 학습에서는 발견된 패턴이 통계적으로 타당하고, 구조적으로 의미 있으며, 실질적으로 유용한지를 판단하기 위한 대안적인 평가 방법이 필요하다.

실제 정답(Ground Truth)의 부재는 모델의 정확성(Model Correctness)에 대한 보편적인 정의를 확립하기 어렵게 만든다. 하나의 데이터셋(Dataset)은 데이터 표현(Representation), 거리 측정 기준(Distance Metric), 분석 목적(Analytical Objective)에 따라 여러 가지 타당한 구조를 포함할 수 있다. 따라서 서로 다른 알고리즘이 수학적으로 타당하면서도 상당히 다른 결과를 생성할 수 있다. 평가는 발견된 구조와 학습의 의도된 목적 사이의 관계를 고려해야 한다.

또 다른 주요 과제는 유사도(Similarity)의 주관적 특성에서 발생한다. 유클리드 거리(Euclidean Distance)에서 유사하다고 판단되는 관측값(Observation)이 코사인 유사도(Cosine Similarity) 또는 다른 거리 함수(Distance Function)에서는 서로 다르게 나타날 수 있다. 특성 스케일링(Feature Scaling), 정규화(Normalization), 표현 학습(Representation Learning)은 이러한 관계에 상당한 영향을 미친다. 결과적으로 평가 결과는 학습 알고리즘의 성능뿐만 아니라 데이터 준비(Data Preparation)에 내재된 가정도 반영한다.

군집화 평가(Clustering Evaluation)는 비지도 학습 평가의 복잡성을 잘 보여준다. 군집화 알고리즘(Clustering Algorithm)은 응집도가 높고 서로 명확하게 분리된 그룹을 생성할 수 있지만, 의미론적으로 유의미한 해석이 가능한 범주를 발견하지 못할 수도 있다. 반대로 불규칙한 형태나 중첩된 경계를 가진 군집(Cluster)이 실제 데이터에 존재하는 진정한 관계를 나타낼 수도 있다. 따라서 기하학적 품질(Geometric Quality)과 의미론적 타당성(Semantic Validity)은 서로 구별되면서도 상호 보완적인 평가 차원으로 검토되어야 한다.

내부 평가 지표(Internal Evaluation Metric)는 외부 레이블(External Label) 없이 발견된 구조를 평가하기 위한 정량적 방법을 제공한다. 실루엣 점수(Silhouette Score), 데이비스-볼딘 지수(Davies-Bouldin Index), 칼린스키-하라바츠 지수(Calinski-Harabasz Index) 등의 측정 기준은 군집 응집도(Cluster Cohesion), 분리도(Separation), 산포도(Dispersion)와 같은 특성을 평가한다. 그러나 이러한 지표에는 특정한 기하학적 가정(Geometric Assumption)이 포함되어 있으므로 특정 군집화 알고리즘이나 데이터 분포에 더 유리한 결과를 제공할 수 있다.

외부 평가 지표(External Evaluation Metric)는 참조 레이블(Reference Label)이나 독립적으로 확립된 범주를 사용할 수 있을 때 적용된다. 조정 랜드 지수(Adjusted Rand Index), 정규화 상호 정보량(Normalized Mutual Information), 조정 상호 정보량(Adjusted Mutual Information)은 발견된 군집과 참조 분할(Reference Partition) 사이의 일치도를 정량화한다. 그러나 외부 레이블은 데이터의 내재된 구조에 대한 하나의 해석만을 나타낼 수 있으므로, 불일치 자체만으로 비지도 학습 모델이 실패했다고 판단하기는 어렵다.

적절한 군집 수(Number of Clusters)를 결정하는 것 역시 중요한 평가 과제이다. 군집의 수를 증가시키면 일반적으로 군집 내부 변동(Within-Cluster Variation)이 감소하지만, 과도한 분할(Partitioning)은 의미 있는 관계를 훼손할 수 있다. 엘보 방법(Elbow Method), 실루엣 분석(Silhouette Analysis), 갭 통계량(Gap Statistic) 등의 방법은 유용한 지침을 제공한다. 그러나 모호한 데이터 분포에서는 이러한 기법으로도 유일한 최적 해(Optimal Solution)를 식별하지 못할 수 있다.

고차원 데이터(High-Dimensional Data)는 차원의 저주(Curse of Dimensionality)로 인해 평가를 더욱 복잡하게 만든다. 차원 수가 증가함에 따라 관측값 사이의 거리가 점차 유사해질 수 있으며, 이는 기존 유사도 측정 기준의 신뢰성을 약화시킨다. 관련성이 낮은 특성(Irrelevant Feature)이 의미 있는 관계를 지배할 수 있으며, 희소한 관측값(Sparse Observation)은 밀도 추정(Density Estimation)을 어렵게 만든다. 따라서 평가는 데이터의 내재 차원(Intrinsic Dimensionality)을 고려해야 한다.

차원 축소(Dimensionality Reduction)는 기존의 군집화 평가와는 다른 평가 목적을 도입한다. 축소된 표현(Reduced Representation)은 중복성(Redundancy)과 불필요한 복잡성을 제거하면서 중요한 정보를 보존해야 한다. 설명 분산(Explained Variance), 재구성 오차(Reconstruction Error), 이웃 관계 보존(Neighborhood Preservation), 신뢰도(Trustworthiness)는 상호 보완적인 평가 관점을 제공한다. 그러나 단일 평가 지표만으로는 임베딩(Embedding)이 모든 관련 정보를 보존하는지 완전하게 판단할 수 없다.

비선형 차원 축소(Nonlinear Dimensionality Reduction)와 다양체 학습(Manifold Learning)에서는 구조적 보존(Structural Preservation)에 특별한 주의를 기울여야 한다. t-SNE, UMAP, Isomap, 국소 선형 임베딩(Locally Linear Embedding)과 같은 알고리즘은 관측값 사이의 서로 다른 관계를 강조한다. 저차원 임베딩(Low-Dimensional Embedding)에서 시각적으로 분리된 그룹이 원래의 특성 공간(Feature Space)에서도 동일하게 분리되어 있음을 의미하지는 않는다. 평가는 실제 구조와 투영 인공물(Projection Artifact)을 구별해야 한다.

밀도 추정(Density Estimation)은 관측 데이터를 생성하는 실제 확률 분포(True Probability Distribution)가 일반적으로 알려져 있지 않다는 점에서 추가적인 어려움을 제시한다. 학습 우도(Training Likelihood)만을 고려하면 내재된 분포보다 잡음(Noise)을 학습하는 과도하게 복잡한 모델이 선호될 수 있다. 별도 검증 데이터의 로그 우도(Held-out Log-Likelihood), 교차 검증(Cross-Validation), 정보 기준(Information Criterion)은 일반화 성능(Generalization Performance)을 평가하고 모델 복잡도(Model Complexity)와 통계적 설명 능력 사이의 균형을 확보하는 데 도움을 준다.

이상 탐지(Anomaly Detection)는 비정상 사건(Abnormal Event)이 일반적으로 희귀하고, 이질적이며, 불완전하게 기록된다는 점에서 특히 어렵다. 신뢰할 수 있는 이상 레이블(Anomaly Label)이 없다면 실제 이상 현상과 드물지만 정상적인 관측값을 구별하기 어렵다. 평가는 탐지 민감도(Detection Sensitivity), 오경보 빈도(False Alarm Frequency), 임계값 안정성(Threshold Stability), 미탐지(Missed Detection) 및 불필요한 개입(Unnecessary Intervention)에 따른 운영상의 결과를 함께 고려해야 한다.

모델 안정성(Model Stability)은 비지도 학습 평가의 또 다른 중요한 차원을 제공한다. 신뢰할 수 있는 알고리즘은 샘플링(Sampling), 초기화(Initialization), 측정 잡음(Measurement Noise)에서 합리적인 수준의 변화가 발생하더라도 일반적으로 유사한 구조를 발견해야 한다. 반복 실험(Repeated Experiment), 부트스트랩 재표본 추출(Bootstrap Resampling), 섭동 분석(Perturbation Analysis)은 구조적 일관성(Structural Consistency)을 정량화하는 데 도움을 준다. 그러나 안정성만으로는 의미론적 정확성(Semantic Correctness)을 확립하거나 실질적인 유용성을 보장할 수 없다.

하이퍼파라미터 튜닝(Hyperparameter Tuning)은 예측 정확도(Prediction Accuracy)를 직접 측정할 수 없는 상황에서 특히 어려워진다. 군집 수(Number of Clusters), 이웃 크기(Neighborhood Size), 밀도 임계값(Density Threshold), 잠재 차원(Latent Dimension), 규제(Regularization)를 제어하는 매개변수는 발견되는 구조를 크게 변화시킬 수 있다. 단일 내부 평가 지표(Internal Evaluation Metric)를 최적화하면 오해를 유발하는 결과가 생성될 수 있다. 복수의 평가 기준(Multiple Evaluation Criteria)과 민감도 분석(Sensitivity Analysis)은 강건한 구성(Robust Configuration)을 선택하기 위한 더욱 확실한 기반을 제공한다.

시각화 전략(Visualization Strategy)은 복잡한 관계를 인간이 보다 쉽게 해석할 수 있도록 함으로써 평가를 지원한다. 산점도(Scatter Plot), 덴드로그램(Dendrogram), 밀도 분포(Density Distribution), 히트맵(Heatmap), 저차원 임베딩(Low-Dimensional Embedding)은 잠재적인 군집, 이상 현상, 구조적 불일치(Structural Inconsistency)를 드러낸다. 그러나 시각적 해석(Visual Interpretation)은 투영 방법(Projection Method), 시각화 매개변수(Plotting Parameter), 인간의 기대에 영향을 받으므로 상호 보완적인 정량적 검증(Quantitative Validation)이 필요하다.

실제 인공지능 시스템(Practical AI System)에서 평가는 통계적 성능(Statistical Performance)을 넘어 운영 효과성(Operational Effectiveness)까지 확장되어야 한다. 고객 세분화(Customer Segmentation)는 의미 있는 의사결정을 지원해야 하며, 산업용 이상 탐지(Industrial Anomaly Detection)는 장비 신뢰성(Equipment Reliability)을 향상시켜야 하고, 로봇 인지(Robotic Perception)는 신뢰할 수 있는 환경 이해(Environmental Understanding)에 기여해야 한다. 계산 효율성(Computational Efficiency), 확장성(Scalability), 재현성(Reproducibility), 분포 변화(Distribution Shift)에 대한 강건성(Robustness) 역시 모델의 적합성(Model Suitability)에 영향을 미친다.

궁극적으로 비지도 학습 평가(Unsupervised Learning Evaluation)는 보편적인 단일 성능 점수(Performance Score)에 의존하기보다는 다차원적 평가 프레임워크(Multidimensional Evaluation Framework)를 필요로 한다. 내부 평가 지표(Internal Metric), 외부 검증(External Validation), 모델 비교(Model Comparison), 하이퍼파라미터 튜닝(Hyperparameter Tuning), 시각화(Visualization), 안정성 분석(Stability Analysis), 도메인 전문 지식(Domain Expertise)은 발견된 구조에 대한 신뢰를 종합적으로 확립한다. 성공적인 평가는 학습된 표현(Learned Representation)이 현실적인 운영 조건에서도 의미 있고, 신뢰할 수 있으며, 유용하게 유지되는지를 판단하는 과정이다.

## 07.01 Internal Metrics

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

내부 평가 지표(Internal Metric)는 외부 레이블(External Label)이나 사전에 정의된 실제 정답(Ground Truth) 없이 비지도 학습(Unsupervised Learning)을 통해 발견된 구조의 품질을 평가하는 정량적 측정 기준이다. 이러한 지표는 응집도(Cohesion), 분리도(Separation), 밀집도(Compactness), 밀도(Density), 구조적 일관성(Structural Consistency)을 포함하는 데이터 조직의 내재적 특성을 분석한다. 내부 평가 지표는 참조 범주(Reference Category)를 사용할 수 없는 상황에서 모델을 평가하기 위한 필수적인 기반을 제공한다.

내부 평가(Internal Evaluation)의 기본 원리는 의미 있는 군집(Cluster)이 동일한 그룹에 속한 관측값(Observation) 사이에서 강한 관계를 나타내는 동시에 다른 그룹에 속한 관측값과 충분한 차별성을 유지해야 한다는 것이다. 군집 응집도(Cluster Cohesion)는 개별 군집 내부의 유사도(Similarity)를 측정하며, 군집 분리도(Cluster Separation)는 군집 사이의 차이를 평가한다. 효과적인 내부 평가 지표는 이러한 상호 보완적인 특성 사이의 균형을 유지한다.

군집 내 제곱합(Within-Cluster Sum of Squares, WCSS)은 군집 밀집도(Cluster Compactness)를 측정하는 기본적인 지표이다. 이는 개별 관측값과 해당 관측값이 속한 군집 중심점(Cluster Centroid) 사이의 제곱 거리(Squared Distance)를 합산하여 계산한다. WCSS 값이 낮을수록 군집이 더욱 밀집되어 있음을 나타낸다. K-평균 군집화(K-Means Clustering)는 학습 과정에서 이러한 목적 함수(Objective Function)를 직접 최소화하므로, WCSS는 중심점 기반 군집화 알고리즘(Centroid-Based Clustering Algorithm)을 평가하는 데 특히 적합하다.

그러나 WCSS는 추가적인 군집이 의미 있는 정보를 거의 제공하지 않더라도 군집 수(Number of Clusters)가 증가함에 따라 일반적으로 감소한다. 극단적인 경우에는 모든 관측값을 개별 군집에 할당함으로써 WCSS를 0으로 감소시킬 수 있다. 엘보 방법(Elbow Method)은 군집 수와 WCSS 사이의 관계를 분석하여 이러한 한계를 해결한다. 이는 추가적인 군집 생성에 따른 개선 효과가 점차 감소하기 시작하는 지점을 식별하는 방법이다.

실루엣 점수(Silhouette Score)는 응집도(Cohesion)와 분리도(Separation)를 동시에 평가하기 때문에 가장 널리 사용되는 내부 군집화 평가 지표(Internal Clustering Metric) 중 하나이다. 각 관측값에 대해 알고리즘은 동일한 군집에 속한 다른 관측값들과의 평균 거리(Average Distance)와 다른 군집에 속한 관측값들과의 평균 거리 중 최솟값을 계산한다. 이러한 측정값을 결합하여 -1에서 +1 사이의 범위를 갖는 정규화된 계수(Normalized Coefficient)를 산출한다.

실루엣 점수(Silhouette Score)가 +1에 가까울수록 해당 관측값이 할당된 군집에 적절하게 속하며 인접 군집(Neighboring Cluster)으로부터 충분히 분리되어 있음을 나타낸다. 점수가 0에 가까우면 관측값이 군집 경계(Cluster Boundary) 부근에 위치한다는 것을 의미하며, 음수 점수(Negative Score)는 다른 군집에 할당하는 것이 더욱 적절할 수 있음을 나타낸다. 개별 관측값의 점수를 평균함으로써 전체 군집화 품질(Clustering Quality)을 평가할 수 있다.

데이비스-볼딘 지수(Davies-Bouldin Index)는 군집 내부 산포도(Within-Cluster Dispersion)와 군집 중심점 사이의 분리도(Separation)를 비교하여 군집화 품질을 평가한다. 각 군집에 대해 이러한 측정값을 기반으로 상대적 유사도(Relative Similarity)가 가장 높은 다른 군집을 식별한다. 이후 산출된 값을 모든 군집에 대해 평균한다. 일반적으로 데이비스-볼딘 지수가 낮을수록 군집의 밀집도가 높고 군집 사이의 분리도가 우수함을 나타낸다.

분산 비율 기준(Variance Ratio Criterion)이라고도 알려진 칼린스키-하라바츠 지수(Calinski-Harabasz Index)는 관측값의 수와 군집 수를 고려하면서 군집 간 산포도(Between-Cluster Dispersion)와 군집 내 산포도(Within-Cluster Dispersion) 사이의 관계를 측정한다. 일반적으로 지수가 높을수록 군집 사이의 분리도가 높고 내부 밀집도가 우수함을 나타낸다. 높은 계산 효율성(Computational Efficiency)으로 인해 대규모 데이터셋(Large-Scale Dataset)에서 다양한 군집화 구성(Clustering Configuration)을 비교하는 데 특히 유용하다.

던 지수(Dunn Index)는 최소 군집 간 거리(Minimum Inter-Cluster Distance)와 최대 군집 내 직경(Maximum Intra-Cluster Diameter) 사이의 비율을 계산하는 또 다른 평가 방법이다. 지수가 높을수록 가장 가까운 군집들조차 최대 군집 직경과 비교하여 상대적으로 충분히 분리되어 있음을 나타낸다. 그러나 극단적인 거리(Extreme Distance)에 의존하는 특성으로 인해 이상치(Outlier), 측정 잡음(Measurement Noise), 불규칙한 군집 경계(Irregular Cluster Boundary)에 민감하게 반응할 수 있다.

밀도 기반 군집화(Density-Based Clustering)에서는 비볼록 구조(Nonconvex Structure)와 다양한 국소 밀도(Local Density)를 인식할 수 있는 내부 평가 지표가 필요하다. 기존의 중심점 기반 평가 지표(Centroid-Based Metric)는 길게 늘어나거나 불규칙한 형태를 가진 의미 있는 군집에 부적절하게 불이익을 부여할 수 있다. 밀도 기반 군집화 검증(Density-Based Clustering Validation, DBCV)은 밀도 연결성(Density Connectivity)과 분리도를 평가함으로써 DBSCAN 및 HDBSCAN과 같은 알고리즘에 더욱 적합한 평가 방법을 제공한다.

내부 평가 지표는 차원 축소(Dimensionality Reduction)를 평가하는 데에도 중요한 역할을 수행한다. 재구성 오차(Reconstruction Error)는 원래의 관측값과 재구성된 표현(Reconstructed Representation) 사이의 차이를 측정하며, 설명 분산(Explained Variance)은 선택된 성분(Component)에 의해 보존되는 데이터 변동성(Data Variability)의 비율을 정량화한다. 이러한 지표는 주성분 분석(Principal Component Analysis, PCA)과 오토인코더(Autoencoder)와 같은 재구성 기반 신경망 아키텍처(Reconstruction-Based Neural Architecture)에 특히 중요하다.

이웃 관계 보존 지표(Neighborhood Preservation Metric)는 차원 축소 이후에도 인접한 관측값 사이의 관계가 일관되게 유지되는지를 평가한다. 신뢰도(Trustworthiness)는 임베딩(Embedding)이 잘못된 이웃 관계를 생성하지 않는 정도를 측정하며, 연속성(Continuity)은 원래의 이웃 관계가 얼마나 충실하게 보존되는지를 평가한다. 이러한 상호 보완적인 측정 기준은 비선형 차원 축소(Nonlinear Dimensionality Reduction)와 다양체 학습 알고리즘(Manifold Learning Algorithm)을 평가하는 데 유용하다.

확률적 비지도 학습 모델(Probabilistic Unsupervised Model)에서 로그 우도(Log-Likelihood)는 추정된 확률 분포(Estimated Probability Distribution)가 관측 데이터를 얼마나 효과적으로 설명하는지를 측정한다. 그러나 모델 복잡도(Model Complexity)가 증가함에 따라 학습 우도(Training Likelihood) 역시 증가할 수 있다. 아카이케 정보 기준(Akaike Information Criterion, AIC)과 베이지안 정보 기준(Bayesian Information Criterion, BIC)은 복잡도 페널티(Complexity Penalty)를 적용함으로써 가우시안 혼합 모델(Gaussian Mixture Model)과 기타 모수적 밀도 추정(Parametric Density Estimation) 방법에서 모델 선택(Model Selection)을 지원한다.

내부 평가 지표의 신뢰성(Reliability)은 특성 표현(Feature Representation), 거리 함수(Distance Function), 정규화(Normalization), 차원성(Dimensionality)에 크게 의존한다. 유클리드 거리(Euclidean Distance)를 사용하여 평가한 군집화 구성은 코사인 거리(Cosine Distance) 또는 맨해튼 거리(Manhattan Distance)를 적용할 경우 상당히 다른 평가 점수를 얻을 수 있다. 따라서 평가 기준(Evaluation Criterion)은 학습 알고리즘의 수학적 가정(Mathematical Assumption)과 기반 데이터의 특성(Data Characteristic)에 일관되게 부합해야 한다.

내부 평가 지표는 수학적 밀집도(Mathematical Compactness)가 반드시 의미론적 유의성(Semantic Meaningfulness)과 일치하지는 않는다는 중요한 한계를 가진다. 알고리즘은 우수한 수치적 평가 점수(Numerical Evaluation Score)를 달성하면서도 실질적인 가치가 거의 없는 구조를 발견할 수 있다. 또한 서로 다른 평가 지표는 상이한 기하학적 특성(Geometric Property)이나 통계적 특성(Statistical Property)을 강조하기 때문에 상충하는 순위(Conflicting Ranking)를 생성할 수 있다. 이러한 불일치는 자동으로 무시하기보다는 그 원인을 분석해야 한다.

산업용 인공지능 시스템(Industrial AI System)에서 내부 평가(Internal Evaluation)는 안정성 분석(Stability Analysis), 민감도 분석(Sensitivity Analysis), 도메인별 요구사항(Domain-Specific Requirement)과 결합되어야 한다. 고객 세분화(Customer Segmentation), 로봇 센서 분석(Robotic Sensor Analysis), 제조 공정 모니터링(Manufacturing Process Monitoring), 인프라 이상 탐지(Infrastructure Anomaly Detection)는 각각 구조적 품질(Structural Quality)에 대한 서로 다른 해석을 요구한다. 고차원 데이터셋(High-Dimensional Dataset)이나 지속적으로 변화하는 데이터셋에 내부 평가 지표를 적용할 때에는 계산 비용(Computational Cost)과 확장성(Scalability)도 고려해야 한다.

궁극적으로 내부 평가 지표(Internal Metric)는 레이블이 지정된 데이터(Labeled Data)에 의존하지 않고 비지도 학습 모델을 평가하며, 알고리즘을 비교하고, 적절한 하이퍼파라미터(Hyperparameter)를 선택하기 위한 필수적인 도구를 제공한다. 그러나 어떠한 단일 평가 지표도 보편적으로 최적의 성능(Optimal Performance)을 보장하지는 않는다. 신뢰할 수 있는 평가 프레임워크(Evaluation Framework)는 상호 보완적인 측정 기준을 결합하고, 그 기반이 되는 가정을 검토하며, 발견된 구조가 일관성(Consistency), 해석 가능성(Interpretability), 실질적 유의성(Practical Meaningfulness)을 지속적으로 유지하는지를 검증해야 한다.

## 07.02 External Metrics

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

외부 평가 지표(External Metric)는 비지도 학습(Unsupervised Learning)을 통해 발견된 구조를 독립적으로 확립된 참조 정보(Reference Information)와 비교하여 평가하는 정량적 측정 기준이다. 응집도(Cohesion)와 분리도(Separation) 같은 내재적 특성을 평가하는 내부 평가 지표(Internal Metric)와 달리, 외부 평가 지표는 모델이 생성한 할당 결과(Model-Generated Assignment)와 알려진 범주(Known Category) 사이의 일치도를 분석한다. 이는 발견된 패턴의 의미론적 관련성(Semantic Relevance)을 검증하기 위한 중요한 기반을 제공한다.

비지도 학습은 학습 과정에서 레이블이 지정된 데이터(Labeled Data)를 필요로 하지 않지만, 평가 과정에서는 참조 레이블(Reference Label)을 사용할 수 있다. 이러한 레이블은 전문가 주석(Expert Annotation), 과거 기록(Historical Record), 실험적 관측(Experimental Observation), 기존 분류 체계(Classification System) 등으로부터 획득할 수 있다. 학습 과정(Learning Process)과 외부 검증(External Validation)을 분리함으로써 연구자는 알고리즘이 실제 세계의 의미 있는 범주와 일치하는 구조를 독립적으로 발견하는지 판단할 수 있다.

외부 평가(External Evaluation)의 근본적인 과제는 군집 식별자(Cluster Identifier)가 자체적으로 의미론적 의미를 갖지 않는다는 것이다. 군집화 알고리즘(Clustering Algorithm)은 참조 클래스 레이블(Reference Class Label)과 완전히 다른 숫자 식별자를 할당하면서도 동일한 분할(Partition)을 생성할 수 있다. 따라서 외부 평가 지표는 레이블 순열(Label Permutation)에 대해 불변성(Invariance)을 유지해야 한다. 군집 할당(Cluster Assignment)이 참조 범주와 정렬되지 않는 한 직접적인 분류 정확도(Classification Accuracy)는 일반적으로 적절하지 않다.

분할표(Contingency Matrix)는 다양한 외부 군집화 평가 지표(External Clustering Metric)의 수학적 기반을 제공한다. 이는 발견된 각각의 군집(Cluster)과 각각의 참조 클래스(Reference Class)에 공통으로 속하는 관측값(Observation)의 수를 기록한다. 이러한 표현은 클래스 분할(Class Fragmentation), 군집 병합(Cluster Merging), 할당 불일치(Assignment Inconsistency)를 포함하여 예측된 분할(Predicted Partition)과 알려진 범주 사이의 관계를 드러낸다. 다양한 외부 평가 지표는 이러한 관계로부터 평가 점수(Evaluation Score)를 산출한다.

랜드 지수(Rand Index)는 관측값 쌍(Pair of Observations)을 분석하여 두 분할 사이의 일치도(Agreement)를 평가한다. 각각의 관측값 쌍은 두 분할에서 구성원들이 동일한 그룹 또는 서로 다른 그룹에 속하는지에 따라 분류된다. 이 지표는 발견된 군집화 결과와 참조 분류(Reference Classification)가 일치하는 관측값 쌍의 비율을 계산한다. 랜드 지수가 높을수록 두 분할 사이의 일관성(Consistency)이 높음을 나타낸다.

조정 랜드 지수(Adjusted Rand Index, ARI)는 우연에 의해 기대되는 일치도(Expected Agreement by Chance)를 보정함으로써 기존 랜드 지수를 개선한다. 값이 1이면 완전한 일치(Perfect Agreement)를 나타내며, 0에 가까운 값은 가정된 확률 모델(Chance Model)에서 무작위 분할(Random Partitioning)과 유사한 수준의 일치도를 나타낸다. 음수 값(Negative Value)은 이러한 기대 수준보다 낮은 일치도를 의미한다. 이러한 보정은 다양한 군집화 구성(Clustering Configuration)을 비교하는 데 특히 유용하다.

상호 정보량(Mutual Information, MI)은 발견된 군집 할당(Cluster Assignment)과 참조 범주(Reference Category) 사이에서 공유되는 정보의 양을 측정한다. 정보 이론(Information Theory)에 기반하여 하나의 분할에 대한 지식이 다른 분할의 불확실성(Uncertainty)을 얼마나 감소시키는지를 정량화한다. 상호 정보량이 높을수록 두 분할 사이의 통계적 의존성(Statistical Dependence)이 강함을 나타낸다. 그러나 그 크기는 분할 복잡도(Partition Complexity)에 의존하므로 서로 다른 구성 사이의 직접적인 비교가 어렵다.

정규화 상호 정보량(Normalized Mutual Information, NMI)은 비교 대상 분할의 엔트로피(Entropy)를 기준으로 상호 정보량을 정규화(Normalization)함으로써 이러한 한계를 해결한다. 일반적인 정규화 방법은 0에서 1 사이의 값을 생성하며, 1은 동일한 분할(Identical Partition)을 나타내고 0은 통계적 독립성(Statistical Independence)을 의미한다. 그러나 정규화만으로는 우연에 의해 기대되는 일치도를 제거할 수 없으며, 특히 다수의 작은 군집(Small Cluster)을 평가할 때 이러한 문제가 두드러진다.

조정 상호 정보량(Adjusted Mutual Information, AMI)은 무작위 분할(Random Partitioning)에서 기대되는 상호 정보량에 대한 보정을 포함한다. 이러한 보정은 기존 상호 정보량 기반 평가 지표가 과도하게 많은 군집을 포함하는 해(Solution)를 선호하는 경향을 감소시킨다. 조정 상호 정보량은 서로 다른 군집 수(Number of Clusters)를 생성하는 알고리즘을 비교하거나 상대적으로 적은 수의 관측값을 포함하는 데이터셋(Dataset)을 평가할 때 특히 유용하다.

동질성(Homogeneity)과 완전성(Completeness)은 외부 군집화 품질(External Clustering Quality)에 대한 상호 보완적인 평가 관점을 제공한다. 동질성은 발견된 각각의 군집이 단일 참조 클래스(Single Reference Class)에 속하는 관측값으로 구성되어 있는지를 평가한다. 완전성은 동일한 참조 클래스에 속하는 관측값들이 하나의 군집에 할당되어 있는지를 평가한다. 이러한 지표는 부적절한 군집 병합(Inappropriate Cluster Merging)으로 발생하는 오류와 과도한 분할(Excessive Fragmentation)로 발생하는 오류를 구별하는 데 도움을 준다.

V-측정값(V-Measure)은 조화 평균(Harmonic Mean)을 통해 동질성(Homogeneity)과 완전성(Completeness)을 결합하여 군집화 품질에 대한 균형 잡힌 평가 결과를 제공한다. 완전성이 낮고 동질성이 높은 경우 과도한 분할(Excessive Partitioning)이 발생했음을 나타낼 수 있으며, 동질성이 낮고 완전성이 높은 경우 서로 다른 범주가 부적절하게 병합되었음을 나타낼 수 있다. V-측정값은 클래스 일관성(Class Consistency)을 유지하면서 참조 그룹(Reference Group)의 무결성(Integrity)을 보존하는 군집화 구성에 높은 점수를 부여한다.

군집 순도(Cluster Purity)는 또 다른 직관적인 외부 평가 지표이다. 이는 발견된 각각의 군집을 해당 군집에서 가장 빈번하게 나타나는 참조 클래스에 대응시키고, 이러한 지배적 클래스(Dominant Class)에 속하는 관측값의 비율을 계산한다. 순도는 해석하기 쉽지만 일반적으로 더 많은 군집을 생성하는 구성을 선호한다. 모든 관측값을 개별 군집(Individual Cluster)에 할당하면 의미 있는 일반화(Generalization) 없이도 완벽한 순도(Perfect Purity)를 달성할 수 있다.

폴크스-맬로스 지수(Fowlkes-Mallows Index, FMI)는 쌍별 정밀도(Pairwise Precision)와 쌍별 재현율(Pairwise Recall)을 통해 군집화 일치도(Clustering Agreement)를 평가한다. 쌍별 정밀도는 알고리즘에 의해 동일한 그룹으로 분류된 관측값들이 실제로 동일한 참조 클래스에 속하는 빈도를 측정한다. 쌍별 재현율은 동일한 참조 클래스에 속하는 관측값들이 동일한 그룹으로 유지되는 빈도를 측정한다. 두 지표의 기하 평균(Geometric Mean)은 군집 병합 오류(Merging Error)와 분할 오류(Fragmentation Error)를 모두 반영하는 균형 잡힌 평가 점수를 제공한다.

외부 평가(External Evaluation)는 검증된 비정상 사건(Verified Abnormal Event)을 사용할 수 있는 이상 탐지(Anomaly Detection)에서도 중요한 역할을 수행한다. 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 수신자 조작 특성 곡선 아래 면적(Receiver Operating Characteristic Area Under the Curve, ROC-AUC), 정밀도-재현율 곡선 아래 면적(Precision-Recall Area Under the Curve, PR-AUC)은 탐지 효과성(Detection Effectiveness)을 정량화한다. 심각한 불균형 데이터셋(Highly Imbalanced Dataset)에서는 기존 정확도(Accuracy)가 희귀한 비정상 관측값에 대한 낮은 성능을 은폐할 수 있으므로 정밀도-재현율 분석(Precision-Recall Analysis)이 특히 유용하다.

차원 축소(Dimensionality Reduction)와 표현 학습(Representation Learning)에서 외부 평가는 후속 작업(Downstream Task)을 통해 학습된 특성(Learned Feature)의 유용성을 측정할 수 있다. 분류 정확도(Classification Accuracy), 회귀 오차(Regression Error), 검색 정밀도(Retrieval Precision), 전이 학습 성능(Transfer Learning Performance)은 축소된 표현(Reduced Representation)이 작업 관련 정보(Task-Relevant Information)를 얼마나 충실하게 보존하는지를 보여준다. 이러한 평가에서는 정보 누출(Information Leakage)과 지나치게 낙관적인 평가 결과를 방지하기 위해 학습 데이터셋(Training Dataset)과 테스트 데이터셋(Test Dataset)을 신중하게 분리해야 한다.

그러나 외부 평가 지표는 참조 정보(Reference Information)의 품질(Quality)과 관련성(Relevance)에 크게 의존한다. 불완전한 주석(Incomplete Annotation), 주관적인 범주(Subjective Category), 클래스 불균형(Class Imbalance), 일관되지 않은 레이블링(Inconsistent Labeling)은 평가 결과를 왜곡할 수 있다. 또한 비지도 학습 알고리즘은 기존 분류 체계와 다른 의미 있는 구조를 발견할 수도 있다. 따라서 참조 레이블과의 불일치(Disagreement)는 분석 목적(Analytical Objective) 및 도메인 지식(Domain Knowledge)과의 관계를 고려하여 해석해야 한다.

궁극적으로 외부 평가 지표(External Metric)는 비지도 학습 모델의 의미론적 타당성(Semantic Validity)과 실질적 유용성(Practical Usefulness)을 평가하기 위한 필수적인 메커니즘을 제공한다. 조정 랜드 지수(Adjusted Rand Index), 조정 상호 정보량(Adjusted Mutual Information), V-측정값(V-Measure) 및 기타 상호 보완적인 평가 지표는 구조적 일치도(Structural Agreement)의 다양한 측면을 드러낸다. 외부 검증(External Validation)을 내부 평가 지표(Internal Metric), 안정성 분석(Stability Analysis), 운영 요구사항(Operational Requirement)과 결합함으로써 모델 비교(Model Comparison)와 모델 선택(Model Selection)을 위한 더욱 신뢰할 수 있는 기반을 확립할 수 있다.

## 07.03 Model Comparison

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)에서 모델 비교(Model Comparison)는 분석 목적(Analytical Objective)과 운영 목적(Operational Objective)을 가장 잘 충족하는 해를 식별하기 위해 다양한 알고리즘(Algorithm), 모델 아키텍처(Model Architecture), 매개변수 구성(Parameter Configuration)을 체계적으로 평가하는 과정이다. 예측 정확도(Predictive Accuracy)가 비교적 직접적인 비교 기준을 제공하는 지도 학습(Supervised Learning)과 달리, 비지도 학습에서는 구조적 품질(Structural Quality), 통계적 타당성(Statistical Validity), 실질적 유용성(Practical Usefulness)을 평가하기 위한 다각적인 관점이 필요하다.

모델 비교의 근본적인 과제는 보편적으로 인정되는 실제 정답(Ground Truth)이 존재하지 않는다는 점에서 발생한다. 서로 다른 알고리즘은 상이한 수학적 가정(Mathematical Assumption)과 최적화 목적(Optimization Objective)을 포함하기 때문에 동일한 데이터셋(Dataset)에서도 서로 다른 구조를 발견할 수 있다. 따라서 적절한 모델을 선택하기 위해서는 알고리즘 특성(Algorithmic Characteristic), 기반 데이터 분포(Underlying Data Distribution), 의도된 응용 분야(Intended Application) 사이의 관계를 이해해야 한다.

공정한 비교(Fair Comparison)는 일관된 실험 조건(Experimental Condition)을 확립하는 것에서 시작된다. 후보 모델(Candidate Model)은 비교 가능한 데이터셋, 전처리 절차(Preprocessing Procedure), 특성 표현(Feature Representation), 계산 환경(Computational Environment)을 사용하여 평가되어야 한다. 정규화(Normalization), 특성 선택(Feature Selection), 샘플링 전략(Sampling Strategy)의 차이는 평가 결과에 상당한 영향을 미칠 수 있다. 이러한 실험 변수(Experimental Variable)를 통제하면 개별 학습 알고리즘의 실제 기여도를 분리하여 분석할 수 있다.

군집화 알고리즘(Clustering Algorithm)은 기반 가정(Underlying Assumption)을 비교하는 것이 얼마나 중요한지를 보여준다. K-평균(K-Means)은 일반적으로 밀집된 구형에 가까운 군집(Cluster)을 선호하는 반면, 가우시안 혼합 모델(Gaussian Mixture Model)은 확률적 할당(Probabilistic Assignment)과 더욱 유연한 공분산 구조(Covariance Structure)를 지원한다. 계층적 군집화(Hierarchical Clustering)는 중첩된 계층적 관계를 발견하며, DBSCAN은 밀도로 연결된 영역(Density-Connected Region)과 고립된 관측값(Isolated Observation)을 식별한다. 이러한 알고리즘의 상대적 적합성(Relative Suitability)은 데이터의 특성에 따라 달라진다.

내부 평가 지표(Internal Evaluation Metric)는 참조 레이블(Reference Label) 없이 군집화 알고리즘을 비교하기 위한 정량적 기반(Quantitative Foundation)을 제공한다. 실루엣 점수(Silhouette Score), 데이비스-볼딘 지수(Davies-Bouldin Index), 칼린스키-하라바츠 지수(Calinski-Harabasz Index), 밀도 기반 검증 지표(Density-Based Validation Metric)는 상호 보완적인 구조적 특성(Structural Property)을 평가한다. 그러나 서로 다른 평가 지표는 상이한 군집 기하 구조(Cluster Geometry)를 선호할 수 있다. 따라서 모델 비교에서는 단일 수치 점수(Numerical Score)에만 의존하기보다는 복수의 평가 지표를 검토해야 한다.

독립적으로 확립된 참조 범주(Reference Category)를 사용할 수 있는 경우, 외부 평가 지표(External Evaluation Metric)는 모델 비교를 위한 추가적인 근거를 제공한다. 조정 랜드 지수(Adjusted Rand Index), 조정 상호 정보량(Adjusted Mutual Information), 정규화 상호 정보량(Normalized Mutual Information), V-측정값(V-Measure)은 발견된 구조와 참조 분할(Reference Partition) 사이의 일치도(Agreement)를 정량화한다. 내부 평가(Internal Evaluation)와 외부 평가(External Evaluation)를 결합하면 기하학적으로 일관된 구조가 의미 있는 의미론적 해석(Semantic Interpretation)도 제공하는지를 판단할 수 있다.

모델 비교에서는 서로 다른 알고리즘이 생성하는 군집 수(Number of Clusters)도 고려해야 한다. 일부 방법은 사전에 정의된 군집 수(Predefined Cluster Count)를 요구하는 반면, 다른 방법은 밀도 관계(Density Relationship) 또는 계층적 구조(Hierarchical Structure)를 기반으로 군집 수를 결정한다. 평가 지표가 더 많거나 더 적은 수의 군집으로 구성된 분할(Partition)을 체계적으로 선호하는 경우 직접적인 비교가 어려워진다. 우연 보정 지표(Chance-Adjusted Metric)와 복잡도 고려 기준(Complexity-Aware Criterion)은 이러한 편향(Bias)을 감소시키는 데 도움을 준다.

차원 축소 알고리즘(Dimensionality Reduction Algorithm)은 정보 보존(Information Preservation)과 표현 품질(Representation Quality)을 반영하는 비교 기준(Comparison Criterion)을 필요로 한다. 주성분 분석(Principal Component Analysis, PCA)은 분산 보존(Variance Preservation)을 강조하는 반면, t-SNE와 UMAP은 이웃 관계(Neighborhood Relationship)를 우선적으로 고려한다. 오토인코더(Autoencoder)는 재구성 목적 함수(Reconstruction Objective)를 통해 비선형 표현(Nonlinear Representation)을 학습한다. 설명 분산(Explained Variance), 재구성 오차(Reconstruction Error), 신뢰도(Trustworthiness), 연속성(Continuity), 후속 작업 성능(Downstream Performance)은 상호 보완적인 평가 관점을 제공한다.

확률적 모델(Probabilistic Model)과 밀도 추정 알고리즘(Density Estimation Algorithm)은 학습 과정에서 관측되지 않은 데이터(Unseen Observation)를 설명하는 능력을 통해 비교할 수 있다. 별도 검증 데이터의 로그 우도(Held-out Log-Likelihood)는 통계적 일반화(Statistical Generalization)에 대한 근거를 제공하며, 아카이케 정보 기준(Akaike Information Criterion, AIC)과 베이지안 정보 기준(Bayesian Information Criterion, BIC)은 과도한 모델 복잡도(Model Complexity)에 페널티(Penalty)를 부여한다. 이러한 접근 방식은 단순히 학습 성능(Training Performance)을 극대화하기보다는 설명 능력(Explanatory Capability)과 통계적 효율성(Statistical Efficiency) 사이의 균형을 유지하는 모델을 식별하는 데 도움을 준다.

이상 탐지 모델(Anomaly Detection Model)은 희귀하고 잠재적으로 이질적인 사건(Heterogeneous Event)의 특성을 반영하는 평가 전략(Evaluation Strategy)을 필요로 한다. 통계적 방법(Statistical Method), 국소 이상치 요인(Local Outlier Factor, LOF), 고립 숲(Isolation Forest), 오토인코더 기반 접근 방식(Autoencoder-Based Approach)은 서로 다른 메커니즘을 통해 이상 현상(Anomaly)을 식별한다. 모델 비교에서는 특히 검증된 이상 레이블(Verified Anomaly Label)이 제한적인 상황에서 탐지 민감도(Detection Sensitivity), 오경보 빈도(False Alarm Frequency), 임계값 강건성(Threshold Robustness), 운영 비용(Operational Cost)을 검토해야 한다.

모델 안정성(Model Stability)은 비지도 학습 알고리즘이 초기화(Initialization), 샘플링 변동(Sampling Variation), 측정 잡음(Measurement Noise)에 민감할 수 있다는 점에서 또 다른 필수적인 평가 기준이다. 서로 다른 무작위 시드(Random Seed), 부트스트랩 표본(Bootstrap Sample), 통제된 섭동(Controlled Perturbation)을 사용한 반복 실험(Repeated Experiment)은 발견된 구조가 일관되게 유지되는지를 보여준다. 평균 평가 점수(Average Evaluation Score)가 다소 낮더라도 훨씬 높은 안정성을 제공하는 모델이 실제 운영 환경(Operational Environment)에서는 더욱 적합할 수 있다.

하이퍼파라미터 민감도(Hyperparameter Sensitivity)는 모델 비교의 신뢰성(Reliability)에 상당한 영향을 미친다. 군집 수(Number of Clusters), 이웃 크기(Neighborhood Size), 밀도 임계값(Density Threshold), 공분산 구조(Covariance Structure), 잠재 차원성(Latent Dimensionality)과 같은 매개변수는 모델 동작(Model Behavior)을 변화시킬 수 있다. 임의의 기본 설정(Default Setting)을 평가하는 것보다 체계적으로 탐색된 매개변수 구성에서 알고리즘을 비교하는 것이 더욱 의미 있는 근거를 제공한다. 탐색 예산(Search Budget)과 검증 절차(Validation Procedure)는 서로 비교 가능한 수준으로 유지되어야 한다.

계산 효율성(Computational Efficiency)과 확장성(Scalability)은 비지도 학습이 대규모 데이터셋(Large-Scale Dataset)이나 자원 제약 환경(Resource-Constrained Environment)에 적용될 때 더욱 중요해진다. 학습 소요 시간(Training Duration), 추론 지연 시간(Inference Latency), 메모리 사용량(Memory Consumption), 계산 복잡도(Computational Complexity), 하드웨어 활용률(Hardware Utilization)은 실질적인 모델 적합성(Model Suitability)에 영향을 미친다. 우수한 구조적 품질을 달성하는 알고리즘이라도 자원 요구사항(Resource Requirement)이 운영 제약조건(Operational Constraint)을 초과한다면 실제 적용에는 적합하지 않을 수 있다.

일반화 능력(Generalization Capability)은 독립적인 검증 데이터셋(Independent Validation Dataset)과 현실적인 분포 변화(Distribution Shift)를 통해서도 검토되어야 한다. 과거 관측 데이터(Historical Observation)에서 우수한 성능을 나타낸 모델이라도 환경 조건(Environmental Condition), 고객 행동(Customer Behavior), 센서 특성(Sensor Characteristic)이 변화하면 신뢰성을 상실할 수 있다. 시간적 검증(Temporal Validation), 교차 도메인 평가(Cross-Domain Evaluation), 강건성 테스트(Robustness Testing)는 학습된 구조가 원래의 학습 분포(Training Distribution)를 벗어난 환경에서도 의미 있게 유지되는지를 판단하기 위한 근거를 제공한다.

시각화(Visualization)와 해석 가능성(Interpretability)은 수치적 평가 점수가 드러내지 못하는 구조적 차이(Structural Difference)를 보여줌으로써 정량적 모델 비교(Quantitative Model Comparison)를 보완한다. 군집 분포(Cluster Distribution), 덴드로그램(Dendrogram), 임베딩 투영(Embedding Projection), 이상 점수 분포(Anomaly Score Distribution)는 정성적 평가(Qualitative Assessment)를 지원한다. 그러나 투영 기법(Projection Technique)과 시각화 매개변수(Visualization Parameter)가 오해를 유발하는 패턴을 생성할 수 있으므로 시각적 외형(Visual Appearance)을 모델 우수성의 결정적인 근거로 간주해서는 안 된다.

실제 인공지능 시스템(Practical AI System)에서 모델 선택(Model Selection)은 보편적으로 우수한 단일 알고리즘을 식별하기보다는 다목적 최적화(Multi-Objective Optimization)를 수행하는 과정인 경우가 많다. 구조적 품질(Structural Quality), 안정성(Stability), 해석 가능성(Interpretability), 계산 효율성(Computational Efficiency), 운영 효과성(Operational Effectiveness)은 서로 경쟁하는 목적(Competing Objective)이 될 수 있다. 파레토 분석(Pareto Analysis)과 도메인별 평가 기준(Domain-Specific Evaluation Criterion)은 현실적인 배포 요구사항(Deployment Requirement)에서 적절한 절충 관계(Trade-Off)를 달성하는 모델 구성을 식별하는 데 도움을 준다.

궁극적으로 효과적인 모델 비교(Model Comparison)는 재현 가능하고 다차원적인 평가 프레임워크(Multidimensional Evaluation Framework)를 필요로 한다. 내부 평가 지표(Internal Metric), 외부 검증(External Validation), 통계적 일반화(Statistical Generalization), 안정성 분석(Stability Analysis), 하이퍼파라미터 민감도(Hyperparameter Sensitivity), 시각화(Visualization), 계산 성능 벤치마킹(Computational Benchmarking)은 합리적인 의사결정(Informed Decision-Making)을 종합적으로 지원한다. 가장 적합한 비지도 학습 모델(Unsupervised Learning Model)은 의미 있는 구조를 발견하는 동시에 의도된 응용 분야의 신뢰성 요구사항(Reliability Requirement)과 운영 요구사항(Operational Requirement)을 충족하는 모델이다.

## 07.04 Hyperparameter Tuning [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)에서 하이퍼파라미터 튜닝(Hyperparameter Tuning)은 구조 발견(Structural Discovery), 통계적 일반화(Statistical Generalization), 실질적 효과성(Practical Effectiveness)을 향상시키는 모델 구성을 체계적으로 선택하는 과정이다. 학습 과정에서 자동으로 학습되는 모델 매개변수(Model Parameter)와 달리, 하이퍼파라미터(Hyperparameter)는 개별 학습 실행 이전에 설정되며 알고리즘 동작(Algorithmic Behavior), 모델 복잡도(Model Complexity), 최적화 절차(Optimization Procedure), 표현 특성(Representation Characteristic)을 제어한다.

비지도 학습에서 하이퍼파라미터 튜닝의 주요 과제는 사전에 정의된 목표 레이블(Target Label)이 존재하지 않는다는 점에서 발생한다. 지도 학습(Supervised Learning)은 검증 정확도(Validation Accuracy) 또는 예측 오차(Prediction Error)를 사용하여 모델 구성을 최적화할 수 있지만, 비지도 학습은 대안적인 평가 기준(Alternative Evaluation Criterion)에 의존해야 한다. 내부 평가 지표(Internal Metric), 사용 가능한 경우의 외부 검증(External Validation), 안정성 분석(Stability Analysis), 도메인별 요구사항(Domain-Specific Requirement)은 상호 보완적인 최적화 목적(Optimization Objective)을 제공한다.

군집화 알고리즘(Clustering Algorithm)에서 군집 수(Number of Clusters)는 가장 영향력이 큰 하이퍼파라미터 중 하나이다. K-평균(K-Means)은 학습 이전에 이러한 값을 지정해야 하며, 이는 발견되는 구조의 세분화 수준(Granularity)에 직접적인 영향을 미친다. 지나치게 적은 군집 수를 선택하면 서로 다른 범주가 병합될 수 있으며, 지나치게 많은 군집 수를 선택하면 의미 있는 그룹이 분할될 수 있다. 엘보 방법(Elbow Method), 실루엣 점수(Silhouette Score), 갭 통계량(Gap Statistic)은 적절한 군집 수를 결정하기 위한 정량적 지침(Quantitative Guidance)을 제공한다.

밀도 기반 군집화(Density-Based Clustering)는 서로 다른 하이퍼파라미터 요구사항을 도입한다. DBSCAN은 일반적으로 엡실론(Epsilon)으로 표현되는 이웃 반경(Neighborhood Radius)과 고밀도 영역(Dense Region)을 형성하는 데 필요한 최소 샘플 수(Minimum Number of Samples)에 주로 의존한다. 작은 이웃 반경은 군집의 과도한 분할(Fragmentation)과 잡음 할당(Noise Assignment)을 유발할 수 있으며, 큰 이웃 반경은 서로 다른 구조를 병합할 수 있다. 매개변수 선택(Parameter Selection)에서는 특성 스케일링(Feature Scaling)과 국소 밀도 변화(Local Density Variation)를 고려해야 한다.

가우시안 혼합 모델(Gaussian Mixture Model, GMM)은 혼합 성분 수(Number of Mixture Components), 공분산 구조(Covariance Structure), 정규화 강도(Regularization Strength), 초기화 전략(Initialization Strategy)에 대한 튜닝을 필요로 한다. 서로 다른 공분산 구성(Covariance Configuration)은 개별 성분의 기하학적 유연성(Geometric Flexibility)을 결정한다. 아카이케 정보 기준(Akaike Information Criterion, AIC)과 베이지안 정보 기준(Bayesian Information Criterion, BIC)은 통계적 설명 능력(Statistical Explanatory Capability)과 모델 복잡도 사이의 균형을 유지하고 과적합(Overfitting) 위험을 감소시킴으로써 적절한 모델 구성의 선택을 지원한다.

차원 축소 알고리즘(Dimensionality Reduction Algorithm) 역시 신중하게 선택된 하이퍼파라미터에 의존한다. 주성분 분석(Principal Component Analysis, PCA)은 유지할 성분 수(Number of Retained Components)를 결정해야 하며, t-SNE는 혼잡도(Perplexity), 학습률(Learning Rate), 최적화 반복 횟수(Optimization Iterations)를 포함한다. UMAP은 이웃 크기(Neighborhood Size), 최소 거리(Minimum Distance), 거리 측정 기준(Distance Metric)에 의존한다. 이러한 매개변수는 정보 보존(Information Preservation), 국소 연결성(Local Connectivity), 전역적 조직 구조(Global Organization), 학습된 표현의 해석 가능성(Interpretability)에 영향을 미친다.

오토인코더 기반 비지도 학습(Autoencoder-Based Unsupervised Learning)은 신경망 아키텍처(Neural Network Architecture) 및 최적화(Optimization)와 관련된 하이퍼파라미터를 도입한다. 잠재 차원성(Latent Dimensionality), 네트워크 깊이(Network Depth), 은닉층 너비(Hidden Layer Width), 학습률(Learning Rate), 배치 크기(Batch Size), 정규화 강도(Regularization Strength)는 표현 용량(Representation Capacity)을 결정한다. 과도한 표현 용량은 데이터 암기(Memorization)를 유발할 수 있으며, 불충분한 표현 용량은 압축된 표현(Compressed Representation) 내에서 의미 있는 정보를 보존하는 모델의 능력을 제한할 수 있다.

이상 탐지(Anomaly Detection)는 비정상 관측값(Abnormal Observation)의 희소성(Rarity)과 다양성(Diversity)을 반영하는 하이퍼파라미터 튜닝을 필요로 한다. 고립 숲(Isolation Forest)은 추정기 수(Number of Estimators), 표본 크기(Sample Size), 이상치 비율 설정(Contamination Setting)을 포함하는 반면, 국소 이상치 요인(Local Outlier Factor, LOF)은 이웃 크기에 크게 의존한다. 오토인코더 기반 접근 방식(Autoencoder-Based Approach)은 재구성 임계값(Reconstruction Threshold)을 필요로 한다. 이러한 구성은 탐지 민감도(Detection Sensitivity), 오경보 빈도(False Alarm Frequency), 정상 변동성(Normal Variability)과 실제 이상 현상(Genuine Anomaly) 사이의 구분에 영향을 미친다.

격자 탐색(Grid Search)은 사전에 정의된 하이퍼파라미터 값의 조합을 평가하는 체계적인 튜닝 전략(Tuning Strategy)이다. 모든 지정된 구성이 일관된 실험 조건(Experimental Condition)에서 검토되므로 재현성(Reproducibility)이 주요 장점이다. 그러나 하이퍼파라미터의 수와 후보 값(Candidate Value)의 수가 증가함에 따라 계산 자원 요구사항(Computational Resource Requirement)이 급격하게 증가한다. 따라서 복잡한 모델(Complex Model)과 대규모 데이터셋(Large-Scale Dataset)에서는 모든 조합을 평가하는 전수 탐색(Exhaustive Search)이 비효율적일 수 있다.

무작위 탐색(Random Search)은 가능한 모든 조합을 평가하는 대신 사전에 정의된 매개변수 분포(Parameter Distribution)로부터 모델 구성을 샘플링(Sampling)함으로써 이러한 한계를 해결한다. 이러한 접근 방식은 일부 하이퍼파라미터만이 모델 성능(Model Performance)에 강한 영향을 미치는 경우 특히 효과적이다. 학습률과 정규화 강도에 대한 로그 척도 분포(Logarithmic Distribution)를 포함하여 적절한 샘플링 분포(Sampling Distribution)를 선택하면 서로 다른 매개변수 척도(Parameter Scale)에 걸친 탐색 효율성을 향상시킬 수 있다.

베이지안 최적화(Bayesian Optimization)는 하이퍼파라미터 구성과 평가 결과(Evaluation Outcome) 사이의 관계를 나타내는 대리 모델(Surrogate Model)을 구축함으로써 더욱 적응적인 튜닝 전략(Adaptive Tuning Strategy)을 제공한다. 획득 함수(Acquisition Function)는 불확실한 영역에 대한 탐색(Exploration)과 유망한 구성에 대한 활용(Exploitation) 사이의 균형을 유지하면서 후속 실험(Subsequent Experiment)을 유도한다. 이러한 접근 방식은 경쟁력 있는 해(Competitive Solution)를 식별하는 데 필요한 고비용 학습 실행(Expensive Training Run)의 횟수를 감소시킬 수 있다.

연속 절반 제거(Successive Halving)와 하이퍼밴드(Hyperband)는 계산 자원(Computational Resource)을 점진적으로 할당함으로써 튜닝 효율성(Tuning Efficiency)을 향상시킨다. 후보 구성(Candidate Configuration)은 초기 단계에서 제한된 학습 예산(Training Budget)을 할당받으며, 낮은 성능을 나타내는 구성은 추가적인 자원이 할당되기 전에 제거된다. 이러한 방법은 초기 평가 결과(Early Evaluation Result)가 최종 모델 품질(Eventual Model Quality)을 신뢰성 있게 예측할 수 있다는 조건에서 신경망 기반 비지도 학습(Neural Unsupervised Learning)에 특히 유용하다.

검증 절차(Validation Procedure)는 하이퍼파라미터 선택(Hyperparameter Selection) 과정에서 과적합을 방지하기 위해 필수적이다. 동일한 평가 데이터셋(Evaluation Dataset)에 대한 반복적인 최적화는 특정 데이터셋의 특성(Dataset-Specific Characteristic)에 지나치게 의존하는 모델 구성을 생성할 수 있다. 독립적인 검증 및 테스트 분할(Independent Validation and Test Partition), 반복 재표본 추출(Repeated Resampling), 시간적 검증(Temporal Validation)은 일반화 능력(Generalization Capability)을 평가하는 데 도움을 준다. 또한 전처리 변환(Preprocessing Transformation)은 평가 데이터로부터 정보 누출(Information Leakage)이 발생하지 않도록 학습되어야 한다.

다목적 하이퍼파라미터 튜닝(Multi-Objective Hyperparameter Tuning)은 비지도 학습의 품질이 항상 단일 수치 점수(Numerical Score)로 표현될 수 없다는 점을 고려한다. 구조적 품질(Structural Quality), 모델 안정성(Model Stability), 재구성 정확도(Reconstruction Accuracy), 계산 효율성(Computational Efficiency), 해석 가능성(Interpretability)은 서로 경쟁하는 목적(Competing Objective)이 될 수 있다. 파레토 최적화(Pareto Optimization)는 서로 다른 절충 관계(Trade-Off)를 제공하는 모델 구성을 식별함으로써 응용 분야별 우선순위(Application-Specific Priority)와 운영 제약조건(Operational Constraint)에 따른 모델 선택을 가능하게 한다.

민감도 분석(Sensitivity Analysis)은 개별 하이퍼파라미터의 변화가 모델 동작(Model Behavior)과 평가 결과에 어떠한 영향을 미치는지를 분석한다. 극도로 좁은 매개변수 범위(Parameter Range)에서만 우수한 성능을 달성하는 구성은 더욱 넓은 범위에서 일관된 결과를 유지하는 구성보다 신뢰성이 낮을 수 있다. 서로 다른 무작위 시드(Random Seed)와 데이터 섭동(Data Perturbation)을 사용한 반복 실험(Repeated Experiment)은 강건한 동작 범위(Robust Operating Range)를 식별하고 불확실성(Uncertainty)을 정량화하는 데 도움을 준다.

실제 구현(Practical Implementation)에서는 사이킷런(Scikit-learn), 옵튜나(Optuna), 레이 튠(Ray Tune)과 같은 프레임워크(Framework)를 활용하여 매개변수 탐색(Parameter Exploration), 실험 추적(Experiment Tracking), 자원 할당(Resource Allocation)을 자동화할 수 있다. 사용자 정의 평가 함수(Custom Evaluation Function)는 내부 군집화 평가 지표(Internal Clustering Metric), 재구성 오차(Reconstruction Error), 별도 검증 데이터의 우도(Held-out Likelihood), 결합 목적 함수(Combined Objective)를 사용한 최적화를 가능하게 한다. 매개변수 구성, 무작위 시드, 실행 환경(Execution Environment), 평가 결과를 기록하는 것은 재현성과 체계적인 비교(Systematic Comparison)를 지원한다.

궁극적으로 효과적인 하이퍼파라미터 튜닝(Hyperparameter Tuning)은 탐색 효율성(Exploration Efficiency), 통계적 신뢰성(Statistical Reliability), 구조적 타당성(Structural Validity), 배포 요구사항(Deployment Requirement) 사이의 균형을 유지해야 한다. 가장 높은 개별 평가 점수를 달성한 구성이 반드시 가장 적절한 해(Solution)를 의미하는 것은 아니다. 강건한 튜닝 프레임워크(Robust Tuning Framework)는 상호 보완적인 평가 지표, 독립적 검증(Independent Validation), 민감도 분석(Sensitivity Analysis), 도메인 전문 지식(Domain Expertise)을 통합하여 안정적이고 의미 있으며 운영 측면에서 효과적인 비지도 학습 모델(Unsupervised Learning Model)을 식별한다.

## 07.05 Visualization Strategies [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

비지도 학습(Unsupervised Learning)에서 시각화 전략(Visualization Strategy)은 발견된 구조를 해석하고, 모델 품질(Model Quality)을 평가하며, 분석 결과(Analytical Finding)를 전달하기 위한 필수적인 메커니즘을 제공한다. 예측 결과를 알려진 목표값(Known Target)과 직접 비교할 수 있는 지도 학습(Supervised Learning)과 달리, 비지도 학습은 복잡한 데이터셋(Complex Dataset) 내부에 존재하는 숨겨진 관계(Hidden Relationship), 분포 패턴(Distribution Pattern), 구조적 불일치(Structural Inconsistency), 잠재적 이상 현상(Potential Anomaly)을 발견하기 위해 시각적 탐색(Visual Exploration)에 의존하는 경우가 많다.

효과적인 시각화(Visualization)는 기반 데이터의 차원성(Dimensionality)과 통계적 특성(Statistical Characteristic)을 이해하는 것에서 시작된다. 일반적으로 고차원 관측값(High-Dimensional Observation)은 정보 손실(Information Loss) 없이 2차원 또는 3차원 공간에 직접 표현될 수 없다. 따라서 시각화 전략은 투영 기법(Projection Technique)에 의해 발생하는 한계를 인식하면서 차원 축소(Dimensionality Reduction), 구조 보존(Structural Preservation), 해석 가능성(Interpretability), 계산 효율성(Computational Efficiency) 사이의 균형을 유지해야 한다.

산점도(Scatter Plot)는 군집화 분석(Clustering Analysis)을 위한 가장 기본적인 시각화 방법 중 하나이다. 개별 관측값(Observation)은 선택된 특성(Selected Feature) 또는 차원이 축소된 표현(Reduced-Dimensional Representation)에 따라 배치되며, 색상을 통해 발견된 군집 할당(Cluster Assignment)을 구분한다. 산점도는 군집 분리도(Cluster Separation), 중첩(Overlap), 밀도 변화(Density Variation), 고립된 관측값(Isolated Observation)을 보여준다. 그러나 투영 공간(Projected Space)에서 나타나는 분리 현상이 반드시 원래의 특성 공간(Original Feature Space)에서도 분리되어 있음을 의미하지는 않는다.

주성분 분석(Principal Component Analysis, PCA)은 고차원 관측값을 최대 분산(Maximum Variance)과 관련된 방향으로 투영함으로써 선형 시각화 전략(Linear Visualization Strategy)을 제공한다. 처음 두 개 또는 세 개의 주성분(Principal Component)을 시각화하면 연구자는 지배적인 패턴(Dominant Pattern)과 관계를 분석할 수 있다. 설명 분산 비율(Explained Variance Ratio)은 얼마나 많은 정보가 유지되는지를 나타내며, 생성된 시각화 결과가 원래의 데이터셋(Original Dataset)을 적절하게 표현하는지를 판단하는 데 도움을 준다.

t-SNE와 같은 비선형 차원 축소 방법(Nonlinear Dimensionality Reduction Method)은 복잡한 데이터셋을 위한 대안적인 시각화 기능을 제공한다. t-SNE는 국소 이웃 관계(Local Neighborhood Relationship)를 강조함으로써 선형 투영(Linear Projection)이 포착하지 못하는 구조를 발견할 수 있다. 그러나 분리된 그룹 사이의 거리, 시각적으로 나타나는 군집 크기(Cluster Size), 상대적 밀도(Relative Density)는 원래의 관계를 정확하게 표현하지 못할 수 있다. 따라서 결론을 도출하기 전에 다양한 매개변수 구성(Parameter Configuration)을 검토해야 한다.

균일 다양체 근사 및 투영(Uniform Manifold Approximation and Projection, UMAP)은 고차원 표현(High-Dimensional Representation)을 시각화하기 위한 또 다른 접근 방식을 제공한다. 이웃 크기(Neighborhood Size)와 최소 거리(Minimum Distance) 매개변수는 국소 연결성(Local Connectivity)과 보다 광범위한 구조적 조직(Structural Organization) 사이의 균형에 영향을 미친다. UMAP은 대규모 데이터셋(Large-Scale Dataset), 학습된 임베딩(Learned Embedding), 복잡한 다양체(Complex Manifold)를 탐색하는 데 특히 유용하지만, 전역적 기하 관계(Global Geometric Relationship)는 여전히 신중하게 해석해야 한다.

덴드로그램(Dendrogram)은 계층적 군집화 알고리즘(Hierarchical Clustering Algorithm)을 위한 특화된 시각화 도구이다. 이는 연속적인 병합(Merging) 또는 분할(Splitting) 연산을 트리 형태의 구조(Tree-Like Structure)로 표현함으로써 관측값과 그룹 사이의 중첩된 계층적 관계(Nested Relationship)를 보여준다. 일반적으로 가지 사이의 수직 거리는 비유사도(Dissimilarity) 또는 연결 기준값(Linkage Value)을 나타낸다. 서로 다른 절단 임계값(Cutting Threshold)을 검토하면 연구자는 다양한 군집 수(Number of Clusters)와 계층적 조직 구조(Hierarchical Organization)를 분석할 수 있다.

히트맵(Heatmap)은 색상 강도(Color Intensity)를 통해 수치적 관계(Numerical Relationship)를 간결하게 표현한다. 비지도 학습에서는 거리 행렬(Distance Matrix), 유사도 행렬(Similarity Matrix), 특성 상관관계(Feature Correlation), 군집별 특성(Cluster-Specific Characteristic)을 시각화하는 데 자주 사용된다. 군집 할당 또는 계층적 관계(Hierarchical Relationship)에 따라 관측값의 순서를 재배열하면 기존 산점도에서 드러나지 않을 수 있는 블록 구조(Block Structure), 중첩 그룹(Overlapping Group), 체계적 의존 관계(Systematic Dependency)를 발견할 수 있다.

실루엣 플롯(Silhouette Plot)은 내부 군집화 평가 결과(Internal Clustering Evaluation Result)를 직접적으로 시각화한다. 개별 실루엣 계수(Silhouette Coefficient)는 군집 할당에 따라 그룹화되며, 이를 통해 관측값 사이의 응집도(Cohesion)와 분리도(Separation)의 변화를 확인할 수 있다. 음수 계수(Negative Coefficient)는 잠재적으로 부적절한 할당을 식별하며, 군집별 플롯 너비의 차이는 군집에 속한 관측값 수(Membership Size)의 차이를 나타낸다. 이러한 플롯은 국소적인 구조적 취약점(Localized Structural Weakness)을 드러냄으로써 전체 실루엣 점수(Aggregate Silhouette Score)를 보완한다.

밀도 시각화 기법(Density Visualization Technique)은 연속적인 특성 공간(Continuous Feature Space)에서 관측값의 분포를 보여준다. 히스토그램(Histogram), 커널 밀도 추정(Kernel Density Estimation), 등고선 플롯(Contour Plot), 밀도 지도(Density Map)는 관측값이 집중된 영역(Concentrated Region), 분포 경계(Distribution Boundary), 저밀도 영역(Low-Density Area)을 식별하는 데 도움을 준다. 이러한 표현은 추정된 분포(Estimated Distribution)와 관측 데이터 특성(Observed Data Characteristic) 사이의 관계를 보여주기 때문에 밀도 기반 군집화(Density-Based Clustering)와 확률적 모델(Probabilistic Model)을 평가하는 데 특히 유용하다.

이상 탐지 시각화(Anomaly Detection Visualization)는 정상 관측값(Normal Observation)과 잠재적인 비정상 동작(Abnormal Behavior)을 구별하는 데 중점을 둔다. 이상 점수 분포(Anomaly Score Distribution), 임계값 플롯(Threshold Plot), 재구성 오차 히스토그램(Reconstruction Error Histogram), 시간적 모니터링 차트(Temporal Monitoring Chart)는 탐지 모델(Detection Model)이 관측값을 어떻게 구분하는지를 보여준다. 결정 임계값(Decision Threshold) 주변의 점수 분포를 분석하면 연구자는 불확실성(Uncertainty)을 이해하고, 오경보 위험(False Alarm Risk)을 평가하며, 적절한 운영 조건(Operating Condition)을 식별할 수 있다.

학습된 표현의 시각화(Learned Representation Visualization)는 심층 비지도 학습(Deep Unsupervised Learning)에서 특히 중요하다. 오토인코더 잠재 공간(Autoencoder Latent Space), 재구성된 관측값(Reconstructed Observation), 임베딩 투영(Embedding Projection)은 표현 품질(Representation Quality)에 대한 근거를 제공한다. 원래의 입력(Original Input)과 재구성된 출력(Reconstructed Output)을 비교하면 정보 손실과 체계적인 재구성 실패(Systematic Reconstruction Failure)를 확인할 수 있으며, 잠재 공간 시각화(Latent Space Visualization)는 명시적인 지도(Explicit Supervision) 없이 의미 있는 의미론적 관계(Semantic Relationship)가 형성되는지를 분석하는 데 도움을 준다.

하이퍼파라미터 튜닝(Hyperparameter Tuning)은 평가 지형(Evaluation Landscape)의 시각화를 통해 지원될 수 있다. 선형 플롯(Line Plot), 히트맵(Heatmap), 평행 좌표 플롯(Parallel Coordinate Plot), 최적화 이력 차트(Optimization History Chart)는 매개변수 구성과 모델 성능(Model Performance) 사이의 관계를 보여준다. 이러한 표현은 민감한 매개변수(Sensitive Parameter), 안정적인 동작 영역(Stable Operating Region), 상충하는 목적(Competing Objective)을 식별하는 데 도움을 준다. 반복적인 실험 결과(Repeated Experimental Result)를 시각화하면 개별 평가 점수(Evaluation Score)가 드러내지 못하는 변동성(Variability)도 확인할 수 있다.

비교 시각화(Comparative Visualization)는 일관된 실험 조건(Experimental Condition)과 그래픽 표현 조건(Graphical Condition)을 필요로 한다. 후보 모델(Candidate Model)은 적절한 경우 비교 가능한 데이터셋, 투영 방법(Projection Method), 축 척도(Axis Scale), 색상 할당(Color Assignment), 샘플링 절차(Sampling Procedure)를 사용해야 한다. 독립적으로 수행된 차원 축소 과정은 좌표 변환(Coordinate Transformation)이나 구조적 왜곡(Structural Distortion)을 발생시킬 수 있다. 일관된 시각화 설정(Visualization Setting)은 오해를 유발하는 비교를 줄이고 정성적 모델 평가(Qualitative Model Assessment)의 신뢰성(Reliability)을 향상시킨다.

대화형 시각화(Interactive Visualization)는 사용자가 발견된 구조를 동적으로 분석할 수 있도록 함으로써 분석 능력(Analytical Capability)을 확장한다. 관측값 필터링(Observation Filtering), 개별 샘플 검사(Individual Sample Inspection), 임계값 조정(Threshold Adjustment), 군집 소속 관계(Cluster Membership) 탐색은 복잡한 데이터셋에 대한 상세한 분석을 지원한다. 맷플롯립(Matplotlib), 시본(Seaborn), 플로틀리(Plotly)와 같은 파이썬 라이브러리(Python Library)는 실질적인 구현 기능(Implementation Capability)을 제공하며, 특화된 임베딩 시각화 도구(Embedding Visualization Tool)는 더욱 대규모의 분석 작업 흐름(Analytical Workflow)을 지원한다.

산업용 시각화 전략(Industrial Visualization Strategy)은 확장성(Scalability), 해석 가능성(Interpretability), 운영 요구사항(Operational Requirement)을 고려해야 한다. 제조 공정 모니터링(Manufacturing Process Monitoring), 고객 세분화(Customer Segmentation), 로봇 센서 분석(Robotic Sensor Analysis), 인프라 이상 탐지(Infrastructure Anomaly Detection)는 각각 학습된 구조에 대한 서로 다른 표현 방식을 요구한다. 데이터 집계(Aggregation), 대표 표본 추출(Representative Sampling), 점진적 시각화(Incremental Visualization)는 엔지니어링 의사결정(Engineering Decision-Making)과 지속적인 모니터링(Continuous Monitoring)에 필요한 정보를 보존하면서 계산 오버헤드(Computational Overhead)를 감소시킬 수 있다.

궁극적으로 시각화 전략(Visualization Strategy)은 비지도 학습에서 정량적 평가(Quantitative Evaluation)를 대체하는 것이 아니라 보완해야 한다. 내부 평가 지표(Internal Metric), 외부 검증(External Validation), 안정성 분석(Stability Analysis), 계산 성능 벤치마킹(Computational Benchmarking)은 시각적 패턴(Visual Pattern)만으로는 확립할 수 없는 근거를 제공한다. 신뢰할 수 있는 평가 프레임워크(Evaluation Framework)는 적절한 시각화 방법(Visualization Method)을 재현 가능한 실험(Reproducible Experiment) 및 도메인 지식(Domain Knowledge)과 통합함으로써 발견된 구조가 해석 가능하고, 통계적으로 유의미하며(Statistically Meaningful), 실질적으로 유용하도록(Practically Useful) 보장한다.
