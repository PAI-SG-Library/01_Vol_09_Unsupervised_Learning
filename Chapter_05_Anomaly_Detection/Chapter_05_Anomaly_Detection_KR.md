**Volume 09. Unsupervised Learning**

# 05. Anomaly Detection

## 05.00 What is Anomaly

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

이상(Anomaly)은 데이터셋(Dataset)이나 시스템(System)의 예상되는 동작에서 상당히 벗어나는 관측값(Observation), 사건(Event) 또는 패턴(Pattern)을 의미한다. 기계학습(Machine Learning)에서 이상은 가용 데이터로부터 학습된 지배적인 패턴(Dominant Pattern)으로 충분히 설명할 수 없는 비정상적인 특성을 나타낸다. 이상 탐지(Anomaly Detection)는 이러한 편차(Deviation)를 자동으로 식별하여, 지능형 시스템(Intelligent System)이 모든 비정상 상태에 대한 사전 정의 없이도 예상하지 못한 상황을 인식할 수 있도록 하는 것을 목표로 한다.

이상 탐지(Anomaly Detection)는 비정상적인 사건이 드물고 예측하기 어려우며 레이블링(Labeling)이 쉽지 않다는 점에서 비지도학습(Unsupervised Learning)에서 특히 중요하다. 사전에 식별된 범주에 의존하는 지도 분류(Supervised Classification)와 달리, 비지도 이상 탐지(Unsupervised Anomaly Detection)는 데이터의 내재적 구조(Intrinsic Structure)를 분석하여 비정상적인 특성을 발견한다. 일반적으로 정상 관측값(Normal Observation)이 데이터의 대부분을 구성하며, 이상 관측값(Anomalous Observation)은 구별 가능한 특성을 나타낸다는 가정을 기반으로 한다.

이상(Anomaly)의 정의는 운영 맥락(Operational Context)과 관측 환경의 통계적 특성(Statistical Characteristics)에 크게 의존한다. 특정 운영 조건에서 비정상으로 간주되는 측정값이 다른 조건에서는 완전히 정상적인 값일 수 있다. 예를 들어, 모터 온도(Motor Temperature)의 상승은 일반적인 운영 상태에서는 기계적 열화(Mechanical Degradation)를 나타낼 수 있지만, 고부하(Heavy Loading) 상태에서는 예상되는 동작일 수 있다. 따라서 이상 탐지는 환경적 조건과 운영 조건을 함께 고려해야 한다.

이상(Anomaly)은 일반적으로 개별 이상(Point Anomaly), 맥락적 이상(Contextual Anomaly), 집단적 이상(Collective Anomaly)으로 분류된다. 개별 이상은 하나의 관측값이 데이터셋 내의 다른 관측값과 상당히 다른 특성을 나타낼 때 발생한다. 비정상적으로 큰 금융 거래(Financial Transaction), 예상하지 못한 압력 측정값(Pressure Measurement), 극단적인 진동 진폭(Vibration Amplitude) 등이 대표적인 사례이다. 개별 이상은 통계적 편차(Statistical Deviation), 거리 측정(Distance Measurement), 확률 추정(Probability Estimation)을 통해 식별할 수 있다.

맥락적 이상(Contextual Anomaly)은 특정 맥락에서만 관측값이 비정상적인 특성을 나타낼 때 발생한다. 맥락 정보(Contextual Information)에는 시간, 지리적 위치(Geographical Location), 운영 모드(Operating Mode), 환경 조건(Environmental Condition), 변수 간 관계 등이 포함될 수 있다. 예를 들어, 산업 생산 과정에서 높은 전력 소비(Electrical Consumption)는 정상적인 현상일 수 있지만, 계획된 가동 중단 시간(Scheduled Downtime)에 동일한 전력 소비가 발생한다면 장비 오작동(Equipment Malfunction)이나 비효율적인 자원 활용(Resource Utilization)을 나타낼 수 있다.

집단적 이상(Collective Anomaly)은 개별 관측값이 정상적으로 보이더라도 관측값의 집단이나 시퀀스(Sequence)가 비정상적인 동작을 나타낼 때 발생한다. 이러한 이상은 시계열 데이터(Time-Series Data), 네트워크 통신(Network Communication), 산업 제어 시스템(Industrial Control System)에서 빈번하게 발생한다. 일련의 미세한 변동(Fluctuation)은 점진적인 기계적 열화(Mechanical Degradation)를 나타낼 수 있으며, 개별적으로는 정상적인 네트워크 활동의 비정상적인 조합은 조직적인 보안 사고(Security Incident)를 나타낼 수 있다.

이상(Anomaly)을 반드시 오류(Error)나 고장(Failure)으로 해석해서는 안 된다. 일부 이상은 측정 잡음(Measurement Noise), 손상된 데이터 기록(Corrupted Record), 센서 오작동(Sensor Malfunction)을 나타내지만, 다른 이상은 이전에 알려지지 않았던 운영 조건, 새롭게 등장하는 추세(Emerging Trend), 가치 있는 과학적 발견(Scientific Discovery)을 보여줄 수 있다. 이상 탐지는 통계적 또는 구조적으로 비정상적인 관측값을 식별하지만, 실제 중요성을 판단하기 위해서는 도메인 지식(Domain Knowledge), 맥락적 해석(Contextual Interpretation), 추가적인 조사가 필요하다.

통계 기반 이상 탐지(Statistical Anomaly Detection)는 평균(Mean), 분산(Variance), 표준편차(Standard Deviation), 확률분포(Probability Distribution)와 같은 특성을 활용하여 정상 동작(Normal Behavior)에 대한 수학적 설명을 구성한다. 추정된 분포(Estimated Distribution)에서 상당히 벗어나는 관측값에는 더 높은 이상 점수(Anomaly Score)가 부여된다. Z-점수(Z-score) 기법은 관측값과 기준 모집단(Reference Population)의 평균 사이의 표준화된 거리(Standardized Distance)를 측정하는 대표적인 기초 사례이다.

거리 기반 이상 탐지(Distance-Based Anomaly Detection)는 특징 공간(Feature Space)에서 관측값 사이의 기하학적 관계(Geometric Relationship)를 평가한다. 정상 관측값은 일반적으로 유사한 다른 관측값이 존재하는 영역에 분포하는 반면, 이상 관측값은 상대적으로 고립된 위치에 나타날 수 있다. K-최근접 이웃(K-Nearest Neighbors) 기반 기법은 인접한 표본(Neighboring Sample)까지의 거리를 측정하고, 주변 데이터와의 거리가 사전에 설정되거나 동적으로 추정된 임계값(Threshold)을 초과하는 관측값을 식별한다.

밀도 기반 이상 탐지(Density-Based Anomaly Detection)는 국소 이웃 영역(Local Neighborhood) 내에서 관측값의 집중도(Concentration)를 분석함으로써 이러한 원리를 확장한다. 특정 관측값 주변의 밀도(Density)가 인접 영역의 밀도보다 상당히 낮다면 해당 관측값은 이상으로 간주될 수 있다. 국소 이상치 인자(Local Outlier Factor, LOF)는 상대적인 국소 밀도(Relative Local Density)를 평가하여 서로 다른 밀도와 복잡한 분포를 가진 여러 군집(Cluster)이 존재하는 데이터셋에서도 이상을 식별할 수 있도록 한다.

고립 포레스트(Isolation Forest)는 무작위 특징 분할(Randomized Feature Partitioning)을 통해 개별 관측값을 고립시키는 상대적인 난이도에 기반한 대안적 접근법을 제시한다. 비정상적인 관측값은 특징 공간(Feature Space)에서 희소하거나 독특한 영역에 위치하기 때문에 일반적으로 더 적은 분할 연산(Partitioning Operation)만으로 고립될 수 있다. 이러한 접근법은 확률분포를 명시적으로 추정하거나 관측값 쌍 사이의 거리(Pairwise Distance)를 계산하지 않고도 이상을 탐지할 수 있는 계산 효율적인 메커니즘(Mechanism)을 제공한다.

오토인코더 기반 이상 탐지(Autoencoder-Based Anomaly Detection)는 신경망(Neural Network)을 활용하여 주로 정상 데이터로 구성된 데이터의 압축 표현(Compressed Representation)을 학습한다. 학습 과정에서 오토인코더(Autoencoder)는 잠재 표현(Latent Representation)을 통해 입력 관측값(Input Observation)을 재구성하는 방법을 학습한다. 이상 입력(Anomalous Input)의 특성이 학습된 패턴과 다를 경우 더 큰 재구성 오차(Reconstruction Error)가 발생할 수 있다. 그러나 재구성 품질(Reconstruction Quality)은 모델 용량(Model Capacity), 학습 조건(Training Condition), 이상의 특성에 따라 달라진다.

시계열 이상 탐지(Time-Series Anomaly Detection)는 비정상적인 동작을 분석하는 과정에 시간적 의존성(Temporal Dependency)을 도입한다. 시간적 모델(Temporal Model)은 관측값을 독립적으로 평가하는 대신 추세(Trend), 주기성(Periodicity), 순차적 관계(Sequential Relationship), 시스템 동역학(System Dynamics)의 변화를 분석한다. 예측된 동작에서 예상하지 못한 편차가 발생하거나, 급격한 변화(Abrupt Change)가 나타나거나, 기존 패턴에서 지속적으로 벗어나는 현상은 새롭게 발생하는 고장, 운영 장애(Operational Disturbance), 비정상적인 환경 조건을 나타낼 수 있다.

이상 탐지 시스템(Anomaly Detection System)은 일반적으로 예상되는 동작으로부터 벗어난 정도를 나타내는 수치적 이상 점수(Numerical Anomaly Score)를 생성한다. 결정 임계값(Decision Threshold)은 이러한 연속적인 점수(Continuous Score)를 운영상의 판단(Operational Judgment)으로 변환한다. 적절한 임계값을 선택하려면 거짓 양성(False Positive)과 거짓 음성(False Negative) 사이의 균형을 고려해야 한다. 지나치게 높은 민감도(Sensitivity)는 불필요한 경보(Alert)를 발생시키며, 불충분한 민감도는 중요한 비정상 사건이 탐지되지 못하는 결과를 초래할 수 있다.

이상 탐지의 효과성(Effectiveness)은 데이터 품질(Data Quality), 특징 표현(Feature Representation), 모델 가정(Model Assumption), 정상 동작의 안정성(Stability)에 의존한다. 고차원 데이터(High-Dimensional Data)는 정상 관측값과 이상 관측값 사이의 의미 있는 차이를 불분명하게 만들 수 있으며, 변화하는 운영 환경(Operational Environment)은 이전에 학습된 패턴을 더 이상 유효하지 않게 만들 수 있다. 특징 스케일링(Feature Scaling), 차원 축소(Dimensionality Reduction), 강건한 전처리(Robust Preprocessing), 지속적인 모니터링(Continuous Monitoring)은 탐지 신뢰성(Detection Reliability)을 향상시킬 수 있다.

산업용 이상 탐지(Industrial Anomaly Detection)는 예지 정비(Predictive Maintenance), 제조 품질 검사(Manufacturing Quality Inspection), 자율 로봇공학(Autonomous Robotics), 사이버 보안(Cybersecurity), 금융 사기 탐지(Financial Fraud Detection), 인프라 모니터링(Infrastructure Monitoring)을 지원한다. 미세한 편차가 심각한 고장으로 발전하기 전에 식별함으로써 지능형 모니터링 시스템(Intelligent Monitoring System)은 운영 중단(Operational Disruption)을 줄이고, 안전성을 향상시키며, 예방적 의사결정(Preventive Decision-Making)을 지원할 수 있다. 탐지 결과가 중대한 조치를 유발하는 경우에는 인간의 검증(Human Verification)이 여전히 필수적이다.

궁극적으로 이상 탐지(Anomaly Detection)는 비지도학습(Unsupervised Learning)을 복잡한 시스템(Complex System) 내부에서 예상하지 못한 동작을 발견하기 위한 실용적인 메커니즘으로 발전시킨다. 통계 기반(Statistical-Based), 거리 기반(Distance-Based), 밀도 기반(Density-Based), 고립 기반(Isolation-Based), 재구성 기반(Reconstruction-Based), 시간 기반(Temporal-Based) 접근법은 비정상성(Abnormality)에 대한 상호 보완적인 관점을 제공한다. 이러한 접근법의 통합은 새롭게 발생하는 위험(Emerging Risk)을 인식할 수 있는 적응형(Adaptive), 신뢰성 있는(Reliable), 맥락 인식형(Context-Aware) 인공지능 시스템(Artificial Intelligence System)을 구축하기 위한 기반을 형성한다.

## 05.01 Statistical Methods

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

통계 기반 이상 탐지(Statistical Methods for Anomaly Detection)는 데이터셋(Dataset)의 예상되는 통계적 특성(Statistical Characteristics)에서 벗어나는 편차(Deviation)를 분석하여 비정상적인 관측값(Observation)을 식별한다. 이러한 기법은 기술통계(Descriptive Statistics), 확률분포(Probability Distribution), 통계적 추론(Statistical Inference)을 활용하여 정상 동작(Normal Behavior)에 대한 수학적 표현(Mathematical Representation)을 구축한다. 설정된 통계적 가정(Statistical Assumption)에서 상당히 벗어나는 관측값은 추가적인 조사가 필요한 잠재적 이상(Potential Anomaly)으로 간주된다.

통계 기반 이상 탐지(Statistical Anomaly Detection)의 근본적인 가정은 정상 관측값(Normal Observation)이 일반적으로 식별 가능한 통계적 분포(Statistical Distribution)를 따르거나 일관된 통계적 특성(Statistical Property)을 나타낸다는 것이다. 이상 관측값(Anomalous Observation)은 상대적으로 낮은 확률(Low Probability)이나 극단적인 편차(Extreme Deviation)와 관련된 영역에서 빈번하게 나타난다. 이러한 편차를 정량화(Quantification)함으로써 통계적 기법은 예상되는 동작과 비정상적인 사건을 구별하기 위한 해석 가능한 메커니즘(Interpretable Mechanism)을 제공한다.

기술통계(Descriptive Statistics)는 관측 데이터(Observed Data)의 분포를 이해하기 위한 기반을 제공한다. 평균(Mean)은 데이터셋의 중심 경향(Central Tendency)을 나타내며, 분산(Variance)과 표준편차(Standard Deviation)는 중심값(Central Value) 주변에 분포하는 관측값의 산포도(Dispersion)를 설명한다. 데이터셋이 상대적으로 안정적인 통계적 특성을 나타내는 경우, 이러한 측정값은 정상 동작에서 상당히 벗어나는 관측값을 식별하기 위한 기준 경계(Reference Boundary)를 설정하는 데 활용될 수 있다.

표준점수(Standard Score)라고도 불리는 Z-점수(Z-score)는 이상 탐지에서 가장 널리 활용되는 통계적 기법 중 하나이다. Z-점수는 개별 관측값(Individual Observation)과 기준 분포(Reference Distribution)의 평균 사이의 거리를 표준편차 단위로 측정한다. 원시 관측값(Raw Observation)을 표준화된 수치(Standardized Numerical Value)로 변환함으로써 Z-점수는 서로 다른 측정 단위(Measurement Unit), 스케일(Scale), 통계적 특성을 가진 변수(Variable) 사이의 의미 있는 비교를 가능하게 한다.

Z-점수(Z-score)는 수학적으로 Z = (x − μ) / σ로 표현되며, 여기서 x는 개별 관측값(Individual Observation), μ는 모집단 평균(Population Mean), σ는 모집단 표준편차(Population Standard Deviation)를 나타낸다. 모집단 모수(Population Parameter)를 사용할 수 없는 경우에는 표본 평균(Sample Mean)과 표본 표준편차(Sample Standard Deviation)를 추정값(Estimate)으로 활용할 수 있다. 계산된 표준화 값(Standardized Value)은 기준 평균(Reference Mean)으로부터 벗어난 편차의 크기(Magnitude)와 방향(Direction)을 모두 나타낸다.

양의 Z-점수(Positive Z-score)는 관측값이 기준 평균보다 크다는 것을 의미하며, 음의 Z-점수(Negative Z-score)는 관측값이 기준 평균보다 작다는 것을 의미한다. Z-점수가 0이라는 것은 관측값이 평균과 동일하다는 것을 나타낸다. Z-점수의 절댓값(Absolute Value)은 방향과 관계없이 통계적 편차(Statistical Deviation)의 정도를 측정한다. 따라서 충분히 큰 절댓값의 Z-점수를 가진 관측값은 사전에 정의된 탐지 기준(Detection Criterion)에 따라 잠재적 이상(Potential Anomaly)으로 분류될 수 있다.

관측값이 근사적으로 가우시안 분포(Gaussian Distribution)를 따르는 경우, 경험 법칙(Empirical Rule)은 표준화된 편차(Standardized Deviation)를 해석하기 위한 유용한 기반을 제공한다. 전체 관측값의 약 68.27%는 평균으로부터 1 표준편차 이내에 존재하며, 95.45%는 2 표준편차 이내에, 99.73%는 3 표준편차 이내에 존재한다. 따라서 이러한 분포 가정(Distributional Assumption)에서는 평균으로부터 3 표준편차를 초과하는 관측값이 상대적으로 드물게 나타난다.

일반적으로 활용되는 이상 탐지 기준(Anomaly Detection Criterion)은 Z-점수의 절댓값이 3을 초과하는 관측값을 잠재적 이상으로 분류하는 것이다. 그러나 응용 분야마다 서로 다른 통계적 분포, 운영 요구사항(Operational Requirement), 위험 허용 수준(Risk Tolerance)을 가지므로 이러한 임계값(Threshold)이 모든 상황에서 최적인 것은 아니다. 낮은 임계값은 탐지 민감도(Detection Sensitivity)를 증가시키지만 과도한 오경보(False Alarm)를 발생시킬 수 있으며, 높은 임계값은 민감도를 감소시켜 의미 있는 편차를 놓칠 수 있다.

예를 들어, 정상 작동 온도(Operating Temperature)의 평균이 섭씨 60도이고 표준편차가 섭씨 5도인 산업용 모터(Industrial Motor)를 고려할 수 있다. 관측된 온도가 섭씨 80도인 경우 Z-점수는 4가 된다. 이러한 관측값은 일반적인 3 표준편차 임계값(Three-Standard-Deviation Threshold)을 초과하므로 비정상적인 운영 조건(Abnormal Operating Condition)을 나타낼 수 있다. 그러나 해당 모터에서 기계적 고장(Mechanical Failure)이 발생했다고 결론을 내리기 전에 실제 운영 맥락(Operational Context)을 분석해야 한다.

Z-점수 기법(Z-score Method)의 중요한 장점 중 하나는 계산적 단순성(Computational Simplicity)이다. 기준 평균과 표준편차를 계산하는 데 상대적으로 제한된 컴퓨팅 자원(Computational Resource)만 필요하며, 이후의 이상 점수 산정(Anomaly Scoring)도 효율적으로 수행할 수 있다. 이러한 특성으로 인해 Z-점수 기반 탐지는 계산 효율성(Computational Efficiency)이 중요한 실시간 모니터링(Real-Time Monitoring), 임베디드 시스템(Embedded System), 산업용 엣지 컴퓨팅(Industrial Edge Computing), 대규모 데이터 처리(Large-Scale Data Processing) 환경에 적합하다.

이러한 단순성에도 불구하고 기존의 Z-점수 기반 탐지(Conventional Z-score Detection)는 평균과 표준편차가 이상치(Outlier)의 영향을 받기 때문에 극단적인 관측값(Extreme Observation)에 민감하다. 기준 데이터셋(Reference Dataset)에 이상 관측값이 포함되면 추정된 평균(Estimated Mean)이 이동하고 표준편차가 증가할 수 있다. 이러한 데이터 오염(Data Contamination)은 비정상적인 관측값의 외견상 통계적 편차를 감소시켜 실제 이상(Genuine Anomaly)을 탐지하기 어렵게 만들 수 있다.

강건한 통계적 기법(Robust Statistical Method)은 기존의 통계적 추정량(Statistical Estimator)을 극단적인 관측값에 덜 민감한 측정값으로 대체함으로써 이러한 한계를 해결한다. 수정된 Z-점수(Modified Z-score)는 중앙값(Median)과 일반적으로 MAD로 약칭되는 중앙값 절대편차(Median Absolute Deviation)를 활용한다. 기준 데이터가 정규분포(Normal Distribution)를 따르는 경우, 수정된 Z-점수는 MAD가 0보다 크다는 조건에서 M = 0.6745(x − median) / MAD로 표현할 수 있다.

통계 기반 이상 탐지(Statistical Anomaly Detection)는 일반적으로 IQR로 약칭되는 사분위 범위(Interquartile Range)를 활용할 수도 있다. 사분위 범위는 제3사분위수(Third Quartile, Q3)와 제1사분위수(First Quartile, Q1) 사이의 차이를 측정한다. 일반적인 경계값인 Q1 − 1.5 × IQR과 Q3 + 1.5 × IQR의 범위를 벗어나는 관측값은 잠재적 이상치(Potential Outlier)로 식별된다. 기존의 Z-점수 임계값 설정(Z-score Thresholding)과 달리, 이러한 기법은 관측값이 정규분포를 따른다는 가정을 요구하지 않는다.

다변량 통계 기반 이상 탐지(Multivariate Statistical Anomaly Detection)는 이러한 원리를 상호작용하는 여러 변수(Interacting Variable)를 포함하는 데이터셋으로 확장한다. 특정 관측값은 개별적으로 허용 가능한 특징값(Feature Value)을 나타내면서도 측정값의 조합에서는 비정상적인 특성을 나타낼 수 있다. 마할라노비스 거리(Mahalanobis Distance)는 여러 변수의 공분산 구조(Covariance Structure)를 반영하여 독립적인 단변량 Z-점수(Univariate Z-score) 계산으로는 인식하기 어려운 비정상적인 관계를 통계 기반 탐지 시스템이 식별할 수 있도록 한다.

동적 환경(Dynamic Environment)에서 이동 Z-점수(Rolling Z-score) 기법은 최근 관측값으로 구성된 이동 윈도우(Moving Window)를 활용하여 통계적 기준값(Statistical Reference Value)을 계산한다. 이러한 접근법은 이상 탐지 시스템이 운영 동작, 환경 조건, 시간적 추세(Temporal Trend)의 점진적인 변화에 적응할 수 있도록 한다. 그러나 부적절한 윈도우 크기(Window Size)나 통제되지 않은 기준선 갱신(Baseline Update)은 지속적인 이상(Persistent Anomaly)이 정상 동작의 통계적 표현에 포함되는 문제를 발생시킬 수 있다.

실용적인 Z-점수 구현(Practical Z-score Implementation)을 위해서는 신중한 전처리(Preprocessing), 적절한 기준 데이터 선택(Reference Data Selection), 임계값 보정(Threshold Calibration), 수치적 안정성 관리(Numerical Stability Management)가 필요하다. 결측 관측값(Missing Observation), 0에 가까운 표준편차(Near-Zero Standard Deviation), 분포의 비대칭성(Distributional Asymmetry), 변화하는 운영 조건을 명시적으로 처리해야 한다. 신뢰할 수 있는 기준 레이블(Reference Label)이 존재하는 경우에는 정밀도(Precision), 재현율(Recall), 오경보율(False Alarm Rate), 도메인별 운영 요구사항을 활용하여 탐지 성능(Detection Performance)을 평가해야 한다.

통계적 기법(Statistical Method)은 비지도학습(Unsupervised Learning)에서 이상 탐지를 위한 근본적이고 해석 가능한 기반(Interpretable Foundation)을 구축한다. Z-점수 기반 기법은 모든 비선형 이상(Nonlinear Anomaly), 맥락적 이상(Contextual Anomaly), 고차원 이상(High-Dimensional Anomaly)을 충분히 포착할 수는 없지만, 산업 응용 분야(Industrial Application)를 위한 가치 있는 기준 모델(Baseline Model)을 제공한다. 거리 기반 기법(Distance-Based Method), 밀도 기반 기법(Density-Based Method), 딥러닝 기법(Deep Learning Method)과의 통합은 더욱 포괄적이고 적응적이며 신뢰성 있는 이상 탐지 시스템(Anomaly Detection System)의 구축을 지원한다.

## 05.02 Distance Based Methods

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

거리 기반 이상 탐지(Distance-Based Anomaly Detection)는 다차원 특징 공간(Multidimensional Feature Space)에서 관측값(Observation)과 다른 관측값 사이의 기하학적 관계(Geometric Relationship)를 분석하여 비정상적인 관측값을 식별한다. 기본적인 가정은 정상 관측값(Normal Observation)이 일반적으로 유사한 특성을 가진 다른 관측값과 가까운 위치에 존재하는 반면, 이상 관측값(Anomalous Observation)은 상대적으로 고립된 위치에 존재한다는 것이다. 따라서 거리 측정(Distance Measurement)은 레이블링된 학습 데이터(Labeled Training Data) 없이 비정상적인 동작을 식별하기 위한 정량적 기반(Quantitative Foundation)을 제공한다.

사전에 정의된 확률분포(Probability Distribution)에 의존하는 경우가 많은 통계 기반 이상 탐지(Statistical Anomaly Detection)와 달리, 거리 기반 접근법(Distance-Based Approach)은 관측값의 공간적 구조(Spatial Organization)를 직접 평가한다. 이러한 기법은 데이터의 기저 분포(Underlying Data Distribution)가 알려지지 않았거나 불규칙하거나 여러 운영 패턴(Operating Pattern)으로 구성된 경우에 특히 유용하다. 이러한 기법의 효과성은 적절한 거리 척도(Distance Metric)를 통해 의미 있는 유사성(Similarity)과 차이점(Difference)을 표현할 수 있는지에 따라 달라진다.

일반적으로 KNN으로 약칭되는 K-최근접 이웃(K-Nearest Neighbors)은 비지도 이상 탐지(Unsupervised Anomaly Detection)에 적용할 수 있는 대표적인 거리 기반 기법(Distance-Based Technique)이다. KNN은 지도 분류(Supervised Classification) 및 회귀(Regression) 알고리즘으로 널리 알려져 있지만, 기본적인 이웃 탐색 메커니즘(Neighborhood Search Mechanism)은 클래스 레이블(Class Label)과 독립적으로 동작할 수 있다. 이상 탐지에서 KNN은 관측값과 가장 가까운 이웃 관측값 사이의 거리를 평가하여 비정상성(Abnormality)의 정도를 추정한다.

KNN 기반 이상 탐지(KNN-Based Anomaly Detection)의 기본 원리는 정상 관측값이 일반적으로 유사한 다른 관측값을 포함하는 이웃 영역(Neighborhood)에 존재한다는 것이다. 반면, 이상 관측값은 특징 공간(Feature Space)에서 상대적으로 희소하거나 고립된 영역(Sparse or Isolated Region)에 위치할 수 있다. 지정된 수의 이웃 관측값을 찾는 데 필요한 거리를 측정함으로써 알고리즘(Algorithm)은 개별 관측값이 주변 데이터 구조(Surrounding Data Structure)에서 얼마나 크게 벗어나는지를 추정한다.

관측값 사이의 관계를 정량화(Quantification)하기 위해 다양한 거리 척도(Distance Metric)를 활용할 수 있다. 유클리드 거리(Euclidean Distance)는 다차원 공간(Multidimensional Space)에서 두 점 사이의 직선 거리를 측정하며, 맨해튼 거리(Manhattan Distance)는 개별 특징 차원(Feature Dimension)에 대한 차이의 절댓값을 합산하여 계산한다. 민코프스키 거리(Minkowski Distance)는 유클리드 거리와 맨해튼 거리를 모두 특수한 사례로 포함하는 일반화된 수학적 공식(Generalized Mathematical Formulation)을 제공한다.

적절한 거리 척도(Distance Metric)의 선택은 데이터셋(Dataset)의 특성과 개별 특징(Feature)이 가지는 운영상의 의미에 따라 달라진다. 유클리드 거리(Euclidean Distance)는 연속적인 수치 측정값(Continuous Numerical Measurement)에 적합한 경우가 많으며, 맨해튼 거리(Manhattan Distance)는 특정 고차원 환경(High-Dimensional Environment)이나 격자형 환경(Grid-Like Environment)에서 장점을 제공할 수 있다. 코사인 거리(Cosine Distance)는 벡터의 크기보다 방향(Vector Orientation)의 차이를 평가하므로 텍스트 표현(Text Representation)과 정규화된 임베딩(Normalized Embedding)에 유용하다.

KNN 기반 이상 탐지(KNN-Based Anomaly Detection)는 일반적으로 기준 데이터셋(Reference Dataset) 내에서 각 관측값에 대한 K개의 최근접 이웃(Nearest Neighbor)을 식별하는 과정으로 시작한다. 이후 K번째 최근접 이웃까지의 거리 또는 K개의 모든 이웃 관측값에 대한 평균 거리(Average Distance)를 활용하여 이상 점수(Anomaly Score)를 계산할 수 있다. 더 큰 거리값은 주변 관측값으로부터 더 높은 고립도(Isolation)를 나타내며, 결과적으로 기준 데이터에 비해 비정상적일 가능성이 더 높다는 것을 의미한다.

매개변수 K(Parameter K)는 이상 점수 산정(Anomaly Scoring) 과정에서 고려하는 이웃 관측값의 수를 결정하며 탐지 성능(Detection Performance)에 상당한 영향을 미친다. 작은 K 값은 매우 국소적인 관계(Localized Relationship)를 강조하지만, 측정 잡음(Measurement Noise)과 무작위 변동(Random Fluctuation)에 대한 민감도(Sensitivity)를 증가시킬 수 있다. 큰 K 값은 더욱 광범위한 이웃 정보(Neighborhood Information)를 반영하여 완만한 이상 점수를 생성하지만, 미세한 국소 이상(Local Anomaly)을 놓치거나 규모가 작은 정상 군집(Normal Cluster)에 부당하게 높은 이상 점수를 부여할 수 있다.

특징 스케일링(Feature Scaling)은 거리 계산(Distance Calculation)이 개별 변수(Variable)의 수치적 크기에 직접적인 영향을 받기 때문에 필수적인 전처리 연산(Preprocessing Operation)이다. 수치 범위(Numerical Range)가 큰 특징은 운영상의 중요성(Operational Significance)이 낮더라도 거리 측정에 지배적인 영향을 미칠 수 있다. 표준화(Standardization), 최소-최대 정규화(Min-Max Normalization), 강건한 스케일링(Robust Scaling)은 비교 가능한 특징 표현(Feature Representation)을 구축하고 개별 변수가 이상 점수에 불균형적인 영향을 미치는 것을 방지한다.

모터 온도(Motor Temperature), 진동 진폭(Vibration Amplitude), 전류(Electrical Current), 회전 속도(Rotational Speed)를 지속적으로 수집하는 산업용 모니터링 시스템(Industrial Monitoring System)을 고려할 수 있다. 개별 측정값은 허용 가능한 운영 범위(Operating Range) 내에 존재할 수 있지만, 이러한 측정값의 결합 특성(Combined Characteristic)은 과거 운영 패턴(Historical Operating Pattern)과 상당히 다를 수 있다. KNN 기반 이상 탐지는 이전에 관측된 정상 운영 조건(Normal Operating Condition)으로부터의 다차원 거리(Multidimensional Distance)를 측정하여 이러한 비정상적인 조합을 식별할 수 있다.

KNN에서 생성되는 이상 점수(Anomaly Score)는 일반적으로 즉각적인 이진 분류(Binary Classification)가 아니라 연속적인 수치 측정값(Continuous Numerical Measurement)이다. 따라서 정상 관측값과 잠재적 이상(Potential Anomaly)을 구별하기 위한 결정 임계값(Decision Threshold)을 설정해야 한다. 임계값은 경험적 백분위수(Empirical Percentile), 예상 오염 비율(Expected Contamination Ratio), 과거 운영 데이터(Historical Operating Data), 도메인별 위험 요구사항(Domain-Specific Risk Requirement)을 활용하여 결정할 수 있다. 적절한 임계값 보정(Threshold Calibration)은 오경보(False Alarm)와 미탐지(Missed Detection)를 제어하는 데 필수적이다.

거리 기반 이상 탐지(Distance-Based Anomaly Detection)의 주요 한계 중 하나는 차원의 저주(Curse of Dimensionality)이다. 특징 차원(Feature Dimension)의 수가 증가함에 따라 관측값 사이의 거리가 점차 유사해질 수 있으며, 이로 인해 정상 관측값과 이상 관측값을 구별하는 능력이 감소한다. 주성분 분석(Principal Component Analysis, PCA)과 오토인코더 기반 표현 학습(Autoencoder-Based Representation Learning)과 같은 차원 축소 기법(Dimensionality Reduction Technique)은 이웃 기반 이상 탐지(Neighborhood-Based Anomaly Detection)의 효과성을 향상시킬 수 있다.

계산 복잡도(Computational Complexity)는 실용적인 KNN 구현(Practical KNN Implementation)에서 고려해야 하는 또 다른 중요한 요소이다. 무차별 탐색(Brute-Force Search)은 각 질의 관측값(Query Observation)을 모든 기준 관측값(Reference Observation)과 비교해야 하므로 대규모 데이터셋에서 상당한 계산 비용(Computational Cost)을 발생시킨다. KD-트리(KD-Tree)와 볼 트리(Ball Tree)와 같은 공간 인덱싱 구조(Spatial Indexing Structure)는 적절한 차원 조건에서 탐색을 가속할 수 있으며, 근사 최근접 이웃 알고리즘(Approximate Nearest-Neighbor Algorithm)은 대규모 특징 공간을 위한 확장 가능한 대안(Scalable Alternative)을 제공한다.

KNN 기반 이상 탐지(KNN-Based Anomaly Detection)는 정상 관측값이 상당히 다른 국소 밀도(Local Density)를 나타내는 경우에도 어려움을 겪을 수 있다. 희소하지만 정상적인 군집(Sparse but Legitimate Cluster)에 속하는 관측값은 밀집된 군집(Dense Cluster)에 위치하는 관측값보다 더 높은 이상 점수를 부여받을 수 있다. 이러한 한계는 절대적인 거리 측정(Absolute Distance Measurement)에만 의존하지 않고 상대적인 이웃 밀도(Relative Neighborhood Density)를 평가하는 국소 이상치 인자(Local Outlier Factor, LOF)와 같은 밀도 기반 기법(Density-Based Technique)의 필요성을 제시한다.

실용적인 구현(Practical Implementation)을 위해서는 기준 데이터셋(Reference Dataset), 특징 변환(Feature Transformation), 이웃 매개변수(Neighborhood Parameter), 이상 임계값(Anomaly Threshold)을 신중하게 관리해야 한다. 학습 관측값(Training Observation)의 이상 점수를 산정할 때는 거리가 인위적으로 감소하는 것을 방지하기 위해 자기 자신과의 일치(Self-Match)를 이웃 계산(Neighborhood Calculation)에서 제외해야 한다. 신뢰할 수 있는 검증 데이터(Validation Data)가 존재하는 경우에는 정밀도(Precision), 재현율(Recall), 정밀도-재현율 곡선(Precision-Recall Curve), 오경보율(False Alarm Rate), 계산 지연시간(Computational Latency)을 활용하여 탐지 성능을 평가해야 한다.

거리 기반 이상 탐지(Distance-Based Anomaly Detection)는 예지 정비(Predictive Maintenance), 제조 품질 검사(Manufacturing Quality Inspection), 자율 로봇공학(Autonomous Robotics), 금융 사기 탐지(Financial Fraud Detection), 인프라 모니터링(Infrastructure Monitoring)을 포함한 다양한 산업 응용 분야(Industrial Application)를 지원한다. 비정상적인 다차원 관계(Multidimensional Relationship)를 식별하는 능력은 독립적인 통계적 임계값(Statistical Threshold)이나 사전에 정의된 분류 규칙(Classification Rule)만으로 비정상적인 동작을 충분히 설명할 수 없는 시스템에서 높은 활용 가치를 제공한다.

궁극적으로 KNN 기반 이상 탐지(KNN-Based Anomaly Detection)는 기하학적 관계(Geometric Relationship)를 통해 비정상적인 동작(Abnormal Behavior)을 이해하기 위한 직관적이고 해석 가능한 기반(Intuitive and Interpretable Foundation)을 제공한다. 이러한 기법의 효과성은 특징 표현(Feature Representation), 차원성(Dimensionality), 이웃 선택(Neighborhood Selection), 컴퓨팅 자원(Computational Resource)에 의존하지만, 여전히 가치 있는 비지도학습 기법(Unsupervised Learning Technique)으로 활용된다. 통계 기반 기법(Statistical Method), 밀도 기반 기법(Density-Based Method), 표현 학습 기법(Representation Learning Method)과의 통합은 더욱 포괄적이고 신뢰성 있는 이상 탐지 아키텍처(Anomaly Detection Architecture)의 구축을 가능하게 한다.

## 05.03 Density Based Methods

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

밀도 기반 이상 탐지(Density-Based Anomaly Detection)는 주변 이웃 영역(Neighborhood) 내에 존재하는 데이터 포인트(Data Point)의 집중도(Concentration)를 분석하여 비정상적인 관측값(Observation)을 식별한다. 관측값 사이의 절대적인 거리(Absolute Distance)를 주로 평가하는 기존의 거리 기반 기법(Distance-Based Method)과 달리, 밀도 기반 접근법(Density-Based Approach)은 인접 표본(Neighboring Sample)의 상대적인 분포(Relative Distribution)를 고려한다. 이러한 특성은 복잡한 구조(Complex Structure)와 이질적인 밀도(Heterogeneous Density)를 포함하는 데이터셋(Dataset)에서 이상을 식별할 수 있도록 한다.

밀도 기반 이상 탐지(Density-Based Anomaly Detection)의 근본적인 가정은 정상 관측값(Normal Observation)이 일반적으로 주변 이웃 관측값과 유사한 국소 밀도(Local Density)를 나타낸다는 것이다. 반면, 이상 관측값(Anomalous Observation)은 주변 데이터의 집중도가 상당히 낮은 영역에 위치할 수 있다. 일률적인 전역 경계(Global Boundary)를 적용하는 대신 국소 밀도 관계(Local Density Relationship)를 비교함으로써 이러한 기법은 비정상적인 동작(Abnormal Behavior)을 식별하기 위한 유연한 메커니즘(Flexible Mechanism)을 제공한다.

일반적으로 LOF로 약칭되는 국소 이상치 인자(Local Outlier Factor)는 개별 관측값(Individual Observation)의 상대적 비정상성(Relative Abnormality)을 정량화하도록 설계된 대표적인 밀도 기반 이상 탐지 알고리즘(Density-Based Anomaly Detection Algorithm)이다. LOF는 특정 관측값의 국소 밀도를 평가하고 이를 최근접 이웃(Nearest Neighbor)의 국소 밀도와 비교한다. 이러한 비교를 통해 알고리즘은 실제 국소 이상(Local Anomaly)과 자연적으로 희소한 영역(Sparse Region)에 속하는 정상 관측값을 구별할 수 있다.

국소 밀도(Local Density)의 개념은 데이터셋이 관측값의 집중도가 상당히 다른 여러 군집(Cluster)을 포함하는 경우에 특히 중요하다. 희소하지만 정상적인 군집(Sparse but Legitimate Cluster)에 위치한 데이터 포인트는 기존의 거리 기반 기준(Distance-Based Criterion)에 따라 이상으로 판단될 수 있다. LOF는 관측값을 전체 데이터셋과 비교하는 데만 의존하지 않고, 해당 관측값이 바로 주변의 이웃 영역(Immediate Neighborhood)과 일관성을 유지하는지를 평가함으로써 이러한 한계를 해결한다.

LOF 알고리즘(LOF Algorithm)은 선택된 거리 척도(Distance Metric)를 활용하여 각 관측값의 최근접 이웃(Nearest Neighbor)을 식별하는 과정으로 시작한다. 매개변수 K(Parameter K)는 밀도 추정(Density Estimation) 과정에서 고려되는 이웃 영역의 크기(Neighborhood Size)를 결정한다. K-거리(K-Distance)라고 불리는 K번째 최근접 이웃까지의 거리는 국소 이웃 영역(Local Neighborhood)을 정의하기 위한 기준 경계(Reference Boundary)를 설정한다. 동일한 경계 거리(Boundary Distance)에 위치한 관측값도 이웃 영역에 포함될 수 있다.

도달 가능 거리(Reachability Distance)는 국소 밀도 추정(Local Density Estimation)의 안정성(Stability)을 향상시키는 LOF의 핵심 구성요소(Fundamental Component)이다. 관측값 p와 o 사이의 도달 가능 거리는 관측값 o의 K-거리와 p 및 o 사이의 실제 거리(Actual Distance) 중 최댓값(Maximum Value)으로 정의된다. 이러한 수학적 공식(Mathematical Formulation)은 서로 가까운 위치에 존재하는 관측값 사이의 작은 거리에 대한 과도한 민감도(Sensitivity)를 감소시키고, 더욱 일관된 밀도 비교(Density Comparison)를 위한 기반을 제공한다.

일반적으로 LRD로 약칭되는 국소 도달 가능 밀도(Local Reachability Density)는 특정 데이터 포인트 주변에 존재하는 관측값의 추정 집중도(Estimated Concentration)를 나타낸다. 이는 해당 관측값과 인접 표본(Neighboring Sample) 사이의 평균 도달 가능 거리(Average Reachability Distance)의 역수(Reciprocal)로 계산된다. 높은 국소 도달 가능 밀도는 더욱 밀집된 이웃 영역(Dense Neighborhood)을 나타내는 반면, 낮은 밀도는 해당 관측값이 주변 데이터로부터 상대적으로 떨어져 있음을 의미한다.

국소 이상치 인자(Local Outlier Factor)는 이웃 관측값의 국소 도달 가능 밀도와 평가 대상 관측값의 국소 도달 가능 밀도 사이의 비율(Ratio)을 평균하여 계산된다. 수학적으로 LOF(p)는 관측값 p의 모든 이웃 관측값 o에 대한 LRD(o) / LRD(p)의 평균값(Average Value)으로 표현된다. 이러한 비율은 평가 대상 관측값의 밀도와 주변 이웃 관측값의 밀도 사이에 존재하는 상대적인 차이(Relative Difference)를 나타낸다.

LOF 값이 약 1이라는 것은 해당 관측값이 주변 이웃 관측값과 유사한 국소 밀도(Local Density)를 가진다는 것을 의미한다. 1보다 상당히 큰 값은 해당 관측값이 상대적으로 희소한 영역에 위치하며 잠재적 이상(Potential Anomaly)일 수 있음을 나타낸다. 1보다 작은 값은 해당 관측값이 주변 이웃 관측값보다 높은 국소 밀도를 가진다는 것을 의미한다. 그러나 신뢰성 있는 이상 식별(Anomaly Identification)을 보장하는 보편적인 LOF 임계값(Universal LOF Threshold)은 존재하지 않는다.

이웃 매개변수 K(Neighborhood Parameter K)는 LOF 기반 이상 탐지(LOF-Based Anomaly Detection)의 민감도(Sensitivity)와 안정성(Stability)에 상당한 영향을 미친다. 작은 이웃 영역 크기는 매우 국소적인 밀도 변화(Localized Density Variation)를 강조하지만, 잡음(Noise)과 무작위 변동(Random Fluctuation)에 대한 민감도를 증가시킬 수 있다. 큰 이웃 영역 크기는 더욱 광범위한 구조적 정보(Structural Information)를 반영하지만 미세한 이상(Subtle Anomaly)을 불분명하게 만들 수 있다. 적절한 K 값을 선택하려면 군집 크기(Cluster Size), 데이터 특성(Data Characteristic), 운영 목표(Operational Objective)를 고려해야 한다.

LOF는 이웃 영역을 구성하고 국소 밀도를 추정하기 위해 거리 계산(Distance Calculation)에 의존하므로 특징 스케일링(Feature Scaling)이 필수적이다. 상대적으로 큰 수치 범위(Numerical Range)를 가진 변수(Variable)는 이웃 관계(Neighborhood Relationship)에 지배적인 영향을 미치고 이상 점수(Anomaly Score)를 왜곡할 수 있다. 표준화(Standardization), 정규화(Normalization), 강건한 스케일링(Robust Scaling)은 비교 가능한 특징 표현(Feature Representation)을 구축하는 데 도움을 주며, 도메인별 특징 가중치 부여(Domain-Specific Feature Weighting)는 운영상 중요한 비정상성과 관련된 측정값을 강조할 수 있다.

서로 다른 온도(Temperature), 진동(Vibration), 압력(Pressure), 전류(Electrical Current) 분포를 특징으로 하는 여러 생산 모드(Production Mode)에서 작동하는 산업용 제조 시스템(Industrial Manufacturing System)을 고려할 수 있다. 전역적으로 적용되는 거리 임계값(Global Distance Threshold)은 사용 빈도가 낮은 운영 모드(Operating Mode)의 관측값을 이상으로 잘못 분류할 수 있다. LOF는 각 관측값을 해당 관측값이 속한 이웃 영역에 상대적으로 평가함으로써 정상적인 운영 변화(Legitimate Operating Variation)와 비정상적인 장비 동작(Abnormal Equipment Behavior)을 구별하는 능력을 향상시킬 수 있다.

고차원 특징 공간(High-Dimensional Feature Space)은 거리 집중 현상(Distance Concentration)으로 인해 최근접 이웃 관계(Nearest-Neighbor Relationship)의 의미가 감소할 수 있다는 점에서 상당한 문제를 발생시킨다. 관련성이 낮거나 중복된 특징(Irrelevant or Redundant Feature)은 국소 밀도 추정값(Local Density Estimate)을 더욱 왜곡할 수 있다. 주성분 분석(Principal Component Analysis, PCA)과 같은 차원 축소 기법(Dimensionality Reduction Method), 특징 선택(Feature Selection), 오토인코더 기반 표현 학습(Autoencoder-Based Representation Learning)은 이상 관련 정보(Anomaly-Related Information)가 충분히 보존된다는 조건에서 이웃 영역의 품질(Neighborhood Quality)을 향상시킬 수 있다.

계산 복잡도(Computational Complexity)는 LOF 구현(LOF Implementation)에서 고려해야 하는 또 다른 중요한 요소이다. 기존의 이웃 탐색(Neighborhood Search)은 대규모 데이터셋(Large-Scale Dataset)을 처리할 때 상당한 컴퓨팅 자원(Computational Resource)을 요구할 수 있다. KD-트리(KD-Tree)와 볼 트리(Ball Tree)를 포함하는 공간 인덱싱 구조(Spatial Indexing Structure)는 적절한 차원 조건(Dimensional Condition)에서 최근접 이웃 탐색(Nearest-Neighbor Search)을 가속할 수 있다. 근사 최근접 이웃 기법(Approximate Nearest-Neighbor Technique)은 확장성(Scalability)을 향상시킬 수 있지만, 근사 오차(Approximation Error)가 밀도 추정값과 이상 점수에 영향을 미칠 수 있다.

실용적인 LOF 구현(Practical LOF Implementation)에서는 이상치 탐지(Outlier Detection)와 신규성 탐지(Novelty Detection)를 구별해야 한다. 이상치 탐지는 이웃 관계를 구축하는 데 사용된 데이터셋 내부의 비정상적인 관측값을 평가하는 반면, 신규성 탐지는 이전에 관측되지 않은 새로운 관측값(Unseen Observation)을 기존의 기준 데이터셋(Reference Dataset)과 비교하여 평가한다. 사이킷런(Scikit-learn)의 LocalOutlierFactor는 novelty 매개변수(Novelty Parameter)를 통해 이러한 운영 모드를 지원하며, 각 모드에 따라 서로 다른 예측 인터페이스(Prediction Interface)와 점수 산정 인터페이스(Scoring Interface)를 제공한다.

이상 임계값 보정(Anomaly Threshold Calibration)과 성능 평가(Performance Evaluation)는 신뢰성 있는 배포(Reliable Deployment)를 위해 필수적이다. 경험적 점수 분포(Empirical Score Distribution), 오염 비율 추정값(Contamination Estimate), 과거 고장 기록(Historical Failure Record), 운영상 위험 요구사항(Operational Risk Requirement)은 임계값 선택(Threshold Selection)의 기준으로 활용될 수 있다. 신뢰할 수 있는 레이블(Label)이 존재하는 경우에는 정밀도(Precision), 재현율(Recall), 정밀도-재현율 곡선(Precision-Recall Curve), 오경보율(False Alarm Rate), 탐지 지연시간(Detection Latency)이 유용한 평가 기준(Evaluation Criterion)을 제공한다. 레이블이 없는 환경(Unlabeled Environment)에서는 추가적인 도메인 검증(Domain Validation)과 전문가 조사(Expert Investigation)가 필요하다.

밀도 기반 이상 탐지(Density-Based Anomaly Detection)는 예지 정비(Predictive Maintenance), 제조 품질 검사(Manufacturing Quality Inspection), 사이버 보안(Cybersecurity), 금융 모니터링(Financial Monitoring), 자율 로봇공학(Autonomous Robotics), 인프라 관리(Infrastructure Management)를 지원한다. LOF는 정상 동작(Normal Behavior)이 여러 운영 패턴(Operating Pattern)과 이질적인 국소 밀도(Heterogeneous Local Density)를 나타내는 환경에서 특히 중요한 장점을 제공한다. 통계적 기법(Statistical Method), 고립 포레스트(Isolation Forest), 심층 표현 학습(Deep Representation Learning)과의 통합은 더욱 적응적이고 신뢰성 있는 비지도 이상 탐지 시스템(Unsupervised Anomaly Detection System)의 구축을 가능하게 한다.

## 05.04 Isolation Forest

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

고립 포레스트(Isolation Forest)는 비정상적인 관측값(Abnormal Observation)이 나머지 데이터로부터 얼마나 쉽게 고립될 수 있는지를 측정하여 이상을 식별하는 비지도 이상 탐지 알고리즘(Unsupervised Anomaly Detection Algorithm)이다. 통계 기반 기법(Statistical Method), 거리 기반 기법(Distance-Based Method), 밀도 기반 기법(Density-Based Method)과 달리, 고립 포레스트는 정상 확률분포(Normal Probability Distribution)나 이웃 밀도(Neighborhood Density)를 명시적으로 추정하지 않는다. 대신 이상 관측값이 쉽게 고립될 수 있는 독특한 특성(Distinctive Characteristic)을 나타내는 경향을 활용한다.

고립 포레스트(Isolation Forest)의 기본 원리는 이상(Anomaly)이 상대적으로 드물게 발생하며 정상 관측값(Normal Observation)과 다른 특징값(Feature Value) 또는 특징 조합(Feature Combination)을 가진다는 가정에 기반한다. 정상 관측값은 유사한 표본(Sample)이 다수 존재하는 영역에 위치하는 경우가 많으므로 개별적으로 고립시키기가 더욱 어렵다. 반면, 이상 관측값은 특징 공간(Feature Space)에서 상대적으로 희소하거나 독특한 영역에 위치하므로 일반적으로 더 적은 분할 연산(Partitioning Operation)을 필요로 한다.

고립 포레스트(Isolation Forest)는 고립 트리(Isolation Tree)라고 불리는 무작위 이진 트리(Randomized Binary Tree)의 앙상블(Ensemble)을 구축한다. 각 트리는 데이터셋(Dataset)에서 무작위로 선택된 부분집합(Subset)에 대해 특정 특징을 선택하고, 관측된 최솟값(Minimum Value)과 최댓값(Maximum Value) 사이에서 무작위 분할값(Random Split Value)을 생성하여 재귀적으로 분할(Recursive Partitioning)을 수행한다. 이러한 분할 과정은 개별 관측값이 고립되거나 사전에 정의된 최대 트리 깊이(Maximum Tree Depth)에 도달하거나 추가적인 의미 있는 분할이 불가능해질 때까지 계속된다.

관측값의 경로 길이(Path Length)는 고립 트리(Isolation Tree) 내부에서 해당 관측값의 종단 노드(Terminal Node)에 도달하기까지 필요한 분할 연산의 횟수를 나타낸다. 독특한 특성을 가진 관측값은 상대적으로 짧은 경로 길이(Shorter Path Length)를 생성하는 경향이 있는 반면, 정상 관측값은 일반적으로 더 많은 분할 연산을 필요로 한다. 고립 포레스트는 여러 무작위 트리(Randomized Tree)에서 생성된 경로 길이를 분석함으로써 개별 관측값의 상대적 비정상성(Relative Abnormality)을 추정한다.

개별 고립 트리(Individual Isolation Tree)는 분할 결정(Partitioning Decision)이 무작위로 선택된 특징과 분할값에 의존하기 때문에 불안정한 결과(Unstable Result)를 생성할 수 있다. 고립 포레스트(Isolation Forest)는 독립적으로 무작위화된 여러 트리를 구축하는 앙상블 학습(Ensemble Learning)을 통해 이러한 한계를 해결한다. 여러 트리에서 계산된 경로 길이를 평균화(Averaging)함으로써 개별적인 무작위 결정(Random Decision)의 영향을 감소시키고 더욱 안정적인 이상 점수(Anomaly Score) 추정값을 제공한다.

이상 점수(Anomaly Score)는 수학적으로 s(x, n) = 2\^(−E[h(x)] / c(n))으로 표현된다. 여기서 E[h(x)]는 포레스트(Forest) 전체에서 관측값 x의 기대 경로 길이(Expected Path Length)를 나타내며, c(n)은 n개의 관측값을 포함하는 이진 탐색 트리(Binary Search Tree)에서 실패한 탐색(Unsuccessful Search)의 기대 경로 길이를 나타낸다. 이러한 정규화(Normalization)는 서로 다른 부분 표본 크기(Subsample Size)에서 얻어진 경로 길이를 비교 가능한 수치 범위(Comparable Numerical Range) 내에서 해석할 수 있도록 한다.

1에 가까운 이상 점수(Anomaly Score)는 해당 관측값이 상대적으로 빠르게 고립되며 중요한 이상(Significant Anomaly)일 가능성이 있음을 나타낸다. 0.5에 가까운 점수는 기대 기준값(Expected Reference Value)과 유사한 경로 길이를 나타내는 반면, 상당히 낮은 점수는 일반적으로 고립시키기 어려운 관측값을 의미한다. 이러한 점수는 장비 고장(Equipment Failure)이나 기타 비정상적인 사건(Abnormal Event)의 보정된 확률(Calibrated Probability)이 아니라 상대적 비정상성(Relative Abnormality)을 나타낸다.

무작위 부분 표본 추출(Random Subsampling)은 고립 포레스트(Isolation Forest)의 계산 효율성(Computational Efficiency)에 기여하는 중요한 특성이다. 알고리즘은 전체 데이터셋을 활용하여 모든 트리를 구축하는 대신 일반적으로 상대적으로 작은 관측값의 부분집합을 선택한다. 이러한 전략은 학습 비용(Training Cost)과 메모리 요구사항(Memory Requirement)을 감소시키는 동시에 중복 관측값(Redundant Observation)과 밀집된 정상 영역(Densely Populated Normal Region)의 영향을 제한함으로써 이상 고립(Anomaly Isolation) 성능을 잠재적으로 향상시킬 수 있다.

고립 트리(Isolation Tree)의 수와 부분 표본 크기(Subsample Size)는 탐지 성능(Detection Performance)에 영향을 미치는 중요한 하이퍼파라미터(Hyperparameter)이다. 트리의 수를 증가시키면 일반적으로 점수 안정성(Score Stability)이 향상되지만 컴퓨팅 자원 요구사항(Computational Requirement)도 증가한다. 작은 부분 표본은 계산 효율성을 향상시키고 독특한 관측값을 강조할 수 있는 반면, 큰 부분 표본은 더욱 복잡한 데이터 구조(Complex Data Structure)를 보존하고 특정 조건에서 탐지 성능을 향상시킬 수 있다.

오염 매개변수(Contamination Parameter)는 데이터셋 내부에 존재한다고 가정하는 이상 관측값의 비율을 나타내며, 일반적으로 결정 임계값(Decision Threshold)을 설정하는 데 활용된다. 사이킷런(Scikit-learn)의 IsolationForest 추정기(Estimator)는 자동 임계값 결정(Automatic Threshold Determination) 또는 명시적으로 지정된 오염 비율(Contamination Ratio)을 지원한다. 부정확한 오염 비율 가정(Contamination Assumption)은 기본적인 이상 순위(Anomaly Ranking)가 여전히 유용한 정보를 제공하는 경우에도 과도한 오경보(False Alarm)나 미탐지(Missed Detection)를 발생시킬 수 있다.

K-최근접 이웃(K-Nearest Neighbors, KNN)과 국소 이상치 인자(Local Outlier Factor, LOF)와 달리, 고립 포레스트(Isolation Forest)는 관측값 쌍 사이의 거리 계산(Pairwise Distance Calculation)에 직접적으로 의존하지 않는다. 따라서 개별 특징에 대한 독립적인 선형 스케일 재조정(Linear Rescaling)이 기본적인 분할 원리(Partitioning Principle)를 근본적으로 변화시키지 않으므로 기존의 특징 스케일링(Feature Scaling)은 일반적으로 상대적 중요성이 낮다. 그럼에도 불구하고 관련성이 낮은 특징(Irrelevant Feature), 부적절한 인코딩(Inappropriate Encoding), 결측값(Missing Value), 중복 측정값(Redundant Measurement)은 무작위 분할(Randomized Partitioning)의 효과성에 부정적인 영향을 미칠 수 있다.

모터 온도(Motor Temperature), 진동 진폭(Vibration Amplitude), 전류(Electrical Current), 회전 속도(Rotational Speed), 유압(Hydraulic Pressure)을 수집하는 산업용 모니터링 시스템(Industrial Monitoring System)을 고려할 수 있다. 정상 운영 조건(Normal Operating Condition)은 이러한 측정값의 반복적인 조합을 생성하는 반면, 진행 중인 기계적 고장(Developing Mechanical Failure)은 비정상적인 조합을 생성할 수 있다. 고립 포레스트는 발생 가능한 모든 고장 조건(Failure Condition)에 대한 레이블링된 사례(Labeled Example)를 요구하지 않고도 상대적으로 짧은 고립 경로(Isolation Path)를 통해 이러한 관측값을 식별할 수 있다.

고립 포레스트(Isolation Forest)는 여러 기존 이웃 기반 이상 탐지 알고리즘(Neighborhood-Based Anomaly Detection Algorithm)과 비교하여 우수한 계산적 특성(Computational Characteristic)을 제공한다. 트리의 수가 T이고 부분 표본 크기가 ψ인 경우, 기대 학습 복잡도(Expected Training Complexity)는 약 O(Tψ log ψ)이며, 개별 관측값의 이상 점수 산정(Anomaly Scoring)은 일반적으로 O(T log ψ)의 연산을 필요로 한다. 이러한 특성은 고립 포레스트를 대규모 모니터링(Large-Scale Monitoring), 산업용 분석(Industrial Analytics), 자원 제약형 컴퓨팅 환경(Resource-Constrained Computing Environment)에 적합한 알고리즘으로 만든다.

이러한 장점에도 불구하고 기존의 고립 포레스트(Conventional Isolation Forest)는 축 정렬 분할 메커니즘(Axis-Aligned Partitioning Mechanism)과 관련된 한계를 가진다. 개별 특징 차원(Feature Dimension)을 따라 수행되는 무작위 분할(Random Split)은 복잡한 상관관계(Complex Correlation)나 비스듬한 구조(Oblique Structure)와 관련된 이상을 충분히 표현하지 못할 수 있다. 확장 고립 포레스트(Extended Isolation Forest)는 무작위 방향의 초평면(Randomly Oriented Hyperplane)을 도입하여 이러한 한계를 해결하며, 기하학적으로 복잡한 분포(Geometrically Complex Distribution) 내부의 이상 탐지 성능을 잠재적으로 향상시킬 수 있다.

사이킷런(Scikit-learn)의 IsolationForest 추정기를 활용한 실용적인 구현(Practical Implementation)은 n_estimators, max_samples, contamination, max_features, random_state와 같은 매개변수(Parameter)를 설정하는 과정을 포함한다. 학습 메서드(fit Method)는 앙상블을 구축하며, 예측 메서드(predict Method)는 정상 관측값에 대해 1을, 이상 관측값에 대해 −1의 레이블(Label)을 반환한다. 표본 점수 산정 메서드(score_samples Method)는 값이 낮을수록 비정상성이 높음을 나타내는 점수를 생성하며, 결정 함수(decision_function)는 학습 과정에서 결정된 임계값(Learned Threshold)을 적용한다.

신뢰성 있는 배포(Reliable Deployment)를 위해서는 대표성 있는 기준 데이터(Representative Reference Data), 일관된 특징 전처리(Consistent Feature Preprocessing), 임계값 보정(Threshold Calibration), 변화하는 운영 조건에 대한 지속적인 모니터링(Continuous Monitoring)이 필요하다. 신뢰할 수 있는 레이블이 존재하는 경우에는 정밀도(Precision), 재현율(Recall), 정밀도-재현율 곡선(Precision-Recall Curve), 오경보율(False Alarm Rate), 추론 지연시간(Inference Latency)이 유용한 평가 기준(Evaluation Criterion)을 제공한다. 고립 포레스트는 통계적 기법(Statistical Method), 밀도 기반 알고리즘(Density-Based Algorithm), 심층 표현 학습(Deep Representation Learning)과 통합되어 확장 가능하고 적응적이며 강건한 산업용 이상 탐지 시스템(Industrial Anomaly Detection System)의 구축을 지원할 수 있다.

## 05.05 Autoencoder Based

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

오토인코더 기반 이상 탐지(Autoencoder-Based Anomaly Detection)는 신경망(Neural Network)이 입력 데이터(Input Data)를 재구성하는 능력을 분석하여 비정상적인 관측값(Abnormal Observation)을 식별하는 비지도학습 접근법(Unsupervised Learning Approach)이다. 기존의 통계 기반 기법(Statistical Method) 및 거리 기반 기법(Distance-Based Method)과 달리, 오토인코더(Autoencoder)는 비선형 변환(Nonlinear Transformation)을 통해 복잡한 데이터 분포(Data Distribution)의 의미 있는 표현(Meaningful Representation)을 학습한다. 이러한 능력은 고차원 환경(High-Dimensional Environment)에서 이상을 탐지하는 데 특히 적합하다.

오토인코더 기반 이상 탐지(Autoencoder-Based Anomaly Detection)의 기본 원리는 주로 정상 관측값(Normal Observation)을 활용하여 학습된 신경망이 정상 동작(Normal Behavior)의 근본적인 특성(Underlying Characteristic)을 학습한다는 것이다. 학습된 신경망에 이상 관측값(Anomalous Observation)이 입력되면 익숙하지 않은 특성(Unfamiliar Characteristic)으로 인해 정확한 재구성(Accurate Reconstruction)이 어려워질 수 있다. 결과적으로 원본 입력(Original Input)과 재구성된 출력(Reconstructed Output) 사이의 차이는 잠재적 이상(Potential Anomaly)을 나타내는 정량적 지표(Quantitative Indicator)를 제공한다.

오토인코더(Autoencoder)는 인코더(Encoder)와 디코더(Decoder)라고 불리는 두 가지 주요 구성요소(Primary Component)로 구성된다. 인코더는 고차원 입력 데이터(High-Dimensional Input Data)를 잠재 표현(Latent Representation)이라고 불리는 내부 표현(Internal Representation)으로 변환하며, 디코더는 이러한 표현으로부터 원본 입력을 재구성한다. 이러한 두 구성요소는 학습 데이터셋(Training Dataset) 내부의 중요한 구조적 관계(Structural Relationship)를 학습하는 정보 변환 파이프라인(Information Transformation Pipeline)을 구축한다.

잠재 공간(Latent Space)은 입력 특징(Input Feature) 사이의 의미 있는 패턴(Meaningful Pattern)과 의존 관계(Dependency)를 포착하기 때문에 오토인코더 기반 이상 탐지의 핵심 구성요소(Essential Component)에 해당한다. 제약된 잠재 표현(Constrained Latent Representation)은 신경망이 중복되거나 관련성이 낮은 세부 정보를 감소시키면서 중요한 정보를 보존하도록 유도한다. 적절하게 학습된 오토인코더는 익숙한 패턴(Familiar Pattern)을 정확하게 재구성하지만, 학습된 분포(Learned Distribution)를 벗어나는 관측값을 재현하는 데 어려움을 겪을 수 있다.

오토인코더(Autoencoder)의 학습 목적(Training Objective)은 일반적으로 원본 관측값(Original Observation)과 재구성된 관측값(Reconstructed Observation) 사이의 차이를 측정하는 재구성 손실 함수(Reconstruction Loss Function)를 통해 정의된다. 평균 제곱 오차(Mean Squared Error, MSE)는 연속적인 수치 데이터(Continuous Numerical Data)에 자주 활용되며, 평균 절대 오차(Mean Absolute Error, MAE)는 개별적으로 큰 편차(Large Individual Deviation)에 상대적으로 덜 민감한 대안을 제공한다. 이진 교차 엔트로피(Binary Cross-Entropy, BCE)는 적절한 가정하에서 이진 입력(Binary Input)이나 확률적 표현(Probabilistic Representation)에 적합할 수 있다.

재구성 오차(Reconstruction Error)는 기존의 오토인코더 기반 이상 탐지에서 주요 이상 점수(Anomaly Score)로 활용된다. 입력 벡터(Input Vector) x와 재구성된 표현(Reconstructed Representation) x̂에 대해 평균 제곱 오차(Mean Squared Error)는 E(x) = (1/d) Σ(xᵢ − x̂ᵢ)²으로 계산할 수 있으며, 여기서 d는 입력 특징(Input Feature)의 수를 나타낸다. 더 큰 재구성 오차는 신경망이 해당 관측값을 재현하는 데 더 큰 어려움을 겪고 있음을 나타내며, 비정상적인 동작(Abnormal Behavior)의 가능성을 시사한다.

이상 탐지 임계값(Anomaly Detection Threshold)은 연속적인 재구성 오차(Continuous Reconstruction Error)를 운영상의 의사결정(Operational Decision)으로 변환한다. 선택된 임계값(Threshold)을 초과하는 재구성 오차를 생성하는 관측값은 잠재적 이상(Potential Anomaly)으로 분류되며, 임계값보다 낮은 관측값은 정상으로 간주된다. 임계값은 경험적 백분위수(Empirical Percentile), 검증 오차(Validation Error)의 통계적 특성(Statistical Property), 과거 고장 기록(Historical Failure Record), 응용 분야별 운영 요구사항(Application-Specific Operational Requirement)을 활용하여 설정할 수 있다.

학습 데이터 품질(Training Data Quality)은 오토인코더 기반 이상 탐지의 신뢰성(Reliability)에 상당한 영향을 미친다. 이상적으로 학습 데이터셋(Training Dataset)은 이상 관측값에 의한 오염(Contamination)을 최소화하면서 정상 운영 조건(Normal Operating Condition)을 대표하는 사례를 포함해야 한다. 과도한 데이터 오염(Excessive Contamination)은 신경망이 비정상적인 패턴(Abnormal Pattern)을 정상 표현(Normal Representation)의 일부로 학습하도록 만들 수 있으며, 실제 이상에 대한 재구성 오차를 감소시키고 미탐지(Missed Detection)를 증가시킬 수 있다.

오토인코더의 아키텍처 용량(Architectural Capacity)은 신경망이 단순한 항등 매핑(Trivial Identity Mapping)을 학습하는 것을 방지하기 위해 신중하게 제어되어야 한다. 지나치게 큰 잠재 공간(Latent Space)이나 높은 표현력을 가진 신경망(Highly Expressive Network)은 정상 관측값과 이상 관측값을 모두 정확하게 재구성할 수 있다. 병목 제약(Bottleneck Constraint), 가중치 정규화(Weight Regularization), 희소성 페널티(Sparsity Penalty), 드롭아웃(Dropout), 조기 종료(Early Stopping)는 의미 있는 표현 학습(Representation Learning)을 유도하고 이전에 관측되지 않은 정상 관측값에 대한 일반화 성능(Generalization Performance)을 향상시킬 수 있다.

다양한 오토인코더 아키텍처(Autoencoder Architecture)는 여러 데이터 양식(Data Modality)에 대한 이상 탐지를 지원한다. 완전 연결 오토인코더(Fully Connected Autoencoder)는 일반적으로 구조화된 수치 데이터셋(Structured Numerical Dataset)에 적용되며, 합성곱 오토인코더(Convolutional Autoencoder)는 이미지(Image)와 다차원 센서 표현(Multidimensional Sensor Representation) 내부의 공간적 관계(Spatial Relationship)를 포착한다. 순환 오토인코더(Recurrent Autoencoder)와 시간적 합성곱 오토인코더(Temporal Convolutional Autoencoder)는 시계열 데이터(Time-Series Data)의 순차적 의존 관계(Sequential Dependency)를 모델링하여 비정상적인 시간적 패턴(Abnormal Temporal Pattern)을 식별할 수 있도록 한다.

잡음 제거 오토인코더(Denoising Autoencoder)는 의도적으로 손상된 입력(Intentionally Corrupted Input)으로부터 깨끗한 관측값(Clean Observation)을 재구성함으로써 강건한 표현(Robust Representation)을 학습한다. 희소 오토인코더(Sparse Autoencoder)는 잠재 특징(Latent Feature)의 선택적 활성화(Selective Activation)를 유도하는 제약조건(Constraint)을 도입하며, 변분 오토인코더(Variational Autoencoder, VAE)는 분포 기반 정규화(Distribution-Based Regularization)를 통해 확률적 잠재 표현(Probabilistic Latent Representation)을 학습한다. 이러한 아키텍처 변형(Architectural Variation)은 정상 패턴(Normal Pattern)과 익숙하지 않은 관측값을 구별하기 위한 추가적인 메커니즘(Mechanism)을 제공한다.

모터 온도(Motor Temperature), 진동(Vibration), 전류(Electrical Current), 회전 속도(Rotational Speed), 유압(Hydraulic Pressure)을 지속적으로 수집하는 산업용 모니터링 시스템(Industrial Monitoring System)을 고려할 수 있다. 대표성 있는 정상 운영 데이터(Representative Normal Operating Data)를 활용하여 학습된 오토인코더는 이러한 측정값 사이의 관계를 학습한다. 기계적 열화(Mechanical Degradation)로 인해 익숙하지 않은 센서값 조합(Sensor Value Combination)이 발생하면 증가된 재구성 오차는 진행 중인 장비 이상(Developing Equipment Abnormality)에 대한 조기 징후(Early Indication)를 제공할 수 있다.

오토인코더 기반 이상 탐지(Autoencoder-Based Anomaly Detection)는 합성곱 아키텍처(Convolutional Architecture)가 결함 없는 제품(Defect-Free Product)의 시각적 특성(Visual Characteristic)을 학습할 수 있다는 점에서 제조 품질 검사(Manufacturing Quality Inspection)에도 유용하다. 원본 이미지(Original Image)와 재구성된 이미지(Reconstructed Image) 사이의 차이를 활용하여 잠재적인 결함 영역(Potentially Defective Region)을 강조하는 공간적 이상 지도(Spatial Anomaly Map)를 생성할 수 있다. 이러한 표현은 긁힘(Scratch), 표면 불규칙성(Surface Irregularity), 누락된 구성품(Missing Component), 기타 예상하지 못한 시각적 특성의 위치 식별(Localization)을 지원한다.

파이토치(PyTorch) 또는 텐서플로(TensorFlow)를 활용한 실용적인 구현(Practical Implementation)은 일반적으로 특징 전처리(Feature Preprocessing), 데이터셋 준비(Dataset Preparation), 인코더 및 디코더 구축(Encoder and Decoder Construction), 재구성 손실 최적화(Reconstruction Loss Optimization), 임계값 보정(Threshold Calibration)을 포함한다. 정보 누출(Information Leakage)을 방지하기 위해 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Testing Dataset)을 분리해야 한다. 추론(Inference) 과정에서는 신경망 매개변수(Network Parameter)를 갱신하지 않고 재구성 오차를 계산하며, 이를 사전에 설정된 이상 임계값(Anomaly Threshold)과 비교한다.

이러한 장점에도 불구하고 오토인코더 기반 이상 탐지는 재구성 정확도(Reconstruction Accuracy)가 항상 관측값의 정상성(Observation Normality)과 직접적으로 대응하지 않는다는 한계를 가진다. 일부 이상 관측값은 정확하게 재구성될 수 있는 반면, 익숙하지 않지만 정상적인 운영 조건(Legitimate Operating Condition)은 큰 재구성 오차를 생성할 수 있다. 재구성 오차를 잠재 공간 거리(Latent-Space Distance), 밀도 추정(Density Estimation), 고립 포레스트(Isolation Forest)와 결합하면 복잡한 조건(Complex Condition)에서 정상과 이상을 구별하는 능력(Discrimination Capability)을 향상시킬 수 있다.

신뢰성 있는 배포(Reliable Deployment)를 위해서는 재구성 오차 분포(Reconstruction Error Distribution), 변화하는 운영 조건(Changing Operating Condition), 계산 지연시간(Computational Latency), 탐지 성능(Detection Performance)에 대한 지속적인 모니터링(Continuous Monitoring)이 필요하다. 신뢰할 수 있는 레이블(Reliable Label)이 존재하는 경우에는 정밀도(Precision), 재현율(Recall), 정밀도-재현율 곡선(Precision-Recall Curve), 오경보율(False Alarm Rate)이 유용한 평가 기준(Evaluation Criterion)을 제공한다. 적절한 아키텍처 설계(Architectural Design), 대표성 있는 학습 데이터(Representative Training Data), 보정된 임계값(Calibrated Threshold)을 통해 오토인코더는 산업용 이상 탐지(Industrial Anomaly Detection)를 위한 유연한 기반(Flexible Foundation)을 제공한다.

## 05.06 TimeSeries Anomaly

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

시계열 이상 탐지(Time-Series Anomaly Detection)는 시간의 흐름에 따라 순차적으로 수집된 데이터에서 비정상적인 관측값(Abnormal Observation)이나 동작 패턴(Behavioral Pattern)을 식별하는 비지도학습 접근법(Unsupervised Learning Approach)이다. 개별 관측값을 독립적으로 평가하는 기존의 이상 탐지 기법(Anomaly Detection Method)과 달리, 시계열 접근법(Time-Series Approach)은 시간적 의존 관계(Temporal Dependency), 과거 추세(Historical Trend), 주기적 변동(Periodic Variation), 연속적인 측정값 사이의 관계를 고려한다.

시계열 이상 탐지(Time-Series Anomaly Detection)의 기본 원리는 정상적인 시스템 동작(Normal System Behavior)이 일반적으로 식별 가능한 시간적 구조(Temporal Structure)를 나타낸다는 것이다. 이러한 구조에는 반복적인 운영 주기(Recurring Operational Cycle), 점진적인 추세(Gradual Trend), 계절적 변동(Seasonal Fluctuation), 측정값 사이의 예측 가능한 관계(Predictable Relationship)가 포함될 수 있다. 이상(Anomaly)은 비교 가능한 운영 조건(Operating Condition)에서 관측값이나 시퀀스(Sequence)가 예상되는 시간적 동작(Expected Temporal Behavior)으로부터 상당히 벗어날 때 발생한다.

시계열 이상(Time-Series Anomaly)은 일반적으로 점 이상(Point Anomaly), 맥락적 이상(Contextual Anomaly), 집단적 이상(Collective Anomaly)으로 분류된다. 점 이상은 예상값(Expected Value)으로부터 상당히 벗어나는 개별 관측값을 나타낸다. 맥락적 이상은 특정 시간적 조건(Temporal Condition)이나 운영 조건에서만 비정상적인 것으로 판단되며, 집단적 이상은 결합된 동작(Combined Behavior)이 기존의 시간적 패턴(Temporal Pattern)과 다른 관측값의 시퀀스로 구성된다.

시계열 전처리(Time-Series Preprocessing)는 신뢰성 있는 이상 탐지 시스템(Anomaly Detection System)을 구축하는 데 필수적인 역할을 수행한다. 원시 측정값(Raw Measurement)은 결측값(Missing Value), 불규칙한 표본 추출 간격(Irregular Sampling Interval), 측정 잡음(Measurement Noise), 일관되지 않은 타임스탬프(Inconsistent Timestamp)를 포함하는 경우가 많다. 재표본 추출(Resampling), 보간(Interpolation), 정규화(Normalization), 잡음 필터링(Noise Filtering), 타임스탬프 동기화(Timestamp Synchronization)는 데이터 일관성(Data Consistency)을 향상시킬 수 있지만, 전처리 과정에서 의미 있는 이상 패턴(Abnormal Pattern)이 의도하지 않게 제거되지 않도록 보존해야 한다.

통계적 접근법(Statistical Approach)은 비정상적인 시간적 동작(Abnormal Temporal Behavior)을 탐지하기 위한 기본적인 메커니즘(Mechanism)을 제공한다. 이동 평균(Moving Average), 이동 표준편차(Rolling Standard Deviation), 지수 가중 이동 평균(Exponentially Weighted Moving Average, EWMA), 동적 Z-점수(Dynamic Z-Score)는 지속적으로 변화하는 시간 윈도우(Temporal Window) 내에서 예상되는 동작을 추정한다. 이러한 기법은 계산 효율성(Computational Efficiency)과 해석 가능성(Interpretability)이 높으므로 정상 운영 특성(Normal Operating Characteristic)이 비교적 예측 가능한 상태로 유지되는 환경에서 실시간 모니터링(Real-Time Monitoring)에 적합하다.

시계열 분해(Time-Series Decomposition)는 순차적인 관측값(Sequential Observation)을 추세 성분(Trend Component), 계절 성분(Seasonal Component), 잔차 성분(Residual Component)으로 분리한다. 추세는 장기적인 방향성 변화(Long-Term Directional Change)를 나타내며, 계절 성분은 반복적인 주기적 변동(Recurring Periodic Variation)을 설명한다. 잔차 성분은 이러한 기존 패턴으로 설명할 수 없는 변동(Fluctuation)을 포착한다. 예상되는 시간적 변동(Temporal Variation)이 제거된 이후 비정상적으로 큰 잔차값(Residual Value)은 비정상적인 사건(Abnormal Event)이 발생했음을 나타낼 수 있다.

예측 기반 이상 탐지(Forecasting-Based Anomaly Detection)는 실제 관측값(Actual Observation)과 예측된 미래값(Predicted Future Value)을 비교하여 이상을 식별한다. 자기회귀 누적 이동 평균(Autoregressive Integrated Moving Average, ARIMA)과 지수 평활법(Exponential Smoothing)과 같은 통계적 예측 모델(Statistical Forecasting Model)은 과거 관측값(Historical Observation)으로부터 예상 측정값(Expected Measurement)을 추정할 수 있다. 예측 잔차(Prediction Residual)라고 불리는 예측값과 실제값 사이의 상당한 차이는 예상하지 못한 시간적 동작(Unexpected Temporal Behavior)을 나타내는 정량적 지표(Quantitative Indicator)를 제공한다.

슬라이딩 윈도우 기법(Sliding-Window Technique)은 연속적인 시계열 측정값(Continuous Time-Series Measurement)을 기계학습 알고리즘(Machine Learning Algorithm)에 적합한 고정 길이 시퀀스(Fixed-Length Sequence)로 변환한다. 각 윈도우(Window)는 특정 시간 구간(Temporal Interval)을 나타내는 연속적인 관측값(Consecutive Observation)을 포함한다. 이러한 윈도우로부터 통계적 특징(Statistical Feature), 주파수 영역 특성(Frequency-Domain Characteristic), 학습된 표현(Learned Representation)을 추출할 수 있으며, 이를 통해 기존의 이상 탐지 알고리즘이 복잡한 순차적 동작(Complex Sequential Behavior)을 평가할 수 있다.

거리 기반 기법(Distance-Based Method)과 밀도 기반 기법(Density-Based Method)은 윈도우 기반 특징 표현(Window-Based Feature Representation)을 통해 시계열 이상 탐지에 적용될 수 있다. K-최근접 이웃(K-Nearest Neighbors, KNN)은 시간적 패턴 사이의 거리를 평가하며, 국소 이상치 인자(Local Outlier Factor, LOF)는 상대적인 이웃 밀도(Relative Neighborhood Density)를 분석한다. 동적 시간 왜곡(Dynamic Time Warping, DTW)은 시간적 이동(Temporal Shift)이나 실행 속도(Execution Speed)의 차이를 나타내는 시퀀스 사이의 유사성(Similarity)을 측정할 수 있다.

고립 포레스트(Isolation Forest)는 확률분포(Probability Distribution)를 명시적으로 모델링하지 않고 비정상적인 시간적 패턴을 탐지하기 위한 또 다른 효과적인 메커니즘을 제공한다. 순차적 윈도우(Sequential Window)에서 추출된 특징에 무작위 분할(Randomized Partitioning)을 적용함으로써 알고리즘은 상대적으로 쉽게 고립될 수 있는 관측값이나 시퀀스를 식별한다. 이러한 접근법은 여러 산업용 센서 채널(Industrial Sensor Channel)에 걸쳐 확장 가능한 이상 탐지(Scalable Anomaly Detection)를 지원한다.

딥러닝 아키텍처(Deep Learning Architecture)는 복잡한 시간적 의존 관계(Complex Temporal Dependency)를 모델링하기 위한 추가적인 능력을 제공한다. 순환 신경망(Recurrent Neural Network, RNN), 장단기 메모리 신경망(Long Short-Term Memory Network, LSTM), 게이트 순환 유닛(Gated Recurrent Unit, GRU), 시간적 합성곱 신경망(Temporal Convolutional Network, TCN)은 과거 관측값 사이의 관계를 학습할 수 있다. 트랜스포머 기반 아키텍처(Transformer-Based Architecture)는 어텐션 메커니즘(Attention Mechanism)을 활용하여 확장된 시간 구간(Extended Temporal Interval)에 걸친 의존 관계를 포착한다.

오토인코더 기반 시계열 이상 탐지(Autoencoder-Based Time-Series Anomaly Detection)는 정상적인 시간적 동작(Normal Temporal Behavior)에 대해 학습된 잠재 표현(Learned Latent Representation)을 활용하여 순차적인 관측값을 재구성한다. 순환 오토인코더(Recurrent Autoencoder)와 시간적 합성곱 오토인코더(Temporal Convolutional Autoencoder)는 연속적인 측정값 사이의 관계를 포착할 수 있다. 증가된 재구성 오차(Reconstruction Error)는 익숙하지 않은 시간적 패턴(Unfamiliar Temporal Pattern), 비정상적인 상태 전이(Abnormal Transition), 진행 중인 운영상 고장(Developing Operational Failure)을 나타낼 수 있다.

다변량 시계열 이상 탐지(Multivariate Time-Series Anomaly Detection)는 상호 연결된 여러 변수(Interconnected Variable) 사이의 시간적 관계(Temporal Relationship)를 평가한다. 산업 시스템(Industrial System)에서 온도(Temperature), 진동(Vibration), 전류(Electrical Current), 회전 속도(Rotational Speed), 압력(Pressure)은 일반적으로 상호 연계된 동작(Coordinated Behavior)을 나타낸다. 이러한 측정값 사이의 비정상적인 관계(Abnormal Relationship)는 개별 변수가 허용 가능한 운영 범위(Acceptable Operating Range) 내에 유지되는 경우에도 장비 열화(Equipment Degradation)를 나타낼 수 있다.

이상 임계값 보정(Anomaly Threshold Calibration)은 변화하는 운영 조건(Changing Operating Condition), 계절적 변동(Seasonal Variation), 지속적으로 변화하는 데이터 분포(Evolving Data Distribution)를 고려해야 한다. 정적 임계값(Static Threshold)은 정상 동작이 시간의 흐름에 따라 상당히 변화하는 경우 과도한 오경보(False Alarm)를 발생시킬 수 있다. 이동 통계량(Rolling Statistics)이나 과거 예측 오차(Historical Prediction Error)에 기반한 적응형 임계값(Adaptive Threshold)은 지속적인 이상(Persistent Abnormality)이 정상 기준선(Normal Baseline)에 흡수되지 않는다는 조건에서 탐지 신뢰성(Detection Reliability)을 향상시킬 수 있다.

실용적인 구현(Practical Implementation)에서는 정보 누출(Information Leakage)을 방지하기 위해 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Testing Dataset)을 시간 순서에 따라 분리(Chronological Separation)해야 한다. 실시간 추론(Real-Time Inference)은 반드시 탐지 시점에 이용할 수 있는 정보에만 의존해야 한다. 정밀도(Precision), 재현율(Recall), 이벤트 수준 탐지율(Event-Level Detection Rate), 오경보 발생 빈도(False Alarm Frequency), 탐지 지연시간(Detection Delay)은 운영 성능(Operational Performance)을 평가하기 위한 상호 보완적인 기준(Complementary Criterion)을 제공한다.

시계열 이상 탐지(Time-Series Anomaly Detection)는 예지 정비(Predictive Maintenance), 자율 로봇공학(Autonomous Robotics), 에너지 관리(Energy Management), 사이버 보안(Cybersecurity), 금융 모니터링(Financial Monitoring), 산업 공정 제어(Industrial Process Control)를 지원한다. 통계적 분석(Statistical Analysis), 시계열 예측(Temporal Forecasting), 이웃 기반 알고리즘(Neighborhood-Based Algorithm), 심층 표현 학습(Deep Representation Learning)을 통합함으로써 이러한 시스템은 새롭게 발생하는 이상(Emerging Abnormality)을 식별하고 신뢰성 있고 적응적이며 확장 가능한 운영 모니터링(Operational Monitoring)을 지원할 수 있다.

## 05.07 Industrial Applications [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

산업용 이상 탐지(Industrial Anomaly Detection)는 통계적 분석(Statistical Analysis), 기계학습(Machine Learning), 딥러닝(Deep Learning)을 적용하여 운영 시스템(Operational System) 내부의 비정상적인 동작(Abnormal Behavior)을 식별한다. 주요 목적은 예상하지 못한 상태(Unexpected Condition)가 장비 고장(Equipment Failure), 생산 결함(Production Defect), 안전사고(Safety Incident), 심각한 운영 중단(Operational Disruption)으로 발전하기 전에 이를 인식하는 것이다. 산업용 고장에 대한 레이블링된 사례(Labeled Example)는 제한적인 경우가 많으므로 비지도학습(Unsupervised Learning)은 특히 높은 활용 가치를 가진다.

예지 정비(Predictive Maintenance)는 이상 탐지(Anomaly Detection)의 가장 중요한 산업 응용 분야(Industrial Application) 중 하나이다. 제조 장비(Manufacturing Equipment)는 온도(Temperature), 진동(Vibration), 전류(Electrical Current), 회전 속도(Rotational Speed), 압력(Pressure)과 같은 측정값을 지속적으로 생성한다. 이상 탐지 알고리즘(Anomaly Detection Algorithm)은 이러한 측정값을 분석하여 기계적 열화(Mechanical Degradation), 구성품 마모(Component Wear), 윤활 문제(Lubrication Problem), 비정상적인 운영 조건(Abnormal Operating Condition)의 초기 징후(Early Indication)를 식별한다.

통계 기반 이상 탐지 기법(Statistical Anomaly Detection Method)은 상대적으로 안정적인 운영 특성(Operating Characteristic)을 가진 산업용 변수(Industrial Variable)를 모니터링하기 위한 실용적인 해결책(Practical Solution)을 제공한다. Z-점수(Z-Score), 이동 평균(Moving Average), 표준편차(Standard Deviation), 통계적 관리 한계(Statistical Control Limit)는 기존에 설정된 운영 기준선(Operating Baseline)으로부터의 상당한 편차(Significant Deviation)를 식별할 수 있다. 이러한 접근법은 상대적으로 제한된 컴퓨팅 자원(Computational Resource)을 요구하며, 산업용 제어기(Industrial Controller)와 임베디드 모니터링 시스템(Embedded Monitoring System)에 적합한 해석 가능한 결과(Interpretable Result)를 제공한다.

거리 기반 이상 탐지 기법(Distance-Based Anomaly Detection Method)과 밀도 기반 이상 탐지 기법(Density-Based Anomaly Detection Method)은 장비 동작(Equipment Behavior)이 여러 운영 변수(Operational Variable) 사이의 관계에 의존하는 경우에 특히 유용하다. K-최근접 이웃(K-Nearest Neighbors, KNN)은 현재 관측값(Current Observation)과 과거 운영 패턴(Historical Operating Pattern) 사이의 거리를 평가하며, 국소 이상치 인자(Local Outlier Factor, LOF)는 비정상적인 국소 밀도 관계(Local Density Relationship)를 식별한다. 이러한 기법은 개별 통계적 임계값(Statistical Threshold)이 놓칠 수 있는 비정상적인 운영 조건을 구별할 수 있다.

고립 포레스트(Isolation Forest)는 대규모 센서 측정값(Sensor Measurement)에 대한 산업용 이상 탐지를 수행하기 위한 계산 효율적인 접근법(Computationally Efficient Approach)을 제공한다. 무작위 분할 메커니즘(Randomized Partitioning Mechanism)은 독특한 운영 특성 조합(Distinctive Combination of Operational Characteristics)을 나타내는 관측값을 식별한다. 알고리즘이 확률분포 추정(Probability Distribution Estimation)이나 관측값 쌍 사이의 거리 계산(Pairwise Distance Calculation)을 명시적으로 요구하지 않으므로 확장 가능한 산업용 모니터링 응용 분야(Scalable Industrial Monitoring Application)에 적합하다.

오토인코더 기반 이상 탐지(Autoencoder-Based Anomaly Detection)는 산업 시스템(Industrial System)이 센서 측정값과 시각적 관측값(Visual Observation) 사이의 복잡한 비선형 관계(Complex Nonlinear Relationship)를 학습할 수 있도록 한다. 대표성 있는 정상 운영 데이터(Representative Normal Operating Data)를 활용하여 학습된 신경망(Neural Network)은 익숙한 패턴(Familiar Pattern)을 상대적으로 작은 오차로 재구성한다. 증가된 재구성 오차(Reconstruction Error)는 익숙하지 않은 장비 동작(Unfamiliar Equipment Behavior), 비정상적인 생산 조건(Abnormal Production Condition), 추가적인 조사가 필요한 잠재적 결함 제품(Potentially Defective Product)을 나타낼 수 있다.

제조 품질 검사(Manufacturing Quality Inspection)는 모든 결함 범주(Defect Category)에 대한 포괄적인 레이블링 사례를 요구하지 않고 예상하지 못한 시각적 결함(Unexpected Visual Defect)을 식별하기 위해 이상 탐지를 활용하는 경우가 많다. 합성곱 오토인코더(Convolutional Autoencoder)와 특징 기반 이상 탐지 모델(Feature-Based Anomaly Detection Model)은 결함 없는 제품(Defect-Free Product)의 외관 특성(Appearance Characteristic)을 학습할 수 있다. 이후 공간적 이상 점수(Spatial Anomaly Score)를 활용하여 긁힘(Scratch), 균열(Crack), 오염(Contamination), 누락된 구성품(Missing Component), 불규칙한 표면 특성(Irregular Surface Characteristic)을 강조할 수 있다.

산업 공정 모니터링(Industrial Process Monitoring)은 제조 공정(Manufacturing Process) 전반에 걸쳐 상호 연결된 변수(Interconnected Variable)를 분석해야 한다. 온도(Temperature), 압력(Pressure), 재료 흐름(Material Flow), 화학적 조성(Chemical Composition), 생산 속도(Production Speed)는 복잡한 의존 관계(Complex Dependency)를 나타내는 경우가 많다. 다변량 이상 탐지(Multivariate Anomaly Detection)는 이러한 변수 사이의 비정상적인 관계(Abnormal Relationship)를 식별하여 공정 불안정성(Process Instability), 생산 품질 저하(Declining Production Quality), 비효율적인 자원 활용(Inefficient Resource Utilization)에 대한 조기 조사를 지원할 수 있다.

자율 로봇(Autonomous Robot)과 산업용 이동 플랫폼(Industrial Mobile Platform)은 모터(Motor), 배터리(Battery), 항법 센서(Navigation Sensor), 제어 시스템(Control System)으로부터 연속적인 운영 데이터 스트림(Operational Data Stream)을 생성한다. 이상 탐지는 예상하지 못한 전력 소비(Unexpected Power Consumption), 비정상적인 진동(Abnormal Vibration), 위치 추정 불일치(Localization Inconsistency), 액추에이터 성능 저하(Actuator Performance Degradation)를 식별할 수 있다. 이러한 능력은 예방 정비(Preventive Maintenance), 운영 신뢰성(Operational Reliability), 잠재적으로 안전하지 않은 상태(Potentially Unsafe Condition)의 조기 인식을 지원한다.

에너지 관리 시스템(Energy Management System)은 비정상적인 전력 소비(Unusual Electricity Consumption), 비정상적인 배터리 동작(Abnormal Battery Behavior), 예상하지 못한 전력 분배 변동(Unexpected Variation in Power Distribution)을 식별하기 위해 이상 탐지를 활용한다. 시계열 모델(Time-Series Model)은 정상적인 수요 변동(Legitimate Demand Fluctuation)과 잠재적으로 비효율적인 운영 조건(Potentially Inefficient Operating Condition)을 구별할 수 있다. 비정상적인 에너지 패턴(Abnormal Energy Pattern)의 조기 식별(Early Identification)은 장비 유지보수(Equipment Maintenance), 자원 최적화(Resource Optimization), 운영 효율성(Operational Efficiency) 향상을 지원한다.

산업용 사이버 보안(Industrial Cybersecurity)은 비지도 이상 탐지(Unsupervised Anomaly Detection)의 또 다른 중요한 응용 분야이다. 산업용 제어 시스템(Industrial Control System)과 네트워크에 연결된 제조 장비(Connected Manufacturing Equipment)는 네트워크 트래픽(Network Traffic), 통신 기록(Communication Record), 운영 이벤트 로그(Operational Event Log)를 생성한다. 이상 탐지 알고리즘은 비정상적인 통신 패턴(Unusual Communication Pattern), 예상하지 못한 장치 동작(Unexpected Device Behavior), 기존 운영 프로파일(Established Operational Profile)로부터의 편차를 식별하여 보안 조사(Security Investigation)가 필요한 상황을 발견할 수 있다.

실용적인 산업 배포(Practical Industrial Deployment)를 위해서는 센서 데이터 획득(Sensor Data Acquisition), 타임스탬프 동기화(Timestamp Synchronization), 데이터 전처리(Data Preprocessing), 특징 추출(Feature Extraction), 이상 점수 산정(Anomaly Scoring), 결정 임계값 보정(Decision Threshold Calibration)을 포괄하는 통합 파이프라인(Integrated Pipeline)이 필요하다. 엣지 컴퓨팅 장치(Edge Computing Device)는 산업 장비와 가까운 위치에서 지연시간에 민감한 추론(Latency-Sensitive Inference)을 수행할 수 있으며, 중앙집중형 컴퓨팅 인프라(Centralized Computing Infrastructure)는 모델 학습(Model Training), 과거 데이터 분석(Historical Analysis), 여러 시설에 걸친 통합 모니터링(Coordinated Monitoring)을 지원한다.

산업용 이상 탐지 시스템(Industrial Anomaly Detection System)은 변화하는 운영 조건(Changing Operating Condition), 생산 일정(Production Schedule), 환경적 변동(Environmental Variation), 점진적인 장비 노후화(Gradual Equipment Aging)에 대응해야 한다. 이러한 변화는 데이터 드리프트(Data Drift)를 발생시키고 기존에 설정된 탐지 임계값(Detection Threshold)의 신뢰성을 감소시킬 수 있다. 지속적인 성능 모니터링(Continuous Performance Monitoring), 통제된 모델 갱신(Controlled Model Update), 주기적인 임계값 재보정(Periodic Threshold Recalibration)은 지속적인 이상(Persistent Abnormality)을 정상 동작으로 간주하지 않으면서 탐지 정확도(Detection Accuracy)를 유지하는 데 도움을 준다.

성능 평가(Performance Evaluation)는 기존의 기계학습 정확도(Machine Learning Accuracy)에만 의존하지 않고 운영 요구사항(Operational Requirement)을 고려해야 한다. 정밀도(Precision), 재현율(Recall), 오경보 발생 빈도(False Alarm Frequency), 미탐지율(Missed Detection Rate), 탐지 지연시간(Detection Latency), 유지보수 비용(Maintenance Cost)은 상호 보완적인 평가 기준(Complementary Evaluation Criterion)을 제공한다. 과도한 오경보(False Alarm)는 운영자의 신뢰도(Operator Confidence)를 감소시킬 수 있으며, 미탐지(Missed Detection)는 장비 손상(Equipment Damage), 생산 손실(Production Loss), 운영 위험(Operational Risk)의 증가를 초래할 수 있다.

신뢰성 있는 산업용 구현(Reliable Industrial Implementation)을 위해서는 이상 탐지 결과(Anomaly Detection Result)를 유지보수 관리 시스템(Maintenance Management System), 감독 제어 플랫폼(Supervisory Control Platform), 인간의 의사결정 과정(Human Decision-Making Process)과 통합해야 한다. 이상 점수(Anomaly Score)는 자동으로 확정된 장비 고장(Confirmed Equipment Failure)으로 해석되기보다는 조사(Investigation)와 진단(Diagnosis)을 지원하는 데 활용되어야 한다. 인간의 전문 지식(Human Expertise), 독립적인 안전 메커니즘(Independent Safety Mechanism), 적절한 대응 절차(Response Procedure)는 신뢰성 있는 산업 운영(Dependable Industrial Operation)을 위해 여전히 필수적이다.

통계적 기법(Statistical Method), K-최근접 이웃(K-Nearest Neighbors, KNN), 국소 이상치 인자(Local Outlier Factor, LOF), 고립 포레스트(Isolation Forest), 오토인코더(Autoencoder), 시계열 모델(Time-Series Model)의 통합은 포괄적인 산업용 이상 탐지 아키텍처(Comprehensive Industrial Anomaly Detection Architecture)의 구축을 가능하게 한다. 상호 보완적인 탐지 메커니즘(Complementary Detection Mechanism)을 대표성 있는 운영 데이터(Representative Operational Data) 및 확장 가능한 컴퓨팅 인프라(Scalable Computing Infrastructure)와 결합함으로써 산업 조직(Industrial Organization)은 장비 신뢰성(Equipment Reliability), 생산 품질(Production Quality), 유지보수 효율성(Maintenance Efficiency), 운영 회복탄력성(Operational Resilience)을 향상시킬 수 있다.
