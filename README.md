## Introduction

Small language models (SLMs)의 mathematical reasoning performance를 향상시키기 위해 supervised fine-tuning (SFT)을 활용할 수 있다. 이때 amount of training data뿐 아니라 어떤 data를 학습에 사용하는지에 따라 model performance에 큰 영향을 미칠 수 있다. 

이 실험에서는 다음과 같은 choices에 따른 성능을 확인 및 비교한다: **data augmentation strategy (more problems vs more solutions), solution length (long vs short), and teacher model size (larger vs smaller)**

실험을 위해 NVIDIA와 UW-NSL에서 공개한 datasets을 활용하며, model size와 math-domain specialization 여부에 따라 각 설계의 효과가 어떻게 달라지는지 확인하기 위해 다음 세 가지 open-source models을 실험 대상으로 사용한다: Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-Math-1.5B

| **학습 대상 모델** | **선정 이유** |
|---|---|
| Qwen2.5-0.5B | 동일한 모델 계열에서 model size에 따른 차이 확인 |
| Qwen2.5-1.5B | 0.5B와의 비교 및 동일한 크기의 math-specialized model과 비교|
| Qwen2.5-Math-1.5B | 동일한 크기의 general model과 비교하여 math-specialized model에서도 데이터 구성에 따른 효과가 나타나는지 확인 |

## Common Experimental Setup
LoRA fine-tuning을 사용하며, 모든 settings에서 동일한 LoRA configuration을 사용한다: rank 16, alpha 32, dropout 0.05

AdamW optimizer와 learning rate 2e-4를 사용하고, 전체 업데이트의 3%를 warmup하며 cosine scheduler를 사용한다.

greedy decoding과 최대 생성 길이 2,048토큰을 사용하며, model's final answer와 reference answer의 수학적 동치 여부로 채점한다. 

SLMs의 complex mathematical problem solving capabilities에 초점을 맞춰, 모든 실험에서 학습에는 MATH-based dataset을 활용하며, 평가에는  다양한 학습 조건에 대한 반복 실험의 평가 비용을 줄이기 위해, [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)을 사용한다. MATH-500은 MATH test set에서 무작위로 추출한 500개 문제로 구성되며, 문제 유형과 난이도 분포 측면에서 original test set을 대표하도록 구성되었다.

학습 전 평가 결과는 math 1.5B 277개(55.4%), general 1.5B 165개(33.0%), general 0.5B 90개(18.0%)이다.

정답률의 변화만으로는 추가 학습을 통해 모델이 어떤 문제를 새롭게 해결할 수 있게 되었으며, 기존에 해결할 수 있었던 문제에 대한 성능이 얼마나 유지되었는지 확인하기 어렵다. 이를 보다 세밀하게 분석하기 위해 학습 전후의 문제별 정오 변화를 비교한다. 학습 전에 오답을 도출했으나 학습 후 정답을 생성한 경우를 **Recovery**, 반대로 학습 전에는 정답을 생성했으나 학습 후 오답을 생성한 경우를 **Forgetting**으로 정의한다.

## Experiment 1. Training Budget Allocation: More Problems vs. More Solutions per Problem

### Experimental Setup
training data를 늘릴 때, **(1) 새로운 문제를 추가하는 방식(More Problems)과 (2) 서로 다른 풀이를 추가하는 방식(More Solutions)을 비교한다**

4,096개 문제에 각각 하나의 풀이를 제공하는 setting을 기준으로 데이터 규모를 2배, 3배, 4배로 확대한다. 이를 통해 다음 두 가지를 확인한다: 데이터 증강 방식에 따른 효과와 데이터 규모 증가에 따른 효과


이때 각 배율에 해당하는 실험에서 두 방식의 예시 개수와 optimizer step 수를 동일하게 설정하고, 전체 시퀀스 토큰 수도 최대한 유사하게 맞춘다. 

학습에는 Llama-3.1-405B-Instruct로 생성한 [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2)의 `augmented_math` 데이터를 사용한다. `problem`, `generated_solution`, `expected_answer` 중 하나라도 누락된 예시는 제외한다. 같은 문제에 대해 완전히 동일한 풀이는 하나만 남기며, 같은 문제에 서로 다른 final answer이 기록된 경우 해당 문제의 모든 예시를 제외한다. [Appendix](#examples-of-solution-deduplication-and-reference-answer-conflict-filtering)에서 이 과정에 대한 예시를 볼 수 있다.
- `expected_answer`는 다수결로 정한 final answer이다.

학습에 사용할 문제들은 시퀀스 길이가 최대 1536 tokens을 초과하지 않으면서, `expected_answer` 간 불일치가 없고 서로 다른 풀이를 최소 4개 확보할 수 있는 문제들을 선별한다. 최대 학습 시퀀스 길이를 1,536토큰으로 설정한 근거는 [Appendix](#Sequence-Length-Constraints-for-Experiment-1)에 제시한다.

이후 MATH-500의 문제와 일치하거나 5-word-gram 기반 유사도가 0.6 이상인 문제를 제외하여 최종적으로 79,800개의 candidates을 확보한다.

reproducibility를 위해 single seed를 적용한 hash ranking으로, baseline으로 사용할 "4,096개 문제 x 1개 풀이"를 선택한다. More Solutions에서는 이 문제들의 두 번째부터 네 번째 풀이를 순차적으로 추가한다. More Problems에서는 각 추가 풀이의 전체 시퀀스 길이에 가장 가까운 새로운 문제-풀이 쌍을 선택한다. 이미 선택한 문제는 후보에서 제외한다. 최종적으로, 다음 7가지 설정에 대한 datasets을 만든다.

| Setting | # of Unique Problems | # of Solutions per Problem | Total Examples |
|---|---:|---:|---:|
| (1) Baseline | 4,096 | 1 | 4,096 |
| (2) More Problems (2×) | 8,192 | 1 | 8,192 |
| (3) More Problems (3×) | 12,288 | 1 | 12,288 |
| (4) More Problems (4×) | 16,384 | 1 | 16,384 |
| (5) More Solutions (2×) | 4,096 | 2 | 8,192 |
| (6) More Solutions (3×) | 4,096 | 3 | 12,288 |
| (7) More Solutions (4×) | 4,096 | 4 | 16,384 |


(2), (3), (4)는 문제당 풀이 수를 하나로 유지하되 고유한 문제 수를 2배, 3배, 4배로 증가시킨 조건으로, 더 많은 문제를 학습시켰을 때의 성능을 baseline과 비교하기 위해 사용한다. 

반면 (5), (6), (7)은 baseline의 고유한 문제 수를 유지하면서 문제당 풀이 수를 2배, 3배, 4배로 증가시킨 조건으로, 동일한 문제에 대해 여러 풀이를 학습하는 것이 성능 향상에 도움이 되는지 확인하기 위해 사용한다.

(2)-(5), (3)-(6), (4)-(7)은 각각 학습 예시 수와 optimizer steps를 동일하게 맞춘 counterpart 설정이다. 이 비교의 목적은 동일한 학습 예산에서 더 많은 고유 문제를 학습하는 것과 동일한 문제에 대해 더 많은 풀이를 학습하는 것 중 어느 방식이 효과적인지 평가하는 것이다. 

모든 조건에서 effective batch size 8(micro-batch size 2 x gradient accumulation steps 4)로 1 epoch 학습한다.


### Results

| Setting | Math 1.5B | General 1.5B | General 0.5B |
|---|---:|---:|---:|
| Before Finetuning | 277 | 165 | 90 |
| (1) Baseline | 300 | 215 | 133 |
| (2) More Problems, 2× | 305 | 208 | 129 |
| (3) More Problems, 3× | 293 | 214 | 131 |
| (4) More Problems, 4× | 297 | 213 | 128 |
| (5) More Solutions, 2× | 294 | 202 | 130 |
| (6) More Solutions, 3× | **309** | **225** | 128 |
| (7) More Solutions, 4× | 305 | 217 | **138** |


세 모델 모두 학습 전보다 성능이 향상되었다. baseline의 경우 증가 폭은 math model보다 general models이 더 크지만, math model은 학습 전부터 general-purpose models보다 더 높은 수학적 역량을 갖추고 있다는 점을 고려해야 한다. 

**문제 수나 풀이 수를 늘렸을 때 성능이 지속적으로 상승하지는 않았다.** More Problems에서는 Math 1.5B의 2× 조건만 Baseline을 웃돌았다. More Solutions의 경우 1.5B models은 3×에서, 0.5B는 4x에서 가장 높은 성능을 기록했다. 모든 모델에서, 두 방식 모두 비단조적인 성능 변화를 보인다. 


동일 예산에서의 차이를 보면, 두 전략의 우위는 모델과 데이터 규모에 따라 달랐다. 아래 표의 값은 More Problems의 정답 개수에서 More Solutions의 정답 개수를 뺀 값이다. 

| Comparison | Total Examples | Math 1.5B | General 1.5B | General 0.5B |
|---|---:|---:|---:|---:|
| (2) − (5) | 8,192 | +11 | +6 | −1 |
| (3) − (6) | 12,288 | −16 | −11 | +3 |
| (4) − (7) | 16,384 | −8 | −4 | −10 |

two 1.5B models에서는 2x일 때 More Problems가, 3×와 4×일 때는 More Solutions가 더 높았다. 반면 0.5B model에서는 동일한 변화가 나타나지 않았다. 

세 모델 모두 More Solutions, 4×에서는 같은 경향을 보였지만, 모든 설정에서 뚜렷한 우위를 보이는 전략은 없었다. 

정리하면, 이 실험 조건에서는 **4,096개의 문제-풀이 쌍을 기준으로 학습 데이터 규모를 증가시켰을 때, 두 전략 모두 지속적인 성능 향상은 관찰되지 않았으며, 우위를 가지는 전략은 없었다.**  

그리고 **정답 수의 차이는 새로 맞힌 문제(Recovery)와 기존에 맞히던 문제의 손실(Forgetting)이 함께 결정했다.**

예를 들어 2x(8,192개의 학습 예시를 사용하는 설정)에서의 결과는 다음과 같다.

| Model | Setting | Recovery | Forgetting  | Net Improvement |
|---|---|---:|---:|---:|
| Math 1.5B | More Problems | 74 | 46 | +28 |
| Math 1.5B | More Solutions | 78 | 61 | +17 |
| General 1.5B | More Problems | 75 | 32 | +43 |
| General 1.5B | More Solutions | 78 | 41 | +37 |
| General 0.5B | More Problems | 75 | 36 | +39 |
| General 0.5B | More Solutions | 69 | 29 | +40 |

1.5B models의 경우 More Solutions으로 새롭게 맞힌 문제들이 더 많았지만, 오답으로 전환된 문제들이 생겨 전체 정답 개수는 낮았다. More Problems의 경우 Recovery 개수는 비슷하지만 Forgetting이 더 낮아 전체 정답 개수가 More Solutions보다 더 많다. 

아래 그림은 각 설정에 대한 Recovery와 Forgetting에 따른 정답 수의 순증가를 보여준다. 모델과 데이터 구성에 따라 추가 학습 이후의 성능 변화 양상이 다르게 나타남을 확인할 수 있다.

<p align="center">
  <img src="./img/E1.png" width="500">
</p>

이는 학습 데이터 구성에 따른 성능 변화를 정확하게 이해하기 위해 전체 정확도뿐만 아니라, 개별 문제의 정오 전환 변환도 함께 분석할 필요가 있음을 보여준다. **전체 정답률이 같거나 비슷하더라도, 실제로 모델이 해결하는 문제의 구성은 달라질 수 있기 때문이다.** Recovery를 높이는 동시에 Forgetting을 최소화할 수 있는 효과적인 학습 데이터 구성을 탐색하는 것이 바람직해 보인다.

이러한 실험 1의 결과는, SLM의 수학 성능을 향상시키기 위해 단순히 학습 데이터의 규모를 확대하기보다, target model의 Forgetting을 최소화하는 방향으로 training data를 구성할 필요가 있음을 시사한다.

## Experiment 2. Solution Length: Long vs. Short

### Experimental Setup
동일한 수학 문제에 대해 **긴 풀이와 짧은 풀이를 사용했을 때 student의 성능이 어떻게 달라지는지** 비교한다. 학습에는 [Small Models Struggle to Learn from Strong Reasoners](https://arxiv.org/abs/2502.12143)에서 공개한 datasets을 사용한다.

| Dataset | Teacher Model | Solution Type |
|---|---|---|
| [MATH_training_split_long_cot](https://huggingface.co/datasets/UWNSL/MATH_training_split_long_cot?utm_source=chatgpt.com) | QwQ-32B-Preview | Long CoT |
| [MATH_training_split_short_cot](https://huggingface.co/datasets/UWNSL/MATH_training_split_short_cot?utm_source=chatgpt.com) | Qwen2.5-32B-Instruct | Short CoT |

두 데이터셋은 [Small Models Struggle to Learn from Strong Reasoners](https://arxiv.org/abs/2502.12143?utm_source=chatgpt.com) 에서 공개한 데이터셋으로, 동일한 문제에 대해 서로 다른 teacher model이 생성한 long CoT solutions과 short CoT solutions을 제공한다. 

이 실험에서는 다음 세 가지 학습 설정을 비교한다: (1) **Long Solutions**: 긴 풀이를 한 번 학습하는 조건 (2) **Short Solutions**: 짧은 풀이를 한 번 학습하는 조건 (3) **Repeated Short Solutions**: 동일한 짧은 풀이를 단순히 반복 학습하는 조건

| Setting | Total Supervised Tokens | Optimizer Steps |
|---|---:|---:|
| Long: 각 문항의 긴 풀이를 한 번 사용 | 6,785,255 | 610 |
| Short: 같은 문제에 대한 짧은 풀이를 한 번 사용 | 2,119,033 | 610 |
| Repeated Short: 같은 짧은 풀이를 문항별로 3~4회 사용 | 6,785,217 | 610 |

Long과 Short는 매 업데이트에서 같은 8문제를 같은 순서로 학습하지만, Long의 supervised tokens의 수가 약 3.2배 많다. Repeated Short는 이러한 학습량의 차이를 고려하기 위해 사용하는 setting으로, 3,879문제를 세 번, 1,001문제를 네 번 노출하여 Long과의 supervised token 차이를 38개로 줄였다. 

이 실험에서는 Long을 고려하여 최대 생성 길이는 2048 tokens로 설정한다. 

### Result 

**세 모델 모두 짧은 풀이를 학습한 설정에서 더 높은 정답률을 기록하였다.**

| Student Model | Before Fine-tuning | Long | Short | Repeated Short |
|---|---:|---:|---:|---:|
| Math 1.5B | 55.4% | 50.6% | 73.8% | 74.4% |
| General 1.5B | 33.0% | 30.8% | 54.4% | 55.0% |
| General 0.5B | 18.0% | 14.8% | 32.6% | 30.2% |


Long setting에서는 세 모델 모두 학습 전보다 성능이 저하되며, 특히 math model의 감소 폭이 가장 크게 나타났다. 이는 긴 풀이를 활용한 학습이 새로운 문제 해결 능력의 습득으로 이어지지 않을 뿐만 아니라, 모델이 이미 보유한 능력을 저해할 가능성이 있음을 시사한다. 이러한 결과는 **동일한 문제를 학습하더라도 제공되는 풀이에 따라 student model의 성능이 달라질 수 있음을 보여준다.** 

<p align="center">
  <img src="./img/E2-1.png" width="500">
</p>

풀이 유형에 따른 차이는 생성된 응답의 길이에서도 나타났다.

Short의 평균 응답 길이는 Long보다 약 60~66% 짧았고, 최대 생성 길이(2048 tokens)에 도달한 응답의 비율도 낮아졌다. 즉, **짧은 풀이를 학습한 모델은 더 적은 토큰을 생성하면서도 더 높은 정답률을 달성하였다. 이는 학습 및 추론 비용을 줄이면서도 성능을 향상시킬 수 있다는 점에서 바람직한 결과이다.**

또한, 학습 후 general 0.5B는 original general 1.5B 성능에, general 1.5B는 math 1.5B 성능과 필적하는 것을 볼 수 있다. 

**이러한 결과는 limited model capacity와 generation budget에서 Short setting과 같은 training data를 구성하여 학습에 사용하면, 모델의 응답 길이를 줄이는 동시에 complex math problems에 대한 성능을 향상시킬 수 있음을 보여준다.**


한편, Long에서는 training data의 영향으로 **재검토와 대안 탐색을 표현하는 문체가 강하게 나타났다.** 예를 들어 `wait`라는 단어가 등장한 응답은 math 1.5B, general 1.5B, general 0.5B 각각 449, 436, 404개였다. 반면, **짧은 풀이 두 조건에서는 세 모델 모두 0개였다.**

그리고 Long 학습 후 평균 응답 길이와 생성 한도 도달률은 General 0.5B, General 1.5B, Math 1.5B 순으로 높았다. **같은 data를 학습해도 응답 양상은 student에 따라 달라질 수 있으며,** 이러한 결과는 모델이 보유한 domain knowledge와 model capacity의 차이에서 비롯되었을 것으로 생각된다. 긴 풀이 학습 후 나타나는 장황한 응답은 math-specialized model보다 general-purpose model에서, 그리고 동일한 general-purpose model 계열에서는 모델 규모가 작을수록 더욱 두드러졌기 때문이다.  

이 관찰을 바탕으로, target domain에 대한 expertise가 낮거나 model capacity가 제한적일수록 긴 풀이에 포함된 verbose reasoning format을 제대로 걸러내지 못하고 모방할 가능성이 높다고 추측한다. 이 가정이 사실이라면, training data 구성 시 student model이 효과적으로 학습할 수 있는 풀이를 고려할 필요가 있다.

Recovery와 Forgetting을 확인한 결과, 세 모델 모두 긴 풀이를 학습한 조건보다 짧은 풀이를 학습한 조건에서 더 적은 Forgetting과 더 많은 Recovery가 관찰되었다.

<p align="center">
  <img src="./img/E2-2.png" width="500">
</p>

Long에서도 새로 맞힌 문제들이 있었으나 기존 정답에서 오답으로 바뀐 문제 개수가 더 많아 전체 정답률이 낮아졌다.

이러한 결과를 통해 다음과 같은 가능성을 제기한다.
```
간결하면서도 correct final answer를 도출한 풀이를 학습시키면, 기존에 가지고 있는 문제 해결 능력을 유지하면서 새로운 문제에 대한 해결 능력을 향상시키는 데 더 효과적일 것으로 예상한다. 

반면, correct answer를 도출했더라도 장황한 풀이는 특히 small-size models에서 Forgetting을 유도하여 기존 능력을 상당히 저하시킬 가능성이 있다고 본다.
```

## Experiment 3. Teacher Model Size: Larger vs. Smaller

### Experimental Setup

같은 문제에 대해 **larger teacher가 작성한 solutions을 사용하면 student의 정답률이 더 높아지는지** 비교한다. UW-NSL의 [MATH_training_split_distill_large_teacher](https://huggingface.co/datasets/UWNSL/MATH_training_split_distill_large_teacher)와 [MATH_training_split_distill_small_teacher](https://huggingface.co/datasets/UWNSL/MATH_training_split_distill_small_teacher)를 사용하며, teacher는 각각 Qwen2.5-72B-Instruct와 Qwen2.5-3B-Instruct이다. 

| Teacher size | # of Unique Problems | # of Solutions per Problem | Total Supervised Tokens | Mean Sequence Length (Tokens) | Optimizer Steps |
|---|---:|---:|---:|---:|---:|
| 72B | 4,038 | 1 | 1,755,037 | 434.63 | 505 |
| 3B | 4,038 | 1 | 1,780,960 | 441.05 | 505 |


동일한 학습 문제에 대해 72B Teacher와 3B Teacher가 각각 생성한 solutions 중 correct final answer를 생성한 solutions을 사용하여, 동일한 family에 속하는 student models을 학습시킨다. 공정한 비교를 위해 두 설정 간 학습에 사용하는 문제, 학습 과정에서 student model이 접하는 문제의 순서, 그리고 optimizer updates 횟수를 동일하게 맞춘다.


### Result 
teacher models의 풀이로 학습한 조건 모두 학습 전보다 높은 성능을 달성하였다.


<p align="center">
  <img src="./img/E3-1.png" width="500">
</p>

| Student Model | 72B Teacher | 3B Teacher |
|---|---:|---:|
| Math 1.5B | +102 | +99 |
| General 1.5B | +111 | +114 |
| General 0.5B | +65 | +62 |

general 1.5B는 학습 후, original math 1.5B 성능과 유사한 수준에 도달하였다. 이는 general model도 적절한 학습 데이터를 활용한 추가 학습을 통해 동일 규모의 수학 특화 모델에 준하는 성능을 달성할 수 있음을 보여준다. 이와 비슷하게, general 0.5B도 학습 후, 약 3배 더 큰 general 1.5B의 학습 전 성능에 근접하였다. 이러한 결과는 실험 2의 결과와 비슷하며, 적절한 학습 데이터를 활용한 추가 학습을 통해 더 큰 모델의 문제 해결 성능에 근접할 수 있음을 보여준다.

주목할 점은, teacher의 **model parameters가 24배 차이 남에도 불구하고, larger teacher의 풀이가 student model의 성능 향상 측면에서 반드시 더 나은 결과를 가져오지는 않는다는 것이다.**

실험 3에서 학습에 활용한 solutions은, 각 teacher model이 생성한 solutions 중 final answer와 reference answer가 일치하는 응답들로 구성하였다. final answer가 correct한 solutions을 선별하여 학습시켰기 때문에, richer knowledge와 higher model capacity를 바탕으로 smaller model이 해결하지 못하는 어려운 문제에 대해서도 올바른 풀이를 생성할 수 있는 능력과 같은 larger teacher model의 advantages이 결과에 나타나지 않았을 가능성이 있고, 결과적으로 다른 연구들에서 보고된 결과와 달리, teacher model의 size에 따른 성능 차이가 줄어들었을 가능성이 있다. 이러한 결과는 smaller teacher model이 정답을 도출할 수 있는 문제들에 대해서도 larger teacher model을 사용하는 것이 반드시 필요한지에 대한 의문을 제기한다.

이러한 결과를 바탕으로, 다음과 같은 전략을 제안한다.
```
smaller teacher model도 충분히 해결할 수 있는 문제들에 대해서는 해당 모델을 활용하여 학습 데이터를 우선적으로 생성하고, smaller model이 해결하지 못하는 문제들에 대해서만 larger, stronger teacher model을 활용한다면 데이터 생성 비용을 절감하면서도 각 문제의 난이도에 따라 적절한 수준의 reasoning quality를 갖춘 distillation data를 구축할 수 있을 것이다.
```

Recovery와 Forgetting을 확인한 결과는 다음과 같다. 

<p align="center">
  <img src="./img/E3-2.png" width="500">
</p>

두 조건 간 Recovery와 Forgetting의 개수에서도 큰 차이가 관찰되지 않았다.

이렇게 teacher 조건 간 전체 정답률의 차이는 미미하나, **각 student model이 해결한 개별 문제에는 차이가 나타났다.**

| Student Model | Both Correct | Only 72B Correct | Only 3B Correct | Both Incorrect |
|---|---:|---:|---:|---:|
| Math 1.5B | 343 | 36 | 33 | 88 |
| General 1.5B | 232 | 44 | 47 | 177 |
| General 0.5B | 108 | 47 | 44 | 301 |

math 1.5B에서는 69개, General 1.5B와 General 0.5B에서는 각각 91개의 문항에서 두 teacher 조건 간 정오답이 다르게 나타났다.

전체 정답률의 차이가 작았던 것은 두 조건이 대부분 동일한 문항을 해결했기 때문만은 아니며, 각 조건에서만 해결할 수 있었던 문항의 수가 서로 유사했기 때문이다.

이는 전체 정답률이 유사한 경우에도 학습에 사용된 풀이에 따라 학생 모델이 해결할 수 있는 문제의 구성이 달라질 수 있음을 보여준다.

실험 2의 Short와 실험 3 72B 및 3B 설정에 공통으로 포함된 학습 문제는 3,786개로, 실험 3 학습 문제의 93.76%, Short 학습 문제의 77.58%에 해당한다. 세 조건은 상당 부분 동일한 수학 문제에 대해 같은 Qwen2.5-Instruct 계열의 모델이 생성한 풀이를 사용했다. 이러한 데이터 구성의 공통점이 동일한 student model 내에서 최종 정답 수가 유사한 수준에 도달하는 데 기여했을 가능성이 있다. 단, 해당 문제들에서 풀이 문자열까지 완전히 같은 사례는 Short-72B 사이에 0개, Short-3B 사이에 1개이기 때문에, 이러한 결과가 동일한 풀이의 재사용에서 비롯된 것은 아니다.  


## Conclusion
학습 데이터의 증강 전략과 규모, 풀이의 길이, teacher model의 크기에 따른 student models의 성능 변화를 비교하였다. 실험 결과, 더 많은 데이터, 긴 길이의 풀이, 더 큰 teacher model을 활용한다고 해서 반드시 student model의 성능이 향상되는 것은 아니었다. 실험 1에서는 학습 데이터를 baseline의 4배까지 확대했으나, 데이터 증가에 따른 지속적인 성능 향상이 나타나지 않았고, 모든 설정에서 일관되게  우위를 보인 전략은 없었다. 실험 2에서는 긴 풀이를 학습한 Long의 경우 모든 student models에서 학습 전보다 성능이 하락한 반면, 동일한 문제에 대해 짧은 풀이를 학습한 Short에서는 성능이 비교적 크게 향상되었다. 또한, Long과 supervised tokens 개수를 맞춘 Repeated Short도 Short와 비슷한 성능을 보였다. 이는 Short 조건에서의 성능이 학습량보다 풀이의 특성에서 비롯되었다고 볼 수 있다. 실험 3에서는 모든 설정에서 성능이 향상되었으나, 어느 teacher model의 풀이도 모든 student models에서 일관된 성능 우위를 보이지 않았다.

또한 **정확도만으로는 학습 데이터가 student model에 미치는 영향을 충분히 설명할 수 없다.** 학습 후 모델 성능은 Recovery와 Forgetting이 함께 결정하기 때문이다. 실험 1의 2× 설정에서는 모든 조건에서 학습 전보다 정답 개수가 증가했지만, 동시에 29\~61개의 Forgetting이 발생하였다. 실험 2의 Long에서도 Forgetting이 Recovery보다 많아 성능이 낮아졌다. 실험 3에서는 두 조건 간 Recovery와 Forgetting의 개수가 비슷했고 최종 정확도 차이도 미미했다. 그러나 두 조건에서 Recovery 또는 Forgetting이 서로 다르게 발생한 문제는 69\~91개였다. 즉, training data의 구성에 따라  student model은 새로운 문제를 해결하는 능력을 습득하기도 하지만, 기존에 보유하고 있던 문제 해결 능력을 상실하기도 한다.

**동일한 학습 데이터를 사용하더라도 student model에 따라 그 효과가 달랐다.** 실험 1의 결과는 이러한 차이를 잘 보여준다. 실험 2에서는 Long으로 학습한 모든 student models이 재검토와 대안 탐색을 표현하는 문체를 보였지만, 평균 응답 길이와 생성 한도 도달률은 General 0.5B, General 1.5B, Math 1.5B 순으로 높게 나타났다. 이러한 차이는 각 student model이 학습 전에 보유한 domain knowledge와 model capacity의 차이에서 비롯되었을 가능성이 있다. 학습 전 정답 수는 Math 1.5B 277개, General 1.5B 165개, General 0.5B 90개로, 각 student model은 서로 다른 지식과 문제 해결 능력을 가진 상태에서 학습을 시작한다. 이미 많은 문제를 해결할 수 있는 student model은 학습 과정에서 기존에 해결하던 문제를 잃었을 가능성도 상대적으로 크다. 실제로 Math 1.5B는 실험 1의 2× 설정에서 두 전략 모두 가장 많은 Forgetting을 보였고, 실험 2의 Long에서도 정답률이 가장 크게 감소하였다. 반면 domain knowledge가 부족하거나 model capacity가 작은 student model일수록 Long 학습 후 응답이 더 장황해졌다. 이는 해당 모델들이 긴 풀이의 verbose reasoning format을 걸러내지 못하고 모방한 결과일 가능성이 있다.  동일한 학습 데이터라도 student model에 미치는 영향은 모델이 학습을 시작할 때 보유한 지식과 능력에 따라 달라질 수 있음을 보여준다.

한편, 적절한 학습 데이터는 domain specialization과 model size에 따른 성능 격차를 상당 부분 줄일 수 있었다. 실험 2의 Short와 실험 3에서 General 1.5B는 학습 후, original Math 1.5B와 비슷한 성능에 도달하였고, General 0.5B는 약 3배 큰 original General 1.5B의 성능에 근접하였다. 이는 student model에 부족한 지식과 능력의 일부를 학습 데이터로 보완할 수 있음을 시사한다. 그러나 동일한 학습 데이터로부터 얻는 성능 향상의 정도는 student model에 따라 달랐다. 실험 3에서 two 1.5B models의 정답 개수는 99\~114개 증가했지만, 학습 전 정답 개수가 가장 적은 General 0.5B는 62\~65개 증가하는 데 그쳤다. 실험 2의 Short에서도 General 0.5B의 성능 향상 폭이 가장 작았다. 학습 후에도 두 개의 teacher 조건 모두에서 해결하지 못한 문제는 Math 1.5B 88개, General 1.5B 177개, General 0.5B 301개로 student model에 따라 큰 차이를 보였다. 실험 1에서 학습 데이터의 규모를 늘려도 지속적인 성능 향상이 없었다는 점을 함께 고려하면,  student model의 특성을 고려하지 않은 채, 단순히 학습 데이터의 양을 확대하고 동일한 데이터를 모든 모델에 적용하는 방식으로는 각  student model마다 다른 부족한 지식과 능력을 효과적으로 보완하기 어려울 것으로 보인다.

각 실험의 시사점도 같은 방향을 가리킨다. 실험 1은 Recovery를 높이는 동시에 Forgetting을 최소화하는 학습 데이터 구성이 필요함을 보여준다. 이를 위해서는 각 student model마다 이미 해결할 수 있는 문제와 아직 해결하지 못하는 문제를 모두 파악해야 한다. 전자는 기존에 보유한 지식과 문제 해결 능력을 유지하기 위한 것이며, 후자는 부족한 지식과 능력을 보완하여 새로운 문제를 해결하도록 만들기 위해서이다. 실험 2는 student model이 효과적으로 학습할 수 있는 풀이를 고려할 필요성을 보여준다. 이를 위해서는 student model의 domain knowledge와 model capacity를 파악하고, 이에 적합한 길이와 구성을 갖춘 풀이를 제공해야 한다. 실험 3에서 제안한 전략은 데이터 생성에 활용할 teacher model의 선택 역시 학습 대상 모델의 특성과 문제의 난이도를 고려해야 한다는 점을 전제로 한다.

종합하면, **모든 student models에 동일한 학습 데이터를 제공하는 접근보다 각 student model이 보유한 지식과 문제 해결 능력을 고려하고, 해당 model에 부족한 지식과 능력을 효과적으로 보완할 수 있는 학습 데이터를 개별적으로 구성하는 접근을 고려할 필요가 있다.**

## Limitations

Qwen 계열의 models, 수학 데이터, MATH-500 평가 및 제한된 생성 예산에서 얻은 결과를 다룬다. 또한, 각 학습 조건은 single seed에서의 결과이며, 모델별 조건별 hyperparameter search를 수행하지 않았다. 

실험 1의 경우, 문제당 서로 다른 풀이를 최소 4개 확보하고 최대 학습 시퀀스 길이 제한을 충족하는 문제만을 선별했기 때문에, 최종적으로 선정된 문제의 난이도와 유형에 편향이 존재할 수 있다.

실험 2에서는 서로 다른 teacher model이 생성한 풀이를 비교하므로, 관찰된 차이를 순수한 풀이 길이의 효과로 해석하기 어렵다는 한계가 있다. 또한, 제한된 사용 환경을 고려하여 최대 생성 길이를 2,048 tokens으로 설정하였다. 생성 길이 제한을 더 높였을 때에도 동일한 결과가 나타날지는 확인하지 않았으며, 더 긴 생성을 허용하는 설정에서 추가적인 검증이 필요하다.

실험 3에서는 teacher model이 생성한 풀이 중 final answer가 reference answer와 일치하는 응답만을 선별하여 학습에 사용하였다. 이러한 선별 기준은 final answer의 correctness만을 보장할 뿐, 풀이의 intermediate steps까지 모두 올바른지는 보장하지 않는다. 풀이 과정의 정확성까지 검증하여 학습 데이터를 선별했을 때, teacher size에 따른 학습 효과가 달라지는지 확인할 필요가 있다. 

## Appendix
### Examples of Solution Deduplication and Reference Answer Conflict Filtering

**Example 1. Solution Deduplication**
동일한 문제에 대해 완전히 동일한 풀이가 존재하는 경우 하나만 남기고 중복을 제거한다.
| Problem | Generated Solution | Reference Answer | 처리 |
|---|---|---|---|
| $2x = 8$ | $x = 8/2 = 4$ | $4$ | 유지 |
| $2x = 8$ | $x = 8/2 = 4$ | $4$ | 제거 |
| $2x = 8$ | Dividing both sides by 2 gives $x = 4$. | $4$ | 유지 |

결과: 3개 → 2개 

**Example 2. Reference Answer Conflict**
동일한 문제에 서로 다른 reference answer가 기록된 경우 해당 문제에 속하는 모든 예시를 제외한다.
| Problem | Generated Solution | Reference Answer | 처리 |
|---|---|---|---|
| $2x = 8$ | $x = 8/2 = 4$ | $4$ | 제거 |
| $2x = 8$ | Dividing both sides by 2 gives $x = 4$. | $4$ | 제거 |
| $2x = 8$ | $x = 5$ | $5$ | 제거 |

결과: 3개 → 0개 

### Sequence Length Constraints for Experiment 1
실제 학습에 사용할 입력 형식으로 50,000개의 예시를 토큰화하고, 시퀀스 길이에 따른 데이터 보존율을 비교하였다.

| Maximum Sequence Length | Retained Examples | Excluded Examples | Retention Rate |
|---:|---:|---:|---:|
| 1,024 | 48,998 | 1,002 | 97.996% |
| 1,536 | 49,969 | 31 | 99.938% |
| 2,048 | 49,978 | 22 | 99.956% |

1,536토큰에서 2,048토큰으로 늘렸을 때 추가되는 examples의 수는 9개였다. 실험 1에서는 다양한 설정들을 실행해야 하며, 당시 사용 가능한 GPU의 메모리 용량이 제한적이었다. 이에 데이터 보존율을 유지하면서도 메모리 부담을 줄여 실험을 효율적으로 수행할 수 있도록 최대 시퀀스 길이를 1,536토큰으로 설정하였다.


---
