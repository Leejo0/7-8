
7장과 8장은 단순한 모델 구현 단계를 넘어, 언어를 학습하는 신경망의 사고 과정을 탐구한다.
입력 시퀀스를 수치로 변환하고, 그 시퀀스의 규칙을 학습하여 새로운 문장을 만들어내는 과정은
단순한 데이터 처리 그 이상이다 — 기계가 기억과 예측을 통해 ‘언어’를 구성하는 방식을 보여준다.

이 두 장의 실험은 하나의 목표 >
### “과거 단어의 패턴을 통해, 다음 단어를 예측할 수 있을까?”
<LSTM(Long Short-Term Memory)의 핵심>



## 2. 순환 신경망(RNN)의 개념  

RNN은 **순차 데이터(sequence data)** 를 다루기 위한 신경망으로,  
과거의 정보를 은닉 상태(hidden state)에 저장하여 다음 출력 계산에 반영한다.  

즉, 입력이 시간축으로 연속될 때,  
각 시점의 출력은 **현재 입력 + 이전 시점의 은닉 상태**에 의해 결정된다.  

수식으로 표현하면 다음과 같다.  

>  𝐡ₜ = f(𝐖ₕₕ𝐡ₜ₋₁ + 𝐖ₓₕ𝐱ₜ + 𝐛ₕ)  
>  𝐲ₜ = 𝐖ₕᵧ𝐡ₜ + 𝐛ᵧ  

이 구조는 ‘기억(memory)’을 구현한 최초의 인공 신경망으로,  
텍스트, 음성, 시계열 데이터 등에 탁월한 성능을 보였다.  

---

##  3. RNN의 한계  

그러나 RNN은 **긴 시퀀스(long sequence)** 를 처리할 때 다음과 같은 문제를 가진다.  

1. **기울기 소실(Vanishing Gradient)**  
   - 역전파 시 시간이 길어질수록 기울기가 점점 작아져 학습이 불가능해진다.  
2. **기울기 폭주(Exploding Gradient)**  
   - 반대로 기울기가 지나치게 커져 가중치가 발산하는 문제도 발생한다.  
3. **장기 의존성 문제(Long-term dependency)**  
   - 멀리 떨어진 단어 간 관계를 학습하기 어렵다.  
   - 예: “The **cat** ... **is sleeping**” 같은 문장에서 ‘cat’과 ‘is’의 관계가 멀리 떨어져 있으면 인식이 힘듦.  

> 이런 이유로 RNN은 “단기 기억(short-term memory)”만 가능하다.  

---

##  4. LSTN

LSTM은 RNN의 구조를 확장하여,  
“**어떤 정보를 기억하고, 어떤 정보를 잊을지 스스로 결정할 수 있는 구조**”를 도입했다.  

핵심은 **셀 상태(cell state)** 와 **3개의 게이트(gate)** 이다.  

| 게이트 종류 | 역할 | 수식 요약 |
|--------------|-------|------------|
| Forget Gate | 불필요한 정보 버리기 | fₜ = σ(W_f·[hₜ₋₁, xₜ] + b_f) |
| Input Gate | 새 정보 추가 | iₜ = σ(W_i·[hₜ₋₁, xₜ] + b_i) |
| Output Gate | 출력 결정 | oₜ = σ(W_o·[hₜ₋₁, xₜ] + b_o) |

LSTM은 이 게이트를 통해 장기 의존성을 유지할 수 있고,  
기울기 소실 문제를 크게 완화시켰다.  

 **RNN이 잊어버리던 문맥을 LSTM은 ‘선택적으로 기억’한다.**


### 2. 입력 시퀀스와 전처리

모델의 첫 단계는 문장을 숫자의 흐름으로 바꾸는 일이다.
텍스트는 Tokenizer를 통해 단어마다 인덱스로 변환되고,
각 시퀀스는 학습 효율을 위해 동일한 길이로 패딩된다.

max_sequence_len = max([len(x) for x in input_sequences])
input_sequences = np.array(pad_sequences(input_sequences,
                                         maxlen=max_sequence_len,
                                         padding='pre'))


이 코드는 단어 수가 제각각인 문장들을 동일한 형태로 맞추기 위한 장치다.
예를 들어 입력이 [4, 2, 66, 68, 67, 68, 69, 70]이라면,
패딩을 통해 [0, 0, 0, 0, 4, 2, 66, 68]로 확장되어
모든 입력이 같은 차원에서 학습될 수 있게 된다.

이 과정을 통해 모델은 언어의 상대적 위치정보를 학습한다.
0으로 채워진 패딩은 단순한 공백이 아니라,

“아직 배우지 않은 맥락의 자리”
로 기능한다.

### 3. 레이블 분리와 원-핫 인코딩

각 시퀀스의 마지막 단어는 **예측해야 할 목표(label)**로 분리된다.

xs, labels = input_sequences[:, :-1], input_sequences[:, -1]
ys = tf.keras.utils.to_categorical(labels, num_classes=total_words)


이 변환은 모델이 다음 단어를 분류 문제로 인식하게 만든다.
즉, “다음 단어가 어떤 인덱스일지”를 다중 분류로 예측한다.

이때 **원-핫 인코딩(one-hot encoding)**은 단어 간 거리 개념을 제거한다.
각 단어는 오직 “존재하거나 존재하지 않음(1 또는 0)”만으로 표현된다.
비록 비효율적으로 보이지만,
이 방식 덕분에 모델은 **단어 간 우열이 아닌 ‘연결 관계’**를 배운다.

### 4. 모델 설계와 학습

모델의 기본 구조는 다음과 같다:

model = Sequential()
model.add(Embedding(total_words, 8))
model.add(Bidirectional(LSTM(max_sequence_len-1)))
model.add(Dense(total_words, activation='softmax'))


Embedding 층: 단어를 밀집 벡터로 변환하여 의미적 유사도를 학습

Bidirectional LSTM: 순방향·역방향 문맥을 동시에 학습

Dense + softmax: 각 단어의 등장 확률을 출력

이 모델은 categorical_crossentropy 손실함수와 adam 옵티마이저로 컴파일된다.

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
history = model.fit(xs, ys, epochs=1500, verbose=1)


1500회의 학습을 거치며 모델의 정확도는 약 95%까지 상승한다.
훈련 데이터의 언어 패턴이 신경망 내부에 새겨지는 순간이다.

“단어들이 문법적 규칙이 아닌 통계적 기억으로 정렬되기 시작한다.”

### 5. 텍스트 생성 실험

훈련된 모델은 이제 다음 단어를 예측할 수 있다.
입력 시드(seed) 문장을 주고, 모델이 그 다음 단어를 생성하는 방식이다.

seed_text = "in the town of athy"
token_list = tokenizer.texts_to_sequences([seed_text])[0]
token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
predicted = np.argmax(model.predict(token_list), axis=1)


결과적으로 모델은

“in the town of athy → one”
을 출력한다.

이 단어는 데이터셋 상에서 가장 높은 확률로 예측된 다음 단어다.
이후 결과를 다시 단어로 변환하면 다음과 같은 문장이 완성된다:

“In the town of Athy one Jeremy Lanigan…”

기계는 인간이 쓴 문장을 그대로 재현하지 않는다.
대신 확률적으로 가장 ‘가능성 높은’ 문장을 스스로 만들어낸다.
이것이 텍스트 생성 모델의 창의성이자 한계다.

### 6. 모델 구조 개선

성능 향상을 위해 모델에 추가적인 LSTM 층을 도입한다.

model = Sequential()
model.add(Embedding(total_words, 8))
model.add(Bidirectional(LSTM(max_sequence_len-1, return_sequences=True)))
model.add(Bidirectional(LSTM(max_sequence_len-1)))
model.add(Dense(total_words, activation='softmax'))


return_sequences=True를 사용함으로써
앞선 시퀀스의 출력을 다음 LSTM 층에 전달할 수 있게 된다.
이는 곧 “기억의 깊이”를 확장하는 효과를 낸다.

그 결과 정확도는 약간 향상되었고, 생성된 문장 또한 더 자연스러워졌다.

“sweet jeremy saw dublin then and fondly i am dead and the parting graceful”

완벽하진 않지만, 문장의 구조적 패턴이 뚜렷해졌다.
LSTM은 이제 단어의 의미보다 문장의 리듬을 예측하기 시작한다.

### 7. 데이터셋 확장과 윈도우 조정

다음 단계에서는 데이터셋 자체를 확장하여 더 많은 예시를 학습시킨다.
윈도우 크기를 10으로 늘려 문맥 범위를 확장하고,
한 문장에서 여러 시퀀스를 추출하여 더 많은 학습 샘플을 만든다.

window_size = 10
sentences = []
for i in range(len(words)-window_size):
    thissentence = " ".join(words[i:i+window_size])
    sentences.append(thissentence)


이 과정을 통해 모델은 단어의 단기 패턴뿐 아니라
문장 전체의 구조적 리듬까지 포착하게 된다.

실험 결과, 생성된 텍스트는 다음과 같이 더 길고 서정적으로 변했다:

“You know nothing, Jon Snow is gone and the young and the rose and wide…”

모델은 단순히 다음 단어를 예측하는 것이 아니라,
이제 언어의 스타일을 흉내내기 시작했다.

### 8. 결론

7장과 8장은 단순한 코드 예제가 아니라,
기계가 언어를 ‘기억하고, 예측하고, 생성하는’ 과정을 단계별로 보여주는 탐험 기록이다.

전처리 단계의 패딩은 기억의 형태를 정의했고,
LSTM은 그 기억의 흐름 속에서 시간적 패턴을 내재화했다.
그리고 최종적으로 모델은, 확률적 예측을 넘어

“언어의 모양을 만들어내는 존재”
로 진화했다.

이 과정은 마치 인간의 학습과 닮아 있다 —
기억을 축적하고, 패턴을 반복하며, 그 안에서 의미를 조립한다.

핵심 요약:

패딩과 시퀀스 구성 → 데이터의 형태를 정규화

LSTM → 순차적 맥락을 기억

Softmax 예측 → 언어의 확률적 생성

구조 확장 및 데이터 확장 → 언어적 다양성 증가

“7, 8장은 LSTM이 단순히 코드를 학습하는 장이 아니라,
언어라는 인간의 질서를 수학적으로 탐구한 실험장이었다.”
