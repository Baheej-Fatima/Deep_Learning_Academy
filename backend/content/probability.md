## Learning objectives
- Understand basic and conditional probability
- See that classifier outputs are probabilities

## Introduction
A model often does not say "this is a cat". It says "there is a 90% chance this is a cat". That is the language of probability.

## Analogy
A weather report says "70% chance of rain tomorrow". There is no certainty, but you get a useful number.

## Real-life example
A phone's face unlock says '97% this is you', and a spam filter says 'this email is 92% spam'. Both are probabilities, and the app chooses a threshold at which to act.

## Math
`P(event) = favorable outcomes / total outcomes`. For the sum 7 with two dice there are 6 ways (1+6, 2+5, ...) out of 36, so `6/36 = 1/6`.
Independent events: `P(A and B) = P(A) * P(B)`.
Conditional probability: `P(A|B) = P(A and B) / P(B)`.

## Code
```python
import numpy as np
rng = np.random.default_rng(0)
d = rng.integers(1, 7, size=(100000, 2))
print((d.sum(axis=1) == 7).mean())   # about 0.1667
```
Line by line: we roll two dice 100,000 times, and the share of rolls that sum to 7 estimates the probability.

## Common mistakes
- Treating dependent events as independent.
- Thinking a probability can be above 1 or negative.

## Key takeaways
A softmax layer turns outputs into probabilities that sum to 1.

## Practice
1. What is the probability of at least one Head in 3 coin tosses?
2. Run a simulation to check your answer.
