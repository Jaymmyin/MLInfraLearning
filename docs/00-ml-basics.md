# Training (Machine Learning)

## What is Training

**Definition**  
Training is the process of using labeled data to continuously adjust model parameters so that the model’s prediction error on a target task is minimized.

**Core goal:**  
Learn a set of parameters (weights) that generalize well to unseen data.

---

## Key Components of Training

A complete training process typically consists of five core parts:

1. Training Data
2. Model
3. Loss Function
4. Optimizer
5. Training Strategy

---

## 1. Training Data

**Nature:**  
Data with known correct answers (labels).

### Common formats
- Classification: `(x, label)`
- Regression: `(x, y)`
- NLP: `(text, target_text)`
- LLM instruction tuning: `(prompt, expected_completion)`

### Example: Spam Classification
```
Input: "Win a free iPhone"
Label: spam

Input: "Weekly meeting notes"
Label: not_spam
```

### Example: LLM Instruction Fine-tuning
```
Prompt: Explain what HTTP is
Answer: HTTP is an application-layer protocol...
```

**Key points:**
- Data quality is often more important than data quantity
- Noisy data directly limits model performance

---

## 2. Model

**Definition:**  
A parameterized function that maps inputs to outputs.

Mathematically:
```
y = f(x; θ)
```
- `x`: input
- `θ`: model parameters (weights)
- `y`: predicted output

### Examples
- Linear model: `y = wx + b`
- Neural networks: stacked linear layers + nonlinearities
- Transformer: attention layers + feed-forward networks

**Training fundamentally means finding the best θ.**

---

## 3. Loss Function

**Purpose:**  
Measures how wrong the model’s predictions are.

### Common loss functions
- Classification: Cross Entropy Loss
- Regression: Mean Squared Error (MSE), Mean Absolute Error (MAE)
- Language models: Next-token Cross Entropy

### Example
True label: `spam`

Model prediction:
```
spam: 0.2
not_spam: 0.8
```

Result: high loss (confident but incorrect prediction)

**Loss provides the direction for optimization.**

---

## 4. Optimizer

**Purpose:**  
Defines how model parameters are updated.

### Common optimizers
- SGD
- Adam (most commonly used)
- AdamW (standard for LLMs)

### Simplified update rule
```
θ = θ - learning_rate * gradient
```

**Notes:**
- Learning rate too large → divergence
- Learning rate too small → slow convergence

---

## 5. Training Strategy

Training strategy controls *how* the training is executed.

### Common strategies
- Batch / Mini-batch training
- Epochs
- Learning rate scheduling
- Early stopping
- Mixed precision training
- Distributed training

### Example: Epoch
```
Dataset size: 1,000,000 samples
Batch size: 100
→ 1 epoch = 10,000 steps
```

---

## End-to-End Training Loop (Pseudo-code)

```python
for epoch in range(num_epochs):
    for batch in training_data:
        prediction = model(batch.x)
        loss = loss_fn(prediction, batch.y)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

This pattern applies to most deep learning frameworks.

---

## Training vs Inference

| Aspect | Training | Inference |
|------|---------|-----------|
| Parameter updates | Yes | No |
| Requires labels | Yes | No |
| Compute cost | Very high | Relatively low |
| Goal | Learn | Apply |

---

## Real-world Training Examples

### Example 1: Recommendation System
- Input: user behavior features
- Label: click / no click
- Loss: Binary Cross Entropy
- Output: CTR model artifact

### Example 2: Image Classification
- Input: images
- Label: class (e.g., cat / dog)
- Loss: Cross Entropy
- Training cost: hours to days

### Example 3: LLM Fine-tuning
- Base model parameters mostly frozen
- Train only LoRA / adapters
- Significantly reduced training cost

---

## Training Output: Model Artifact

Training does not directly produce predictions. Instead, it produces a **model artifact**, which typically includes:

- Model weights
- Model architecture definition
- Tokenizer / vocabulary (for NLP)
- Configuration and hyperparameters
- Training metadata

The model artifact is what gets deployed and used during inference.

---

## Summary

Training is the process of learning model parameters using labeled data, a loss function, and an optimization algorithm. The goal is not to memorize data, but to learn generalizable patterns and produce a model artifact that can be reliably used for inference.

