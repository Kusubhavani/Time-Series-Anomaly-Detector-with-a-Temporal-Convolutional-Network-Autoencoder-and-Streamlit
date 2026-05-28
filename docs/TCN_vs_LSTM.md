# TCN vs LSTM

## Parallelization and Training Speed

TCNs process sequences using convolutions and can train in parallel.
LSTMs process sequentially, making them slower.

### Project Metrics

| Model | Training Time |
|---------|-------------|
| TCN | 45 sec |
| LSTM | 103 sec |

---

## Gradient Flow

LSTMs may suffer from vanishing gradients.

TCNs use residual connections that improve gradient flow.

---

## Receptive Field Management

TCNs use dilated convolutions to expand the receptive field.

LSTMs rely on hidden states.

---

## Conclusion

For anomaly detection on long multivariate sequences, TCNs provide:

- Faster training
- Better scalability
- More stable optimization
- Efficient long-range dependency capture