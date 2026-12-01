
### test
| model | task acc | gap macro-F1 | gap exact match |
|---|---|---|---|
| TF-IDF + LogReg | 0.960 | 0.995 | 0.964 |
| BiLSTM + attention | 0.996 | 0.997 | 0.976 |
| BiLSTM + rules (hybrid) | 0.996 | 0.992 | 0.939 |

### manual_test
| model | task acc | gap macro-F1 | gap exact match |
|---|---|---|---|
| TF-IDF + LogReg | 0.937 | 0.750 | 0.095 |
| BiLSTM + attention | 0.988 | 0.799 | 0.255 |
| BiLSTM + rules (hybrid) | 0.988 | 0.796 | 0.252 |