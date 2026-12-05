# 真实事件混淆矩阵

## heuristic（咳嗽 0.45 / 清嗓 0.45）

| 真实 \ 预测 | cough | throat_clear | background |
| --- | --- | --- | --- |
| cough | 26 | 6 | 18 |
| throat_clear | 12 | 10 | 28 |
| other | 18 | 14 | 68 |
| speech | 1 | 0 | 31 |

## yamnet_fixed（咳嗽 0.50 / 清嗓 0.50）

| 真实 \ 预测 | cough | throat_clear | background |
| --- | --- | --- | --- |
| cough | 47 | 0 | 3 |
| throat_clear | 33 | 0 | 17 |
| other | 13 | 0 | 87 |
| speech | 0 | 0 | 32 |

## yamnet_calibrated（咳嗽 0.91 / 清嗓 0.33）

| 真实 \ 预测 | cough | throat_clear | background |
| --- | --- | --- | --- |
| cough | 36 | 13 | 1 |
| throat_clear | 12 | 20 | 18 |
| other | 1 | 8 | 91 |
| speech | 0 | 0 | 32 |
